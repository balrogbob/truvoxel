// The M4 bounce loop (src/render/pt_common.hpp, step for step) as a function shared by
// pathtrace.comp and cache_refresh.comp. With cacheMode TV_PATH_CACHE_NONE the operations and
// their order are those of the M4 shader, so its results are bit-identical. The M6 rule
// (light_cache.hpp, "Bounce hits ending at the cache") is added after each bounce hit's MIS
// emission. M7 (voxel/lod.hpp): every trace uses the frame's LOD state (sc.lod), so hits are
// cells of exponent lvl (size s = 1 << lvl, min corner x); with LOD off lvl is 0 throughout.
// M8 (pt_common.hpp, "Moving voxel objects"): every trace is a scene trace (tvTraceScene /
// tvOccludedScene over the world and the frame's objects). A surface on an object (instance
// k > 0) is in object space (x, ngi, p local); its ns, ng and the ray origin o are taken to
// world space with the instance's objectToWorld. Object hits never touch the light cache.
// M10 (pt_common.hpp, "Water (M10)"): a water surface (world, level 0, water material) takes a
// Fresnel event instead of NEE and the cosine bounce; every segment's contribution is multiplied
// by its water transmittance; a water event is not a bounce (at most TV_WATER_EVENT_CAP per path); the emission after a water event
// (and of a water hit) has weight 1; no light cache at water.
// M13b (pt_common.hpp, "Specular materials"): a specular surface (GGX) replaces albedo / pi by
// its BSDF in both NEEs and takes a GGX / cosine mixture bounce; a glass surface takes Fresnel
// events (entering: reflect or refract and march; exiting: internal reflection or refract out),
// at most TV_GLASS_EVENT_CAP per path, not counted as bounces; shadow rays walk through glass
// (tvGlassWalk); a pure delta chain sees the sun disk; no light cache at glass or specular.
#ifndef TV_PT_PATH_GLSL
#define TV_PT_PATH_GLSL

#include "common/gpu_types.glsl"
#include "common/scene_traverse.glsl"
#include "common/water_traverse.glsl"
#include "common/pt_common.glsl"
#include "common/light_cache.glsl"

#define TV_PATH_CACHE_NONE 0u    // no cache: M4 bounces only
#define TV_PATH_CACHE_LOOKUP 1u  // bounce hits look up entries (pixel samples)
#define TV_PATH_CACHE_INSERT 2u  // bounce hits look up or insert entries (refresh samples)

const float kPi = 3.14159265358979323846;

// Everything the bounce loop reads. cache is only dereferenced when cacheMode != NONE.
struct TvPathScene {
    TvFrameUniforms f;
    TvNodeRef nodes;
    TvAttrRef attrs;
    TvMaterialRef materials;
    TvLodRecordRef records;   // LodRecord[] of this frame (frame.lodRecords; read at level > 0)
    TvLightRef lights;
    TvCacheParamsRef cache;
    uint rootLevel;
    TvLod lod;        // LOD state of this frame (tvLodFromFrame)
#ifdef TV_PT_RESTIR
    // M14c (pathtrace.comp only): rgb = the first surface's direct emissive light from restir.comp,
    // w > 0.5: ReSTIR handles this pixel's first surface (pt_common.hpp, "ReSTIR DI (M14c)").
    vec4 restir;
#endif
};

// A sample with any non-finite or negative component is replaced by 0 (pt_common.hpp).
vec3 tvSanitize(vec3 L) {
    if (!(tvIsFinite(L.x) && tvIsFinite(L.y) && tvIsFinite(L.z)) ||
        L.x < 0.0 || L.y < 0.0 || L.z < 0.0) {
        return vec3(0.0);
    }
    return L;
}

// "Cell (x, s) contains v": x <= v < x + s on every axis (pt_common.hpp). With s = 1 this is
// v == x.
bool tvCellContains(ivec3 x, int s, ivec3 v) {
    return v.x >= x.x && v.x < x.x + s && v.y >= x.y && v.y < x.y + s && v.z >= x.z && v.z < x.z + s;
}

// M13b glass shadow walk (pt_common.hpp, "Glass shadow transmittance"): is `h` a glass voxel of
// the world (instance 0, level 0, a material with transmission >= 0.5, not the water material)?
bool tvIsGlassHit(TvPathScene sc, TvSceneHit h) {
    if (!h.hit.hit || h.instance != 0u || h.hit.level != 0u || h.hit.normal == ivec3(0)) {
        return false;
    }
    const uint m = min(h.hit.attr & 0xFFFFu, TV_MAX_MATERIALS - 1u);
    return !tvIsWaterMaterial(sc.f, m) && sc.materials.m[m].transmission >= 0.5;
}

// Walks a shadow ray (origin o, direction d of any length, segment [0, tMax] in units of d)
// through world glass voxels straight, from its first trace result h0: up to TV_GLASS_SHADOW_CAP
// glass hits, each multiplying T by the glass albedo and marching to the glass body's exit; the
// trace continues from there with the remaining tMax (withWater: the scene trace, else the sun's
// geometry-only one). Returns 0: the ray reached its end (fin is a miss); 1: `fin` is the hit
// that decides (a non-glass hit, or the fifth glass hit); 2: the march was blocked (occluded).
uint tvGlassWalk(TvPathScene sc, vec3 o, vec3 d, float tMax, bool withWater, TvSceneHit h0,
                 inout vec3 T, out TvSceneHit fin) {
    TvSceneHit h = h0;
    precise vec3 oc = o;
    precise float tm = tMax;
    for (uint k = 0u;; ++k) {
        if (!h.hit.hit) {
            fin = h;
            return 0u;
        }
        if (!tvIsGlassHit(sc, h) || k >= TV_GLASS_SHADOW_CAP) {
            fin = h;
            return 1u;
        }
        const uint m = min(h.hit.attr & 0xFFFFu, TV_MAX_MATERIALS - 1u);
        T *= sc.materials.m[m].albedo;
        precise vec3 hp = h.localOrigin + h.localDir * h.hit.t;
        const TvGlassMarch r = tvGlassMarch(sc.materials, sc.nodes, sc.attrs, sc.rootLevel,
                                            tvWaterOffset(h.hit.voxel, h.hit.normal, hp, true), d,
                                            h.hit.voxel);
        if (r.kind != TV_MARCH_EXIT) {
            fin = h;
            return 2u;
        }
        precise vec3 on = tvOffsetFromFace(r.voxel, r.nOut, r.point, 1);
        precise float adv = dot(on - oc, d) / dot(d, d);
        tm = tm - adv;
        oc = on;
        h = withWater ? tvTraceScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, sc.f, oc, d, tm)
                      : tvTraceSceneGeom(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, sc.f, oc, d, tm,
                                         false);
    }
    return 0u;
}

// Sun shadow ray (o, l) that tvOccludedScene found occluded: with glass in the scene, walk it
// through the glass (water ignored). Returns true if it stays occluded.
bool tvSunGlassWalk(TvPathScene sc, vec3 o, vec3 l, inout vec3 T) {
    const TvSceneHit h0 = tvTraceSceneGeom(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, sc.f, o, l,
                                           TV_FAR, false);
    TvSceneHit fin;
    return tvGlassWalk(sc, o, l, TV_FAR, false, h0, T, fin) != 0u;
}

// Radiance added by the bounces from a surface point: `L0` is the radiance already accumulated
// (pathtrace: the emission of the first surface; refresh: 0), beta starts at 1. The surface is
// cell (x0, lvl0) with face normal ngi0 (non-zero), surface S0 (tvSurface), point p0. inst0 is
// the surface's instance (0 = world; otherwise slot + 1): for an object, x0, ngi0 and p0 are in
// the object's space, and the bounce hits are taken from that space to world (M8). dIn0 is the
// unit direction the path arrived at the first surface with (M10: used by water, M13b: by glass
// and specular surfaces). Draws exactly 9 numbers per iteration from rng. Returns L.
vec3 tvPathFromSurfaceAt(TvPathScene sc, uint cacheMode, uint inst0, vec3 L0, ivec3 x0, uint lvl0,
                         ivec3 ngi0, TvSurface S0, vec3 p0, vec3 dIn0, inout TvRng rng) {
    const TvFrameUniforms f = sc.f;
    vec3 L = L0;
    vec3 beta = vec3(1.0);
    ivec3 x = x0;
    uint lvl = lvl0;
    ivec3 ngi = ngi0;
    TvSurface S = S0;
    uint inst = inst0;
    precise vec3 p = p0;
    precise vec3 dIn = dIn0;
    // Water (M10): the current surface is water (world, level 0, water material).
    bool water = inst == 0u && lvl == 0u && tvIsWaterMaterial(f, S.material);
    // Glass (M13b): gstate 2 = inside glass (exiting): gm is the march result, gd the direction
    // in the glass, gior the ior of the entered body.
    uint gstate = 0u;
    TvGlassMarch gm;
    gm.kind = TV_MARCH_CAPPED;
    gm.voxel = ivec3(0);
    gm.nOut = ivec3(0);
    gm.point = vec3(0.0);
    gm.t = 0.0;
    gm.surface = 0u;
    vec3 gd = vec3(0.0);
    float gior = 1.5;
    // True while every event since the first surface was a water or glass event (a pure delta
    // chain from the camera): an escaping ray then sees the sun disk (pt_common.hpp, "Sun disk").
    bool delta = true;
    // The current surface was reached from inside a glass body (a blocked march): its rays start
    // in the glass voxel gvox, so a bounce continues as a march inside the glass.
    bool fromGlass = false;
    ivec3 gvox = ivec3(0);
    // A glass march to run at the top of the next iteration (see tvGlassMarch's single call site).
    bool pendingMarch = false;
    vec3 mOrigin = vec3(0.0);
    vec3 mDir = vec3(0.0);
    ivec3 mStart = ivec3(0);

    // M10/M13b: a water or glass event is not a bounce (it does not count against maxBounces);
    // the water events per path are capped at TV_WATER_EVENT_CAP, the glass events at
    // TV_GLASS_EVENT_CAP. Each loop iteration draws 9 numbers whatever its kind.
    uint bounces = 0u;
    uint waterEvents = 0u;
    uint glassEvents = 0u;
#ifdef TV_PT_RESTIR
    bool restirNow = sc.restir.w > 0.5;   // the next diffuse / specular surface is the handled first one
    bool rFirst = false;                  // the iteration's surface is that surface
#endif
    while (true) {
#ifndef TV_NO_SPEC
        if (TV_HAS_GLASS && pendingMarch) {
            pendingMarch = false;
            const TvGlassMarch rm = tvGlassMarch(sc.materials, sc.nodes, sc.attrs, sc.rootLevel, mOrigin, mDir, mStart);
            gm.kind = rm.kind; gm.voxel = rm.voxel; gm.nOut = rm.nOut; gm.point = rm.point; gm.t = rm.t; gm.surface = rm.surface;
        }
#endif
        // The BSDF of the surface (not needed for water or inside glass).
        TvBsdf B = TvBsdf(TV_BSDF_DIFFUSE, vec3(0.0), 1.0, 0.0, 1.5, 1.0);
#ifdef TV_NO_SPEC
        const bool glassEvent = false;
#else
        bool glassEvent = gstate == 2u;
#endif
#ifndef TV_NO_SPEC
        if (!water && !glassEvent && TV_HAS_SPECULAR) {
            B = tvBsdfOf(sc.materials, S.material, S.albedo, inst, lvl);
            glassEvent = B.kind == TV_BSDF_GLASS;
        }
#endif
        if (water) {
            if (waterEvents >= TV_WATER_EVENT_CAP) {
                break;
            }
            waterEvents += 1u;
        } else if (glassEvent) {
            if (glassEvents >= TV_GLASS_EVENT_CAP) {
                break;
            }
            glassEvents += 1u;
        } else {
            if (bounces >= f.maxBounces) {
                break;
            }
            bounces += 1u;
        }
        // Exactly 9 numbers per iteration, in this order, used or not.
        float u[9];
        for (int k = 0; k < 9; ++k) {
            u[k] = tvRngNext(rng);
        }

        const int s = 1 << int(lvl);
        const vec3 albedo = S.albedo;
        const bool onObject = inst != 0u;
        #ifdef TV_NO_SPEC
        const bool isSpec = false;
#else
        const bool isSpec = TV_HAS_SPECULAR && B.kind == TV_BSDF_SPECULAR;
#endif
        vec3 ns = vec3(0.0);
        vec3 ng = vec3(0.0);
        precise vec3 o = vec3(0.0);
        precise vec3 od;   // origin of this bounce's ray (M10: of the water / glass event's ray)
        precise vec3 wd;   // its unit direction
        bool deltaEvent = false;   // the ray is a water or glass event's: its hit is specular
        float pBounce = 0.0;       // M13b: the mixture pdf of a specular bounce
#ifndef TV_NO_SPEC
        if (TV_HAS_GLASS && gstate == 2u) {
            // Glass, exiting (M13b): r = the march result. A capped march (or one blocked by a
            // truncated node, nOut == 0) ends the path; one blocked by an opaque voxel c' hits it
            // from inside the glass: its face -nOut, point r.point, a specular hit (emission
            // weight 1), the next surface of the path.
            if (gm.kind != TV_MARCH_EXIT) {
                if (gm.kind != TV_MARCH_BLOCKED || gm.nOut == ivec3(0)) {
                    break;
                }
                const TvSurface Sb = tvSurface(sc.materials, sc.records, 0u, gm.surface);
                if (tvLuminance(Sb.emission) > 0.0) {
                    L += beta * Sb.emission;
                }
                x = gm.voxel + gm.nOut;
                lvl = 0u;
                ngi = -gm.nOut;
                inst = 0u;
                S = Sb;
                p = gm.point;
                water = tvIsWaterMaterial(f, Sb.material);
                dIn = gd;
                gstate = 0u;
                fromGlass = !water;
                gvox = gm.voxel;
                continue;
            }
            const vec3 n = vec3(gm.nOut);
            const float cosi = clamp(dot(gd, n), 0.0, 1.0);
            const float F = tvFresnelDielectric(cosi, gior);
            if (u[7] < F) {
                // Internal reflection (always on total internal reflection): march again.
                precise vec3 gr = gd - n * (2.0 * cosi);
                gd = gr;
                // The march runs at the top of the next iteration (one call site: glslang runs
                // out of memory on several in this loop).
                mOrigin = tvWaterOffset(gm.voxel, gm.nOut, gm.point, true);
                mDir = gd;
                mStart = gm.voxel;
                pendingMarch = true;
                continue;
            }
            wd = tvWaterRefract(gd, -n, cosi, gior);
            od = tvWaterOffset(gm.voxel, gm.nOut, gm.point, false);
            gstate = 0u;
            deltaEvent = true;
        } else
#endif
        if (water) {
            // Water event (M10): a delta dielectric. Fresnel choice with u[7]; beta unchanged.
            const vec3 n = vec3(ngi);
            const float cosi = clamp(-dot(dIn, n), 0.0, 1.0);
            const float F = tvWaterFresnel(cosi, tvWaterF0(TV_WATER_IOR));
            if (u[7] < F) {
                wd = tvWaterReflect(dIn, n, cosi);
                od = tvWaterOffset(x, ngi, p, false);
            } else {
                wd = tvWaterRefract(dIn, n, cosi, 1.0 / TV_WATER_IOR);
                od = tvWaterOffset(x, ngi, p, true);
            }
            deltaEvent = true;
        }
#ifndef TV_NO_SPEC
        else if (TV_HAS_GLASS && glassEvent) {
            // Glass, entering (M13b): Fresnel choice with u[7]; reflect, or refract and march to
            // the body's exit (the next iteration is the exit event).
            const vec3 n = vec3(ngi);
            const float cosi = clamp(-dot(dIn, n), 0.0, 1.0);
            const float F = tvFresnelDielectric(cosi, 1.0 / B.ior);
            if (u[7] < F) {
                wd = tvWaterReflect(dIn, n, cosi);
                od = tvOffsetFromFace(x, ngi, p, 1);
                deltaEvent = true;
            } else {
                const vec3 dr = tvWaterRefract(dIn, n, cosi, 1.0 / B.ior);
                beta *= S.albedo;
                mOrigin = tvWaterOffset(x, ngi, p, true);
                mDir = dr;
                mStart = x;
                pendingMarch = true;
                gd = dr;
                gior = B.ior;
                gstate = 2u;
                continue;
            }
        }
#endif
        else {
#ifdef TV_PT_RESTIR
            rFirst = restirNow;
            restirNow = false;
#endif
            // Shading and geometric normals and the ray origin o (pt_common.hpp, M8): world
            // surfaces exactly as before; object surfaces in object space, then to world.
            if (!onObject) {
                ns = tvShadingNormal(S.storedNormal, ngi);
                o = tvOffsetFromFace(x, ngi, p, s);
                ng = vec3(ngi);
            } else {
                const TvInstance I = TvInstanceRef(f.instances).i[inst - 1u];
                ns = tvObjectNormal(I.objectToWorld, tvShadingNormal(S.storedNormal, ngi));
                ng = tvObjectNormal(I.objectToWorld, vec3(ngi));
                o = tvXformPoint(I.objectToWorld, tvOffsetFromFace(x, ngi, p, 1));
            }
            // M13b specular surface: the direction to the viewer v, and n = ns, or ng when ns
            // faces away from v; neither facing v takes no NEE and ends the path.
            vec3 vv = vec3(0.0);
#ifndef TV_NO_SPEC
            if (isSpec) {
                vv = -dIn;
                if (dot(ns, vv) <= 0.0) {
                    ns = ng;
                    if (dot(ns, vv) <= 0.0) {
                        break;
                    }
                }
            }
#endif

            // Sun next-event estimation (no MIS). Sun shadows ignore water; the term is
            // multiplied by the water transmittance of the segment to the sun (M10) and by the
            // glass transmittance T of the shadow walk (M13b).
            if (any(greaterThan(f.sunRadiance, vec3(0.0)))) {
                precise vec3 l = tvSampleCone(f.sunDirection, f.sunCosAngle, u[0], u[1]);
                if (dot(l, ng) > 0.0 && dot(l, ns) > 0.0) {
                    vec3 T = vec3(1.0);
                    bool occluded = tvOccludedScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f, o, l, TV_FAR);
                    // Only an occluded ray can cross glass: look for it then (and only with glass
                    // in the material table).
#ifndef TV_NO_SPEC
                    if (occluded && TV_HAS_GLASS) {
                        occluded = tvSunGlassWalk(sc, o, l, T);
                    }
#endif
                    if (!occluded) {
                        vec3 Ls;
#ifndef TV_NO_SPEC
                        if (isSpec) {
                            Ls = beta * tvSpecularEval(B, ns, vv, l) * f.sunRadiance * (dot(l, ns) / tvConePdf(f.sunCosAngle));
                        } else
#endif
                        {
                            Ls = beta * albedo / kPi * f.sunRadiance * dot(l, ns) / tvConePdf(f.sunCosAngle);
                        }
                        if (T != vec3(1.0)) {
                            Ls *= T;
                        }
                        if (f.waterWidth != 0u) {
                            Ls *= tvWaterTransmittance(f, o, l, TV_FAR);
                        }
                        L += Ls;
                    }
                }
            }

            // Emissive-voxel next-event estimation (MIS, power heuristic). Its visibility trace is
            // a scene trace, so water (M10) or glass (M13b) between the surface and the light
            // blocks it.
#ifdef TV_PT_RESTIR
            if (rFirst) {
                L += sc.restir.xyz;   // beta = 1 at the first surface
            } else
#endif
            if (f.lightCount > 0u) {
                const uint j = tvAliasSelect(sc.lights, f.lightCount, u[2], u[3]);
                const TvLight light = sc.lights.l[j];
                const ivec3 v = tvLightVoxel(light);
                const vec3 Le = sc.materials.m[tvLightMaterial(light)].emission;
                precise vec3 q;
                ivec3 nl;
                float pdfArea;
                // The "v not in this cell" test is for world surfaces only: a light voxel is never
                // part of an object (M8).
                const bool insideOwnCell = !onObject && tvCellContains(x, s, v);
                if (!insideOwnCell && tvSampleVoxelLight(v, o, u[4], u[5], u[6], q, nl, pdfArea)) {
                    precise vec3 d = q - o;
                    const float dist2 = dot(d, d);
                    precise vec3 ld = d / sqrt(dist2);
                    const float cosL = -dot(ld, vec3(nl));
                    const float cosS = dot(ld, ns);
                    if (cosL > 0.0 && dot(ld, ng) > 0.0 && cosS > 0.0) {
                        const float pdfLight = tvLuminance(Le) / f.lightTotalPower * pdfArea * dist2 / cosL;
                        // Visible in the world (an object in between occludes it) and the first hit's
                        // cell contains v (pt_common.hpp, "Emissive NEE"): v itself at level 0; under
                        // the detail floor (minCell > 1) a collapsed cell containing v counts too.
                        TvSceneHit sh = tvTraceScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f,
                                                     o, d, 1.0 + 1e-3);
                        // A glass hit occludes like water (no walk: a bounce through the glass
                        // reaches the light with emission weight 1).
                        const bool floorOn = sc.lod.minCell > 1;
                        if (sh.hit.hit && sh.instance == 0u &&
                            (sh.hit.level == 0u || floorOn) &&
                            tvCellContains(sh.hit.voxel, 1 << int(sh.hit.level), v)) {
                            // Level 0: power-heuristic MIS against the bounce. A collapsed cell
                            // under the floor is reached by NEE alone (no MIS; the bounce gives it
                            // weight 0, below), so the weight is 1.
                            vec3 Ls;
#ifndef TV_NO_SPEC
                            if (isSpec) {
                                const float wMis = sh.hit.level == 0u
                                    ? tvMisPower(pdfLight, tvSpecularPdf(B, ns, vv, ld)) : 1.0;
                                Ls = beta * tvSpecularEval(B, ns, vv, ld) * Le * (cosS / pdfLight) * wMis;
                            } else
#endif
                            {
                                const float wMis = sh.hit.level == 0u
                                    ? tvMisPower(pdfLight, cosS / kPi) : 1.0;
                                Ls = beta * albedo / kPi * Le * cosS / pdfLight * wMis;
                            }
                            if (f.waterWidth != 0u) {
                                Ls *= tvWaterTransmittance(f, o, ld, sqrt(dist2));
                            }
                            L += Ls;
                        }
                    }
                }
            }

            if (!isSpec) {
                // Cosine bounce.
                precise vec3 wi = tvSampleCosineHemisphere(ns, u[7], u[8]);
                if (dot(wi, ng) <= 0.0) {
                    break;
                }
                beta *= albedo;
                od = o;
                wd = wi;
            }
#ifndef TV_NO_SPEC
            else {
                // GGX / cosine mixture bounce (M13b): b0 picks the lobe and is remapped to [0, 1).
                const float pSpec = tvSpecularLobeProb(B, ns, vv);
                precise vec3 wi;
                if (u[7] < pSpec) {
                    const float uu = min(u[7] / pSpec, float(TV_ONE_MINUS_ULP));
                    wi = tvSampleGgxVndf(ns, vv, B.alpha, uu, u[8]);
                } else {
                    const float uu = min((u[7] - pSpec) / (1.0 - pSpec), float(TV_ONE_MINUS_ULP));
                    wi = tvSampleCosineHemisphere(ns, uu, u[8]);
                }
                if (dot(wi, ng) <= 0.0 || dot(wi, ns) <= 0.0) {
                    break;
                }
                const float pw = tvSpecularPdf(B, ns, vv, wi);
                if (!(pw > 0.0)) {
                    break;
                }
                beta *= (tvSpecularEval(B, ns, vv, wi) * dot(wi, ns)) / pw;
                pBounce = pw;
                od = o;
                wd = wi;
            }
#endif
            delta = false;
        }

#ifndef TV_NO_SPEC
        if (TV_HAS_GLASS && fromGlass) {
            // The bounce leaves a surface reached from inside glass: its origin is in the glass
            // voxel gvox, so the ray marches on inside the body (the march runs at the top of
            // the next iteration).
            fromGlass = false;
            mOrigin = od;
            mDir = wd;
            mStart = gvox;
            gd = wd;
            gstate = 2u;
            pendingMarch = true;
            continue;
        }
#endif
        const TvSceneHit bh = tvTraceScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f, od, wd, TV_FAR);
        const TvHit hit = bh.hit;
        // Water absorption of the segment (M10): the part of it below the surface.
        if (f.waterWidth != 0u) {
            beta *= tvWaterTransmittance(f, od, wd, hit.hit ? hit.t : TV_FAR);
        }
        if (!hit.hit) {
            // A pure delta chain from the camera sees the sun disk (M13b), anything else the sky.
            L += beta * (delta ? tvPrimaryMissRadiance(f, wd) : tvSkyRadiance(f, wd));
            break;
        }
        if (hit.normal == ivec3(0)) {   // start inside a solid voxel
            break;
        }
        const uint hitInst = bh.instance;

        // Emission of the bounce hit.
        const TvSurface S2 = tvSurface(sc.materials, sc.records, hit.level, hit.attr);
        const vec3 Le2 = S2.emission;
        // M10: a water hit, or any hit after a water or glass event, is specular: no light
        // sampling reaches it, so its emission has weight 1.
        const bool hitWater = hitInst == 0u && hit.level == 0u && tvIsWaterMaterial(f, S2.material);
        const bool specular = deltaEvent || hitWater;
        if (hitInst != 0u) {
            // An object surface: objects are never light-list members, so NEE never reaches them;
            // the bounce takes its emission with weight 1 (world normal, M8).
            if (tvLuminance(Le2) > 0.0 && -dot(wd, bh.worldNormal) > 0.0) {
                L += beta * Le2;
            }
        }
#ifdef TV_PT_RESTIR
        else if (rFirst && hit.level == 0u && !specular) {
            // M14c: the first bounce's light-voxel emission is ReSTIR's alone (weight 0).
        }
#endif
        else if (hit.level == 0u && !specular) {
            // A voxel: light reached by the bounce ray, with MIS against the light-selection pdf.
            const float nF = float(tvFacingFaceCount(hit.voxel, o));
            const float cosLb = -dot(wd, vec3(hit.normal));
            const float dist2 = hit.t * hit.t;
            if (tvLuminance(Le2) > 0.0 && f.lightCount > 0u && nF > 0.0 && cosLb > 0.0) {
                const float pdfLight = tvLuminance(Le2) / f.lightTotalPower * (1.0 / nF) * dist2 / cosLb;
                // M13b: a specular surface's bounce pdf is the mixture pdf pBounce.
                const float pBsdf = isSpec ? pBounce : dot(wd, ns) / kPi;
                L += beta * Le2 * tvMisPower(pBsdf, pdfLight);
            }
        } else if (sc.lod.minCell > 1 && !specular && f.lightCount > 0u) {
            // Under the detail floor a collapsed emissive cell is reached by NEE (pt_common.hpp,
            // "Emissive NEE": the cell contains its light voxel): the bounce takes it with weight 0.
        } else if (tvLuminance(Le2) > 0.0 && -dot(wd, vec3(hit.normal)) > 0.0) {
            // A collapsed emissive cell (no floor), or a specular hit: NEE never counts it, so the
            // bounce takes it with weight 1.
            L += beta * Le2;
        }

        // Light cache: the bounce hit's face ends the path when it has a usable entry (M6).
        // An object hit never looks up or inserts an entry (M8): the path continues. A water
        // hit never does either (M10), nor does a glass or specular one (M13b).
        if (cacheMode != TV_PATH_CACHE_NONE && hitInst == 0u && !hitWater &&
            (!TV_HAS_SPECULAR ||
#ifndef TV_NO_SPEC
             tvBsdfKind(sc.materials, S2.material, hitInst, hit.level) == TV_BSDF_DIFFUSE)) {
#else
             true)) {
#endif
            const uint64_t key = tvCacheKey(hit.voxel, tvEncodeFace(hit.normal), hit.level);
            const uint wh = f.width * f.height;
            int slot;
            if (cacheMode == TV_PATH_CACHE_INSERT) {
                bool created;
                slot = tvCacheLookupOrInsert(sc.cache, key, created);
                // Read-driven refresh: every entry a refresh sample reaches is refreshed next frame.
                if (slot >= 0) {
                    tvCacheQueueCarry(sc.cache, uint(slot), wh);
                }
            } else {
                slot = tvCacheLookup(sc.cache, key);
                // A pixel sample's read marks the entry used this frame.
                if (slot >= 0) {
                    tvCacheUseVisible(sc.cache, uint(slot), wh);
                }
            }
            if (slot >= 0) {
                TvCacheEntryRef entries = TvCacheEntryRef(sc.cache.p.entries);
                if (floor(entries.e[slot].n) >= kCacheReadSamples) {
                    L += beta * entries.e[slot].mean;
                    break;
                }
            }
        }

        // The next surface: the hit's instance, cell and face normal (local to the hit's space),
        // and its point in that space (localOrigin + localDir * t; world: o + wi * t).
        x = hit.voxel;
        lvl = hit.level;
        ngi = hit.normal;
        S = S2;
        inst = hitInst;
        p = bh.localOrigin + bh.localDir * hit.t;
        water = hitWater;
        dIn = wd;
#ifdef TV_PT_RESTIR
        rFirst = false;
#endif
    }

    return L;
}

// The M4-M9 entry point (cache_refresh.comp): the first surface is never water there (cache keys
// never name water), so the incoming direction is a placeholder.
vec3 tvPathFromSurface(TvPathScene sc, uint cacheMode, uint inst0, vec3 L0, ivec3 x0, uint lvl0,
                       ivec3 ngi0, TvSurface S0, vec3 p0, inout TvRng rng) {
    return tvPathFromSurfaceAt(sc, cacheMode, inst0, L0, x0, lvl0, ngi0, S0, p0, vec3(0.0, -1.0, 0.0), rng);
}

#endif // TV_PT_PATH_GLSL
