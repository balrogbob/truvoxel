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

// Radiance added by the bounces from a surface point: `L0` is the radiance already accumulated
// (pathtrace: the emission of the first surface; refresh: 0), beta starts at 1. The surface is
// cell (x0, lvl0) with face normal ngi0 (non-zero), surface S0 (tvSurface), point p0. inst0 is
// the surface's instance (0 = world; otherwise slot + 1): for an object, x0, ngi0 and p0 are in
// the object's space, and the bounce hits are taken from that space to world (M8). dIn0 is the
// unit direction the path arrived at the first surface with (M10: used only when it is water).
// Draws exactly 9 numbers per bounce from rng. Returns L.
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

    // M10: a water event is not a bounce (it does not count against maxBounces); the number of
    // water events per path is capped at TV_WATER_EVENT_CAP instead. Each loop iteration draws 9
    // numbers whatever its kind.
    uint bounces = 0u;
    uint waterEvents = 0u;
    while (true) {
        if (water) {
            if (waterEvents >= TV_WATER_EVENT_CAP) {
                break;
            }
            waterEvents += 1u;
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
        vec3 ns = vec3(0.0);
        vec3 ng = vec3(0.0);
        precise vec3 o = vec3(0.0);
        precise vec3 od;   // origin of this bounce's ray (M10: of the water event's ray)
        precise vec3 wd;   // its unit direction
        if (!water) {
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

            // Sun next-event estimation (no MIS). Sun shadows ignore water; the term is
            // multiplied by the water transmittance of the segment to the sun (M10).
            if (any(greaterThan(f.sunRadiance, vec3(0.0)))) {
                precise vec3 l = tvSampleCone(f.sunDirection, f.sunCosAngle, u[0], u[1]);
                if (dot(l, ng) > 0.0 && dot(l, ns) > 0.0 &&
                    !tvOccludedScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f, o, l, TV_FAR)) {
                    vec3 Ls = beta * albedo / kPi * f.sunRadiance * dot(l, ns) / tvConePdf(f.sunCosAngle);
                    if (f.waterWidth != 0u) {
                        Ls *= tvWaterTransmittance(f, o, l, TV_FAR);
                    }
                    L += Ls;
                }
            }

            // Emissive-voxel next-event estimation (MIS, power heuristic). Its visibility trace is
            // a scene trace, so water between the surface and the light blocks it (M10).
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
                        const TvSceneHit sh = tvTraceScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f,
                                                           o, d, 1.0 + 1e-3);
                        const bool floorOn = sc.lod.minCell > 1;
                        if (sh.hit.hit && sh.instance == 0u &&
                            (sh.hit.level == 0u || floorOn) &&
                            tvCellContains(sh.hit.voxel, 1 << int(sh.hit.level), v)) {
                            // Level 0: power-heuristic MIS against the bounce. A collapsed cell
                            // under the floor is reached by NEE alone (no MIS; the bounce gives it
                            // weight 0, below), so the weight is 1.
                            const float wMis = sh.hit.level == 0u
                                ? tvMisPower(pdfLight, cosS / kPi) : 1.0;
                            vec3 Ls = beta * albedo / kPi * Le * cosS / pdfLight * wMis;
                            if (f.waterWidth != 0u) {
                                Ls *= tvWaterTransmittance(f, o, ld, sqrt(dist2));
                            }
                            L += Ls;
                        }
                    }
                }
            }

            // Cosine bounce.
            precise vec3 wi = tvSampleCosineHemisphere(ns, u[7], u[8]);
            if (dot(wi, ng) <= 0.0) {
                break;
            }
            beta *= albedo;
            od = o;
            wd = wi;
        } else {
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
        }

        const TvSceneHit bh = tvTraceScene(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, f, od, wd, TV_FAR);
        const TvHit hit = bh.hit;
        // Water absorption of the segment (M10): the part of it below the surface.
        if (f.waterWidth != 0u) {
            beta *= tvWaterTransmittance(f, od, wd, hit.hit ? hit.t : TV_FAR);
        }
        if (!hit.hit) {
            L += beta * tvSkyRadiance(f, wd);
            break;
        }
        if (hit.normal == ivec3(0)) {   // start inside a solid voxel
            break;
        }
        const uint hitInst = bh.instance;

        // Emission of the bounce hit.
        const TvSurface S2 = tvSurface(sc.materials, sc.records, hit.level, hit.attr);
        const vec3 Le2 = S2.emission;
        // M10: a water hit, or any hit after a water event, is specular: no light sampling reaches
        // it, so its emission has weight 1.
        const bool hitWater = hitInst == 0u && hit.level == 0u && tvIsWaterMaterial(f, S2.material);
        const bool specular = water || hitWater;
        if (hitInst != 0u) {
            // An object surface: objects are never light-list members, so NEE never reaches them;
            // the bounce takes its emission with weight 1 (world normal, M8).
            if (tvLuminance(Le2) > 0.0 && -dot(wd, bh.worldNormal) > 0.0) {
                L += beta * Le2;
            }
        } else if (hit.level == 0u && !specular) {
            // A voxel: light reached by the bounce ray, with MIS against the light-selection pdf.
            const float nF = float(tvFacingFaceCount(hit.voxel, o));
            const float cosLb = -dot(wd, vec3(hit.normal));
            const float dist2 = hit.t * hit.t;
            if (tvLuminance(Le2) > 0.0 && f.lightCount > 0u && nF > 0.0 && cosLb > 0.0) {
                const float pdfLight = tvLuminance(Le2) / f.lightTotalPower * (1.0 / nF) * dist2 / cosLb;
                L += beta * Le2 * tvMisPower(dot(wd, ns) / kPi, pdfLight);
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
        // hit never does either (M10).
        if (cacheMode != TV_PATH_CACHE_NONE && hitInst == 0u && !hitWater) {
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
