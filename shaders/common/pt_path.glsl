// The M4 bounce loop (src/render/pt_common.hpp, step for step) as a function shared by
// pathtrace.comp and cache_refresh.comp. With cacheMode TV_PATH_CACHE_NONE the operations and
// their order are those of the M4 shader, so its results are bit-identical. The M6 rule
// (light_cache.hpp, "Bounce hits ending at the cache") is added after each bounce hit's MIS
// emission. M7 (voxel/lod.hpp): every trace uses the frame's LOD state (sc.lod), so hits are
// cells of exponent lvl (size s = 1 << lvl, min corner x); with LOD off lvl is 0 throughout.
#ifndef TV_PT_PATH_GLSL
#define TV_PT_PATH_GLSL

#include "common/gpu_types.glsl"
#include "common/voxel_traverse.glsl"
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
// cell (x0, lvl0) with face normal ngi0 (non-zero), surface S0 (tvSurface), point p0.
// Draws exactly 9 numbers per bounce from rng. Returns L.
vec3 tvPathFromSurface(TvPathScene sc, uint cacheMode, vec3 L0, ivec3 x0, uint lvl0, ivec3 ngi0,
                       TvSurface S0, vec3 p0, inout TvRng rng) {
    const TvFrameUniforms f = sc.f;
    vec3 L = L0;
    vec3 beta = vec3(1.0);
    ivec3 x = x0;
    uint lvl = lvl0;
    ivec3 ngi = ngi0;
    TvSurface S = S0;
    precise vec3 p = p0;

    for (uint depth = 1u; depth <= f.maxBounces; ++depth) {
        // Exactly 9 numbers per bounce, in this order, used or not.
        float u[9];
        for (int k = 0; k < 9; ++k) {
            u[k] = tvRngNext(rng);
        }

        const int s = 1 << int(lvl);
        const vec3 albedo = S.albedo;
        const vec3 ns = tvShadingNormal(S.storedNormal, ngi);
        precise vec3 o = tvOffsetFromFace(x, ngi, p, s);
        const vec3 ng = vec3(ngi);

        // Sun next-event estimation (no MIS).
        if (any(greaterThan(f.sunRadiance, vec3(0.0)))) {
            precise vec3 l = tvSampleCone(f.sunDirection, f.sunCosAngle, u[0], u[1]);
            if (dot(l, ng) > 0.0 && dot(l, ns) > 0.0 &&
                !tvTraceRay(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, o, l, TV_FAR).hit) {
                L += beta * albedo / kPi * f.sunRadiance * dot(l, ns) / tvConePdf(f.sunCosAngle);
            }
        }

        // Emissive-voxel next-event estimation (MIS, power heuristic).
        if (f.lightCount > 0u) {
            const uint j = tvAliasSelect(sc.lights, f.lightCount, u[2], u[3]);
            const TvLight light = sc.lights.l[j];
            const ivec3 v = tvLightVoxel(light);
            const vec3 Le = sc.materials.m[tvLightMaterial(light)].emission;
            precise vec3 q;
            ivec3 nl;
            float pdfArea;
            if (!tvCellContains(x, s, v) && tvSampleVoxelLight(v, o, u[4], u[5], u[6], q, nl, pdfArea)) {
                precise vec3 d = q - o;
                const float dist2 = dot(d, d);
                precise vec3 ld = d / sqrt(dist2);
                const float cosL = -dot(ld, vec3(nl));
                const float cosS = dot(ld, ns);
                if (cosL > 0.0 && dot(ld, ng) > 0.0 && cosS > 0.0) {
                    const float pdfLight = tvLuminance(Le) / f.lightTotalPower * pdfArea * dist2 / cosL;
                    // Visible only if the ray reaches light voxel v itself (not a collapsed cell).
                    const TvHit sh = tvTraceRay(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, o, d, 1.0 + 1e-3);
                    if (sh.hit && sh.level == 0u && sh.voxel == v) {
                        L += beta * albedo / kPi * Le * cosS / pdfLight
                             * tvMisPower(pdfLight, cosS / kPi);
                    }
                }
            }
        }

        // Bounce.
        precise vec3 wi = tvSampleCosineHemisphere(ns, u[7], u[8]);
        if (dot(wi, ng) <= 0.0) {
            break;
        }
        beta *= albedo;
        const TvHit hit = tvTraceRay(sc.nodes, sc.attrs, sc.lod, sc.rootLevel, o, wi, TV_FAR);
        if (!hit.hit) {
            L += beta * tvSkyRadiance(f, wi);
            break;
        }
        if (hit.normal == ivec3(0)) {   // start inside a solid voxel
            break;
        }

        // Emission of the bounce hit.
        const TvSurface S2 = tvSurface(sc.materials, sc.records, hit.level, hit.attr);
        const vec3 Le2 = S2.emission;
        if (hit.level == 0u) {
            // A voxel: light reached by the bounce ray, with MIS against the light-selection pdf.
            const float nF = float(tvFacingFaceCount(hit.voxel, o));
            const float cosLb = -dot(wi, vec3(hit.normal));
            const float dist2 = hit.t * hit.t;
            if (tvLuminance(Le2) > 0.0 && f.lightCount > 0u && nF > 0.0 && cosLb > 0.0) {
                const float pdfLight = tvLuminance(Le2) / f.lightTotalPower * (1.0 / nF) * dist2 / cosLb;
                L += beta * Le2 * tvMisPower(dot(wi, ns) / kPi, pdfLight);
            }
        } else if (tvLuminance(Le2) > 0.0 && -dot(wi, vec3(hit.normal)) > 0.0) {
            // A collapsed emissive cell: NEE never counts it, so the bounce takes it with weight 1.
            L += beta * Le2;
        }

        // Light cache: the bounce hit's face ends the path when it has a usable entry (M6).
        if (cacheMode != TV_PATH_CACHE_NONE) {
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

        x = hit.voxel;
        lvl = hit.level;
        ngi = hit.normal;
        S = S2;
        p = o + wi * hit.t;
    }

    return L;
}

#endif // TV_PT_PATH_GLSL
