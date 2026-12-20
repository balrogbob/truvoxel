// ReSTIR DI for emissive voxels (M14c): the GLSL mirror of the rules in src/render/pt_common.hpp
// ("ReSTIR DI (M14c)") and src/render/path_reference.cpp (restirDirect), used by shaders/restir.comp
// only (never by pathtrace.comp or cache_refresh.comp, so the hot pipelines do not grow).
#ifndef TV_RESTIR_GLSL
#define TV_RESTIR_GLSL

#include "common/gpu_types.glsl"
#include "common/scene_traverse.glsl"
#include "common/pt_common.glsl"
#include "common/water_traverse.glsl"

#define TV_RESTIR_UV_STEPS 16384.0
#define TV_RESTIR_SEED_XOR 0xA5F00D00u
#define TV_RESTIR_TEMPORAL_CAP 20.0
#define TV_RESTIR_SPATIAL_SAMPLES 4u
#define TV_RESTIR_SPATIAL_RADIUS 16.0

// u quantized to the middle of one of 16384 steps (floor(u * 16384) = the step; exact in float).
float tvRestirQuantize(float u) {
    const uint k = min(uint(u * TV_RESTIR_UV_STEPS), 16383u);
    return (float(k) + 0.5) / TV_RESTIR_UV_STEPS;
}

// GpuReservoir::sample of the face normal nl and the quantized in-face coordinates uq, vq.
uint tvRestirPack(ivec3 nl, float uq, float vq) {
    const uint axis = nl.x != 0 ? 0u : (nl.y != 0 ? 1u : 2u);
    const uint sgn = (nl.x + nl.y + nl.z) > 0 ? 1u : 0u;
    const uint ku = uint(uq * TV_RESTIR_UV_STEPS);
    const uint kv = uint(vq * TV_RESTIR_UV_STEPS);
    return (axis * 2u + sgn) | (ku << 3) | (kv << 17);
}

// The point of a stored sample on light voxel v (the formula of tvSampleVoxelLight), and its face normal.
vec3 tvRestirPoint(ivec3 v, uint smp, out ivec3 nl) {
    const uint fc = smp & 7u;
    const int axis = int(fc >> 1);
    const int sgn = (fc & 1u) != 0u ? 1 : -1;
    nl = ivec3(0);
    nl[axis] = sgn;
    float us[2] = float[2]((float((smp >> 3) & 0x3FFFu) + 0.5) / TV_RESTIR_UV_STEPS,
                           (float((smp >> 17) & 0x3FFFu) + 0.5) / TV_RESTIR_UV_STEPS);
    vec3 q;
    int next = 0;
    for (int a = 0; a < 3; ++a) {
        if (nl[a] != 0) {
            q[a] = float(v[a] + (nl[a] > 0 ? 1 : 0));
        } else {
            q[a] = float(v[a]) + us[next];
            next++;
        }
    }
    return q;
}

// The first surface of a path (the pixel's primary hit) as the emissive NEE sees it.
struct TvRestirSurf {
    vec3 o;
    vec3 ns;
    vec3 ng;
    vec3 vv;
    vec3 albedo;
    bool spec;
    TvBsdf B;
    ivec3 x;
    int s;
};

// Is the pixel's first surface eligible, and its frame (the rules of pt_common.hpp, "Eligible first
// surface"; the same ns, ng, o as tvPathFromSurfaceAt computes for its first iteration).
bool tvRestirSurface(TvFrameUniforms f, TvMaterialRef materials, TvLodRecordRef records, uvec2 pixel,
                     uvec4 vis, out TvRestirSurf r) {
    r.o = vec3(0.0);
    r.ns = vec3(0.0);
    r.ng = vec3(0.0);
    r.vv = vec3(0.0);
    r.albedo = vec3(0.0);
    r.spec = false;
    r.B = TvBsdf(TV_BSDF_DIFFUSE, vec3(0.0), 1.0, 0.0, 1.5, 1.0);
    r.x = ivec3(0);
    r.s = 1;
    if (f.restirCandidates == 0u || f.lightCount == 0u || f.maxBounces == 0u || !tvVisHit(vis)) {
        return false;
    }
    const ivec3 ngi = tvVisNormal(vis);
    if (ngi == ivec3(0) || tvVisInstance(vis) != 0u) {
        return false;
    }
    const uint lvl = tvVisLodLevel(vis);
    const TvSurface S = tvSurface(materials, records, lvl, vis.w);
    if (lvl == 0u && tvIsWaterMaterial(f, S.material)) {
        return false;
    }
    const TvBsdf B = tvBsdfOf(materials, S.material, S.albedo, 0u, lvl);
    if (B.kind == TV_BSDF_GLASS || (B.kind == TV_BSDF_SPECULAR && B.roughness < float(TV_GLOSSY_ROUGHNESS))) {
        return false;
    }
    vec3 origin;
    vec3 dir0;
    tvCameraRay(f, pixel, origin, dir0);
    precise float t = tvVisT(vis);
    precise vec3 p = f.cameraPosition + dir0 * t;
    r.x = tvVisVoxel(vis);
    r.s = 1 << int(lvl);
    r.ng = vec3(ngi);
    r.ns = tvShadingNormal(S.storedNormal, ngi);
    r.o = tvOffsetFromFace(r.x, ngi, p, r.s);
    r.albedo = S.albedo;
    r.B = B;
    r.spec = B.kind == TV_BSDF_SPECULAR;
#ifndef TV_NO_SPEC
    if (r.spec) {
        r.vv = -normalize(dir0);
        if (dot(r.ns, r.vv) <= 0.0) {
            r.ns = r.ng;
            if (dot(r.ns, r.vv) <= 0.0) {
                return false;
            }
        }
    }
#endif
    return true;
}

bool tvRestirCellContains(ivec3 x, int s, ivec3 v) {
    return v.x >= x.x && v.x < x.x + s && v.y >= x.y && v.y < x.y + s && v.z >= x.z && v.z < x.z + s;
}

// Target p^ of the stored sample (light j, point smp) at the surface: the luminance of the
// unshadowed contribution c = f * Le * (cosS * cosL / dist2); 0 when the sample is not usable there.
// d (= q - o) and dist2 are outputs for the shadow ray and the transmittance.
float tvRestirEval(TvRestirSurf r, TvMaterialRef materials, TvLightRef lights, uint j, uint smp,
                   out vec3 c, out vec3 d, out float dist2) {
    c = vec3(0.0);
    d = vec3(0.0);
    dist2 = 1.0;
    const TvLight light = lights.l[j];
    const ivec3 v = tvLightVoxel(light);
    if (tvRestirCellContains(r.x, r.s, v)) {
        return 0.0;
    }
    const vec3 Le = materials.m[tvLightMaterial(light)].emission;
    ivec3 nl;
    const vec3 q = tvRestirPoint(v, smp, nl);
    precise vec3 dd = q - r.o;
    d = dd;
    dist2 = dot(dd, dd);
    precise vec3 ld = dd / sqrt(dist2);
    const float cosL = -dot(ld, vec3(nl));
    const float cosS = dot(ld, r.ns);
    if (!(cosL > 0.0 && dot(ld, r.ng) > 0.0 && cosS > 0.0)) {
        return 0.0;
    }
    vec3 fr = r.albedo / float(TV_PI);
#ifndef TV_NO_SPEC
    if (r.spec) {
        fr = tvSpecularEval(r.B, r.ns, r.vv, ld);
    }
#endif
    c = fr * Le * (cosS * cosL / dist2);
    return tvLuminance(c);
}

// Shadow test of the sample: the emissive NEE's visibility rule (pt_common.hpp).
bool tvRestirVisible(TvFrameUniforms f, TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                     vec3 o, vec3 d, uint j, TvLightRef lights) {
    const ivec3 v = tvLightVoxel(lights.l[j]);
    const TvSceneHit sh = tvTraceScene(nodes, attrs, lod, rootLevel, f, o, d, 1.0 + 1e-3);
    const bool floorOn = lod.minCell > 1;
    return sh.hit.hit && sh.instance == 0u && (sh.hit.level == 0u || floorOn) &&
           tvRestirCellContains(sh.hit.voxel, 1 << int(sh.hit.level), v);
}

// Weighted reservoir sampling over reservoirs evaluated at the current pixel.
struct TvRestirAcc {
    uint light;
    uint smp;
    float phat;
    float wSum;
    float M;
};

TvRestirAcc tvRestirAccNew() {
    return TvRestirAcc(0u, 0u, 0.0, 0.0, 0.0);
}

// Adds reservoir r with confidence m; phat = its sample's target at the current pixel; u in [0, 1).
void tvRestirAccAdd(inout TvRestirAcc a, TvReservoir r, float m, float phat, float u) {
    a.M += m;
    const float w = phat * r.W * m;
    a.wSum += w;
    if (w > 0.0 && u * a.wSum < w) {
        a.light = r.light;
        a.smp = r.smp;
        a.phat = phat;
    }
}

#endif // TV_RESTIR_GLSL
