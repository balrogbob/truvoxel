// GLSL mirror of src/render/pt_common.hpp. Keep the two line-for-line in step: same operation
// order in every formula, names prefixed `tv`. Float temporaries that carry positions,
// directions or t values are `precise`, so the GPU does not reassociate them away from the CPU.
#ifndef TV_PT_COMMON_GLSL
#define TV_PT_COMMON_GLSL

#include "common/gpu_types.glsl"
#include "common/voxel_traverse.glsl"
#include "common/water_traverse.glsl"

#define TV_PI 3.14159265358979323846
#define TV_RAY_OFFSET (1.0 / 64.0)
// Lateral inset of ray origins from voxel edges (kEdgeInset in the C++ header).
#define TV_EDGE_INSET (1.0 / 128.0)
#define TV_RANDOMS_PER_BOUNCE 9u

// PCG-RXS-M-XS 32-bit hash (see the C++ header).
uint tvPcgHash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

struct TvRng {
    uint state;
};

TvRng tvRngForSample(uint px, uint py, uint sampleIndex, uint seed) {
    TvRng rng;
    rng.state = tvPcgHash(px ^ tvPcgHash(py ^ tvPcgHash(sampleIndex ^ tvPcgHash(seed))));
    return rng;
}

float tvRngNext(inout TvRng rng) {
    rng.state = rng.state * 747796405u + 2891336453u;
    // 24 random bits scaled by 2^-24: exact in float, in [0, 1).
    return float(tvPcgHash(rng.state) >> 8u) * (1.0 / 16777216.0);
}

float tvLuminance(vec3 c) {
    return c.x * 0.2126 + c.y * 0.7152 + c.z * 0.0722;
}

// Duff et al. 2017 orthonormal basis around unit n.
void tvOrthonormalBasis(vec3 n, out vec3 t, out vec3 bt) {
    float sgn = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (sgn + n.z);
    float b = n.x * n.y * a;
    t = vec3(1.0 + sgn * n.x * n.x * a, sgn * b, -sgn * n.x);
    bt = vec3(b, sgn + n.y * n.y * a, -n.y);
}

vec3 tvSampleCosineHemisphere(vec3 n, float u0, float u1) {
    vec3 t;
    vec3 bt;
    tvOrthonormalBasis(n, t, bt);
    precise float r = sqrt(u0);
    precise float phi = 2.0 * TV_PI * u1;
    precise float x = r * cos(phi);
    precise float y = r * sin(phi);
    float z = sqrt(max(0.0, 1.0 - u0));
    precise vec3 d = t * x + bt * y + n * z;
    return normalize(d);
}

vec3 tvSampleCone(vec3 axis, float cosMax, float u0, float u1) {
    vec3 t;
    vec3 bt;
    tvOrthonormalBasis(axis, t, bt);
    precise float cosT = 1.0 - u0 * (1.0 - cosMax);
    precise float sinT = sqrt(max(0.0, (1.0 - cosT) * (1.0 + cosT)));
    precise float phi = 2.0 * TV_PI * u1;
    precise vec3 d = t * (sinT * cos(phi)) + bt * (sinT * sin(phi)) + axis * cosT;
    return normalize(d);
}

float tvConePdf(float cosMax) {
    return 1.0 / (2.0 * TV_PI * (1.0 - cosMax));
}

vec3 tvSkyRadiance(TvFrameUniforms f, vec3 d) {
    if (d.y >= 0.0) {
        precise float a = sqrt(d.y);
        return f.skyHorizon * (1.0 - a) + f.skyZenith * a;
    }
    return f.skyGround;
}

vec3 tvPrimaryMissRadiance(TvFrameUniforms f, vec3 d) {
    vec3 sky = tvSkyRadiance(f, d);
    bool inSun = dot(d, f.sunDirection) >= f.sunCosAngle;
    return inSun ? sky + f.sunRadiance : sky;
}

// Half-precision store rule (render/denoise.hpp): 0 for a non-finite channel, else clamped to
// the half range. Every value written to an RGBA16F image or packed into half is passed
// through this.
vec3 tvHalfSafe(vec3 c) {
    vec3 r;
    for (int a = 0; a < 3; ++a) {
        r[a] = (isnan(c[a]) || isinf(c[a])) ? 0.0 : clamp(c[a], 0.0, 65504.0);
    }
    return r;
}

float tvMisPower(float a, float b) {
    float a2 = a * a;
    float b2 = b * b;
    float sum = a2 + b2;
    return sum > 0.0 ? a2 / sum : 0.0;
}

// Port of voxel::decodeNormal (src/voxel/format.cpp), as in shade.comp.
float tvSignNonNeg(float v) {
    return v >= 0.0 ? 1.0 : -1.0;
}

float tvClampUnit(float v) {
    return v < -1.0 ? -1.0 : (v > 1.0 ? 1.0 : v);
}

float tvDequantize(uint code) {
    return (float(code) - 128.0) / 127.0;
}

vec3 tvDecodeNormal(uint e) {
    if (e == 0u)
        return vec3(0.0);

    uint u = e & 0xFFu;
    uint v = (e >> 8) & 0xFFu;
    float x = tvClampUnit(tvDequantize(u));
    float y = tvClampUnit(tvDequantize(v));
    float z = 1.0 - abs(x) - abs(y);

    if (z < 0.0) {
        // Unfold the lower hemisphere.
        float ux = (1.0 - abs(y)) * tvSignNonNeg(x);
        float uy = (1.0 - abs(x)) * tvSignNonNeg(y);
        x = ux;
        y = uy;
    }

    vec3 n = vec3(x, y, z);
    float len = length(n);
    if (!(len > 0.0))
        return vec3(0.0, 0.0, 1.0);
    return n / len;
}

// stored: VoxelAttr normal (0 = none). faceNormal: the hit face normal (may be zero).
vec3 tvShadingNormal(uint stored, ivec3 faceNormal) {
    vec3 face = vec3(faceNormal);
    if (stored != 0u) {
        vec3 n = tvDecodeNormal(stored);
        if (dot(n, face) > 0.0)
            return n;
    }
    return face;
}

// Ray origin leaving the cell of `size` voxels at `voxel` (min corner) through faceNormal
// (pt_common.hpp, offsetFromFace). The face plane is voxel[a] + (n[a] > 0 ? size : 0); the other
// two axes are hitPoint's clamped to [lo + TV_EDGE_INSET, (lo + size) - TV_EDGE_INSET]. size 1
// gives the M4 values exactly.
vec3 tvOffsetFromFace(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, int size) {
    vec3 origin;
    for (int a = 0; a < 3; ++a) {
        float lo = float(voxel[a]);
        if (faceNormal[a] != 0) {
            float plane = float(voxel[a] + (faceNormal[a] > 0 ? size : 0));
            origin[a] = plane + float(faceNormal[a]) * float(TV_RAY_OFFSET);
        } else {
            origin[a] = min(max(hitPoint[a], lo + TV_EDGE_INSET), (lo + float(size)) - TV_EDGE_INSET);
        }
    }
    return origin;
}

// Writes the facing face normals to faces[0..count) and returns the count (0..3).
uint tvFacingFaces(ivec3 voxel, vec3 p, out ivec3 faces[3]) {
    uint count = 0u;
    for (int a = 0; a < 3; ++a) {
        ivec3 n = ivec3(0);
        if (p[a] < float(voxel[a])) {
            n[a] = -1;
        } else if (p[a] > float(voxel[a] + 1)) {
            n[a] = 1;
        } else {
            continue;
        }
        faces[count] = n;
        count++;
    }
    return count;
}

uint tvFacingFaceCount(ivec3 voxel, vec3 p) {
    ivec3 f[3];
    return tvFacingFaces(voxel, p, f);
}

// Outputs are written only when the function returns true.
bool tvSampleVoxelLight(ivec3 voxel, vec3 p, float u0, float u1, float u2, out vec3 point,
                        out ivec3 normal, out float pdfArea) {
    ivec3 faces[3];
    uint count = tvFacingFaces(voxel, p, faces);
    if (count == 0u)
        return false;
    uint k = min(uint(u0 * float(count)), count - 1u);
    ivec3 n = faces[k];

    // Face axis on its plane; the other two axes take (u1, u2) in increasing axis order.
    vec3 q;
    float us[2] = float[2](u1, u2);
    int next = 0;
    for (int a = 0; a < 3; ++a) {
        if (n[a] != 0) {
            q[a] = float(voxel[a] + (n[a] > 0 ? 1 : 0));
        } else {
            q[a] = float(voxel[a]) + us[next];
            next++;
        }
    }
    point = q;
    normal = n;
    pdfArea = 1.0 / float(count);
    return true;
}

uint tvAliasSelect(TvLightRef lights, uint count, float u0, float u1) {
    uint i = min(uint(u0 * float(count)), count - 1u);
    return u1 < lights.l[i].aliasProb ? i : lights.l[i].aliasIndex;
}

ivec3 tvLightVoxel(TvLight light) {
    return ivec3(int(light.voxelXY & 0xFFFFu), int(light.voxelXY >> 16),
                 int(light.voxelZMat & 0xFFFFu));
}

uint tvLightMaterial(TvLight light) {
    return light.voxelZMat >> 16;
}

// Surface of a hit (pt_common.hpp, Surface; the C++ surfaceOf). A hit is (lodLevel, id) with id
// = its surface id: level 0 is the VoxelAttr word, level > 0 the LodRecord index.
struct TvSurface {
    vec3 albedo;
    vec3 emission;
    uint storedNormal;
    uint material;
};

// voxel::LodRecord albedo: r | g << 10 | b << 20, each 10 bits; decode float(x) / 1023.0.
vec3 tvUnpackLodAlbedo(uint p) {
    return vec3(float(p & 1023u), float((p >> 10u) & 1023u), float((p >> 20u) & 1023u)) / 1023.0;
}

// voxel::LodRecord emission (RGB9E5): r | g << 9 | b << 18 | e << 27; channel = mantissa *
// 2^(e - 24), exact (ldexp).
vec3 tvUnpackRgb9e5(uint p) {
    const int e = int(p >> 27u) - 24;
    return vec3(ldexp(float(p & 511u), e),
                ldexp(float((p >> 9u) & 511u), e),
                ldexp(float((p >> 18u) & 511u), e));
}

TvSurface tvSurface(TvMaterialRef materials, TvLodRecordRef records, uint level, uint id) {
    TvSurface s;
    if (level == 0u) {
        const uint m = min(id & 0xFFFFu, TV_MAX_MATERIALS - 1u);
        s.albedo = materials.m[m].albedo;
        s.emission = materials.m[m].emission;
        s.storedNormal = id >> 16u;
        s.material = m;
    } else {
        const uvec4 r = records.r[id];
        s.albedo = tvUnpackLodAlbedo(r.x);
        s.emission = tvUnpackRgb9e5(r.y);
        s.storedNormal = r.z & 0xFFFFu;
        s.material = min(r.z >> 16u, TV_MAX_MATERIALS - 1u);
    }
    return s;
}

// Water (M10, the rules at the top of pt_common.hpp). Operation for operation with the C++ in
// pt_common.cpp (waterF0 .. waterTransmit).

// M10: at most this many water events per path (pt_common.hpp, "Bounces"). Water events do not
// count against maxBounces, so this cap bounds the loop. Must equal pt::kWaterEventCap.
#define TV_WATER_EVENT_CAP 2u

// True if a hit (instance 0, level 0, material id) is water in this frame (isWaterSurface).
bool tvWaterVis(TvFrameUniforms f, uvec4 v) {
    return f.waterMaterial != 0u && tvVisHit(v) && tvVisInstance(v) == 0u &&
           tvVisLodLevel(v) == 0u && (v.w & 0xFFFFu) == f.waterMaterial;
}

// ((1 - ior) / (1 + ior))^2 (waterF0).
float tvWaterF0(float ior) {
    precise float r = (1.0 - ior) / (1.0 + ior);
    return r * r;
}

// Schlick (waterFresnel): c = clamp(cosi, 0, 1), m = 1 - c, f0 + (1 - f0) * m5.
float tvWaterFresnel(float cosi, float f0) {
    const float c = clamp(cosi, 0.0, 1.0);
    const float m = 1.0 - c;
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return f0 + (1.0 - f0) * m5;
}

// d + 2 cosi n (waterReflect).
vec3 tvWaterReflect(vec3 d, vec3 n, float cosi) {
    precise vec3 r = d + n * (2.0 * cosi);
    return r;
}

// Refraction (waterRefract): k = 1 - eta^2 (1 - cosi^2) clamped at 0, normalize(eta d + (eta cosi - sqrt(k)) n).
vec3 tvWaterRefract(vec3 d, vec3 n, float cosi, float eta) {
    precise float k = 1.0 - eta * eta * (1.0 - cosi * cosi);
    precise float sq = sqrt(max(k, 0.0));
    precise vec3 t = d * eta + n * (eta * cosi - sq);
    return normalize(t);
}

// Water event origin (waterOffset): offsetFromFace(voxel, n, p, 1); refracted: the face axis
// moves by -2 TV_RAY_OFFSET along n.
vec3 tvWaterOffset(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, bool refracted) {
    vec3 o = tvOffsetFromFace(voxel, faceNormal, hitPoint, 1);
    if (refracted) {
        for (int a = 0; a < 3; ++a) {
            if (faceNormal[a] != 0)
                o[a] -= float(faceNormal[a]) * (2.0 * float(TV_RAY_OFFSET));
        }
    }
    return o;
}


// ---------------------------------------------------------------------------------------------
// Specular materials (M13b, the rules at the top of pt_common.hpp). Operation for operation with
// the C++ in pt_common.cpp; every float that carries a direction or a weight is `precise`.

#define TV_MIN_ALPHA 0.0025
#define TV_DIFFUSE_ROUGHNESS 0.7
#define TV_GLOSSY_ROUGHNESS 0.35
#define TV_GLASS_EVENT_CAP 8u
#define TV_GLASS_SHADOW_CAP 4u
#define TV_GLASS_MARCH_STEPS 512u
#define TV_ONE_MINUS_ULP 0.99999994   // 0x1.fffffep-1
#define TV_DIELECTRIC_F0 0.04

#define TV_BSDF_DIFFUSE 0u
#define TV_BSDF_SPECULAR 1u
#define TV_BSDF_GLASS 2u

struct TvBsdf {
    uint kind;
    vec3 albedo;
    float alpha;   // max(roughness^2, TV_MIN_ALPHA)
    float metallic;
    float ior;
    float roughness;   // the material's (the energy compensation table's coordinate)
};

// bsdfOf: glass iff transmission >= 0.5 and instance == 0 and lodLevel == 0 (on objects and in
// LOD cells a transmissive material is shaded opaque, metallic 0); diffuse iff not glass,
// metallic == 0 and roughness >= TV_DIFFUSE_ROUGHNESS (0.7); specular otherwise.
TvBsdf tvBsdfOf(TvMaterialRef materials, uint material, vec3 albedo, uint instance, uint lodLevel) {
    if (!TV_HAS_SPECULAR) {
        // No non-diffuse material in the table (FrameUniforms::hasSpecular): every surface is
        // Lambertian, no material load needed.
        return TvBsdf(TV_BSDF_DIFFUSE, albedo, 1.0, 0.0, 1.5, 1.0);
    }
    const float roughness = materials.m[material].roughness;
    float metallic = materials.m[material].metallic;
    const bool transmissive = materials.m[material].transmission >= 0.5;
    const bool glass = transmissive && instance == 0u && lodLevel == 0u;
    if (transmissive && !glass) {
        metallic = 0.0;
    }
    TvBsdf b;
    b.albedo = albedo;
    b.alpha = max(roughness * roughness, float(TV_MIN_ALPHA));
    b.roughness = roughness;
    b.metallic = metallic;
    b.ior = materials.m[material].ior;
    if (glass) {
        b.kind = TV_BSDF_GLASS;
    } else if (metallic == 0.0 && roughness >= float(TV_DIFFUSE_ROUGHNESS)) {
        b.kind = TV_BSDF_DIFFUSE;
    } else {
        b.kind = TV_BSDF_SPECULAR;
    }
    return b;
}

// Only the kind of tvBsdfOf (no albedo needed).
uint tvBsdfKind(TvMaterialRef materials, uint material, uint instance, uint lodLevel) {
    return tvBsdfOf(materials, material, vec3(0.0), instance, lodLevel).kind;
}

// surfaceClass: 0 diffuse, 1 water, 2 glossy, 3 sharp.
uint tvSurfaceClass(TvFrameUniforms f, TvMaterialRef materials, uint material, uint instance,
                    uint lodLevel) {
    if (instance == 0u && lodLevel == 0u && tvIsWaterMaterial(f, material)) {
        return 1u;
    }
    const uint kind = tvBsdfKind(materials, material, instance, lodLevel);
    if (kind == TV_BSDF_DIFFUSE) {
        return 0u;
    }
    if (kind == TV_BSDF_GLASS) {
        return 3u;
    }
    return materials.m[material].roughness >= float(TV_GLOSSY_ROUGHNESS) ? 2u : 3u;
}

// Class of a visibility texel (0 for a miss). `records` are the LodRecords of the texel's own
// frame (read at lodLevel > 0 only), f its frame's uniforms (the water material).
uint tvVisClass(TvFrameUniforms f, TvMaterialRef materials, TvLodRecordRef records, uvec4 v) {
    if (!tvVisHit(v)) {
        return 0u;
    }
    if (tvWaterVis(f, v)) {
        return 1u;
    }
    if (!TV_HAS_SPECULAR) {
        return 0u;   // no specular or glass material in the table: every other surface is diffuse
    }
    const uint inst = tvVisInstance(v);
    const uint lvl = tvVisLodLevel(v);
    uint material;
    if (lvl == 0u) {
        material = min(v.w & 0xFFFFu, TV_MAX_MATERIALS - 1u);
    } else {
        material = min(records.r[v.w].z >> 16u, TV_MAX_MATERIALS - 1u);
    }
    return tvSurfaceClass(f, materials, material, inst, lvl);
}

// Classes 1 (water) and 3 (sharp) demodulate and remodulate with albedo vec3(1).
vec3 tvDenoiseAlbedo(uint cls, vec3 albedo) {
    return (cls == 1u || cls == 3u) ? vec3(1.0) : albedo;
}

// Schlick per channel: c = clamp(cosTheta, 0, 1), k = 1 - c, k5 = (k * k) * (k * k) * k.
vec3 tvSchlick(float cosTheta, vec3 f0) {
    const float c = clamp(cosTheta, 0.0, 1.0);
    const float k = 1.0 - c;
    const float k5 = (k * k) * (k * k) * k;
    return f0 + (vec3(1.0) - f0) * k5;
}

// GGX / Trowbridge-Reitz.
float tvGgxD(float nh, float alpha) {
    precise float a2 = alpha * alpha;
    const float c = clamp(nh, 0.0, 1.0);
    precise float d = (1.0 - c * c) + (c * c) * a2;
    precise float r = a2 / (float(TV_PI) * d * d);
    return r;
}

// Smith Lambda for GGX.
float tvSmithLambda(float nx, float alpha) {
    const float c = clamp(nx, 1e-7, 1.0);
    precise float t2 = (1.0 - c * c) / (c * c);
    precise float r = (-1.0 + sqrt(1.0 + alpha * alpha * t2)) * 0.5;
    return r;
}

// Height-correlated Smith G2.
float tvSmithG2(float nl, float nv, float alpha) {
    precise float r = 1.0 / (1.0 + tvSmithLambda(nl, alpha) + tvSmithLambda(nv, alpha));
    return r;
}

float tvSmithG1(float nv, float alpha) {
    precise float r = 1.0 / (1.0 + tvSmithLambda(nv, alpha));
    return r;
}

// Visible-normal sample (Heitz 2018) in the frame tvOrthonormalBasis(n) = (t, bt, n).
vec3 tvSampleGgxVndf(vec3 n, vec3 v, float alpha, float u0, float u1) {
    vec3 t;
    vec3 bt;
    tvOrthonormalBasis(n, t, bt);
    const vec3 ve = vec3(dot(v, t), dot(v, bt), dot(v, n));
    const vec3 vh = normalize(vec3(alpha * ve.x, alpha * ve.y, ve.z));
    precise float len2 = vh.x * vh.x + vh.y * vh.y;
    vec3 T1 = vec3(1.0, 0.0, 0.0);
    if (len2 > 0.0) {
        T1 = vec3(-vh.y, vh.x, 0.0) / sqrt(len2);
    }
    const vec3 T2 = cross(vh, T1);
    precise float r = sqrt(u0);
    precise float phi = 2.0 * float(TV_PI) * u1;
    const float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    const float s = 0.5 * (1.0 + vh.z);
    t2 = (1.0 - s) * sqrt(1.0 - t1 * t1) + s * t2;
    precise vec3 nh = T1 * t1 + T2 * t2 + vh * sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2));
    const vec3 me = normalize(vec3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
    precise vec3 m = t * me.x + bt * me.y + n * me.z;
    precise vec3 l = m * (2.0 * dot(v, m)) - v;
    return normalize(l);
}

// Density of tvSampleGgxVndf for l.
float tvGgxPdf(vec3 n, vec3 v, vec3 l, float alpha) {
    const float nl = dot(n, l);
    const float nv = dot(n, v);
    if (nl <= 0.0 || nv <= 0.0) {
        return 0.0;
    }
    const vec3 h = normalize(l + v);
    precise float r = tvGgxD(dot(n, h), alpha) * tvSmithG1(nv, alpha) / (4.0 * nv);
    return r;
}

vec3 tvSpecularF0(TvBsdf b) {
    return vec3(float(TV_DIELECTRIC_F0) * (1.0 - b.metallic)) + b.albedo * b.metallic;
}

// GGX single-scattering directional albedo table (pt_common.hpp, ggxEss): 32 x 32 floats,
// row-major j * 32 + i, mu = max(i / 31, 1e-3), roughness = j / 31. The same file the C++
// includes.
const float kTvGgxEss[1024] = float[1024](
#include "common/ggx_ess.inc"
);

// Bilinear lookup of the table (pt_common.hpp, ggxEss).
float tvGgxEss(float nv, float roughness) {
    const float x = clamp(nv, 0.0, 1.0) * 31.0;
    const float y = clamp(roughness, 0.0, 1.0) * 31.0;
    const int i0 = min(int(x), 30);
    const int j0 = min(int(y), 30);
    const float fx = x - float(i0);
    const float fy = y - float(j0);
    const int b0 = j0 * 32 + i0;
    const int b1 = b0 + 32;
    precise float e0 = kTvGgxEss[b0] + (kTvGgxEss[b0 + 1] - kTvGgxEss[b0]) * fx;
    precise float e1 = kTvGgxEss[b1] + (kTvGgxEss[b1 + 1] - kTvGgxEss[b1]) * fx;
    precise float e = e0 + (e1 - e0) * fy;
    return e;
}

// The specular BSDF f(l) (0 if dot(n, l) <= 0 or dot(n, v) <= 0).
vec3 tvSpecularEval(TvBsdf b, vec3 n, vec3 v, vec3 l) {
    const float nl = dot(n, l);
    const float nv = dot(n, v);
    if (nl <= 0.0 || nv <= 0.0) {
        return vec3(0.0);
    }
    const vec3 F0 = tvSpecularF0(b);
    const vec3 Fv = tvSchlick(nv, F0);
    const vec3 h = normalize(l + v);
    precise float dg = tvGgxD(dot(n, h), b.alpha) * tvSmithG2(nl, nv, b.alpha);
    precise vec3 fSpec0 = (tvSchlick(dot(v, h), F0) * dg) / (4.0 * nl * nv);
    // Energy compensation: 1 + F0 (1 - E) / E.
    const float E = tvGgxEss(nv, b.roughness);
    precise float ratio = (1.0 - E) / E;
    precise vec3 fSpec = fSpec0 * (vec3(1.0) + F0 * ratio);
    precise vec3 fDiff = (1.0 - b.metallic) * b.albedo / float(TV_PI) * (vec3(1.0) - Fv);
    return fSpec + fDiff;
}

// pSpec: probability of the GGX lobe in the mixture.
float tvSpecularLobeProb(TvBsdf b, vec3 n, vec3 v) {
    const vec3 Fv = tvSchlick(dot(n, v), tvSpecularF0(b));
    const float wS = tvLuminance(Fv);
    const float wD = tvLuminance((1.0 - b.metallic) * b.albedo * (vec3(1.0) - Fv));
    return (wS + wD) > 0.0 ? wS / (wS + wD) : 1.0;
}

// Mixture pdf of direction l.
float tvSpecularPdf(TvBsdf b, vec3 n, vec3 v, vec3 l) {
    const float pSpec = tvSpecularLobeProb(b, n, v);
    return pSpec * tvGgxPdf(n, v, l, b.alpha) + (1.0 - pSpec) * max(dot(n, l), 0.0) / float(TV_PI);
}

// Exact unpolarized Fresnel for eta = n_incident / n_transmitted, cosi in [0, 1].
float tvFresnelDielectric(float cosi, float eta) {
    precise float s2 = eta * eta * (1.0 - cosi * cosi);
    if (s2 >= 1.0) {
        return 1.0;
    }
    precise float ct = sqrt(1.0 - s2);
    precise float rs = (eta * cosi - ct) / (eta * cosi + ct);
    precise float rp = (cosi - eta * ct) / (cosi + eta * ct);
    precise float r = 0.5 * (rs * rs + rp * rp);
    return r;
}

// Point lookup in a tree (TreeView::get, with the truncation told apart): found + attr, or
// truncated (the descent met a truncated node: nothing is stored below it), or neither (empty or
// outside).
struct TvTreeGet {
    bool found;
    uint attr;
    bool truncated;
};

TvTreeGet tvTreeGet(TvNodeRef nodes, TvAttrRef attrs, uint rootLevel, ivec3 p) {
    TvTreeGet r;
    r.found = false;
    r.attr = 0u;
    r.truncated = false;
    rootLevel = min(rootLevel, 8u);
    const int extentShift = 2 * int(rootLevel);
    if (any(lessThan(p, ivec3(0))) || any(greaterThanEqual(p, ivec3(1 << extentShift)))) {
        return r;
    }
    uint n = 0u;
    for (uint level = rootLevel; level > 1u; --level) {
        const uvec4 node = nodes.n[n];
        if ((node.w & TV_NODE_TRUNCATED) != 0u) {
            r.truncated = true;
            return r;
        }
        const int shift = 2 * (int(level) - 1);
        const uint i = uint((p.x >> shift) & 3) + 4u * uint((p.y >> shift) & 3) +
                       16u * uint((p.z >> shift) & 3);
        if (!tvMaskBit(node, i)) {
            return r;
        }
        n = node.z + tvMaskRank(node, i);
    }
    const uvec4 leaf = nodes.n[n];
    const uint i = uint(p.x & 3) + 4u * uint(p.y & 3) + 16u * uint(p.z & 3);
    if (!tvMaskBit(leaf, i)) {
        return r;
    }
    r.found = true;
    r.attr = attrs.a[leaf.z + tvMaskRank(leaf, i)];
    return r;
}

#define TV_MARCH_EXIT 0u
#define TV_MARCH_BLOCKED 1u
#define TV_MARCH_CAPPED 2u

struct TvGlassMarch {
    uint kind;
    ivec3 voxel;
    ivec3 nOut;
    vec3 point;
    float t;
    uint surface;   // Blocked by a voxel: its surface id (attr word); 0 otherwise
};

// Glass march (pt_common.hpp, glassMarch): Amanatides-Woo through the voxels of the tree from
// `origin` (inside voxel `start`) along `dir` (any length; t in units of dir).
TvGlassMarch tvGlassMarch(TvMaterialRef materials, TvNodeRef nodes, TvAttrRef attrs, uint rootLevel,
                          vec3 origin, vec3 dir, ivec3 start) {
    TvGlassMarch r;
    r.kind = TV_MARCH_CAPPED;
    r.voxel = ivec3(0);
    r.nOut = ivec3(0);
    r.point = vec3(0.0);
    r.t = 0.0;
    r.surface = 0u;

    ivec3 c = start;
    ivec3 stepDir = ivec3(0);
    vec3 tNext = vec3(3.0e38);
    vec3 tDelta = vec3(3.0e38);
    for (int a = 0; a < 3; ++a) {
        precise float da = dir[a];
        if (da > 0.0) {
            stepDir[a] = 1;
            precise float tn = (float(c[a] + 1) - origin[a]) / da;
            precise float td = 1.0 / da;
            tNext[a] = tn;
            tDelta[a] = td;
        } else if (da < 0.0) {
            stepDir[a] = -1;
            precise float tn = (float(c[a]) - origin[a]) / da;
            precise float td = -1.0 / da;
            tNext[a] = tn;
            tDelta[a] = td;
        }
    }
    for (uint it = 0u; it < TV_GLASS_MARCH_STEPS; ++it) {
        // The smallest next-boundary t (ties: x, then y, then z).
        int a = 0;
        if (tNext.y < tNext.x) {
            a = 1;
        }
        if (tNext[2] < tNext[a]) {
            a = 2;
        }
        const float t = tNext[a];
        if (!(t < 3.0e38)) {
            // No boundary ahead (a zero direction): never leaves.
            return r;
        }
        ivec3 nOut = ivec3(0);
        nOut[a] = stepDir[a];
        ivec3 cn = c;
        cn[a] += stepDir[a];
        const TvTreeGet g = tvTreeGet(nodes, attrs, rootLevel, cn);
        if (!g.found) {
            if (g.truncated) {
                r.kind = TV_MARCH_BLOCKED;
                r.voxel = c;
                r.nOut = ivec3(0);
                precise vec3 ptr = origin + dir * t;
                r.point = ptr;
                r.t = t;
                return r;
            }
            r.kind = TV_MARCH_EXIT;
            r.voxel = c;
            r.nOut = nOut;
            precise vec3 pt = origin + dir * t;
            r.point = pt;
            r.t = t;
            return r;
        }
        const uint m = min(g.attr & 0xFFFFu, TV_MAX_MATERIALS - 1u);
        if (!(materials.m[m].transmission >= 0.5)) {
            r.kind = TV_MARCH_BLOCKED;
            r.voxel = c;
            r.nOut = nOut;
            precise vec3 pb = origin + dir * t;
            r.point = pb;
            r.t = t;
            r.surface = g.attr;
            return r;
        }
        c = cn;
        precise float tn2 = tNext[a] + tDelta[a];
        tNext[a] = tn2;
    }
    return r;   // Capped
}

#endif // TV_PT_COMMON_GLSL
