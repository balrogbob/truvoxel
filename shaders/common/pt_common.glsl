// GLSL mirror of src/render/pt_common.hpp. Keep the two line-for-line in step: same operation
// order in every formula, names prefixed `tv`. Float temporaries that carry positions,
// directions or t values are `precise`, so the GPU does not reassociate them away from the CPU.
#ifndef TV_PT_COMMON_GLSL
#define TV_PT_COMMON_GLSL

#include "common/gpu_types.glsl"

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

// Albedo used to demodulate and remodulate a visibility texel: vec3(1) for water (denoiser).
vec3 tvDenoiseAlbedo(TvFrameUniforms f, uvec4 v, vec3 albedo) {
    return tvWaterVis(f, v) ? vec3(1.0) : albedo;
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

#endif // TV_PT_COMMON_GLSL
