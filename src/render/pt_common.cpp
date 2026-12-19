#include "render/pt_common.hpp"

#include <algorithm>
#include <cmath>

#include "core/log.hpp"
#include "voxel/format.hpp"

namespace tv::pt {

namespace {

// mix(x, y, a) as GLSL defines it: x * (1 - a) + y * a (same expression on both sides).
vec3 mix3(vec3 x, vec3 y, float a) {
    return x * (1.0f - a) + y * a;
}

} // namespace

uint32_t pcgHash(uint32_t v) {
    const uint32_t state = v * 747796405u + 2891336453u;
    const uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

Rng rngForSample(uint32_t px, uint32_t py, uint32_t sampleIndex, uint32_t seed) {
    Rng rng;
    rng.state = pcgHash(px ^ pcgHash(py ^ pcgHash(sampleIndex ^ pcgHash(seed))));
    return rng;
}

float rngNext(Rng& rng) {
    rng.state = rng.state * 747796405u + 2891336453u;
    // 24 random bits scaled by 2^-24: exact in float, and in [0, 1).
    return static_cast<float>(pcgHash(rng.state) >> 8u) * (1.0f / 16777216.0f);
}

float luminance(vec3 c) {
    return c.x * 0.2126f + c.y * 0.7152f + c.z * 0.0722f;
}

void orthonormalBasis(vec3 n, vec3& t, vec3& bt) {
    const float sign = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sign + n.z);
    const float b = n.x * n.y * a;
    t = vec3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    bt = vec3(b, sign + n.y * n.y * a, -n.y);
}

vec3 sampleCosineHemisphere(vec3 n, float u0, float u1) {
    vec3 t, bt;
    orthonormalBasis(n, t, bt);
    const float r = std::sqrt(u0);
    const float phi = 2.0f * kPi * u1;
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u0));
    return normalize(t * x + bt * y + n * z);
}

vec3 sampleCone(vec3 axis, float cosMax, float u0, float u1) {
    vec3 t, bt;
    orthonormalBasis(axis, t, bt);
    const float cosT = 1.0f - u0 * (1.0f - cosMax);
    // Factored form: 1 - cosT^2 cancels badly for small cones, (1 - cosT)(1 + cosT) does not.
    const float sinT = std::sqrt(std::max(0.0f, (1.0f - cosT) * (1.0f + cosT)));
    const float phi = 2.0f * kPi * u1;
    return normalize(t * (sinT * std::cos(phi)) + bt * (sinT * std::sin(phi)) + axis * cosT);
}

float conePdf(float cosMax) {
    return 1.0f / (2.0f * kPi * (1.0f - cosMax));
}

vec3 skyRadiance(const FrameUniforms& frame, vec3 d) {
    if (d.y >= 0.0f)
        return mix3(frame.skyHorizon, frame.skyZenith, std::sqrt(d.y));
    return frame.skyGround;
}

vec3 primaryMissRadiance(const FrameUniforms& frame, vec3 d) {
    const vec3 sky = skyRadiance(frame, d);
    const bool inSun = dot(d, frame.sunDirection) >= frame.sunCosAngle;
    return inSun ? sky + frame.sunRadiance : sky;
}

float misPower(float a, float b) {
    const float a2 = a * a;
    const float b2 = b * b;
    const float sum = a2 + b2;
    return sum > 0.0f ? a2 / sum : 0.0f;
}

vec3 shadingNormal(uint16_t storedNormal, ivec3 faceNormal) {
    const vec3 face(faceNormal);
    if (storedNormal != 0) {
        const vec3 n = voxel::decodeNormal(storedNormal);
        if (dot(n, face) > 0.0f)
            return n;
    }
    return face;
}

vec3 offsetFromFace(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, int32_t size) {
    vec3 origin;
    for (int a = 0; a < 3; ++a) {
        const float lo = static_cast<float>(voxel[a]);
        if (faceNormal[a] != 0) {
            const float plane = static_cast<float>(voxel[a] + (faceNormal[a] > 0 ? size : 0));
            origin[a] = plane + static_cast<float>(faceNormal[a]) * kRayOffset;
        } else {
            origin[a] = std::min(std::max(hitPoint[a], lo + kEdgeInset),
                                 (lo + static_cast<float>(size)) - kEdgeInset);
        }
    }
    return origin;
}

uint32_t facingFaces(ivec3 voxel, vec3 p, ivec3 faces[3]) {
    uint32_t count = 0;
    for (int a = 0; a < 3; ++a) {
        ivec3 n{};
        if (p[a] < static_cast<float>(voxel[a])) {
            n[a] = -1;
        } else if (p[a] > static_cast<float>(voxel[a] + 1)) {
            n[a] = 1;
        } else {
            continue;
        }
        faces[count++] = n;
    }
    return count;
}

bool sampleVoxelLight(ivec3 voxel, vec3 p, float u0, float u1, float u2, vec3& point,
                      ivec3& normal, float& pdfArea) {
    ivec3 faces[3];
    const uint32_t count = facingFaces(voxel, p, faces);
    if (count == 0)
        return false;
    const uint32_t k = std::min(static_cast<uint32_t>(u0 * static_cast<float>(count)), count - 1);
    const ivec3 n = faces[k];

    // Face axis on the plane; the other two axes take (u1, u2) in increasing axis order.
    vec3 q;
    const float us[2] = {u1, u2};
    int next = 0;
    for (int a = 0; a < 3; ++a) {
        if (n[a] != 0) {
            q[a] = static_cast<float>(voxel[a] + (n[a] > 0 ? 1 : 0));
        } else {
            q[a] = static_cast<float>(voxel[a]) + us[next++];
        }
    }
    point = q;
    normal = n;
    pdfArea = 1.0f / static_cast<float>(count);
    return true;
}

uint32_t aliasSelect(const GpuLight* lights, uint32_t count, float u0, float u1) {
    TV_ASSERT(count > 0, "aliasSelect on an empty light list");
    const uint32_t i =
        std::min(static_cast<uint32_t>(u0 * static_cast<float>(count)), count - 1);
    return u1 < lights[i].aliasProb ? i : lights[i].aliasIndex;
}

Surface surfaceOf(const GpuMaterial* materials, const voxel::LodRecord* records,
                  uint32_t lodLevel, uint32_t id) {
    Surface s;
    if (lodLevel == 0) {
        const uint32_t m = std::min(id & 0xFFFFu, uint32_t(kMaxMaterials - 1));
        s.albedo = materials[m].albedo;
        s.emission = materials[m].emission;
        s.storedNormal = static_cast<uint16_t>(id >> 16);
        s.material = static_cast<uint16_t>(m);
        return s;
    }
    const voxel::LodRecord& r = records[id];
    s.albedo = voxel::unpackLodAlbedo(r.albedo);
    s.emission = voxel::unpackRgb9e5(r.emission);
    s.storedNormal = static_cast<uint16_t>(r.normalMaterial & 0xFFFFu);
    s.material = static_cast<uint16_t>(std::min(r.normalMaterial >> 16, uint32_t(kMaxMaterials - 1)));
    return s;
}

uint32_t surfaceId(uint32_t lodLevel, uint32_t lodRecord, voxel::VoxelAttr attr) {
    return lodLevel > 0 ? lodRecord : uint32_t(attr.material) | (uint32_t(attr.normal) << 16);
}

ivec3 lightVoxel(const GpuLight& light) {
    return ivec3(static_cast<int32_t>(light.voxelXY & 0xFFFFu),
                 static_cast<int32_t>(light.voxelXY >> 16),
                 static_cast<int32_t>(light.voxelZMat & 0xFFFFu));
}

uint16_t lightMaterial(const GpuLight& light) {
    return static_cast<uint16_t>(light.voxelZMat >> 16);
}

bool isWaterSurface(const FrameUniforms& frame, uint32_t instance, uint32_t lodLevel,
                    uint16_t material) {
    return frame.waterMaterial != 0u && instance == 0u && lodLevel == 0u &&
           uint32_t(material) == frame.waterMaterial;
}

float waterF0(float ior) {
    const float r = (1.0f - ior) / (1.0f + ior);
    return r * r;
}

float waterFresnel(float cosi, float f0) {
    const float c = std::min(std::max(cosi, 0.0f), 1.0f);
    const float m = 1.0f - c;
    const float m2 = m * m;
    const float m5 = m2 * m2 * m;
    return f0 + (1.0f - f0) * m5;
}

vec3 waterReflect(vec3 d, vec3 n, float cosi) {
    return d + n * (2.0f * cosi);
}

vec3 waterRefract(vec3 d, vec3 n, float cosi, float eta) {
    const float k = 1.0f - eta * eta * (1.0f - cosi * cosi);
    const float sq = std::sqrt(std::max(k, 0.0f));
    const vec3 t = d * eta + n * (eta * cosi - sq);
    return normalize(t);
}

vec3 waterOffset(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, bool refracted) {
    vec3 o = offsetFromFace(voxel, faceNormal, hitPoint, 1);
    if (refracted) {
        for (int a = 0; a < 3; ++a) {
            if (faceNormal[a] != 0)
                o[a] -= static_cast<float>(faceNormal[a]) * (2.0f * kRayOffset);
        }
    }
    return o;
}

vec3 waterTransmit(const voxel::WaterSurface* water, vec3 origin, vec3 dir, float t) {
    if (water == nullptr || water->empty())
        return vec3(1.0f);
    return voxel::waterTransmittance(*water, origin, dir, t);
}

} // namespace tv::pt
