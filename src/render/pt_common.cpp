#include "render/pt_common.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "core/log.hpp"
#include "voxel/format.hpp"

namespace tv::pt {

namespace {

// The directional-albedo table (pt_common.hpp, ggxEss): kGgxEssSize^2 floats, row-major
// j * N + i. The same file is included by pt_common.glsl.
constexpr float kGgxEssTable[kGgxEssSize * kGgxEssSize] = {
#include "../../shaders/common/ggx_ess.inc"
};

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

// ---- Specular materials (M13b) -------------------------------------------------------------

Bsdf bsdfOf(const GpuMaterial& material, vec3 albedo, uint32_t instance, uint32_t lodLevel) {
    Bsdf b;
    b.albedo = albedo;
    b.ior = material.ior;
    const float rough = material.roughness;
    b.alpha = std::max(rough * rough, kMinAlpha);
    b.roughness = rough;
    const bool transmissive = material.transmission >= 0.5f;
    if (transmissive && instance == 0u && lodLevel == 0u) {
        b.kind = BsdfKind::Glass;
        b.metallic = 0.0f;
        return b;
    }
    // Glass elsewhere is an opaque dielectric of the same roughness.
    b.metallic = transmissive ? 0.0f : material.metallic;
    b.kind = (b.metallic == 0.0f && rough >= kDiffuseRoughness) ? BsdfKind::Diffuse : BsdfKind::Specular;
    return b;
}

uint32_t surfaceClass(const FrameUniforms& frame, const GpuMaterial* materials, const Surface& s,
                      uint32_t instance, uint32_t lodLevel) {
    if (isWaterSurface(frame, instance, lodLevel, s.material))
        return 1u;
    if (frame.hasSpecular == 0u)
        return 0u; // no specular or glass material in the table (FrameUniforms::hasSpecular)
    const GpuMaterial& m = materials[s.material];
    const Bsdf b = bsdfOf(m, s.albedo, instance, lodLevel);
    if (b.kind == BsdfKind::Diffuse)
        return 0u;
    if (b.kind == BsdfKind::Glass)
        return 3u;
    return m.roughness >= kGlossyRoughness ? 2u : 3u;
}

vec3 schlick(float cosTheta, vec3 f0) {
    const float c = std::min(std::max(cosTheta, 0.0f), 1.0f);
    const float k = 1.0f - c;
    const float k5 = (k * k) * (k * k) * k;
    return f0 + (vec3(1.0f) - f0) * k5;
}

float ggxD(float nh, float alpha) {
    const float a2 = alpha * alpha;
    const float c = std::min(std::max(nh, 0.0f), 1.0f);
    const float d = (1.0f - c * c) + (c * c) * a2;
    return a2 / (kPi * d * d);
}

float smithLambda(float nx, float alpha) {
    const float c = std::min(std::max(nx, 1e-7f), 1.0f);
    const float t2 = (1.0f - c * c) / (c * c);
    return (-1.0f + std::sqrt(1.0f + alpha * alpha * t2)) * 0.5f;
}

float smithG2(float nl, float nv, float alpha) {
    return 1.0f / (1.0f + smithLambda(nl, alpha) + smithLambda(nv, alpha));
}

float smithG1(float nv, float alpha) {
    return 1.0f / (1.0f + smithLambda(nv, alpha));
}

vec3 sampleGgxVndf(vec3 n, vec3 v, float alpha, float u0, float u1) {
    vec3 t, bt;
    orthonormalBasis(n, t, bt);
    const vec3 ve(dot(v, t), dot(v, bt), dot(v, n));
    const vec3 vh = normalize(vec3(alpha * ve.x, alpha * ve.y, ve.z));
    const float len2 = vh.x * vh.x + vh.y * vh.y;
    const vec3 T1 = len2 > 0.0f ? vec3(-vh.y, vh.x, 0.0f) / std::sqrt(len2) : vec3(1.0f, 0.0f, 0.0f);
    const vec3 T2 = cross(vh, T1);
    const float r = std::sqrt(u0);
    const float phi = 2.0f * kPi * u1;
    const float t1 = r * std::cos(phi);
    float t2 = r * std::sin(phi);
    const float s = 0.5f * (1.0f + vh.z);
    t2 = (1.0f - s) * std::sqrt(1.0f - t1 * t1) + s * t2;
    const vec3 nh = T1 * t1 + T2 * t2 + vh * std::sqrt(std::max(0.0f, 1.0f - t1 * t1 - t2 * t2));
    const vec3 me = normalize(vec3(alpha * nh.x, alpha * nh.y, std::max(0.0f, nh.z)));
    const vec3 m = t * me.x + bt * me.y + n * me.z;
    return normalize(m * (2.0f * dot(v, m)) - v);
}

float ggxPdf(vec3 n, vec3 v, vec3 l, float alpha) {
    const float nl = dot(n, l);
    const float nv = dot(n, v);
    if (nl <= 0.0f || nv <= 0.0f)
        return 0.0f;
    const vec3 h = normalize(l + v);
    return ggxD(dot(n, h), alpha) * smithG1(nv, alpha) / (4.0f * nv);
}

namespace {
vec3 specularF0(const Bsdf& b) {
    return vec3(0.04f * (1.0f - b.metallic)) + b.albedo * b.metallic;
}
} // namespace

float ggxEss(float nv, float roughness) {
    constexpr int kN = int(kGgxEssSize);
    const float x = std::min(std::max(nv, 0.0f), 1.0f) * float(kN - 1);
    const float y = std::min(std::max(roughness, 0.0f), 1.0f) * float(kN - 1);
    const int i0 = std::min(int(x), kN - 2);
    const int j0 = std::min(int(y), kN - 2);
    const float fx = x - float(i0);
    const float fy = y - float(j0);
    const float* r0 = kGgxEssTable + j0 * kN;
    const float* r1 = r0 + kN;
    const float e0 = r0[i0] + (r0[i0 + 1] - r0[i0]) * fx;
    const float e1 = r1[i0] + (r1[i0 + 1] - r1[i0]) * fx;
    return e0 + (e1 - e0) * fy;
}

namespace {
// Gauss-Legendre nodes and weights on [-1, 1] (Newton iteration on the Legendre polynomial).
void gaussLegendre(int n, double* nodes, double* weights) {
    for (int i = 0; i < n; ++i) {
        double x = std::cos(3.14159265358979323846 * (double(i) + 0.75) / (double(n) + 0.5));
        double dp = 1.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = x;
            for (int k = 2; k <= n; ++k) {
                const double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / double(k);
                p0 = p1;
                p1 = p2;
            }
            dp = double(n) * (x * p1 - p0) / (x * x - 1.0);
            const double dx = p1 / dp;
            x -= dx;
            if (std::fabs(dx) < 1e-15)
                break;
        }
        nodes[i] = x;
        weights[i] = 2.0 / ((1.0 - x * x) * dp * dp);
    }
}
} // namespace

double computeGgxEss(double mu, double roughness) {
    // Integral over the microfacet normals h (dl = 4 (v.h) dh): E = integral of D(h) G2 (v.h) /
    // nv dh = integral over xi in (0, 1) of (1 / 2pi) integral over phi of G2 (v.h) / (nv c),
    // where xi is the GGX cdf of D (n.h) dh: tan^2(theta_h) = a^2 xi / (1 - xi), so
    // c = cos(theta_h) = sqrt((1 - xi) / (1 + (a^2 - 1) xi)). The peaked D is thus absorbed; the
    // visible part of the phi circle is cos(phi) > c0 (n.l > 0), integrated in closed range.
    const double alpha = std::max(roughness * roughness, double(kMinAlpha));
    const double a2 = alpha * alpha;
    const double nv = mu;
    const double sv = std::sqrt(std::max(0.0, 1.0 - nv * nv));
    const auto lambda = [alpha](double x) {
        const double c = std::min(std::max(x, 1e-12), 1.0);
        return (-1.0 + std::sqrt(1.0 + alpha * alpha * ((1.0 - c * c) / (c * c)))) * 0.5;
    };
    const double lamV = lambda(nv);
    constexpr int kXiGl = 4, kPhiGl = 24, kSegments = 1500;
    double xn[kXiGl], xw[kXiGl], pn[kPhiGl], pw[kPhiGl];
    gaussLegendre(kXiGl, xn, xw);
    gaussLegendre(kPhiGl, pn, pw);
    double sum = 0.0;
    for (int seg = 0; seg < kSegments; ++seg) {
        for (int q = 0; q < kXiGl; ++q) {
            const double xi = (double(seg) + 0.5 + 0.5 * xn[q]) / double(kSegments);
            const double wxi = 0.5 * xw[q] / double(kSegments);
            const double c2 = (1.0 - xi) / (1.0 + (a2 - 1.0) * xi);
            const double c = std::sqrt(c2);
            const double s = std::sqrt(std::max(0.0, 1.0 - c2));
            const double num = nv / (2.0 * c) - nv * c; // cos(phi) > (num) / (sv s)
            const double den = sv * s;
            double phiMax;
            if (den <= 0.0)
                phiMax = num < 0.0 ? 3.14159265358979323846 : 0.0;
            else {
                const double c0 = num / den;
                phiMax = c0 <= -1.0 ? 3.14159265358979323846
                         : c0 >= 1.0 ? 0.0
                                     : std::acos(c0);
            }
            if (phiMax <= 0.0)
                continue;
            double inner = 0.0;
            for (int k = 0; k < kPhiGl; ++k) {
                const double phi = 0.5 * phiMax * (pn[k] + 1.0);
                const double vh = nv * c + sv * s * std::cos(phi);
                const double nl = 2.0 * vh * c - nv;
                if (!(nl > 0.0))
                    continue;
                const double g2 = 1.0 / (1.0 + lambda(nl) + lamV);
                inner += pw[k] * g2 * vh / (nv * c);
            }
            inner *= 0.5 * phiMax;
            sum += wxi * inner / 3.14159265358979323846;
        }
    }
    return sum;
}

vec3 specularEval(const Bsdf& b, vec3 n, vec3 v, vec3 l) {
    const float nl = dot(n, l);
    const float nv = dot(n, v);
    if (nl <= 0.0f || nv <= 0.0f)
        return vec3{};
    const vec3 F0 = specularF0(b);
    const vec3 Fv = schlick(nv, F0);
    const vec3 h = normalize(l + v);
    const float dg = ggxD(dot(n, h), b.alpha) * smithG2(nl, nv, b.alpha);
    vec3 fSpec = (schlick(dot(v, h), F0) * dg) / (4.0f * nl * nv);
    // Energy compensation: 1 + F0 (1 - E) / E.
    const float E = ggxEss(nv, b.roughness);
    const float ratio = (1.0f - E) / E;
    fSpec = fSpec * (vec3(1.0f) + F0 * ratio);
    const vec3 fDiff = (b.albedo * (1.0f - b.metallic)) / kPi * (vec3(1.0f) - Fv);
    return fSpec + fDiff;
}

float specularLobeProb(const Bsdf& b, vec3 n, vec3 v) {
    const vec3 Fv = schlick(dot(n, v), specularF0(b));
    const float wS = luminance(Fv);
    const float wD = luminance((b.albedo * (1.0f - b.metallic)) * (vec3(1.0f) - Fv));
    return wS + wD > 0.0f ? wS / (wS + wD) : 1.0f;
}

float specularPdf(const Bsdf& b, vec3 n, vec3 v, vec3 l) {
    const float pSpec = specularLobeProb(b, n, v);
    return pSpec * ggxPdf(n, v, l, b.alpha) + (1.0f - pSpec) * std::max(dot(n, l), 0.0f) / kPi;
}

float fresnelDielectric(float cosi, float eta) {
    const float s2 = (eta * eta) * (1.0f - cosi * cosi);
    if (s2 >= 1.0f)
        return 1.0f;
    const float ct = std::sqrt(1.0f - s2);
    const float rs = (eta * cosi - ct) / (eta * cosi + ct);
    const float rp = (cosi - eta * ct) / (cosi + eta * ct);
    return 0.5f * (rs * rs + rp * rp);
}

namespace {

enum class Cell { Empty, Solid, Truncated };

// The voxel at p for the march: TreeView::get, except that a descent through a truncated node
// reports Truncated (the march is Blocked there) instead of empty.
Cell cellAt(voxel::TreeView tree, ivec3 p, voxel::VoxelAttr& attr) {
    if (!tree.contains(p) || tree.nodes.empty())
        return Cell::Empty;
    uint32_t n = 0;
    for (uint32_t level = tree.rootLevel; level > 1; --level) {
        if (voxel::isTruncated(tree.nodes[n]))
            return Cell::Truncated;
        const uint64_t m = tree.nodes[n].mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const uint32_t i = voxel::childIndex(
            ivec3((p.x >> shift) & 3, (p.y >> shift) & 3, (p.z >> shift) & 3));
        if (((m >> i) & 1u) == 0)
            return Cell::Empty;
        n = tree.nodes[n].childBase + voxel::rankBelow(m, i);
    }
    const uint64_t m = tree.nodes[n].mask();
    const uint32_t i = voxel::childIndex(ivec3(p.x & 3, p.y & 3, p.z & 3));
    if (((m >> i) & 1u) == 0)
        return Cell::Empty;
    attr = tree.attrs[tree.nodes[n].childBase + voxel::rankBelow(m, i)];
    return Cell::Solid;
}

} // namespace

GlassMarch glassMarch(const GpuMaterial* materials, voxel::TreeView tree, vec3 origin, vec3 dir,
                      ivec3 start) {
    GlassMarch r;
    ivec3 c = start;
    ivec3 step{};
    float tNext[3];
    float tDelta[3];
    const float inf = std::numeric_limits<float>::infinity();
    for (int a = 0; a < 3; ++a) {
        if (dir[a] > 0.0f) {
            step[a] = 1;
            tNext[a] = (static_cast<float>(c[a] + 1) - origin[a]) / dir[a];
            tDelta[a] = 1.0f / dir[a];
        } else if (dir[a] < 0.0f) {
            step[a] = -1;
            tNext[a] = (static_cast<float>(c[a]) - origin[a]) / dir[a];
            tDelta[a] = -1.0f / dir[a];
        } else {
            step[a] = 0;
            tNext[a] = inf;
            tDelta[a] = inf;
        }
    }
    for (uint32_t i = 0; i < kGlassMarchSteps; ++i) {
        int a = 2;
        if (tNext[0] <= tNext[1] && tNext[0] <= tNext[2])
            a = 0;
        else if (tNext[1] <= tNext[2])
            a = 1;
        const float t = tNext[a];
        if (!(t < inf)) { // a zero direction: the march never leaves
            r.kind = MarchKind::Capped;
            return r;
        }
        ivec3 nOut{};
        nOut[a] = step[a];
        ivec3 c2 = c;
        c2[a] += step[a];
        voxel::VoxelAttr attr{};
        const Cell cell = cellAt(tree, c2, attr);
        if (cell == Cell::Empty) {
            r.kind = MarchKind::Exit;
            r.voxel = c;
            r.nOut = nOut;
            r.point = origin + dir * t;
            r.t = t;
            return r;
        }
        if (cell == Cell::Truncated) {
            r.kind = MarchKind::Blocked;
            r.voxel = c;
            r.nOut = ivec3{};
            r.point = origin + dir * t;
            r.t = t;
            return r;
        }
        const uint32_t m = std::min(uint32_t(attr.material), uint32_t(kMaxMaterials - 1));
        if (!(materials[m].transmission >= 0.5f)) {
            r.kind = MarchKind::Blocked;
            r.voxel = c;
            r.nOut = nOut;
            r.point = origin + dir * t;
            r.t = t;
            r.surface = surfaceId(0, 0, attr);
            return r;
        }
        c = c2;
        tNext[a] += tDelta[a];
    }
    r.kind = MarchKind::Capped;
    return r;
}

} // namespace tv::pt
