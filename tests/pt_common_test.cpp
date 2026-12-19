// Tests for the path tracer's shared estimator helpers (render/pt_common) and the emissive
// light list (render/light_list): RNG, sampling, sky, MIS, shading normals, face geometry and
// the alias table.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/pt_common.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace {

using tv::FrameUniforms;
using tv::GpuLight;
using tv::GpuMaterial;
using tv::ivec3;
using tv::kMaxMaterials;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
namespace pt = tv::pt;

// Test material ids (the world's lamp and furnace materials are not needed here).
constexpr uint16_t kGreyMat = 1;
constexpr uint16_t kLampA = 7;    // luminance 1.0
constexpr uint16_t kLampB = 11;   // luminance 2.0
constexpr uint16_t kLampC = 12;   // luminance 0.5

bool near(float a, float b, float tol = 1e-5f) {
    return std::fabs(a - b) <= tol;
}
bool near(vec3 a, vec3 b, float tol = 1e-5f) {
    return near(a.x, b.x, tol) && near(a.y, b.y, tol) && near(a.z, b.z, tol);
}

std::array<GpuMaterial, kMaxMaterials> makeMaterials() {
    std::array<GpuMaterial, kMaxMaterials> m{};
    m[kGreyMat].albedo = vec3(0.5f);
    m[kLampA].emission = vec3(1.0f);
    m[kLampB].emission = vec3(2.0f);
    m[kLampC].emission = vec3(0.5f);
    return m;
}

// Key of a voxel for the expected-set comparison.
uint64_t keyOf(ivec3 v) {
    return tv::voxelKey(v);
}

} // namespace

// Values computed independently with a Python snippet (same formula, 32-bit arithmetic).
TV_TEST(pt_pcg_hash_known_values) {
    TV_CHECK_EQ(pt::pcgHash(0u), 129708002u);
    TV_CHECK_EQ(pt::pcgHash(1u), 2831084092u);
    TV_CHECK_EQ(pt::pcgHash(2u), 2055130248u);
    TV_CHECK_EQ(pt::pcgHash(0x12345678u), 2572358369u);
    TV_CHECK_EQ(pt::pcgHash(0xFFFFFFFFu), 3861530882u);
    TV_CHECK_EQ(pt::pcgHash(42u), 1223963391u);
}

TV_TEST(pt_rng_range_and_mean) {
    pt::Rng rng = pt::rngForSample(3, 7, 11, 0);
    double sum = 0.0;
    bool inRange = true;
    const int n = 200000;
    for (int i = 0; i < n; ++i) {
        const float u = pt::rngNext(rng);
        inRange = inRange && u >= 0.0f && u < 1.0f;
        sum += u;
    }
    TV_CHECK(inRange);
    TV_CHECK(std::fabs(sum / n - 0.5) < 0.005);
}

TV_TEST(pt_rng_streams_differ) {
    pt::Rng a = pt::rngForSample(10, 20, 0, 0);
    pt::Rng b = pt::rngForSample(10, 20, 1, 0);
    pt::Rng c = pt::rngForSample(10, 20, 0, 1);
    TV_CHECK(pt::rngNext(a) != pt::rngNext(b));
    TV_CHECK(pt::rngNext(a) != pt::rngNext(c));
}

TV_TEST(pt_luminance_weights) {
    TV_CHECK(near(pt::luminance(vec3(1.0f, 1.0f, 1.0f)), 1.0f, 1e-6f));
    TV_CHECK(near(pt::luminance(vec3(1.0f, 0.0f, 0.0f)), 0.2126f, 1e-6f));
    TV_CHECK(near(pt::luminance(vec3(0.0f, 1.0f, 0.0f)), 0.7152f, 1e-6f));
    TV_CHECK(near(pt::luminance(vec3(0.0f, 0.0f, 1.0f)), 0.0722f, 1e-6f));
}

TV_TEST(pt_orthonormal_basis) {
    const std::array<vec3, 6> axes = {vec3(0, 0, 1),  vec3(0, 0, -1), vec3(1, 0, 0),
                                      vec3(-1, 0, 0), vec3(0, 1, 0),  vec3(0, -1, 0)};
    for (const vec3& n : axes) {
        vec3 t, bt;
        pt::orthonormalBasis(n, t, bt);
        TV_CHECK(near(tv::length(t), 1.0f, 1e-5f));
        TV_CHECK(near(tv::length(bt), 1.0f, 1e-5f));
        TV_CHECK(near(tv::dot(t, bt), 0.0f, 1e-5f));
        TV_CHECK(near(tv::dot(t, n), 0.0f, 1e-5f));
        TV_CHECK(near(tv::dot(bt, n), 0.0f, 1e-5f));
    }
    pt::Rng rng = pt::rngForSample(1, 2, 3, 4);
    for (int i = 0; i < 1000; ++i) {
        const float z = 2.0f * pt::rngNext(rng) - 1.0f;
        const float phi = 2.0f * pt::kPi * pt::rngNext(rng);
        const float r = std::sqrt(1.0f - z * z);
        const vec3 n(r * std::cos(phi), r * std::sin(phi), z);
        vec3 t, bt;
        pt::orthonormalBasis(n, t, bt);
        TV_CHECK(near(tv::length(t), 1.0f, 1e-4f));
        TV_CHECK(near(tv::length(bt), 1.0f, 1e-4f));
        TV_CHECK(near(tv::dot(t, bt), 0.0f, 1e-4f));
        TV_CHECK(near(tv::dot(t, n), 0.0f, 1e-4f));
        TV_CHECK(near(tv::dot(bt, n), 0.0f, 1e-4f));
    }
}

TV_TEST(pt_cosine_sampling) {
    const vec3 n = tv::normalize(vec3(0.2f, 0.5f, -0.7f));
    pt::Rng rng = pt::rngForSample(5, 6, 7, 8);
    const int count = 1000000;
    double invPdfSum = 0.0;
    double cosSum = 0.0;
    bool unitAndHemisphere = true;
    for (int i = 0; i < count; ++i) {
        const float u0 = pt::rngNext(rng);
        const float u1 = pt::rngNext(rng);
        const vec3 d = pt::sampleCosineHemisphere(n, u0, u1);
        unitAndHemisphere = unitAndHemisphere && std::fabs(tv::length(d) - 1.0f) < 1e-4f &&
                            tv::dot(d, n) >= -1e-5f;
        const float c = tv::dot(d, n);
        cosSum += c;
        // pdf = cos / pi; E over the hemisphere of 1/pdf integrates to the solid angle 2 pi.
        if (c > 1e-6f)
            invPdfSum += pt::kPi / c;
    }
    TV_CHECK(unitAndHemisphere);
    TV_CHECK(std::fabs(invPdfSum / count - 2.0 * pt::kPi) < 0.03 * 2.0 * pt::kPi);
    TV_CHECK(std::fabs(cosSum / count - 2.0 / 3.0) < 0.005);
}

TV_TEST(pt_cone_sampling) {
    const vec3 axis = tv::normalize(vec3(0.4f, 0.9f, -0.1f));
    const float cosMax = std::cos(0.1f);
    pt::Rng rng = pt::rngForSample(9, 9, 9, 9);
    const int count = 200000;
    double cosSum = 0.0;
    bool inside = true;
    for (int i = 0; i < count; ++i) {
        const vec3 d = pt::sampleCone(axis, cosMax, pt::rngNext(rng), pt::rngNext(rng));
        const float c = tv::dot(d, axis);
        inside = inside && c >= cosMax - 1e-5f && std::fabs(tv::length(d) - 1.0f) < 1e-4f;
        cosSum += c;
    }
    TV_CHECK(inside);
    TV_CHECK(std::fabs(cosSum / count - (1.0 + cosMax) / 2.0) < 0.002);

    // The pdf integrates to one over the cone: pdf * solid angle 2 pi (1 - cosMax).
    for (float cm : {0.999f, 0.9f, 0.0f}) {
        TV_CHECK(near(pt::conePdf(cm) * 2.0f * pt::kPi * (1.0f - cm), 1.0f, 1e-5f));
    }
}

// Small cone (radius 0.002): the factored sin^2 keeps the mean sin^2 of the samples accurate.
// Analytically, cosT is uniform on [cosMax, 1], so E[sin^2] = 1 - (1 + c + c^2) / 3 =
// (1 - c)(2 + c) / 3 with c = cosMax exactly as stored in float.
TV_TEST(pt_cone_sampling_small_radius) {
    const vec3 axis = tv::normalize(vec3(-0.3f, 0.5f, 0.8f));
    const float cosMax = std::cos(0.002f);
    const double c = double(cosMax);
    const double expectedSin2 = (1.0 - c) * (2.0 + c) / 3.0;
    pt::Rng rng = pt::rngForSample(3, 1, 4, 1);
    const int count = 1000000;
    double sin2Sum = 0.0;
    for (int i = 0; i < count; ++i) {
        const vec3 d = pt::sampleCone(axis, cosMax, pt::rngNext(rng), pt::rngNext(rng));
        // sin^2 from the cross product: 1 - dot^2 would cancel to zero in float.
        const double dx = double(d.x), dy = double(d.y), dz = double(d.z);
        const double ax = double(axis.x), ay = double(axis.y), az = double(axis.z);
        const double cx = dy * az - dz * ay;
        const double cy = dz * ax - dx * az;
        const double cz = dx * ay - dy * ax;
        sin2Sum += cx * cx + cy * cy + cz * cz;
    }
    const double mean = sin2Sum / count;
    std::printf("    small cone: mean sin^2 %.4e analytic %.4e rel err %.3g\n", mean,
                expectedSin2, std::fabs(mean / expectedSin2 - 1.0));
    TV_CHECK(std::fabs(mean / expectedSin2 - 1.0) < 0.01);
}

TV_TEST(pt_sky_and_primary_miss) {
    FrameUniforms f{};
    f.skyHorizon = vec3(1.0f, 0.0f, 0.0f);
    f.skyZenith = vec3(0.0f, 0.0f, 1.0f);
    f.skyGround = vec3(0.1f, 0.1f, 0.1f);
    f.sunDirection = tv::normalize(vec3(0.3f, 0.8f, 0.5f));
    f.sunRadiance = vec3(100.0f, 100.0f, 100.0f);
    f.sunCosAngle = std::cos(0.01f);

    TV_CHECK(near(pt::skyRadiance(f, vec3(1, 0, 0)), vec3(1, 0, 0)));   // horizon
    TV_CHECK(near(pt::skyRadiance(f, vec3(0, 1, 0)), vec3(0, 0, 1)));   // zenith
    TV_CHECK(near(pt::skyRadiance(f, vec3(0, -1, 0)), vec3(0.1f)));     // ground
    TV_CHECK(near(pt::skyRadiance(f, vec3(0, -0.2f, 0.9798f)), vec3(0.1f)));
    // d.y = 0.25: sqrt = 0.5, so the mix is halfway.
    TV_CHECK(near(pt::skyRadiance(f, vec3(0.968246f, 0.25f, 0.0f)), vec3(0.5f, 0.0f, 0.5f), 1e-5f));

    // Primary miss inside the sun disk adds the sun; outside it does not.
    const vec3 inDisk = f.sunDirection;
    TV_CHECK(near(pt::primaryMissRadiance(f, inDisk),
                  pt::skyRadiance(f, inDisk) + f.sunRadiance, 1e-3f));
    const vec3 away = tv::normalize(vec3(-0.8f, 0.2f, 0.1f));
    TV_CHECK(near(pt::primaryMissRadiance(f, away), pt::skyRadiance(f, away)));
}

TV_TEST(pt_mis_power) {
    TV_CHECK(near(pt::misPower(1.0f, 1.0f), 0.5f));
    TV_CHECK(near(pt::misPower(2.0f, 0.0f), 1.0f));
    TV_CHECK(near(pt::misPower(0.0f, 3.0f), 0.0f));
    TV_CHECK(near(pt::misPower(0.0f, 0.0f), 0.0f));
    TV_CHECK(near(pt::misPower(1.0f, 3.0f), 0.1f));
}

TV_TEST(pt_shading_normal) {
    // No stored normal: the face normal.
    TV_CHECK(near(pt::shadingNormal(0, ivec3(0, 1, 0)), vec3(0, 1, 0)));
    // A stored normal pointing away from the face is ignored.
    const uint16_t away = tv::voxel::encodeNormal(vec3(0.0f, -1.0f, 0.0f));
    TV_CHECK(near(pt::shadingNormal(away, ivec3(0, 1, 0)), vec3(0, 1, 0)));
    // A stored normal on the face's side is used (decoded, so only approximately equal).
    const vec3 tilted = tv::normalize(vec3(0.6f, 0.8f, 0.0f));
    const uint16_t good = tv::voxel::encodeNormal(tilted);
    TV_CHECK(near(pt::shadingNormal(good, ivec3(0, 1, 0)), tilted, 0.02f));
}

TV_TEST(pt_offset_from_face) {
    const ivec3 v(2, 3, 4);
    const vec3 hit(2.3f, 3.6f, 4.8f);
    const float eps = 1.0f / 64.0f;
    const std::array<ivec3, 6> faces = {ivec3(1, 0, 0),  ivec3(-1, 0, 0), ivec3(0, 1, 0),
                                        ivec3(0, -1, 0), ivec3(0, 0, 1),  ivec3(0, 0, -1)};
    for (const ivec3& n : faces) {
        const vec3 o = pt::offsetFromFace(v, n, hit);
        for (int a = 0; a < 3; ++a) {
            if (n[a] != 0) {
                const float plane = static_cast<float>(v[a] + (n[a] > 0 ? 1 : 0));
                TV_CHECK(near(o[a], plane + static_cast<float>(n[a]) * eps, 1e-6f));
            } else {
                const float lo = static_cast<float>(v[a]);
                // Lateral coordinates stay inside the voxel, inset from its edges.
                const float clamped = std::fmin(std::fmax(hit[a], lo + pt::kEdgeInset),
                                                lo + 1.0f - pt::kEdgeInset);
                TV_CHECK(near(o[a], clamped, 1e-6f));
            }
        }
    }
    // Clamping of the other axes: a hit point outside the cube is pulled onto its boundary,
    // inset by kEdgeInset so the origin stays out of the neighbouring columns.
    const vec3 o = pt::offsetFromFace(v, ivec3(0, 0, 1), vec3(9.0f, -4.0f, 4.5f));
    TV_CHECK(near(o.x, 3.0f - pt::kEdgeInset, 1e-6f));
    TV_CHECK(near(o.y, 3.0f + pt::kEdgeInset, 1e-6f));
    TV_CHECK(near(o.z, 5.0f + eps, 1e-6f));
}

TV_TEST(pt_offset_from_face_size_one_is_m4_bitwise) {
    // The M4 formula written out here: size 1 must reproduce it bit for bit.
    const auto oldOffset = [](ivec3 voxel, ivec3 n, vec3 hit) {
        vec3 origin;
        for (int a = 0; a < 3; ++a) {
            const float lo = static_cast<float>(voxel[a]);
            if (n[a] != 0) {
                const float plane = static_cast<float>(voxel[a] + (n[a] > 0 ? 1 : 0));
                origin[a] = plane + static_cast<float>(n[a]) * pt::kRayOffset;
            } else {
                origin[a] = std::min(std::max(hit[a], lo + pt::kEdgeInset),
                                     lo + 1.0f - pt::kEdgeInset);
            }
        }
        return origin;
    };
    const std::array<ivec3, 6> faces = {ivec3(1, 0, 0),  ivec3(-1, 0, 0), ivec3(0, 1, 0),
                                        ivec3(0, -1, 0), ivec3(0, 0, 1),  ivec3(0, 0, -1)};
    uint32_t state = 0x1234567u;
    const auto unit = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    };
    int mismatches = 0;
    for (int i = 0; i < 2000; ++i) {
        const ivec3 v(static_cast<int32_t>(unit() * 4000.0f),
                      static_cast<int32_t>(unit() * 4000.0f),
                      static_cast<int32_t>(unit() * 4000.0f));
        // Hit points inside, on and outside the voxel's slab.
        const vec3 hit(static_cast<float>(v.x) + 3.0f * unit() - 1.0f,
                       static_cast<float>(v.y) + 3.0f * unit() - 1.0f,
                       static_cast<float>(v.z) + 3.0f * unit() - 1.0f);
        for (const ivec3& n : faces) {
            const vec3 want = oldOffset(v, n, hit);
            const vec3 got = pt::offsetFromFace(v, n, hit, 1);
            const vec3 gotDefault = pt::offsetFromFace(v, n, hit);
            for (int a = 0; a < 3; ++a) {
                if (std::bit_cast<uint32_t>(want[a]) != std::bit_cast<uint32_t>(got[a]) ||
                    std::bit_cast<uint32_t>(want[a]) != std::bit_cast<uint32_t>(gotDefault[a]))
                    ++mismatches;
            }
        }
    }
    TV_CHECK_EQ(mismatches, 0);
}

TV_TEST(pt_offset_from_face_large_cell) {
    // Size 4 at voxel (2, 3, 4): the face plane moves to the cell's far side, and the lateral
    // coordinates are clamped to the 4-voxel cell with the same inset.
    const float eps = 1.0f / 64.0f;
    const vec3 posX = pt::offsetFromFace(ivec3(2, 3, 4), ivec3(1, 0, 0), vec3(9.0f, 3.5f, 4.2f), 4);
    TV_CHECK(near(posX.x, 6.0f + eps, 1e-6f));
    TV_CHECK(near(posX.y, 3.5f, 1e-6f));
    TV_CHECK(near(posX.z, 4.2f, 1e-6f));

    // The near face of the cell (-x) sits on the plane x = 2 whatever the hit point.
    const vec3 negX =
        pt::offsetFromFace(ivec3(2, 3, 4), ivec3(-1, 0, 0), vec3(9.0f, 3.5f, 4.2f), 4);
    TV_CHECK(near(negX.x, 2.0f - eps, 1e-6f));

    // Lateral clamping to [lo + inset, lo + size - inset] of the 4-voxel cell.
    const vec3 low =
        pt::offsetFromFace(ivec3(2, 3, 4), ivec3(0, 1, 0), vec3(-9.0f, -4.0f, 30.0f), 4);
    TV_CHECK(near(low.x, 2.0f + pt::kEdgeInset, 1e-6f));
    TV_CHECK(near(low.z, 8.0f - pt::kEdgeInset, 1e-6f));
    TV_CHECK(near(low.y, 7.0f + eps, 1e-6f)); // +y face of the cell: plane y = 3 + 4
}

TV_TEST(pt_facing_faces) {
    const ivec3 v(4, 4, 4);
    ivec3 faces[3];
    // Inside the slab on every axis: no facing face.
    TV_CHECK_EQ(pt::facingFaces(v, vec3(4.5f, 4.5f, 4.5f), faces), 0u);
    TV_CHECK_EQ(pt::facingFaceCount(v, vec3(4.0f, 5.0f, 4.5f)), 0u); // on the boundary
    // One axis outside.
    TV_CHECK_EQ(pt::facingFaces(v, vec3(3.5f, 4.5f, 4.5f), faces), 1u);
    TV_CHECK(faces[0] == ivec3(-1, 0, 0));
    TV_CHECK_EQ(pt::facingFaces(v, vec3(4.5f, 9.0f, 4.5f), faces), 1u);
    TV_CHECK(faces[0] == ivec3(0, 1, 0));
    // Two axes outside, in x, y, z order.
    TV_CHECK_EQ(pt::facingFaces(v, vec3(3.0f, 4.5f, 6.0f), faces), 2u);
    TV_CHECK(faces[0] == ivec3(-1, 0, 0));
    TV_CHECK(faces[1] == ivec3(0, 0, 1));
    // Three axes outside.
    TV_CHECK_EQ(pt::facingFaces(v, vec3(0.0f, 0.0f, 0.0f), faces), 3u);
    TV_CHECK(faces[0] == ivec3(-1, 0, 0));
    TV_CHECK(faces[1] == ivec3(0, -1, 0));
    TV_CHECK(faces[2] == ivec3(0, 0, -1));
    TV_CHECK_EQ(pt::facingFaceCount(v, vec3(10.0f, 10.0f, 10.0f)), 3u);
}

TV_TEST(pt_sample_voxel_light) {
    const ivec3 v(4, 4, 4);
    const vec3 p(2.0f, 6.0f, 4.5f); // facing -x and +y
    pt::Rng rng = pt::rngForSample(2, 4, 6, 8);
    int seenMinus = 0;
    int seenPlus = 0;
    for (int i = 0; i < 20000; ++i) {
        vec3 q;
        ivec3 n;
        float pdfArea = 0.0f;
        const bool ok = pt::sampleVoxelLight(v, p, pt::rngNext(rng), pt::rngNext(rng),
                                             pt::rngNext(rng), q, n, pdfArea);
        TV_REQUIRE(ok);
        TV_CHECK(near(pdfArea, 0.5f, 1e-6f));
        TV_CHECK(n == ivec3(-1, 0, 0) || n == ivec3(0, 1, 0));
        if (n == ivec3(-1, 0, 0)) {
            ++seenMinus;
            TV_CHECK(near(q.x, 4.0f, 1e-6f));
        } else {
            ++seenPlus;
            TV_CHECK(near(q.y, 5.0f, 1e-6f));
        }
        // Inside the closed voxel box.
        for (int a = 0; a < 3; ++a) {
            TV_CHECK(q[a] >= static_cast<float>(v[a]) && q[a] <= static_cast<float>(v[a] + 1));
        }
    }
    TV_CHECK(seenMinus > 9000 && seenPlus > 9000);

    // Nothing facing: returns false and leaves the outputs alone.
    vec3 q(-7.0f, -7.0f, -7.0f);
    ivec3 n(9, 9, 9);
    float pdfArea = -1.0f;
    TV_CHECK(!pt::sampleVoxelLight(v, vec3(4.5f, 4.5f, 4.5f), 0.3f, 0.3f, 0.3f, q, n, pdfArea));
    TV_CHECK(q == vec3(-7.0f, -7.0f, -7.0f));
    TV_CHECK(n == ivec3(9, 9, 9));
    TV_CHECK(pdfArea == -1.0f);
}

TV_TEST(pt_light_fields) {
    GpuLight light{};
    light.voxelXY = 12u | (34u << 16);
    light.voxelZMat = 56u | (kLampB << 16);
    TV_CHECK(pt::lightVoxel(light) == ivec3(12, 34, 56));
    TV_CHECK(pt::lightMaterial(light) == kLampB);
}

namespace {

// Builds the light list from a set of voxels and checks it: exactly the emissive voxels, the
// stored material, the total power, and the exact selection probability of every entry
// (derived from the alias table: P(j) = (prob[j] + sum of 1 - prob[i] over i aliased to j) / n).
void checkLightList(const std::map<uint64_t, std::pair<ivec3, uint16_t>>& expected,
                    const tv::LightList& list, const std::array<GpuMaterial, kMaxMaterials>& m) {
    TV_CHECK_EQ(list.lights.size(), expected.size());
    double total = 0.0;
    for (const auto& [key, vm] : expected)
        total += static_cast<double>(pt::luminance(m[vm.second].emission));
    TV_CHECK(std::fabs(list.totalPower - total) <= 1e-4 * total);

    std::map<uint64_t, int> seen;
    const size_t n = list.lights.size();
    std::vector<double> selectProb(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        const GpuLight& light = list.lights[i];
        const ivec3 v = pt::lightVoxel(light);
        const uint16_t mat = pt::lightMaterial(light);
        const auto it = expected.find(keyOf(v));
        TV_REQUIRE(it != expected.end());
        TV_CHECK(it->second.second == mat);
        ++seen[keyOf(v)];
        TV_CHECK(light.aliasProb >= 0.0f && light.aliasProb <= 1.0f);
        TV_REQUIRE(light.aliasIndex < n);
        selectProb[i] += light.aliasProb / static_cast<double>(n);
        selectProb[light.aliasIndex] += (1.0 - light.aliasProb) / static_cast<double>(n);
    }
    for (const auto& [key, vm] : expected)
        TV_CHECK_EQ(seen[key], 1);

    // Exact selection probabilities match luminance / total power.
    for (size_t i = 0; i < n; ++i) {
        const double w = pt::luminance(m[pt::lightMaterial(list.lights[i])].emission);
        TV_CHECK(std::fabs(selectProb[i] - w / total) < 1e-5);
    }
}

} // namespace

TV_TEST(pt_light_list_contents) {
    const auto mats = makeMaterials();
    VoxelTree tree(2); // 16^3
    std::map<uint64_t, std::pair<ivec3, uint16_t>> expected;
    auto put = [&](ivec3 v, uint16_t mat) {
        tree.set(v, VoxelAttr{mat, 0});
        if (pt::luminance(mats[mat].emission) > 0.0f)
            expected[keyOf(v)] = {v, mat};
        else
            expected.erase(keyOf(v));
    };
    put({0, 0, 0}, kLampA);
    put({1, 0, 0}, kLampA);
    put({5, 5, 5}, kLampB);
    put({15, 15, 15}, kLampC);
    put({7, 7, 7}, kGreyMat); // not emissive
    put({8, 2, 9}, kGreyMat);
    put({3, 3, 3}, kLampB);
    put({3, 3, 3}, kGreyMat); // overwritten: no longer emissive

    const tv::LightList list = tv::buildLightList(tree, mats);
    checkLightList(expected, list, mats);
    TV_CHECK_EQ(list.lights.size(), 4u);
    TV_CHECK(std::fabs(list.totalPower - 4.5f) < 1e-5f);
}

TV_TEST(pt_light_list_random_tree) {
    // A 64^3 tree with random voxels in several levels, including emissive ones.
    const auto mats = makeMaterials();
    VoxelTree tree(3);
    std::map<uint64_t, std::pair<ivec3, uint16_t>> expected;
    pt::Rng rng = pt::rngForSample(1, 1, 1, 77);
    const uint16_t kinds[4] = {kGreyMat, kLampA, kLampB, kLampC};
    for (int i = 0; i < 3000; ++i) {
        const ivec3 v(static_cast<int32_t>(pt::rngNext(rng) * 64.0f),
                      static_cast<int32_t>(pt::rngNext(rng) * 64.0f),
                      static_cast<int32_t>(pt::rngNext(rng) * 64.0f));
        const uint16_t mat = kinds[static_cast<int>(pt::rngNext(rng) * 4.0f)];
        tree.set(v, VoxelAttr{mat, 0});
        if (pt::luminance(mats[mat].emission) > 0.0f)
            expected[keyOf(v)] = {v, mat};
        else
            expected.erase(keyOf(v));
    }
    // Dense block of lamp B at a level-1 boundary to exercise full children.
    tree.fillBox(ivec3(20, 20, 20), ivec3(28, 24, 24), VoxelAttr{kLampB, 0});
    for (int z = 20; z < 24; ++z)
        for (int y = 20; y < 24; ++y)
            for (int x = 20; x < 28; ++x)
                expected[keyOf({x, y, z})] = {ivec3(x, y, z), kLampB};
    // Only emitters with an exposed face are listed (light_list.hpp): drop buried ones, e.g.
    // the inside of the lamp block.
    for (auto it = expected.begin(); it != expected.end();) {
        const ivec3 v = it->second.first;
        const ivec3 dirs[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
        bool exposed = false;
        for (const ivec3& d : dirs) {
            const ivec3 n = v + d;
            if (!tree.contains(n) || !tree.isSolid(n))
                exposed = true;
        }
        it = exposed ? std::next(it) : expected.erase(it);
    }
    TV_CHECK(expected.size() < 3000u); // some lamp-block voxels are buried

    const tv::LightList list = tv::buildLightList(tree, mats);
    checkLightList(expected, list, mats);
}

TV_TEST(pt_alias_frequencies) {
    const auto mats = makeMaterials();
    VoxelTree tree(2);
    tree.set({0, 0, 0}, VoxelAttr{kLampA, 0});
    tree.set({1, 0, 0}, VoxelAttr{kLampA, 0});
    tree.set({5, 5, 5}, VoxelAttr{kLampB, 0});
    tree.set({15, 15, 15}, VoxelAttr{kLampC, 0});
    tree.set({7, 7, 7}, VoxelAttr{kGreyMat, 0});
    const tv::LightList list = tv::buildLightList(tree, mats);
    TV_REQUIRE(list.lights.size() == 4);

    // Expected probabilities: luminance / total (1, 1, 2, 0.5 over 4.5).
    std::map<uint64_t, double> expectedP;
    for (const GpuLight& light : list.lights) {
        const ivec3 v = pt::lightVoxel(light);
        expectedP[keyOf(v)] = pt::luminance(mats[pt::lightMaterial(light)].emission) /
                              static_cast<double>(list.totalPower);
    }

    pt::Rng rng = pt::rngForSample(12, 34, 56, 78);
    const int count = 400000;
    std::map<uint64_t, int> hits;
    for (int i = 0; i < count; ++i) {
        const uint32_t j = pt::aliasSelect(list.lights.data(), static_cast<uint32_t>(list.lights.size()),
                                           pt::rngNext(rng), pt::rngNext(rng));
        ++hits[keyOf(pt::lightVoxel(list.lights[j]))];
    }
    for (const auto& [key, p] : expectedP) {
        const double observed = hits[key];
        const double mean = p * count;
        // Binomial spread with a 5-sigma bound (chi-square-like).
        const double sigma = std::sqrt(count * p * (1.0 - p));
        TV_CHECK(std::fabs(observed - mean) < 5.0 * sigma + 1.0);
    }
}

TV_TEST(pt_light_list_empty) {
    const auto mats = makeMaterials();
    VoxelTree tree(2);
    tree.set({2, 2, 2}, VoxelAttr{kGreyMat, 0});
    tree.set({3, 3, 3}, VoxelAttr{kGreyMat, 0});
    const tv::LightList list = tv::buildLightList(tree, mats);
    TV_CHECK(list.lights.empty());
    TV_CHECK_EQ(list.totalPower, 0.0f);

    const VoxelTree empty(1);
    const tv::LightList none = tv::buildLightList(empty, mats);
    TV_CHECK(none.lights.empty());
    TV_CHECK_EQ(none.totalPower, 0.0f);
}
