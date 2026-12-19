// Water optics (M10, render/pt_common "Water (M10)", voxel/water_surface): Fresnel values,
// refraction and reflection directions, transmittance, and the CPU reference with a small water
// surface built by hand (water changes the path tracer's result; null or empty water is
// bit-identical to no water).
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"
#include "voxel/water_surface.hpp"

namespace {

using tv::FrameUniforms;
using tv::GpuMaterial;
using tv::LightList;
using tv::kMaxMaterials;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::WaterSurface;
namespace pt = tv::pt;

constexpr uint16_t kFloorMat = 1;
constexpr uint16_t kWaterMat = 3;
constexpr float kIor = tv::voxel::kWaterIor;

using Materials = std::array<GpuMaterial, kMaxMaterials>;

bool near(float a, float b, float tol) { return std::fabs(a - b) <= tol; }

// Bitwise equality of two colours (the no-water contract is bit-identity, not closeness).
bool sameBits(vec3 a, vec3 b) {
    return std::bit_cast<uint32_t>(a.x) == std::bit_cast<uint32_t>(b.x) &&
           std::bit_cast<uint32_t>(a.y) == std::bit_cast<uint32_t>(b.y) &&
           std::bit_cast<uint32_t>(a.z) == std::bit_cast<uint32_t>(b.z);
}

// A 16 x 16 water surface over the whole floor: 4 x 4 cells of 4 voxels, water voxels
// y in [1, 5) (top at y = 5), material kWaterMat.
WaterSurface makeWater() {
    WaterSurface w;
    w.originX = 0;
    w.originZ = 0;
    w.width = 4;
    w.depth = 4;
    w.cellLog2 = 2;
    w.baseY = 1;
    w.material = kWaterMat;
    w.cells.assign(16, WaterSurface::pack(0, 4));
    return w;
}

// Floor: voxels y = 0 over [0, 16)^2 with albedo 0.5; the water material is white.
struct Scene {
    VoxelTree tree{4};
    Materials materials{};
    LightList lights;
    FrameUniforms frame{};
    WaterSurface water = makeWater();
};

Scene makeScene(const tv::Camera& camera, float sunRadiance, uint32_t maxBounces) {
    Scene s;
    s.tree.fillBox({0, 0, 0}, {16, 1, 16}, VoxelAttr{kFloorMat, 0});
    s.materials[kFloorMat].albedo = vec3(0.5f);
    s.materials[kWaterMat].albedo = vec3(1.0f);
    s.lights = tv::buildLightList(s.tree, s.materials);
    tv::fillCameraUniforms(camera, 8, 8, s.frame);
    s.frame.debugView = 0;
    s.frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
    s.frame.sunRadiance = vec3(sunRadiance);
    s.frame.sunCosAngle = std::cos(0.01f);
    s.frame.skyZenith = vec3{};
    s.frame.skyHorizon = vec3{};
    s.frame.skyGround = vec3{};
    s.frame.maxBounces = maxBounces;
    s.frame.seed = 1;
    s.frame.lightCount = uint32_t(s.lights.lights.size());
    s.frame.lightTotalPower = s.lights.totalPower;
    s.frame.waterMaterial = kWaterMat;
    return s;
}

tv::Camera cameraAt(vec3 position, float pitch) {
    tv::Camera c;
    c.position = position;
    c.yaw = 0.0f;
    c.pitch = pitch;
    return c;
}

// Mean of `samples` path samples of pixel (px, py) with the given water (nullptr = none).
vec3 meanSample(const Scene& s, uint32_t px, uint32_t py, uint32_t samples,
                const WaterSurface* water) {
    vec3 sum{};
    for (uint32_t i = 0; i < samples; ++i)
        sum = sum + tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, px, py, i, nullptr,
                                        {}, water);
    return sum * (1.0f / float(samples));
}

} // namespace

TV_TEST(water_fresnel_values) {
    const float f0 = pt::waterF0(kIor);
    const float expect = ((1.0f - kIor) / (1.0f + kIor)) * ((1.0f - kIor) / (1.0f + kIor));
    TV_CHECK(near(f0, expect, 1e-6f));
    TV_CHECK(near(f0, 0.0200f, 1e-3f)); // about 2 % at normal incidence for water
    // Normal incidence is F0; grazing incidence is total reflection (F = 1).
    TV_CHECK(near(pt::waterFresnel(1.0f, f0), f0, 1e-6f));
    TV_CHECK(near(pt::waterFresnel(0.0f, f0), 1.0f, 1e-6f));
    // Monotone: more grazing, more reflection.
    TV_CHECK(pt::waterFresnel(0.2f, f0) > pt::waterFresnel(0.8f, f0));
    // Clamped to [0, 1] outside the range.
    TV_CHECK(near(pt::waterFresnel(-0.5f, f0), 1.0f, 1e-6f));
    TV_CHECK(near(pt::waterFresnel(1.5f, f0), f0, 1e-6f));
}

TV_TEST(water_refraction_snell) {
    const vec3 n(0.0f, 1.0f, 0.0f);
    const float eta = 1.0f / kIor;
    for (float theta : {0.1f, 0.3f, 0.7f, 1.1f, 1.4f}) {
        // Incoming unit direction into the surface (air -> water, n up).
        const vec3 d(std::sin(theta), -std::cos(theta), 0.0f);
        const float cosi = std::cos(theta);
        const vec3 t = pt::waterRefract(d, n, cosi, eta);
        TV_CHECK(near(tv::length(t), 1.0f, 1e-5f));
        // Snell: the tangential component scales by eta (sin theta_t = eta sin theta_i).
        TV_CHECK(near(t.x, eta * std::sin(theta), 1e-5f));
        TV_CHECK(t.y < 0.0f); // continues into the water
        // Tangential component of d is preserved in the direction (same plane).
        TV_CHECK(near(t.z, 0.0f, 1e-6f));
    }
}

TV_TEST(water_reflection_direction) {
    const vec3 n(0.0f, 1.0f, 0.0f);
    const float theta = 0.6f;
    const vec3 d(std::sin(theta), -std::cos(theta), 0.0f);
    const vec3 r = pt::waterReflect(d, n, std::cos(theta));
    TV_CHECK(near(r.x, std::sin(theta), 1e-6f));
    TV_CHECK(near(r.y, std::cos(theta), 1e-6f));
    TV_CHECK(near(tv::length(r), 1.0f, 1e-6f));
}

TV_TEST(water_transmittance_under_surface) {
    const WaterSurface water = makeWater();
    // Under water (y = 2 < top 5), looking down: the length is t.
    const vec3 under = pt::waterTransmit(&water, vec3(8.0f, 2.0f, 8.0f), vec3(0, -1, 0), 2.0f);
    TV_CHECK(near(under.x, std::exp(-tv::voxel::kWaterAbsorptionR * 2.0f), 1e-6f));
    TV_CHECK(near(under.y, std::exp(-tv::voxel::kWaterAbsorptionG * 2.0f), 1e-6f));
    TV_CHECK(near(under.z, std::exp(-tv::voxel::kWaterAbsorptionB * 2.0f), 1e-6f));
    // Above the surface: no absorption.
    const vec3 above = pt::waterTransmit(&water, vec3(8.0f, 7.0f, 8.0f), vec3(0, -1, 0), 2.0f);
    TV_CHECK(sameBits(above, vec3(1.0f)));
    // No water: exactly 1.
    TV_CHECK(sameBits(pt::waterTransmit(nullptr, vec3(8.0f, 2.0f, 8.0f), vec3(0, -1, 0), 2.0f),
                      vec3(1.0f)));
    const WaterSurface empty;
    TV_CHECK(sameBits(pt::waterTransmit(&empty, vec3(8.0f, 2.0f, 8.0f), vec3(0, -1, 0), 2.0f),
                      vec3(1.0f)));
}

TV_TEST(water_path_absorbs_light_below_surface) {
    // Camera under water over the floor, sun only, one bounce: the sun term of the floor point
    // is multiplied by the transmittance of the water above it (the sun ray up from the floor is
    // 4 voxels of water: top y = 5, floor top y = 1). Sky is zero, so no other term remains.
    const Scene dry = makeScene(cameraAt(vec3(8.0f, 3.0f, 8.0f), -1.2f), 1.0f, 1);
    const vec3 noWater = meanSample(dry, 4, 4, 16, nullptr);
    const vec3 withWater = meanSample(dry, 4, 4, 16, &dry.water);
    TV_CHECK(noWater.x > 0.0f);
    const vec3 expect(std::exp(-tv::voxel::kWaterAbsorptionR * 4.0f),
                      std::exp(-tv::voxel::kWaterAbsorptionG * 4.0f),
                      std::exp(-tv::voxel::kWaterAbsorptionB * 4.0f));
    TV_CHECK(near(withWater.x / noWater.x, expect.x, 2e-3f));
    TV_CHECK(near(withWater.y / noWater.y, expect.y, 2e-3f));
    TV_CHECK(near(withWater.z / noWater.z, expect.z, 2e-3f));
}

TV_TEST(water_path_differs_above_surface) {
    // Camera above the water looking down through the surface: water changes the result, and
    // every sample stays finite and non-negative.
    const Scene s = makeScene(cameraAt(vec3(8.0f, 8.0f, 8.0f), -1.2f), 1.0f, 3);
    const uint32_t samples = 32;
    vec3 withSum{};
    vec3 withoutSum{};
    for (uint32_t i = 0; i < samples; ++i) {
        const vec3 c = tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, 4, 4, i,
                                           nullptr, {}, &s.water);
        TV_CHECK(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z));
        TV_CHECK(c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f);
        withSum = withSum + c;
        withoutSum = withoutSum + tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, 4, 4,
                                                      i, nullptr, {}, nullptr);
    }
    const float diff = std::fabs(withSum.x - withoutSum.x) + std::fabs(withSum.y - withoutSum.y) +
                       std::fabs(withSum.z - withoutSum.z);
    TV_CHECK(diff > 1e-3f * (withoutSum.x + withoutSum.y + withoutSum.z));
}

TV_TEST(water_null_and_empty_are_bit_identical) {
    // Without water the reference is unchanged: null and empty water give the same bits as the
    // call without the water argument, for several pixels and sample indices.
    const Scene s = makeScene(cameraAt(vec3(8.0f, 8.0f, 8.0f), -1.2f), 1.0f, 3);
    const WaterSurface empty;
    for (uint32_t py = 0; py < 8; py += 3) {
        for (uint32_t px = 0; px < 8; px += 3) {
            for (uint32_t i = 0; i < 4; ++i) {
                const vec3 plain = tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, px,
                                                       py, i);
                const vec3 null = tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, px,
                                                      py, i, nullptr, {}, nullptr);
                const vec3 emptyW = tv::tracePathSample(s.tree, s.materials, s.lights, s.frame, px,
                                                        py, i, nullptr, {}, &empty);
                TV_CHECK(sameBits(plain, null));
                TV_CHECK(sameBits(plain, emptyW));
            }
        }
    }
}

TV_TEST(water_event_is_not_a_bounce) {
    // M10: a water event does not count against maxBounces. Camera above the water looking down
    // at the floor through the surface, sun only, maxBounces = 1: the first hit is water (free
    // water event), and the refracted or reflected ray's floor hit is the one counted bounce, so
    // the sunlit seabed gets its sun NEE (non-zero). With maxBounces = 0 no bounce is allowed and
    // the seabed stays dark.
    const tv::Camera camera = cameraAt(vec3(8.0f, 8.0f, 8.0f), -1.2f);
    const Scene one = makeScene(camera, 1.0f, 1);
    const vec3 seabed = meanSample(one, 4, 4, 256, &one.water);
    TV_CHECK(seabed.x > 0.0f && seabed.y > 0.0f && seabed.z > 0.0f);
    const Scene none = makeScene(camera, 1.0f, 0);
    const vec3 dark = meanSample(none, 4, 4, 16, &none.water);
    TV_CHECK(sameBits(dark, vec3(0.0f)));
}
