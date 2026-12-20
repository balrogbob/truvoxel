// Tests for the CPU reference path tracer and the image comparison (render/path_reference,
// render/pt_compare): analytic scenes, emissive next-event estimation, determinism.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "render/pt_compare.hpp"
#include "test.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "material_table.hpp"

namespace {

using tv::Camera;
using tv::FrameUniforms;
using tv::GpuMaterial;
using tv::LightList;
using tv::PtImage;
using tv::PtCompareOptions;
using tv::PtCompareResult;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

constexpr float kPi = 3.14159265358979323846f;
constexpr float kInf = std::numeric_limits<float>::infinity();
using Materials = tvtest::MaterialTable;

GpuMaterial material(vec3 albedo, vec3 emission) {
    GpuMaterial m{};
    m.albedo = albedo;
    m.roughness = 1.0f;
    m.ior = 1.5f;
    m.emission = emission;
    return m;
}

VoxelAttr attr(uint16_t materialId) { return VoxelAttr{materialId, 0}; }

// Frame with the camera set and every path-tracing field zeroed (no sun, no sky, no lights).
FrameUniforms makeFrame(const Camera& camera, uint32_t width, uint32_t height,
                        uint32_t maxBounces) {
    FrameUniforms frame{};
    tv::fillCameraUniforms(camera, width, height, frame);
    frame.debugView = 0;
    frame.frameIndex = 0;
    frame.countUnique = 0;
    frame.extent = 256;
    frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
    frame.sunRadiance = vec3{};
    frame.sunCosAngle = std::cos(0.01f);
    frame.skyZenith = vec3{};
    frame.skyHorizon = vec3{};
    frame.skyGround = vec3{};
    frame.maxBounces = maxBounces;
    frame.seed = 1;
    return frame;
}

// Copies the light list's count and power into the frame, as the app does for the GPU.
void attachLights(FrameUniforms& frame, const LightList& lights) {
    frame.lightCount = uint32_t(lights.lights.size());
    frame.lightTotalPower = lights.totalPower;
}

Camera makeCamera(vec3 position, float yaw, float pitch) {
    Camera camera;
    camera.position = position;
    camera.yaw = yaw;
    camera.pitch = pitch;
    return camera;
}

// Relative per-channel comparison; the floor keeps a zero expectation an absolute check.
bool nearRel(vec3 got, vec3 want, float rel) {
    for (int i = 0; i < 3; ++i) {
        const float tol = rel * std::max(std::fabs(want[i]), 1e-6f);
        if (!(std::fabs(got[i] - want[i]) <= tol))
            return false;
    }
    return true;
}

// Hollow cube of walls [0,size)^3 in a rootLevel 4 tree: the x walls get `xWall`, the y and z
// walls get `otherWall`.
void buildHollowBox(VoxelTree& tree, int32_t size, uint16_t xWall, uint16_t otherWall) {
    tree.fillBox({0, 0, 0}, {size, 1, size}, attr(otherWall));
    tree.fillBox({0, size - 1, 0}, {size, size, size}, attr(otherWall));
    tree.fillBox({0, 0, 0}, {size, size, 1}, attr(otherWall));
    tree.fillBox({0, 0, size - 1}, {size, size, size}, attr(otherWall));
    tree.fillBox({0, 0, 0}, {1, size, size}, attr(xWall));
    tree.fillBox({size - 1, 0, 0}, {size, size, size}, attr(xWall));
}

// Closed box with albedo 0.5 walls, a 8x1x8 emissive lamp (material 2) in the ceiling, and a
// camera looking up at it. Renders with the given seed.
struct LampScene {
    VoxelTree tree{4};
    Materials materials{};
    LightList lights;
    FrameUniforms frame{};
};

void buildLampScene(LampScene& scene, uint32_t width, uint32_t height, uint32_t seed) {
    constexpr int32_t kSize = 64;
    scene.materials[1] = material(vec3(0.5f), vec3(0.0f));
    scene.materials[2] = material(vec3(0.5f), vec3(5.0f));
    buildHollowBox(scene.tree, kSize, 1, 1);
    scene.tree.fillBox({28, kSize - 1, 28}, {36, kSize, 36}, attr(2));
    scene.lights = tv::buildLightList(scene.tree, scene.materials);
    const Camera camera = makeCamera({32.0f, 20.0f, 8.0f}, 0.0f, 1.0471976f); // pitch 60 deg
    scene.frame = makeFrame(camera, width, height, 2);
    attachLights(scene.frame, scene.lights);
    scene.frame.seed = seed;
}

// Renders the lamp scene with two seeds (shared by the NEE consistency and self-tests).
const std::pair<PtImage, PtImage>& lampPair() {
    static const std::pair<PtImage, PtImage> pair = [] {
        LampScene scene;
        buildLampScene(scene, 24, 16, 1);
        PtImage first = tv::renderReference(scene.tree, scene.materials, scene.lights,
                                            scene.frame, 64, 0);
        scene.frame.seed = 2;
        PtImage second = tv::renderReference(scene.tree, scene.materials, scene.lights,
                                             scene.frame, 64, 0);
        return std::pair<PtImage, PtImage>(std::move(first), std::move(second));
    }();
    return pair;
}

void expectAgree(const PtCompareResult& result, const char* label) {
    if (!result.passed())
        std::printf("    %s: %s (failedTiles=%u maxAbsZ=%.3g)\n", label,
                    result.firstFailure.c_str(), result.failedTiles, result.maxAbsZ);
    TV_CHECK(result.passed());
}

// Checks every pixel of a floor render: hit pixels against expectedHit, misses against
// expectedMiss. Classification uses the same first-hit query as the reference.
void checkFloorImage(const VoxelTree& tree, const Materials& materials, const LightList& lights,
                     const FrameUniforms& frame, vec3 expectedHit, vec3 expectedMiss,
                     bool expectMisses) {
    const PtImage image = tv::renderReference(tree, materials, lights, frame, 4, 1);
    uint32_t hits = 0, misses = 0, bad = 0;
    for (uint32_t py = 0; py < frame.height; ++py) {
        for (uint32_t px = 0; px < frame.width; ++px) {
            const bool hit =
                tv::voxel::raycast(tree, tv::cameraRay(frame, px, py), kInf).hit;
            const vec3 want = hit ? expectedHit : expectedMiss;
            (hit ? hits : misses) += 1;
            const vec3 got = image.mean[size_t(py) * frame.width + px];
            if (!nearRel(got, want, 1e-4f)) {
                if (bad == 0)
                    std::printf("    pixel (%u,%u) %s: got (%g,%g,%g) want (%g,%g,%g)\n", px, py,
                                hit ? "hit" : "miss", got.x, got.y, got.z, want.x, want.y,
                                want.z);
                ++bad;
            }
        }
    }
    TV_CHECK(bad == 0);
    TV_CHECK(hits > 0);
    if (expectMisses)
        TV_CHECK(misses > 0);
}

// Synthetic image with a smooth colour pattern and tiny variance (lumSecondMoment = lum^2 *
// (1 + 1e-4)), for the comparison self-tests.
PtImage syntheticImage(uint32_t width, uint32_t height, uint32_t samples) {
    PtImage image;
    image.width = width;
    image.height = height;
    image.samples = samples;
    image.mean.resize(size_t(width) * height);
    image.lumSecondMoment.resize(size_t(width) * height);
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t i = size_t(y) * width + x;
            const float wave = 0.5f + 0.5f * std::sin(0.7f * float(x) + 0.3f * float(y));
            const vec3 c(0.2f + 0.2f * wave, 0.4f + 0.1f * wave, 0.7f - 0.1f * wave);
            image.mean[i] = c;
            const float lum = tv::pt::luminance(c);
            image.lumSecondMoment[i] = lum * lum * 1.0001f;
        }
    }
    return image;
}


// Integral over the six faces of the box [lo, hi) of Le * cosS * cosL / r^2 dA, evaluated at
// floor point p (floor normal +y): the irradiance-like E(p) of the emitter. Faces that cannot
// see p have cosL <= 0 and contribute 0; the side faces are included. Midpoint grid n x n per
// face, in double.
double boxIrradiance(const double p[3], const double lo[3], const double hi[3], double le,
                     int n) {
    double sum = 0.0;
    for (int a = 0; a < 3; ++a) {
        const int b = (a + 1) % 3;
        const int c = (a + 2) % 3;
        for (int side = 0; side < 2; ++side) {
            const double plane = side == 0 ? lo[a] : hi[a];
            const double sign = side == 0 ? -1.0 : 1.0; // outward normal along axis a
            const double du = (hi[b] - lo[b]) / n;
            const double dv = (hi[c] - lo[c]) / n;
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    double q[3];
                    q[a] = plane;
                    q[b] = lo[b] + (i + 0.5) * du;
                    q[c] = lo[c] + (j + 0.5) * dv;
                    const double d[3] = {q[0] - p[0], q[1] - p[1], q[2] - p[2]};
                    const double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                    const double r = std::sqrt(r2);
                    const double cosS = d[1] / r;                // floor normal +y
                    const double cosL = -sign * d[a] / r;       // emitter face normal
                    if (cosS > 0.0 && cosL > 0.0)
                        sum += le * cosS * cosL / r2 * du * dv;
                }
            }
        }
    }
    return sum;
}

} // namespace

// (a) Floor under a uniform sky: every hit pixel is a * S (maxBounces 1 and 2), misses are S.
TV_TEST(path_floor_uniform_sky) {
    VoxelTree tree(4);
    tree.fillBox({0, 0, 0}, {256, 4, 256}, attr(1));
    Materials materials{};
    const vec3 albedo(0.5f, 0.25f, 0.8f);
    const vec3 sky(2.0f, 1.5f, 1.0f);
    materials[1] = material(albedo, vec3(0.0f));
    const LightList lights = tv::buildLightList(tree, materials);

    // Camera above the floor looking down at 60 degrees: every pixel hits the floor.
    const Camera down = makeCamera({128.0f, 30.0f, 128.0f}, 0.0f, -1.0471976f);
    // Camera looking down at 20 degrees: the top rows see past the floor and miss.
    const Camera shallow = makeCamera({128.0f, 30.0f, 128.0f}, 0.0f, -0.3490659f);

    for (uint32_t bounces : {1u, 2u}) {
        for (bool shallowView : {false, true}) {
            FrameUniforms frame =
                makeFrame(shallowView ? shallow : down, 16, 12, bounces);
            frame.skyZenith = sky;
            frame.skyHorizon = sky;
            frame.skyGround = sky;
            checkFloorImage(tree, materials, lights, frame, albedo * sky, sky, shallowView);
        }
    }

    // No bounces: the floor emits nothing and has no NEE, so hit pixels are black.
    FrameUniforms frame0 = makeFrame(down, 16, 12, 0);
    frame0.skyZenith = sky;
    frame0.skyHorizon = sky;
    frame0.skyGround = sky;
    checkFloorImage(tree, materials, lights, frame0, vec3(0.0f), sky, false);
}

// (b) Floor lit only by a small sun: hit pixels are a / pi * E * cos(theta), averaged to 1%.
TV_TEST(path_floor_sun_only) {
    VoxelTree tree(4);
    tree.fillBox({0, 0, 0}, {256, 4, 256}, attr(1));
    Materials materials{};
    const vec3 albedo(0.5f, 0.25f, 0.8f);
    materials[1] = material(albedo, vec3(0.0f));
    const LightList lights = tv::buildLightList(tree, materials);

    const float elevation = 50.0f * kPi / 180.0f;
    const float irradiance = 3.0f;
    const float cosAngle = std::cos(0.01f);

    FrameUniforms frame = makeFrame(makeCamera({128.0f, 30.0f, 128.0f}, 0.0f, -1.0471976f),
                                    16, 12, 1);
    frame.sunDirection = vec3(0.0f, std::sin(elevation), std::cos(elevation));
    frame.sunCosAngle = cosAngle;
    frame.sunRadiance = vec3(irradiance / (2.0f * kPi * (1.0f - cosAngle)));
    const PtImage image = tv::renderReference(tree, materials, lights, frame, 64, 0);

    const vec3 expected = albedo / kPi * irradiance * frame.sunDirection.y;
    vec3 sum{};
    uint32_t hits = 0;
    for (uint32_t py = 0; py < frame.height; ++py) {
        for (uint32_t px = 0; px < frame.width; ++px) {
            if (!tv::voxel::raycast(tree, tv::cameraRay(frame, px, py), kInf).hit)
                continue;
            sum = sum + image.mean[size_t(py) * frame.width + px];
            ++hits;
        }
    }
    TV_REQUIRE(hits > 0);
    const vec3 mean = sum / float(hits);
    std::printf("    sun-only floor: mean (%.5f %.5f %.5f) expected (%.5f %.5f %.5f)\n",
                mean.x, mean.y, mean.z, expected.x, expected.y, expected.z);
    TV_CHECK(nearRel(mean, expected, 0.01f));
}

// (c) Furnace: closed box, walls albedo 0.5 and emission 1. The mean is 1, 1.5, 1.75 for
// maxBounces 0, 1, 2. The half-emissive variant only has to be finite and non-negative.
TV_TEST(path_furnace) {
    constexpr int32_t kSize = 64;
    constexpr uint32_t kWidth = 16, kHeight = 12, kSamples = 32;
    VoxelTree tree(4);
    buildHollowBox(tree, kSize, 1, 1);
    Materials materials{};
    materials[1] = material(vec3(0.5f), vec3(1.0f));
    const LightList lights = tv::buildLightList(tree, materials);
    TV_REQUIRE(!lights.lights.empty());

    const Camera center = makeCamera({32.0f, 32.0f, 32.0f}, 0.0f, 0.0f);
    const float expected[3] = {1.0f, 1.5f, 1.75f};
    for (uint32_t bounces = 0; bounces <= 2; ++bounces) {
        FrameUniforms frame = makeFrame(center, kWidth, kHeight, bounces);
        attachLights(frame, lights);
        const PtImage image =
            tv::renderReference(tree, materials, lights, frame, kSamples, 0);
        const PtImage want = tv::constantPtImage(kWidth, kHeight, vec3(expected[bounces]),
                                                 kSamples);
        const PtCompareResult result = tv::comparePtImages(image, want);
        vec3 mean{};
        for (const vec3& c : image.mean)
            mean = mean + c;
        mean = mean / float(image.mean.size());
        std::printf("    furnace maxBounces=%u mean (%.4f %.4f %.4f) expected %.3f\n", bounces,
                    mean.x, mean.y, mean.z, expected[bounces]);
        TV_CHECK(std::fabs(mean.x - expected[bounces]) <= 0.01f * expected[bounces]);
        TV_CHECK(std::fabs(mean.y - expected[bounces]) <= 0.01f * expected[bounces]);
        TV_CHECK(std::fabs(mean.z - expected[bounces]) <= 0.01f * expected[bounces]);
        expectAgree(result, "furnace");
    }

    // Half the walls emit (x walls, material 1), the others are dark albedo 0.5 (material 2).
    Materials half{};
    half[1] = material(vec3(0.5f), vec3(1.0f));
    half[2] = material(vec3(0.5f), vec3(0.0f));
    VoxelTree halfTree(4);
    buildHollowBox(halfTree, kSize, 1, 2);
    const LightList halfLights = tv::buildLightList(halfTree, half);
    FrameUniforms frame = makeFrame(center, kWidth, kHeight, 2);
    attachLights(frame, halfLights);
    const PtImage image = tv::renderReference(halfTree, half, halfLights, frame, kSamples, 0);
    bool valid = true;
    vec3 mean{};
    for (const vec3& c : image.mean) {
        valid = valid && std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z) &&
                c.x >= 0.0f && c.y >= 0.0f && c.z >= 0.0f;
        mean = mean + c;
    }
    mean = mean / float(image.mean.size());
    std::printf("    half-emissive furnace mean (%.4f %.4f %.4f)\n", mean.x, mean.y, mean.z);
    TV_CHECK(valid);
    TV_CHECK(mean.x > 0.0f && mean.y > 0.0f && mean.z > 0.0f);
}

// (d) Emissive NEE: a closed box with a lamp on the ceiling. Two independent seeds agree.
TV_TEST(path_emissive_nee_two_seeds) {
    const auto& [first, second] = lampPair();
    expectAgree(tv::comparePtImages(first, second), "lamp box seeds 1 and 2");
}

// (e) Determinism: thread count does not change the image; a single sample is reproducible.
TV_TEST(path_determinism) {
    LampScene scene;
    buildLampScene(scene, 16, 12, 7);
    const PtImage single =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 4, 1);
    const PtImage multi =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 4, 4);
    TV_CHECK(single.mean == multi.mean);
    TV_CHECK(single.lumSecondMoment == multi.lumSecondMoment);
    TV_CHECK_EQ(single.samples, multi.samples);

    bool same = true;
    for (uint32_t py = 0; py < scene.frame.height; py += 3) {
        for (uint32_t px = 0; px < scene.frame.width; px += 3) {
            for (uint32_t s = 0; s < 4; ++s) {
                const vec3 a = tv::tracePathSample(scene.tree, scene.materials, scene.lights,
                                                   scene.frame, px, py, s);
                const vec3 b = tv::tracePathSample(scene.tree, scene.materials, scene.lights,
                                                   scene.frame, px, py, s);
                same = same && a == b;
            }
        }
    }
    TV_CHECK(same);
}

// (d2) ReSTIR DI `ris` (M14c): restirCandidates = 0 is the old estimator (bit-identical to a
// frame that never set it); 16 candidates converge to the same image as plain NEE.
TV_TEST(path_restir_ris_matches_off) {
    LampScene scene;
    buildLampScene(scene, 24, 16, 3);
    scene.frame.restirCandidates = 0;
    const PtImage off1 =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 4, 1);
    const PtImage off2 =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 4, 2);
    TV_CHECK(off1.mean == off2.mean);

    scene.frame.restirCandidates = 16;
    const PtImage ris =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 4, 1);
    TV_CHECK(ris.mean != off1.mean); // the new estimator really runs

    scene.frame.restirCandidates = 0;
    const PtImage offLong =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 192, 0);
    scene.frame.restirCandidates = 16;
    const PtImage risLong =
        tv::renderReference(scene.tree, scene.materials, scene.lights, scene.frame, 192, 0);
    const PtCompareResult result = tv::comparePtImages(offLong, risLong);
    std::printf("    ris vs off: imageRelDiff %.4f %.4f %.4f\n", result.imageRelDiff[0],
                result.imageRelDiff[1], result.imageRelDiff[2]);
    for (int c = 0; c < 3; ++c)
        TV_CHECK(result.imageRelDiff[c] < 0.01);
    for (const vec3& v : risLong.mean)
        TV_CHECK(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z));
}

// The harder equivalence scene: coloured emitters, adjacent lamps (one on the floor, one in a wall
// plane, a lamp touching a pillar, a 2x2 ceiling lamp), a rough-metal patch (roughness 0.5), a glossy
// dielectric (roughness 0.4) and collapsed (LOD) cells. ris must stay unbiased there, not only on
// one diffuse lamp.
constexpr uint32_t kHardSpp = 512;
constexpr double kHardLimit = 0.01;

TV_TEST(path_restir_ris_matches_off_hard_scene) {
    constexpr int32_t kSize = 64;
    Materials materials{};
    materials[1] = material(vec3(0.6f, 0.5f, 0.4f), vec3(0.0f));
    materials[2] = material(vec3(0.5f), vec3(3.0f, 0.8f, 0.2f));
    materials[3] = material(vec3(0.5f), vec3(0.2f, 1.0f, 4.0f));
    materials[4] = material(vec3(0.9f, 0.8f, 0.6f), vec3(0.0f));
    materials[4].roughness = 0.5f;
    materials[4].metallic = 1.0f;
    materials[5] = material(vec3(0.8f, 0.1f, 0.1f), vec3(0.0f));
    materials[5].roughness = 0.4f;
    materials[6] = material(vec3(0.7f), vec3(0.0f));
    VoxelTree tree{4};
    buildHollowBox(tree, kSize, 6, 6);
    tree.fillBox({0, 0, 0}, {kSize, 1, kSize}, attr(1));
    tree.fillBox({10, 1, 10}, {30, 2, 30}, attr(4));   // rough metal patch
    tree.fillBox({30, 1, 10}, {50, 2, 30}, attr(5));   // glossy dielectric
    tree.fillBox({20, 1, 31}, {21, 2, 32}, attr(2));   // lamp on the floor
    tree.fillBox({21, 1, 31}, {22, 2, 32}, attr(3));   // its neighbour
    tree.fillBox({40, 3, 40}, {41, 4, 41}, attr(3));   // floating lamp
    tree.fillBox({1, 10, 20}, {2, 11, 21}, attr(2));   // lamp in a wall plane
    tree.fillBox({32, kSize - 2, 32}, {34, kSize - 1, 34}, attr(2)); // 2x2 ceiling lamp
    tree.fillBox({44, 1, 44}, {46, 6, 46}, attr(6));   // pillar
    tree.fillBox({46, 2, 44}, {47, 3, 45}, attr(3));   // lamp attached to the pillar
    const LightList lights = tv::buildLightList(tree, materials);

    const Camera camera = makeCamera({32.0f, 12.0f, 4.0f}, 0.0f, -0.45f);
    FrameUniforms frame = makeFrame(camera, 32, 24, 2);
    attachLights(frame, lights);
    frame.seed = 5;

    std::vector<tv::voxel::LodMaterial> lodMaterials(materials.size());
    for (size_t i = 0; i < materials.size(); ++i) {
        lodMaterials[i].albedo = materials[i].albedo;
        lodMaterials[i].emission = materials[i].emission;
    }
    const tv::voxel::LodData lod = tv::voxel::buildLod(tree, lodMaterials);
    frame.lodScale = tv::voxel::lodScale(0.5f, frame.tanHalfFovY, 24);
    frame.lodMinCell = 0;

    frame.restirCandidates = 0;
    const PtImage off =
        tv::renderReference(tree, materials, lights, frame, kHardSpp, 0, &lod);
    frame.restirCandidates = 16;
    const PtImage ris =
        tv::renderReference(tree, materials, lights, frame, kHardSpp, 0, &lod);
    const PtCompareResult result = tv::comparePtImages(off, ris);
    double sumOff = 0.0, sumRis = 0.0;
    for (size_t i = 0; i < off.mean.size(); ++i) {
        sumOff += tv::pt::luminance(off.mean[i]);
        sumRis += tv::pt::luminance(ris.mean[i]);
    }
    std::printf("    hard scene (%zu lights): imageRelDiff %.4f %.4f %.4f, mean luminance %+.3f%%, "
                "failed tiles %u of %u, mean lum %.4f\n", lights.lights.size(), result.imageRelDiff[0],
                result.imageRelDiff[1], result.imageRelDiff[2], 100.0 * (sumRis - sumOff) / sumOff,
                result.failedTiles, result.tiles, sumOff / double(off.mean.size()));
    TV_CHECK(lights.lights.size() > 5);
    for (int c = 0; c < 3; ++c)
        TV_CHECK(result.imageRelDiff[c] < kHardLimit);
    TV_CHECK(std::fabs(sumRis - sumOff) < kHardLimit * sumOff);
}

// (f) comparePtImages self-tests.
TV_TEST(path_compare_self_tests) {
    constexpr uint32_t kWidth = 32, kHeight = 24, kSamples = 16;
    const PtImage base = syntheticImage(kWidth, kHeight, kSamples);
    PtCompareOptions options;
    options.tileSize = 8;

    // Identical images pass with zero z.
    const PtCompareResult same = tv::comparePtImages(base, base, options);
    expectAgree(same, "identical");
    TV_CHECK_EQ(same.tiles, 12u);
    TV_CHECK_EQ(same.failedTiles, 0u);
    TV_CHECK(same.maxAbsZ == 0.0);

    // Mean scaled by 1.05 (variance scaled with it): every tile is far off.
    PtImage scaled = base;
    for (vec3& c : scaled.mean)
        c = c * 1.05f;
    for (float& m2 : scaled.lumSecondMoment)
        m2 *= 1.05f * 1.05f;
    const PtCompareResult scaledResult = tv::comparePtImages(base, scaled, options);
    TV_CHECK(!scaledResult.passed());
    TV_CHECK(scaledResult.failedTiles > 0);
    std::printf("    scaled 1.05: %u/%u tiles fail, %s\n", scaledResult.failedTiles,
                scaledResult.tiles, scaledResult.firstFailure.c_str());

    // Channels swapped (R and B): the colour differs, so the image must fail.
    PtImage swapped = base;
    for (vec3& c : swapped.mean)
        std::swap(c.x, c.z);
    const PtCompareResult swappedResult = tv::comparePtImages(base, swapped, options);
    TV_CHECK(!swappedResult.passed());
    TV_CHECK(std::max({swappedResult.imageRelDiff[0], swappedResult.imageRelDiff[1],
                       swappedResult.imageRelDiff[2]}) > swappedResult.imageRelLimit);

    // A luminance-preserving colour shift (along (0.7152, -0.2126, 0), whose luminance is zero)
    // passes every tile and fails only the per-channel mean check.
    PtImage shifted = base;
    for (vec3& c : shifted.mean) {
        c.x += 0.05f * 0.7152f;
        c.y -= 0.05f * 0.2126f;
    }
    const PtCompareResult shiftedResult = tv::comparePtImages(base, shifted, options);
    TV_CHECK_EQ(shiftedResult.failedTiles, 0u);
    TV_CHECK(shiftedResult.imageRelDiff[0] > shiftedResult.imageRelLimit);
    TV_CHECK(!shiftedResult.passed());

    // Two independent seeds of the same scene.
    const auto& [first, second] = lampPair();
    expectAgree(tv::comparePtImages(first, second), "independent seeds");
}

// (g) Analytic emissive panel: white floor (albedo 0.5, top at y = 4) under an 8x1x8 emissive
// panel (emission 10, bottom at y = 40) in a 1024^3 tree. The camera is below the panel and
// looks down, so every pixel sees the floor and no pixel sees the panel. maxBounces 1, no sky
// or sun: a floor pixel is (albedo / pi) * E(p), with E from boxIrradiance. Tests the emissive
// NEE and the bounce-hit MIS scaling against an independent answer.
TV_TEST(path_emissive_analytic_panel) {
    constexpr double kAlbedo = 0.5;
    constexpr double kLe = 10.0;
    constexpr double kFloorTop = 4.0;
    constexpr double kPiD = 3.14159265358979323846;
    constexpr uint32_t kWidth = 24, kHeight = 16, kSamples = 1024;
    const double lo[3] = {508.0, 40.0, 508.0};
    const double hi[3] = {516.0, 41.0, 516.0};

    VoxelTree tree(5);
    tree.fillBox({0, 0, 0}, {1024, 4, 1024}, attr(1));
    tree.fillBox({508, 40, 508}, {516, 41, 516}, attr(2));
    Materials materials{};
    materials[1] = material(vec3(0.5f), vec3(0.0f));
    materials[2] = material(vec3(0.5f), vec3(10.0f));
    const LightList lights = tv::buildLightList(tree, materials);
    TV_CHECK_EQ(lights.lights.size(), 64u); // one light entry per panel voxel

    FrameUniforms frame = makeFrame(makeCamera({512.0f, 30.0f, 512.0f}, 0.0f, -1.0471976f),
                                    kWidth, kHeight, 1);
    attachLights(frame, lights);
    const PtImage image = tv::renderReference(tree, materials, lights, frame, kSamples, 0);

    double sumRel = 0.0, maxAbsRel = 0.0;
    uint32_t count = 0, missed = 0;
    for (uint32_t py = 0; py < kHeight; ++py) {
        for (uint32_t px = 0; px < kWidth; ++px) {
            const tv::voxel::Ray ray = tv::cameraRay(frame, px, py);
            const tv::voxel::RayHit hit = tv::voxel::raycast(tree, ray, kInf);
            if (!hit.hit || hit.normal != tv::ivec3(0, 1, 0)) {
                ++missed;
                continue;
            }
            // Floor point p: the camera ray at the floor top plane.
            const double o[3] = {ray.origin.x, ray.origin.y, ray.origin.z};
            const double dir[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
            const double t = (kFloorTop - o[1]) / dir[1];
            const double p[3] = {o[0] + dir[0] * t, o[1] + dir[1] * t, o[2] + dir[2] * t};
            const double want = kAlbedo / kPiD * boxIrradiance(p, lo, hi, kLe, 64);
            const double got = double(image.mean[size_t(py) * kWidth + px].x);
            const double rel = (got - want) / want;
            sumRel += rel;
            maxAbsRel = std::max(maxAbsRel, std::fabs(rel));
            ++count;
        }
    }
    TV_CHECK_EQ(missed, 0u);
    TV_REQUIRE(count > 0);
    const double meanRel = sumRel / count;
    std::printf("    analytic panel (%u spp, %u floor px): mean signed rel err %+.4f%%, "
                "max |rel| %.3f%%\n",
                kSamples, count, 100.0 * meanRel, 100.0 * maxAbsRel);
    TV_CHECK(std::fabs(meanRel) < 0.005);
}

// (h) Stored-normal sun: floor voxels store a tilted normal ns (normalize(0.3, 1, 0)), lit by
// a small sun only. Expected a/pi * E * dot(sunDir, ns), with ns as the renderer decodes it
// (the 8-bit encoding quantizes it), to 1%.
TV_TEST(path_stored_normal_sun) {
    constexpr float kAlbedo = 0.5f;
    constexpr uint32_t kWidth = 16, kHeight = 12, kSamples = 64;
    const uint16_t encoded = tv::voxel::encodeNormal(tv::normalize(vec3(0.3f, 1.0f, 0.0f)));
    const vec3 ns = tv::voxel::decodeNormal(encoded);

    VoxelTree tree(4);
    tree.fillBox({0, 0, 0}, {256, 4, 256}, VoxelAttr{1, encoded});
    Materials materials{};
    materials[1] = material(vec3(kAlbedo), vec3(0.0f));
    const LightList lights = tv::buildLightList(tree, materials);

    const float elevation = 50.0f * kPi / 180.0f;
    const float irradiance = 3.0f;
    const float cosAngle = std::cos(0.01f);
    FrameUniforms frame = makeFrame(makeCamera({128.0f, 30.0f, 128.0f}, 0.0f, -1.0471976f),
                                    kWidth, kHeight, 1);
    frame.sunDirection = vec3(0.0f, std::sin(elevation), std::cos(elevation));
    frame.sunCosAngle = cosAngle;
    frame.sunRadiance = vec3(irradiance / (2.0f * kPi * (1.0f - cosAngle)));
    const PtImage image = tv::renderReference(tree, materials, lights, frame, kSamples, 0);

    const vec3 want = vec3(kAlbedo / kPi * irradiance * tv::dot(frame.sunDirection, ns));
    double worst = 0.0;
    uint32_t hits = 0;
    for (uint32_t py = 0; py < kHeight; ++py) {
        for (uint32_t px = 0; px < kWidth; ++px) {
            if (!tv::voxel::raycast(tree, tv::cameraRay(frame, px, py), kInf).hit)
                continue;
            const vec3 got = image.mean[size_t(py) * kWidth + px];
            worst = std::max(worst, double(std::fabs(got.x - want.x) / want.x));
            TV_CHECK(nearRel(got, want, 0.01f));
            ++hits;
        }
    }
    TV_REQUIRE(hits == kWidth * kHeight);
    std::printf("    stored-normal sun: want %.5f, worst pixel rel err %.3f%%\n", double(want.x),
                100.0 * worst);
}

// (i) Non-finite pixels: each case fails, with nonFinitePixels set.
TV_TEST(path_compare_nonfinite) {
    constexpr uint32_t kWidth = 32, kHeight = 24, kSamples = 16;
    const PtImage base = syntheticImage(kWidth, kHeight, kSamples);
    const uint32_t count = kWidth * kHeight;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = kInf;

    const auto expectNonFinite = [&](const char* label, const PtImage& bad, uint32_t want) {
        const PtCompareResult result = tv::comparePtImages(bad, base);
        std::printf("    %s: nonFinitePixels=%u (want %u), first: %s\n", label,
                    result.nonFinitePixels, want, result.firstFailure.c_str());
        TV_CHECK_EQ(result.nonFinitePixels, want);
        TV_CHECK(!result.passed());
        TV_CHECK(!result.firstFailure.empty());
        // Symmetric: the non-finite image on the B side fails the same way.
        TV_CHECK_EQ(tv::comparePtImages(base, bad).nonFinitePixels, want);
    };

    PtImage allNaN = base;
    for (vec3& c : allNaN.mean)
        c = vec3(nan);
    for (float& m2 : allNaN.lumSecondMoment)
        m2 = nan;
    expectNonFinite("all NaN", allNaN, count);

    PtImage allInf = base;
    for (vec3& c : allInf.mean)
        c = vec3(inf);
    for (float& m2 : allInf.lumSecondMoment)
        m2 = inf;
    expectNonFinite("all Inf", allInf, count);

    PtImage oneNaN = base;
    oneNaN.mean[5 * kWidth + 7] = vec3(1.0f, nan, 1.0f);
    expectNonFinite("one NaN pixel", oneNaN, 1);

    PtImage oneInf = base;
    oneInf.lumSecondMoment[9 * kWidth + 3] = inf;
    expectNonFinite("one Inf in lumSecondMoment", oneInf, 1);
}

// (j) Adaptive whole-image limit: low noise keeps the 0.5% floor, so a 1% colour shift fails;
// more noise widens the limit, and the same shift then passes.
TV_TEST(path_compare_adaptive_limit) {
    constexpr uint32_t kWidth = 32, kHeight = 24, kSamples = 16;
    const PtImage base = syntheticImage(kWidth, kHeight, kSamples);

    // Low-noise pair: means jittered by +-0.01%.
    PtImage jitter = base;
    for (size_t i = 0; i < jitter.mean.size(); ++i)
        jitter.mean[i] = jitter.mean[i] * (1.0f + 1e-4f * std::sin(float(i) * 12.9898f));
    const PtCompareResult quiet = tv::comparePtImages(base, jitter);
    std::printf("    low noise: limit %.4f, max rel diff %.4f%%\n", quiet.imageRelLimit,
                100.0 * std::max({quiet.imageRelDiff[0], quiet.imageRelDiff[1],
                                  quiet.imageRelDiff[2]}));
    TV_CHECK(quiet.passed());

    // 1% shift of the red channel: fails, and the limit is tighter than the old 2%.
    PtImage shifted = base;
    for (vec3& c : shifted.mean)
        c.x *= 1.01f;
    const PtCompareResult shiftedQuiet = tv::comparePtImages(base, shifted);
    std::printf("    low noise, 1%% red shift: rel diff %.4f%% > limit %.4f%% -> %s\n",
                100.0 * shiftedQuiet.imageRelDiff[0], 100.0 * shiftedQuiet.imageRelLimit,
                shiftedQuiet.passed() ? "passed" : "failed");
    TV_CHECK(shiftedQuiet.imageRelLimit < 0.02);
    TV_CHECK(!shiftedQuiet.passed());

    // Noisier pair (per-sample variance 0.1 luminance^2): the same 1% shift passes.
    PtImage noisy = base;
    for (size_t i = 0; i < noisy.mean.size(); ++i) {
        const float lum = tv::pt::luminance(noisy.mean[i]);
        noisy.lumSecondMoment[i] = lum * lum * 1.1f;
    }
    PtImage noisyShifted = noisy;
    for (vec3& c : noisyShifted.mean)
        c.x *= 1.01f;
    const PtCompareResult noisyResult = tv::comparePtImages(noisy, noisyShifted);
    std::printf("    noisy, 1%% red shift: limit %.4f%%, rel diff %.4f%% -> %s\n",
                100.0 * noisyResult.imageRelLimit, 100.0 * noisyResult.imageRelDiff[0],
                noisyResult.passed() ? "passed" : "failed");
    TV_CHECK(noisyResult.imageRelLimit > 0.01);
    TV_CHECK(noisyResult.passed());
}

// M7: with LOD on, a solid cube of one material, aligned to the node cells (so the collapsed
// scene has exactly the same surface), under a constant sky gives the analytic value on every
// pixel: a hit is the emission plus albedo times the sky (one bounce, every bounce leaves the
// convex cube and sees the sky), a miss is the sky. Some hits are collapsed cells (lodLevel > 0).
TV_TEST(path_reference_lod_solid_cube_analytic) {
    VoxelTree tree{4};
    Materials materials{};
    // 511 / 1023: exact in the 10-bit LOD albedo, so a blended cell reproduces the material.
    const float albedo = 511.0f / 1023.0f;
    materials[1] = material(vec3(albedo), vec3(1.0f));
    tree.fillBox({64, 64, 64}, {128, 128, 128}, attr(1));
    std::vector<tv::voxel::LodMaterial> lodMaterials(materials.size());
    for (size_t i = 0; i < materials.size(); ++i) {
        lodMaterials[i].albedo = materials[i].albedo;
        lodMaterials[i].emission = materials[i].emission;
    }
    const tv::voxel::LodData lod = tv::voxel::buildLod(tree, lodMaterials);
    const LightList lights = tv::buildLightList(tree, materials);

    // Camera 200 voxels from the cube's centre, looking along +z at it.
    const Camera camera = makeCamera({96.0f, 96.0f, -104.0f}, 0.0f, 0.0f);
    constexpr uint32_t kSize = 32;
    FrameUniforms frame = makeFrame(camera, kSize, kSize, 1);
    attachLights(frame, lights);
    const float sky = 0.25f;
    frame.skyZenith = vec3(sky);
    frame.skyHorizon = vec3(sky);
    frame.skyGround = vec3(sky);
    frame.lodScale = tv::voxel::lodScale(8.0f, frame.tanHalfFovY, kSize);

    // The LOD path is really exercised: some pixels hit a cell of level > 0.
    const tv::voxel::LodView view{lod.nodes, frame.cameraPosition, frame.lodScale, 0, lod.records};
    uint32_t hits = 0;
    uint32_t coarseHits = 0;
    for (uint32_t py = 0; py < kSize; ++py) {
        for (uint32_t px = 0; px < kSize; ++px) {
            const tv::voxel::RayHit h =
                tv::voxel::raycast(tree, tv::cameraRay(frame, px, py), kInf, &view);
            if (h.hit)
                ++hits;
            if (h.hit && h.lodLevel > 0)
                ++coarseHits;
        }
    }
    TV_CHECK(hits > 0);
    TV_CHECK(coarseHits > 0);

    const float hitValue = 1.0f + albedo * sky;
    const PtImage withLod = tv::renderReference(tree, materials, lights, frame, 2, 1, &lod);
    const PtImage withoutLod = tv::renderReference(tree, materials, lights, frame, 2, 1);
    int wrong = 0;
    for (uint32_t py = 0; py < kSize; ++py) {
        for (uint32_t px = 0; px < kSize; ++px) {
            const tv::voxel::RayHit plain =
                tv::voxel::raycast(tree, tv::cameraRay(frame, px, py), kInf);
            const vec3 want = plain.hit ? vec3(hitValue) : vec3(sky);
            const size_t i = size_t(py) * kSize + px;
            if (!nearRel(withLod.mean[i], want, 1e-4f) ||
                !nearRel(withoutLod.mean[i], want, 1e-4f))
                ++wrong;
        }
    }
    TV_CHECK_EQ(wrong, 0);
}

// M7 Surface (pt_common.hpp): a voxel id reads the material table (material clamped to the last
// entry), a LOD id reads its LodRecord (albedo and emission decoded as lod.hpp packs them, the
// material clamped too).
TV_TEST(path_surface_of_voxel_and_record) {
    Materials materials{};
    materials[7] = material(vec3(0.1f, 0.2f, 0.3f), vec3(1.0f, 2.0f, 3.0f));
    materials[tv::kMaxMaterials - 1] = material(vec3(0.4f, 0.5f, 0.6f), vec3(0.0f));

    // Level 0: id = material | storedNormal << 16.
    const tv::pt::Surface v =
        tv::pt::surfaceOf(materials.data(), nullptr, 0, 7u | (0x1234u << 16));
    TV_CHECK(v.albedo == vec3(0.1f, 0.2f, 0.3f));
    TV_CHECK(v.emission == vec3(1.0f, 2.0f, 3.0f));
    TV_CHECK_EQ(v.storedNormal, uint16_t(0x1234));
    TV_CHECK_EQ(v.material, uint16_t(7));

    // The last table entry is not clamped; ids beyond it clamp to it (5000 > kMaxMaterials - 1 =
    // 4095; VoxelAttr::material is uint16, so ids up to 65535 can occur).
    TV_CHECK_EQ(tv::pt::surfaceOf(materials.data(), nullptr, 0, tv::kMaxMaterials - 1u).material,
                uint16_t(tv::kMaxMaterials - 1));
    const tv::pt::Surface clamped = tv::pt::surfaceOf(materials.data(), nullptr, 0, 5000u);
    TV_CHECK(clamped.albedo == materials[tv::kMaxMaterials - 1].albedo);
    TV_CHECK_EQ(clamped.material, uint16_t(tv::kMaxMaterials - 1));

    // Level > 0: id = LodRecord index (record material ids clamp the same way).
    std::vector<tv::voxel::LodRecord> records(2);
    records[0].albedo = tv::voxel::packLodAlbedo(vec3(0.25f, 0.5f, 0.75f));
    records[0].emission = tv::voxel::packRgb9e5(vec3(1.0f, 2.0f, 4.0f));
    records[0].normalMaterial = 0x42u | (5000u << 16);
    records[1].albedo = tv::voxel::packLodAlbedo(vec3(0.9f, 0.1f, 0.0f));
    records[1].emission = tv::voxel::packRgb9e5(vec3(0.0f));
    records[1].normalMaterial = 0x17u | (9u << 16);

    const tv::pt::Surface r = tv::pt::surfaceOf(materials.data(), records.data(), 3, 0);
    TV_CHECK(r.albedo == tv::voxel::unpackLodAlbedo(records[0].albedo));
    TV_CHECK(r.emission == vec3(1.0f, 2.0f, 4.0f));
    TV_CHECK_EQ(r.storedNormal, uint16_t(0x42));
    TV_CHECK_EQ(r.material, uint16_t(tv::kMaxMaterials - 1));

    const tv::pt::Surface r1 = tv::pt::surfaceOf(materials.data(), records.data(), 1, 1);
    TV_CHECK(r1.albedo == tv::voxel::unpackLodAlbedo(records[1].albedo));
    TV_CHECK(r1.emission == vec3(0.0f));
    TV_CHECK_EQ(r1.storedNormal, uint16_t(0x17));
    TV_CHECK_EQ(r1.material, uint16_t(9));

    // surfaceId: the attribute word at level 0, the record index above it.
    TV_CHECK_EQ(tv::pt::surfaceId(0, 99, VoxelAttr{5, 0x8001}), 5u | (0x8001u << 16));
    TV_CHECK_EQ(tv::pt::surfaceId(2, 99, VoxelAttr{5, 0x8001}), 99u);
}

// M13c detail floor (LodView::minCell 8): a lit emissive voxel scene still gets emissive NEE. The
// lamp sits in collapsed cells, which the floor draws, so the light is reached through its cell
// (NEE only, weight 1). With NEE disabled (no light list) the radiance differs, and every sample
// is finite and non-negative.
TV_TEST(path_detail_floor_nee_contributes) {
    // A closed box with a solid 16^3 emissive block (material 2) in its middle: aligned 8-voxel
    // cells, solid, so the floor keeps them as emissive collapsed cells. (A one-voxel lamp in
    // the ceiling would be mostly air in its 8-voxel cell and vanish under the majority rule.)
    LampScene scene;
    scene.materials[1] = material(vec3(0.5f), vec3(0.0f));
    scene.materials[2] = material(vec3(0.5f), vec3(5.0f));
    buildHollowBox(scene.tree, 64, 1, 1);
    scene.tree.fillBox({24, 24, 24}, {40, 40, 40}, attr(2));
    scene.lights = tv::buildLightList(scene.tree, scene.materials);
    const Camera camera = makeCamera({32.0f, 12.0f, 8.0f}, 0.0f, 0.0f);
    scene.frame = makeFrame(camera, 24, 16, 1);
    attachLights(scene.frame, scene.lights);
    scene.frame.seed = 3;
    std::vector<tv::voxel::LodMaterial> lodMaterials(scene.materials.size());
    for (size_t i = 0; i < scene.materials.size(); ++i) {
        lodMaterials[i].albedo = scene.materials[i].albedo;
        lodMaterials[i].emission = scene.materials[i].emission;
    }
    const tv::voxel::LodData lod = tv::voxel::buildLod(scene.tree, lodMaterials);
    scene.frame.lodMinCell = 8;   // the floor: leaves of 8 voxels or coarser at any distance
    scene.frame.lodScale = 0.0f;  // no distance rule: the floor alone makes the collapsed cells

    // The floor is really exercised: primary rays hit cells of level > 0.
    const tv::voxel::LodView view{lod.nodes, scene.frame.cameraPosition, scene.frame.lodScale, 8,
                                  lod.records};
    uint32_t coarseHits = 0;
    for (uint32_t py = 0; py < scene.frame.height; ++py) {
        for (uint32_t px = 0; px < scene.frame.width; ++px) {
            const tv::voxel::RayHit h =
                tv::voxel::raycast(scene.tree, tv::cameraRay(scene.frame, px, py), kInf, &view);
            if (h.hit && h.lodLevel > 0)
                ++coarseHits;
        }
    }
    TV_CHECK(coarseHits > 0);

    const PtImage withNee = tv::renderReference(scene.tree, scene.materials, scene.lights,
                                                scene.frame, 256, 1, &lod);
    const LightList noLights{}; // NEE disabled: an empty light list (the reference's light count)
    const PtImage noNee = tv::renderReference(scene.tree, scene.materials, noLights,
                                              scene.frame, 256, 1, &lod);

    bool finite = true;
    double sumWith = 0.0;
    float maxDiff = 0.0f;
    for (size_t i = 0; i < withNee.mean.size(); ++i) {
        const vec3 a = withNee.mean[i];
        const vec3 b = noNee.mean[i];
        for (int c = 0; c < 3; ++c) {
            finite = finite && std::isfinite(a[c]) && std::isfinite(b[c]) && a[c] >= 0.0f &&
                     b[c] >= 0.0f;
            sumWith += double(a[c]);
            maxDiff = std::max(maxDiff, std::fabs(a[c] - b[c]));
        }
    }
    std::printf("    floor NEE: coarse hits %u, sum with NEE %.4f, max |diff| %.4g\n", coarseHits,
                sumWith, double(maxDiff));
    TV_CHECK(finite);
    TV_CHECK(sumWith > 0.0);
    TV_CHECK(maxDiff > 0.0f);
}
