// Tests for moving voxel objects in the CPU renderers (M8): the traversal check against
// synthesized GPU texels (render/traversal_check), and the path reference with objects
// (render/path_reference): an emissive object seen directly, and an object casting a shadow.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/path_reference.hpp"
#include "render/traversal_check.hpp"
#include "test.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "material_table.hpp"

namespace {

using tv::Camera;
using tv::DecodedVisibility;
using tv::FrameUniforms;
using tv::GpuMaterial;
using tv::LightList;
using tv::VisibilityTexel;
using tv::vec3;
using tv::ivec3;
using tv::voxel::ObjectSlot;
using tv::voxel::Ray;
using tv::voxel::RigidTransform;
using tv::voxel::SceneHit;
using tv::voxel::SceneObject;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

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

// Frame for `camera` with the sky set to `sky` (uniform) and no sun, `maxBounces` bounces.
FrameUniforms makeFrame(const Camera& camera, uint32_t width, uint32_t height, uint32_t maxBounces,
                        vec3 sky, uint32_t extent) {
    FrameUniforms frame{};
    tv::fillCameraUniforms(camera, width, height, frame);
    frame.debugView = 0;
    frame.frameIndex = 0;
    frame.countUnique = 0;
    frame.extent = extent;
    frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
    frame.sunRadiance = vec3{};
    frame.sunCosAngle = std::cos(0.01f);
    frame.skyZenith = sky;
    frame.skyHorizon = sky;
    frame.skyGround = sky;
    frame.maxBounces = maxBounces;
    frame.seed = 1;
    return frame;
}

RigidTransform placed(vec3 position, vec3 pivot, tv::voxel::quat rotation = {}) {
    RigidTransform t;
    t.rotation = rotation;
    t.position = position;
    t.pivot = pivot;
    return t;
}

// The visibility texel the GPU would write for a scene hit (gpu_types.hpp layout).
VisibilityTexel texelOf(const SceneHit& scene) {
    DecodedVisibility d;
    d.hit = scene.hit.hit;
    if (d.hit) {
        d.voxel = scene.hit.voxel;
        d.normal = scene.hit.normal;
        d.t = scene.hit.t;
        d.material = scene.hit.attr.material;
        d.storedNormal = scene.hit.attr.normal;
        d.instance = scene.instance;
    } else {
        d.t = kInf;
    }
    return tv::packVisibility(d);
}

// Hollow-free solid floor of material 1 at y in [0, 1), `extent` voxels wide.
void buildFloor(VoxelTree& tree, int32_t extent) {
    tree.fillBox({0, 0, 0}, {extent, 1, extent}, attr(1));
}

// Traversal check of the scene (a floor and two moving objects), with texels from
// raycastScene: passes, and an injected out-of-range instance is detected.
TV_TEST(ObjectRenderTraversalSynthetic) {
    constexpr int32_t kExtent = 128;
    VoxelTree world{5};
    buildFloor(world, kExtent);

    VoxelTree crate{4};
    crate.fillBox({0, 0, 0}, {16, 16, 16}, attr(2));
    VoxelTree rock{4};
    rock.fillBox({0, 0, 0}, {12, 12, 12}, attr(2));

    const vec3 pivotCrate(8.0f, 8.0f, 8.0f);
    const vec3 pivotRock(6.0f, 6.0f, 6.0f);
    std::vector<SceneObject> objects(2);
    objects[0].shape = &crate;
    objects[0].transform = placed({64.0f, 10.0f, 64.0f}, pivotCrate);
    objects[0].prevTransform = objects[0].transform;
    objects[1].shape = &rock;
    objects[1].transform = placed({80.0f, 8.0f, 60.0f}, pivotRock,
                                  tv::voxel::quatFromAxisAngle(vec3(0.0f, 1.0f, 0.0f), 0.7f));
    objects[1].prevTransform = objects[1].transform;
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);

    // Looks along -x at the floor 3 voxels below the camera, 36 voxels ahead.
    Camera camera;
    camera.position = vec3(100.0f, 4.0f, 64.0f);
    camera.yaw = -1.5707963f;
    camera.pitch = std::atan2(-3.0f, 36.0f);
    constexpr uint32_t kW = 64, kH = 36;
    const FrameUniforms frame = makeFrame(camera, kW, kH, 1, vec3(1.0f), kExtent);

    std::vector<VisibilityTexel> texels(size_t(kW) * kH);
    uint64_t objectHits = 0;
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const SceneHit scene = tv::voxel::raycastScene(
                world, nullptr, slots, tv::cameraRay(frame, x, y), kInf);
            if (scene.instance > 0)
                ++objectHits;
            texels[size_t(y) * kW + x] = texelOf(scene);
        }
    }
    TV_CHECK(objectHits > 0);

    const tv::TraversalCheckResult clean =
        tv::checkTraversal(world, frame, texels.data(), 1, nullptr, slots);
    if (!clean.passed())
        std::printf("    %s\n", clean.firstMismatch.c_str());
    TV_CHECK(clean.passed());
    TV_CHECK(clean.mismatches == 0);
    TV_CHECK(clean.exactMatches + clean.grazing == uint64_t(kW) * kH);

    // Injected wrong instance: the first object-hit texel claims a slot that does not exist.
    std::vector<VisibilityTexel> wrong = texels;
    for (VisibilityTexel& texel : wrong) {
        DecodedVisibility d = tv::unpackVisibility(texel);
        if (d.hit && d.instance > 0) {
            d.instance = uint32_t(slots.size()) + 1;
            texel = tv::packVisibility(d);
            break;
        }
    }
    const tv::TraversalCheckResult bad =
        tv::checkTraversal(world, frame, wrong.data(), 1, nullptr, slots);
    TV_CHECK(!bad.passed());
    TV_CHECK(bad.mismatches >= 1);
}

// An emissive object seen directly (no bounces) contributes its emission, exactly.
TV_TEST(ObjectRenderEmissiveDirect) {
    VoxelTree world{4}; // empty
    LightList lights;
    Materials materials{};
    materials[2] = material(vec3(0.5f), vec3(5.0f));

    VoxelTree lamp{4};
    lamp.fillBox({0, 0, 0}, {16, 16, 16}, attr(2));
    std::vector<SceneObject> objects(1);
    objects[0].shape = &lamp;
    objects[0].transform = placed({32.0f, 32.0f, 20.0f}, vec3(8.0f, 8.0f, 8.0f));
    objects[0].prevTransform = objects[0].transform;
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);

    Camera camera;
    camera.position = vec3(32.0f, 32.0f, 0.0f);
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;
    const FrameUniforms frame = makeFrame(camera, 16, 16, 0, vec3{}, 64);

    // The centre pixel sees the lamp's front face (z = 12) at a distance of 12.
    const vec3 L = tv::tracePathSample(world, materials, lights, frame, 8, 8, 0, nullptr, slots);
    if (!(L.x == 5.0f && L.y == 5.0f && L.z == 5.0f))
        std::printf("    emissive object sample = (%g,%g,%g)\n", L.x, L.y, L.z);
    TV_CHECK(L.x == 5.0f && L.y == 5.0f && L.z == 5.0f);

    // Without the object the same pixel sees nothing (empty world, no sky): black.
    const vec3 none = tv::tracePathSample(world, materials, lights, frame, 8, 8, 0);
    TV_CHECK(none.x == 0.0f && none.y == 0.0f && none.z == 0.0f);
}

// A black 16-voxel cube hovering 1 voxel above a white floor shadows the floor under it: the
// floor pixel under the cube, averaged over samples, is far darker than without the cube,
// while without the cube it is exactly albedo * sky.
TV_TEST(ObjectRenderShadow) {
    constexpr int32_t kExtent = 128;
    VoxelTree world{5};
    buildFloor(world, kExtent);
    LightList lights;
    Materials materials{};
    materials[1] = material(vec3(0.5f), vec3(0.0f));
    materials[3] = material(vec3(0.0f), vec3(0.0f));

    VoxelTree crate{4};
    crate.fillBox({0, 0, 0}, {16, 16, 16}, attr(3));
    std::vector<SceneObject> objects(1);
    objects[0].shape = &crate;
    objects[0].transform = placed({64.0f, 10.0f, 64.0f}, vec3(8.0f, 8.0f, 8.0f));
    objects[0].prevTransform = objects[0].transform;
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    const std::vector<ObjectSlot> noSlots;

    Camera camera;
    camera.position = vec3(100.0f, 4.0f, 64.0f);
    camera.yaw = -1.5707963f;
    camera.pitch = std::atan2(-3.0f, 36.0f);
    constexpr uint32_t kW = 64, kH = 36;
    const FrameUniforms frame = makeFrame(camera, kW, kH, 1, vec3(1.0f), kExtent);

    // The floor pixel (seen through the scene) whose voxel is closest to the cube's centre.
    uint32_t bestX = 0, bestY = 0;
    int bestScore = std::numeric_limits<int>::max(); // |dx| + |dz| from the cube's centre
    for (uint32_t y = 0; y < kH; ++y) {
        for (uint32_t x = 0; x < kW; ++x) {
            const SceneHit scene = tv::voxel::raycastScene(
                world, nullptr, slots, tv::cameraRay(frame, x, y), kInf);
            if (!scene.hit.hit || scene.instance != 0 || scene.hit.voxel.y != 0)
                continue;
            const int score = std::abs(scene.hit.voxel.x - 64) + std::abs(scene.hit.voxel.z - 64);
            if (score < bestScore) {
                bestScore = score;
                bestX = x;
                bestY = y;
            }
        }
    }
    // The cube covers x, z in [56, 72) (centre 64, 16 voxels); the pixel must see its shadow.
    std::printf("    floor pixel (%u,%u) sees voxel offset %d\n", bestX, bestY, bestScore);
    TV_CHECK(bestScore < 8);

    constexpr uint32_t kSamples = 256;
    vec3 with{};
    vec3 without{};
    for (uint32_t s = 0; s < kSamples; ++s) {
        with = with + tv::tracePathSample(world, materials, lights, frame, bestX, bestY, s,
                                          nullptr, slots);
        without = without + tv::tracePathSample(world, materials, lights, frame, bestX, bestY,
                                                s, nullptr, noSlots);
    }
    with = with * (1.0f / float(kSamples));
    without = without * (1.0f / float(kSamples));
    std::printf("    floor pixel (%u,%u): with cube %.4f, without %.4f\n", bestX, bestY,
                double(with.x), double(without.x));

    // Without the cube: albedo 0.5 under a uniform sky of 1 (every bounce escapes).
    TV_CHECK(std::fabs(without.x - 0.5f) <= 1e-4f);
    TV_CHECK(std::fabs(without.y - 0.5f) <= 1e-4f);
    // With the cube the upward bounces mostly hit it (black, so they contribute nothing).
    TV_CHECK(with.x < 0.7f * without.x);
}

} // namespace

// The object's -x face lies in the world voxel's -x plane (x = 10) and both cover the ray: the
// two hits share t = 15 and differ in instance. The GPU's object hit at that t is grazing; at
// t + 0.5 it is a mismatch.
TV_TEST(ObjectRenderCoplanarInstanceGrazing) {
    VoxelTree world{2};
    world.set(ivec3{10, 0, 0}, attr(3));
    VoxelTree shape{1};
    shape.set(ivec3{0, 0, 0}, attr(3));
    SceneObject o{&shape, RigidTransform{}, RigidTransform{}};
    o.transform.position = vec3{10.0f, 0.5f, 0.0f};
    o.prevTransform = o.transform;
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(std::span<const SceneObject>(&o, 1));

    Camera camera;
    camera.position = vec3(-5.0f, 0.7f, 0.5f);
    camera.yaw = 1.5707963f;
    const FrameUniforms frame = makeFrame(camera, 1, 1, 1, vec3(1.0f), 64);
    const Ray ray = tv::cameraRay(frame, 0, 0);
    const SceneHit cpu = tv::voxel::raycastScene(world, nullptr, slots, ray, kInf);
    TV_CHECK(cpu.hit.hit);
    TV_CHECK(std::fabs(cpu.hit.t - 15.0f) < 1e-4f);

    DecodedVisibility d;
    d.hit = true;
    d.instance = 1;
    d.voxel = ivec3(0);
    d.normal = ivec3(-1, 0, 0);
    d.material = 3;
    d.storedNormal = 0;
    d.t = 15.0f;
    VisibilityTexel texel = tv::packVisibility(d);
    const tv::TraversalCheckResult ok = tv::checkTraversal(world, frame, &texel, 1, nullptr, slots);
    if (!ok.passed())
        std::printf("    %s\n", ok.firstMismatch.c_str());
    // One pixel is too few for passed() (grazing must stay under 0.5%): check the counts.
    TV_CHECK_EQ(ok.mismatches, uint64_t(0));
    TV_CHECK_EQ(ok.exactMatches + ok.grazing, uint64_t(1));

    // Same object hit half a voxel further along the ray: not coplanar, a mismatch.
    d.t = 15.5f;
    texel = tv::packVisibility(d);
    const tv::TraversalCheckResult far = tv::checkTraversal(world, frame, &texel, 1, nullptr, slots);
    TV_CHECK(far.mismatches >= 1);
}

// A GPU hit naming a slot that is not active is a mismatch, with its own message.
TV_TEST(ObjectRenderGpuInactiveSlot) {
    VoxelTree world{2};
    world.set(ivec3{10, 0, 0}, attr(3));
    VoxelTree empty{1};
    VoxelTree shape{1};
    shape.set(ivec3{0, 0, 0}, attr(3));
    std::vector<SceneObject> objects(2);
    objects[0].shape = &empty; // inactive slot 0
    objects[1].shape = &shape;
    objects[1].transform.position = vec3{30.0f, 0.0f, 0.0f};
    objects[1].prevTransform = objects[1].transform;
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    TV_CHECK(!slots[0].active);
    TV_CHECK(slots[1].active);

    Camera camera;
    camera.position = vec3(-5.0f, 0.7f, 0.5f);
    camera.yaw = 1.5707963f;
    const FrameUniforms frame = makeFrame(camera, 1, 1, 1, vec3(1.0f), 64);

    DecodedVisibility d;
    d.hit = true;
    d.instance = 1; // slot 0: inactive
    d.voxel = ivec3(0);
    d.normal = ivec3(-1, 0, 0);
    d.material = 3;
    d.t = 15.0f;
    const VisibilityTexel texel = tv::packVisibility(d);
    const tv::TraversalCheckResult r = tv::checkTraversal(world, frame, &texel, 1, nullptr, slots);
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.mismatches, uint64_t(1));
    TV_CHECK(r.firstMismatch.find("GPU instance slot inactive") != std::string::npos);
}
