// Tests of physics/scene.hpp (M9): free fall, resting and baking, stacks, friction,
// speculative contacts, slot reuse and determinism.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <vector>

#include "core/math.hpp"
#include "physics/scene.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::physics::PhysicsScene;
using tv::physics::PhysicsSettings;
using tv::physics::StepStats;
using tv::voxel::LodMaterial;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

std::vector<LodMaterial> testMaterials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.5f, 0.5f, 0.5f};
    return m;
}

// A 16^3 solid cube in body-local voxels.
std::unique_ptr<VoxelTree> makeCube() {
    auto tree = std::make_unique<VoxelTree>(2); // extent 16
    tree->fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{1, 0});
    return tree;
}

// A world of rootLevel 5 (extent 1024) with a solid floor occupying y in [0, floorTop).
void addFloor(World& world, int32_t floorTop) {
    world.fillBox(ivec3{0, 0, 0}, ivec3{1024, floorTop, 1024}, VoxelAttr{1, 0});
}

bool sameVec(vec3 a, vec3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
}
bool sameQuat(tv::voxel::quat a, tv::voxel::quat b) {
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

} // namespace

TV_TEST(PhysicsScene_freeFallClosedForm) {
    World world(5, testMaterials(), 1);
    PhysicsSettings settings;
    settings.maxCellsPerSubstep = 1.0e6f; // the speed cap is not part of this check
    PhysicsScene scene(settings);
    const uint32_t id = scene.addBody(makeCube(), vec3{500.0f, 900.0f, 500.0f});
    const float y0 = scene.body(id)->position.y;

    const int steps = 60;
    StepStats stats;
    for (int s = 0; s < steps; ++s)
        stats = scene.step(world);
    TV_CHECK_EQ(stats.contacts, 0u);

    // Semi-implicit Euler with damping: v <- (v + g h) d, x <- x + v h, d = 1 / (1 + h c).
    const double h = double(settings.dt) / settings.substeps;
    const double N = double(steps) * settings.substeps;
    const double g = tv::physics::kGravity;
    const double d = 1.0 / (1.0 + h * settings.linearDamping);
    const double sumD = d * (1.0 - std::pow(d, N)) / (1.0 - d);
    const double expectedDrop = h * h * g * d / (1.0 - d) * (N - sumD);
    const double actualDrop = double(y0) - double(scene.body(id)->position.y);
    TV_CHECK(std::fabs(actualDrop - expectedDrop) <= 1e-3 * expectedDrop);
    TV_CHECK(std::fabs(double(scene.body(id)->position.x) - 500.0 - 8.0) < 1e-3);
}

TV_TEST(PhysicsScene_cubeRestsAndBakes) {
    World world(5, testMaterials(), 1);
    addFloor(world, 8);
    PhysicsScene scene; // defaults: bake on
    const uint32_t id = scene.addBody(makeCube(), vec3{512.0f, 58.0f, 512.0f});
    const uint64_t before = world.voxelCount();

    int asleepAt = -1;
    bool baked = false;
    uint64_t bakedVoxels = 0;
    for (int s = 0; s < 240; ++s) {
        const StepStats stats = scene.step(world);
        if (s == 60) {
            // 1 s in: resting on the floor (bottom face at y = 8), nearly still.
            const tv::physics::RigidBody* b = scene.body(id);
            TV_REQUIRE(b != nullptr);
            TV_CHECK(std::fabs((b->position.y - 8.0f) - 8.0f) <= 1.0f);
            TV_CHECK(tv::length(b->linearVelocity) < 8.0f);
        }
        if (asleepAt < 0) {
            const tv::physics::RigidBody* b = scene.body(id);
            if (b && !b->awake)
                asleepAt = s;
        }
        for (uint32_t baken : stats.baked)
            baked = baked || baken == id;
        if (baked && bakedVoxels == 0)
            bakedVoxels = world.voxelCount() - before;
    }
    TV_CHECK(asleepAt >= 0 && asleepAt < 180);
    TV_CHECK(baked);
    TV_CHECK(scene.body(id) == nullptr);
    const double voxels = 16.0 * 16.0 * 16.0;
    TV_CHECK(std::fabs(double(bakedVoxels) - voxels) <= 0.02 * voxels);
    auto retired = scene.takeRetiredShapes();
    TV_CHECK_EQ(retired.size(), size_t(1));
}

TV_TEST(PhysicsScene_stackOfFourStays) {
    World world(5, testMaterials(), 1);
    addFloor(world, 8);
    PhysicsSettings settings;
    settings.bake = false;
    PhysicsScene scene(settings);
    uint32_t ids[4];
    float x0[4], z0[4];
    for (int i = 0; i < 4; ++i) {
        ids[i] = scene.addBody(makeCube(), vec3{512.0f, 40.0f + 20.0f * float(i), 512.0f});
        x0[i] = scene.body(ids[i])->position.x;
        z0[i] = scene.body(ids[i])->position.z;
    }
    for (int s = 0; s < 300; ++s)
        scene.step(world);
    for (int i = 0; i < 4; ++i) {
        const tv::physics::RigidBody* b = scene.body(ids[i]);
        TV_REQUIRE(b != nullptr);
        TV_CHECK(std::fabs(b->position.x - x0[i]) < 2.0f);
        TV_CHECK(std::fabs(b->position.z - z0[i]) < 2.0f);
        TV_CHECK(std::fabs(b->position.y - (16.0f + 16.0f * float(i))) < 2.0f);
        TV_CHECK(!b->awake);
    }
}

TV_TEST(PhysicsScene_frictionStopsSlide) {
    World world(5, testMaterials(), 1);
    addFloor(world, 8);
    PhysicsSettings settings;
    settings.bake = false;
    PhysicsScene scene(settings);
    const uint32_t id = scene.addBody(makeCube(), vec3{512.0f, 9.0f, 512.0f}, vec3{300.0f, 0.0f, 0.0f});
    const float x0 = scene.body(id)->position.x;
    for (int s = 0; s < 180; ++s)
        scene.step(world);
    const tv::physics::RigidBody* b = scene.body(id);
    TV_REQUIRE(b != nullptr);
    // Coulomb deceleration mu g: stopping distance v^2 / (2 mu g) = about 19 voxels.
    const float moved = b->position.x - x0;
    TV_CHECK(moved > 5.0f && moved < 40.0f);
    TV_CHECK(std::fabs(b->linearVelocity.x) < 8.0f);
    TV_CHECK(!b->awake);
}

TV_TEST(PhysicsScene_fastCubeDoesNotTunnel) {
    World world(5, testMaterials(), 1);
    addFloor(world, 4); // 4 voxels thick
    PhysicsSettings settings;
    settings.bake = false;
    PhysicsScene scene(settings);
    // Speed cap: maxCellsPerSubstep * cellSize / h = 2 * 4 * 240 = 1920 voxels / s.
    const uint32_t id = scene.addBody(makeCube(), vec3{512.0f, 100.0f, 512.0f}, vec3{0.0f, -1920.0f, 0.0f});
    float lowest = 1e9f;
    for (int s = 0; s < 120; ++s) {
        scene.step(world);
        const tv::physics::RigidBody* b = scene.body(id);
        TV_REQUIRE(b != nullptr);
        lowest = std::min(lowest, b->position.y - 8.0f);
    }
    TV_CHECK(lowest > 2.0f);
    const tv::physics::RigidBody* b = scene.body(id);
    TV_CHECK(std::fabs((b->position.y - 8.0f) - 4.0f) < 1.5f);
}

TV_TEST(PhysicsScene_slotReuseDelayed) {
    World world(5, testMaterials(), 1);
    PhysicsScene scene;
    const uint32_t a = scene.addBody(makeCube(), vec3{100.0f, 300.0f, 100.0f});
    const uint32_t b = scene.addBody(makeCube(), vec3{300.0f, 300.0f, 300.0f});
    scene.removeBody(a);
    scene.step(world);
    scene.markFrame();
    TV_CHECK(scene.addBody(makeCube(), vec3{500.0f, 300.0f, 500.0f}) != a);
    scene.step(world);
    scene.markFrame();
    const uint32_t c = scene.addBody(makeCube(), vec3{700.0f, 300.0f, 700.0f});
    TV_CHECK_EQ(c, a);
    TV_CHECK(scene.body(b) != nullptr);
    TV_CHECK_EQ(scene.bodyCount(), 3u);
}

TV_TEST(PhysicsScene_slotReuseNeedsFrames) {
    // Several steps without markFrame (an app running several steps per frame) do not free
    // the slot; the reuse needs two further frames as well.
    World world(5, testMaterials(), 1);
    PhysicsScene scene;
    const uint32_t a = scene.addBody(makeCube(), vec3{100.0f, 300.0f, 100.0f});
    scene.addBody(makeCube(), vec3{300.0f, 300.0f, 300.0f});
    scene.removeBody(a);
    for (int s = 0; s < 5; ++s)
        scene.step(world);
    TV_CHECK(scene.addBody(makeCube(), vec3{500.0f, 300.0f, 500.0f}) != a);
    scene.markFrame();
    TV_CHECK(scene.addBody(makeCube(), vec3{700.0f, 300.0f, 700.0f}) != a);
    scene.markFrame();
    TV_CHECK_EQ(scene.addBody(makeCube(), vec3{900.0f, 300.0f, 900.0f}), a);
}

TV_TEST(PhysicsScene_killPlaneRemovesFallers) {
    World world(5, testMaterials(), 1);
    PhysicsSettings settings;
    settings.killY = 100.0f;
    PhysicsScene scene(settings);
    const uint32_t low = scene.addBody(makeCube(), vec3{500.0f, 150.0f, 500.0f});
    const uint32_t high = scene.addBody(makeCube(), vec3{300.0f, 600.0f, 300.0f});
    std::vector<uint32_t> killed;
    for (int s = 0; s < 20; ++s) {
        const StepStats stats = scene.step(world);
        killed.insert(killed.end(), stats.killed.begin(), stats.killed.end());
    }
    // The low body falls below y = 100 after about 10 steps; the high one is still above.
    TV_REQUIRE(killed.size() == 1);
    TV_CHECK_EQ(killed[0], low);
    TV_CHECK(scene.body(low) == nullptr);
    TV_REQUIRE(scene.body(high) != nullptr);
    TV_CHECK(scene.body(high)->position.y > 100.0f);
    TV_CHECK_EQ(scene.bodyCount(), 1u);
    auto retired = scene.takeRetiredShapes();
    TV_CHECK_EQ(retired.size(), size_t(1));
}

TV_TEST(PhysicsScene_spinIsCapped) {
    // A spin far above the reach cap is cut to |w| * R <= maxCellsPerSubstep * cellSize / h,
    // R = the cube's centre of mass to a corner of its bounds (8 sqrt 3 voxels).
    World world(5, testMaterials(), 1);
    PhysicsScene scene;
    const uint32_t id = scene.addBody(makeCube(), vec3{512.0f, 512.0f, 512.0f}, vec3{},
                                      vec3{1.0e4f, 0.0f, 0.0f});
    scene.step(world);
    const tv::physics::RigidBody* b = scene.body(id);
    TV_REQUIRE(b != nullptr);
    const double h = double(scene.settings().dt) / scene.settings().substeps;
    const double cap = double(scene.settings().maxCellsPerSubstep) * b->collision.cellSize / h;
    const double R = std::sqrt(3.0) * 8.0;
    const double spin = tv::length(b->angularVelocity);
    TV_CHECK(spin > 0.0);
    TV_CHECK(spin * R <= cap * 1.001);
}

TV_TEST(PhysicsScene_deterministic) {
    auto run = []() {
        World world(5, testMaterials(), 1);
        addFloor(world, 8);
        PhysicsSettings settings;
        settings.bake = false;
        PhysicsScene scene(settings);
        scene.addBody(makeCube(), vec3{512.0f, 40.0f, 512.0f}, vec3{50.0f, 0.0f, 0.0f});
        scene.addBody(makeCube(), vec3{512.0f, 70.0f, 512.0f});
        scene.addBody(makeCube(), vec3{530.0f, 120.0f, 515.0f}, vec3{0.0f, 0.0f, -30.0f},
                      vec3{0.1f, 0.2f, 0.0f});
        for (int s = 0; s < 120; ++s)
            scene.step(world);
        return scene;
    };
    const PhysicsScene a = run();
    const PhysicsScene b = run();
    TV_CHECK_EQ(a.slotCount(), b.slotCount());
    for (uint32_t id = 0; id < a.slotCount(); ++id) {
        const tv::physics::RigidBody* ba = a.body(id);
        const tv::physics::RigidBody* bb = b.body(id);
        TV_REQUIRE(ba != nullptr && bb != nullptr);
        TV_CHECK(sameVec(ba->position, bb->position));
        TV_CHECK(sameQuat(ba->orientation, bb->orientation));
        TV_CHECK(sameVec(ba->linearVelocity, bb->linearVelocity));
        TV_CHECK(sameVec(ba->angularVelocity, bb->angularVelocity));
    }
}


TV_TEST(PhysicsScene_bakeSnapsSmallTilt) {
    // A crate tilted by 0.02 rad (within the 0.05 rad bake snap) and resting on the floor
    // bakes into exactly its 16^3 voxels: the snap makes its voxel centres map onto whole voxels.
    World world(5, testMaterials(), 1);
    addFloor(world, 8);
    PhysicsScene scene;
    const uint32_t id = scene.addBody(makeCube(), vec3{512.0f, 58.0f, 512.0f});
    scene.body(id)->orientation = tv::voxel::quatFromAxisAngle(vec3{0.0f, 1.0f, 0.0f}, 0.02f);
    const uint64_t before = world.voxelCount();
    uint64_t bakedVoxels = 0;
    bool baked = false;
    for (int s = 0; s < 240 && !baked; ++s) {
        const StepStats stats = scene.step(world);
        for (uint32_t baken : stats.baked)
            baked = baked || baken == id;
        if (baked)
            bakedVoxels = world.voxelCount() - before;
    }
    TV_CHECK(baked);
    TV_CHECK_EQ(bakedVoxels, uint64_t(16 * 16 * 16));
}
