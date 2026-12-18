// Tests of water/buoyancy.hpp (M10): floating and sinking rigid cubes on a water grid over a
// floor, sleeping bodies keeping their loads, and wakeLevelChange.
//
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include "core/math.hpp"
#include "physics/scene.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "water/buoyancy.hpp"
#include "water/water_sim.hpp"

namespace {

using tv::ivec2;
using tv::ivec3;
using tv::vec3;
using tv::physics::PhysicsScene;
using tv::physics::PhysicsSettings;
using tv::voxel::LodMaterial;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;
using tv::water::applyBuoyancy;
using tv::water::BuoyancySettings;
using tv::water::BuoyancyState;
using tv::water::BuoyancyStats;
using tv::water::WaterSettings;
using tv::water::WaterSim;

std::vector<LodMaterial> testMaterials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.5f, 0.5f, 0.5f};
    return m;
}

// A 16^3 solid cube in body-local voxels (centre of mass (8, 8, 8)).
std::unique_ptr<VoxelTree> makeCube() {
    auto tree = std::make_unique<VoxelTree>(2); // extent 16
    tree->fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{1, 0});
    return tree;
}

const float kDt = 1.0f / 60.0f;
const float kLevel = 60.0f;
const float kFloorTop = 4.0f;
const float kDamping = 0.5f;  // 1 / s, water (contract default)
const float kDrag = 4.0f;     // 1 / s, bodies at full submersion (contract default)

WaterSettings waterSettings() {
    WaterSettings w;
    w.damping = kDamping;
    return w;
}

BuoyancySettings buoyancySettings() {
    BuoyancySettings b;
    b.linearDrag = kDrag;
    b.angularDrag = kDrag;
    return b;
}

// The fixture: a floor of voxels y in [0, 4) over the whole world, and a water grid over the
// middle of it (cells x, z in [384, 512)) filled to level 60.
struct Setup {
    World world{5, testMaterials(), 1};
    PhysicsScene scene;
    WaterSim sim{ivec2{384, 384}, 32, 32, waterSettings()};
    BuoyancyState state;

    // minCell: the smallest collision cell (physics::PhysicsSettings::minCellSize).
    explicit Setup(uint32_t minCell = 4) : scene(makeSettings(minCell)) {
        world.fillBox(ivec3{0, 0, 0}, ivec3{1024, 4, 1024}, VoxelAttr{1, 0});
        sim.sampleGround(world, 0, 64);
        sim.fillToLevel(kLevel);
    }
    static PhysicsSettings makeSettings(uint32_t minCell) {
        PhysicsSettings s;
        s.bake = false;
        s.minCellSize = minCell;
        return s;
    }

    // One frame in the order of water/buoyancy.hpp: buoyancy, physics, water.
    void frame(BuoyancyStats* stats = nullptr) {
        applyBuoyancy(scene, sim, state, kDt, buoyancySettings(), stats);
        scene.step(world);
        sim.step(kDt);
    }
};

// Local origin at (448, 75, 448): the centre of mass starts at (456, 83, 456), above the water.
const vec3 kDropOrigin{448.0f, 75.0f, 448.0f};

} // namespace

// A density 0.5 cube settles half submerged and falls asleep (in about 330 frames).
TV_TEST(Buoyancy_lightCubeFloatsHalfSubmerged) {
    Setup s;
    const uint32_t id = s.scene.addBody(makeCube(), kDropOrigin, {}, {}, 0.5f);

    BuoyancyStats stats;
    for (int f = 0; f < 900; ++f)
        s.frame(&stats);
    const auto* b = s.scene.body(id);
    const vec3 c = b->position;
    // Half submerged: the bottom sits 8 voxels under the level, so the centre of mass is at the
    // level (plus the small rise from the displaced volume).
    TV_CHECK(std::fabs(c.y - kLevel) < 2.5f);
    TV_CHECK(c.y - 8.0f > kFloorTop + 1.0f); // above the floor, not touching the world
    TV_CHECK_EQ(stats.bodiesInWater, 1u);
    TV_CHECK(std::fabs(stats.submergedVolume - 0.5 * 4096.0) < 0.15 * 4096.0);
    TV_CHECK(!b->awake);
}

TV_TEST(Buoyancy_heavyCubeSinksAndRests) {
    Setup s;
    const uint32_t id = s.scene.addBody(makeCube(), kDropOrigin, {}, {}, 2.5f);
    for (int f = 0; f < 900; ++f)
        s.frame();
    const vec3 c = s.scene.body(id)->position;
    // Resting on the floor (top at y = 4): the bottom at 4, the centre of mass 8 above it.
    TV_CHECK(std::fabs(c.y - (kFloorTop + 8.0f)) < 1.5f);
    TV_CHECK(std::fabs(s.scene.body(id)->linearVelocity.y) < 8.0f);
}

// The sleeper is the density 2.5 cube resting on the floor under the water.
TV_TEST(Buoyancy_sleepingBodyKeepsLoadAndWakesOnLevelChange) {
    Setup s;
    const uint32_t id = s.scene.addBody(makeCube(), kDropOrigin, {}, {}, 2.5f);
    bool asleep = false;
    for (int f = 0; f < 900 && !asleep; ++f) {
        s.frame();
        asleep = !s.scene.body(id)->awake;
    }
    TV_REQUIRE(asleep);

    // A sleeper keeps pressing on the water under it (its load is rebuilt every frame).
    float loads = 0.0f;
    for (uint32_t k = 0; k < s.sim.depth(); ++k)
        for (uint32_t i = 0; i < s.sim.width(); ++i)
            loads += s.sim.load(i, k);
    TV_CHECK(loads > 0.0f);

    // Unchanged water: the level under the sleeper stays put, so it stays asleep.
    applyBuoyancy(s.scene, s.sim, s.state, kDt, buoyancySettings());
    TV_CHECK(!s.scene.body(id)->awake);

    // Raising the water moves the level under the sleeper by more than wakeLevelChange.
    s.sim.fillToLevel(kLevel + 5.0f);
    applyBuoyancy(s.scene, s.sim, s.state, kDt, buoyancySettings());
    TV_CHECK(s.scene.body(id)->awake);
}

// A cube tilted 30 degrees about z in still water rights itself: its up axis (the local y axis)
// ends within 10 degrees of world up, and it has stopped spinning. The density is 0.1, not 0.5:
// a square-section float is upright-stable only when GM = a / (12 rho) - a (1 - rho) / 2 > 0,
// i.e. rho < 0.21 (at 0.5, GM = -a / 12: a density 0.5 cube settles tilted by 45 degrees and
// sleeps like that).
TV_TEST(Buoyancy_tiltedFloatingCubeRightsItself) {
    Setup s;
    const uint32_t id = s.scene.addBody(makeCube(), kDropOrigin, {}, {}, 0.1f);
    // Rotation about the centre of mass (the position is the centre of mass, kept).
    s.scene.body(id)->orientation = tv::voxel::quatFromAxisAngle(vec3{0.0f, 0.0f, 1.0f},
                                                                  30.0f * 3.14159265f / 180.0f);
    for (int f = 0; f < 600; ++f)
        s.frame();
    const auto* b = s.scene.body(id);
    const tv::physics::mat3 R = tv::physics::rotationMatrix(b->orientation);
    const float upY = R.m[1][1]; // world y of the body's local up axis (R * (0, 1, 0))
    TV_CHECK(upY > std::cos(10.0f * 3.14159265f / 180.0f));
    TV_CHECK(tv::length(b->angularVelocity) < 0.5f);
}

// Bodies coarser than the water cells: a collision cell of 8 over water cells of 4 puts load on
// every water cell under the body (a sample of 8 is split into four sub-cells of 4).
TV_TEST(Buoyancy_coarseBodyLoadsEveryCellBelow) {
    Setup s(8);
    // Low enough to be half in the water: the bottom at y = 50, the level at 60.
    const vec3 origin{448.0f, 50.0f, 448.0f};
    const uint32_t id = s.scene.addBody(makeCube(), origin, {}, {}, 0.5f);
    TV_REQUIRE(s.scene.body(id)->collision.cellSize == 8u);

    BuoyancyStats stats;
    applyBuoyancy(s.scene, s.sim, s.state, kDt, buoyancySettings(), &stats);
    // The 16 x 16 footprint x, z in [448, 464) is water cells i, k in [16, 20).
    for (uint32_t k = 16; k < 20; ++k)
        for (uint32_t i = 16; i < 20; ++i)
            TV_CHECK(s.sim.load(i, k) > 0.0f);
    // The loads carry exactly the submerged volume (cell area 16 voxel^2).
    double total = 0.0;
    for (uint32_t k = 0; k < s.sim.depth(); ++k)
        for (uint32_t i = 0; i < s.sim.width(); ++i)
            total += double(s.sim.load(i, k)) * 16.0;
    TV_CHECK(stats.submergedVolume > 0.0);
    TV_CHECK(std::fabs(total - stats.submergedVolume) <= 1e-3 * stats.submergedVolume);
}
