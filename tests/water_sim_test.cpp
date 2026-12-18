// Tests of water/water_sim.hpp (M10): mass conservation, dam break, closed walls, ground
// sampling, fillToLevel, the displayed surface quantization and the wake of a moving hull.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/water_surface.hpp"
#include "voxel/world.hpp"
#include "water/buoyancy.hpp"
#include "water/water_sim.hpp"

namespace {

using tv::ivec2;
using tv::ivec3;
using tv::vec3;
using tv::voxel::LodMaterial;
using tv::voxel::VoxelAttr;
using tv::voxel::World;
using tv::water::WaterSim;
using tv::water::WaterSettings;

std::vector<LodMaterial> testMaterials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.5f, 0.5f, 0.5f};
    return m;
}

// Deterministic pseudo-random numbers in [0, 1).
struct Lcg {
    uint32_t s = 12345;
    float next() {
        s = s * 1664525u + 1013904223u;
        return float(s >> 8) * (1.0f / 16777216.0f);
    }
};

} // namespace

TV_TEST(Water_massConservation) {
    WaterSim sim(ivec2{0, 0}, 32, 32);
    Lcg rng;
    for (uint32_t k = 0; k < sim.depth(); ++k) {
        for (uint32_t i = 0; i < sim.width(); ++i) {
            sim.setGround(i, k, 10.0f + 6.0f * rng.next());
            sim.setDepth(i, k, 4.0f * rng.next());
        }
    }
    const double v0 = sim.totalVolume();
    TV_REQUIRE(v0 > 0.0);
    uint32_t maxSubsteps = 0;
    for (int s = 0; s < 1000; ++s)
        maxSubsteps = std::max(maxSubsteps, sim.step(1.0f / 60.0f));
    const double v1 = sim.totalVolume();
    TV_CHECK(std::fabs(v1 - v0) <= 1e-4 * v0);
    TV_CHECK(maxSubsteps >= 1);
}

TV_TEST(Water_damBreak) {
    // Closed box 64 x 3 cells over flat ground at 0: the left half holds depth 10, the right
    // half is dry. The water must settle flat at 10 * 32 / 64 = 5.
    WaterSim sim(ivec2{0, 0}, 64, 3);
    for (uint32_t k = 0; k < sim.depth(); ++k)
        for (uint32_t i = 0; i < sim.width(); ++i) {
            sim.setGround(i, k, 0.0f);
            sim.setDepth(i, k, i < 32 ? 10.0f : 0.0f);
        }
    const double v0 = sim.totalVolume();
    const uint32_t first = sim.step(1.0f / 60.0f);
    TV_CHECK(first > 1); // deep water: more than one substep
    for (int s = 1; s < 3000; ++s)
        sim.step(1.0f / 60.0f);
    TV_CHECK(sim.maxDeviation(5.0f) < 0.05f);
    TV_CHECK(std::fabs(sim.totalVolume() - v0) <= 1e-4 * v0);
}

TV_TEST(Water_closedWallsSymmetricSpread) {
    // One deep cell in the middle of a 9 x 9 flat basin: the water spreads symmetrically and
    // no volume leaves through the walls.
    WaterSim sim(ivec2{0, 0}, 9, 9);
    sim.setDepth(4, 4, 8.0f);
    const double v0 = sim.totalVolume();
    for (int s = 0; s < 200; ++s)
        sim.step(1.0f / 60.0f);
    TV_CHECK(std::fabs(sim.totalVolume() - v0) <= 1e-4 * v0);
    TV_CHECK(sim.depthAt(4, 4) < 8.0f);
    TV_CHECK(sim.depthAt(3, 4) > 0.0f);
    TV_CHECK(sim.depthAt(4, 3) > 0.0f);
    for (uint32_t k = 0; k < 9; ++k) {
        for (uint32_t i = 0; i < 9; ++i) {
            const float h = sim.depthAt(i, k);
            TV_CHECK(std::fabs(h - sim.depthAt(8 - i, k)) <= 1e-4f * (1.0f + h));
            TV_CHECK(std::fabs(h - sim.depthAt(i, 8 - k)) <= 1e-4f * (1.0f + h));
            TV_CHECK(std::fabs(h - sim.depthAt(k, i)) <= 1e-4f * (1.0f + h));
        }
    }
}

TV_TEST(Water_sampleGroundStepTerrain) {
    // Floor y < 10 for x < 512, y < 30 for x >= 512, and a pillar at (514, 45, 2).
    World world(5, testMaterials(), 1);
    world.fillBox(ivec3{0, 0, 0}, ivec3{512, 10, 1024}, VoxelAttr{1, 0});
    world.fillBox(ivec3{512, 0, 0}, ivec3{1024, 30, 1024}, VoxelAttr{1, 0});
    world.set(ivec3{514, 45, 2}, VoxelAttr{1, 0});

    WaterSim sim(ivec2{448, 0}, 32, 4); // cells cover x in [448, 576), z in [0, 16)
    sim.sampleGround(world, 0, 64);
    TV_CHECK_EQ(sim.ground(0, 0), 10.0f);
    TV_CHECK_EQ(sim.ground(15, 3), 10.0f);
    TV_CHECK_EQ(sim.ground(20, 1), 30.0f);
    TV_CHECK_EQ(sim.ground(16, 0), 46.0f); // the pillar's top + 1

    // A ceiling below the pillar hides it; a floor above the step leaves the dry columns at
    // the floor.
    sim.sampleGround(world, 0, 40);
    TV_CHECK_EQ(sim.ground(16, 0), 30.0f);
    sim.sampleGround(world, 20, 64);
    TV_CHECK_EQ(sim.ground(0, 0), 20.0f);
    TV_CHECK_EQ(sim.ground(20, 1), 30.0f);
    TV_CHECK_EQ(sim.ground(16, 0), 46.0f);

    // Edit the right half away and re-sample only the cells it covers; depths are kept.
    sim.sampleGround(world, 0, 64);
    sim.setDepth(3, 0, 2.0f);
    sim.setDepth(20, 0, 1.5f);
    world.eraseBox(ivec3{512, 0, 0}, ivec3{1024, 64, 1024});
    sim.resampleGround(world, ivec3{512, 0, 0}, ivec3{576, 64, 16});
    TV_CHECK_EQ(sim.ground(20, 0), 0.0f);
    TV_CHECK_EQ(sim.ground(16, 3), 0.0f);
    TV_CHECK_EQ(sim.ground(3, 0), 10.0f);
    TV_CHECK_EQ(sim.depthAt(3, 0), 2.0f);
    TV_CHECK_EQ(sim.depthAt(20, 0), 1.5f);
}

TV_TEST(Water_fillToLevel) {
    World world(5, testMaterials(), 1);
    world.fillBox(ivec3{0, 0, 0}, ivec3{512, 10, 1024}, VoxelAttr{1, 0});
    world.fillBox(ivec3{512, 0, 0}, ivec3{1024, 30, 1024}, VoxelAttr{1, 0});
    WaterSim sim(ivec2{448, 0}, 32, 4);
    sim.sampleGround(world, 0, 64);
    sim.addLoad(0, 0, 3.0f);
    sim.fillToLevel(20.0f);
    TV_CHECK_EQ(sim.depthAt(0, 0), 10.0f);
    TV_CHECK_EQ(sim.depthAt(20, 2), 0.0f); // the step (ground 30) is above the level
    TV_CHECK_EQ(sim.level(0, 0), 23.0f);   // load ignored by fillToLevel, kept by level()
    TV_CHECK_EQ(sim.level(20, 2), 30.0f);
    // 16 x 4 cells of depth 10 on the left, cell area 16 voxel^2: 10 * 64 * 16 voxel^3.
    TV_CHECK(std::fabs(sim.totalVolume() - 10.0 * 64.0 * 16.0) < 1e-6 * 10.0 * 64.0 * 16.0);
}

TV_TEST(Water_surfaceQuantization) {
    WaterSim sim(ivec2{100, 40}, 4, 1);
    sim.setGround(0, 0, 10.7f);
    sim.setDepth(0, 0, 2.6f);      // bottom 10, top floor(10.7 + 2.6 + 0.5) = 13
    sim.setGround(1, 0, 12.2f);
    sim.setDepth(1, 0, 0.3f);      // below minDisplayDepth: no water
    sim.setGround(2, 0, 11.0f);
    sim.setDepth(2, 0, 1.0f);      // bottom 11, top floor(12.5) = 12
    sim.setGround(3, 0, 12.2f);
    sim.setDepth(3, 0, 0.5f);      // exactly minDisplayDepth: water, bottom 12, top 13
    sim.addLoad(0, 0, 5.0f);       // a body's load: top = floor(10.7 + 2.6 + 5 + 0.5) = 18

    tv::voxel::WaterSurface out;
    sim.surface(out);
    TV_CHECK_EQ(out.width, 4u);
    TV_CHECK_EQ(out.depth, 1u);
    TV_CHECK_EQ(out.originX, 100);
    TV_CHECK_EQ(out.originZ, 40);
    TV_CHECK_EQ(out.cellLog2, 2u);
    TV_CHECK_EQ(out.baseY, 10);
    TV_CHECK_EQ(out.material, sim.settings().material);
    TV_REQUIRE(out.cells.size() == 4);
    TV_CHECK_EQ(out.bottom(0, 0), 0u);
    TV_CHECK_EQ(out.top(0, 0), 8u);
    TV_CHECK(out.top(1, 0) <= out.bottom(1, 0)); // empty
    TV_CHECK_EQ(out.bottom(2, 0), 1u);
    TV_CHECK_EQ(out.top(2, 0), 2u);
    TV_CHECK_EQ(out.bottom(3, 0), 2u);
    TV_CHECK_EQ(out.top(3, 0), 3u);
}

TV_TEST(Water_wakeBehindMovingHull) {
    // Still water 10 deep over flat ground at 0; a hull 8 voxels thick (y in [8, 20)) spans the
    // grid in z and moves at 60 voxels/s in +x. The hull's load pushes water aside: behind it
    // the level is off the rest level by more than a voxel, and the volume is conserved.
    WaterSim sim(ivec2{0, 0}, 64, 8);
    for (uint32_t k = 0; k < sim.depth(); ++k)
        for (uint32_t i = 0; i < sim.width(); ++i) {
            sim.setGround(i, k, 0.0f);
            sim.setDepth(i, k, 10.0f);
        }
    const double v0 = sim.totalVolume();
    const float dt = 1.0f / 60.0f;
    const float z0 = 0.0f, z1 = float(sim.depth()) * 4.0f;
    float boxX = 40.0f;
    for (int frame = 0; frame < 120; ++frame) {
        sim.clearLoads();
        tv::water::addBoxLoad(sim, vec3{boxX, 8.0f, z0}, vec3{boxX + 8.0f, 20.0f, z1});
        sim.step(dt);
        boxX += 1.0f; // 60 voxels/s
    }
    TV_CHECK(std::fabs(sim.totalVolume() - v0) <= 1e-4 * v0);

    // Deviation of the level from rest over the cells behind the hull's rear face (x = boxX).
    float wake = 0.0f;
    for (uint32_t k = 0; k < sim.depth(); ++k)
        for (uint32_t i = 0; i < sim.width(); ++i) {
            const float x1 = float(i + 1) * 4.0f;
            if (x1 > boxX)
                continue;
            wake = std::max(wake, std::fabs(sim.level(i, k) - 10.0f));
        }
    TV_CHECK(wake > 1.0f);
}
