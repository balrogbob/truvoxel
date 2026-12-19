#pragma once
// Buoyancy and hull loads (M10, docs/PLAN.md §6.4). Library tv_water (links tv_physics).
//
// Notation: c = sim.cellSize() (water cell side); cs = collision.cellSize (collision cell side);
// s = the sample side of a body = min(cs, c); a sample is a cube of side s, volume s^3, centre p.
//
// Samples. For every body (awake or asleep), each solid collision cell (CollisionShape::
// solidCell, side cs, volume cs^3) gives samples: when cs > c, the cell is split into
// (cs/c)^3 sub-cells of side c (their centres and volumes c^3 each), so that a cell's volume
// lands on every water cell it covers (an 8-voxel cell under 4-voxel water puts load on all of
// its 2 x 2 water cells); when cs <= c, one sample per cell, side cs. The local centres of the
// samples are fixed per body; they are taken to world by the body's transform at each use.
//
// applyBuoyancy(scene, sim, state, dt), once per frame before PhysicsScene::step:
//   levels = sim.level(i, k) of every cell (the previous frame's loads included), kept in
//   BuoyancyState::levels (a scratch buffer reused across frames); then sim.clearLoads().
//   Wet: a cell is wet when its pre-call level is above its ground (levels > sim.ground). A
//   body's footprint is the set of wet cells under its samples, and only the samples over
//   wet cells (the wet samples, world centre p at the pose of this frame) are kept.
//   Sensed level: the mean of `levels` over the wet cells next to the footprint (8-neighbours
//     not in it, counted once per adjacency). No such cell: the mean over the footprint of
//     ground + depth (sim.ground + sim.depthAt, WITHOUT the loads), so that a body cannot feed
//     back on its own load. The result is low-pass filtered per body:
//     L += (1 - exp(-dt / levelSmoothing)) * (ring - L), starting at the first ring seen
//     (BuoyancyState::sensedLevel). A body senses the water beside it, slowly: the water under
//     and next to a body answers its push within a substep, and buoyancy from that level (one
//     frame late) pumps a self-sustained bob; with the filter, bodies ride the swell and wakes
//     but not their own ripples.
//   Each wet sample: submerged fraction f = clamp((L - (p.y - s/2)) / s, 0, 1), V = f * s^3;
//     if V > 0: sim.addLoad(i, k, V / c^2) (the body presses on the water).
//   Forces: applyBuoyancy installs a force hook (PhysicsScene::setForceHook) that, in every
//   substep of the next step, applies to every awake body with a sensed level. The hook
//   holds a per-frame snapshot (the sensed level, the sample side, the wet sample centres in
//   local coordinates, and the body's solid volume), so a substep neither rescans the
//   collision cells nor copies the level map. At the body's pose in that substep:
//     - early out: a body whose every wet sample lies above the level is skipped. The test is
//       conservative: position.y - reach > L, reach = max over the wet samples of
//       |local centre - centre of mass| + s/2 (so no sample's bottom can be below L).
//     - per wet sample: the cell (i, k) is found with sim.cellAt; the sample counts only where
//       depth + load > 0 (this frame's loads included); f and V as above; the force
//       waterDensity * |gravity| * V upwards at p (addForce), so a body of density rho floats
//       with the submerged fraction rho / waterDensity.
//     - drag, with frac = (sum V) / (total solid volume of the body, dry cells included), the
//       linear drag is implicit: the force is -mass * v * a with a = linearDrag * frac /
//       (1 + linearDrag * frac * h) (h = the substep), i.e. the velocity change over one substep
//       is -v * a * h, which never overshoots zero; the angular drag is the same on the torque:
//       -(I_world * w) * a', a' = angularDrag * frac / (1 + angularDrag * frac * h) (addTorque).
//     - quadratic drag -quadraticDrag * waterDensity * (sum V)^(2/3) * |v| * v at the centre of
//       mass, its magnitude capped at mass * |v| / (2h) so that one substep never reverses v.
//   (Forces computed once per frame and held over its substeps gain energy on the stiff water
//   spring, about 0.4 rad per frame for a 16-voxel cube: bodies bob without end.) The hook
//   refers to `sim`, which must outlive the next step; PhysicsScene::clearForceHook() removes
//   the hook (the next applyBuoyancy installs a new one).
// Sleeping bodies keep their loads (they float where they settled) but get no impulses; they
// are woken (PhysicsScene::wake) when the level under their centre of mass moved by more than
// wakeLevelChange voxels since they fell asleep (BuoyancyState remembers it per body).
//
// addBoxLoad: a kinematic hull (e.g. the scripted boat of --water-check): the box [lo, hi)
// (world, axis aligned) is the hull's submerged part: it presses on every cell its x/z
// footprint covers with the fixed thickness hi.y - lo.y, scaled by the covered fraction of the
// cell's area. (A thickness taken from the cell's current level feeds back on the water with a
// frame of lag and rings at the grid scale: tens of voxels beside a still hull.) Only the cells overlapping [lo, hi) in x and z are
// visited. A box with non-finite bounds adds nothing.
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "physics/scene.hpp"
#include "water/water_sim.hpp"

namespace tv::water {

struct BuoyancySettings {
    float waterDensity = 1.0f;       // relative to physics density units (PhysicsSettings::density)
    float linearDrag = 4.0f;         // 1 / s at full submersion (implicit, see above)
    float angularDrag = 4.0f;        // 1 / s at full submersion (implicit, see above)
    float quadraticDrag = 0.5f;      // 0.5 * drag coefficient (water entry, sinking speed)
    float wakeLevelChange = 2.0f;    // voxels
    float levelSmoothing = 1.0f;     // s, time constant of each body's sensed level (0 = none)
};

struct BuoyancyStats {
    uint32_t bodiesInWater = 0;
    double submergedVolume = 0.0;    // voxel^3, all bodies
};

// Per-body memory across frames (the level under a sleeper when it fell asleep, the filtered
// sensed level), plus the scratch buffer of the W * D levels of one applyBuoyancy call. The
// scratch buffer holds no state between calls; it is only kept so that its capacity is reused.
struct BuoyancyState {
    std::unordered_map<uint32_t, float> sleepLevel;  // body id -> level
    std::unordered_map<uint32_t, float> sensedLevel; // body id -> filtered sensed level
    std::vector<float> levels;                       // scratch: sim.level(i, k), i + W * k
};

void applyBuoyancy(physics::PhysicsScene& scene, WaterSim& sim, BuoyancyState& state, float dt,
                   const BuoyancySettings& settings = {}, BuoyancyStats* stats = nullptr);

void addBoxLoad(WaterSim& sim, vec3 lo, vec3 hi);

} // namespace tv::water
