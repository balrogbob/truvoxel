#pragma once
// Buoyancy and hull loads (M10, docs/PLAN.md §6.4). Library tv_water (links tv_physics).
//
// applyBuoyancy(scene, sim, state, dt), once per frame before PhysicsScene::step:
//   levels = sim.level(i, k) of every cell (the previous frame's loads included); sim.clearLoads().
//   For every body (awake or asleep): its solid collision cells (CollisionShape::solidCell; side
//   cs = collision.cellSize, volume cs^3) with centre p (the cell centre taken to world by the
//   body's transform) over a water cell with depth > 0 (sim.cellAt); their water cells are the
//   body's footprint.
//   Sensed level: the mean of `levels` over the wet cells next to the footprint (8-neighbours
//     not in it, counted once per adjacency; none: the mean over the footprint), low-pass
//     filtered per body: L += (1 - exp(-dt / levelSmoothing)) * (ring - L), starting at the
//     first ring seen (BuoyancyState::sensedLevel). A body senses the water beside it, slowly:
//     the water under and next to a body answers its push within a substep, and buoyancy from
//     that level (one frame late) pumps a self-sustained bob; with the filter, bodies ride the
//     swell and wakes but not their own ripples.
//   Each such cell: submerged fraction f = clamp((L - (p.y - cs/2)) / cs, 0, 1), V = f * cs^3;
//     if V > 0: sim.addLoad(i, k, V / c^2) (c = sim.cellSize(); the body presses on the water).
//   Forces: applyBuoyancy installs a force hook (PhysicsScene::setForceHook) that, in every
//   substep of the next step and at the body's pose then, applies to every awake body with a
//   sensed level L: per submerged cell (as above, with that pose) the force waterDensity *
//   |gravity| * V upwards at p (addForce), so a body of density rho floats with the submerged
//   fraction rho / waterDensity; and drag, with F = (sum V) / (solid cell count * cs^3), the
//   force -linearDrag * F * mass * v at the centre of mass and the torque -angularDrag * F *
//   (I_world * w) (addTorque); and the quadratic drag -quadraticDrag * waterDensity *
//   (sum V)^(2/3) * |v| * v at the centre of mass, its magnitude capped at mass * |v| / (2h)
//   (h = the substep) so that one substep never reverses v. (Forces computed once per frame and held over its substeps gain
//   energy on the stiff water spring, about 0.4 rad per frame for a 16-voxel cube: bodies bob
//   without end.) The hook refers to `sim`, which must outlive the next step.
// Sleeping bodies keep their loads (they float where they settled) but get no impulses; they
// are woken (PhysicsScene::wake) when the level under their centre of mass moved by more than
// wakeLevelChange voxels since they fell asleep (BuoyancyState remembers it per body).
//
// addBoxLoad: a kinematic hull (e.g. the scripted boat of --water-check): the box [lo, hi)
// (world, axis aligned) presses on every cell its x/z footprint covers with the thickness of
// the box below the cell's level (level - lo.y clamped to [0, hi.y - lo.y]), scaled by the
// covered fraction of the cell's area.
#include <cstdint>
#include <unordered_map>

#include "physics/scene.hpp"
#include "water/water_sim.hpp"

namespace tv::water {

struct BuoyancySettings {
    float waterDensity = 1.0f;       // relative to physics density units (PhysicsSettings::density)
    float linearDrag = 4.0f;         // 1 / s at full submersion
    float angularDrag = 4.0f;        // 1 / s at full submersion
    float quadraticDrag = 0.5f;      // 0.5 * drag coefficient (water entry, sinking speed)
    float wakeLevelChange = 2.0f;    // voxels
    float levelSmoothing = 1.0f;     // s, time constant of each body's sensed level (0 = none)
};

struct BuoyancyStats {
    uint32_t bodiesInWater = 0;
    double submergedVolume = 0.0;    // voxel^3, all bodies
};

// Per-body memory across frames (the level under a sleeper when it fell asleep).
struct BuoyancyState {
    std::unordered_map<uint32_t, float> sleepLevel;  // body id -> level
    std::unordered_map<uint32_t, float> sensedLevel; // body id -> filtered sensed level
};

void applyBuoyancy(physics::PhysicsScene& scene, WaterSim& sim, BuoyancyState& state, float dt,
                   const BuoyancySettings& settings = {}, BuoyancyStats* stats = nullptr);

void addBoxLoad(WaterSim& sim, vec3 lo, vec3 hi);

} // namespace tv::water
