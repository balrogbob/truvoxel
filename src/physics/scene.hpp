#pragma once
// The rigid-body world (M9, docs/PLAN.md §6.3): bodies, contacts, a sequential-impulse
// solver in the style of qu3e, sleeping and baking resting bodies back into the voxel world.
// Single-threaded and deterministic: the same calls give the same results. Pure C++,
// library tv_physics.
//
// step(world) advances by settings.dt in `substeps` equal substeps h = dt / substeps. Per
// substep, with only awake bodies moving (a sleeping body is static until woken):
//  1. Velocities: v += gravity * h; w unchanged; then damping v *= 1 / (1 + h *
//     linearDamping), w *= 1 / (1 + h * angularDamping). Speed cap per body: |v| <=
//     maxCellsPerSubstep * cellSize / h (scaled down if above).
//  2. Contacts (broad phase: pairs of bodies whose world bounds (voxel::ObjectSlot rule,
//     each grown by margin) overlap, at least one awake; every awake body against the world).
//     margin of a body = min(|v| * h, maxCellsPerSubstep * cellSize) (pairs: sum of both).
//     A body-world manifold is collideWorld + reduceContacts; a body pair (lower index =
//     a) is collideBodies + reduceContacts. A sleeping body in a manifold with an awake body
//     wakes (its sleep timer resets) when any contact has separation < 0.
//  3. Warm start: a contact whose (manifold pair, feature) matches a contact of the previous
//     substep's manifold of the same pair starts with its accumulated impulses (normal and
//     both tangents) and applies them; others start at 0.
//  4. Solve: velocityIterations passes over manifolds (in pair order: world manifolds by body
//     index, then pairs by (a, b)), contacts in order. For contact (n from B to A, point p,
//     rA = p - xA, rB = p - xB, B's terms 0 for the world):
//       vRel = (vA + wA x rA) - (vB + wB x rB); vn = dot(vRel, n)
//       kN = invMA + invMB + dot(n, (IA^-1 (rA x n)) x rA) + dot(n, (IB^-1 (rB x n)) x rB)
//       target: separation s > 0: vTarget = -s / h (speculative: approach until touching);
//               s <= 0: vTarget = min(baumgarte / h * max(-s - slop, 0), maxCorrection)
//       dLambda = (vTarget - vn) / kN; lambda' = max(lambda + dLambda, 0); apply
//       (lambda' - lambda) * n: vA += invMA * J n, wA += IA^-1 (rA x J n), B the opposite.
//     Then friction along t1, t2 (computed once per contact per substep, before warm
//     starting, from that moment's vRel: t1 = normalize(vRel - vn n) if its length > 1e-6,
//     else any unit vector perpendicular to n; t2 = n x t1; a basis that changed between
//     iterations would make the accumulated tangent impulses inconsistent), each clamped to |lambdaT| <= friction *
//     lambdaN (Coulomb box), with kT computed like kN. Restitution is 0.
//  5. Positions: x += v h; q += 0.5 h (w, 0) * q (quaternion product), normalized.
// After the substeps: sleeping per island (bodies connected through manifolds with any
// contact of separation < margin; the world does not connect islands): if every body of an
// island has |v| < sleepLinear and |w| < sleepAngular, their timers advance by dt, else they
// reset to 0; an island whose every timer >= sleepTime falls asleep (velocities zeroed).
// Bake: a sleeping body with touchingWorld whose timer >= sleepTime + bakeAfter is written
// into the world (bakeInto) and removed, when settings.bake; bodies whose bounds overlap a
// baked box are woken. A sleeping body's timer keeps advancing by dt per step.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "physics/body.hpp"
#include "physics/collide.hpp"
#include "voxel/object.hpp"
#include "voxel/world.hpp"

namespace tv::physics {

struct PhysicsSettings {
    vec3 gravity{0.0f, -kGravity, 0.0f};
    float dt = 1.0f / 60.0f;
    uint32_t substeps = 4;              // 240 Hz
    uint32_t velocityIterations = 20;
    float baumgarte = 0.2f;
    float slop = 0.5f;                  // voxels of allowed penetration
    float maxCorrection = 400.0f;       // voxels / s (1 m/s) push-out speed limit
    float friction = 0.6f;
    float linearDamping = 0.05f;        // 1 / s
    float angularDamping = 0.1f;        // 1 / s
    float maxCellsPerSubstep = 2.0f;    // speculative reach and speed cap, in cells
    float sleepLinear = 8.0f;           // voxels / s (2 cm/s)
    float sleepAngular = 0.05f;         // rad / s
    float sleepTime = 0.5f;             // s
    bool bake = true;
    float bakeAfter = 1.0f;             // s asleep (beyond sleepTime) before baking
    float density = 1.0f;               // mass per voxel
    uint32_t minCellSize = 4;           // buildCollisionShape minCell
};

struct StepStats {
    uint32_t awakeBodies = 0;
    uint32_t manifolds = 0;          // of the last substep
    uint32_t contacts = 0;           // of the last substep
    std::vector<uint32_t> baked;     // ids of the bodies baked (and removed) this step
    ivec3 bakedLo{}, bakedHi{};      // world box touched by the bakes (empty if none)
};

// Bodies live in persistent slots: id = slot index, stable for the body's life. A removed
// body's slot is reused only by an addBody after at least two further steps (so a render
// slot never shows a different object the frame after a removal).
class PhysicsScene {
public:
    explicit PhysicsScene(const PhysicsSettings& settings = {});
    const PhysicsSettings& settings() const { return m_settings; }
    PhysicsSettings& settings() { return m_settings; }

    // A body from `shape` (body-local voxels, non-empty, rootLevel <= kMaxObjectRootLevel)
    // whose local origin sits at world point `origin` with identity orientation: position =
    // origin + centre of mass. Mass properties and collision from settings.density /
    // minCellSize. prevTransform = transform. Returns its id.
    uint32_t addBody(std::unique_ptr<voxel::VoxelTree> shape, vec3 origin,
                     vec3 linearVelocity = {}, vec3 angularVelocity = {});
    void removeBody(uint32_t id);
    RigidBody* body(uint32_t id);             // null if no body has this id
    const RigidBody* body(uint32_t id) const;
    uint32_t slotCount() const;               // highest id + 1 ever used
    uint32_t bodyCount() const;

    // Wakes every body whose world bounds overlap [lo, hi) (call after editing the world).
    void wakeInBox(ivec3 lo, ivec3 hi);

    // One step (see the top of the file). `world` is read for contacts and written by bakes
    // (World::set; the caller commits).
    StepStats step(voxel::World& world);

    // Render view: out[s] for every slot s < slotCount(): a SceneObject with the body's shape
    // and transform and prevTransform = the body's prevTransform, or a null shape for an
    // empty slot. markFrame() sets every body's prevTransform = transform (call once per
    // rendered frame, after sceneObjects).
    void sceneObjects(std::vector<voxel::SceneObject>& out) const;
    void markFrame();

    // Shapes of bodies removed (removeBody or bake) since the last call, moved out so the
    // caller can drop GPU copies keyed by their address (GpuObjectPool::forget) before they
    // are destroyed.
    std::vector<std::unique_ptr<voxel::VoxelTree>> takeRetiredShapes();

private:
    struct CachedContact {
        uint32_t feature = 0;
        float normalImpulse = 0.0f;
        float tangentImpulse[2] = {0.0f, 0.0f};
    };
    PhysicsSettings m_settings;
    std::vector<std::optional<RigidBody>> m_slots;
    std::vector<uint64_t> m_freedAtStep;    // per slot: step counter when it was freed
    uint64_t m_stepCount = 0;
    // Previous substep's impulses per manifold pair key ((uint64_t(a) << 32) | b).
    std::unordered_map<uint64_t, std::vector<CachedContact>> m_warm;
    std::vector<std::unique_ptr<voxel::VoxelTree>> m_retired;
};

// Writes a body into the world: for every world voxel w in the body's world bounds
// (voxel::ObjectSlot rule) whose centre c = w + 0.5 maps to local v = floor(
// transformPoint(worldToObject(body.transform()), c)) with the shape solid at v and the
// world empty at w: world.set(w, shape attr at v). Returns the voxels written and the box
// [lo, hi) of world voxels examined.
uint64_t bakeInto(const RigidBody& body, voxel::World& world, ivec3& lo, ivec3& hi);

} // namespace tv::physics
