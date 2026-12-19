#pragma once
// The rigid-body world (M9, docs/PLAN.md §6.3): bodies, contacts, a sequential-impulse
// solver in the style of qu3e, sleeping and baking resting bodies back into the voxel world.
// Single-threaded and deterministic: the same calls give the same results. Pure C++,
// library tv_physics.
//
// step(world) advances by settings.dt in `substeps` equal substeps h = dt / substeps. Per
// substep, with only awake bodies moving (a sleeping body is static until woken):
//  1. Velocities: v += gravity * h; then damping v *= 1 / (1 + h * linearDamping), w *=
//     1 / (1 + h * angularDamping). Speed caps per body: |v| <= maxCellsPerSubstep * cellSize
//     / h, and |w| * R <= the same bound, R = the body's max distance from its centre of mass
//     to a corner of its local bounds (both scaled down if above).
//  2. Contacts. Bounds: a body's world bounds are the voxel::ObjectSlot rule (its local
//     voxel bounds, cached at addBody, transformed by its pose, padded). margin of a body =
//     min(|v| * h, maxCellsPerSubstep * cellSize) + |w| * R * h (a pair: sum of both).
//     Body pairs are found by a sweep on x over the bounds grown by margin (sorted by
//     (minX, id)); a pair needs at least one awake body and overlapping grown bounds. The
//     pairs are then sorted by (a, b), lower index = a. A body pair is collideBodies +
//     reduceContacts; a sleeping body in a pair with an awake body wakes (its sleep timer
//     resets) when a contact has separation < -0.5 * slop (float noise at a resting contact
//     stays above that). Woken bodies are awake for the rest of this substep, so the world
//     manifolds below include them. A pair with a body woken by another pair is evaluated
//     too (the pass repeats until no pair becomes eligible).
//     Only then the world manifolds are built: for every awake body, collideWorld +
//     reduceContacts (touchingWorld is set from it).
//  3. Warm start: a contact whose (manifold pair, feature) matches a contact of the previous
//     substep's manifold of the same pair starts with its accumulated normal impulse and its
//     accumulated tangent impulse, the latter stored as a world vector and projected onto this
//     substep's t1, t2; others start at 0. The impulses are applied.
//  4. Solve: velocityIterations passes over manifolds (in order: world manifolds by body
//     index, then pairs by (a, b)), contacts in order. For contact (n from B to A, point p,
//     rA = p - xA, rB = p - xB, B's terms 0 for the world):
//       vRel = (vA + wA x rA) - (vB + wB x rB); vn = dot(vRel, n)
//       kN = invMA + invMB + dot(n, (IA^-1 (rA x n)) x rA) + dot(n, (IB^-1 (rB x n)) x rB)
//       target: separation s > 0: vTarget = -s / h (speculative: approach until touching);
//               s <= 0: vTarget = min(baumgarte / h * max(-s - slop, 0), maxCorrection)
//       dLambda = (vTarget - vn) / kN; lambda' = max(lambda + dLambda, 0); apply
//       (lambda' - lambda) * n: vA += invMA * J n, wA += IA^-1 (rA x J n), B the opposite.
//     Then friction along t1, t2, each clamped so the tangent impulse stays in the Coulomb
//     box |lambdaT| <= friction * lambdaN, with kT computed like kN. The basis of a contact
//     is computed once per contact per substep, before the warm start, from that moment's
//     vRel: t1 = normalize(vRel - vn n) when the tangential speed is >= 1 voxel/s; below
//     that (a resting contact: the tangential speed is noise) t1 = normalize(n x e), e the
//     unit axis of the smallest |n| component (deterministic, independent of noise);
//     t2 = n x t1. Restitution is 0.
//  5. Positions: x += v h; q += 0.5 h (w, 0) * q (quaternion product), normalized.
// After the substeps: sleeping per island (bodies connected through manifolds with any
// contact of separation < margin; the world does not connect islands): if every body of an
// island has |v| < sleepLinear and |w| < sleepAngular, their timers advance by dt, else they
// reset to 0; an island whose every timer >= sleepTime falls asleep (velocities zeroed).
// Kill plane: a body whose centre of mass is below settings.killY is removed (as by
// removeBody) and listed in StepStats::killed; this is checked before baking.
// Bake: a sleeping body with touchingWorld whose timer >= sleepTime + bakeAfter is written
// into the world (bakeInto) and removed, when settings.bake. Before the write, a body whose
// orientation is within 0.05 rad of an axis-aligned (90-degree multiple) rotation is snapped
// to it and its position shifted by a whole-voxel amount, so that its local voxel centres
// map onto whole world voxels (no resampling gaps). Only a bake that wrote voxels counts
// towards StepStats::bakedLo/bakedHi and wakes the bodies around it (wakeInBox). A sleeping
// body's timer keeps advancing by dt per step.
#include <array>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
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
    // Kill plane: a body whose centre of mass is below killY after a step is removed (as by
    // removeBody; listed in StepStats::killed). -infinity = never.
    float killY = -std::numeric_limits<float>::infinity();
};

struct StepStats {
    uint32_t awakeBodies = 0;
    uint32_t manifolds = 0;          // of the last substep
    uint32_t contacts = 0;           // of the last substep
    std::vector<uint32_t> baked;     // ids of the bodies baked (and removed) this step
    ivec3 bakedLo{}, bakedHi{};      // world box touched by the bakes (empty if none)
    std::vector<uint32_t> killed;    // ids of the bodies removed by the kill plane this step
};

// Bodies live in persistent slots: id = slot index, stable for the body's life. A removed
// body's slot is reused only by an addBody after at least two further steps and at least two
// further markFrame() calls since the removal (so a render slot never shows a different object
// in the frame after a removal, even when the app runs several steps per frame).
class PhysicsScene {
public:
    explicit PhysicsScene(const PhysicsSettings& settings = {});
    const PhysicsSettings& settings() const { return m_settings; }
    PhysicsSettings& settings() { return m_settings; }

    // A body from `shape` (body-local voxels, non-empty, rootLevel <= kMaxObjectRootLevel)
    // whose local origin sits at world point `origin` with identity orientation: position =
    // origin + centre of mass. Mass properties and collision from settings.density /
    // minCellSize. prevTransform = transform. Caches the shape's local bounds. Returns its id.
    // Invalidates every RigidBody pointer previously returned by body() (the slots may grow).
    // density > 0 overrides settings.density for this body (M10: crates float, stone sinks).
    uint32_t addBody(std::unique_ptr<voxel::VoxelTree> shape, vec3 origin,
                     vec3 linearVelocity = {}, vec3 angularVelocity = {}, float density = 0.0f);
    void removeBody(uint32_t id);

    // External impulses (M10 buoyancy and drag), applied to the velocities at once (before the
    // next step): v += J / mass, w += I_world^-1 ((point - position) x J). Ignored for sleeping
    // or missing bodies (they do not wake a body). applyAngularImpulse: w += I_world^-1 L.
    void applyImpulse(uint32_t id, vec3 impulse, vec3 worldPoint);
    void applyAngularImpulse(uint32_t id, vec3 angularImpulse);
    // Wakes one body (timer 0); no-op for a missing or awake body.
    void wake(uint32_t id);
    // External forces (M10 buoyancy and drag): accumulated into the body's force and torque
    // (addForce adds (point - position) x force to the torque) and applied in the next substep
    // with gravity (v += force / mass * h, w += I_world^-1 torque * h), then cleared: they last
    // one substep. Call them from the force hook to act in every substep. Ignored for sleeping
    // or missing bodies.
    void addForce(uint32_t id, vec3 force, vec3 worldPoint);
    void addTorque(uint32_t id, vec3 torque);
    // Called at the start of every substep of step() (before the velocity update) with the
    // substep length h, so forces that depend on the pose (buoyancy) are evaluated at the
    // current pose: a force held over a whole frame gains energy on a stiff spring. Empty: none.
    using ForceHook = std::function<void(PhysicsScene&, float h)>;
    void setForceHook(ForceHook hook) { m_forceHook = std::move(hook); }
    // Removes the force hook (as setForceHook with an empty function): no hook runs in the
    // following steps until one is set again. Idempotent.
    void clearForceHook();
    // addBody may reallocate the slots, so a RigidBody pointer from body() is invalidated by
    // addBody; a removed body's pointer dangles.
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
    // rendered frame, after sceneObjects) and counts the frame for slot reuse.
    void sceneObjects(std::vector<voxel::SceneObject>& out) const;
    void markFrame();

    // Shapes of bodies removed (removeBody, the kill plane or bake) since the last call, moved
    // out so the caller can drop GPU copies keyed by their address (GpuObjectPool::forget)
    // before they are destroyed.
    std::vector<std::unique_ptr<voxel::VoxelTree>> takeRetiredShapes();

private:
    ForceHook m_forceHook;
    // Previous substep's impulses of one contact. The tangential impulse is kept as a world
    // vector (lambdaT1 t1 + lambdaT2 t2) so that it can be projected onto the next basis.
    struct CachedContact {
        uint32_t feature = 0;
        float normalImpulse = 0.0f;
        vec3 tangentImpulse{};
    };
    // A contact manifold of one substep: a body pair (a < b) or a body against the world
    // (b == kWorldBody), with its solver state.
    struct Manifold {
        uint32_t a = 0;
        uint32_t b = kWorldBody;
        float margin = 0.0f;
        std::vector<Contact> contacts;
        std::vector<float> lambdaN;
        std::vector<std::array<float, 2>> lambdaT;
        std::vector<std::array<vec3, 2>> basis; // friction basis per contact, this substep
    };

    PhysicsSettings m_settings;
    std::vector<std::optional<RigidBody>> m_slots;
    std::vector<uint64_t> m_freedAtStep;    // per slot: m_stepCount when it was freed
    std::vector<uint64_t> m_freedAtFrame;   // per slot: m_frameCount when it was freed
    uint64_t m_stepCount = 0;
    uint64_t m_frameCount = 0;              // markFrame() calls
    // Previous substep's impulses per manifold pair key ((uint64_t(a) << 32) | b).
    std::unordered_map<uint64_t, std::vector<CachedContact>> m_warm;
    std::vector<std::unique_ptr<voxel::VoxelTree>> m_retired;
    // Step buffers, kept between substeps and steps so their capacity is reused.
    std::vector<Manifold> m_manifolds;      // of the current substep, in solver order
    std::vector<Manifold> m_pairManifolds;  // body pairs of the current substep
    std::vector<std::pair<uint32_t, uint32_t>> m_pairs; // candidate pairs (a < b), sorted
    std::vector<uint8_t> m_pairDone;
    std::vector<uint32_t> m_sweep;          // active slots, sorted by (grown minX, id)
    std::vector<uint8_t> m_active;          // per slot: 1 if the slot holds a body
    std::vector<voxel::Aabb> m_bounds;      // per slot: world bounds (valid if active)
    std::vector<voxel::Aabb> m_grown;       // per slot: bounds grown by margin
    std::vector<float> m_margin;            // per slot: speculative margin this substep
    std::vector<Contact> m_scratch;
};

// Writes a body into the world: for every world voxel w in the body's world bounds
// (voxel::ObjectSlot rule) whose centre c = w + 0.5 maps to local v = floor(
// transformPoint(worldToObject(body.transform()), c)) with the shape solid at v and the
// world empty at w: world.set(w, shape attr at v). Returns the voxels written and the box
// [lo, hi) of world voxels examined. The body must come from PhysicsScene::addBody (its
// cached local bounds are used).
uint64_t bakeInto(const RigidBody& body, voxel::World& world, ivec3& lo, ivec3& hi);

} // namespace tv::physics
