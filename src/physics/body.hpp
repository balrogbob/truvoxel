#pragma once
// Rigid voxel bodies (M9, docs/PLAN.md §6.3): mass properties and collision samples of a
// voxel shape. Pure C++ (no Vulkan), library tv_physics.
//
// Units: voxels (2.5 mm) and seconds. A body's shape is a VoxelTree in body-local voxel
// coordinates (voxel (x, y, z) occupies [x, x + 1)^3); the body is placed by
// voxel::RigidTransform {orientation, position, pivot = centre of mass}, so `position` is the
// world position of the centre of mass (voxel/object.hpp: world = R (local - pivot) + pos).
#include <cstdint>
#include <memory>
#include <vector>

#include "core/math.hpp"
#include "voxel/object.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace tv::physics {

inline constexpr float kGravity = 9.81f / 0.0025f; // 3924 voxels / s^2
inline constexpr uint32_t kMaxSamples = 4096;      // collision samples per body
inline constexpr uint32_t kMaxCellSize = 64;       // largest collision cell (voxels)

// 3x3 matrix, row-major (m[row][col]).
struct mat3 {
    float m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};
mat3 transpose(const mat3& a);
mat3 operator*(const mat3& a, const mat3& b);
vec3 operator*(const mat3& a, vec3 v);
mat3 inverse(const mat3& a); // general 3x3 inverse (cofactors / determinant), computed in double
mat3 rotationMatrix(voxel::quat q); // q normalized inside (same R as voxel::objectToWorld)

// Every solid voxel is a unit cube of mass `density`. Accumulated in double over voxels,
// stored as float. centreOfMass: mean of voxel centres (x + 0.5, ...). inertia: about the
// centre of mass, body axes: sum over voxels of (density / 6) * I3 (the cube's own inertia)
// + density * (|d|^2 I3 - d d^T), d = voxel centre - centre of mass. Empty shape: mass 0.
struct MassProperties {
    double mass = 0.0;
    vec3 centreOfMass{};
    mat3 inertia{};
    uint64_t voxels = 0;
};
MassProperties computeMassProperties(voxel::TreeView shape, float density = 1.0f);

// Collision shape at cell size c (a power of two, minCell..kMaxCellSize): local cells
// [c * i, c * (i + 1))^3, i integer. A cell is solid when any voxel of the shape inside it is
// solid; a surface cell is a solid cell with at least one of its 6 face neighbours empty.
// Each surface cell gives a sample sphere: centre = cell centre (c * (i + 0.5)), radius
// c / 2. c = the smallest power of two >= minCell with at most kMaxSamples surface cells
// (kMaxCellSize if none qualifies: then the count may exceed kMaxSamples). A size whose
// bounding box holds more than 1 << 24 cells is skipped without building its grid (sparse,
// long shapes); kMaxCellSize is always built. Samples are in
// cell order z, then y, then x (x fastest). `occupancy` is a dense bitset of solid cells
// over [cellLo, cellHi) (cell indices, x fastest, then y, then z; bit i of word i / 64).
struct CollisionShape {
    uint32_t cellSize = 0;
    float radius = 0.0f;         // cellSize / 2
    std::vector<vec3> samples;   // local sample centres
    ivec3 cellLo{}, cellHi{};    // solid cells lie in [cellLo, cellHi)
    std::vector<uint64_t> occupancy;
    bool solidCell(ivec3 cell) const; // false outside [cellLo, cellHi)
};
CollisionShape buildCollisionShape(voxel::TreeView shape, uint32_t minCell = 4);

// A simulated body. Created by PhysicsScene::addBody (scene.hpp).
struct RigidBody {
    std::unique_ptr<voxel::VoxelTree> shape; // body-local voxels (rootLevel <= kMaxObjectRootLevel)
    MassProperties massProps;
    CollisionShape collision;
    // Tight local voxel bounds [min, max) of the shape (voxel::shapeBounds), cached by
    // PhysicsScene::addBody so that world bounds need no tree walk per substep.
    voxel::Aabb localBounds{};
    float invMass = 0.0f;
    mat3 invInertiaLocal{};        // inverse(massProps.inertia)
    // State.
    vec3 position{};               // world position of the centre of mass
    voxel::quat orientation{};     // unit
    vec3 linearVelocity{};         // voxels / s
    vec3 angularVelocity{};        // rad / s, world axes
    vec3 force{};                  // external force for the next step (addForce; applied in
    vec3 torque{};                 // every substep, cleared after the step), world axes
    bool awake = true;
    float sleepTimer = 0.0f;       // seconds with velocities below the sleep thresholds
    bool touchingWorld = false;    // had a world contact in the last step
    voxel::RigidTransform prevTransform{}; // transform at the start of the last frame (render)

    // Physics assumes rigid bodies: the scale is always 1 here, because contact normals
    // (collide.cpp, transformVector of objectToWorld) and the inertia are not scaled. A scaled
    // body would need the normal and inertia changes first.
    voxel::RigidTransform transform() const {
        return {orientation, position, massProps.centreOfMass, 1.0f};
    }
    mat3 invInertiaWorld() const;  // R invInertiaLocal R^T
};

} // namespace tv::physics
