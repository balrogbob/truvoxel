#pragma once
// Moving voxel objects (M8 part 2, docs/PLAN.md §6.2). An object is a small sparse 64-tree of
// its own (its "shape", in object space: voxel (x, y, z) occupies [x, x+1)^3, 0 <= x <
// 4^rootLevel) placed in the world by a transform: rotation, translation and a uniform
// power-of-two scale (M13c: a shape voxelized at half, quarter or eighth density is drawn at
// its full size, each of its voxels 2, 4 or 8 world voxels across).
// Rays are tested against the world tree and against every object whose world bounds they
// cross, each object in its own space; the nearest hit wins. Objects are traversed at full
// detail (no LOD) and are not light sources for NEE (an emissive object is reached by
// bounces, with weight 1, like a collapsed LOD cell).
//
// Transforms. RigidTransform {rotation q (unit quaternion x, y, z, w), position, pivot,
// scale k in {1, 2, 4, 8}}:
//   world = k * R(q) * (local - pivot) + position.
// Its float matrices are computed on the CPU in double and rounded once to float (both the
// CPU ray casts and the GPU use exactly these floats):
//   objectToWorld = [k R | position - k R * pivot]
//   worldToObject = [R^T / k | pivot - R^T * position / k]
// (k = 1 gives exactly the M8 matrices; any other scale value is treated as 1.)
// (R from q normalized in double: the usual 1 - 2(yy + zz), ... expression.)
// Applying a Mat3x4 m (rows r0, r1, r2; each (a, b, c, d)) in float, in this order (`precise`
// on the GPU, -ffp-contract=off on the CPU):
//   point:  out.i = ((a * p.x + b * p.y) + c * p.z) + d
//   vector: out.i = (a * v.x + b * v.y) + c * v.z
// A ray (o, d) in world space becomes (worldToObject point o, worldToObject vector d) in
// object space; d keeps its direction and is scaled by 1 / k (exact: k is a power of two),
// so the object-space t is the hit's world t directly (no rescale). A hit's world face normal
// is objectToWorld vector of its axis normal, times 1 / k (exact; unit length up to the
// rotation's rounding, not an integer vector).
//
// Scene ray cast (CPU reference of the GPU's tvTraceScene):
//   best = raycast(world, ray, tMax, lod) as instance 0 (lodRecord etc. as today)
//   for every active object slot s (any order): if the ray's world-space segment
//     [0, min(tMax, best.t if hit)] meets the slot's worldBounds (slab test, inclusive), cast
//     the object-space ray against the shape with tMax' = best.hit ? best.t : tMax (no LOD);
//     a hit replaces best iff t < best.t, or t == best.t and (s + 1) < best.instance
//     (world wins ties, then the lower slot).
// The result does not depend on the order objects are visited, so the GPU's BVH order gives
// the same hit. (The hit's steps do: they sum every traversal made, and the GPU culls by
// BVH leaf boxes, not slot boxes, so steps are not compared between CPU and GPU.)
// occludedScene == raycastScene(...).hit.hit (t <= tMax, as raycast), but may stop at the
// first hit found.
//
// World bounds of a slot: the shape's tight voxel bounds [lo, hi) (integer, object space)
// transformed by objectToWorld (all 8 corners, in float as above), then the min/max of the
// corners, each grown by pad = kObjectBoundsPad + kObjectBoundsPadRel * m, m = the largest
// |component| of the min/max corners and of position (float error grows with magnitude: the
// box comes from objectToWorld but rays use the separately rounded worldToObject). Empty
// shapes, and shapes with rootLevel > kMaxObjectRootLevel, are never active.
//
// Instance BVH (the GPU's TLAS over active slots, rebuilt by the CPU every frame): a binary
// tree of nodes {min, max, leftOrFirst, count}: count > 0: a leaf holding slot indices
// leafSlots[leftOrFirst .. leftOrFirst + count); count == 0: interior node with children
// leftOrFirst and leftOrFirst + 1. Node 0 is the root (if there are active slots). Built
// top-down: a node over n slots is a leaf if n <= kBvhLeafSize, otherwise its slots are
// sorted by the centre of their bounds along the axis where the centres spread most
// (ties: lower slot first) and split at n / 2. Node bounds = union of its slots' bounds.
// Deterministic for a given set of slots and bounds.
#include <cstdint>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {

inline constexpr float kObjectBoundsPad = 1.0f / 64.0f;
inline constexpr float kObjectBoundsPadRel = 1.0f / 65536.0f; // 1 voxel at 65536 (128 ulp)
inline constexpr uint32_t kBvhLeafSize = 2;
inline constexpr uint32_t kMaxObjectRootLevel = 7; // shapes up to 16384 voxels (40.96 m)

struct quat {
    float x = 0.0f, y = 0.0f, z = 0.0f, w = 1.0f;
};
quat quatFromAxisAngle(vec3 axis, float radians); // axis normalized inside
quat quatMultiply(quat a, quat b);                 // a then... : rotation b followed by a

struct RigidTransform {
    quat rotation{};
    vec3 position{};
    vec3 pivot{}; // object-space point that sits at `position`
    float scale = 1.0f; // 1, 2, 4 or 8: world voxels per shape voxel (M13c)
};

// 3 rows of (a, b, c, d): out_i = row_i . (v, 1) for points.
struct Mat3x4 {
    float m[3][4] = {};
};
Mat3x4 objectToWorld(const RigidTransform& t);
Mat3x4 worldToObject(const RigidTransform& t);
vec3 transformPoint(const Mat3x4& m, vec3 p);   // the float order above
vec3 transformVector(const Mat3x4& m, vec3 v);
// A shape's face normal (or any object-space unit vector) in world space: transformVector(m, n)
// times 1 / k, k the scale baked into objectToWorld m (recovered exactly: a power of two).
// The GPU's tvObjectNormal is the same arithmetic.
vec3 objectNormalToWorld(const Mat3x4& objectToWorld, vec3 n);
// 1 / k of an objectToWorld matrix (k = 1, 2, 4 or 8, the scale baked into it; exact). Used
// where a world distance is measured in object space (reprojection: distance = k * object).
float objectInvScale(const Mat3x4& objectToWorld);

struct Aabb {
    vec3 min{};
    vec3 max{};
};

// One object as the scene sees it this frame. `shape` must outlive the use.
struct SceneObject {
    const VoxelTree* shape = nullptr;   // rootLevel <= kMaxObjectRootLevel, non-empty
    RigidTransform transform{};
    RigidTransform prevTransform{};     // last frame's (reprojection); = transform when new
};

// Per-slot data derived from a SceneObject (what the GPU instance record holds). Slots are
// persistent: slot s is objects[s] every frame, so the previous frame's visibility texels
// (instance s + 1) refer to the same object; a caller that removes an object leaves its slot
// inactive (null shape) and should not reuse the index for a different object on the very
// next frame.
struct ObjectSlot {
    bool active = false;
    bool moved = false;            // any of the 4 matrices differs (bitwise) between transform
                                   // and prevTransform
    Mat3x4 objectToWorld{};
    Mat3x4 worldToObject{};
    Mat3x4 prevObjectToWorld{};    // of prevTransform
    Mat3x4 prevWorldToObject{};
    Aabb worldBounds{};            // of transform (this frame) only
    uint32_t rootLevel = 0;        // shape->rootLevel()
    TreeView shape{};
};
// Shape's tight solid-voxel bounds [lo, hi) in object space (lo = hi = 0 if empty).
void shapeBounds(TreeView shape, ivec3& lo, ivec3& hi);
// slots[i] from objects[i] (null shape = inactive slot); computes matrices and bounds.
std::vector<ObjectSlot> makeSlots(std::span<const SceneObject> objects);

struct BvhNode {
    vec3 min{};
    uint32_t leftOrFirst = 0;
    vec3 max{};
    uint32_t count = 0;
};
static_assert(sizeof(BvhNode) == 32);
struct InstanceBvh {
    std::vector<BvhNode> nodes;      // empty when no slot is active
    std::vector<uint32_t> leafSlots; // slot indices
};
InstanceBvh buildInstanceBvh(std::span<const ObjectSlot> slots);

struct SceneHit {
    RayHit hit;            // world hit: as raycast(); object hit: voxel/attr/t in the
                           // object's space, normal = axis normal in object space, lodLevel 0
                           // steps: sum of the steps of every traversal the cast made
    uint32_t instance = 0; // 0 = world (or miss), s + 1 = object slot s
    vec3 worldNormal{};    // world face normal (= vec3(hit.normal) for the world and misses;
                           // transformVector(objectToWorld, vec3(hit.normal)) for objects)
    // The ray in the space of the hit: world hits and misses: the input ray (origin,
    // direction) unchanged; object hits: (transformPoint(worldToObject, origin),
    // transformVector(worldToObject, direction)), the ray the object traversal used. The hit
    // point in that space is localOrigin + localDir * hit.t (float, in this order).
    vec3 localOrigin{};
    vec3 localDir{};
};
SceneHit raycastScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                      const Ray& ray, float tMax);
bool occludedScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                   const Ray& ray, float tMax);

// M10: the scene cast with water (water_surface.hpp). After the world and the objects, the
// water is cast with tMax' = best.hit ? best.t : tMax; its hit replaces best iff t < best.t
// (any tie keeps the world or object hit). A water hit has instance 0, worldNormal =
// vec3(normal), lodLevel 0. water == nullptr or water->empty(): the cast above exactly.
// occludedScene ignores water (water casts no shadows; light under the surface is attenuated
// by waterTransmittance in the path tracer instead).
struct WaterSurface;
SceneHit raycastScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                      const WaterSurface* water, const Ray& ray, float tMax);

} // namespace tv::voxel
