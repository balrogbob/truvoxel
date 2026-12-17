#pragma once
// CPU ray queries against a VoxelTree, in tree space (voxel units). Voxel (x,y,z) occupies
// [x, x+1) x [y, y+1) x [z, z+1); the tree is the half-open box [0, extent)^3. Rays starting
// outside it (including exactly on a face at `extent`) are clipped to it.
//
// raycast() is the hierarchical DDA the GPU will use (M3) and is written to port line for
// line to GLSL: floats only, no recursion, a fixed-size node stack, one reciprocal of the
// direction per ray (no division per step), branch-light step selection. It descends while
// the child bit is set and otherwise skips the whole empty child cell at the coarsest empty
// level. raycastReference() steps voxel by voxel (Amanatides & Woo) using VoxelTree::get();
// it is slow and exists to test raycast().
//
// Conventions shared by both:
//  - direction need not be normalized; t is measured in multiples of `direction` (hit point
//    = origin + t * direction). Hits with t > tMax are misses; tMax may be +inf.
//  - A zero direction, or any non-finite origin/direction component, is a miss (steps = 0).
//    Direction components with |d| < 1e-30 are treated as 0 (the ray never crosses that
//    axis).
//  - If the origin is inside the tree and inside a solid voxel, the hit is that voxel with
//    t = 0 and normal = (0,0,0).
//  - Otherwise normal is the outward face normal of the hit voxel's entry face: a unit axis
//    vector pointing back against the ray on the axis that was crossed last (for a ray
//    entering the tree from outside, the tree face it entered through).
//  - Termination is guaranteed: every iteration moves the current voxel at least one step
//    along the ray on some axis and never backwards on any axis, so steps <= 3 * extent;
//    both functions also stop (miss) at 3 * extent + 8 iterations as a safety cap.
//  - steps counts loop iterations, including the one that finds the hit (a ray starting in
//    a solid voxel has steps = 1).
//  - Exact ties: the reference breaks ties (several faces crossed at the same t) x before y
//    before z. raycast() instead takes, on the non-exit axes, the voxel containing the exit
//    point (clamped so it never moves backwards), so when a ray passes exactly through a
//    voxel edge or corner the two may visit different voxels and differ in hit, t and
//    voxel. Anywhere else they must agree: same hit, t within 1e-4 * max(1, t), same voxel.
#include <cstdint>

#include "core/math.hpp"
#include "voxel/format.hpp"

namespace tv::voxel {

class VoxelTree;

struct Ray {
    vec3 origin;
    vec3 direction;
};

struct RayHit {
    bool hit = false;
    float t = 0.0f;
    ivec3 voxel{};
    ivec3 normal{};
    VoxelAttr attr{};
    uint32_t steps = 0; // traversal iterations (cost metric), filled by both functions
};

RayHit raycast(const VoxelTree& tree, const Ray& ray, float tMax);
RayHit raycastReference(const VoxelTree& tree, const Ray& ray, float tMax);
// Any-hit query for shadow rays: true if any solid voxel is hit with t in [0, tMax].
bool occluded(const VoxelTree& tree, const Ray& ray, float tMax);

} // namespace tv::voxel
