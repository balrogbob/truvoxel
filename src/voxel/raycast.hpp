#pragma once
// CPU ray queries against a VoxelTree, in tree space (voxel units). Voxel (x,y,z) occupies
// [x, x+1) x [y, y+1) x [z, z+1); the tree is the half-open box [0, extent)^3. Rays starting
// outside it (including exactly on a face at `extent`) are clipped to it.
//
// raycast() is the hierarchical DDA the GPU will use (M3) and is written to port line for
// line to GLSL: floats only, no recursion, a fixed-size node stack, one reciprocal of the
// direction per ray (no division per step), branch-light step selection. It descends while
// the child bit is set and otherwise skips the whole empty child cell at the coarsest empty
// level. raycastReference() steps voxel by voxel (Amanatides & Woo) using TreeView::get();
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
//
// Level of detail (M7, voxel/lod.hpp). Each function takes an optional LodView; with nullptr
// or a disabled view the result is bit-identical to the plain traversal (lodLevel 0).
// With an enabled view the ray traverses the simplified scene of lodQuery: a solid cell of
// exponent e is hit as a whole. Then voxel = the cell's min corner, lodLevel = e, lodRecord
// and attr = the cell's record and attribute (lodQuery), normal = the entry face of the cell
// (the axis crossed last, as for a voxel), t = where the ray enters the cell (0 and normal
// (0,0,0) if the origin is inside a solid cell).
//  - raycast(): in the descend loop, at node level L the group test (lod.hpp step 1) comes
//    before the child test, and the collapsed child test (step 3) before descending (step 4).
//    A leaf that is empty is skipped as one empty cell of its size (2 sc for a group, sc for
//    a child), exactly like an empty child today: the cell's min corner and size feed the
//    exit-face selection and the next-voxel step; the pop to the deepest common node level
//    is unchanged (levels stay node levels). steps counts loop iterations as before.
//  - raycastReference(): the same voxel-by-voxel march, but a voxel is solid when
//    lodQuery(tree, view, v).solid; the hit reports that cell (cellMin, level, record, attr) with the
//    t and normal of the voxel where the march met it (the first voxel of the cell along the
//    ray, so t is the cell entry).
//  The tie rule and the agreement promise above hold with "voxel" read as "(cell, lodLevel)".
#include <cstdint>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {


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
    uint32_t lodLevel = 0; // e of the hit cell (voxel is its min corner); 0 without LOD
    uint32_t lodRecord = 0; // lodLevel > 0: the cell's LodRecord index (lod.hpp, Appearance);
                            // attr is then lodRecordAttr of it ({} if the view has no records)
};

RayHit raycast(TreeView tree, const Ray& ray, float tMax, const LodView* lod = nullptr);
RayHit raycastReference(TreeView tree, const Ray& ray, float tMax,
                        const LodView* lod = nullptr);
// Any-hit query for shadow rays: true if any solid voxel (cell) is hit with t in [0, tMax].
bool occluded(TreeView tree, const Ray& ray, float tMax, const LodView* lod = nullptr);

// M11: raycast() restricted to one box of the hardware backend (hw_boxes.hpp): the aligned
// cell [boxMin, boxMin + 2^boxExp)^3 (inside the tree; boxExp <= 2 * rootLevel). It is
// raycast() line for line (GLSL tvTraceRayBox mirrors it op for op) with these changes only:
//  - enterTree clips against the box instead of [0, extent)^3: the same slab loop with
//    lo/hi = float(boxMin[a]) / float(boxMin[a] + size) in place of 0 / extent, `inside`
//    meaning inside the box, the entry voxel clamped to [boxMin[a], boxMin[a] + size - 1]
//    (voxelCoord with that range: floor(clamp(p, float(lo), float(hi)))), entry normal from
//    the box's entry axis when the origin is outside the box.
//  - The descent starts at the root (node 0 at rootLevel) as in raycast(); the pop rule is
//    unchanged. When the descent stops at a cell larger than the box (size > 2^boxExp: the
//    box lies inside a LOD leaf), the result is a miss.
//  - kind kHwBoxCell: after the first descent, a miss unless the cell is the box's own cell
//    (cellMin == boxMin and size == 2^boxExp); then a hit (t = the entry t, the entry
//    normal) iff it is solid, else a miss. No walk.
//  - The walk ends (miss) when the next voxel leaves the box on the exit axis (in place of
//    leaving the tree). Iteration cap 3 * 2^boxExp + 8.
// Steps are counted as in raycast(). With the box = the whole tree (boxMin 0, boxExp =
// 2 * rootLevel) and kind kHwBoxWalk the result is bit-identical to raycast().
RayHit raycastInBox(TreeView tree, const Ray& ray, float tMax, ivec3 boxMin, uint32_t boxExp,
                    uint32_t kind, const LodView* lod = nullptr);

} // namespace tv::voxel
