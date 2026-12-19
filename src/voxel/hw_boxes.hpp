#pragma once
// Box decomposition of a tree for the hardware ray tracing backend (M11, docs/PLAN.md §3.1).
//
// The hardware backend puts axis-aligned boxes into acceleration structures and, for every
// box a ray's candidate test reports, runs raycastInBox (raycast.hpp) on that box. The nearest
// box hit (hw rule below) must equal raycast() on the whole tree, up to the grazing cases that
// raycast.hpp already allows between raycast() and raycastReference() (a ray through a cell
// edge or corner, where a walk that starts afresh at a box face may visit a different cell).
//
// Boxes (HwBox). A box is an aligned cell (min corner `min`, a multiple of 2^e; size 2^e):
//   Fine boxes: every non-empty level-2 node (16^3, e = 4) of the tree. Kind kHwBoxWalk:
//     raycastInBox walks the cells inside the box (LOD leaves of size <= 16 included).
//   Coarse boxes (needed only with LOD on): every non-empty cell larger than 16 that LOD can
//     make a leaf (lod.hpp): every non-empty group of a node of level L >= 3 (e = 2L - 1:
//     32, 128, 512, ...) and every non-empty node of level 3 <= L < rootLevel (e = 2L: 64,
//     256, ...). The root is never a leaf and gets no box. Kind kHwBoxCell: raycastInBox only
//     reports the box's own cell (when the LOD descent at the ray's entry point stops exactly
//     at that cell and it is solid).
//   A cell is non-empty iff its subtree holds at least one solid voxel (a group: iff any of
//   its 8 children's mask bits is set).
// Why this covers raycast(): a solid cell of the LOD scene of size <= 16 lies in exactly one
// non-empty level-2 node (fine box); a larger one is a leaf group or node, non-empty, and has
// its own coarse box. A ray reaches a cell only by entering the box containing it, and
// raycastInBox reports that cell at the entry t raycast() would give.
//
// Chunks. Boxes are grouped by chunk (the level-kChunkLevel cell containing them, 256^3,
// world.hpp) so that an edit rebuilds only its chunks' fine boxes:
//   hwFineBoxes(tree, chunkMin, out): the fine boxes inside the chunk at chunkMin (any order:
//     sorted by min z, y, x). A tree with rootLevel <= kChunkLevel is one chunk at (0, 0, 0).
//   hwChunkCoarseBoxes(tree, chunkMin, out): the coarse boxes inside that chunk (e <= 8: the
//     groups of its level-3 and level-4 nodes, its level-3 nodes, and the chunk node itself
//     when it is not the root). An edit rebuilds only its chunks' coarse boxes.
//   hwTopCoarseBoxes(tree, out): the coarse boxes larger than a chunk (e >= 9: groups and
//     nodes of level >= 5). Few; rebuilt whole on any edit. Empty for rootLevel <= 4.
//   hwCoarseBoxes(tree, out): all coarse boxes of the tree = the union of every chunk's and
//     the top's (sorted by e, then min z, y, x), for tests and static trees.
//
// Packing (HwBox::pack / unpack, the GPU primitive data, gpu_types.hpp GpuHwPrim): two uint32:
//   x = min.x | (min.y << 16); y = min.z | (e << 16) | (kind << 24). min components are in
//   [0, 65535] (rootLevel <= 8), e in [4, 15].
//
// Truncated trees (M12, truncate.hpp): a truncated node has no children, so no node boxes
// below it; its groups are coarse boxes (a truncated level-2 node is a fine box as usual).
// hw rule (nearest over boxes, the CPU mirror of the GPU's ray-query loop): over all boxes
// (coarse boxes when the LOD view has nodes: LOD on, or truncated nodes), the hit with the
// smallest t wins; on equal t the one with the smaller (voxel.z, voxel.y, voxel.x), then the
// smaller lodLevel. The result is independent of the order the boxes are visited in.
// raycastBoxes() implements it by brute
// force for tests.
#include <cstdint>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {

inline constexpr uint32_t kHwBoxWalk = 0; // fine box: walk inside it
inline constexpr uint32_t kHwBoxCell = 1; // coarse box: only its own cell
inline constexpr uint32_t kHwFineExponent = 4; // fine boxes are level-2 nodes (16^3)

struct HwBox {
    ivec3 min{};
    uint32_t e = kHwFineExponent; // size 2^e
    uint32_t kind = kHwBoxWalk;

    int32_t size() const { return int32_t(1) << e; }
    void pack(uint32_t out[2]) const;
    static HwBox unpack(const uint32_t in[2]);
    bool operator==(const HwBox&) const = default;
};

// Fine boxes of the chunk with min corner chunkMin (a multiple of 256; for rootLevel <= 4 only
// (0, 0, 0) is valid). Appends to `out` (cleared first).
void hwFineBoxes(TreeView tree, ivec3 chunkMin, std::vector<HwBox>& out);
// Coarse boxes inside the chunk at chunkMin (same validity as hwFineBoxes). out cleared first.
void hwChunkCoarseBoxes(TreeView tree, ivec3 chunkMin, std::vector<HwBox>& out);
// Coarse boxes larger than a chunk (e >= 9). out cleared first.
void hwTopCoarseBoxes(TreeView tree, std::vector<HwBox>& out);
// Coarse boxes of the whole tree. Appends to `out` (cleared first).
void hwCoarseBoxes(TreeView tree, std::vector<HwBox>& out);
// Every fine box of the tree (all chunks), for tests and static trees.
//   A tree of rootLevel 1 has no level-2 node: it has no fine boxes and cannot be decomposed
//   (the hardware backend needs rootLevel >= 2).
void hwAllFineBoxes(TreeView tree, std::vector<HwBox>& out);

// Hit order of the hw rule: true if a is strictly better than b (both hits).
bool hwBetter(const RayHit& a, const RayHit& b);

// Brute-force nearest over the boxes with the hw rule: raycastInBox on every fine box, and on
// every coarse box when lod is enabled. tMax as raycast(). steps = the sum over the boxes.
RayHit raycastBoxes(TreeView tree, std::span<const HwBox> fine, std::span<const HwBox> coarse,
                    const Ray& ray, float tMax, const LodView* lod = nullptr);

} // namespace tv::voxel
