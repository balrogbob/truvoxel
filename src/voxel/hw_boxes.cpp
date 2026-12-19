#include "voxel/hw_boxes.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "core/log.hpp"
#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/world.hpp"

namespace tv::voxel {
namespace {

// Level of a fine box's node (e = 2 * level = kHwFineExponent).
constexpr uint32_t kFineLevel = kHwFineExponent / 2;

// Appends the fine boxes below `node` (at `level` >= kFineLevel, min corner `min`) in tree
// order. Empty nodes (never stored below the root) add nothing. A truncated node (M12) has no
// stored children: a truncated level-2 node is still a fine box (its groups are walked), a
// truncated node above level 2 has no fine boxes at all (its groups are coarse boxes).
void collectFine(TreeView tree, uint32_t node, uint32_t level, ivec3 min,
                 std::vector<HwBox>& out) {
    const Node& n = tree.nodes[node];
    const uint64_t mask = n.mask();
    if (mask == 0 || level < kFineLevel)
        return;
    if (level == kFineLevel) {
        out.push_back(HwBox{min, kHwFineExponent, kHwBoxWalk});
        return;
    }
    if (isTruncated(n))
        return;
    const int32_t sc = levelSize(level - 1);
    for (uint64_t m = mask; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        const uint32_t child = n.childBase + rankBelow(mask, i);
        const ivec3 c = childCoord(i);
        const ivec3 cMin{min.x + c.x * sc, min.y + c.y * sc, min.z + c.z * sc};
        collectFine(tree, child, level - 1, cMin, out);
    }
}

// Appends the coarse boxes of the groups and nodes below `node` (at `level`, min corner
// `min`): the non-empty groups of every node of level >= minLevel and the non-empty nodes of
// level >= minLevel below it (never the node itself). minLevel = 3 gives every coarse box of
// the subtree (the root itself gets no box, see hw_boxes.hpp); minLevel = 5 gives the boxes
// with e >= 9 (a group of a level-L node has e = 2L - 1, a node of level L has e = 2L).
// A truncated node (M12) gets its group boxes but no node boxes below it and no descent: its
// children are not stored.
void collectCoarse(TreeView tree, uint32_t node, uint32_t level, ivec3 min, uint32_t minLevel,
                   std::vector<HwBox>& out) {
    const Node& n = tree.nodes[node];
    const uint64_t mask = n.mask();
    if (mask == 0 || level < minLevel)
        return;
    const int32_t sc = levelSize(level - 1);
    // Groups of this node: 2 x 2 x 2 children, size 2 sc = 2^(2 level - 1).
    for (uint32_t g = 0; g < 8; ++g) {
        if ((mask & groupChildMask(g)) == 0)
            continue;
        const ivec3 off{static_cast<int32_t>(g & 1u) * 2 * sc,
                        static_cast<int32_t>((g >> 1) & 1u) * 2 * sc,
                        static_cast<int32_t>(g >> 2) * 2 * sc};
        out.push_back(HwBox{min + off, 2 * level - 1, kHwBoxCell});
    }
    if (isTruncated(n))
        return;
    for (uint64_t m = mask; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        const uint32_t child = n.childBase + rankBelow(mask, i);
        const ivec3 c = childCoord(i);
        const ivec3 cMin{min.x + c.x * sc, min.y + c.y * sc, min.z + c.z * sc};
        if (level - 1 >= minLevel) {
            // The child node is a LOD leaf candidate (level - 1 < root always holds here).
            out.push_back(HwBox{cMin, 2 * (level - 1), kHwBoxCell});
            collectCoarse(tree, child, level - 1, cMin, minLevel, out);
        }
    }
}

// Sort by min z, y, x (the order of hwFineBoxes and hwAllFineBoxes).
void sortFine(std::vector<HwBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), [](const HwBox& a, const HwBox& b) {
        if (a.min.z != b.min.z)
            return a.min.z < b.min.z;
        if (a.min.y != b.min.y)
            return a.min.y < b.min.y;
        return a.min.x < b.min.x;
    });
}

// Sort by e, then min z, y, x (the order of hwCoarseBoxes).
void sortCoarse(std::vector<HwBox>& boxes) {
    std::sort(boxes.begin(), boxes.end(), [](const HwBox& a, const HwBox& b) {
        if (a.e != b.e)
            return a.e < b.e;
        if (a.min.z != b.min.z)
            return a.min.z < b.min.z;
        if (a.min.y != b.min.y)
            return a.min.y < b.min.y;
        return a.min.x < b.min.x;
    });
}

// The level-kChunkLevel node containing chunkMin (none if that chunk is empty), for a tree of
// rootLevel > kChunkLevel. Asserts that chunkMin is a chunk corner.
std::optional<uint32_t> chunkNode(TreeView tree, ivec3 chunkMin) {
    TV_ASSERT((chunkMin.x & (kChunkSize - 1)) == 0 && (chunkMin.y & (kChunkSize - 1)) == 0 &&
                  (chunkMin.z & (kChunkSize - 1)) == 0,
              "chunk min corner must be a multiple of %d", kChunkSize);
    return tree.nodeAt(chunkMin, kChunkLevel);
}

} // namespace

void HwBox::pack(uint32_t out[2]) const {
    TV_ASSERT(min.x >= 0 && min.y >= 0 && min.z >= 0 && min.x <= 65535 && min.y <= 65535 &&
                  min.z <= 65535,
              "hw box min out of 16-bit range");
    TV_ASSERT(e >= kHwFineExponent && e <= 15, "hw box exponent %u out of [4, 15]", e);
    TV_ASSERT(kind <= 1, "hw box kind %u", kind);
    out[0] = uint32_t(min.x) | (uint32_t(min.y) << 16);
    out[1] = uint32_t(min.z) | (e << 16) | (kind << 24);
}

HwBox HwBox::unpack(const uint32_t in[2]) {
    HwBox b;
    b.min = ivec3{static_cast<int32_t>(in[0] & 0xFFFFu), static_cast<int32_t>(in[0] >> 16),
                  static_cast<int32_t>(in[1] & 0xFFFFu)};
    b.e = (in[1] >> 16) & 0xFFu;
    b.kind = in[1] >> 24;
    return b;
}

void hwFineBoxes(TreeView tree, ivec3 chunkMin, std::vector<HwBox>& out) {
    out.clear();
    if (tree.nodes.empty() || tree.rootLevel < kFineLevel)
        return;
    if (tree.rootLevel <= kChunkLevel) {
        TV_ASSERT(chunkMin == ivec3{}, "a tree of rootLevel <= kChunkLevel is one chunk at 0");
        collectFine(tree, 0, tree.rootLevel, ivec3{}, out);
    } else {
        TV_ASSERT((chunkMin.x & (kChunkSize - 1)) == 0 && (chunkMin.y & (kChunkSize - 1)) == 0 &&
                      (chunkMin.z & (kChunkSize - 1)) == 0,
                  "chunk min corner must be a multiple of %d", kChunkSize);
        // The chunk is the level-kChunkLevel node containing chunkMin (none if it is empty).
        const std::optional<uint32_t> chunk = tree.nodeAt(chunkMin, kChunkLevel);
        if (!chunk)
            return;
        collectFine(tree, *chunk, kChunkLevel, chunkMin, out);
    }
    sortFine(out);
}

void hwChunkCoarseBoxes(TreeView tree, ivec3 chunkMin, std::vector<HwBox>& out) {
    out.clear();
    if (tree.nodes.empty() || tree.rootLevel < 3)
        return;
    if (tree.rootLevel <= kChunkLevel) {
        // One chunk: the whole tree (the root gets no box, and no chunk box either).
        TV_ASSERT(chunkMin == ivec3{}, "a tree of rootLevel <= kChunkLevel is one chunk at 0");
        collectCoarse(tree, 0, tree.rootLevel, ivec3{}, 3, out);
    } else {
        const std::optional<uint32_t> chunk = chunkNode(tree, chunkMin);
        if (!chunk)
            return;
        // The chunk node itself (e = 2 * kChunkLevel, not the root), then the groups and
        // nodes below it (e <= 7).
        out.push_back(HwBox{chunkMin, 2 * kChunkLevel, kHwBoxCell});
        collectCoarse(tree, *chunk, kChunkLevel, chunkMin, 3, out);
    }
    sortCoarse(out);
}

void hwTopCoarseBoxes(TreeView tree, std::vector<HwBox>& out) {
    out.clear();
    // Levels >= 5 only: the groups of level >= 5 nodes (e >= 9) and the nodes of level >= 5
    // below the root. A tree of rootLevel <= 4 has none.
    if (tree.nodes.empty() || tree.rootLevel <= kChunkLevel)
        return;
    collectCoarse(tree, 0, tree.rootLevel, ivec3{}, kChunkLevel + 1, out);
    sortCoarse(out);
}

void hwCoarseBoxes(TreeView tree, std::vector<HwBox>& out) {
    out.clear();
    if (tree.nodes.empty() || tree.rootLevel < 3)
        return;
    collectCoarse(tree, 0, tree.rootLevel, ivec3{}, 3, out);
    sortCoarse(out);
}

void hwAllFineBoxes(TreeView tree, std::vector<HwBox>& out) {
    out.clear();
    if (tree.nodes.empty() || tree.rootLevel < kFineLevel)
        return;
    collectFine(tree, 0, tree.rootLevel, ivec3{}, out);
    sortFine(out);
}

bool hwBetter(const RayHit& a, const RayHit& b) {
    if (a.t != b.t)
        return a.t < b.t;
    if (a.voxel.z != b.voxel.z)
        return a.voxel.z < b.voxel.z;
    if (a.voxel.y != b.voxel.y)
        return a.voxel.y < b.voxel.y;
    if (a.voxel.x != b.voxel.x)
        return a.voxel.x < b.voxel.x;
    return a.lodLevel < b.lodLevel;
}

RayHit raycastBoxes(TreeView tree, std::span<const HwBox> fine, std::span<const HwBox> coarse,
                    const Ray& ray, float tMax, const LodView* lod) {
    RayHit best;
    uint32_t steps = 0;
    const auto consider = [&](const HwBox& b) {
        const RayHit h = raycastInBox(tree, ray, tMax, b.min, b.e, b.kind, lod);
        steps += h.steps;
        if (h.hit && (!best.hit || hwBetter(h, best)))
            best = h;
    };
    for (const HwBox& b : fine)
        consider(b);
    // Coarse boxes: with LOD on, and with truncated nodes (M12), whose groups are cells even
    // with LOD off. Otherwise a coarse box can never hit (LOD off stops at voxels only).
    if (lod != nullptr && !lod->nodes.empty())
        for (const HwBox& b : coarse)
            consider(b);
    best.steps = steps;
    return best;
}

} // namespace tv::voxel
