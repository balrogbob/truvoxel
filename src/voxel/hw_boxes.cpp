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
// order. Empty nodes (never stored below the root) add nothing.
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
// `min`): the non-empty groups of every node of level >= 3 and the non-empty nodes of level
// >= 3 below the root (the root itself gets no box, see hw_boxes.hpp).
void collectCoarse(TreeView tree, uint32_t node, uint32_t level, ivec3 min,
                   std::vector<HwBox>& out) {
    const Node& n = tree.nodes[node];
    const uint64_t mask = n.mask();
    if (mask == 0 || level < 3)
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
    for (uint64_t m = mask; m != 0; m &= m - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(m));
        const uint32_t child = n.childBase + rankBelow(mask, i);
        const ivec3 c = childCoord(i);
        const ivec3 cMin{min.x + c.x * sc, min.y + c.y * sc, min.z + c.z * sc};
        if (level - 1 >= 3) {
            // The child node is a LOD leaf candidate (level - 1 < root always holds here).
            out.push_back(HwBox{cMin, 2 * (level - 1), kHwBoxCell});
            collectCoarse(tree, child, level - 1, cMin, out);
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

void hwCoarseBoxes(TreeView tree, std::vector<HwBox>& out) {
    out.clear();
    if (tree.nodes.empty() || tree.rootLevel < 3)
        return;
    collectCoarse(tree, 0, tree.rootLevel, ivec3{}, out);
    std::sort(out.begin(), out.end(), [](const HwBox& a, const HwBox& b) {
        if (a.e != b.e)
            return a.e < b.e;
        if (a.min.z != b.min.z)
            return a.min.z < b.min.z;
        if (a.min.y != b.min.y)
            return a.min.y < b.min.y;
        return a.min.x < b.min.x;
    });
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
    if (lod != nullptr && lod->enabled())
        for (const HwBox& b : coarse)
            consider(b);
    best.steps = steps;
    return best;
}

} // namespace tv::voxel
