#pragma once
// Sparse 64-tree storage format shared by the CPU tree and (from M3) the GPU.
// See docs/PLAN.md §2. Coordinates are integer voxel units; 1 voxel = 2.5 mm.
//
// A node at level L covers 4^L voxels per axis and has up to 64 children (4x4x4), one bit
// each in its 64-bit mask. Child i of a node has local coordinates childCoord(i), with
//   i = x + 4*y + 16*z   (x, y, z in 0..3).
// The children of a node are stored contiguously ("a run") in increasing bit order, so
// child i lives at childBase + popcount(mask & ((1 << i) - 1)). Empty children use no
// storage. A level-1 node's children are voxels: its childBase indexes the attribute array
// and its mask is the 4x4x4 voxel occupancy. Nodes at level >= 2 index the node array.
// The root is always node 0 and is never moved; it may have an empty mask (empty tree).
// No other node may have an empty mask (empty subtrees are pruned).
//
// Truncated nodes (M12, streaming, docs/PLAN.md §6 "As built (M12)"). A node at level >= 2
// whose `reserved` has kNodeTruncated set has no stored children: its mask still says which
// children are non-empty, but childBase is 0 and nothing below it exists (no nodes, no
// attributes). Such a node is only valid in a tree that is traversed with its LOD data
// (lod.hpp, "Truncation"): the traversal treats each of its 2x2x2-child groups as one LOD
// cell (solid iff that group's bit in its NodeLod.groups), whatever the camera. Voxel queries
// (get, nodeAt below the node, readBrick) see the region below a truncated node as empty.
// VoxelTree never creates truncated nodes (its validate() rejects them); World does for
// coarse chunk tiers.
#include <bit>
#include <cmath>
#include <cstdint>

#include "core/math.hpp"

namespace tv::voxel {

inline constexpr float kVoxelSizeMeters = 0.0025f;
inline constexpr uint32_t kMaxRootLevel = 8; // 4^8 = 65536 voxels (163.84 m) per axis

// 16 bytes, std430/scalar compatible: uvec2 mask, uint childBase, uint reserved.
struct Node {
    uint32_t maskLo = 0;    // children 0..31
    uint32_t maskHi = 0;    // children 32..63
    uint32_t childBase = 0; // first child in the node array (level >= 2) or attribute array (level 1)
    uint32_t reserved = 0;  // flags: kNodeTruncated (bit 0); other bits must be 0

    constexpr uint64_t mask() const { return uint64_t(maskLo) | (uint64_t(maskHi) << 32); }
    constexpr void setMask(uint64_t m) {
        maskLo = static_cast<uint32_t>(m);
        maskHi = static_cast<uint32_t>(m >> 32);
    }
};
static_assert(sizeof(Node) == 16);

inline constexpr uint32_t kNodeTruncated = 1u; // Node::reserved: children not stored (above)
constexpr bool isTruncated(const Node& n) { return (n.reserved & kNodeTruncated) != 0u; }

// 4 bytes per solid voxel. material 0 is reserved (never stored). normal is an octahedral
// encoding (8 bits per component, see encodeNormal); 0 means "no stored normal".
struct VoxelAttr {
    uint16_t material = 0;
    uint16_t normal = 0;
    constexpr bool operator==(const VoxelAttr&) const = default;
};
static_assert(sizeof(VoxelAttr) == 4);

constexpr uint32_t childIndex(ivec3 local) {
    return static_cast<uint32_t>(local.x + 4 * local.y + 16 * local.z);
}
constexpr ivec3 childCoord(uint32_t i) {
    return {static_cast<int32_t>(i & 3u), static_cast<int32_t>((i >> 2) & 3u),
            static_cast<int32_t>((i >> 4) & 3u)};
}
// Number of set bits below bit i: the child's offset within the run.
constexpr uint32_t rankBelow(uint64_t mask, uint32_t i) {
    return static_cast<uint32_t>(std::popcount(mask & ((uint64_t(1) << i) - 1)));
}
// Voxels per axis covered by a node at `level` (level 0 = a single voxel); level <= 15.
constexpr int32_t levelSize(uint32_t level) { return int32_t(1) << (2 * level); }

// Octahedral normal encoding into 16 bits (8-bit snorm-like per component, never 0 for a
// valid unit vector: the encoding maps [-1,1] to [1,255]). decodeNormal(0) returns (0,0,0).
uint16_t encodeNormal(vec3 n);
vec3 decodeNormal(uint16_t e);

} // namespace tv::voxel
