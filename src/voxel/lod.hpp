#pragma once
// View-dependent level of detail (M7) for the sparse 64-tree.
//
// Far from the camera a voxel covers less than a pixel, so the traversal stops early and
// treats a whole aligned cell as one solid or empty block. The simplified scene is a pure
// function of (tree, camera position, scale): every ray of a frame (primary, shadow, bounce,
// cache refresh) sees the same set of solid cells, so LOD changes the geometry consistently,
// not per ray.
//
// Cells. A cell of exponent e is the aligned cube of size s = 2^e voxels with min corner
// cellMin (cellMin a multiple of s). Even e = 2k are node cells of level k (k = 0: a voxel).
// Odd e = 2k + 1 are "groups": the 2x2x2 block of a level-(k+1) node's children (size 4^k)
// with the same (lx >> 1, ly >> 1, lz >> 1). Group g of a node:
//   g = (lx >> 1) | ((ly >> 1) << 1) | ((lz >> 1) << 2)               (0..7)
//   children of g: bits groupChildMask(g) = 0x330033 << (2 gx + 8 gy + 32 gz),
//   gx = g & 1, gy = (g >> 1) & 1, gz = g >> 2.
//
// Leaf rule (lodIsLeaf). A cell (cellMin, s) is a leaf if
//   dist2 * (scale * scale) >= float(s) * float(s)
// with, in this order and in float (-ffp-contract=off / `precise`):
//   c = vec3(cellMin) + 0.5f * float(s)           (per component: float(cellMin[a]) + 0.5f * float(s))
//   d = c - camera;  dist2 = (d.x * d.x + d.y * d.y) + d.z * d.z
// i.e. the cell is at most `bias` pixels across on screen at the distance of its centre
// (scale = lodScale below). scale <= 0 never makes a leaf.
//
// Descent (lodQuery; the GPU and CPU traversals implement exactly this decision for the cell
// they are in). Start at the root node (node 0, level L = rootLevel; the root cell itself is
// never a leaf). At a node N of level L >= 1 and voxel v inside it, child size sc = 4^(L-1):
//   1. group g of v, groupMin = v & ~(2 sc - 1): if lodIsLeaf(groupMin, 2 sc):
//        the cell is (groupMin, e = 2L - 1), solid iff bit g of lod[N].groups,
//        attr = groupRep(N, g) when solid. Stop.
//   2. child i = childIndex of v, childMin = v & ~(sc - 1):
//      L == 1: the cell is the voxel (v, e = 0), solid iff mask bit i, attr = the voxel's.
//        Stop.
//   3. if lodIsLeaf(childMin, sc): the cell is (childMin, e = 2L - 2), solid iff collapsed
//        bit i of lod[N], attr = lod[child slot].repAttr when solid. Stop.
//   4. mask bit i clear: the cell is (childMin, e = 2L - 2), empty. Stop.
//      Otherwise descend into the child node (slot = childBase + rankBelow(mask, i)), L - 1.
// With LOD off (no LOD data or scale <= 0) steps 1 and 3 never fire and this is the plain
// tree: the cell is the voxel when solid (e = 0) and the coarsest empty child otherwise.
//
// Collapsed data (NodeLod, built bottom-up by buildLod, one per node, parallel to
// tree.nodes()):
//   level 1 node: collapsed = mask (a voxel is solid as itself).
//   level >= 2 node: collapsed bit i = (mask bit i) && popcount(lod[child].groups) >= 4.
//   groups bit g = popcount(collapsed & groupChildMask(g)) >= 4    (a majority, half up).
//   exposed (surface children):
//     level 1 node: bit j iff voxel j is solid and at least one of its 6 face neighbours in
//       the whole tree is empty (a neighbour outside the tree counts as empty);
//     level >= 2 node: bit j iff mask bit j and lod[child].exposed() != 0 (the child's cell
//       holds a surface voxel).
//   groupRep(N, g): C = collapsed & groupChildMask(g); E = C & exposed;
//     j = lowest set bit of (E != 0 ? E : C), slot = childBase + rankBelow(mask, j);
//     level 1: attrs[slot]; else lod[slot].repAttr.
//     (Only defined when C is non-empty; it is whenever groups bit g is set.)
//   repAttr: among the set bits g of groups, the lowest one whose group has
//     (collapsed & exposed & groupChildMask(g)) != 0, else the lowest set bit of groups;
//     repAttr = groupRep(N, that g), or 0 if groups == 0.
// So a collapsed cell is solid when at least half of its sub-cells are (each judged the same
// way one level down), and takes the attribute of its first solid sub-cell in bit order
// that lies on the surface (else of its first solid sub-cell): seen from afar a cell shows
// what is visible of it (grass on a terrain), not what is buried under it (the first cell
// in bit order is the lowest, which is the dirt under the grass).
// Entries of unused node slots (free runs) are all zero.
//
// Cost: buildLod visits every live node once. Exposure tests a voxel's neighbours inside its
// level-1 node with mask bit operations; across node boundaries it fetches the mask of each of
// the 6 neighbouring level-1 nodes once per node (0 = empty or outside the tree) and tests the
// 16 voxels of that face with bit operations, never one tree query per voxel (a solid 2048^2
// terrain must not take seconds). Uploads rebuild it whole (M7).
#include <cstdint>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"

namespace tv::voxel {

class VoxelTree;

// 32 bytes, scalar compatible: uvec4(collapsedLo, collapsedHi, exposedLo, exposedHi),
// uvec4(groups, repAttr, 0, 0).
struct NodeLod {
    uint32_t collapsedLo = 0; // children 0..31
    uint32_t collapsedHi = 0; // children 32..63
    uint32_t exposedLo = 0;   // surface children 0..31 (see "exposed")
    uint32_t exposedHi = 0;   // surface children 32..63
    uint32_t groups = 0;      // bits 0..7; bits 8..31 are 0
    uint32_t repAttr = 0;     // VoxelAttr packed: material | normal << 16 (0 if groups == 0)
    uint32_t reserved[2] = {0, 0};

    constexpr uint64_t collapsed() const {
        return uint64_t(collapsedLo) | (uint64_t(collapsedHi) << 32);
    }
    constexpr void setCollapsed(uint64_t m) {
        collapsedLo = static_cast<uint32_t>(m);
        collapsedHi = static_cast<uint32_t>(m >> 32);
    }
    constexpr uint64_t exposed() const {
        return uint64_t(exposedLo) | (uint64_t(exposedHi) << 32);
    }
    constexpr void setExposed(uint64_t m) {
        exposedLo = static_cast<uint32_t>(m);
        exposedHi = static_cast<uint32_t>(m >> 32);
    }
};
static_assert(sizeof(NodeLod) == 32);

constexpr uint32_t packAttr(VoxelAttr a) {
    return uint32_t(a.material) | (uint32_t(a.normal) << 16);
}
constexpr VoxelAttr unpackAttr(uint32_t p) {
    return VoxelAttr{static_cast<uint16_t>(p & 0xFFFFu), static_cast<uint16_t>(p >> 16)};
}

// Group of child i (i = x + 4y + 16z): (x >> 1) | ((y >> 1) << 1) | ((z >> 1) << 2).
constexpr uint32_t childGroup(uint32_t i) {
    return ((i & 3u) >> 1) | ((((i >> 2) & 3u) >> 1) << 1) | ((((i >> 4) & 3u) >> 1) << 2);
}
// Mask of the 8 children of group g: 0x330033 << (2 gx + 8 gy + 32 gz).
constexpr uint64_t groupChildMask(uint32_t g) {
    const uint32_t shift = 2u * (g & 1u) + 8u * ((g >> 1) & 1u) + 32u * (g >> 2);
    return uint64_t(0x330033u) << shift;
}

// Builds the NodeLod array for `tree` (size tree.nodes().size(), parallel to it).
std::vector<NodeLod> buildLod(const VoxelTree& tree);

// The camera-dependent part. Disabled (plain traversal) when nodes is empty or scale <= 0.
// When enabled, nodes.size() must equal tree.nodes().size() of the tree it is used with
// (raycast, occluded, raycastReference and lodQuery assert it: a stale array after an edit
// would read out of bounds).
struct LodView {
    std::span<const NodeLod> nodes; // buildLod(tree) of the tree being traversed
    vec3 camera{};                  // tree space (FrameUniforms::cameraPosition)
    float scale = 0.0f;             // FrameUniforms::lodScale
    bool enabled() const { return !nodes.empty() && scale > 0.0f; }
};

// scale = (bias * (2 * tanHalfFovY)) / float(renderHeight), evaluated in float in that order
// (computed once on the CPU per frame and stored in FrameUniforms::lodScale; 0 = off).
float lodScale(float bias, float tanHalfFovY, uint32_t renderHeight);

// groupRep(N, g) as defined above, for node `node` at `level` (>= 1) of `tree`, using `lod`
// (buildLod(tree)). Returns the packed attribute. Shared by lodQuery and raycast.
uint32_t lodGroupRep(const VoxelTree& tree, std::span<const NodeLod> lod, uint32_t node,
                     uint32_t level, uint32_t g);

// The leaf rule above (false when !view.enabled()).
bool lodIsLeaf(const LodView& view, ivec3 cellMin, int32_t size);

struct LodCell {
    bool solid = false;
    ivec3 cellMin{};
    uint32_t level = 0;  // e: the cell is 2^e voxels per axis
    VoxelAttr attr{};    // when solid
};
// The cell of the descent above that contains voxel v (0 <= v < extent). With view disabled
// (or nullptr) it is the plain tree's answer.
LodCell lodQuery(const VoxelTree& tree, const LodView* view, ivec3 v);

} // namespace tv::voxel
