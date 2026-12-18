#include "voxel/lod.hpp"

#include <bit>
#include <cstdint>
#include <span>
#include <vector>

#include "core/log.hpp"
#include "voxel/tree.hpp"

namespace tv::voxel {
namespace {

// Mask of the level-1 node whose cell starts at `origin` (a multiple of 4 on each axis), or 0
// when there is no such node: outside the tree, or on a path through an empty child.
uint64_t level1Mask(const VoxelTree& tree, ivec3 origin) {
    if (!tree.contains(origin))
        return 0;
    const std::vector<Node>& nodes = tree.nodes();
    uint32_t node = 0;
    for (uint32_t level = tree.rootLevel(); level > 1; --level) {
        const Node& n = nodes[node];
        const uint64_t mask = n.mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const ivec3 local{(origin.x >> shift) & 3, (origin.y >> shift) & 3,
                          (origin.z >> shift) & 3};
        const uint32_t i = childIndex(local);
        if (((mask >> i) & 1u) == 0)
            return 0;
        node = n.childBase + rankBelow(mask, i);
    }
    return nodes[node].mask();
}

// Surface voxels of the level-1 node at `origin` with solid voxel mask m (lod.hpp, "exposed"):
// bit j iff voxel j is solid and one of its six face neighbours is empty (outside the tree
// counts as empty). Neighbours inside the node are bit shifts of m. A face voxel's neighbour
// lies in the adjacent level-1 node: that node's mask is fetched once per face and shifted so
// that its facing layer lines up with this node's boundary layer.
uint64_t exposedVoxels(const VoxelTree& tree, ivec3 origin, uint64_t m) {
    constexpr uint64_t kXHi = 0x8888888888888888ull; // x == 3
    constexpr uint64_t kXLo = 0x1111111111111111ull; // x == 0
    constexpr uint64_t kYHi = 0xF000F000F000F000ull; // y == 3
    constexpr uint64_t kYLo = 0x000F000F000F000Full; // y == 0
    constexpr uint64_t kZHi = 0xFFFF000000000000ull; // z == 3
    constexpr uint64_t kZLo = 0x000000000000FFFFull; // z == 0

    // In-node neighbour solid, per direction (+x, -x, +y, -y, +z, -z); voxels whose neighbour
    // leaves the node are excluded here and handled by the face tests below.
    const uint64_t inNeighbour[6] = {
        (m >> 1) & ~kXHi, (m << 1) & ~kXLo, (m >> 4) & ~kYHi,
        (m << 4) & ~kYLo, (m >> 16) & ~kZHi, (m << 16) & ~kZLo,
    };
    const uint64_t boundary[6] = {kXHi, kXLo, kYHi, kYLo, kZHi, kZLo};

    uint64_t exposed = 0;
    for (int d = 0; d < 6; ++d)
        exposed |= m & ~inNeighbour[d] & ~boundary[d];

    // Across a face: a boundary voxel j looks at the voxel on the facing layer of the neighbour
    // (same y and z). For +x, voxel j (x == 3) faces neighbour voxel j - 3 (x == 0), so the
    // neighbour mask is shifted left by 3; -x shifts right by 3, and y and z use 12 and 48.
    if ((m & kXHi) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{4, 0, 0});
        exposed |= m & kXHi & ~(nb << 3);
    }
    if ((m & kXLo) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{-4, 0, 0});
        exposed |= m & kXLo & ~(nb >> 3);
    }
    if ((m & kYHi) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{0, 4, 0});
        exposed |= m & kYHi & ~(nb << 12);
    }
    if ((m & kYLo) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{0, -4, 0});
        exposed |= m & kYLo & ~(nb >> 12);
    }
    if ((m & kZHi) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{0, 0, 4});
        exposed |= m & kZHi & ~(nb << 48);
    }
    if ((m & kZLo) != 0) {
        const uint64_t nb = level1Mask(tree, origin + ivec3{0, 0, -4});
        exposed |= m & kZLo & ~(nb >> 48);
    }
    return exposed;
}

// Fills out[node] (and, first, the entries of its children) in post-order. `origin` is the
// minimum corner of the node's cell.
void buildNode(const VoxelTree& tree, std::vector<NodeLod>& out, uint32_t node, uint32_t level,
               ivec3 origin) {
    const Node& n = tree.nodes()[node];
    const uint64_t mask = n.mask();
    uint64_t collapsed = 0;
    uint64_t exposed = 0;
    if (level == 1) {
        collapsed = mask; // a voxel is solid as itself
        exposed = exposedVoxels(tree, origin, mask);
    } else {
        const int32_t sc = levelSize(level - 1);
        for (uint32_t i = 0; i < 64; ++i) {
            if (((mask >> i) & 1u) == 0)
                continue;
            const uint32_t slot = n.childBase + rankBelow(mask, i);
            buildNode(tree, out, slot, level - 1, origin + childCoord(i) * sc);
            if (std::popcount(out[slot].groups) >= 4)
                collapsed |= uint64_t(1) << i;
            if (out[slot].exposed() != 0)
                exposed |= uint64_t(1) << i;
        }
    }
    uint32_t groups = 0;
    for (uint32_t g = 0; g < 8; ++g) {
        if (std::popcount(collapsed & groupChildMask(g)) >= 4)
            groups |= 1u << g;
    }
    NodeLod& ln = out[node];
    ln.setCollapsed(collapsed);
    ln.setExposed(exposed);
    ln.groups = groups;
    ln.repAttr = 0;
    if (groups != 0) {
        // The group whose attribute the node takes (lod.hpp, repAttr): the lowest set bit g of
        // groups whose group holds a surface collapsed child, else the lowest set bit of groups.
        const uint64_t surface = collapsed & exposed;
        uint32_t rep = static_cast<uint32_t>(std::countr_zero(groups));
        for (uint32_t g = 0; g < 8; ++g) {
            if (((groups >> g) & 1u) != 0 && (surface & groupChildMask(g)) != 0) {
                rep = g;
                break;
            }
        }
        ln.repAttr = lodGroupRep(tree, out, node, level, rep);
    }
}

} // namespace

std::vector<NodeLod> buildLod(const VoxelTree& tree) {
    std::vector<NodeLod> lod(tree.nodes().size());
    if (!lod.empty())
        buildNode(tree, lod, 0, tree.rootLevel(), ivec3{0, 0, 0});
    return lod;
}

uint32_t lodGroupRep(const VoxelTree& tree, std::span<const NodeLod> lod, uint32_t node,
                     uint32_t level, uint32_t g) {
    const Node& n = tree.nodes()[node];
    const uint64_t inGroup = lod[node].collapsed() & groupChildMask(g);
    const uint64_t surface = inGroup & lod[node].exposed();
    const uint64_t pick = surface != 0 ? surface : inGroup;
    TV_ASSERT(pick != 0, "lodGroupRep: group %u of node %u has no collapsed child", g, node);
    const uint32_t j = static_cast<uint32_t>(std::countr_zero(pick));
    const uint32_t slot = n.childBase + rankBelow(n.mask(), j);
    return level == 1 ? packAttr(tree.attrs()[slot]) : lod[slot].repAttr;
}

float lodScale(float bias, float tanHalfFovY, uint32_t renderHeight) {
    if (renderHeight == 0)
        return 0.0f; // no meaningful scale: off
    return (bias * (2.0f * tanHalfFovY)) / static_cast<float>(renderHeight);
}

bool lodIsLeaf(const LodView& view, ivec3 cellMin, int32_t size) {
    if (!view.enabled())
        return false;
    const float s = static_cast<float>(size);
    const float cx = static_cast<float>(cellMin.x) + 0.5f * s;
    const float cy = static_cast<float>(cellMin.y) + 0.5f * s;
    const float cz = static_cast<float>(cellMin.z) + 0.5f * s;
    const float dx = cx - view.camera.x;
    const float dy = cy - view.camera.y;
    const float dz = cz - view.camera.z;
    const float dist2 = (dx * dx + dy * dy) + dz * dz;
    return dist2 * (view.scale * view.scale) >= s * s;
}

LodCell lodQuery(const VoxelTree& tree, const LodView* view, ivec3 v) {
    const bool on = view != nullptr && view->enabled();
    if (on)
        TV_ASSERT(view->nodes.size() == tree.nodes().size(),
                  "stale LodView: %zu entries for a tree of %zu nodes", view->nodes.size(),
                  tree.nodes().size());
    const std::vector<Node>& nodes = tree.nodes();
    const std::vector<VoxelAttr>& attrs = tree.attrs();

    LodCell out;
    uint32_t node = 0;
    uint32_t level = tree.rootLevel();
    for (;;) {
        const Node& n = nodes[node];
        const uint64_t mask = n.mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const ivec3 local{(v.x >> shift) & 3, (v.y >> shift) & 3, (v.z >> shift) & 3};
        const uint32_t i = childIndex(local);
        const int32_t sc = levelSize(level - 1);

        // Step 1: the group of v.
        if (on) {
            const int32_t gSize = 2 * sc;
            const ivec3 gMin{v.x & ~(gSize - 1), v.y & ~(gSize - 1), v.z & ~(gSize - 1)};
            if (lodIsLeaf(*view, gMin, gSize)) {
                const uint32_t g = childGroup(i);
                out.cellMin = gMin;
                out.level = 2 * level - 1;
                if (((view->nodes[node].groups >> g) & 1u) != 0) {
                    out.solid = true;
                    out.attr = unpackAttr(lodGroupRep(tree, view->nodes, node, level, g));
                }
                return out;
            }
        }

        const bool set = ((mask >> i) & 1u) != 0;
        const ivec3 childMin{v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1)};

        // Step 2: level 1, the child is a voxel.
        if (level == 1) {
            out.cellMin = childMin;
            out.level = 0;
            if (set) {
                out.solid = true;
                out.attr = attrs[n.childBase + rankBelow(mask, i)];
            }
            return out;
        }

        // Step 3: the child cell is a leaf.
        if (on && lodIsLeaf(*view, childMin, sc)) {
            out.cellMin = childMin;
            out.level = 2 * level - 2;
            if (set && ((view->nodes[node].collapsed() >> i) & 1u) != 0) {
                const uint32_t slot = n.childBase + rankBelow(mask, i);
                out.solid = true;
                out.attr = unpackAttr(view->nodes[slot].repAttr);
            }
            return out;
        }

        // Step 4: empty child, or descend.
        if (!set) {
            out.cellMin = childMin;
            out.level = 2 * level - 2;
            return out;
        }
        node = n.childBase + rankBelow(mask, i);
        --level;
    }
}

} // namespace tv::voxel
