#include "voxel/tree_view.hpp"

#include <bit>

#include "voxel/tree.hpp"

namespace tv::voxel {

TreeView::TreeView(const VoxelTree& tree)
    : nodes(tree.nodes()), attrs(tree.attrs()), rootLevel(tree.rootLevel()) {}

bool TreeView::contains(ivec3 p) const {
    const int32_t e = extent();
    return p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < e && p.y < e && p.z < e;
}

std::optional<VoxelAttr> TreeView::get(ivec3 p) const {
    if (!contains(p) || nodes.empty())
        return std::nullopt;
    uint32_t n = 0;
    for (uint32_t level = rootLevel; level > 1; --level) {
        // A truncated node's children are not stored: the region below it reads as empty.
        if (isTruncated(nodes[n]))
            return std::nullopt;
        const uint64_t m = nodes[n].mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const uint32_t i = childIndex(ivec3((p.x >> shift) & 3, (p.y >> shift) & 3,
                                            (p.z >> shift) & 3));
        if (((m >> i) & 1u) == 0)
            return std::nullopt;
        n = nodes[n].childBase + rankBelow(m, i);
    }
    const uint64_t m = nodes[n].mask();
    const uint32_t i = childIndex(ivec3(p.x & 3, p.y & 3, p.z & 3));
    if (((m >> i) & 1u) == 0)
        return std::nullopt;
    return attrs[nodes[n].childBase + rankBelow(m, i)];
}

std::optional<uint32_t> TreeView::nodeAt(ivec3 p, uint32_t level) const {
    if (!contains(p) || nodes.empty() || level < 1 || level > rootLevel)
        return std::nullopt;
    uint32_t n = 0;
    for (uint32_t l = rootLevel; l > level; --l) {
        // Below a truncated node nothing is stored (nodeAt of the node itself still works).
        if (isTruncated(nodes[n]))
            return std::nullopt;
        const uint64_t m = nodes[n].mask();
        const int shift = 2 * (static_cast<int>(l) - 1);
        const uint32_t i = childIndex(ivec3((p.x >> shift) & 3, (p.y >> shift) & 3,
                                            (p.z >> shift) & 3));
        if (((m >> i) & 1u) == 0)
            return std::nullopt;
        n = nodes[n].childBase + rankBelow(m, i);
    }
    // An empty root (the only node that may be empty) has no cell to report.
    if (nodes[n].mask() == 0)
        return std::nullopt;
    return n;
}

} // namespace tv::voxel
