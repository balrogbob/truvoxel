#pragma once
// Read-only view of a sparse 64-tree in the storage format of voxel/format.hpp: the node and
// attribute arrays plus the root level, exactly what the GPU receives. Everything that only
// reads a tree (ray casts, LOD, light lists, reference renders, checks) takes a TreeView, so
// it works on a VoxelTree (each edit allocates runs in place) and on a World (M8: chunk
// blocks, voxel/world.hpp) alike. A VoxelTree converts implicitly.
//
// Validity: the arrays must satisfy format.hpp (root at node 0, runs in range, no empty
// masks below the root). Slots not reachable from the root are ignored (they may hold stale
// data). The view does not own the arrays; it is invalidated by any change to them.
#include <cstdint>
#include <optional>
#include <span>

#include "core/math.hpp"
#include "voxel/format.hpp"

namespace tv::voxel {

class VoxelTree;

struct TreeView {
    std::span<const Node> nodes;
    std::span<const VoxelAttr> attrs;
    uint32_t rootLevel = 1;

    TreeView() = default;
    TreeView(std::span<const Node> n, std::span<const VoxelAttr> a, uint32_t level)
        : nodes(n), attrs(a), rootLevel(level) {}
    TreeView(const VoxelTree& tree); // NOLINT(google-explicit-constructor): implicit on purpose

    int32_t extent() const { return levelSize(rootLevel); }
    bool contains(ivec3 p) const; // 0 <= p < extent on every axis
    // The voxel at p (nullopt if empty or outside), by one descent from the root.
    std::optional<VoxelAttr> get(ivec3 p) const;
    bool isSolid(ivec3 p) const { return get(p).has_value(); }
    // Index of the node at `level` (1 <= level <= rootLevel) whose cell contains p, or
    // nullopt if that cell is empty (or p is outside). level == rootLevel gives 0 unless the
    // tree is empty.
    std::optional<uint32_t> nodeAt(ivec3 p, uint32_t level) const;
};

} // namespace tv::voxel
