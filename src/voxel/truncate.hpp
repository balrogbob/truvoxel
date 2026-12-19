#pragma once
// Coarse copies of a tree for streaming (M12, docs/PLAN.md §6 "As built (M12)").
//
// truncateTree(tree, lod, keepLevel) keeps the nodes of level >= keepLevel and drops
// everything below (nodes and attributes). The nodes of level keepLevel become truncated
// (format.hpp: kNodeTruncated set, mask kept, childBase 0); nodes above keep their masks.
// Layout: the kept nodes in VoxelTree::compact() order (runs placed depth first, children in
// bit order), node 0 = the root, childBase rebased. lod[i] is the source NodeLod of the node
// that became node i, with recordBase rebased into `records`, which holds the kept nodes'
// records (each node's own record, then its groups', contiguous, in node order) and at least
// one entry. attrs is empty.
//   keepLevel in [1, tree.rootLevel] (1: M13e, a coarse-generated chunk's tree, whose level-1
//   nodes become the truncated nodes of the chunk's level >= 2; World relabels it); keepLevel == rootLevel keeps only the root, truncated
//   (an empty root stays an empty, untruncated root).
//   lod must be buildLod(tree) or equal to it entry for entry (a World chunk's subtree LOD
//   with its border included).
// Traversed with its own lod (lod.hpp, "Truncation"), the result gives the same hits as the
// source tree with the source lod wherever every group of a truncated node is a leaf
// (hit cell, t, normal, lodLevel; record content, not index). Groups that are not leaves are
// still drawn as solid/empty blocks (coarser than the full tree).
#include <cstdint>
#include <vector>

#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {

struct TruncatedTree {
    std::vector<Node> nodes;
    std::vector<NodeLod> lod;          // parallel to nodes
    std::vector<LodRecord> records;    // at least one entry
    uint32_t rootLevel = 1;
    TreeView view() const { return TreeView(nodes, {}, rootLevel); }
};

TruncatedTree truncateTree(TreeView tree, const LodData& lod, uint32_t keepLevel);

// Smallest cell the traversal can stop at inside a node truncated at keepLevel: its groups,
// 2 * 4^(keepLevel - 1) voxels (keepLevel 2: 8, 3: 32, 4: 128).
constexpr int32_t truncatedCellSize(uint32_t keepLevel) { return 2 * levelSize(keepLevel - 1); }

} // namespace tv::voxel
