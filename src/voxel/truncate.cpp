#include "voxel/truncate.hpp"

#include <bit>

#include "core/log.hpp"

namespace tv::voxel {
namespace {

// Lays out the kept part of the source subtree at `src` (level `level`) at new index `dst`,
// in compact order (VoxelTree::compact): a node's child run is placed when the node is
// visited, then its children are visited in bit order. srcOf[i] receives the source index of
// new node i. Nodes at keepLevel lose their children and are flagged truncated; an empty node
// (only the root can be one) stays untruncated.
void layout(TreeView tree, uint32_t src, uint32_t dst, uint32_t level, uint32_t keepLevel,
            std::vector<Node>& nodes, std::vector<uint32_t>& srcOf) {
    const Node s = tree.nodes[src];
    const uint64_t m = s.mask();
    const auto k = static_cast<uint32_t>(std::popcount(m));
    srcOf[dst] = src;
    nodes[dst].setMask(m);
    nodes[dst].childBase = 0;
    nodes[dst].reserved = 0;
    if (k == 0)
        return;
    if (level == keepLevel) {
        nodes[dst].reserved = kNodeTruncated;
        return;
    }
    const auto base = static_cast<uint32_t>(nodes.size());
    nodes.resize(nodes.size() + k);
    srcOf.resize(srcOf.size() + k);
    nodes[dst].childBase = base;
    for (uint32_t j = 0; j < k; ++j)
        layout(tree, s.childBase + j, base + j, level - 1, keepLevel, nodes, srcOf);
}

} // namespace

TruncatedTree truncateTree(TreeView tree, const LodData& lod, uint32_t keepLevel) {
    TV_ASSERT(!tree.nodes.empty(), "truncateTree of an empty node array");
    TV_ASSERT(keepLevel >= 1 && keepLevel <= tree.rootLevel,
              "keep level %u outside [1, rootLevel %u]", keepLevel, tree.rootLevel);
    TV_ASSERT(lod.nodes.size() == tree.nodes.size(),
              "truncateTree: %zu LOD entries for a tree of %zu nodes", lod.nodes.size(),
              tree.nodes.size());

    TruncatedTree out;
    out.rootLevel = tree.rootLevel;

    // Pass 1: the kept nodes in compact order and their source indices.
    std::vector<uint32_t> srcOf(1, 0u);
    out.nodes.resize(1);
    layout(tree, 0, 0, tree.rootLevel, keepLevel, out.nodes, srcOf);

    // Pass 2: NodeLods and records, in node order. A node's records are its own cell, then its
    // set groups (lod.hpp: records[recordBase + 1 + rank] for group rank), which are contiguous
    // in the source, so they are copied as one block and recordBase is rebased.
    out.lod.resize(out.nodes.size());
    for (size_t i = 0; i < out.nodes.size(); ++i) {
        const uint32_t src = srcOf[i];
        NodeLod nl = lod.nodes[src];
        const uint32_t count = 1u + static_cast<uint32_t>(std::popcount(nl.groups));
        TV_ASSERT(uint64_t{nl.recordBase} + count <= lod.records.size(),
                  "node %u: records [%u, +%u) outside %zu", src, nl.recordBase, count,
                  lod.records.size());
        const auto first = lod.records.begin() + nl.recordBase;
        nl.recordBase = static_cast<uint32_t>(out.records.size());
        out.records.insert(out.records.end(), first, first + count);
        out.lod[i] = nl;
    }
    if (out.records.empty())
        out.records.push_back(LodRecord{});
    return out;
}

} // namespace tv::voxel
