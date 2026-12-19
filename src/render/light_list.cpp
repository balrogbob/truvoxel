#include <algorithm>
#include "render/light_list.hpp"

#include <cstdint>
#include <span>
#include <vector>

#include "core/log.hpp"
#include "core/math.hpp"
#include "render/pt_common.hpp"
#include "voxel/format.hpp"
#include "voxel/tree_view.hpp"

namespace tv {

namespace {

// Pending node of the depth-first walk: the node's index in the node array, its level, and
// the tree-space coordinate of its minimum corner.
struct Frame {
    uint32_t node;
    uint32_t level;
    ivec3 origin;
};

// True if one of the six face neighbours of voxel v is empty or outside the tree.
bool hasExposedFace(voxel::TreeView tree, ivec3 v) {
    static constexpr ivec3 kDirs[6] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                       {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
    for (const ivec3& d : kDirs) {
        const ivec3 n = v + d;
        if (!tree.contains(n) || !tree.isSolid(n))
            return true;
    }
    return false;
}

// Vose's alias method in double precision (see light_list.hpp). Fills prob and alias for
// every column; weights must be non-negative with a positive sum.
void buildAliasTable(const std::vector<double>& weights, std::vector<double>& prob,
                     std::vector<uint32_t>& alias) {
    const size_t n = weights.size();
    double total = 0.0;
    for (double w : weights)
        total += w;

    std::vector<double> scaled(n);
    for (size_t i = 0; i < n; ++i)
        scaled[i] = weights[i] * static_cast<double>(n) / total;

    std::vector<uint32_t> small;
    std::vector<uint32_t> large;
    for (size_t i = 0; i < n; ++i) {
        if (scaled[i] < 1.0)
            small.push_back(static_cast<uint32_t>(i));
        else
            large.push_back(static_cast<uint32_t>(i));
    }

    prob.assign(n, 1.0);
    alias.resize(n);
    for (size_t i = 0; i < n; ++i)
        alias[i] = static_cast<uint32_t>(i);

    while (!small.empty() && !large.empty()) {
        const uint32_t s = small.back();
        small.pop_back();
        const uint32_t g = large.back();
        large.pop_back();
        prob[s] = scaled[s];
        alias[s] = g;
        scaled[g] -= 1.0 - scaled[s];
        if (scaled[g] < 1.0)
            small.push_back(g);
        else
            large.push_back(g);
    }
    // Leftovers (rounding): prob 1, alias to self (already set by the defaults above).
}

} // namespace

LightList buildLightList(voxel::TreeView tree,
                         std::span<const GpuMaterial, kMaxMaterials> materials) {
    LightList out;
    std::vector<double> weights;
    std::vector<GpuLight> found;

    // Depth-first walk with an explicit stack. Children are pushed in reverse bit order so
    // they pop in bit order, which gives the pre-order of VoxelTree::compact.
    const std::span<const voxel::Node> nodes = tree.nodes;
    const std::span<const voxel::VoxelAttr> attrs = tree.attrs;
    std::vector<Frame> stack;
    stack.push_back(Frame{0, tree.rootLevel, ivec3{0, 0, 0}});

    while (!stack.empty()) {
        const Frame f = stack.back();
        stack.pop_back();
        const voxel::Node& n = nodes[f.node];
        const uint64_t mask = n.mask();

        if (f.level == 1) {
            // Children are voxels: emit emissive ones in bit order.
            for (uint32_t i = 0; i < 64; ++i) {
                if (((mask >> i) & 1u) == 0)
                    continue;
                const voxel::VoxelAttr attr = attrs[n.childBase + voxel::rankBelow(mask, i)];
                // Ids beyond the table read its last entry, as the surface lookup does.
                const uint32_t m = std::min<uint32_t>(attr.material, kMaxMaterials - 1);
                const float lum = pt::luminance(materials[m].emission);
                if (!(lum > 0.0f))
                    continue;
                const ivec3 v = f.origin + voxel::childCoord(i);
                // Buried emitters can never be seen: leave them out (see light_list.hpp).
                if (!hasExposedFace(tree, v))
                    continue;
                TV_ASSERT(v.x >= 0 && v.y >= 0 && v.z >= 0 && v.x < 65536 && v.y < 65536 &&
                              v.z < 65536,
                          "light voxel outside the 16-bit coordinate range");
                GpuLight light{};
                light.voxelXY = static_cast<uint32_t>(v.x) | (static_cast<uint32_t>(v.y) << 16);
                light.voxelZMat =
                    static_cast<uint32_t>(v.z) | (m << 16);
                found.push_back(light);
                weights.push_back(static_cast<double>(lum));
            }
            continue;
        }

        // A truncated node (M12) stores no children: nothing below it is a light (it is
        // treated as empty; light_list.hpp).
        if (voxel::isTruncated(n))
            continue;

        // Interior node: push the non-empty children in reverse bit order.
        const int32_t childSize = voxel::levelSize(f.level - 1);
        for (int i = 63; i >= 0; --i) {
            if (((mask >> i) & 1u) == 0)
                continue;
            const uint32_t idx = static_cast<uint32_t>(i);
            const ivec3 c = voxel::childCoord(idx);
            const ivec3 origin{f.origin.x + c.x * childSize, f.origin.y + c.y * childSize,
                               f.origin.z + c.z * childSize};
            stack.push_back(Frame{n.childBase + voxel::rankBelow(mask, idx), f.level - 1, origin});
        }
    }

    if (found.empty())
        return out;

    double sum = 0.0;
    for (double w : weights)
        sum += w;

    std::vector<double> prob;
    std::vector<uint32_t> alias;
    buildAliasTable(weights, prob, alias);

    for (size_t i = 0; i < found.size(); ++i) {
        found[i].aliasProb = static_cast<float>(prob[i]);
        found[i].aliasIndex = alias[i];
    }
    out.lights = std::move(found);
    out.totalPower = static_cast<float>(sum);
    return out;
}

} // namespace tv
