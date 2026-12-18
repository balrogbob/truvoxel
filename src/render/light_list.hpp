#pragma once
// Emissive-voxel light list for next-event estimation (docs/PLAN.md §4.4; one global list
// until sectors arrive in M8). Part of tv_scene. Pure C++, no Vulkan.
#include <cstdint>
#include <span>
#include <vector>

#include "render/gpu_types.hpp"

namespace tv::voxel {
class VoxelTree;
}

namespace tv {

struct LightList {
    std::vector<GpuLight> lights; // uploaded as is (GpuVoxelScene)
    float totalPower = 0.0f;      // sum of luminance(emission) over the entries
};

// Every solid voxel whose material has luminance(emission) > 0 (pt::luminance) and that has
// at least one exposed face (one of its six neighbours is empty or outside the tree) becomes
// one entry (buried emitters can never be seen, so leaving them out is unbiased and saves NEE
// samples and memory), in depth-first tree order (children in bit order, like VoxelTree::compact), with
// weight luminance(emission). The alias table is built with Vose's method in double
// precision, deterministically: weights scaled to mean 1 (w_i * count / total); columns with
// scaled weight < 1 go to a "small" stack and the rest to a "large" stack, both filled in
// index order; repeatedly pop one small s and one large g: prob[s] = scaled[s],
// alias[s] = g, scaled[g] -= 1 - scaled[s], push g back to small if it fell below 1, else to
// large; leftovers get prob 1 and alias = their own index. totalPower is the float of the
// double sum. A tree with no emissive voxels gives an empty list and totalPower 0.
// Coordinates must be < 65536 (asserted; true for rootLevel <= 8).
LightList buildLightList(const voxel::VoxelTree& tree,
                         std::span<const GpuMaterial, kMaxMaterials> materials);

} // namespace tv
