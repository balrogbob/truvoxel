#pragma once
// CPU reference path tracer: the estimator documented in render/pt_common.hpp, evaluated
// with voxel::raycast, for checking the GPU path tracer (M4 acceptance: the converged image
// matches a CPU reference within tolerance). Part of tv_scene. Pure C++, no Vulkan.
#include <cstdint>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "voxel/lod.hpp"
#include "voxel/object.hpp"
#include "voxel/water_surface.hpp"
#include "voxel/tree_view.hpp"

namespace tv {

struct LightList;

// Per-pixel estimate of an accumulated image (GPU accumulation or CPU reference).
struct PtImage {
    uint32_t width = 0, height = 0;
    uint32_t samples = 0;            // samples per pixel (same for every pixel)
    std::vector<vec3> mean;          // width * height, row-major: sum / samples
    std::vector<float> lumSecondMoment; // sum of luminance(sample)^2 / samples
};

// One sample of pixel (px, py) with sample index `sampleIndex`, using frame.seed. Follows
// pt_common.hpp exactly; the first hit is voxel::raycast(tree, cameraRay(frame, px, py), +inf).
// Non-finite or negative samples are returned as 0.
// Every trace uses the LodView {lod->nodes, frame.cameraPosition, frame.lodScale,
// lod->records} (M7; disabled when lod is null or empty or frame.lodScale is 0, which is
// bit-identical to M4). Hit surfaces come from pt::surfaceOf(materials, lod records, ...).
// M8: every trace is a scene trace over `objects` (voxel::raycastScene / occludedScene; the
// object rules of pt_common.hpp). Empty objects: bit-identical to M7.
// M10: water (pt_common.hpp, "Water"): scene traces include `water`; null or empty: as M9.
vec3 tracePathSample(voxel::TreeView tree,
                     std::span<const GpuMaterial, kMaxMaterials> materials,
                     const LightList& lights, const FrameUniforms& frame, uint32_t px,
                     uint32_t py, uint32_t sampleIndex,
                     const voxel::LodData* lod = nullptr,
                     std::span<const voxel::ObjectSlot> objects = {},
                     const voxel::WaterSurface* water = nullptr);

// Renders frame.width x frame.height with `samples` samples per pixel (sample indices
// 0..samples-1, frame.seed as given; pass a seed different from the GPU's 0 to get an
// independent estimate). Rows are split over `threads` std::threads (0 =
// std::thread::hardware_concurrency(), at least 1); the result does not depend on the thread
// count. Sums are accumulated in double per pixel.
PtImage renderReference(voxel::TreeView tree,
                        std::span<const GpuMaterial, kMaxMaterials> materials,
                        const LightList& lights, const FrameUniforms& frame, uint32_t samples,
                        uint32_t threads = 0, const voxel::LodData* lod = nullptr,
                        std::span<const voxel::ObjectSlot> objects = {},
                        const voxel::WaterSurface* water = nullptr);

} // namespace tv
