#pragma once
// M3 voxel rendering: primary visibility by compute traversal of the 64-tree, debug-view
// shading and exact unique-visible-voxel counting (docs/PLAN.md §3.2 steps 3 and §8).
//
// Per frame (addPasses), in this order:
//   "stats_clear"  (only if countUnique) vkCmdFillBuffer(0) on the stats buffer, and on the
//                  hash set only when it was just (re)created or the epoch wrapped
//                  (TransferDst)
//   "primary"      shaders/primary.comp: one ray per pixel -> visibility image
//                  (R32G32B32A32_UINT, transient "visibility", ComputeWrite); with countUnique,
//                  inserts each hit voxel into the hash set and accumulates FrameStats
//                  (per-workgroup reduction in shared memory, one global atomic per workgroup
//                  for hitPixels/totalSteps/maxSteps) (hash set and stats: ComputeWrite)
//   "shade"        shaders/shade.comp: visibility (ComputeRead) -> hdr (ComputeWrite)
//   "stats_copy"   (only if countUnique) copies the stats buffer into this slot's
//                  host-visible readback buffer (stats TransferSrc), followed by a buffer
//                  barrier COPY -> HOST|COPY (the COPY part orders the slot's next copy)
// The hash set and stats buffers are imported into each counted frame's graph with
// initial = final = their last use in a frame (hash set ComputeWrite, stats TransferSrc), so
// a frame's clear is ordered after the previous in-flight frame's use.
// Both shaders use 8x8 workgroups and dispatch ceil(width/8) x ceil(height/8).
//
// Hash set: uint64 slots, capacity = smallest power of two >= 2 * width * height (at least
// 1024), insertion as described at hashSlotValue in gpu_types.hpp. Created on the first
// counted frame (not at all if counting is never enabled); the epoch advances by one per
// counted frame (1..65535, then wraps with a clear). Recreated (old buffer through the DeletionQueue) when the render
// size needs a larger capacity.
#include <cstdint>
#include <vector>

#include "gpu/pipelines.hpp"
#include "gpu/resources.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/graph.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class BindlessHeap;
class DeletionQueue;
class GpuVoxelScene;

// Startup checks (fatal with a clear message): R32G32B32A32_UINT and R16G16B16A16_SFLOAT
// support STORAGE_IMAGE with STORAGE_READ_WITHOUT_FORMAT and STORAGE_WRITE_WITHOUT_FORMAT
// (vkGetPhysicalDeviceFormatProperties2 / VkFormatProperties3).

struct VoxelFrameParams {
    Camera camera;
    VkExtent2D renderExtent{0, 0}; // visibility/hdr size (may differ from the swapchain)
    DebugView view = DebugView::Shaded;
    bool countUnique = false;
    float exposure = 0.8f;
    float time = 0.0f;
    vec3 sunDirection{0.4f, 0.8f, 0.3f}; // normalized by the renderer
};

struct VoxelFrameStats {
    bool valid = false;            // false until a counted frame has completed in this slot
    uint64_t frameNumber = 0;      // the frame these numbers belong to
    uint32_t width = 0, height = 0;
    uint32_t uniqueVoxels = 0;
    uint32_t hitPixels = 0;
    double averageSteps = 0.0;     // totalSteps / (width * height)
    uint32_t maxSteps = 0;
    uint32_t hashOverflow = 0;
};

class VoxelRenderer {
public:
    VoxelRenderer(const Context& context, DeviceAllocator& allocator, BindlessHeap& heap,
                  PipelineManager& pipelines, DeletionQueue& deletions, uint32_t framesInFlight);
    ~VoxelRenderer(); // destroys its buffers immediately (caller has waited for the device)
    VoxelRenderer(const VoxelRenderer&) = delete;
    VoxelRenderer& operator=(const VoxelRenderer&) = delete;

    // Call after waiting for `slot`'s fence and before addPasses: reads the stats the slot's
    // previous frame copied back into lastStats() if it counted; otherwise marks lastStats()
    // invalid (so toggling counting never shows stale numbers).
    void beginFrame(uint32_t slot, uint64_t frameNumber);

    // Declares this frame's passes (see top of file) into `graph`, writing the shaded image
    // into `hdr` (which must be renderExtent-sized, R16G16B16A16_SFLOAT). `scene` must be
    // valid. Writes this slot's FrameUniforms. Returns the visibility image handle (valid
    // until graph.reset) for readback. The FrameUniforms written are also kept for the
    // caller in frameUniforms().
    ImageHandle addPasses(RenderGraph& graph, const GpuVoxelScene& scene, ImageHandle hdr,
                          const VoxelFrameParams& params);

    const VoxelFrameStats& lastStats() const { return m_lastStats; }
    const FrameUniforms& frameUniforms() const { return m_lastUniforms; }

    // Reads the stats of the frame most recently submitted with countUnique (call after
    // waiting for the device, e.g. at the end of a --verify run).
    VoxelFrameStats readStatsNow() const;

private:
    struct Slot {
        Buffer uniforms;       // FrameUniforms, MemoryUsage::Upload
        Buffer statsReadback;  // FrameStats, MemoryUsage::Readback
        bool counted = false;  // this slot's last frame copied stats back
        uint64_t frameNumber = 0;
        uint32_t width = 0, height = 0;
    };
    const Context& m_context;
    DeviceAllocator& m_allocator;
    BindlessHeap& m_heap;
    PipelineManager& m_pipelines;
    DeletionQueue& m_deletions;
    PipelineHandle m_primary = kInvalidPipeline;
    PipelineHandle m_shade = kInvalidPipeline;
    std::vector<Slot> m_slots;
    uint32_t m_slot = 0;
    uint64_t m_frameNumber = 0;
    Buffer m_hashSet;          // GpuOnly, STORAGE | TRANSFER_DST
    Buffer m_stats;            // GpuOnly, STORAGE | TRANSFER_DST | TRANSFER_SRC
    uint64_t m_hashCapacity = 0;
    uint32_t m_hashEpoch = 0;  // epoch of the last counted frame (0 = set needs a clear)
    uint32_t m_lastCountedSlot = ~0u;
    VoxelFrameStats m_lastStats{};
    FrameUniforms m_lastUniforms{};
};

} // namespace tv
