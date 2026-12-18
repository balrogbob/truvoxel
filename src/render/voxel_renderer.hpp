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
//                  With the path traced or history view it also copies each texel into the
//                  persistent visibility buffer of this frame (PrimaryPush::visibilityCopy).
//   "shade"        (views other than PathTraced) shaders/shade.comp: visibility (ComputeRead)
//                  -> hdr (ComputeWrite). The History view is drawn by shade.comp from this
//                  frame's history buffer, which pathtrace has written (see below).
//   "pathtrace"    (views PathTraced and History) shaders/pathtrace.comp: visibility,
//                  previous visibility buffer, previous history buffer (ComputeRead) -> this
//                  frame's history buffer and the "pt_raw" image (ComputeWrite)
//   "denoise_prep", "atrous" x denoiseIterations (ping-pong between two transient RGBA32F
//                  images), "remodulate" -> "pt_denoised" (RGBA16F)   (view PathTraced with
//                  denoise on; render/denoise.hpp)
//   "taa"          (view PathTraced with taa on) colour (pt_denoised or pt_raw) + TAA history
//                  buffers -> hdr. Without TAA the last colour pass writes hdr directly.
//   "stats_copy"   (only if countUnique) copies the stats buffer into this slot's
//                  host-visible readback buffer (stats TransferSrc), followed by a buffer
//                  barrier COPY -> HOST|COPY (the COPY part orders the slot's next copy)
// The hash set and stats buffers are imported into each counted frame's graph with
// initial = final = their last use in a frame (hash set ComputeWrite, stats TransferSrc), so
// a frame's clear is ordered after the previous in-flight frame's use.
// All shaders use 8x8 workgroups and dispatch ceil(width/8) x ceil(height/8).
//
// Path-tracing history (M5): persistent GpuOnly buffers, each a pair used ping-pong (this
// frame writes [cur], reads [1 - cur]): GpuHistory per pixel, VisibilityTexel per pixel, and
// (TAA) uvec2 per pixel. All are (re)created together at the render size, imported with
// initial = final = ComputeWrite (the read side as ComputeRead in the passes that read it).
// Each slot's uniform buffer holds two FrameUniforms: this frame's and, right after it, a
// copy of the previous path-traced frame's (prevFrame address = uniforms + 192), so no frame
// reads another slot's buffer.
//   kPtResetHistory: the buffers were just created, the previous frame was not path traced
//     (any other view, History counting as path traced), or anything other than the camera
//     changed: scene generation, sun and sky fields, maxBounces, seed, historyCap. TAA's
//     kTaaHavePrev is cleared at the same moments.
//   kPtSameCamera: cameraPosition/Right/Up/Forward, tanHalfFovY, aspect, width, height equal
//     the previous frame's (jitter may differ).
//   A camera change alone is never a reset: history follows the surfaces (reprojection.hpp).
//   kPtTraceSample: unless maxSamples > 0 and the camera has been still (kPtSameCamera) for
//     maxSamples traced frames since the last reset or camera change.
//   sampleIndex = frames traced since the last reset. frameUniforms().seed is
//   PathTraceSettings::seed. Jitter: haltonJitter(frameNumber) when taa is on, else 0.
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
class Uploader;
struct PtImage;

// Startup checks (fatal with a clear message): R32G32B32A32_UINT and R16G16B16A16_SFLOAT
// support STORAGE_IMAGE with STORAGE_READ_WITHOUT_FORMAT and STORAGE_WRITE_WITHOUT_FORMAT
// (vkGetPhysicalDeviceFormatProperties2 / VkFormatProperties3).

// Path-tracer lighting and accumulation settings (defaults are the M4 demo look).
struct PathTraceSettings {
    uint32_t maxBounces = 2;                  // 0..8
    uint32_t maxSamples = 0;                  // stop accumulating at this many spp (0 = never)
    vec3 sunIrradiance{3.0f, 2.85f, 2.6f};    // irradiance on a surface facing the sun
    float sunAngularRadius = 0.01f;           // radians, clamped to 0.002..0.2
                                              // sunCosAngle = float(cos(radius)); sunRadiance =
                                              // sunIrradiance / (2 pi (1 - double(sunCosAngle)))
                                              // so the cone the shader samples (whose pdf uses
                                              // the float cosine) delivers exactly the irradiance
    vec3 skyZenith{0.12f, 0.26f, 0.60f};
    vec3 skyHorizon{0.45f, 0.55f, 0.75f};
    vec3 skyGround{0.08f, 0.07f, 0.06f};
    uint32_t seed = 0;
    uint32_t historyCap = 512;                // 1..65535 effective samples per pixel
    bool denoise = true;                      // SVGF passes (render/denoise.hpp)
    bool taa = true;                          // TAA pass and sub-pixel jitter
};

struct VoxelFrameParams {
    Camera camera;
    VkExtent2D renderExtent{0, 0}; // visibility/hdr size (may differ from the swapchain)
    DebugView view = DebugView::Shaded;
    bool countUnique = false;
    float exposure = 0.8f;
    float time = 0.0f;
    vec3 sunDirection{0.4f, 0.8f, 0.3f}; // normalized by the renderer
    PathTraceSettings pathTrace;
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

    // Frames traced since the last history reset, as of the most recent addPasses (0 if that
    // frame was not path traced). With a still camera every pixel then has n = this (capped at
    // historyCap).
    uint32_t accumulatedSamples() const { return m_lastPathTraced ? m_accumSamples : 0; }
    // FrameUniforms of the path-traced frame before the most recent one (valid when that frame
    // had kPtHavePrev).
    const FrameUniforms& prevFrameUniforms() const { return m_prevUniforms; }
    // Downloads this frame's history (call after waiting for the device; the last frame must
    // have been path traced): out.mean = mean, out.lumSecondMoment = lum2, out.samples =
    // floor of the smallest n over all pixels; counts (if given) receives every pixel's n.
    void readHistoryNow(Uploader& uploader, PtImage& out, std::vector<float>* counts = nullptr) const;
    // Downloads the TAA history written by the last frame (call after waiting for the
    // device; the last frame must have been path traced with taa on), unpacked from half to
    // float (r, g, b, a), width * height texels, row-major. Returns false (out empty) if none was written.
    bool readTaaHistoryNow(Uploader& uploader, std::vector<float>& out) const; // 4 floats per texel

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
    PipelineHandle m_pathTrace = kInvalidPipeline;
    PipelineHandle m_denoisePrep = kInvalidPipeline;
    PipelineHandle m_atrous = kInvalidPipeline;
    PipelineHandle m_remodulate = kInvalidPipeline;
    PipelineHandle m_taa = kInvalidPipeline;
    Buffer m_history[2];           // GpuHistory per pixel, GpuOnly, STORAGE | TRANSFER_SRC
    Buffer m_visHistory[2];        // VisibilityTexel per pixel
    Buffer m_taaHistory[2];        // uvec2 per pixel
    uint32_t m_cur = 0;            // index written by the most recent path traced frame
    uint32_t m_accumWidth = 0, m_accumHeight = 0;
    uint32_t m_accumSamples = 0;   // frames traced since the last history reset
    uint32_t m_stillSamples = 0;   // frames traced since the last reset or camera change
    bool m_lastPathTraced = false;
    bool m_taaValid = false;
    FrameUniforms m_accumKey{};    // uniforms of the last path traced frame (reset detection)
    FrameUniforms m_prevUniforms{};
    uint64_t m_accumGeneration = 0;
    PathTraceSettings m_lastSettings{};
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
