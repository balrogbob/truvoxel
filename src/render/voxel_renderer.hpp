#pragma once
// M3 voxel rendering: primary visibility by compute traversal of the 64-tree, debug-view
// shading and exact unique-visible-voxel counting (docs/PLAN.md §3.2 steps 3 and §8).
//
// Per frame (addPasses), in this order:
//   "stats_clear"  (only if countUnique) vkCmdFillBuffer(0) on the stats buffer, and on the
//                  hash set only when it was just (re)created or the epoch wrapped
//                  (TransferDst)
//   "hw_build"     (Hardware backend only, first pass) HwScene::buildFrame records the pending
//                  BLAS builds and this slot's TLAS build (barriers around them, see
//                  render/hw_scene.hpp), then writes FrameUniforms::hwTlas / hwPrims into the
//                  slot's uniform buffer. The hardware variant pipelines (variant "hw") replace
//                  primary, shade, pathtrace and cache_refresh; hwCullMask (set in addPasses)
//                  selects the traced scene. Nothing else is recorded for it.
//   "beam"         (M14b, compute backend with BeamMode On or Check) shaders/beam.comp: one
//                  invocation per 8x8 tile writes the tile's beam start (float, a persistent buffer
//                  "voxel_beam_tiles", ComputeWrite) read by primary (PrimaryPush::beam): no solid
//                  world cell is met before it by any ray of the tile, so each ray's world walk
//                  starts there (see docs/PLAN.md "Beam pre-pass (M14b)"). Objects and water are
//                  traced from t = 0. The hardware backend does not use it. BeamMode::Check also
//                  records "primary_ref" (the same pass without the beam into the texel buffer
//                  "voxel_beam_ref", before the beam passes) and, after "primary", "beam_compare"
//                  (counts the pixels whose texel differs, steps excluded, in
//                  FrameStats::beamMismatch); beginFrame accumulates them, the destructor logs
//                  (FrameStats::beamOverflow: tiles whose beam walk overflowed its stack, see beam.comp)
//                  "beam-check: ... PASSED|FAILED". Check forces counting on.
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
//   Light cache (M6, views PathTraced, History and Cache with lightCache on;
//   render/light_cache.hpp has the order and what each pass does): "cache_rebuild_clear",
//   "cache_rebuild", "cache_rebuild_finish" (eviction frames only) and "cache_begin" before
//   "pathtrace"; "cache_args", "cache_refresh" (x3), "cache_commit" (x3) after it, before the
//   denoiser; "cache_copy" (counters -> the slot's readback buffer) last. The Cache view runs
//   the cache passes too and is drawn by shade.comp after them (pathtrace still runs for it,
//   like History).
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
// copy of the previous path-traced frame's (prevFrame address = uniforms + 320), so no frame
// reads another slot's buffer.
//   kPtResetHistory: the buffers were just created, the previous frame was not path traced
//     (any other view, History counting as path traced), or anything other than the camera
//     changed: scene generation, sun and sky fields, maxBounces, seed, historyCap, LOD
//     (lodNodes != 0, or lodScale while lodNodes != 0; M7). TAA's
//     kTaaHavePrev is cleared at the same moments.
//   kPtSameCamera: cameraPosition/Right/Up/Forward, tanHalfFovY, aspect, width, height equal
//     the previous frame's (jitter may differ).
//   A camera change alone is never a reset: history follows the surfaces (reprojection.hpp).
//   kPtEdited (M8): set on the first path-traced frame after sceneEdited() (an incremental
//     world update, not a reset): every pixel's gathered history n is capped to
//     kEditHistoryCap before this frame's sample is added, so light that an edit changed
//     away from the edit (a new shadow, a hole letting light in) shows within a few frames
//     while surfaces keep their accumulated image. The light cache is not reset (its
//     refresh drops entries whose cell is gone, and change detection cuts the rest).
//   kPtObjectsMoved (M8): set when any active slot moved (ObjectSlot::moved), a slot's
//     active state or shape changed, or an active slot's matrices differ from the previous
//     frame's (a teleport) since the previous path-traced frame: gathered history
//     n is capped to kObjectHistoryCap (the moving object's shadows and bounce light on the
//     world update within that many frames). Like kPtEdited it restarts the maxSamples
//     count (m_stillSamples = 0); it is not a reset.
//   Objects (M8): each slot owns an Upload buffer "objects" (GpuInstance[kMaxObjectSlots],
//     then voxel::BvhNode[2 * kMaxObjectSlots], then uint32_t[kMaxObjectSlots] leaf slots;
//     created with the slot) written by addPasses from makeSlots(params.objects) and
//     buildInstanceBvh: FrameUniforms::instances / bvhNodes / bvhLeafSlots point into it,
//     instanceCount = slots used, bvhNodeCount = bvh.nodes.size(). The object
//     fields of the previous frame's copy (prevFrame) are never read: reprojection uses the
//     current instance records' prev matrices.
//   kPtTraceSample: unless maxSamples > 0 and the camera has been still (kPtSameCamera) for
//     maxSamples traced frames since the last reset or camera change.
//   sampleIndex = frames traced since the last reset. frameUniforms().seed is
//   PathTraceSettings::seed. Jitter: haltonJitter(frameNumber) when taa is on, else 0;
//   kPtJitter is set exactly when taa is on.
//
// Light cache buffers (GpuOnly, created on the first frame that uses the cache, recreated when
// cacheEntries changes): two tables of GpuCacheEntry[cacheEntries] (the current one and the
// rebuild target; STORAGE | TRANSFER_DST), two live lists uint32_t[cacheEntries], the
// counters (GpuCacheCounters; STORAGE | TRANSFER_DST | TRANSFER_SRC | INDIRECT_BUFFER), the
// visible list uint32_t[w*h], two carry lists uint32_t[4*w*h] (ping-pong, see
// light_cache.hpp) and the results GpuCacheResult[5*w*h + backgroundMax] (the last
// two recreated with the render size; that alone is not a reset). All are imported into each
// cache frame's graph with initial = final = ComputeWrite (counters: their last use), so
// frames in flight are ordered by the graph like the M5 history.
// GpuCacheParams (96 bytes) of the frame is written at offset 640 of the slot's uniform
// buffer (budget = cacheBudget, showFootprint = cacheShowFootprint); GpuCacheRebuild after
// it (736); the uniform buffer is 768 bytes. The cache's reset key includes the LOD fields
// like the history's (a bias change alters the scene the entries describe). Counters: 96 bytes, indirect
// arguments at 16 (visible), 28 (background), 60 (carry).
// backgroundMax = cacheBackground if non-zero, else max(256, w*h/16) (idle entries only).
// Cache resets and eviction: render/light_cache.hpp. The cache view needs the cache on (it
// shows magenta for every hit pixel otherwise).
//
// Device limits: a table larger than maxMemoryAllocationSize or maxBufferSize (Vulkan 1.3
// properties) is clamped to the largest power of two that fits, with a warning; likewise the
// results buffer limits the render size the cache supports (cache off beyond it, warned).
// A reset also clears any pending rebuild bookkeeping (maxAge adaptation restarts).
//
// Hash set: uint64 slots, capacity = smallest power of two >= 2 * width * height (at least
// 1024), insertion as described at hashSlotValue in gpu_types.hpp. Created on the first
// counted frame (not at all if counting is never enabled); the epoch advances by one per
// counted frame (1..65535, then wraps with a clear). Recreated (old buffer through the DeletionQueue) when the render
// size needs a larger capacity.
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "gpu/pipelines.hpp"
#include "gpu/resources.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/graph.hpp"
#include "render/hw_scene.hpp"
#include "voxel/object.hpp"
#include "voxel/water_surface.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class BindlessHeap;
class DeletionQueue;
class GpuVoxelScene;
class GpuObjectPool;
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
    // Light cache (M6, render/light_cache.hpp).
    bool lightCache = true;
    uint32_t cacheCap = 512;                  // 16..65535 effective samples per entry
    uint32_t cacheSamples = 1;                // refresh samples per entry per frame, 1..16
    bool cacheDetect = true;                  // change detection
    uint32_t cacheEntries = 1u << 21;         // table capacity, power of two, 2^16..2^26
    uint32_t cacheBackground = 0;             // background refreshes per frame (0 = auto)
    float cacheBudget = 0.5f;                 // refresh paths per pixel, 0..4 (0 = samples only)
    float cacheShowFootprint = 2.0f;          // show faces up to this many pixels wide, 0..1e6
                                              // (0: gather every pixel; neither resets)
};

// Level of detail (M7, voxel/lod.hpp). FrameUniforms::lodScale = enabled ?
// voxel::lodScale(bias, tanHalfFovY, renderExtent.height) : 0; lodNodes = enabled ?
// scene.lod() : 0; lodRecords likewise (M12: both also when `truncated`, M13c also when the
// detail floor is on); lodMinCell = the detail floor (LodSettings::minCell) when the LOD data is
// bound, else 0. Applies to every view (the debug views show the simplified scene too).
struct LodSettings {
    bool enabled = true;
    float bias = 1.0f;   // cell width on screen, in pixels, at which a cell becomes a leaf
                         // (0.25..8)
    // M12: the scene has truncated nodes (World::hasTruncation()). Then the LOD nodes and
    // records are bound (FrameUniforms::lodNodes/lodRecords != 0) even when !enabled (lodScale stays 0: no distance
    // leaves, but truncated nodes stop at their groups, lod.hpp "Truncation"), and the
    // hardware backend traces the coarse cell boxes whenever lodNodes != 0.
    bool truncated = false;
    // M13c detail floor (voxel/lod.hpp LodView::minCell): every cell of at most minCell voxels
    // is a leaf whatever the distance. A power of two in 2..128; <= 1: none. Nonzero binds the
    // LOD nodes and records even when !enabled (FrameUniforms::lodMinCell).
    int32_t minCell = 0;
};

// Ray tracing backend of a frame (M11). Hardware: the "hw" shader variants trace the world and
// the objects with ray queries on HwScene's TLAS (FrameUniforms::hwCullMask != 0); water,
// shading and everything else are shared. Hardware falls back to Compute (one warning) when
// hardwareRtAvailable() is false.
enum class TraceBackend : uint8_t { Compute, Hardware };

struct VoxelFrameParams {
    Camera camera;
    TraceBackend backend = TraceBackend::Compute;
    // Moving voxel objects (M8, voxel/object.hpp): slot s = objects[s] (persistent slots; at
    // most kMaxObjectSlots are used, the rest ignored with a one-time warning). Every shape
    // must be resident in objectPool (GpuObjectPool::sync before addPasses); a slot whose
    // shape is not resident is drawn as inactive. Empty (or objectPool null): no objects.
    std::span<const voxel::SceneObject> objects;
    const GpuObjectPool* objectPool = nullptr;
    // Water (M10, voxel/water_surface.hpp): uploaded by addPasses into the frame slot's water
    // buffer (grown as needed) and described by FrameUniforms::water*; null or empty: no water.
    // waterMoved: the surface changed since the last frame (path-traced history is capped as
    // for moving objects, kPtObjectsMoved).
    const voxel::WaterSurface* water = nullptr;
    bool waterMoved = false;
    VkExtent2D renderExtent{0, 0}; // visibility/hdr size (may differ from the swapchain)
    DebugView view = DebugView::Shaded;
    bool countUnique = false;
    float exposure = 0.8f;
    float time = 0.0f;
    vec3 sunDirection{0.4f, 0.8f, 0.3f}; // normalized by the renderer
    PathTraceSettings pathTrace;
    LodSettings lod;
};

// Light cache counters of the most recent frame whose readback completed (frames-in-flight
// lag), for the overlay and the checks.
struct LightCacheStats {
    bool valid = false;
    uint64_t frameNumber = 0;
    uint32_t capacity = 0;
    uint32_t liveCount = 0;
    uint32_t visibleCount = 0;
    uint32_t insertFailed = 0;
    uint32_t resets = 0;
    uint32_t visibleDropped = 0;
    uint32_t carryDropped = 0;
    uint32_t samplesPerEntry = 0; // refresh samples per visible / carry entry
    uint32_t rebuilds = 0;       // total since the cache was created
    uint32_t maxAge = 0;         // current eviction age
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
    uint32_t beamOverflow = 0;     // M14b: beam tiles whose walk overflowed its stack (start 0)
};

// M14b beam pre-pass mode (process-wide, set from --beam before the first frame).
//   Off    no pre-pass: every world walk starts at t = 0.
//   On     the pre-pass runs on the compute backend.
//   Check  On, plus the no-beam reference pass and the comparison (see the top of the file).
enum class BeamMode : uint8_t { Off, On, Check };
void setBeamMode(BeamMode mode);
BeamMode beamMode();
const char* beamModeName(BeamMode mode);
bool parseBeamMode(const char* name, BeamMode& out); // "on", "off", "check"

// M14c ReSTIR DI mode for emissive voxels (process-wide, set from --restir before the first frame;
// docs/PLAN.md §4.4, src/render/pt_common.hpp "ReSTIR DI (M14c)"). Off (the default): the estimator
// of M4-M13, bit-identical, no ReSTIR pass or pipeline exists. Ris: M initial candidates per pixel
// (unbiased; the CPU reference has this mode). Temporal: plus reuse of the previous frame's reservoir.
// Full: plus spatial reuse. The candidate count M (1..64, default 16) is --restir-m.
void setRestirMode(RestirMode mode);
RestirMode restirMode();
const char* restirModeName(RestirMode mode);
bool parseRestirMode(const char* name, RestirMode& out); // "off", "ris", "temporal", "full"
void setRestirCandidates(uint32_t candidates);
uint32_t restirCandidates();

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
    // The scene buffers were updated in place (GpuVoxelScene::recordUpdate) since the last
    // addPasses: the next path-traced frame sets kPtEdited (see top of file).
    void sceneEdited();
    // M14b --beam check: consumes the beam checks of every slot (their stats are read back here) and
    // returns true if any counted frame had a pixel whose beam texel differs from the reference. Call it
    // after the device is idle (context.waitIdle()) once the last frame has been rendered.
    bool beamCheckFailed();
    // M11 hardware ray tracing. Available iff the Context has ray tracing enabled and the hw
    // pipelines built. The caller reports scene changes so HwScene stays in step (whatever the
    // backend of the frame, so switching backends needs no rebuild):
    //   after GpuVoxelScene::upload (full): hwSceneUploaded(tree view of the uploaded data);
    //   after a World::commit with non-empty chunksChanged: hwChunksChanged(world view, ...).
    // No-ops when unavailable.
    bool hardwareRtAvailable() const;
    void hwSceneUploaded(voxel::TreeView tree, uint32_t rootLevel);
    void hwChunksChanged(voxel::TreeView tree, uint32_t rootLevel, std::span<const ivec3> chunks);
    // Stats of the hardware scene (zeros when unavailable); backend of the last addPasses.
    HwSceneStats hwStats() const;
    // HwScene::setCompactMinKiB (no-op without ray tracing).
    void setHwCompactMinKiB(uint32_t kib);
    TraceBackend lastBackend() const { return m_lastBackend; }

    // Declares this frame's passes (see top of file) into `graph`, writing the shaded image
    // into `hdr` (which must be renderExtent-sized, R16G16B16A16_SFLOAT). `scene` must be
    // valid. Writes this slot's FrameUniforms. Returns the visibility image handle (valid
    // until graph.reset) for readback. The FrameUniforms written are also kept for the
    // caller in frameUniforms().
    ImageHandle addPasses(RenderGraph& graph, const GpuVoxelScene& scene, ImageHandle hdr,
                          const VoxelFrameParams& params);

    const VoxelFrameStats& lastStats() const { return m_lastStats; }
    const LightCacheStats& cacheStats() const { return m_cacheStats; }
    // Reads the counters of the most recently submitted cache frame (call after waiting for
    // the device).
    LightCacheStats readCacheStatsNow() const;
    const FrameUniforms& frameUniforms() const { return m_lastUniforms; }
    // Object slots and instance records of the most recent addPasses (for the checks: the
    // CPU reference must use exactly these).
    const std::vector<voxel::ObjectSlot>& lastObjectSlots() const { return m_lastSlots; }
    const std::vector<GpuInstance>& lastInstances() const { return m_lastInstances; }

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
        Buffer uniforms;       // FrameUniforms x2 + GpuCacheParams + GpuCacheRebuild, Upload
        Buffer statsReadback;  // FrameStats, MemoryUsage::Readback
        Buffer cacheReadback;  // GpuCacheCounters, MemoryUsage::Readback (M6)
        Buffer cacheSource;    // GpuCacheParams of the rebuild source table, Upload (M6)
        Buffer objects;        // GpuInstance[] + BvhNode[] + leaf slots, Upload (M8)
        Buffer water;          // uint32_t[waterWidth * waterDepth] cells, Upload (M10); grown on demand
        uint64_t waterBytes = 0; // capacity of `water` in bytes (0 = not created)
        bool counted = false;  // this slot's last frame copied stats back
        bool beamChecked = false; // that frame ran the beam check (stats.beamMismatch not yet consumed)
        bool cacheCounted = false; // this slot's last frame ran the cache passes (M6)
        uint64_t frameNumber = 0;
        uint64_t cacheFrame = 0;   // frame number of the last cache frame in this slot
        uint32_t width = 0, height = 0;
    };
    const Context& m_context;
    DeviceAllocator& m_allocator;
    BindlessHeap& m_heap;
    PipelineManager& m_pipelines;
    DeletionQueue& m_deletions;
    PipelineHandle m_primary = kInvalidPipeline;
    PipelineHandle m_beam = kInvalidPipeline;            // M14b
    PipelineHandle m_beamCompare = kInvalidPipeline;
    PipelineHandle m_shade = kInvalidPipeline;
    PipelineHandle m_pathTrace = kInvalidPipeline;
    PipelineHandle m_denoisePrep = kInvalidPipeline;
    PipelineHandle m_atrous = kInvalidPipeline;
    PipelineHandle m_remodulate = kInvalidPipeline;
    PipelineHandle m_taa = kInvalidPipeline;
    PipelineHandle m_cacheBegin = kInvalidPipeline;      // M6 light cache passes
    PipelineHandle m_cacheArgs = kInvalidPipeline;
    PipelineHandle m_cacheRefresh = kInvalidPipeline;
    PipelineHandle m_cacheCommit = kInvalidPipeline;
    PipelineHandle m_cacheRebuild = kInvalidPipeline;
    PipelineHandle m_cacheRebuildFinish = kInvalidPipeline;
    // M11 hardware variants (variant "hw"); created with m_hwScene, kInvalidPipeline otherwise.
    PipelineHandle m_primaryHw = kInvalidPipeline;
    PipelineHandle m_shadeHw = kInvalidPipeline;
    PipelineHandle m_pathTraceHw = kInvalidPipeline;
    PipelineHandle m_cacheRefreshHw = kInvalidPipeline;
    // M14c ReSTIR (created on first use, so a renderer with --restir off never builds them).
    PipelineHandle m_restir = kInvalidPipeline;
    PipelineHandle m_restirHw = kInvalidPipeline;
    Buffer m_restirRes[3];         // GpuReservoir per pixel: the previous final, and two work buffers (ris: one)
    Buffer m_restirDirect;         // vec4 per pixel: the resolve stage's output
    uint64_t m_restirPixels = 0;
    uint32_t m_restirBuffers = 0;  // reservoir buffers allocated: 1 for ris, 3 for temporal and full
    uint32_t m_restirFinal = 0;    // index of the last frame's final reservoirs
    bool m_restirPrevValid = false; // they are reusable (see addPasses)
    uint64_t m_restirLightsGen = 0;
    RestirMode m_restirLastMode = RestirMode::Off;
    uint32_t m_restirLastCandidates = 0;
    std::unique_ptr<HwScene> m_hwScene; // null when the Context has no ray tracing
    bool m_warnedHwUnavailable = false;
    bool m_warnedHwDecompose = false; // the scene's tree cannot be decomposed (rootLevel < 2)
    Buffer m_history[2];           // GpuHistory per pixel, GpuOnly, STORAGE | TRANSFER_SRC
    Buffer m_visHistory[2];        // VisibilityTexel per pixel
    Buffer m_taaHistory[2];        // uvec2 per pixel
    uint32_t m_cur = 0;            // index written by the most recent path traced frame
    uint32_t m_accumWidth = 0, m_accumHeight = 0;
    uint32_t m_accumSamples = 0;   // frames traced since the last history reset
    uint32_t m_stillSamples = 0;   // frames traced since the last reset or camera change
    bool m_sceneEdited = false;    // sceneEdited() since the last path-traced frame (kPtEdited)
    bool m_lastPathTraced = false;
    TraceBackend m_lastBackend = TraceBackend::Compute;
    bool m_taaValid = false;
    FrameUniforms m_accumKey{};    // uniforms of the last path traced frame (reset detection)
    FrameUniforms m_prevUniforms{};
    uint64_t m_accumGeneration = 0;
    PathTraceSettings m_lastSettings{};
    std::vector<Slot> m_slots;
    uint32_t m_slot = 0;
    uint64_t m_frameNumber = 0;
    Buffer m_beamTiles;        // float[tilesX * tilesY], GpuOnly STORAGE (M14b); grown, never shrunk
    Buffer m_beamRef;          // VisibilityTexel[w * h], GpuOnly STORAGE (beam check); grown
    uint64_t m_beamTileCount = 0;
    uint64_t m_beamRefTexels = 0;
    // Beam check accumulation (BeamMode::Check).
    uint64_t m_beamCheckFrames = 0;
    uint64_t m_beamCheckPixels = 0;
    uint64_t m_beamCheckMismatch = 0;
    uint64_t m_beamCheckOverflow = 0; // beam tiles that overflowed the walk's stack (counted frames)
    void consumeBeamCheck(Slot& slot);
    Buffer m_hashSet;          // GpuOnly, STORAGE | TRANSFER_DST
    Buffer m_stats;            // GpuOnly, STORAGE | TRANSFER_DST | TRANSFER_SRC
    uint64_t m_hashCapacity = 0;
    uint32_t m_hashEpoch = 0;  // epoch of the last counted frame (0 = set needs a clear)
    uint32_t m_lastCountedSlot = ~0u;
    VoxelFrameStats m_lastStats{};
    LightCacheStats m_cacheStats{};
    // Light cache (M6): see the top of the file.
    Buffer m_cacheEntries[2];      // GpuCacheEntry[m_cacheCapacity], the two tables
    Buffer m_cacheLive[2];         // uint32_t[m_cacheCapacity], their live lists
    Buffer m_cacheCounters;        // GpuCacheCounters (also the indirect dispatch arguments)
    Buffer m_cacheVisible;         // uint32_t[render pixels]
    Buffer m_cacheResults;         // GpuCacheResult[m_cacheResultCount]
    Buffer m_cacheCarry[2];        // uint32_t[render pixels] each: ping-pong carry lists
    uint32_t m_cacheCarryOut = 0;  // carry list the next cache frame writes (carryIn is the other)
    uint32_t m_cacheCur = 0;       // table (0 or 1) of the current table; rebuilds swap it
    uint32_t m_cacheCapacity = 0;  // entries per table; 0 until the first cache frame
    uint64_t m_cachePixels = 0;    // render pixels the visible list and results were sized for
    uint64_t m_cacheResultCount = 0;
    bool m_cacheLastActive = false; // the previous frame ran the cache passes
    uint32_t m_cacheLastCap = 0;    // cacheCap and cacheSamples of the last cache frame
    uint32_t m_cacheLastSamples = 0;
    FrameUniforms m_cacheKey{};     // light-affecting uniforms of the last cache frame
    uint64_t m_cacheResetFrame = 0; // frame of the last reset: earlier readbacks are ignored
    uint32_t m_cacheMaxAge = 0;     // eviction age (kCacheMaxAge at start, see the top of the file)
    uint32_t m_cacheRebuilds = 0;   // rebuilds since the cache was created
    uint64_t m_lastRebuildFrame = 0;
    bool m_rebuildAwaitingRead = false; // the maxAge adaptation waits for the next readback
    uint32_t m_lastCacheSlot = ~0u;     // slot of the most recent cache frame
    uint64_t m_maxBufferBytes = 0;      // largest buffer the device allows (Vulkan 1.1/1.3 limits)
    uint32_t m_maxTableEntries = 0;     // largest power-of-two table within m_maxBufferBytes
    bool m_tableTooSmall = false;       // a rebuild at kCacheMinAge still left >= 3/8 of the table
    bool m_warnedEntriesClamp = false;  // device-limit warnings are logged once
    bool m_warnedResultsSize = false;
    bool m_warnedTableSmall = false;
    uint32_t m_framesInFlight = 2;
    FrameUniforms m_lastUniforms{};
    // M8 objects: last frame's slots (reprojection flags, kPtObjectsMoved detection).
    std::vector<voxel::ObjectSlot> m_lastSlots;
    std::vector<GpuInstance> m_lastInstances;
    std::vector<const voxel::VoxelTree*> m_lastShapes; // per slot, to detect a shape change
    bool m_objectsChanged = false; // since the last path-traced frame (kPtObjectsMoved)
    bool m_warnedObjectSlots = false;
};

} // namespace tv
