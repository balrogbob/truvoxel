#pragma once
// M14a benchmark suite (docs/PLAN.md §8 "Benchmark suite (M14a)").
//
//   truvoxel --benchmark NAME|all [--bench-out PATH.json] [--bench-frames N] [--bench-warmup N]
//            [--bench-small] [--bench-content DIR] [--render-size WxH] [--backend compute|hw|auto]
//
// Every scenario is a fixed scene (generated, deterministic), fixed settings (path view, 1 spp, 2 bounces,
// denoiser, TAA and light cache on, LOD on, vsync off, validation off unless --validation) and a fixed camera
// path (keyframes, Catmull-Rom interpolated, one camera per frame). The scene is streamed where the scenario
// is streamed and settled at the path's first camera before frame 0 (--stream-wait), so the measured frames
// are steady-state rendering (the streaming that follows the moving camera is part of what is measured).
//
// Timeline of a scenario (frame = the app's frame counter):
//   [0, W)            warm-up: the camera stays at the path's start (pipelines, history, light cache)
//   [W, W + N)        measured: camera at path(i / (N - 1)), i = frame - W
//   [W + N, W + N + K) drain: K = frames in flight; renders on so that the GPU timestamps and the stats of
//                     the last measured frame (resolved K frames later) are read; not recorded
// W = --bench-warmup (default 16), N = --bench-frames (default 300). The `edit` scenario has no camera
// motion: its measured frames run until its edit trials are done (--bench-frames is ignored).
//
// Per measured frame the run records:
//   frame_ms   wall time between this frame's start and the previous one's (what fps is computed from)
//   cpu_ms     CPU time of the frame (after the fence wait until the present call returned)
//   gpu_ms     sum of the top-level GPU scopes of the frame (GpuProfiler raw timestamps, not smoothed)
//   passes     per GPU scope name, ms, summed over repeated scopes of that name (atrous, cache_refresh...)
//   unique_voxels, hit_pixels, avg_steps (= totalSteps / pixels), max_steps  (FrameStats; counting is on)
//   scene_mib (GPU scene bytes), alloc_reserved_mib / alloc_used_mib (DeviceAllocator), streaming counters
//   camera     x, y, z (voxels), yaw, pitch (degrees)
//
// Edit latency (docs/PLAN.md §1: a 10 k-voxel edit visible within the next frame), scenario `edit` (a
// resident terrain): an edit of at least 10000 solid voxels (a sphere carve whose radius is the smallest
// that removes >= 10000 voxels) is applied through the world's edit API (World::eraseSphere) in the input
// stage of frame f, before that frame's commit, exactly as a mouse edit is. latency_frames = m - f, where m
// is the first frame whose commit left the world clean (World::dirty() false: every rebuilt chunk integrated
// and recorded into the GPU scene update that precedes the frame's passes), so frame m renders the edit:
// 0 = rendered in the very next frame (f itself), 1 = one frame later. The target is <= 1 ("within the next
// frame", the display being one frame behind the commit). latency_ms = wall time from the edit call to the
// completion of frame m on the GPU (the fence of frame m is waited for in that frame only). Trials 0-2 use
// the app's normal non-blocking commit (the chunk rebuild runs on the workers: usually 1); the last trial
// commits with wait = true (blocking rebuild: always 0, but its latency_ms includes the stall).
//
// JSON schema ("truvoxel-bench-1"; numbers are finite, NaN never appears):
//   { "schema": "truvoxel-bench-1",
//     "build":  { "type": "Release", "git": "<git describe or unknown>", "compiler": "...", "small": bool },
//     "device": { "name", "driver", "api", "vendor_id", "type" },
//     "run":    { "frames": N, "warmup": W, "bench_small": bool, "validation": bool },
//     "scenarios": [ {
//         "name", "description",
//         "ok": bool,                       // false: the scenario failed (validation errors, non-finite pixels)
//         "backend": "compute" | "hardware" // the backend actually used by the measured frames
//         "render": { "width", "height", "pixels" },
//         "scene":  { "size": voxels, "streamed": bool, "voxels_per_metre": ..., "gpu_scene_mib": ... },
//         "settings": { "view", "bounces", "spp": 1, "denoise", "taa", "light_cache", "lod", "lod_bias" },
//         "frames": measured frame count,
//         "summary": {
//            "frame_ms": {"mean","median","p95","p99","min","max"}, "fps_median", "fps_mean",
//            "cpu_ms": {...}, "gpu_ms": {...},
//            "passes": { "<name>": {"mean","median","p95"} },
//            "unique_voxels": {"mean","median","max"}, "hit_pixels": {...}, "hit_fraction_median",
//            "avg_steps": {"mean","median","max"}, "max_steps": max,
//            "scene_mib": last, "alloc_reserved_mib": max, "alloc_used_mib": max,
//            "stream": { "pending_max", "retained_mib_max", "generated", "gpu_budget_mib" (0 = none),
//                        "budget_source" ("option" | "device-local" | "system-heap" | "none"), "device_heap_mib",
//                        "budget_basis_mib" (how the default budget was chosen), "gpu_used_mib_max", "budget_limited_frames", "coarsened_max", "dropped_max" }   (streamed scenes)
//         },
//         "targets": [ { "name", "value", "limit", "op", "status": "PASS" | "FAIL" | "n/a", "note" } ],
//         "edit": { "voxels_target": 10000, "trials": [ { "blocking", "radius", "voxels", "frame_applied",
//                   "visible", "latency_frames", "latency_ms", "commit_ms", "update_ms", "chunks_rebuilt",
//                   "bytes" (the edit's own uploads), "compact_bytes", "compact_ms" (the pool compaction's, M14d: apart,
//                   not in commit_ms or bytes) } ], "latency_frames_max", "latency_ms_median" }       (scenario edit only)
//         "per_frame": { "frame_ms": [...], "cpu_ms": [...], "gpu_ms": [...], "unique_voxels": [...],
//                   "hit_pixels": [...], "avg_steps": [...], "max_steps": [...], "scene_mib": [...],
//                   "commit_ms": [...], "camera": [[x, y, z, yaw, pitch], ...],
//                   "passes": { "<name>": [...] } } } ] }
// All per_frame arrays have `frames` entries. tools/bench_compare.py reads "summary" and "targets".
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "app/app.hpp"
#include "render/camera.hpp"

namespace tv {

class GpuProfiler;
struct VoxelFrameStats;
namespace voxel {
class World;
struct CommitOptions;
} // namespace voxel

namespace bench {

inline constexpr const char* kSchema = "truvoxel-bench-1";
inline constexpr uint32_t kEditVoxels = 10000; // §1: a 10 k-voxel edit
inline constexpr uint32_t kEditTrials = 4;     // 3 non-blocking + 1 blocking

struct Scenario;

// The scenarios' names, in the order "all" runs them.
std::vector<std::string> scenarioNames();
// True if `name` is "all" or a scenario's name.
bool isScenarioName(const std::string& name);

// What the app tells the Run about the device (once, after the context exists).
struct DeviceInfo {
    std::string name;
    std::string driver;
    std::string api;
    uint32_t vendorId = 0;
    std::string type;
};

// One frame's measurements that only the app loop knows.
struct FrameSample {
    uint64_t frame = 0;
    double intervalMs = 0.0;     // wall time since the previous frame's start
    double cpuMs = 0.0;          // CPU time of this frame
    const Camera* camera = nullptr;
    double sceneMiB = 0.0;       // GpuVoxelScene::bytes
    uint64_t allocReserved = 0;  // DeviceAllocator::stats().reservedBytes
    uint64_t allocUsed = 0;      // ... usedBytes
    bool hardware = false;       // the frame's resolved backend
    bool streaming = false;
    uint32_t streamPending = 0;
    uint64_t streamRetainedBytes = 0;
    uint64_t streamGenerated = 0;
    uint64_t streamGpuBytes = 0;    // M14d: World::StreamStats::gpuBytes (the committed chunks' GPU scene bytes)
    uint64_t streamBudgetBytes = 0; // the stream budget (0 = none)
    bool streamLimited = false;     // the budget was being enforced
    uint32_t streamCoarsened = 0;   // chunks coarser than the distance policy wanted, for the budget
    uint32_t streamDropped = 0;     // chunks dropped for the budget
};

// The state of one scenario's run. Created by runSuite, handed to the app's frame loop through `runOne`.
class Run {
public:
    Run(const Scenario& scenario, const AppOptions& options, uint32_t framesInFlight);
    ~Run();
    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;

    const char* name() const;
    bool editScenario() const;
    // Streamed scenes' ground sampler: the top y of the content in the chunk columns around (x, z).
    using GroundFn = std::function<bool(int32_t x, int32_t z, int32_t& top)>;

    // --- Called once, before the first frame ---------------------------------------------------------------
    void setDevice(const DeviceInfo& device) { m_device = device; }
    const DeviceInfo& device() const { return m_device; }
    // `camera` is the scene's start camera (the default camera, or the one the models placed); on return it is
    // the path's first camera. `sceneSize` in voxels; `ground` may be empty (then ground paths use `camera`).
    void begin(Camera& camera, uint32_t sceneSize, GroundFn ground);
    void setSceneInfo(const std::string& description, bool streamed, double gpuSceneMiB);
    // M14d: how the stream budget was chosen: `source` is "option" (--stream-memory), "device-local" (35 % of the
    // largest DEVICE_LOCAL heap), "system-heap" (25 % of the largest heap, integrated/CPU devices) or "none";
    // `heapMiB` the heap the default was a fraction of (0 for option/none); `basisMiB` the device-local memory
    // deducted from that share.
    void setStreamBudgetInfo(const std::string& source, double heapMiB, double basisMiB) {
        m_budgetSource = source;
        m_budgetHeapMiB = heapMiB;
        m_budgetBasisMiB = basisMiB;
    }
    const std::string& budgetSource() const { return m_budgetSource; }
    double budgetHeapMiB() const { return m_budgetHeapMiB; }
    double budgetBasisMiB() const { return m_budgetBasisMiB; }

    // --- Frame loop hooks (all in the app's frame order) -----------------------------------------------------
    // Frames to render (warm-up + measured + drain); 0 = until finished() (the edit scenario).
    uint64_t frameLimit() const { return m_frameLimit; }
    bool finished(uint64_t nextFrame) const;      // true: leave the loop before rendering `nextFrame`
    bool lastFrame(uint64_t frame) const;         // the frame after which the loop ends
    // The camera of `frame` (the start camera while warming up).
    void applyCamera(uint64_t frame, Camera& camera) const;
    // Before the frame's commit: applies the edit trial that is due (edit scenario), may set options.wait.
    void beforeCommit(uint64_t frame, voxel::World& world, const Camera& camera, float aspect,
                      voxel::CommitOptions& options);
    // After the frame's commit.
    void afterCommit(uint64_t frame, bool worldDirty, double commitMs, double updateMs, uint32_t chunksRebuilt,
                     uint64_t bytes, uint64_t compactBytes = 0, double compactMs = 0.0);
    // True: the app waits for this frame's fence after submitting it, before endFrame (edit latency).
    bool wantsFenceWait(uint64_t frame) const;
    // After `profiler.beginFrame` of `frame`: the profiler's and the renderer's results belong to
    // frame - framesInFlight (for frame >= framesInFlight).
    void gpuResolved(uint64_t frame, const GpuProfiler& profiler, const VoxelFrameStats& stats);
    // The end of the frame's CPU work (after present).
    void endFrame(const FrameSample& sample);
    // Non-finite pixels found in the last frame's HDR image (the app reads it back on lastFrame()).
    void setNonFinite(uint64_t count) { m_nonFinite = count; }
    void setValidationErrors(uint32_t count) { m_validationErrors = count; }

    // Summarises the run (after the loop). Returns false when the run is not usable (no frames, non-finite
    // pixels, validation errors, an edit that never became visible...).
    bool finish(std::string& problem);

    struct Impl;
    Impl& impl() { return *m_impl; }
    const Impl& impl() const { return *m_impl; }

private:
    std::unique_ptr<Impl> m_impl;
    DeviceInfo m_device;
    std::string m_budgetSource = "none";
    double m_budgetHeapMiB = 0.0;
    double m_budgetBasisMiB = 0.0;
    uint64_t m_frameLimit = 0;
    uint64_t m_nonFinite = 0;
    uint32_t m_validationErrors = 0;
};

// The option set of scenario `scenario` for `user` (the parsed command line): the scene, the settings and the
// render size. Returns false (and a message) when the scenario cannot be configured (a missing model file).
bool configureScenario(const std::string& scenario, const AppOptions& user, AppOptions& out, std::string& error);

// Runs --benchmark: for each scenario, runOne(options, run) is the app's whole run (window, scene, frame
// loop); it returns the process exit code (0, 1, or 77 skip). Writes the JSON and prints the summary.
// Returns 0 unless a run failed (exit 1) or the output could not be written (1). Targets that fail do not
// change the exit code.
int runSuite(const AppOptions& user, const std::function<int(const AppOptions&, Run&)>& runOne);

} // namespace bench
} // namespace tv
