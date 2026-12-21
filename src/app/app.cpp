#include "app/app.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "content/gltf.hpp"
#include "content/materials.hpp"
#include "content/model.hpp"
#include "core/math.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/profiler.hpp"
#include "gpu/resources.hpp"
#include "gpu/swapchain.hpp"
#include "gpu/upload.hpp"
#include "gpu/vk.hpp"
#include "physics/islands.hpp"
#include "physics/scene.hpp"
#include "platform/window.hpp"
#include "render/camera.hpp"
#include "render/debug_text.hpp"
#include "render/denoise.hpp"
#include "render/graph.hpp"
#include "render/gpu_types.hpp"
#include "render/light_cache.hpp"
#include "render/light_list.hpp"
#include "render/object_pool.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "render/pt_compare.hpp"
#include "render/readback.hpp"
#include "render/reprojection.hpp"
#include "render/stability.hpp"
#include "render/traversal_check.hpp"
#include "render/voxel_renderer.hpp"
#include "app/benchmark.hpp"
#include "app/materials_scene.hpp"
#include "render/voxel_scene.hpp"
#include "voxel/lod.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "voxel/water_surface.hpp"
#include "voxel/world.hpp"
#include "water/buoyancy.hpp"
#include "water/water_sim.hpp"
#include "world/generators.hpp"
#include "world/scenes.hpp"

namespace tv {
namespace {

constexpr uint32_t kStatsInterval = 120;
constexpr uint32_t kMaxDimension = 16384;
constexpr uint32_t kMinSceneSize = 64;
constexpr uint32_t kMaxSceneSize = 16384;
constexpr uint32_t kMinModelSceneSize = 1024;    // M13 --scene models: the ground, 1024 voxels or more
                                                 //   (--scene-size is at most kMaxStreamSceneSize here)
constexpr uint32_t kMaxStreamSceneSize = 65536; // --stream only: the tree is never built whole (65536 = the 160 m world, terrain only)
constexpr double kStreamBiasMin = 0.25;         // --stream-bias PX
constexpr double kStreamBiasMax = 16.0;
constexpr double kStreamDistanceMax = 1000.0;   // --stream-distance M
constexpr uint32_t kStreamBudgetMax = 65536;    // --stream-budget N
constexpr uint32_t kStreamMemoryMaxMiB = 1u << 20; // --stream-memory MiB (1 TiB)
constexpr double kStreamMemoryHeapFraction = 0.35; // default stream memory budget: of the device-local heap
constexpr double kStreamMemoryIntegratedFraction = 0.25; // ... on an integrated/CPU device: of its largest heap
constexpr uint64_t kStreamMemoryMinBytes = 64ull << 20; // ... at least
constexpr float kStreamPolicyMoveVoxels = 32.0f; // the policy reruns after 1/8 chunk of motion
constexpr uint32_t kStreamPolicyFrames = 30;     // ... and at least every this many frames
constexpr uint32_t kStreamTiersFrames = 4;       // ... a tier change reruns it at most every this many
constexpr uint32_t kSettleBatch = 16384;        // jobs in flight during a wait settle (bounds the queue of the 160 m world: ~2 x 10^5 chunks)
constexpr uint32_t kStreamSettleRounds = 8;      // policy + wait commit rounds to settle
constexpr uint32_t kStreamSettleFrame = 0;       // --stream-check: settled from empty, verified
constexpr uint32_t kStreamFinalFrame = 41;       // --stream-check: the fly's end, settled again
constexpr uint32_t kStreamCheckFrames = kStreamFinalFrame + 1;
constexpr double kStreamFlyFraction = 0.4;       // the fly covers this x scene size (along +x)
constexpr uint32_t kStreamRaysX = 160;           // --stream-check (b): primary rays
constexpr uint32_t kStreamRaysY = 90;
constexpr uint32_t kStreamExactMaxSize = 2048;   // (b) builds the full world up to this size
constexpr uint32_t kStreamValidateMaxSize = 1024; // World::validate() at the settle points up to this
constexpr uint64_t kStreamFlyFinalCompactBytes = uint64_t(1) << 30; // --stream-fly: the final commit's compaction budget
constexpr double kStreamExactLimit = 0.001;      // (b) grazing rays: at most 0.1 %
constexpr uint64_t kStreamTierHits = 50;         // (b) a tier with hits in view: at least this many
constexpr uint32_t kCoarseCheckFrames = 2;       // --coarse-check: frame 0 settles, frame 1 compares
constexpr uint32_t kCoarseRaysX = 320;           // --coarse-check: shaded primary rays (the image)
constexpr uint32_t kCoarseRaysY = 180;
// Measured at the default stream bias (2) on the 32 voxels/m test scenes (--scene models, 3 or 5 models, scene
// 2048): mean 1.51 and 1.50, pixels above the threshold 1.43 % and 1.17 %. The limits are about twice those.
// Bias 4 gives mean ~4-5 (not a test point); a model's content missing from the coarse tiers gives mean 10.8
// and 11 % (the failing case in the notes). The 400 voxels/m 5-model scene is over the limits (mean 7.1, 8.5 %).
constexpr double kCoarseChannelThreshold = 32.0; // a pixel differs when a channel differs by more (0..255)
constexpr double kCoarseMeanLimit = 3.0;         // mean absolute per-channel difference (0..255): at most
constexpr double kCoarseFractionLimit = 0.03;    // fraction of pixels above the threshold: at most
constexpr double kCoarseHitFraction = 0.01;      // the exact image hits at least this fraction (not vacuous)
constexpr uint32_t kVerifyFrames = 3;
constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kMetresPerVoxel = 0.0025; // 2.5 mm voxels
constexpr uint64_t kMaxRenderPixels = 67108864ull; // --render-size WxH, total pixels (8192x8192)
constexpr double kMinExposure = 0.01;
constexpr double kMaxExposure = 100.0;
constexpr double kMaxFrameSampleMs = 250.0; // longer frame intervals are clamped in the average
constexpr uint32_t kMaxBounces = 8;
constexpr uint32_t kMaxPtSamples = 65536;   // --spp, --pt-reference and --pt-reference-spp
constexpr uint32_t kPtReferenceSeed = 0x5EED0001u; // CPU reference stream (GPU uses 0)
constexpr uint32_t kPtWarmupFrames = 3;     // --pt-reference: frames with the sun turned by 90 deg
constexpr uint32_t kPtMinRenderSide = 8;    // --pt-reference: smallest render width and height
constexpr uint32_t kPtMinReferenceSpp = 16; // --pt-reference N and --pt-reference-spp M minimum
constexpr double kMinSunSizeDeg = 0.115;    // --sun-size: 0.002 rad
constexpr double kMaxSunSizeDeg = 11.4;     // --sun-size: 0.2 rad (about)
constexpr uint32_t kMaxHistory = 65535;     // --history N (samples per pixel)
constexpr uint32_t kTemporalMoveFrame = 16; // --temporal-check: the still camera moves here
constexpr uint32_t kTemporalMinFrames = kTemporalMoveFrame + 1;
constexpr uint32_t kTemporalDefaultFrames = kTemporalMinFrames + 2;
constexpr double kTemporalMoveFraction = 0.02; // step along the camera's right vector, x scene size
constexpr double kTemporalYawDeg = 1.0;
constexpr uint32_t kDenoiseMinFrames = 1;      // --denoise-check N
constexpr uint32_t kDenoiseMaxFrames = 64;
constexpr uint32_t kDenoiseExtraFrames = 2;    // --denoise-check: N + 2 frames (history n = N + 2)
constexpr uint32_t kDenoiseReferenceSpp = 256; // CPU reference samples unless --pt-reference-spp
constexpr double kDenoiseRatioMin = 0.05;      // --denoise-check-ratio
constexpr double kDenoiseRatioMax = 1.0;
constexpr uint32_t kTaaCheckFrames = 12;       // --taa-check default frames
constexpr uint32_t kTaaCheckMinFrames = 8;
constexpr uint32_t kTaaCheckTurnFrame = 4;     // the camera turns from this frame on
constexpr double kTaaCheckYawDeg = 0.25;       // per frame
constexpr double kTaaCheckSunSizeDeg = kMinSunSizeDeg; // smallest disk: radiance about 2.4e5
constexpr float kTaaCheckSunMin = 1000.0f;     // an hdr pixel this bright shows the sun in view
constexpr float kHalfMax = 65504.0f;
// Light cache checks (M6; the criteria are in render/light_cache.hpp).
constexpr uint32_t kCacheRefMaxFrames = 4096;     // --cache-reference N
constexpr uint32_t kCacheRefMinFrames = 16;
constexpr uint32_t kCacheRefDefaultSpp = 128;     // CPU reference samples unless --pt-reference-spp
constexpr uint32_t kCacheNoiseMinFrames = 8;      // --cache-noise-check F
constexpr uint32_t kCacheNoiseMaxFrames = 256;
constexpr uint32_t kCacheNoisePhases = 4;         // F frames each: cache, then plain
constexpr uint32_t kCacheNoiseSeeds[2] = {1, 2};  // a seed change resets the cache and the history
constexpr uint32_t kCacheRevisitTurnFrame = 48;   // --cache-revisit-check: turn +180 degrees
constexpr uint32_t kCacheRevisitBackFrame = 56;   // ... and back to the first camera here
constexpr uint32_t kCacheRevisitFrames = 57;
constexpr uint32_t kCacheShadowChangeFrame = 48;  // --cache-shadow-check: occluder variant 1 here
constexpr uint32_t kCacheShadowFrames = 60;
constexpr uint32_t kCacheShadowDefaultSpp = 64;
constexpr double kCacheShadowSunAzimuthDeg = 0.0;
constexpr double kCacheShadowSunElevationDeg = 70.0;
constexpr int32_t kOccluderFloorTopY = 30001;     // top voxel layer of the occluder scene's floor
constexpr float kTFar = 3.0e38f;                  // TV_FAR (shaders/common/gpu_types.glsl)
constexpr float kCacheFurnaceValue = 2.0f;        // Le / (1 - a) for world::Furnace (Le 1, a 0.5)
constexpr uint32_t kCacheCapMin = 16;             // --cache-cap
constexpr uint32_t kCacheCapMax = 65535;
constexpr uint32_t kCacheSamplesMax = 16;         // --cache-samples
constexpr double kCacheBudgetMax = 4.0;           // --cache-budget (refresh paths per pixel)
constexpr double kCacheFootprintMax = 1e6;        // --cache-footprint (pixels across)
constexpr uint32_t kCacheReferenceTileMin = 2;    // --cache-reference-tile
constexpr uint32_t kCacheReferenceTileMax = 16;
// M7 level of detail (--lod-bias, --stability-check, --lod-check; criteria in app.hpp).
constexpr double kLodBiasMin = 0.25;
constexpr double kLodBiasMax = 8.0;
// M13c --detail N: the world detail floor is 2^N voxels (N = 0: none), N in 0..kMaxDetail (LodView::minCell
// takes powers of two up to 128). The default --model-objects-scale of a given --detail is min(2^N, kMaxObjectScale).
constexpr uint32_t kMaxDetail = 4; // 2^4 = 16 voxels: the --detail range of the density settings (docs/PLAN.md §6.5)
constexpr uint32_t kMaxObjectScale = 8;
constexpr uint32_t kLodCheckMinFrames = 16;    // --lod-check F: F frames per phase
constexpr uint32_t kLodCheckMaxFrames = 256;
constexpr uint32_t kBackendCheckMinFrames = 8;   // --backend-check F: F frames per backend
constexpr uint32_t kBackendCheckMaxFrames = 256;
constexpr double kBackendCheckTolerance = 1e-4;  // relative: t of two hits (both backends)
constexpr double kBackendCheckMaxDiffFraction = 0.001; // differing pixels / all pixels
constexpr int kSkipReturnCode = 77;              // CTest SKIP_RETURN_CODE: hardware RT unavailable
constexpr uint32_t kLodCheckPhases = 2;        // LOD off, then LOD on
constexpr uint32_t kStabilityFrames = 64;      // --stability-check: frames rendered
constexpr uint32_t kLodImageTile = 8;          // tile size of the LOD image comparison
constexpr double kStabilityCacheLimit = 0.008; // the same with the cache on (terrain 256:
                                                // 0.0049; 0.0117 when shown pixels replace their
                                                // history every frame, the pre-fix shimmer)
constexpr double kStabilityLimit = 0.012;      // relative flicker of frames 62 and 63 (terrain 256
                                                // at 240x135 on lavapipe: 0.005; 0.042 without
                                                // the TAA jitter correction)
constexpr double kLodStepsLimit = 0.9;         // steps on / steps off (terrain 1024 at 240x135,
                                                // bias 1: 0.83; image diff 0.07)
constexpr double kLodFlickerLimit = 1.5;       // flicker on <= limit * flicker off + slack (a
                                                // regression guard: at 32 frames per phase both
                                                // are mostly convergence noise, 0.013 vs 0.017)
constexpr double kLodFlickerSlack = 1e-4;
constexpr double kLodImageLimit = 0.10;        // tile difference of the last frames, LOD off vs on
constexpr double kMinMeanLum = 0.01;           // mean luminance floor of a checked image (a black or
                                                // empty render must not pass as stable)

// The keys of the debug views, in view order: 1..9 then 0 (view 9 = cache).
// M8 editing (--brush-radius, --edit-budget, --edit-settle, --edit-check; app.hpp).
constexpr double kEditRepeatSeconds = 0.1;     // a held mouse button repeats its edit this often
// M13c: the editing reach of an interactive streamed run (StreamSettings::floorNear). The brush picks along the
// whole view ray, so there is no reach constant to take; the edits that matter are near the camera, and two
// chunks around it stay Full (editable) whatever the detail floor (--detail) says.
constexpr float kEditReachVoxels = 2.0f * static_cast<float>(voxel::kChunkSize);
constexpr uint32_t kEditCheckWarmup = 4;       // --edit-check: frames before the first edit
constexpr uint32_t kEditCheckEdits = 8;        // one edit per frame
constexpr uint32_t kEditCheckMaxSettle = 200;  // frames an edit may take to integrate
constexpr uint32_t kEditCheckMaxFrames = kEditCheckWarmup + kEditCheckEdits * (kEditCheckMaxSettle + 1) + 1;
constexpr uint32_t kEditCheckRadius[kEditCheckEdits] = {6, 12, 40, 9, 24, 16, 32, 7};
// Screen point of each edit's ray in [-1, 1]^2 (0, 0 = screen centre). Odd edits place stone.
constexpr float kEditCheckScreen[kEditCheckEdits][2] = {
    {0.0f, 0.0f}, {0.05f, 0.02f}, {-0.04f, 0.06f}, {0.1f, -0.05f},
    {-0.08f, -0.03f}, {0.02f, 0.1f}, {0.0f, -0.09f}, {0.12f, 0.08f}};
// Border edits: the centre must lie within half the radius of a chunk plane (a grid search over
// the screen finds such a surface point when the first aim does not).
constexpr bool kEditCheckBorder[kEditCheckEdits] = {false, false, true, false, false, true, false, false};
constexpr float kEditSearchStep = 0.01f;
constexpr float kEditCheckBackOff = 96.0f;     // voxels the --edit-check camera backs off along its view
constexpr int kEditSearchSteps = 30;           // the search covers [-0.3, 0.3]^2

constexpr std::array<Key, kDebugViewCount> kViewKeys = {
    Key::Num1, Key::Num2, Key::Num3, Key::Num4, Key::Num5,
    Key::Num6, Key::Num7, Key::Num8, Key::Num9, Key::Num0};

static_assert(kDebugViewCount <= 10, "the debug views are bound to the keys 1..9 and 0");

// Must match the push-constant block in shaders/present.frag (std430; textCells at offset 8).
struct PresentPush {
    uint32_t hdrTexture;
    uint32_t samplerIndex;
    uint64_t textCells;
    float exposure;
    uint32_t showText;
};
static_assert(sizeof(PresentPush) == 24, "push constant block must match present.frag");
static_assert(offsetof(PresentPush, textCells) == 8, "textCells must sit at offset 8");
static_assert(offsetof(PresentPush, exposure) == 16, "exposure must sit at offset 16");
static_assert(offsetof(PresentPush, showText) == 20, "showText must sit at offset 20");
static_assert(sizeof(PresentPush) <= BindlessHeap::kPushConstantSize,
              "push constants exceed the bindless layout's range");

struct FrameSync {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
};

[[noreturn]] void usageError(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::fprintf(stderr,
                 "usage: truvoxel [--width N] [--height N] [--frames N] [--validation]\n"
                 "                [--no-validation] [--no-vsync] [--render-size WxH]\n"
                 "                [--scene NAME] [--scene-size N] [--view NAME] [--camera SPEC]\n"
                 "                [--count | --no-count] [--exposure X] [--verify]\n"
                 "                [--verify-stride N] [--screenshot PATH] [--bounces N] [--spp N]\n"
                 "                [--sun AZ,EL] [--sun-size DEG] [--pt-reference N]\n"
                 "                [--pt-reference-spp M] [--denoise on|off] [--taa on|off]\n"
                 "                [--history N] [--cache on|off] [--cache-entries N]\n"
                 "                [--cache-samples N] [--cache-detect on|off] [--cache-cap N]\n"
                 "                [--temporal-check | --denoise-check N\n"
                 "                [--denoise-check-ratio R] | --taa-check | --cache-reference N |\n"
                 "                --cache-revisit-check | --cache-shadow-check |\n"
                 "                --cache-noise-check F] [--help]\n");
    std::exit(2);
}

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage: truvoxel [options]\n"
                 "  --width N          window width in screen coordinates, 1..%u (default 1280)\n"
                 "  --height N         window height in screen coordinates, 1..%u (default 720)\n"
                 "  --frames N         render N frames then exit; 0 runs until the window closes (default 0)\n"
                 "  --validation       enable Vulkan validation layers\n"
                 "  --no-validation    disable Vulkan validation layers\n"
                 "  --no-vsync         do not wait for vblank when presenting\n"
                 "  --beam on|off|check  M14b beam pre-pass of the primary pass (compute backend; default\n"
                 "                     on); check also renders without it and compares (logs beam-check: PASSED)\n"
                 "  --restir off|ris|temporal|full  M14c ReSTIR DI for emissive voxels at the first surface (default\n"
                 "                     off = the plain emissive NEE; ris: unbiased resampling of the light list;\n"
                 "                     temporal / full: plus temporal / temporal and spatial reuse)\n"
                 "  --restir-m N       ReSTIR candidates per pixel, 1..64 (default 16)\n"
                 "  --render-size WxH  primary/shade resolution, each 1..%u, at most %llu pixels in\n"
                 "                     total (default: the swapchain size)\n"
                 "  --scene NAME       terrain, blobs, spheres, box, furnace, lights, lamps, occluder, models or materials\n"
                 "                     (default terrain)\n"
                 "                     (materials: M13b, eight specular materials on a checkered ground, size 512\n"
                 "                     recommended)\n"
                 "  --furnace          with --scene materials: the white furnace variant (no ground, no lamp, albedo 1,\n"
                 "                     uniform sky 1, no sun, --bounces 8 unless given)\n"
                 "  --scene-size N     scene size in voxels, 64..%u, multiple of 64 (default 2048; above 16384\n"
                 "                     only with --stream, above 32768 (the 160 m world) only for --scene terrain)\n"
                 "  --view NAME        shaded, normal, depth, steps, material, voxel, face, path or\n"
                 "                     history or cache (default path; keys 1-9 and 0 at runtime)\n"
                 "  --camera SPEC      x,y,z,yawDegrees,pitchDegrees, overriding the scene's view\n"
                 "  --count            count unique visible voxels on the GPU (default off; Tab toggles)\n"
                 "  --no-count         do not count unique visible voxels\n"
                 "  --exposure X       exposure applied by present, %g..%g (default 0.8)\n"
                 "  --verify           compare the GPU visibility with the CPU ray cast on the last\n"
                 "                     frame; implies --count and --frames %u unless --frames is given;\n"
                 "                     fails on mismatches; --frames 0 is a usage error\n"
                 "  --verify-stride N  check every Nth pixel in x and y, 1..%u (default 1)\n"
                 "  --screenshot PATH  write the last frame's shaded image as a PPM (implies --frames %u\n"
                 "                     unless --frames is given; --frames 0 is a usage error)\n"
                 "  --bounces N        path tracer bounces, 0..%u (default 2)\n"
                 "  --spp N            stop accumulating at N samples per pixel, 1..%u (default: no limit)\n"
                 "  --sun AZ,EL        sun direction in degrees: azimuth (0 = +z, 90 = +x) in -360..360,\n"
                 "                     elevation -90..90 (default: the built-in direction)\n"
                 "  --sun-size DEG     sun disk angular radius, 0.115..11.4 degrees; 0 = default\n"
                 "                     (about 0.573, i.e. 0.01 rad)\n"
                 "  --denoise on|off   path tracer denoiser (default on; F5 toggles)\n"
                 "  --taa on|off       path tracer TAA and sub-pixel jitter (default on; F6 toggles)\n"
                 "  --history N        history cap: samples per pixel kept by the path tracer, 1..%u\n"
                 "                     (default 512; --pt-reference with a smaller --history compares the\n"
                 "                     windowed mean and only logs the relative luminance RMSE)\n"
                 "  --cache on|off     world-space light cache (default on; F7 toggles); the M5 checks\n"
                 "                     turn it off; --stability-check follows it\n"
                 "  --cache-entries N  cache table capacity, a power of two, 65536..67108864\n"
                 "                     (default 2097152)\n"
                 "  --cache-samples N  refresh samples per cache entry per frame, 1..16 (default 1)\n"
                 "  --cache-detect on|off  change detection on the cache entries (default on)\n"
                 "  --cache-cap N      effective samples per cache entry, 16..65535 (default 512)\n"
                 "  --cache-budget F   refresh paths per pixel, 0..4 (default 0.5); 0 gives every entry\n"
                 "                     --cache-samples\n"
                 "  --cache-footprint F  show converged faces up to F pixels across, 0..1000000\n"
                 "                     (default 2); wider faces are gathered per pixel; 0 gathers all\n"
                 "  --pt-reference N   path-trace N spp (implies --view path, --spp N, --denoise off, --taa\n"
                 "                     off and a history cap of at least N), then compare the accumulation\n"
                 "                     with the CPU reference and exit 1 on failure; 16..%u. The first 3\n"
                 "                     frames use the sun azimuth turned by 90 degrees, so the switch to the\n"
                 "                     real sun must reset the accumulation. --frames defaults to N + 3 + 2\n"
                 "                     and must be at least N + 3 + 1; needs a render size of at least 8x8;\n"
                 "                     camera input is ignored; with --water it also needs --water-still\n"
                 "  --pt-reference-spp M  CPU reference samples per pixel, 16..%u (default N; needs\n"
                 "                     --pt-reference or --denoise-check)\n"
                 "  --temporal-check   path view, TAA off; the camera moves right by 0.02 x scene size and\n"
                 "                     turns 1 degree at frame %u, then the history reuse is checked against\n"
                 "                     the previous camera; exit 1 on failure. --frames defaults to %u and\n"
                 "                     must be at least %u\n"
                 "  --denoise-check N  path view, denoise on, TAA off: N still frames, then the raw history\n"
                 "                     and the denoised image are compared with a CPU reference (seed\n"
                 "                     0x5EED0001, --pt-reference-spp samples, default 256); N %u..%u;\n"
                 "                     --frames defaults to N + 2 and must be N + 2 (the history holds\n"
                 "                     N + 2 samples); exit 1 on failure\n"
                 "  --denoise-check-ratio R  limit of the denoised RMSE relative to the raw RMSE,\n"
                 "                     0.05..1.0 (default 0.6); needs --denoise-check; exit 1 on failure\n"
                 "  --taa-check        path view, denoise and TAA on, --sun-size 0.115, the camera at the\n"
                 "                     scene's position looking at the sun and turning 0.25 degrees per\n"
                 "                     frame from frame %u on; --frames defaults to %u and must be at\n"
                 "                     least %u; the hdr image and the TAA history must be finite,\n"
                 "                     non-negative, at most 65504, and some hdr pixel must exceed 1000; exit 1\n"
                 "                     on failure\n"
                 "  --cache-reference N  path view, cache on, denoise and TAA off: N frames (16..4096,\n"
                 "                     --frames defaults to N); the furnace must show 2 (Le / (1 - a)),\n"
                 "                     other scenes match the CPU reference at 16 bounces (seed\n"
                 "                     0x5EED0001, --pt-reference-spp samples, default 128); exit 1 on failure\n"
                 "  --cache-revisit-check  still view; the camera turns 180 degrees for 8 frames and\n"
                 "                     back; the first frame back must match the still view; --frames 57\n"
                 "  --cache-shadow-check  needs --scene occluder; sun at azimuth 0, elevation 70; the\n"
                 "                     occluder moves at frame 48; shadows must follow the move; --frames\n"
                 "                     60 (CPU reference with --pt-reference-spp, default 64)\n"
                 "  --cache-noise-check F  four phases of F frames, still camera: cache on with seed 1,\n"
                 "                     cache on with seed 2, cache off with seed 1, cache off with seed 2;\n"
                 "                     relative noise of the two cached and of the two plain phases; passes\n"
                 "                     if the cached noise is at most 0.9 of the plain noise; F 8..256;\n"
                 "                     --frames is 4 F\n"
                 "  --cache-reference-tile T  tile size of the --cache-reference image comparison,\n"
                 "                     2..16 (default 8); needs --cache-reference\n"
                 "  --lod on|off       level of detail (default on; F8 toggles): a cell that is at most\n"
                 "                     --lod-bias pixels across is drawn as one solid or empty block. The M4..M6\n"
                 "                     checks turn it off; --verify keeps it\n"
                 "  --lod-bias F       LOD bias, 0.25..8 pixels (default 1)\n"
                 "  --detail N         M13c: world detail floor, 0..4 (default 0 = none): nothing finer than 2^N\n"
                 "                     voxels is drawn at any distance (the LOD cells of 2^N voxels are leaves); the\n"
                 "                     LOD data is bound with it even with --lod off; streaming may keep coarser tiers\n"
                 "  --stability-check  still-camera flicker guard for TAA: 64 frames, the HDR images of\n"
                 "                     frames 62 and 63 compared (relative difference limit 0.012, 0.008 with the cache on; mean luminance\n"
                 "                     at least 0.01); LOD off; the cache follows --cache\n"
                 "  --lod-check F      LOD off, then on, F frames each (16..256), still camera; steps ratio,\n"
                 "                     flicker of the top third and tile difference of the last frames; --frames\n"
                 "                     is 2 F\n"
                 "  --brush-radius N   interactive edit tools: sphere radius in voxels (1..256, default 8);\n"
                 "                     while the mouse is captured (click to capture, Esc releases), left\n"
                 "                     button erases, right button places stone at the screen centre\n"
                 "                     (mouse look: moving the captured mouse turns the camera)\n"
                 "  --edit-budget N    dirty chunks rebuilt per commit (1..65536, default 64)\n"
                 "  --pool-compact MiB most bytes the world's pool compaction adds to a commit's in-place uploads\n"
                 "                     (moved node/attribute/record blocks and rebased entries; the first step\n"
                 "                     of a commit may take twice that) (0..1024, default 2; 0 = off: the pools\n"
                 "                     keep their holes and never shrink)\n"
                 "  --edit-settle MS   settle window before a dirty chunk is rebuilt (0..1000, default 0)\n"
                 "  --edit-workers N   chunk rebuild threads (0..256, default 0 = automatic)\n"
                 "  --edit-check       8 scripted edits, each settled (non-blocking commits) and updated in\n"
                 "                     place; then the --verify check on the world and validate()\n"
                 "  --objects N        N demo objects (crate, rock, lamp) orbiting the default view (0..4096); in the\n"
                 "                     window O spawns a tumbling crate ahead of the camera, P pauses motion\n"
                 "  --objects-still    the demo objects stay at their t = 0 places (required with --pt-reference)\n"
                 "  --object-check N   N path-traced frames with moving objects (N = 2..256, needs --objects):\n"
                 "                     the --verify traversal check with objects, hits on objects, finite HDR\n"
                 "  --model FILE       M13: a .glb or .gltf model (repeatable; at least one with --scene models):\n"
                 "                     the models in a row on a flat ground (--scene-size, default 2048), streamed\n"
                 "                     like the terrain (implies --stream)\n"
                 "  --model-vpm V      voxels per metre of every model, 8..400 (default 400 = 2.5 mm voxels);\n"
                 "                     needs --scene models or --model-objects\n"
                 "  --model-palette-vpm V  density of the palette pass, 1..400 (default 64); needs --scene models\n"
                 "                     or --model-objects\n"
                 "  --model-objects FILE  M13: one moving voxel object per part of the .glb, on the ground 3 m\n"
                 "                     ahead of the camera (with --scene models: in front of the row, and the camera\n"
                 "                     backs off to 3 m from them); after the --objects demo objects. Dropped (with a\n"
                 "                     warning) in the modes that run no objects. --object-check needs --objects or this\n"
                 "                     option\n"
                 "  --model-anim NAME  the clip that --model-objects plays (default: the first clip, or the rest\n"
                 "                     pose without clips); an unknown name is a usage error listing the clips\n"
                 "  --model-objects-still  the --model-objects pose is fixed at 25 %% of its clip (required with\n"
                 "                     --pt-reference when --model-objects is given)\n"
                 "  --object-scale K   M13c: the --objects demo objects drawn at object scale K (1, 2, 4 or 8; default 1):\n"
                 "                     each is K times larger, and its orbit K times wider; needs --objects N;\n"
                 "                     not with --physics (rigid bodies are at scale 1)\n"
                 "  --model-objects-scale K  M13c: the --model-objects parts voxelized at 1/K density and drawn\n"
                 "                     with object scale K (1, 2, 4 or 8; default: --detail N given ? min(2^N, 8) : 1);\n"
                 "                     the parts keep their size; needs --model-objects\n"
                 "  --physics          rigid bodies: edits detach pieces that fall (edits erase or place;\n"
                 "                     bodies step at 60 Hz, at most 4 steps a frame, bake when at rest).\n"
                 "                     With --objects N the demo shapes start as a pile above the view\n"
                 "                     centre. Window: O drops a crate ahead, P pauses the bodies\n"
                 "  --physics-check N  N scripted physics frames (N = 60..3600, needs --physics, --scene terrain\n"
                 "                     and --scene-size 256 or more): a pillar cut in two, crates beside it;\n"
                 "                     detach, rest, bake, validate, voxel count and --verify\n"
                 "  --water            shallow-water simulation over the scene's footprint, flooded to\n"
                 "                     groundY + 0.10 size (terrain) or 0.05 size (other scenes); window: P\n"
                 "                     pauses water and bodies, B toggles a hull moving across the water;\n"
                 "                     with --physics the bodies float (crates 0.5, rocks 2.5, lamps 0.8) and\n"
                 "                     press on it (the hull swings over the deepest strip of water in its\n"
                 "                     reach); edits and bakes re-sample the ground under them\n"
                 "  --water-level Y    the water level, absolute y (needs --water; refused with\n"
                 "                     --water-check; warns when it floods no cell)\n"
                 "  --water-still      the water never steps (a static surface; needs --water; required\n"
                 "                     with --pt-reference; the hull stays at its start pose)\n"
                 "  --water-check N    N frames (120..3600; --scene terrain, --scene-size 256 or more; implies\n"
                 "                     --water and --physics): crates and a rock dropped over the deepest\n"
                 "                     water, the hull moving; the volume drift, the wake, the floating crates,\n"
                 "                     the resting rock, no killed body and the --verify check must pass;\n"
                 "                     --frames is N\n"
                 "  --stream           M12: stream the terrain (--scene terrain only; the chunks are made as the\n"
                 "                     camera moves and tiered by distance, coarse tiers L2..L4 beyond the Full\n"
                 "                     radius); refused with --water, --physics, --water-check, --physics-check and\n"
                 "                     every check but --verify, --stream-check and --coarse-check\n"
                 "  --stream-bias PX   pixels per truncated cell, 0.25..16 (default 2; needs --stream)\n"
                 "  --stream-distance M  view distance in metres, 0..1000; 0 = unlimited (default 0; needs --stream)\n"
                 "  --stream-budget N  tier results per commit, 1..65536 (default 16; needs --stream); while edits\n"
                 "                     wait, the commit budget is this plus --edit-budget\n"
                 "  --stream-memory MiB  GPU memory budget of the streamed chunks (nodes, LOD, attributes, records):\n"
                 "                     past it the policy coarsens the farthest chunks first (L2, L3, L4, then drops\n"
                 "                     the farthest); 0 = none. Default: 35%% of the largest device-local heap (an\n"
                 "                     integrated/CPU device: 25%% of its largest heap) minus the device-local memory\n"
                 "                     the renderer has allocated, at least 64 MiB. Needs --stream. Giving it with\n"
                 "                     --stream-check makes the streamed image differ from the resident one by design\n"
                 "                     (the check has no budget unless given)\n"
                 "  --stream-wait      at startup, settle the tiers before the first frame (needs --stream)\n"
                 "  --stream-exact     with --stream: the coarse tiers (L2..L4) are generated at full resolution\n"
                 "                     (exact, as M12) instead of approximately (M13e, on by default); --stream-check\n"
                 "                     and --verify run exact in any case; not with --coarse-check\n"
                 "  --stream-fly       the camera flies along +x over 41 frames with non-waiting commits, no settle\n"
                 "                     (chunks stream in and out; the pool compacts in place); use with --verify\n"
                 "                     and --frames 48 (needs --stream; not with --pool-compact 0). At the end one\n"
                 "                     waiting commit with a large compaction budget runs and the run fails if a pool\n"
                 "                     is still above its free-space contract (free > 25 %% of its extent and above its\n"
                 "                     threshold) or if the pools were above it and nothing ever moved\n"
                 "  --stream-check     scripted, 42 frames (implies --stream; --lod-bias is set to --stream-bias):\n"
                 "                     the settled tiers against the policy, the traversal check, the streamed image\n"
                 "                     against the resident world (--scene-size up to 2048), a fly across the\n"
                 "                     terrain and a settle; mutually exclusive with the other checks\n"
                 "  --coarse-check     scripted, 2 frames (implies --stream; --lod-bias is set to --stream-bias):\n"
                 "                     the streamed world with coarse generation against the same source generated\n"
                 "                     exactly, both settled at the start camera and rendered on the CPU; the mean\n"
                 "                     per-channel difference and the fraction of pixels above a threshold must be\n"
                 "                     within the tolerances; mutually exclusive with the other checks\n"
                 "  --log-gpu-timings  at exit, log the smoothed GPU time of each pass and the total\n"
                 "                     (nothing when timestamps are not supported)\n"
                 "  --backend compute|hw|auto  ray tracing backend (default auto): hw = hardware ray queries\n"
                 "                     on the TLAS, auto = hw on NVIDIA RTX GPUs, compute elsewhere (Intel Arc\n"
                 "                     until benchmarked); hw without hardware RT renders\n"
                 "                     with compute (a check run skips with exit code 77); F9 toggles in the window\n"
                 "  --backend-check F  F frames (8..256; needs --render-size; not with --backend) with compute,\n"
                 "                     then F with hw: the visibility of each last frame compared per pixel\n"
                 "                     (0.1 %% may differ), the primary pass GPU time of each, and the --verify\n"
                 "                     check on the hw frame\n"
                 "  --hw-expect coarse,objects  with --verify (or --backend-check) and --backend hw: the run\n"
                 "                     fails unless the hardware scene has coarse boxes and a verified hit in a\n"
                 "                     LOD cell larger than 16 (coarse), or object instances and a verified hit\n"
                 "                     on an object (objects); or, over the whole run, TLAS updates and a periodic\n"
                 "                     TLAS rebuild (updates: refit; every 64th update of a slot) or a BLAS compacted (compaction);\n"
                 "                     repeatable\n"
                 "  --hw-compact-min KiB  the least saving (0..1048576 KiB) that makes the hw scene compact a BLAS; default\n"
                 "                     max(10 %% of the BLAS, 4 KiB); 0 = whenever not larger (lavapipe does not shrink BLASes,\n"
                 "                     so --hw-expect compaction needs 0 there)\n"
                 "  --verify, --pt-reference, --temporal-check, --denoise-check, --taa-check, the\n"
                 "                     --cache-* checks, --stability-check, --lod-check, --edit-check,\n"
                 "                     --object-check, --physics-check, --water-check, --backend-check and\n"
                 "                     --stream-check and --coarse-check are mutually exclusive\n"
                 "  --benchmark NAME|all  M14a benchmark suite (docs/PLAN.md section 8): fixed scenes along fixed camera\n"
                 "                     paths with the full frame (path view, 1 spp, --bounces, denoiser, light cache,\n"
                 "                     vsync off, validation off unless --validation); scenarios terrain_large,\n"
                 "                     models_400, unique_4m, materials, water, objects and edit (the edit latency of a\n"
                 "                     10 k-voxel edit). Per-frame CPU/GPU/per-pass times, unique voxels, steps per ray\n"
                 "                     and memory go to a JSON file with a summary against the section 1 targets\n"
                 "                     (exit 0 even when a target fails). Scene options are the scenario's;\n"
                 "                     --render-size (default 1280x720; unique_4m 3840x2160), --backend, --bounces,\n"
                 "                     --lod ... are yours. Not with a check mode, --verify or --frames\n"
                 "  --bench-out PATH   the JSON result (default bench-<name>.json)\n"
                 "  --bench-frames N   measured frames per camera path (1..100000, default 300)\n"
                 "  --bench-warmup N   frames before the path starts (0..10000, default 16)\n"
                 "  --screenshot PATH  with --benchmark: the last frame of each scenario, as PATH with -<scenario> before\n"
                 "                     the extension (a debug aid: --bench-frames 1 shows the path's start)\n"
                 "  --bench-terrain-size N  the scene size of terrain_large (1024..%u, multiple of 64, default 16384 =\n"
                 "                     41 m; 32768 = 82 m settles ~4x slower: minutes on a few cores)\n"
                 "  --bench-small      small scenes and render size (96x54): a smoke run, not a measurement\n"
                 "  --bench-content DIR  the models of models_400 (default: tests/data/content of the source tree)\n"
                 "  --help             print this message and exit\n",
                 kMaxDimension, kMaxDimension, kMaxDimension,
                 static_cast<unsigned long long>(kMaxRenderPixels), kMaxStreamSceneSize, kMinExposure,
                 kMaxExposure, kVerifyFrames, kMaxDimension, kVerifyFrames, kMaxBounces,
                 kMaxPtSamples, kMaxHistory, kMaxPtSamples, kMaxPtSamples, kTemporalMoveFrame,
                 kTemporalDefaultFrames, kTemporalMinFrames, kDenoiseMinFrames, kDenoiseMaxFrames,
                 kTaaCheckTurnFrame, kTaaCheckFrames, kTaaCheckMinFrames, kMaxStreamSceneSize);
}

// The next argument is the value of `flag`. A value may not start with "--": a missing value is
// reported rather than swallowing the next option.
const char* takeValue(int argc, char** argv, int& i) {
    const char* flag = argv[i];
    if (i + 1 >= argc || std::strncmp(argv[i + 1], "--", 2) == 0)
        usageError(std::string(flag) + " requires a value");
    ++i;
    return argv[i];
}

// Formats a number for messages (%g keeps -90 as "-90" and 0.115 as "0.115").
std::string formatG(double value) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", value);
    return buf;
}

double parseExposure(const char* flag, const char* value) {
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || errno == ERANGE || !(parsed >= kMinExposure && parsed <= kMaxExposure))
        usageError(std::string(flag) + " must be between " + formatG(kMinExposure) + " and " +
                   formatG(kMaxExposure) + ", got '" + value + "'");
    return parsed;
}

uint32_t parseUnsigned(const char* flag, const char* value, uint32_t minValue, uint32_t maxValue) {
    if (value[0] < '0' || value[0] > '9')
        usageError(std::string(flag) + " expects a non-negative number, got '" + value + "'");
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || errno == ERANGE || parsed < minValue || parsed > maxValue)
        usageError(std::string(flag) + " must be between " + std::to_string(minValue) + " and " +
                   std::to_string(maxValue) + ", got '" + value + "'");
    return static_cast<uint32_t>(parsed);
}

// `name` names the option or its part in the message, e.g. "--sun elevation".
double parseReal(const std::string& name, const char* value, double minValue, double maxValue) {
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || errno == ERANGE || !std::isfinite(parsed))
        usageError(name + " must be a number, got '" + value + "'");
    if (parsed < minValue || parsed > maxValue)
        usageError(name + " must be between " + formatG(minValue) + " and " + formatG(maxValue) +
                   ", got '" + value + "'");
    return parsed;
}

// --denoise and --taa: exactly "on" or "off".
bool parseOnOff(const char* flag, const char* value) {
    if (std::strcmp(value, "on") == 0) return true;
    if (std::strcmp(value, "off") == 0) return false;
    usageError(std::string(flag) + " expects on or off, got '" + value + "'");
}

// --backend: compute, hw or auto (M11).
BackendOption parseBackend(const char* flag, const char* value) {
    if (std::strcmp(value, "compute") == 0) return BackendOption::Compute;
    if (std::strcmp(value, "hw") == 0) return BackendOption::Hardware;
    if (std::strcmp(value, "auto") == 0) return BackendOption::Auto;
    usageError(std::string(flag) + " expects compute, hw or auto, got '" + value + "'");
}

// --hw-expect coarse|objects|updates|compaction, a comma list (the option may repeat). Returns the HwExpect bits.
uint32_t parseHwExpect(const char* flag, const char* value, uint32_t current) {
    uint32_t bits = current;
    const std::string list(value);
    size_t begin = 0;
    while (begin <= list.size()) {
        size_t end = list.find(',', begin);
        if (end == std::string::npos) end = list.size();
        const std::string token = list.substr(begin, end - begin);
        if (token == "coarse") bits |= kHwExpectCoarse;
        else if (token == "objects") bits |= kHwExpectObjects;
        else if (token == "updates") bits |= kHwExpectUpdates;
        else if (token == "compaction") bits |= kHwExpectCompaction;
        else usageError(std::string(flag) + " expects coarse, objects, updates or compaction, got '" + token + "'");
        begin = end + 1;
    }
    return bits;
}

// Half float (binary16) to float, for the RGBA16F hdr readback of --denoise-check.
float halfToFloat(uint16_t h) {
    const float sign = (h & 0x8000u) != 0 ? -1.0f : 1.0f;
    const uint32_t exponent = (h >> 10) & 0x1Fu;
    const uint32_t mantissa = h & 0x3FFu;
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    if (exponent == 0x1Fu)
        return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(static_cast<float>(1024u + mantissa), static_cast<int>(exponent) - 25);
}

// Rotates a direction by 90 degrees about the y axis (the sun azimuth turned by 90 degrees).
vec3 turnSunQuarter(vec3 d) { return vec3(d.z, d.y, -d.x); }

// Unit direction towards the sun: azimuth 0 = +z, 90 = +x; elevation above the horizon.
vec3 sunDirection(double azimuthDeg, double elevationDeg) {
    const double az = azimuthDeg * kDegToRad;
    const double el = elevationDeg * kDegToRad;
    return vec3(static_cast<float>(std::cos(el) * std::sin(az)), static_cast<float>(std::sin(el)),
                static_cast<float>(std::cos(el) * std::cos(az)));
}

FrameSync createFrameSync(VkDevice device, uint32_t queueFamily) {
    FrameSync frame;

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamily;
    TV_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &frame.pool));

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = frame.pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    TV_VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &frame.cmd));

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    TV_VK_CHECK(vkCreateSemaphore(device, &semInfo, nullptr, &frame.imageAvailable));

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    TV_VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &frame.inFlight));

    return frame;
}

// Everything the overlay shows that is not in DebugText's own layout.
// M8: what one frame's world commit and GPU update did (overlay, --edit-check).
struct CommitRecord {
    bool valid = false;
    uint32_t chunksRebuilt = 0;
    uint32_t chunksPending = 0;
    double commitMs = 0.0;   // World::commit
    double updateMs = 0.0;   // GpuVoxelScene::recordUpdate (or the whole upload)
    uint64_t bytes = 0;      // bytes of the ranges written, less the pool compaction's
    uint64_t compactBytes = 0; // M14d: bytes the pool compaction added to the ranges (World::CommitResult)
    double compactMs = 0.0;  // M14d: CPU time of the compaction (not in commitMs)
    bool inPlace = true;     // false: the whole world was uploaded (a grown array or staging overflow)
};

struct OverlayInfo {
    const Context& context;
    VkExtent2D window;
    VkExtent2D render;
    double frameMs;
    double fps;
    const GpuProfiler& profiler;
    const MemoryStats& memory;
    uint32_t barriers;
    const PipelineManager& pipelines;
    const std::string& sceneDescription;
    uint64_t voxels;
    uint64_t nodes;
    uint64_t gpuSceneBytes;
    const VoxelFrameStats& stats;
    bool counting;
    DebugView view;
    const Camera& camera;
    uint32_t pathSamples;    // renderer.accumulatedSamples()
    uint32_t pathMaxSamples; // --spp (0 = no limit)
    bool denoise;            // denoiser on for this frame (F5 / --denoise)
    bool taa;                // TAA on for this frame (F6 / --taa)
    uint32_t historyCap;     // --history N
    const LightCacheStats& cache; // renderer.cacheStats()
    bool cacheOn;            // the cache is used for this frame
    bool cacheDetect;        // --cache-detect
    bool lodOn;              // level of detail is used for this frame
    float lodBias;           // --lod-bias
    bool editing;            // the interactive edit tools are on (not in a scripted check)
    uint32_t brushRadius;    // --brush-radius
    const CommitRecord& lastCommit; // the last commit that changed the scene
    uint32_t chunksInFlight;  // worker jobs running (the last commit)
    uint32_t chunksPending;   // dirty chunks not yet submitted (the last commit)
    uint32_t objectCount;     // M8: demo objects in the scene (0 = none)
    bool objectsStill;        // --objects-still
    bool physics;             // M9: --physics (the bodies line)
    uint32_t bodiesAwake;     // awake bodies after the last step
    uint32_t bodiesTotal;     // bodies in the scene
    uint32_t contacts;        // contacts of the last step's last substep
    double stepMs;            // wall time of the last physics step
    bool physicsPaused;       // P (interactive): bodies and water
    bool water;               // M10: --water (the water line)
    bool waterFrozen;         // --water-still
    double waterVolume0;      // the volume after the flood
    double waterVolume;       // this frame's volume
    float waterWave;          // this frame's max wave height (|level - rest|)
    uint32_t waterSubsteps;   // substeps of the last water step
    double waterStepMs;       // wall time of the last water step
    bool hullOn;              // the hull (B)
    TraceBackend backend;     // M11: the backend of this frame (renderer.lastBackend())
    bool hwAvailable;         // hardwareRtAvailable()
    HwSceneStats hw;          // renderer.hwStats()
    bool streaming;           // M12: --stream (the stream lines)
    voxel::World::StreamStats stream; // M12: the world's streamStats() (when streaming)
};

// M12: a voxel count for the overlay (1.07 G, 12.5 M, 3.2 k, or the plain number).
std::string voxelCountText(uint64_t n) {
    char buffer[32];
    if (n >= 1000000000ull)
        std::snprintf(buffer, sizeof buffer, "%.2f G", static_cast<double>(n) / 1e9);
    else if (n >= 1000000ull)
        std::snprintf(buffer, sizeof buffer, "%.2f M", static_cast<double>(n) / 1e6);
    else if (n >= 1000ull)
        std::snprintf(buffer, sizeof buffer, "%.1f k", static_cast<double>(n) / 1e3);
    else
        std::snprintf(buffer, sizeof buffer, "%llu", static_cast<unsigned long long>(n));
    return buffer;
}

// Writes this frame's overlay grid. Rows are assigned in order; the layout never depends on
// the timing values, so lines do not jump around.
void buildOverlay(DebugText& text, const OverlayInfo& o) {
    text.clear();
    text.setBackground(true); // dark box behind every overlay cell, for readability over HDR
    uint32_t row = 0;
    text.print(1, row++, DebugText::Yellow, "TruVoxel M6 - light cache");
    text.print(1, row++, DebugText::White, "device: %s", o.context.properties().deviceName);
    text.print(1, row++, DebugText::White, "window: %ux%u  render: %ux%u", o.window.width,
               o.window.height, o.render.width, o.render.height);
    text.print(1, row++, DebugText::Green, "frame: %.2f ms (cpu)  %.1f fps", o.frameMs, o.fps);

    if (o.profiler.supported()) {
        text.print(1, row++, DebugText::Green, "gpu total: %.3f ms", o.profiler.totalMs());
        for (const GpuTiming& timing : o.profiler.timings()) {
            text.print(3 + 2 * timing.depth, row++, DebugText::Cyan, "%s: %.3f ms",
                       timing.name.c_str(), timing.smoothedMs);
        }
    } else {
        text.print(1, row++, DebugText::Grey, "gpu timestamps: not supported");
    }

    text.print(1, row++, DebugText::White, "scene: %s", o.sceneDescription.c_str());
    text.print(1, row++, DebugText::White,
               "stored voxels: %llu  live nodes: %llu  GPU scene: %.1f MiB",
               static_cast<unsigned long long>(o.voxels), static_cast<unsigned long long>(o.nodes),
               static_cast<double>(o.gpuSceneBytes) / kMiB);
    // M12: the streamed world's tiers (Full, L2, L3, L4 chunks), the pending requests, the retained full
    // trees, the content (every committed chunk's voxels, whatever its tier) and the GPU scene.
    if (o.streaming) {
        const voxel::World::StreamStats& s = o.stream;
        text.print(1, row++, DebugText::Cyan,
                   "stream: Full %u  L2 %u  L3 %u  L4 %u chunks  pending %u  retained %u (%.1f MiB)  generated %llu",
                   s.chunks[1], s.chunks[2], s.chunks[3], s.chunks[4], s.requestsPending, s.retained,
                   static_cast<double>(s.retainedBytes) / kMiB, static_cast<unsigned long long>(s.generated));
        text.print(1, row++, DebugText::Cyan, "content: %s voxels  GPU scene: %.1f MiB (streamed)",
                   voxelCountText(s.contentVoxels).c_str(), static_cast<double>(o.gpuSceneBytes) / kMiB);
        // M14d: the chunks' GPU bytes (nodes + LOD + attributes + records, what the budget counts) against the
        // stream memory budget, and what the policy did to meet it.
        if (s.budget.bytes != 0)
            text.print(1, row++, s.budget.limited ? DebugText::Yellow : DebugText::Cyan,
                       "stream memory: %.1f of %.1f MiB (reserved %.1f)%s  coarsened %u  dropped %u",
                       static_cast<double>(s.gpuBytes) / kMiB, static_cast<double>(s.budget.bytes) / kMiB,
                       static_cast<double>(s.reservedBytes) / kMiB,
                       s.budget.exceeded ? "  OVER" : (s.budget.limited ? "  limited" : ""), s.budget.coarsened,
                       s.budget.dropped);
        else
            text.print(1, row++, DebugText::Cyan, "stream memory: %.1f MiB (reserved %.1f), no budget",
                       static_cast<double>(s.gpuBytes) / kMiB, static_cast<double>(s.reservedBytes) / kMiB);
        // M14d: the pools' free bytes between blocks, the bytes compaction moved and the arrays' capacity.
        text.print(1, row++, DebugText::Cyan, "pool: free %.1f MiB  compacted %.1f MiB moved  capacity %.1f MiB",
                   static_cast<double>(s.freeBytes) / kMiB, static_cast<double>(s.compactMovedBytes) / kMiB,
                   static_cast<double>(s.capacityBytes) / kMiB);
    }
    // M11: the backend of this frame and, for hardware, the hardware scene (render/hw_scene.hpp).
    if (o.backend == TraceBackend::Hardware) {
        text.print(1, row++, DebugText::Green, "backend: hardware ray queries (F9)");
        text.print(1, row++, DebugText::White,
                   "hw: chunk BLASes %u  fine boxes %u  coarse boxes %u  instances %u  BLAS built last frame %u  "
                   "%.1f MB (device %.1f, host %.1f)",
                   o.hw.chunkBlases, o.hw.fineBoxes, o.hw.coarseBoxes, o.hw.instances, o.hw.blasBuiltLastFrame,
                   static_cast<double>(o.hw.bytes) / kMiB, static_cast<double>(o.hw.deviceLocalBytes) / kMiB,
                   static_cast<double>(o.hw.hostVisibleBytes) / kMiB);
        text.print(1, row++, DebugText::White,
                   "hw accel: TLAS %s (updates %llu, builds %llu)  BLAS compacted %llu (-%.1f MB)  prims %llu/%llu boxes",
                   o.hw.tlasUpdatesLastFrame != 0 ? "update" : "build",
                   static_cast<unsigned long long>(o.hw.tlasUpdatesTotal),
                   static_cast<unsigned long long>(o.hw.tlasBuildsTotal),
                   static_cast<unsigned long long>(o.hw.blasCompactedTotal),
                   static_cast<double>(o.hw.compactionBytesSaved) / kMiB,
                   static_cast<unsigned long long>(o.hw.primsUsedBoxes),
                   static_cast<unsigned long long>(o.hw.primsCapacityBoxes));
    } else if (o.hwAvailable) {
        text.print(1, row++, DebugText::White, "backend: compute traversal (F9: hardware ray queries)");
    } else {
        text.print(1, row++, DebugText::Grey, "backend: compute traversal (hardware ray tracing not available)");
    }

    if (o.editing) {
        text.print(1, row++, DebugText::White,
                   "edit: brush radius %u voxels (LMB erase, RMB place, --brush-radius)", o.brushRadius);
        text.print(1, row++, DebugText::White, "chunks in flight %u  pending %u", o.chunksInFlight,
                   o.chunksPending);
        if (o.lastCommit.valid) {
            text.print(1, row++, DebugText::Cyan,
                       "last edit: %u chunks rebuilt (%u pending)  commit %.2f ms  update %.2f ms  "
                       "%.1f KiB %s", o.lastCommit.chunksRebuilt, o.lastCommit.chunksPending,
                       o.lastCommit.commitMs, o.lastCommit.updateMs,
                       static_cast<double>(o.lastCommit.bytes) / 1024.0,
                       o.lastCommit.inPlace ? "in place" : "whole upload");
        } else {
            text.print(1, row++, DebugText::Grey, "last edit: none yet");
        }
    }

    if (!o.counting) {
        text.print(1, row++, DebugText::Grey, "unique visible voxels: off (Tab)");
    } else if (!o.stats.valid) {
        text.print(1, row++, DebugText::Grey, "unique visible voxels: pending");
    } else {
        text.print(1, row++, DebugText::Green,
                   "unique visible voxels: %u  (frame %llu, hit pixels %u of %llu)",
                   o.stats.uniqueVoxels, static_cast<unsigned long long>(o.stats.frameNumber),
                   o.stats.hitPixels, static_cast<unsigned long long>(o.stats.width) * o.stats.height);
        text.print(1, row++, DebugText::White, "traversal steps: avg %.2f  max %u",
                   o.stats.averageSteps, o.stats.maxSteps);
        if (o.stats.hashOverflow > 0) {
            text.print(1, row++, DebugText::Red,
                       "hash set overflow: %u inserts dropped (unique count is a lower bound)",
                       o.stats.hashOverflow);
        }
    }

    text.print(1, row++, DebugText::White, "view: %s", debugViewName(o.view));
    text.print(1, row++, DebugText::White,
               "camera: %.1f %.1f %.1f voxels  (%.3f %.3f %.3f m)", o.camera.position.x,
               o.camera.position.y, o.camera.position.z, o.camera.position.x * kMetresPerVoxel,
               o.camera.position.y * kMetresPerVoxel, o.camera.position.z * kMetresPerVoxel);
    text.print(1, row++, DebugText::White, "yaw %.1f deg  pitch %.1f deg",
               o.camera.yaw * kRadToDeg, o.camera.pitch * kRadToDeg);
    if (o.view == DebugView::PathTraced) {
        if (o.pathMaxSamples > 0)
            text.print(1, row++, DebugText::Green, "path traced: %u spp  (max %u)", o.pathSamples,
                       o.pathMaxSamples);
        else
            text.print(1, row++, DebugText::Green, "path traced: %u spp", o.pathSamples);
    } else {
        text.print(1, row++, DebugText::Grey, "path traced: not in this view (key 8)");
    }

    text.print(1, row++, DebugText::White, "memory: %.1f MiB used / %.1f MiB reserved",
               static_cast<double>(o.memory.usedBytes) / kMiB,
               static_cast<double>(o.memory.reservedBytes) / kMiB);
    text.print(1, row++, DebugText::White, "blocks: %u  allocations: %u (dedicated %u)",
               o.memory.blockCount, o.memory.allocationCount, o.memory.dedicatedCount);
    text.print(1, row++, DebugText::White, "render graph barriers (last frame): %u", o.barriers);

    const bool reload = o.pipelines.hotReloadEnabled();
    text.print(1, row++, reload ? DebugText::Green : DebugText::Grey, "hot reload: %s",
               reload ? "on" : "off");
    if (!o.pipelines.hotReloadStatus().empty())
        text.print(1, row++, DebugText::Yellow, "reload status: %s",
                   o.pipelines.hotReloadStatus().c_str());

    text.print(1, row++, o.denoise ? DebugText::Green : DebugText::Grey,
               "denoise: %s (F5)  taa: %s (F6)  history cap: %u (--history)", o.denoise ? "on" : "off",
               o.taa ? "on" : "off", o.historyCap);
    if (o.cacheOn) {
        if (!o.cache.valid) {
            text.print(1, row++, DebugText::Grey, "light cache: pending (F7 toggles)");
        } else {
            // Dropped list appends (a list was full): shown on the line only when non-zero.
            char droppedText[64] = "";
            if (o.cache.visibleDropped != 0 || o.cache.carryDropped != 0)
                std::snprintf(droppedText, sizeof droppedText, "  dropped visible %u carry %u",
                              o.cache.visibleDropped, o.cache.carryDropped);
            text.print(1, row++, DebugText::Green,
                       "light cache: %u / %u live  visible %u  spe %u  resets %u  insert failures %u  "
                       "rebuilds %u  (detect %s, F7)%s",
                       o.cache.liveCount, o.cache.capacity, o.cache.visibleCount,
                       o.cache.samplesPerEntry, o.cache.resets,
                       o.cache.insertFailed, o.cache.rebuilds, o.cacheDetect ? "on" : "off",
                       droppedText);
        }
    } else {
        text.print(1, row++, DebugText::Grey, "light cache: off (F7)");
    }
    if (o.lodOn)
        text.print(1, row++, DebugText::Green, "lod: on (bias %.2f, F8)", static_cast<double>(o.lodBias));
    else
        text.print(1, row++, DebugText::Grey, "lod: off (F8)");
    if (o.objectCount != 0)
        text.print(1, row++, DebugText::Green, "objects: %u (%s)", o.objectCount,
                   o.objectsStill ? "still" : "moving");
    if (o.physics)
        text.print(1, row++, o.physicsPaused ? DebugText::Grey : DebugText::Green,
                   "bodies: %u awake / %u (%s)  contacts %u  step %.2f ms", o.bodiesAwake, o.bodiesTotal,
                   o.physicsPaused ? "paused" : "running", o.contacts, o.stepMs);
    if (o.water) {
        const double drift = o.waterVolume0 > 0.0 ? (o.waterVolume - o.waterVolume0) / o.waterVolume0 : 0.0;
        text.print(1, row++, (o.physicsPaused || o.waterFrozen) ? DebugText::Grey : DebugText::Green,
                   "water: volume %.0f (drift %.4f%%), max wave %.2f, substeps %u, step %.2f ms%s",
                   o.waterVolume, 100.0 * drift, static_cast<double>(o.waterWave), o.waterSubsteps,
                   o.waterStepMs, o.waterFrozen ? " (still)" : "");
        text.print(1, row++, o.hullOn ? DebugText::Green : DebugText::Grey, "hull: %s (B)",
                   o.hullOn ? "on" : "off");
    }
    text.print(1, row++, DebugText::Grey, "WASD move  Q/E down/up  Shift fast  Ctrl slow  click to capture mouse (look, edit)");
    text.print(1, row++, DebugText::Grey, "1-9, 0 view  Tab count  F1 overlay  F5 denoise  F6 TAA  F7 cache  F8 LOD  F9 backend  O spawn  P pause  B hull  Esc release mouse / quit");

    text.setBackground(false);
}

// M8 editing helpers.
// --edit-check edit k: what was applied and how its frame's commit went.
struct EditCheckRecord {
    CommitRecord commit;     // summed over the frames until the world was clean
    uint32_t frames = 0;     // frames from the edit to a clean world (inclusive)
    double integrateMs = 0.0; // main-thread integrate time of those commits
    bool settled = false;    // the world became clean within kEditCheckMaxSettle frames
    bool hit = false;        // the aim ray met a surface
    bool place = false;
    uint32_t radius = 0;
    vec3 centre{};
};

// The ray through the screen point (nx, ny) in [-1, 1]^2 (0, 0 = screen centre) of the camera.
voxel::Ray screenRay(const Camera& camera, float nx, float ny, float aspect) {
    const float tanHalf = std::tan(camera.verticalFov * 0.5f);
    const vec3 dir = camera.forward() + camera.right() * (nx * tanHalf * aspect) +
                     camera.up() * (ny * tanHalf);
    return voxel::Ray{camera.position, normalize(dir)};
}

// First solid voxel the ray meets in the committed world. lod: the LOD view of a world with
// truncated chunks (M12 streaming: pickTruncatedView); null = the plain traversal.
voxel::RayHit pickVoxel(const voxel::World& target, const voxel::Ray& ray,
                        const voxel::LodView* lod = nullptr) {
    return voxel::raycast(target.view(), ray, std::numeric_limits<float>::infinity(), lod);
}

// Brush centre for a hit: the hit point (erase), or one radius off the hit face (place).
vec3 brushCentre(const voxel::Ray& ray, const voxel::RayHit& hit, bool place, float radius) {
    const vec3 point = ray.origin + ray.direction * hit.t;
    if (!place) return point;
    const vec3 normal(static_cast<float>(hit.normal.x), static_cast<float>(hit.normal.y),
                      static_cast<float>(hit.normal.z));
    return point + normal * radius;
}

void brushEdit(voxel::World& target, vec3 centre, float radius, bool place) {
    if (place) {
        voxel::VoxelAttr stone{};
        stone.material = world::kStone;
        target.fillSphere(centre, radius, stone);
    } else {
        target.eraseSphere(centre, radius);
    }
}

// Distance from c to the nearest chunk plane (a multiple of voxel::kChunkSize on some axis).
float chunkPlaneDistance(vec3 c) {
    auto distance = [](float v) {
        const float size = static_cast<float>(voxel::kChunkSize);
        return std::abs(v - std::round(v / size) * size);
    };
    return std::min({distance(c.x), distance(c.y), distance(c.z)});
}

// Interactive brush: erase (left) or place (right) at the voxel under the screen centre. Returns
// false when nothing was hit; otherwise [lo, hi) is the box the sphere covers (M9 detaches there).
bool brushAtCentre(voxel::World& target, const Camera& camera, uint32_t radius, bool place,
                   ivec3& lo, ivec3& hi, const voxel::LodView* lod = nullptr) {
    const voxel::Ray ray = screenRay(camera, 0.0f, 0.0f, 1.0f);
    const voxel::RayHit hit = pickVoxel(target, ray, lod);
    if (!hit.hit) return false;
    const float r = static_cast<float>(radius);
    const vec3 centre = brushCentre(ray, hit, place, r);
    brushEdit(target, centre, r, place);
    lo = ivec3(static_cast<int32_t>(std::floor(centre.x - r)), static_cast<int32_t>(std::floor(centre.y - r)),
               static_cast<int32_t>(std::floor(centre.z - r)));
    hi = ivec3(static_cast<int32_t>(std::ceil(centre.x + r)), static_cast<int32_t>(std::ceil(centre.y + r)),
               static_cast<int32_t>(std::ceil(centre.z + r)));
    return true;
}

// --edit-check edit k, applied before the frame's commit. Its aim is the screen point of the edit;
// when that misses, the screen is searched for a surface. A border edit then searches for a
// surface point whose sphere lies near a chunk plane (the first aim is kept if none is found).
EditCheckRecord scriptedEdit(voxel::World& target, const Camera& camera, float aspect, uint32_t k) {
    EditCheckRecord record;
    record.place = (k % 2) == 1;
    record.radius = kEditCheckRadius[k];
    const float radius = static_cast<float>(record.radius);
    auto aim = [&](float nx, float ny, vec3& centre) {
        const voxel::Ray ray = screenRay(camera, nx, ny, aspect);
        const voxel::RayHit hit = pickVoxel(target, ray);
        if (!hit.hit) return false;
        centre = brushCentre(ray, hit, record.place, radius);
        return true;
    };
    // The first grid point (in order) whose aim is accepted by `accept`; sets centre.
    auto search = [&](vec3& centre, auto accept) {
        for (int j = -kEditSearchSteps; j <= kEditSearchSteps; ++j) {
            for (int i = -kEditSearchSteps; i <= kEditSearchSteps; ++i) {
                vec3 candidate{};
                if (aim(static_cast<float>(i) * kEditSearchStep, static_cast<float>(j) * kEditSearchStep,
                        candidate) &&
                    accept(candidate)) {
                    centre = candidate;
                    return true;
                }
            }
        }
        return false;
    };
    vec3 centre{};
    record.hit = aim(kEditCheckScreen[k][0], kEditCheckScreen[k][1], centre);
    if (!record.hit) {
        record.hit = search(centre, [](vec3) { return true; });
        if (!record.hit) TV_LOG_WARN("edit-check: no surface found for edit %u", k);
    } else if (kEditCheckBorder[k] && chunkPlaneDistance(centre) >= radius * 0.5f) {
        if (!search(centre, [&](vec3 c) { return chunkPlaneDistance(c) < radius * 0.5f; }))
            TV_LOG_WARN("edit-check: no border surface found for edit %u", k);
    }
    record.centre = centre;
    if (record.hit) brushEdit(target, centre, radius, record.place);
    return record;
}

// Bytes a commit writes to the GPU (its ranges of the four scene arrays).
uint64_t rangeBytes(const std::vector<voxel::ElementRange>& ranges, uint64_t elementBytes) {
    uint64_t total = 0;
    for (const voxel::ElementRange& r : ranges) total += static_cast<uint64_t>(r.count) * elementBytes;
    return total;
}
uint64_t commitBytes(const voxel::CommitResult& commit) {
    return rangeBytes(commit.nodes, sizeof(voxel::Node)) + rangeBytes(commit.attrs, sizeof(voxel::VoxelAttr)) +
           rangeBytes(commit.lodNodes, sizeof(voxel::NodeLod)) +
           rangeBytes(commit.lodRecords, sizeof(voxel::LodRecord));
}

// The world's LOD data as LodData (the arrays the GPU reads), for the traversal check.
voxel::LodData worldLodData(const voxel::World& target) {
    voxel::LodData lod;
    lod.nodes.assign(target.lodNodes().begin(), target.lodNodes().end());
    lod.records.assign(target.lodRecords().begin(), target.lodRecords().end());
    return lod;
}

// The LOD data of a tree as GpuVoxelScene::upload builds it (buildLod(tree, lodMaterials(materials))): the CPU
// reference traverses it, so it applies the same LOD scale and detail floor (FrameUniforms::lodMinCell) as the GPU.
voxel::LodData treeLodData(const voxel::VoxelTree& tree, std::span<const GpuMaterial, kMaxMaterials> materials) {
    return voxel::buildLod(tree, lodMaterials(materials));
}

// --edit-check: every edit hit a surface, a border edit rebuilt chunks on both sides of a plane
// (two or more chunks), the world has no uncommitted edits and it validates. Logs each edit.
bool runEditCheck(const voxel::World& target, const std::vector<EditCheckRecord>& records,
                  bool lastFrameRecorded) {
    bool passed = lastFrameRecorded;
    if (!lastFrameRecorded) TV_LOG_ERROR("edit-check: the last frame was not rendered");
    double commitTotal = 0.0;
    uint64_t bytesTotal = 0;
    uint32_t crossing = 0;
    for (uint32_t k = 0; k < records.size(); ++k) {
        const EditCheckRecord& r = records[k];
        TV_LOG_INFO("edit-check: edit %u %s radius %u at (%.1f, %.1f, %.1f): %s; settled in %u frames "
                    "(%s); integrate %.3f ms, commit %.3f ms, update %.3f ms (%s), chunks rebuilt %u, "
                    "%.1f KiB",
                    k, r.place ? "place" : "erase", r.radius, static_cast<double>(r.centre.x),
                    static_cast<double>(r.centre.y), static_cast<double>(r.centre.z),
                    r.hit ? "hit" : "MISS", r.frames, r.settled ? "clean" : "NOT clean", r.integrateMs,
                    r.commit.commitMs, r.commit.updateMs, r.commit.inPlace ? "in place" : "whole upload",
                    r.commit.chunksRebuilt, static_cast<double>(r.commit.bytes) / 1024.0);
        if (!r.hit || !r.settled) passed = false;
        if (r.commit.chunksRebuilt >= 2) ++crossing;
        commitTotal += r.commit.commitMs;
        bytesTotal += r.commit.bytes;
    }
    if (crossing == 0) {
        TV_LOG_ERROR("edit-check: no edit rebuilt chunks on both sides of a chunk plane");
        passed = false;
    }
    if (target.dirty()) {
        TV_LOG_ERROR("edit-check: the world still has uncommitted (dirty) chunks");
        passed = false;
    }
    if (!target.validate()) passed = false;
    TV_LOG_INFO("edit-check: %zu edits, %u across a chunk plane, commit %.3f ms in total, %.1f KiB uploaded",
                records.size(), crossing, commitTotal, static_cast<double>(bytesTotal) / 1024.0);
    TV_LOG_INFO("edit-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// M12 streaming helpers.
// The render height the policy's LOD scale and the frame's use (renderExtent.height).
uint32_t streamRenderHeight(const AppOptions& options, VkExtent2D swapchainExtent) {
    return options.renderWidth != 0 && options.renderHeight != 0 ? options.renderHeight : swapchainExtent.height;
}

// Coarseness rank of a tier: Full 0, L2 1, L3 2, L4 3, Absent 4 (a larger rank is coarser).
int tierRank(voxel::ChunkTier tier) {
    if (tier == voxel::ChunkTier::Absent) return 4;
    return tier == voxel::ChunkTier::Full ? 0 : static_cast<int>(tier) - 1;
}

// Calls fn(chunkMin) for every chunk (a multiple of kChunkSize) that covers the source's bounds.
template <typename Fn>
void forEachChunk(const voxel::ChunkSource& source, Fn&& fn) {
    auto floorChunk = [](int32_t v) {
        const int32_t size = voxel::kChunkSize;
        return v - (((v % size) + size) % size);
    };
    const ivec3 lo = source.boundsMin();
    const ivec3 hi = source.boundsMax();
    for (int32_t z = floorChunk(lo.z); z < hi.z; z += voxel::kChunkSize)
        for (int32_t y = floorChunk(lo.y); y < hi.y; y += voxel::kChunkSize)
            for (int32_t x = floorChunk(lo.x); x < hi.x; x += voxel::kChunkSize)
                fn(ivec3(x, y, z));
}

// M13c: the world detail floor of the run (LodView::minCell, FrameUniforms::lodMinCell, StreamSettings::minCell):
// 2^N voxels for --detail N, 0 (none) without --detail.
int32_t detailMinCell(const AppOptions& options) {
    return options.detail == 0 ? 0 : static_cast<int32_t>(1u << options.detail);
}

// The LOD view a pick through a world needs: null when the world has no truncation and no detail floor (minCell).
// scale: the policy's LOD scale (the truncated groups are leaves at it).
std::optional<voxel::LodView> pickTruncatedView(const voxel::World& target, vec3 camera, float scale, int32_t minCell) {
    if (!target.hasTruncation() && minCell <= 1) return std::nullopt;
    voxel::LodView view;
    view.nodes = target.lodNodes();
    view.camera = camera;
    view.scale = scale;
    view.minCell = minCell;
    view.records = target.lodRecords();
    return view;
}

// M12 --stream-check (a): the committed tier of every chunk with content against the policy at
// (camera, scale), and of every chunk without content against Absent. strict: the tier must be
// StreamPolicy::desiredTier (a policy settled from empty). Otherwise (after a settle at a moved
// camera) the hysteresis band: rank(desired at scale / kStreamHysteresis) <= rank(committed) <=
// rank(desired at scale). Also: no tier request pending and nothing dirty. Logs the counts.
bool checkStreamTiers(const voxel::World& target, const voxel::ChunkSource& source,
                      const voxel::StreamSettings& settings, vec3 camera, float scale, bool strict,
                      const char* label) {
    uint64_t inBounds = 0;
    uint64_t withContent = 0;
    uint64_t mismatches = 0;
    uint64_t absentWrong = 0;
    uint64_t finer = 0;
    uint64_t tooFine = 0; // non-strict: finer than desired at scale / kStreamHysteresis
    std::string first;
    std::string firstFine;
    auto describe = [](ivec3 c, voxel::ChunkTier committed, voxel::ChunkTier want) {
        char text[160];
        std::snprintf(text, sizeof text, "chunk (%d, %d, %d): committed tier %d, policy %d", c.x, c.y, c.z,
                      static_cast<int>(committed), static_cast<int>(want));
        return std::string(text);
    };
    forEachChunk(source, [&](ivec3 c) {
        ++inBounds;
        const voxel::ChunkTier committed = target.chunkTier(c);
        if (!source.mayHaveContent(c)) {
            if (committed != voxel::ChunkTier::Absent) {
                if (++absentWrong == 1) first = describe(c, committed, voxel::ChunkTier::Absent);
            }
            return;
        }
        ++withContent;
        const voxel::ChunkTier desired = voxel::StreamPolicy::desiredTier(c, camera, scale, settings, true);
        if (strict) {
            if (committed != desired && ++mismatches == 1) first = describe(c, committed, desired);
            return;
        }
        // The band: never coarser than desired at scale, never finer than desired at scale / H.
        const voxel::ChunkTier finest =
            voxel::StreamPolicy::desiredTier(c, camera, scale / voxel::kStreamHysteresis, settings, true);
        if (tierRank(committed) > tierRank(desired)) {
            if (++mismatches == 1) first = describe(c, committed, desired);
        } else if (tierRank(committed) < tierRank(finest)) {
            if (++tooFine == 1) firstFine = describe(c, committed, finest);
        }
        if (tierRank(committed) < tierRank(desired)) ++finer;
    });
    const voxel::World::StreamStats stats = target.streamStats();
    TV_LOG_INFO("%s: %llu chunks with content of %llu in bounds; tiers Full %u, L2 %u, L3 %u, L4 %u; "
                "retained %u (%.1f MiB); generated %llu; content %llu voxels%s",
                label, static_cast<unsigned long long>(withContent), static_cast<unsigned long long>(inBounds),
                stats.chunks[1], stats.chunks[2], stats.chunks[3], stats.chunks[4], stats.retained,
                static_cast<double>(stats.retainedBytes) / kMiB, static_cast<unsigned long long>(stats.generated),
                static_cast<unsigned long long>(stats.contentVoxels),
                strict ? "" : (" (finer than the policy within the band: " + std::to_string(finer) + ")").c_str());
    bool passed = true;
    if (mismatches != 0) {
        TV_LOG_ERROR("%s: %llu chunks %s the policy; first: %s", label, static_cast<unsigned long long>(mismatches),
                     strict ? "differ from" : "are coarser than desired at the scale of", first.c_str());
        passed = false;
    }
    if (tooFine != 0) {
        TV_LOG_ERROR("%s: %llu chunks are finer than desired at scale / kStreamHysteresis; first: %s", label,
                     static_cast<unsigned long long>(tooFine), firstFine.c_str());
        passed = false;
    }
    if (absentWrong != 0) {
        TV_LOG_ERROR("%s: %llu chunks without content are resident; first: %s", label,
                     static_cast<unsigned long long>(absentWrong), first.c_str());
        passed = false;
    }
    if (stats.requestsPending != 0 || target.dirty()) {
        TV_LOG_ERROR("%s: the world is not settled (%u requests pending, dirty %d)", label, stats.requestsPending,
                     target.dirty() ? 1 : 0);
        passed = false;
    }
    return passed;
}

// M12 --stream-check (b): CPU primary rays on a kStreamRaysX x kStreamRaysY grid from `camera`, the
// streamed world against the resident world of the same scene (fullTree, World::fromTree), LOD on at
// `scale`. Hit, t, voxel, lodLevel, normal and the record content (or the attribute for a voxel)
// must match; up to kStreamExactLimit of the rays may differ (grazing); at least 1 % must hit.
// The hits are bucketed by the committed tier of the chunk containing the hit: every tier with a hit
// must have at least kStreamTierHits of them, so the Full, L2, L3 and L4 chunks in view are each
// compared, not only the most common one.
bool checkStreamExact(const voxel::World& streamed, const voxel::VoxelTree& fullTree,
                      std::span<const voxel::LodMaterial> lodMats, const Camera& camera, float scale,
                      uint32_t workers, int32_t minCell) {
    const voxel::World full = voxel::World::fromTree(fullTree, lodMats, workers);
    const voxel::TreeView fullView = full.view();
    const voxel::TreeView streamView = streamed.view();
    // minCell: the detail floor (M13c), the same on both sides.
    const voxel::LodView fullLod{full.lodNodes(), camera.position, scale, minCell, full.lodRecords()};
    const voxel::LodView streamLod{streamed.lodNodes(), camera.position, scale, minCell, streamed.lodRecords()};
    const float aspect = static_cast<float>(kStreamRaysX) / static_cast<float>(kStreamRaysY);
    const float inf = std::numeric_limits<float>::infinity();
    auto sameRecord = [](const voxel::LodRecord& a, const voxel::LodRecord& b) {
        return a.albedo == b.albedo && a.emission == b.emission && a.normalMaterial == b.normalMaterial;
    };
    uint64_t rays = 0;
    uint64_t hitsFull = 0;
    uint64_t mismatches = 0;
    uint64_t hitsByTier[5] = {}; // resident hits by the streamed chunk's tier (index = ChunkTier)
    std::string first;
    for (uint32_t y = 0; y < kStreamRaysY; ++y) {
        for (uint32_t x = 0; x < kStreamRaysX; ++x) {
            const float nx = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(kStreamRaysX) - 1.0f;
            const float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(kStreamRaysY);
            const voxel::Ray ray = screenRay(camera, nx, ny, aspect);
            const voxel::RayHit a = voxel::raycast(fullView, ray, inf, &fullLod);
            const voxel::RayHit b = voxel::raycast(streamView, ray, inf, &streamLod);
            ++rays;
            if (a.hit) {
                ++hitsFull;
                // The chunk containing the hit (chunks are 256-aligned; a hit cell lies in one chunk).
                const ivec3 chunk{a.voxel.x & ~(voxel::kChunkSize - 1), a.voxel.y & ~(voxel::kChunkSize - 1),
                                  a.voxel.z & ~(voxel::kChunkSize - 1)};
                ++hitsByTier[static_cast<size_t>(streamed.chunkTier(chunk))];
            }
            bool same = a.hit == b.hit;
            if (same && a.hit) {
                const float tol = 1e-4f * std::max(1.0f, a.t);
                same = a.voxel == b.voxel && a.lodLevel == b.lodLevel && a.normal == b.normal &&
                       std::abs(a.t - b.t) <= tol;
                if (same) {
                    same = a.lodLevel == 0
                               ? a.attr == b.attr
                               : sameRecord(full.lodRecords()[a.lodRecord], streamed.lodRecords()[b.lodRecord]);
                }
            }
            if (!same && ++mismatches == 1) {
                char text[200];
                std::snprintf(text, sizeof text, "pixel (%u, %u): resident hit %d t %.4f cell (%d, %d, %d) level %u; "
                              "streamed hit %d t %.4f cell (%d, %d, %d) level %u",
                              x, y, a.hit ? 1 : 0, static_cast<double>(a.t), a.voxel.x, a.voxel.y, a.voxel.z,
                              a.lodLevel, b.hit ? 1 : 0, static_cast<double>(b.t), b.voxel.x, b.voxel.y,
                              b.voxel.z, b.lodLevel);
                first = text;
            }
        }
    }
    const double fraction = static_cast<double>(mismatches) / static_cast<double>(rays);
    TV_LOG_INFO("stream-check (b): %llu primary rays, %llu hit the resident world, %llu differ (%.4f %%); "
                "hits Full %llu, L2 %llu, L3 %llu, L4 %llu",
                static_cast<unsigned long long>(rays), static_cast<unsigned long long>(hitsFull),
                static_cast<unsigned long long>(mismatches), 100.0 * fraction,
                static_cast<unsigned long long>(hitsByTier[1]), static_cast<unsigned long long>(hitsByTier[2]),
                static_cast<unsigned long long>(hitsByTier[3]), static_cast<unsigned long long>(hitsByTier[4]));
    // Every tier present in the view (a hit in it) needs enough hits for its comparison to mean something.
    bool tiersCovered = true;
    for (size_t tier = 1; tier <= 4; ++tier) {
        if (hitsByTier[tier] == 0 || hitsByTier[tier] >= kStreamTierHits) continue;
        TV_LOG_ERROR("stream-check (b): tier %zu has only %llu hits (at least %llu needed)", tier,
                     static_cast<unsigned long long>(hitsByTier[tier]),
                     static_cast<unsigned long long>(kStreamTierHits));
        tiersCovered = false;
    }
    // The comparison must not be vacuous: at least 1 % of the rays hit (the LOD bias thins distant
    // terrain, so the default views are not dense at large biases).
    const bool enoughHits = hitsFull * 100 >= rays;
    if (!enoughHits)
        TV_LOG_ERROR("stream-check (b): only %llu of %llu rays hit the resident world (at least 1 %% needed)",
                     static_cast<unsigned long long>(hitsFull), static_cast<unsigned long long>(rays));
    if (fraction > kStreamExactLimit)
        TV_LOG_ERROR("stream-check (b): the streamed image differs from the resident one; first: %s", first.c_str());
    return enoughHits && tiersCovered && fraction <= kStreamExactLimit;
}

// The stream policy's requests for `target` (nearest first), under `budget` (M14d; null or bytes 0: none). The
// budget's inputs (the chunks' committed tiers and GPU bytes, the per-tier totals) come from the world, and its
// result is reported back to it (World::setBudgetReport) for the overlay and the benchmark.
std::vector<voxel::StreamRequest> streamPolicyUpdate(voxel::World& target, const voxel::ChunkSource& source,
                                                     const voxel::StreamSettings& settings, vec3 camera, float scale,
                                                     voxel::StreamBudget* budget) {
    const bool budgeted = budget != nullptr && budget->bytes != 0;
    if (budgeted) {
        const voxel::World::StreamStats stats = target.streamStats();
        for (size_t t = 0; t < 5; ++t) {
            budget->tierBytes[t] = stats.tierBytes[t];
            budget->tierChunks[t] = stats.chunks[t];
        }
        budget->committedTier = [&target](ivec3 c) { return target.chunkTier(c); };
        budget->committedBytes = [&target](ivec3 c) { return target.chunkGpuBytes(c); };
    }
    const bool wasLimited = budgeted && budget->limited;
    std::vector<voxel::StreamRequest> requests = voxel::StreamPolicy::update(
        source, camera, scale, settings, [&target](ivec3 c) { return target.requestedTier(c); },
        budgeted ? budget : nullptr);
    if (budgeted) {
        target.setBudgetReport(budget->report());
        if (budget->limited != wasLimited)
            TV_LOG_INFO("stream memory budget %s: wanted %.1f MiB of %.1f MiB; %u chunks coarsened, %u dropped",
                        budget->limited ? "limits the policy" : "no longer limits the policy",
                        static_cast<double>(budget->wanted) / kMiB, static_cast<double>(budget->bytes) / kMiB,
                        budget->coarsened, budget->dropped);
        if (budget->exceeded && !budget->exceededLogged)
            TV_LOG_WARN("stream memory budget: %.1f MiB projected over %.1f MiB with nothing left to coarsen",
                        static_cast<double>(budget->projected) / kMiB, static_cast<double>(budget->bytes) / kMiB);
        budget->exceededLogged = budget->exceeded;
    }
    return requests;
}

// The rounds settleStreamAt may use. A budget re-derives its estimates from the sizes committed in the last
// round (the tiers' means), so the chunks at its edge settle over a few more rounds.
uint32_t settleRoundLimit(const voxel::StreamBudget* budget) {
    return budget != nullptr && budget->bytes != 0 ? 4 * kStreamSettleRounds : kStreamSettleRounds;
}

// Settles `target` at (camera, scale): the policy's requests, then waiting commits, until nothing is requested
// and nothing is dirty (at most kStreamSettleRounds rounds). Returns the rounds used. The policy and the commits
// are the frame loop's (settleStream); the GPU copy is the caller's.
uint32_t settleStreamAt(voxel::World& target, const voxel::ChunkSource& source, const voxel::StreamSettings& settings,
                        vec3 camera, float scale, voxel::StreamBudget* budget = nullptr) {
    uint32_t round = 0;
    const uint32_t rounds = settleRoundLimit(budget);
    for (; round < rounds; ++round) {
        const std::vector<voxel::StreamRequest> requests =
            streamPolicyUpdate(target, source, settings, camera, scale, budget);
        for (const voxel::StreamRequest& r : requests) target.requestTier(r.chunkMin, r.tier, r.distance);
        if (requests.empty() && !target.dirty()) break;
        voxel::CommitOptions drain;
        drain.wait = true;
        drain.waitBatch = kSettleBatch;
        target.commit(drain);
    }
    return round;
}

// M13e --coarse-check (frame 1): `coarse` is the streamed world with coarse generation, settled by the frame loop
// at (camera, scale). `exact` is the same source generated at full resolution (coarse generation off), settled
// here from empty at the same camera, scale and settings. Both worlds' tiers must match the policy (checkStreamTiers).
// Both are rendered on the CPU: a kCoarseRaysX x kCoarseRaysY grid of primary rays from `camera` (LOD on at
// `scale`, the detail floor `minCell`). A hit is shaded with its albedo (a LOD cell: its record; a voxel: its
// material) times a fixed Lambert term from the hit's face normal; a miss is black. The image difference: the
// mean absolute per-channel difference on the 0..255 scale, and the fraction of pixels whose largest channel
// difference is above kCoarseChannelThreshold. Fails above kCoarseMeanLimit or kCoarseFractionLimit, or when
// the exact image hits fewer than kCoarseHitFraction of its pixels.
bool runCoarseCheck(const voxel::World& coarse, const std::shared_ptr<voxel::ChunkSource>& sourcePtr,
                    const voxel::StreamSettings& settings, const Camera& camera, float scale,
                    std::span<const GpuMaterial> materials, const std::vector<voxel::LodMaterial>& lodMats,
                    uint32_t workers, int32_t minCell) {
    const voxel::ChunkSource& source = *sourcePtr;
    voxel::World exact(8, lodMats, workers);
    exact.setCoarseGeneration(false);
    exact.setSource(sourcePtr);
    const uint32_t exactRounds = settleStreamAt(exact, source, settings, camera.position, scale);
    if (exactRounds == kStreamSettleRounds)
        TV_LOG_ERROR("coarse-check: the exact world did not settle in %u rounds", kStreamSettleRounds);
    bool passed = exactRounds < kStreamSettleRounds;
    passed = checkStreamTiers(coarse, source, settings, camera.position, scale, /*strict*/ true,
                              "coarse-check (coarse world)") && passed;
    passed = checkStreamTiers(exact, source, settings, camera.position, scale, /*strict*/ true,
                              "coarse-check (exact world)") && passed;

    const voxel::LodView coarseLod{coarse.lodNodes(), camera.position, scale, minCell, coarse.lodRecords()};
    const voxel::LodView exactLod{exact.lodNodes(), camera.position, scale, minCell, exact.lodRecords()};
    const float aspect = static_cast<float>(kCoarseRaysX) / static_cast<float>(kCoarseRaysY);
    const float inf = std::numeric_limits<float>::infinity();
    const vec3 light = normalize(vec3(0.4f, 1.0f, 0.3f));
    // The shaded colour (0..1, linear) of a hit, black for a miss.
    auto shade = [&](const voxel::World& w, const voxel::RayHit& h) {
        if (!h.hit) return vec3(0.0f, 0.0f, 0.0f);
        vec3 albedo(0.5f, 0.5f, 0.5f);
        if (h.lodLevel > 0) {
            albedo = voxel::unpackLodAlbedo(w.lodRecords()[h.lodRecord].albedo);
        } else if (h.attr.material < materials.size()) {
            albedo = materials[h.attr.material].albedo;
        }
        const vec3 n = normalize(vec3(static_cast<float>(h.normal.x), static_cast<float>(h.normal.y),
                                      static_cast<float>(h.normal.z)));
        const float lambert = std::max(0.0f, dot(n, light));
        return albedo * (0.3f + 0.7f * lambert);
    };
    uint64_t pixels = 0;
    uint64_t exactHits = 0;
    uint64_t overThreshold = 0;
    double sumAbs = 0.0;
    for (uint32_t y = 0; y < kCoarseRaysY; ++y) {
        for (uint32_t x = 0; x < kCoarseRaysX; ++x) {
            const float nx = 2.0f * (static_cast<float>(x) + 0.5f) / static_cast<float>(kCoarseRaysX) - 1.0f;
            const float ny = 1.0f - 2.0f * (static_cast<float>(y) + 0.5f) / static_cast<float>(kCoarseRaysY);
            const voxel::Ray ray = screenRay(camera, nx, ny, aspect);
            const voxel::RayHit a = voxel::raycast(coarse.view(), ray, inf, &coarseLod);
            const voxel::RayHit b = voxel::raycast(exact.view(), ray, inf, &exactLod);
            ++pixels;
            if (b.hit) ++exactHits;
            const vec3 ca = shade(coarse, a) * 255.0f;
            const vec3 cb = shade(exact, b) * 255.0f;
            const float d[3] = {std::abs(ca.x - cb.x), std::abs(ca.y - cb.y), std::abs(ca.z - cb.z)};
            sumAbs += static_cast<double>(d[0]) + d[1] + d[2];
            if (std::max({d[0], d[1], d[2]}) > kCoarseChannelThreshold) ++overThreshold;
        }
    }
    const double mean = sumAbs / (3.0 * static_cast<double>(pixels));
    const double fraction = static_cast<double>(overThreshold) / static_cast<double>(pixels);
    const double hitFraction = static_cast<double>(exactHits) / static_cast<double>(pixels);
    TV_LOG_INFO("coarse-check: %llu pixels, %llu hit the exact world (%.1f %%); mean |diff| %.3f per channel "
                "(limit %.3f); %.3f %% of the pixels differ by more than %.0f (limit %.3f %%)",
                static_cast<unsigned long long>(pixels), static_cast<unsigned long long>(exactHits),
                100.0 * hitFraction, mean, kCoarseMeanLimit, 100.0 * fraction, kCoarseChannelThreshold,
                100.0 * kCoarseFractionLimit);
    if (hitFraction < kCoarseHitFraction) {
        TV_LOG_ERROR("coarse-check: only %.2f %% of the pixels hit the exact world (at least %.1f %% needed)",
                     100.0 * hitFraction, 100.0 * kCoarseHitFraction);
        passed = false;
    }
    if (mean > kCoarseMeanLimit || fraction > kCoarseFractionLimit) {
        TV_LOG_ERROR("coarse-check: the coarse image differs from the exact one beyond the tolerance");
        passed = false;
    }
    return passed;
}

// M11 --backend-check. The compute and hardware frames' visibility (VisibilityTexel) is compared
// per pixel on the decoded fields; the GPU times of the "primary" pass are sampled per phase.
struct BackendCheckRecord {
    bool recorded = false;                // the compute frame's readback was scheduled
    double primarySumMs[2] = {0.0, 0.0};  // primary pass GPU ms: [0] compute, [1] hardware
    uint32_t primaryCount[2] = {0, 0};
};

// True when the two decoded texels agree: hit, instance, voxel, face normal and lodLevel exactly,
// t within kBackendCheckTolerance (relative to max(1, t)). steps and the material fields are not
// compared (the hardware walk visits different boxes). maxRel receives the largest relative t
// difference of the pixels compared (both hit).
bool sameVisibility(const DecodedVisibility& a, const DecodedVisibility& b, double& maxRel) {
    if (a.hit != b.hit) return false;
    if (!a.hit) return true;
    if (a.instance != b.instance || a.voxel != b.voxel || a.normal != b.normal ||
        a.lodLevel != b.lodLevel)
        return false;
    const double dt = std::fabs(static_cast<double>(a.t) - static_cast<double>(b.t));
    const double rel = dt / std::max(1.0, std::fabs(static_cast<double>(a.t)));
    maxRel = std::max(maxRel, rel);
    return rel <= kBackendCheckTolerance;
}

// Compares the two readbacks (compute frame, hardware frame), logs the counts and the primary
// pass times, and returns true when at most kBackendCheckMaxDiffFraction of the pixels differ and
// the hardware frame's verify passed (hwVerifyOk).
bool runBackendCheck(const ImageReadback& computeReadback, const ImageReadback& hardwareReadback,
                     const BackendCheckRecord& record, bool hwVerifyOk) {
    const VkExtent2D extent = hardwareReadback.extent();
    const uint64_t pixels = static_cast<uint64_t>(extent.width) * extent.height;
    const auto* compute = static_cast<const VisibilityTexel*>(computeReadback.data());
    const auto* hardware = static_cast<const VisibilityTexel*>(hardwareReadback.data());
    uint64_t different = 0;
    uint64_t hits = 0;
    uint64_t firstDifferent = pixels;
    double maxRel = 0.0;
    for (uint64_t i = 0; i < pixels; ++i) {
        const DecodedVisibility a = unpackVisibility(compute[i]);
        const DecodedVisibility b = unpackVisibility(hardware[i]);
        if (a.hit) ++hits;
        if (!sameVisibility(a, b, maxRel)) {
            if (different == 0) firstDifferent = i;
            ++different;
        }
    }
    const double fraction = pixels != 0 ? static_cast<double>(different) / static_cast<double>(pixels) : 1.0;
    const bool pixelsOk = fraction <= kBackendCheckMaxDiffFraction;
    TV_LOG_INFO("backend-check: %llu pixels (%ux%u): identical %llu, different %llu (%.4f %%, limit %.1f %%), "
                "%llu compute hits, max relative t difference %.2e",
                static_cast<unsigned long long>(pixels), extent.width, extent.height,
                static_cast<unsigned long long>(pixels - different), static_cast<unsigned long long>(different),
                100.0 * fraction, 100.0 * kBackendCheckMaxDiffFraction, static_cast<unsigned long long>(hits),
                maxRel);
    if (different != 0) {
        const uint64_t x = firstDifferent % extent.width;
        const uint64_t y = firstDifferent / extent.width;
        const DecodedVisibility a = unpackVisibility(compute[firstDifferent]);
        const DecodedVisibility b = unpackVisibility(hardware[firstDifferent]);
        TV_LOG_INFO("backend-check: first different pixel (%llu, %llu): compute hit %d instance %u voxel (%d, %d, %d) "
                    "normal (%d, %d, %d) lod %u t %.6f; hardware hit %d instance %u voxel (%d, %d, %d) "
                    "normal (%d, %d, %d) lod %u t %.6f",
                    static_cast<unsigned long long>(x), static_cast<unsigned long long>(y), a.hit ? 1 : 0,
                    a.instance, a.voxel.x, a.voxel.y, a.voxel.z, a.normal.x, a.normal.y, a.normal.z,
                    a.lodLevel, static_cast<double>(a.t), b.hit ? 1 : 0, b.instance, b.voxel.x, b.voxel.y,
                    b.voxel.z, b.normal.x, b.normal.y, b.normal.z, b.lodLevel, static_cast<double>(b.t));
    }
    if (record.primaryCount[0] != 0 && record.primaryCount[1] != 0) {
        TV_LOG_INFO("backend-check: primary pass GPU time compute %.3f ms (%u frames), hardware %.3f ms (%u frames)",
                    record.primarySumMs[0] / record.primaryCount[0], record.primaryCount[0],
                    record.primarySumMs[1] / record.primaryCount[1], record.primaryCount[1]);
    } else {
        TV_LOG_INFO("backend-check: primary pass GPU time not measured (no timestamps)");
    }
    if (!hwVerifyOk) TV_LOG_ERROR("backend-check: the traversal check of the hardware frame failed");
    const bool passed = pixelsOk && hwVerifyOk;
    TV_LOG_INFO("backend-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --hw-expect: what the verified frame hit. largeCellHits: hits in a LOD cell larger than 16
// (lodLevel > 4); objectHits: hits on an object (instance != 0). Counted over every pixel.
struct HwCoverage {
    uint64_t largeCellHits = 0;
    uint64_t objectHits = 0;
};

HwCoverage countHwCoverage(const ImageReadback& readback) {
    HwCoverage coverage;
    const VkExtent2D extent = readback.extent();
    const uint64_t pixels = static_cast<uint64_t>(extent.width) * extent.height;
    const auto* texels = static_cast<const VisibilityTexel*>(readback.data());
    for (uint64_t i = 0; i < pixels; ++i) {
        const DecodedVisibility d = unpackVisibility(texels[i]);
        if (!d.hit) continue;
        if (d.lodLevel > 4) ++coverage.largeCellHits;
        if (d.instance != 0) ++coverage.objectHits;
    }
    return coverage;
}

// --scene models (the verify and backend checks): the verified frame must have a world hit on an imported
// material (material >= content::kFirstImportedMaterial). A LOD 0 texel carries its material; a LOD cell
// (lodLevel > 0) takes it from its LodRecord (lodRecordAttr, the dominant material), as the ray cast does.
// Logs the counts; returns true when there is at least one such hit.
bool runModelHitCheck(const ImageReadback& visibility, const voxel::LodData& lod) {
    const VkExtent2D extent = visibility.extent();
    const uint64_t pixels = static_cast<uint64_t>(extent.width) * extent.height;
    const auto* texels = static_cast<const VisibilityTexel*>(visibility.data());
    uint64_t worldHits = 0;
    uint64_t importedHits = 0;
    for (uint64_t i = 0; i < pixels; ++i) {
        const DecodedVisibility d = unpackVisibility(texels[i]);
        if (!d.hit || d.instance != 0) continue;
        ++worldHits;
        uint16_t material = d.material;
        if (d.lodLevel > 0)
            material = d.lodRecord < lod.records.size() ? voxel::lodRecordAttr(lod.records[d.lodRecord]).material
                                                        : uint16_t{0};
        if (material >= content::kFirstImportedMaterial) ++importedHits;
    }
    const bool passed = importedHits > 0;
    TV_LOG_INFO("models: %llu of %llu world hits on imported materials (material >= %u)%s",
                static_cast<unsigned long long>(importedHits), static_cast<unsigned long long>(worldHits),
                content::kFirstImportedMaterial, passed ? "" : ": no hit on a model");
    return passed;
}

// Compares the GPU visibility buffer of the last frame with the CPU ray cast, and (for stride 1)
// the GPU unique-voxel count with the CPU count of the same texels. Returns true when it passed.
bool verifyLastFrame(voxel::TreeView tree, const VoxelRenderer& renderer,
                     const ImageReadback& readback, const AppOptions& options,
                     bool countedLastFrame, const voxel::LodData* lod,
                     std::span<const voxel::ObjectSlot> objects,
                     const voxel::WaterSurface* water = nullptr) {
    const auto* texels = static_cast<const VisibilityTexel*>(readback.data());
    // The verified frame's own uniforms (lodScale included); the LOD data only when that frame used LOD.
    const FrameUniforms& frame = renderer.frameUniforms();
    const bool lodOnFrame = frame.lodNodes != 0 && (frame.lodScale > 0.0f || frame.lodMinCell > 1);
    TV_LOG_INFO("verify: level of detail %s", lodOnFrame ? "on" : "off");
    const TraversalCheckResult result =
        checkTraversal(tree, frame, texels, options.verifyStride, lodOnFrame ? lod : nullptr, objects,
                       water);

    TV_LOG_INFO("verify: %llu pixels checked (stride %u): %llu exact, %llu grazing (%llu shared-boundary ties), "
                "%llu mismatches",
                static_cast<unsigned long long>(result.checked), options.verifyStride,
                static_cast<unsigned long long>(result.exactMatches),
                static_cast<unsigned long long>(result.grazing),
                static_cast<unsigned long long>(result.sharedTies),
                static_cast<unsigned long long>(result.mismatches));
    TV_LOG_INFO("verify: GPU hits %llu, CPU hits %llu, CPU unique voxels %llu",
                static_cast<unsigned long long>(result.gpuHits),
                static_cast<unsigned long long>(result.cpuHits),
                static_cast<unsigned long long>(result.cpuUniqueVoxels));

    bool passed = result.passed();
    if (!result.passed()) {
        TV_LOG_ERROR("verify: traversal mismatch, first: %s", result.firstMismatch.c_str());
    }
    // M13c: with a detail floor the verified frame must hit something (a frame with no hits would make the
    // comparison vacuous).
    if (frame.lodMinCell > 1 && result.gpuHits == 0) {
        TV_LOG_ERROR("verify: no GPU hits with the detail floor on (minCell %d)", frame.lodMinCell);
        passed = false;
    }

    if (!countedLastFrame) {
        TV_LOG_ERROR("verify: counting was off on the last frame, unique count not compared");
        passed = false;
    } else if (options.verifyStride != 1) {
        TV_LOG_INFO("verify: unique count not compared (stride %u)", options.verifyStride);
    } else {
        const VoxelFrameStats gpu = renderer.readStatsNow();
        if (static_cast<uint64_t>(gpu.hitPixels) != result.gpuHits) {
            TV_LOG_ERROR("verify: GPU stats hit pixels %u != visibility-buffer hits %llu", gpu.hitPixels,
                         static_cast<unsigned long long>(result.gpuHits));
            passed = false;
        }
        if (gpu.hashOverflow > 0) {
            TV_LOG_WARN("verify: hash set overflowed (%u inserts dropped), unique count is a lower bound",
                        gpu.hashOverflow);
            if (gpu.uniqueVoxels > result.cpuUniqueVoxels) {
                TV_LOG_ERROR("verify: GPU unique count %u exceeds CPU count %llu", gpu.uniqueVoxels,
                             static_cast<unsigned long long>(result.cpuUniqueVoxels));
                passed = false;
            }
        } else if (static_cast<uint64_t>(gpu.uniqueVoxels) != result.cpuUniqueVoxels) {
            TV_LOG_ERROR("verify: unique voxels GPU %u != CPU %llu", gpu.uniqueVoxels,
                         static_cast<unsigned long long>(result.cpuUniqueVoxels));
            passed = false;
        } else {
            TV_LOG_INFO("verify: unique voxels match (%u)", gpu.uniqueVoxels);
        }
    }

    TV_LOG_INFO("verify: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

void logCompare(const char* label, const PtCompareResult& result) {
    TV_LOG_INFO("pt-reference: %s: %u tiles, %u failed, maxAbsZ %.3f, nonFinitePixels %u, "
                "imageRelDiff r %.4f g %.4f b %.4f (limit %.4f)",
                label, result.tiles, result.failedTiles, result.maxAbsZ, result.nonFinitePixels,
                result.imageRelDiff[0], result.imageRelDiff[1], result.imageRelDiff[2],
                result.imageRelLimit);
    if (!result.firstFailure.empty())
        TV_LOG_ERROR("pt-reference: %s first failure: %s", label, result.firstFailure.c_str());
}

// --pt-reference: compares the GPU accumulation (after the last frame, device idle) with the CPU
// reference renderer, and for the furnace scene with the analytic constant. Returns true when
// everything passed.
bool runPtReference(const AppOptions& options, const voxel::VoxelTree& tree,
                    std::span<const GpuMaterial, kMaxMaterials> materials, const LightList& lights,
                    const VoxelRenderer& renderer, Uploader& uploader, bool lastFrameRendered,
                    const voxel::WaterSurface* water, const MaterialsLayout* materialsLayout = nullptr) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("pt-reference: the last frame was not rendered");
        return false;
    }
    const uint32_t samples = renderer.accumulatedSamples();
    if (samples != options.ptReference) {
        TV_LOG_ERROR("pt-reference: GPU accumulated %u spp, expected %u (the window closed early?)",
                     samples, options.ptReference);
        return false;
    }

    // Every pixel must have accumulated exactly N samples (the warm-up reset and the cap both hold).
    PtImage gpu;
    std::vector<float> counts;
    renderer.readHistoryNow(uploader, gpu, &counts);
    // M14c: a --history cap below N makes the history an exponential window of at most that many
    // samples; only the RMSE is reported then.
    const bool windowed = options.historyCap < options.ptReference;
    const float expectedCount = static_cast<float>(windowed ? options.historyCap : options.ptReference);
    for (size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] != expectedCount) {
            TV_LOG_ERROR("pt-reference: first bad pixel (%zu, %zu) has n = %g, expected %u",
                         i % gpu.width, i / gpu.width, static_cast<double>(counts[i]),
                         options.ptReference);
            return false;
        }
    }

    // Same camera and settings as the GPU's last frame, with the CPU's own random stream.
    FrameUniforms frame = renderer.frameUniforms();
    frame.seed = kPtReferenceSeed;
    const voxel::LodData lod = treeLodData(tree, materials);
    const auto start = std::chrono::steady_clock::now();
    const PtImage cpu = renderReference(tree, materials, lights, frame, options.ptReferenceSpp,
                                        0, &lod, renderer.lastObjectSlots(), water);
    const double cpuSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    TV_LOG_INFO("pt-reference: %ux%u, GPU %u spp, CPU %u spp (seed 0x%08X) in %.3f s", gpu.width,
                gpu.height, gpu.samples, cpu.samples, static_cast<unsigned>(kPtReferenceSeed),
                cpuSeconds);

    const PtCompareResult result = comparePtImages(gpu, cpu);
    if (!windowed) logCompare("GPU vs CPU", result);
    bool passed = windowed || result.passed();
    {
        // M14c: the per-pixel luminance error of the GPU's N-sample mean against the CPU reference
        // (relative to the reference's mean luminance): the variance metric of the ReSTIR checks.
        double sumSq = 0.0;
        double sumRef = 0.0;
        const size_t n = std::min(gpu.mean.size(), cpu.mean.size());
        std::vector<double> sq(n);
        for (size_t i = 0; i < n; ++i) {
            const double r = static_cast<double>(pt::luminance(cpu.mean[i]));
            const double d = static_cast<double>(pt::luminance(gpu.mean[i])) - r;
            sq[i] = d * d;
            sumSq += d * d;
            sumRef += r;
        }
        if (n > 0 && sumRef > 0.0) {
            const double meanRef = sumRef / static_cast<double>(n);
            // Single samples are heavy tailed (a few fireflies decide the plain RMSE), so the trimmed RMSE
            // drops the 1 % largest squared errors and the median is the typical pixel's |error|.
            std::sort(sq.begin(), sq.end());
            const size_t kept = n - n / 100;
            double sumKept = 0.0;
            for (size_t i = 0; i < kept; ++i) sumKept += sq[i];
            TV_LOG_INFO("pt-reference: relative luminance RMSE %.6f (GPU %u spp vs CPU %u spp)",
                        std::sqrt(sumSq / static_cast<double>(n)) / meanRef, gpu.samples, cpu.samples);
            TV_LOG_INFO("pt-reference: relative luminance trimmed RMSE %.6f (1%% largest errors dropped), "
                        "median abs error %.6f",
                        std::sqrt(sumKept / static_cast<double>(kept)) / meanRef,
                        std::sqrt(sq[n / 2]) / meanRef);
        }
    }

    if (windowed) {
        TV_LOG_WARN("pt-reference: history cap %u < %u spp: windowed mean, the reference comparison is "
                    "skipped (RMSE and non-finite check only)", options.historyCap, options.ptReference);
        if (result.nonFinitePixels > 0) {
            TV_LOG_ERROR("pt-reference: %u non-finite pixels", result.nonFinitePixels);
            return false;
        }
        return true;
    }
    if (static_cast<world::SceneKind>(options.scene) == world::SceneKind::Furnace) {
        // Every surface has albedo 0.5 and emission 1: each pixel converges to sum_{d<=bounces} 0.5^d.
        double expected = 0.0;
        double term = 1.0;
        for (uint32_t d = 0; d <= options.bounces; ++d) {
            expected += term;
            term *= 0.5;
        }
        // Zero variance, so the GPU's own sample count gives the same answer at any count.
        const PtImage analytic = constantPtImage(gpu.width, gpu.height,
                                                 vec3(static_cast<float>(expected)), gpu.samples);
        TV_LOG_INFO("pt-reference: furnace analytic value %.6f (sum 0.5^d, d <= %u)", expected,
                    options.bounces);
        const PtCompareResult furnace = comparePtImages(gpu, analytic);
        logCompare("GPU vs furnace", furnace);
        passed = passed && furnace.passed();
    }

    // M13b --furnace: the mean of each object's centre pixels (rays passing within kFurnaceRegion of the
    // object's radius of its centre) in the GPU and the CPU image. White smooth metal, glass and the pane
    // return the sky radiance 1 (energy conserving delta events; the Fresnel terms add to 1). The rough and very
    // rough white metals have the Turquin energy compensation (pt_common.hpp ggxEss), which restores the energy
    // a single-scatter GGX loses (0.844 and 0.269 before it; 1.00 on a flat block, tests/specular_test.cpp).
    // On these voxel spheres the rule "stop when the bounce is below the geometric face" (a stair-stepped
    // face under a smooth shading normal) still drops a share of the lobe (measured 0.92 and 0.87 at 400 spp,
    // 1.00 and 1.02 without the rule): they must lie in [minMean, 1 + tolerance] and agree with the CPU image;
    // the dielectrics are held to the CPU image only (|GPU mean - CPU mean|).
    if (options.furnace && materialsLayout) {
        constexpr float kFurnaceRegion = 0.5f;
        constexpr double kFurnaceTolerance = 0.03; // white metals, glass, pane: |mean - 1|
        constexpr double kFurnaceCpuTolerance = 0.06; // the dielectrics: |GPU mean - CPU mean| (noise, 64 spp)
        static const char* const names[kMaterialsObjectCount] = {
            "smooth metal", "rough metal", "very rough metal", "glossy dielectric",
            "smooth dielectric", "clear glass", "tinted pane", "lit glass"};
        static const bool mustBeOne[kMaterialsObjectCount] = {true, false, false, false, false, true, true, true};
        // Lower bounds of the compensated rough metals (0 for the others): see above.
        static const double minMean[kMaterialsObjectCount] = {0.0, 0.88, 0.80, 0.0, 0.0, 0.0, 0.0, 0.0};
        for (uint32_t i = 0; i < kMaterialsObjectCount; ++i) {
            const MaterialsObject& o = materialsLayout->objects[i];
            const vec3 toObject = o.centre - frame.cameraPosition;
            double sumGpu = 0.0, sumCpu = 0.0;
            uint32_t n = 0;
            for (uint32_t py = 0; py < gpu.height; ++py) {
                for (uint32_t px = 0; px < gpu.width; ++px) {
                    const voxel::Ray ray = cameraRay(frame, px, py);
                    const vec3 dir = normalize(ray.direction);
                    const float along = dot(dir, toObject);
                    if (along <= 0.0f) continue;
                    const vec3 perp = toObject - dir * along;
                    if (length(perp) > kFurnaceRegion * o.radius) continue;
                    const size_t k = static_cast<size_t>(py) * gpu.width + px;
                    sumGpu += pt::luminance(gpu.mean[k]);
                    sumCpu += pt::luminance(cpu.mean[k]);
                    ++n;
                }
            }
            if (n == 0) {
                TV_LOG_ERROR("pt-reference: furnace: no pixel on %s", names[i]);
                passed = false;
                continue;
            }
            const double meanGpu = sumGpu / n, meanCpu = sumCpu / n;
            const bool ok = mustBeOne[i] ? std::abs(meanGpu - 1.0) <= kFurnaceTolerance
                                         : std::abs(meanGpu - meanCpu) <= kFurnaceCpuTolerance &&
                                               meanGpu >= minMean[i] && meanGpu <= 1.0 + kFurnaceTolerance;
            TV_LOG_INFO("pt-reference: furnace %-17s %3u px: GPU mean %.4f, CPU mean %.4f (%s)", names[i], n,
                        meanGpu, meanCpu,
                        mustBeOne[i] ? (ok ? "expect 1: ok" : "expect 1: FAILED") : (ok ? "vs CPU: ok" : "vs CPU: FAILED"));
            passed = passed && ok;
        }
    }

    TV_LOG_INFO("pt-reference: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --temporal-check: reads the history counts and the visibility of frame kTemporalMoveFrame (the
// first frame after the camera moved; the device was idle, so both belong to that frame) and
// checks the reuse against the previous camera. Returns true when it passed.
bool runTemporalCheck(const voxel::VoxelTree& tree, const VoxelRenderer& renderer, Uploader& uploader,
                      const ImageReadback& visibilityReadback) {
    PtImage history;
    std::vector<float> counts;
    renderer.readHistoryNow(uploader, history, &counts);
    const auto* texels = static_cast<const VisibilityTexel*>(visibilityReadback.data());
    const TemporalCheckResult result = checkTemporalReuse(
        tree, renderer.prevFrameUniforms(), renderer.frameUniforms(), texels, counts.data());

    TV_LOG_INFO("temporal-check: frame %u: %llu hit pixels", kTemporalMoveFrame,
                static_cast<unsigned long long>(result.hitPixels));
    TV_LOG_INFO("temporal-check: visible before %llu, retained %llu (fraction %.4f)",
                static_cast<unsigned long long>(result.visibleBefore),
                static_cast<unsigned long long>(result.retained), result.retainedFraction());
    TV_LOG_INFO("temporal-check: not visible before %llu, reset %llu (fraction %.4f)",
                static_cast<unsigned long long>(result.notVisibleBefore),
                static_cast<unsigned long long>(result.reset), result.resetFraction());
    TV_LOG_INFO("temporal-check: ambiguous %llu (sub-pixel occluders, excluded from both fractions)",
                static_cast<unsigned long long>(result.ambiguous));
    const bool passed = result.passed();
    TV_LOG_INFO("temporal-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --denoise-check N: the raw estimate (history mean) and the denoised hdr image of the last frame,
// both compared with a CPU reference of --pt-reference-spp (default 256) samples. Returns true
// when it passed.
bool runDenoiseCheck(const AppOptions& options, const voxel::VoxelTree& tree,
                     std::span<const GpuMaterial, kMaxMaterials> materials, const LightList& lights,
                     const VoxelRenderer& renderer, Uploader& uploader,
                     const ImageReadback& hdrReadback, bool lastFrameRendered) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("denoise-check: the last frame was not rendered");
        return false;
    }
    const uint32_t samples = renderer.accumulatedSamples();
    if (samples != options.frames) {
        TV_LOG_ERROR("denoise-check: history holds %u samples, expected %u", samples, options.frames);
        return false;
    }

    PtImage raw;
    renderer.readHistoryNow(uploader, raw);
    const VkExtent2D extent = hdrReadback.extent();
    if (extent.width != raw.width || extent.height != raw.height) {
        TV_LOG_ERROR("denoise-check: hdr is %ux%u but the history is %ux%u", extent.width,
                     extent.height, raw.width, raw.height);
        return false;
    }

    // RGBA16F texels: four half floats each.
    const auto* halves = static_cast<const uint16_t*>(hdrReadback.data());
    const size_t pixels = static_cast<size_t>(raw.width) * raw.height;
    std::vector<vec3> denoised(pixels);
    for (size_t i = 0; i < pixels; ++i) {
        denoised[i] = vec3(halfToFloat(halves[4 * i]), halfToFloat(halves[4 * i + 1]),
                           halfToFloat(halves[4 * i + 2]));
    }

    // Same camera and settings as the last frame (no jitter: TAA is off), CPU random stream.
    FrameUniforms frame = renderer.frameUniforms();
    frame.seed = kPtReferenceSeed;
    const uint32_t referenceSpp =
        options.ptReferenceSpp != 0 ? options.ptReferenceSpp : kDenoiseReferenceSpp;
    const voxel::LodData lod = treeLodData(tree, materials);
    const auto start = std::chrono::steady_clock::now();
    const PtImage reference = renderReference(tree, materials, lights, frame, referenceSpp, 0, &lod);
    const double cpuSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const DenoiseCheckResult result =
        checkDenoised(reference, raw.mean, denoised, options.denoiseCheckRatio);
    const double ratio = result.rmseRaw > 0.0 ? result.rmseDenoised / result.rmseRaw : 0.0;
    TV_LOG_INFO("denoise-check: %ux%u, %u frames, history %u spp, CPU reference %u spp (seed 0x%08X) "
                "in %.3f s",
                raw.width, raw.height, options.frames, samples, reference.samples,
                static_cast<unsigned>(kPtReferenceSeed), cpuSeconds);
    TV_LOG_INFO("denoise-check: rmseRaw %.5f, rmseDenoised %.5f, ratio %.4f (limit %.2f)",
                result.rmseRaw, result.rmseDenoised, ratio, options.denoiseCheckRatio);
    TV_LOG_INFO("denoise-check: bias r %.4f g %.4f b %.4f (limit 0.03), non-finite %u", result.bias[0],
                result.bias[1], result.bias[2], result.nonFinite);
    if (!result.failure.empty()) TV_LOG_ERROR("denoise-check: %s", result.failure.c_str());
    const bool passed = result.passed();
    TV_LOG_INFO("denoise-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --taa-check: the hdr image (the sun clamped to the half-float maximum, not zeroed or infinite)
// and the TAA history of the last frame. Every value must be finite, non-negative and at most
// kHalfMax, and some hdr pixel must reach kHalfMax. Returns true when it passed.
struct ValueTally {
    uint64_t nonFinite = 0;
    uint64_t negative = 0;
    uint64_t overflow = 0;
    uint64_t atMax = 0;
};

ValueTally tallyValues(const float* values, size_t count) {
    ValueTally t;
    for (size_t i = 0; i < count; ++i) {
        const float v = values[i];
        if (!std::isfinite(v)) {
            ++t.nonFinite;
            continue;
        }
        if (v < 0.0f) ++t.negative;
        if (v > kHalfMax) ++t.overflow;
        if (v == kHalfMax) ++t.atMax;
    }
    return t;
}

bool runTaaCheck(const AppOptions& options, const VoxelRenderer& renderer, Uploader& uploader,
                 const ImageReadback& hdrReadback, bool lastFrameRendered) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("taa-check: the last frame was not rendered");
        return false;
    }
    const VkExtent2D extent = hdrReadback.extent();
    const size_t pixels = static_cast<size_t>(extent.width) * extent.height;

    // RGBA16F texels: four half floats each, decoded to floats.
    const auto* halves = static_cast<const uint16_t*>(hdrReadback.data());
    std::vector<float> hdr(4 * pixels);
    for (size_t i = 0; i < 4 * pixels; ++i) hdr[i] = halfToFloat(halves[i]);

    std::vector<float> history;
    if (!renderer.readTaaHistoryNow(uploader, history)) {
        TV_LOG_ERROR("taa-check: the last frame wrote no TAA history");
        return false;
    }
    if (history.size() != 4 * pixels) {
        TV_LOG_ERROR("taa-check: TAA history holds %zu values, expected %zu", history.size(),
                     4 * pixels);
        return false;
    }

    const ValueTally h = tallyValues(hdr.data(), hdr.size());
    const ValueTally t = tallyValues(history.data(), history.size());
    // Pixels with any channel above kTaaCheckSunMin (the sun disk is in view).
    uint64_t pixelsBright = 0;
    float hdrMax = 0.0f;
    for (size_t i = 0; i < pixels; ++i) {
        for (int c = 0; c < 3; ++c)
            if (std::isfinite(hdr[4 * i + c])) hdrMax = std::max(hdrMax, hdr[4 * i + c]);
        if (hdr[4 * i] > kTaaCheckSunMin || hdr[4 * i + 1] > kTaaCheckSunMin ||
            hdr[4 * i + 2] > kTaaCheckSunMin)
            ++pixelsBright;
    }

    TV_LOG_INFO("taa-check: %ux%u, %u frames, sun size %.3f deg", extent.width, extent.height,
                options.frames, static_cast<double>(options.sunSize != 0.0f ? options.sunSize
                                                                            : kTaaCheckSunSizeDeg));
    TV_LOG_INFO("taa-check: hdr maximum %.1f; pixels above %.0f (sun) %llu of %zu; non-finite %llu, negative %llu, above max %llu",
                static_cast<double>(hdrMax), static_cast<double>(kTaaCheckSunMin),
                static_cast<unsigned long long>(pixelsBright), pixels,
                static_cast<unsigned long long>(h.nonFinite), static_cast<unsigned long long>(h.negative),
                static_cast<unsigned long long>(h.overflow));
    TV_LOG_INFO("taa-check: TAA history values: non-finite %llu, negative %llu, above max %llu, at max %llu",
                static_cast<unsigned long long>(t.nonFinite), static_cast<unsigned long long>(t.negative),
                static_cast<unsigned long long>(t.overflow), static_cast<unsigned long long>(t.atMax));
    const bool passed = h.nonFinite == 0 && h.negative == 0 && h.overflow == 0 && t.nonFinite == 0 &&
                        t.negative == 0 && t.overflow == 0 && pixelsBright > 0;
    TV_LOG_INFO("taa-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// Light cache helpers (M6). Readbacks are copied out, so a check can hold two frames.
std::vector<VisibilityTexel> copyTexels(const ImageReadback& readback) {
    const VkExtent2D extent = readback.extent();
    const auto* texels = static_cast<const VisibilityTexel*>(readback.data());
    return std::vector<VisibilityTexel>(texels,
                                        texels + static_cast<size_t>(extent.width) * extent.height);
}

// The history of the last path-traced frame (device idle): the shown mean, lum2 and n per pixel.
// `image` (optional) receives the mean and lum2 as a PtImage.
std::vector<GpuHistory> downloadHistory(const VoxelRenderer& renderer, Uploader& uploader,
                                        PtImage* image = nullptr) {
    PtImage local;
    PtImage& out = image != nullptr ? *image : local;
    std::vector<float> counts;
    renderer.readHistoryNow(uploader, out, &counts);
    std::vector<GpuHistory> history(counts.size());
    for (size_t i = 0; i < counts.size(); ++i) {
        history[i].mean = out.mean[i];
        history[i].lum2 = out.lumSecondMoment[i];
        history[i].n = counts[i];
    }
    return history;
}

double millisecondsPer(std::chrono::steady_clock::time_point from,
                       std::chrono::steady_clock::time_point to, uint32_t frames) {
    return std::chrono::duration<double, std::milli>(to - from).count() / frames;
}

// --cache-reference N: the cached image of the last frame against the analytic furnace value, or
// against the CPU reference with kCacheReferenceBounces bounces. Returns true when it passed.
bool runCacheReference(const AppOptions& options, const voxel::VoxelTree& tree,
                       std::span<const GpuMaterial, kMaxMaterials> materials, const LightList& lights,
                       const VoxelRenderer& renderer, Uploader& uploader,
                       const ImageReadback& visibilityReadback, bool lastFrameRendered) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("cache-reference: the last frame was not rendered");
        return false;
    }
    const std::vector<GpuHistory> history = downloadHistory(renderer, uploader);
    const std::vector<VisibilityTexel> texels = copyTexels(visibilityReadback);
    const bool furnace = static_cast<world::SceneKind>(options.scene) == world::SceneKind::Furnace;

    CacheReferenceResult result;
    if (furnace) {
        result = checkCacheReference(visibilityReadback.extent().width, texels, history, nullptr,
                                     vec3(kCacheFurnaceValue, kCacheFurnaceValue, kCacheFurnaceValue),
                                     options.cacheReferenceTile);
        TV_LOG_INFO("cache-reference: %u frames, analytic value %.4f (Le / (1 - a))", options.frames,
                    static_cast<double>(kCacheFurnaceValue));
    } else {
        // The renderer clamps the GPU's bounces to 8 (FrameUniforms::maxBounces), and the CPU
        // reference reads that value, so the reference's bounce count is set here.
        FrameUniforms frame = renderer.frameUniforms();
        frame.seed = kPtReferenceSeed;
        frame.maxBounces = kCacheReferenceBounces;
        const uint32_t samples =
            options.ptReferenceSpp != 0 ? options.ptReferenceSpp : kCacheRefDefaultSpp;
        const voxel::LodData lod = treeLodData(tree, materials);
        const auto start = std::chrono::steady_clock::now();
        const PtImage reference = renderReference(tree, materials, lights, frame, samples, 0, &lod);
        const double cpuSeconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        TV_LOG_INFO("cache-reference: %u frames, CPU reference %u spp, %u bounces (seed 0x%08X) in %.3f s",
                    options.frames, reference.samples, kCacheReferenceBounces,
                    static_cast<unsigned>(kPtReferenceSeed), cpuSeconds);
        result = checkCacheReference(visibilityReadback.extent().width, texels, history,
                                     &reference.mean, vec3(0.0f, 0.0f, 0.0f), options.cacheReferenceTile);
    }

    const double hitPixels = static_cast<double>(result.hitPixels);
    TV_LOG_INFO("cache-reference: hit pixels %llu, showing the cache %llu (fraction %.4f, need 0.95)",
                static_cast<unsigned long long>(result.hitPixels),
                static_cast<unsigned long long>(result.showing),
                result.hitPixels != 0 ? static_cast<double>(result.showing) / hitPixels : 0.0);
    if (furnace) {
        TV_LOG_INFO("cache-reference: z-test failures %llu",
                    static_cast<unsigned long long>(result.failedZ));
    } else {
        TV_LOG_INFO("cache-reference: relative bias r %.4f g %.4f b %.4f (limit 0.03), %u x %u tile RMSE "
                    "%.4f (limit 0.05)",
                    result.bias[0], result.bias[1], result.bias[2], options.cacheReferenceTile,
                    options.cacheReferenceTile, result.tileRmse);
    }
    if (!result.failure.empty()) TV_LOG_ERROR("cache-reference: %s", result.failure.c_str());
    const bool passed = result.passed();
    TV_LOG_INFO("cache-reference: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --cache-revisit-check: the first frame back at the still camera against the history captured
// after the still frames (before), both shown means. Returns true when it passed.
bool runCacheRevisit(const VoxelRenderer& renderer, Uploader& uploader,
                     const ImageReadback& visibilityReadback, const std::vector<GpuHistory>& before,
                     bool lastFrameRendered) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("cache-revisit: the last frame was not rendered");
        return false;
    }
    if (before.empty()) {
        TV_LOG_ERROR("cache-revisit: the still view was not captured (the window closed early?)");
        return false;
    }
    const std::vector<GpuHistory> after = downloadHistory(renderer, uploader);
    if (after.size() != before.size()) {
        TV_LOG_ERROR("cache-revisit: history sizes differ (%zu and %zu)", before.size(), after.size());
        return false;
    }
    const std::vector<VisibilityTexel> texels = copyTexels(visibilityReadback);
    const CacheRevisitResult result =
        checkCacheRevisit(visibilityReadback.extent().width, texels, before, after);

    TV_LOG_INFO("cache-revisit: frame %u (camera back): %llu hit pixels, showing the cache %llu "
                "(fraction %.4f, need 0.95)",
                kCacheRevisitBackFrame, static_cast<unsigned long long>(result.hitPixels),
                static_cast<unsigned long long>(result.showing),
                result.hitPixels != 0 ? static_cast<double>(result.showing) /
                                            static_cast<double>(result.hitPixels)
                                      : 0.0);
    TV_LOG_INFO("cache-revisit: tile RMSE against the still view %.4f (limit 0.05)", result.tileRmse);
    if (!result.failure.empty()) TV_LOG_ERROR("cache-revisit: %s", result.failure.c_str());
    const bool passed = result.passed();
    TV_LOG_INFO("cache-revisit: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// --cache-shadow-check: after the occluder moved to variant 1, the shown luminance of the last
// frame's floor pixels against the CPU reference of the moved scene, split into the four shadow
// regions. Shadows are CPU rays from each hit point towards the sun, against the variant-0 tree
// (before the move) and the variant-1 tree (after it). Returns true when it passed.
bool runCacheShadow(const AppOptions& options, const voxel::VoxelTree& treeBefore,
                    const voxel::VoxelTree& treeAfter,
                    std::span<const GpuMaterial, kMaxMaterials> movedMaterials,
                    const LightList& movedLights, const VoxelRenderer& renderer, Uploader& uploader,
                    const ImageReadback& visibilityReadback, bool lastFrameRendered) {
    if (!lastFrameRendered) {
        TV_LOG_ERROR("cache-shadow: the last frame was not rendered");
        return false;
    }
    const FrameUniforms frame = renderer.frameUniforms();
    const VkExtent2D extent = visibilityReadback.extent();
    const size_t pixels = static_cast<size_t>(extent.width) * extent.height;
    PtImage image;
    const std::vector<GpuHistory> history = downloadHistory(renderer, uploader, &image);
    const std::vector<VisibilityTexel> texels = copyTexels(visibilityReadback);
    if (texels.size() != pixels || history.size() != pixels) {
        TV_LOG_ERROR("cache-shadow: texel or history count does not match the render size");
        return false;
    }

    std::vector<uint8_t> floor(pixels, 0);
    std::vector<uint8_t> shadowBefore(pixels, 0);
    std::vector<uint8_t> shadowAfter(pixels, 0);
    const vec3 sun = frame.sunDirection;
    uint64_t floorPixels = 0;
    for (uint32_t py = 0; py < extent.height; ++py) {
        for (uint32_t px = 0; px < extent.width; ++px) {
            const size_t i = static_cast<size_t>(py) * extent.width + px;
            const DecodedVisibility d = unpackVisibility(texels[i]);
            if (!d.hit || d.normal == ivec3{0, 0, 0}) continue;
            floor[i] = (d.normal == ivec3{0, 1, 0} && d.voxel.y == kOccluderFloorTopY) ? 1 : 0;
            floorPixels += floor[i];
            const vec3 p = hitPoint(frame, px, py, d.t);
            const vec3 origin = pt::offsetFromFace(d.voxel, d.normal, p);
            shadowBefore[i] = voxel::raycast(treeBefore, voxel::Ray{origin, sun}, kTFar).hit ? 1 : 0;
            shadowAfter[i] = voxel::raycast(treeAfter, voxel::Ray{origin, sun}, kTFar).hit ? 1 : 0;
        }
    }

    FrameUniforms reference = frame;
    reference.seed = kPtReferenceSeed;
    reference.maxBounces = kCacheReferenceBounces;
    const uint32_t samples =
        options.ptReferenceSpp != 0 ? options.ptReferenceSpp : kCacheShadowDefaultSpp;
    const voxel::LodData movedLod = treeLodData(treeAfter, movedMaterials);
    const auto start = std::chrono::steady_clock::now();
    const PtImage moved = renderReference(treeAfter, movedMaterials, movedLights, reference, samples, 0,
                                          &movedLod);
    const double cpuSeconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    const CacheShadowResult result =
        checkCacheShadow(history, moved.mean, floor, shadowBefore, shadowAfter);
    static constexpr const char* kRegionNames[4] = {"now lit", "now shadowed", "unchanged lit",
                                                    "unchanged shadowed"};
    TV_LOG_INFO("cache-shadow: %ux%u, %u frames, occluder moved at frame %u, floor pixels %llu, "
                "CPU reference %u spp, %u bounces in %.3f s",
                extent.width, extent.height, options.frames, kCacheShadowChangeFrame,
                static_cast<unsigned long long>(floorPixels), moved.samples, kCacheReferenceBounces,
                cpuSeconds);
    for (int r = 0; r < 4; ++r) {
        TV_LOG_INFO("cache-shadow: %s: %llu pixels, relative luminance error %+.4f (limit 0.10 "
                    "when >= 64 pixels)",
                    kRegionNames[r], static_cast<unsigned long long>(result.regionPixels[r]),
                    result.relError[r]);
    }
    if (!result.failure.empty()) TV_LOG_ERROR("cache-shadow: %s", result.failure.c_str());
    const bool passed = result.passed();
    TV_LOG_INFO("cache-shadow: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// Per-phase data of --cache-noise-check: the shown mean and the visibility of the phase's last frame.
struct CacheNoisePhase {
    bool captured = false;
    uint32_t samples = 0;             // history n of the phase's last frame (smallest over pixels)
    std::vector<vec3> mean;           // shown mean of the phase's last frame
    std::vector<VisibilityTexel> texels;
    double msPerFrame = 0.0;          // wall clock per frame of the phase (device idle at its end)
};

// --cache-noise-check F: the phases are cache on with seed 1 and 2, then cache off with seed 1 and
// 2 (a seed change resets the cache and the history). relativeNoise of the two cached phases gives
// noiseCache, of the two plain phases noisePlain; passes if noiseCache <= 0.9 * noisePlain.
// Logs both, their ratio and the wall clock per frame of each phase. Returns true when it passed.
bool runCacheNoise(const AppOptions& options, const std::vector<CacheNoisePhase>& phases) {
    for (size_t p = 0; p < phases.size(); ++p) {
        if (!phases[p].captured) {
            TV_LOG_ERROR("cache-noise: phase %zu was not rendered (the window closed early?)", p + 1);
            return false;
        }
    }
    const double noiseCache = relativeNoise(phases[0].texels, phases[0].mean, phases[1].mean);
    const double noisePlain = relativeNoise(phases[2].texels, phases[2].mean, phases[3].mean);
    const bool passed = noiseCache <= 0.9 * noisePlain; // false for NaN
    TV_LOG_INFO("cache-noise: %u frames per phase; relative noise cache %.4f (seeds %u and %u), "
                "plain %.4f (seeds %u and %u)",
                options.cacheNoiseCheck, noiseCache, kCacheNoiseSeeds[0], kCacheNoiseSeeds[1],
                noisePlain, kCacheNoiseSeeds[0], kCacheNoiseSeeds[1]);
    TV_LOG_INFO("cache-noise: ratio %.4f (limit 0.9)", noisePlain > 0.0 ? noiseCache / noisePlain : 0.0);
    // Equal-time figure of merit per mode: noise^2 times the mean wall-clock ms of its two seeds
    // (lower is better; logged, not tested, since lavapipe timings do not represent GPUs).
    const double msCache = 0.5 * (phases[0].msPerFrame + phases[1].msPerFrame);
    const double msPlain = 0.5 * (phases[2].msPerFrame + phases[3].msPerFrame);
    TV_LOG_INFO("cache-noise: equal-time noise^2*ms cache %.4f, plain %.4f",
                noiseCache * noiseCache * msCache, noisePlain * noisePlain * msPlain);
    TV_LOG_INFO("cache-noise: wall clock per frame: cache seed %u %.3f ms, seed %u %.3f ms; plain seed "
                "%u %.3f ms, seed %u %.3f ms (not a GPU timing on every driver)",
                kCacheNoiseSeeds[0], phases[0].msPerFrame, kCacheNoiseSeeds[1], phases[1].msPerFrame,
                kCacheNoiseSeeds[0], phases[2].msPerFrame, kCacheNoiseSeeds[1], phases[3].msPerFrame);
    TV_LOG_INFO("cache-noise: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// Two consecutive HDR frames (RGB, linear, row-major) of a still view: A and B.
struct HdrPair {
    bool captured = false;
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<vec3> a;
    std::vector<vec3> b;
};

// The RGB of an RGBA16F readback (alpha dropped), decoded to floats.
std::vector<vec3> copyRgb(const ImageReadback& readback) {
    const VkExtent2D extent = readback.extent();
    const size_t pixels = static_cast<size_t>(extent.width) * extent.height;
    const auto* halves = static_cast<const uint16_t*>(readback.data());
    std::vector<vec3> rgb(pixels);
    for (size_t i = 0; i < pixels; ++i)
        rgb[i] = vec3(halfToFloat(halves[4 * i]), halfToFloat(halves[4 * i + 1]),
                      halfToFloat(halves[4 * i + 2]));
    return rgb;
}

uint64_t countNonFinite(const std::vector<vec3>& image) {
    uint64_t count = 0;
    for (const vec3& p : image)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) ++count;
    return count;
}

// The two readbacks (both filled; the device is idle) as a pair.
HdrPair captureHdrPair(const ImageReadback& first, const ImageReadback& second) {
    HdrPair pair;
    pair.captured = true;
    pair.width = first.extent().width;
    pair.height = first.extent().height;
    pair.a = copyRgb(first);
    pair.b = copyRgb(second);
    return pair;
}

// --stability-check: flicker of the still path-traced view between frames 62 and 63 of 64
// (frameDifference over all rows). Passes if no pixel is non-finite, relative <= limit and the
// mean luminance of frame 62 is at least kMinMeanLum.
bool runStabilityCheck(const HdrPair& pair, bool cacheOn) {
    if (!pair.captured) {
        TV_LOG_ERROR("stability-check: the last frames were not rendered (the window closed early?)");
        return false;
    }
    const FrameDiff d = frameDifference(pair.a, pair.b, pair.width, pair.height, 0, pair.height);
    const double limit = cacheOn ? kStabilityCacheLimit : kStabilityLimit;
    const bool lumOk = d.meanLum >= kMinMeanLum;                                     // false for NaN
    const bool passed = d.nonFinite == 0 && d.relative <= limit && lumOk; // false for NaN
    TV_LOG_INFO("stability-check: frames %u and %u of %u, %ux%u, cache %s, non-finite pixels %llu",
                kStabilityFrames - 2, kStabilityFrames - 1, kStabilityFrames, pair.width, pair.height,
                cacheOn ? "on" : "off", static_cast<unsigned long long>(d.nonFinite));
    TV_LOG_INFO("stability-check: meanAbs %.6f relative %.6f limit %.4f -> %s", d.meanAbs, d.relative,
                limit, passed ? "PASS" : "FAIL");
    TV_LOG_INFO("stability-check: meanLum %.6f min %.4f -> %s", d.meanLum, kMinMeanLum,
                lumOk ? "PASS" : "FAIL");
    return passed;
}

// Per-phase data of --lod-check: the phase's last counted stats and its last two HDR frames.
struct LodCheckPhase {
    bool captured = false;
    VoxelFrameStats stats;   // renderer.lastStats() at the phase end (frames in flight: an earlier frame)
    HdrPair hdr;             // frames F-2 and F-1 of the phase
    double msPerFrame = 0.0; // wall clock per frame over frames 2..F (device idle at both ends)
};

// --lod-check F: phase 0 is LOD off, phase 1 LOD on (--lod-bias), both still. Metrics:
// stepsRatio = steps on / steps off (averageSteps of the counted stats); flicker off / on =
// frameDifference(A, B) relative over the top third of the image; imageDiff = tileDifference of
// the last frames (off vs on); the mean luminance of each phase's last frame B must be at least
// kMinMeanLum. Passes if no image has non-finite pixels, stepsRatio <= kLodStepsLimit,
// flickerOn <= kLodFlickerLimit * flickerOff + kLodFlickerSlack, imageDiff <= kLodImageLimit and
// both mean luminances are at least kMinMeanLum.
bool runLodCheck(const AppOptions& options, const std::vector<LodCheckPhase>& phases) {
    for (size_t p = 0; p < phases.size(); ++p) {
        if (!phases[p].captured || !phases[p].hdr.captured || !phases[p].stats.valid) {
            TV_LOG_ERROR("lod-check: phase %zu was not rendered or has no counted stats (the window "
                         "closed early?)", p + 1);
            return false;
        }
    }
    const LodCheckPhase& off = phases[0];
    const LodCheckPhase& on = phases[1];
    const uint32_t width = off.hdr.width;
    const uint32_t height = off.hdr.height;
    if (on.hdr.width != width || on.hdr.height != height) {
        TV_LOG_ERROR("lod-check: the phases rendered different sizes");
        return false;
    }

    const double stepsOff = off.stats.averageSteps;
    const double stepsOn = on.stats.averageSteps;
    const double stepsRatio = stepsOff > 0.0 ? stepsOn / stepsOff
                                             : std::numeric_limits<double>::quiet_NaN();
    const uint32_t flickerRows = std::max<uint32_t>(1, height / 3);
    const double flickerOff =
        frameDifference(off.hdr.a, off.hdr.b, width, height, 0, flickerRows).relative;
    const double flickerOn =
        frameDifference(on.hdr.a, on.hdr.b, width, height, 0, flickerRows).relative;
    const double imageDiff = tileDifference(off.hdr.b, on.hdr.b, width, height, kLodImageTile);
    const uint64_t nonFinite = countNonFinite(off.hdr.a) + countNonFinite(off.hdr.b) +
                               countNonFinite(on.hdr.a) + countNonFinite(on.hdr.b);
    const double lumOff = frameDifference(off.hdr.b, off.hdr.b, width, height, 0, height).meanLum;
    const double lumOn = frameDifference(on.hdr.b, on.hdr.b, width, height, 0, height).meanLum;

    const bool stepsOk = stepsRatio <= kLodStepsLimit;                                       // NaN fails
    const bool flickerOk = flickerOn <= kLodFlickerLimit * flickerOff + kLodFlickerSlack;   // NaN fails
    const bool imageOk = imageDiff <= kLodImageLimit;                                        // NaN fails
    const bool lumOk = lumOff >= kMinMeanLum && lumOn >= kMinMeanLum; // NaN fails
    const bool finiteOk = nonFinite == 0;
    const bool passed = stepsOk && flickerOk && imageOk && lumOk && finiteOk;

    TV_LOG_INFO("lod-check: %u frames per phase, %ux%u, bias %.3f; stats frames %llu (off) and %llu (on)",
                options.lodCheck, width, height, static_cast<double>(options.lodBias),
                static_cast<unsigned long long>(off.stats.frameNumber),
                static_cast<unsigned long long>(on.stats.frameNumber));
    TV_LOG_INFO("lod-check: steps off %.4f on %.4f ratio %.4f limit %.2f -> %s", stepsOff, stepsOn,
                stepsRatio, kLodStepsLimit, stepsOk ? "PASS" : "FAIL");
    TV_LOG_INFO("lod-check: flicker off %.6f on %.6f limit %.2f x off + %.0e -> %s", flickerOff,
                flickerOn, kLodFlickerLimit, kLodFlickerSlack, flickerOk ? "PASS" : "FAIL");
    TV_LOG_INFO("lod-check: image diff %.5f (tile %u) limit %.3f -> %s", imageDiff, kLodImageTile,
                kLodImageLimit, imageOk ? "PASS" : "FAIL");
    TV_LOG_INFO("lod-check: mean luminance off %.6f on %.6f min %.4f -> %s", lumOff, lumOn,
                kMinMeanLum, lumOk ? "PASS" : "FAIL");
    TV_LOG_INFO("lod-check: non-finite pixels %llu -> %s", static_cast<unsigned long long>(nonFinite),
                finiteOk ? "PASS" : "FAIL");
    TV_LOG_INFO("lod-check: wall clock per frame off %.3f ms, on %.3f ms over frames 2..F of each phase "
                "(not a GPU timing on every driver)", off.msPerFrame, on.msPerFrame);
    TV_LOG_INFO("lod-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

// M8 demo objects (--objects, --objects-still, --object-check; app.hpp). Three shapes are built
// once: a crate (object k % 3 == 0), a rock and a lamp. Object k orbits ahead of the scene's
// default camera with a radius, rate, phase, bob and tumble taken from a hash of k, so every
// transform is a function of (k, t) and a run repeats. t = frame / 60 s (0 when still).
constexpr uint32_t kObjectCheckMinFrames = 2;   // --object-check N: N frames
constexpr uint32_t kObjectCheckMaxFrames = 256;
constexpr uint32_t kDemoShapeCount = 3;         // crate, rock, lamp
constexpr double kObjectFramesPerSecond = 60.0; // t advances this fast per frame (moving objects)
constexpr float kSpawnDistance = 800.0f;              // O: crate spawn distance ahead (voxels, 2 m)
constexpr float kDemoOrbitMin = 0.05f;          // orbit radius, of the scene size: 0.05 .. 0.2
constexpr float kDemoOrbitSpan = 0.15f;
constexpr float kDemoCentreAhead = 0.3f;        // orbit centre, of the scene size, ahead of the camera
constexpr int32_t kCrateSize = 48;              // demo crate: voxels per side, wall thickness
constexpr int32_t kCrateWall = 4;
constexpr float kRockRadius = 24.0f;            // demo rock: sphere, in a 64^3 shape
constexpr int32_t kLampSize = 12;               // demo lamp: an emissive cube

// Deterministic hash of (k, salt) to [0, 1) (a PCG-style integer hash).
float hashUnit(uint32_t k, uint32_t salt) {
    uint32_t h = k * 747796405u + salt * 2891336453u + 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x7FEB352Du;
    h ^= h >> 15;
    h *= 0x846CA68Bu;
    h ^= h >> 16;
    return static_cast<float>(h >> 8) * (1.0f / 16777216.0f);
}

voxel::VoxelAttr materialAttr(world::Material material) {
    return voxel::VoxelAttr{static_cast<uint16_t>(material), 0};
}

void fillIfNonEmpty(voxel::VoxelTree& tree, ivec3 lo, ivec3 hi, voxel::VoxelAttr attr) {
    if (lo.x < hi.x && lo.y < hi.y && lo.z < hi.z)
        tree.fillBox(lo, hi, attr);
}

// A hollow crate of `size` voxels per side with walls `wall` thick, in horizontal bands of
// size / 6 voxels alternating kRed and kWhite. The shape's corner is at the origin.
void buildCrate(voxel::VoxelTree& tree, int32_t size, int32_t wall) {
    const int32_t band = std::max(1, size / 6);
    for (int32_t y0 = 0, index = 0; y0 < size; y0 += band, ++index) {
        const int32_t y1 = std::min(size, y0 + band);
        const voxel::VoxelAttr attr =
            materialAttr(index % 2 == 0 ? world::kRed : world::kWhite);
        fillIfNonEmpty(tree, {0, y0, 0}, {size, std::min(y1, wall), size}, attr);            // bottom
        fillIfNonEmpty(tree, {0, std::max(y0, size - wall), 0}, {size, y1, size}, attr);    // top
        const int32_t yLo = std::max(y0, wall);
        const int32_t yHi = std::min(y1, size - wall);
        fillIfNonEmpty(tree, {0, yLo, 0}, {size, yHi, wall}, attr);                         // -z
        fillIfNonEmpty(tree, {0, yLo, size - wall}, {size, yHi, size}, attr);               // +z
        fillIfNonEmpty(tree, {0, yLo, wall}, {wall, yHi, size - wall}, attr);               // -x
        fillIfNonEmpty(tree, {size - wall, yLo, wall}, {size, yHi, size - wall}, attr);     // +x
    }
}

// Demo shape kinds: 0 crate, 1 rock, 2 lamp. Each is a rootLevel 4 tree (64 voxels per side).
std::unique_ptr<voxel::VoxelTree> makeDemoShape(uint32_t kind) {
    auto tree = std::make_unique<voxel::VoxelTree>(4u);
    if (kind == 0) {
        buildCrate(*tree, kCrateSize, kCrateWall);
    } else if (kind == 1) {
        tree->fillSphere(vec3(32.0f, 32.0f, 32.0f), kRockRadius, materialAttr(world::kStone));
    } else {
        tree->fillBox({0, 0, 0}, {kLampSize, kLampSize, kLampSize}, materialAttr(world::kLamp));
    }
    return tree;
}

// The pivot (object-space point at the transform's position): the shape's centre.
vec3 demoPivot(uint32_t kind) {
    constexpr float kCentre[kDemoShapeCount] = {kCrateSize * 0.5f, 32.0f, kLampSize * 0.5f};
    return vec3(kCentre[kind], kCentre[kind], kCentre[kind]);
}

// One demo object: its shape kind, its index k (the hash), and its orbit.
struct DemoObject {
    uint32_t kind = 0;
    uint32_t k = 0;
    vec3 centre{};       // orbit centre (world)
    float radius = 0.0f; // orbit radius (voxels)
    float scale = 1.0f;  // --object-scale K: the object scale of its transform (1, 2, 4 or 8)
};

// The transform of a demo object at time t (seconds): it orbits the centre, bobs, and tumbles.
voxel::RigidTransform demoTransform(const DemoObject& d, double t) {
    const uint32_t k = d.k;
    const float omega = 0.2f + 0.6f * hashUnit(k, 2); // orbit rate (rad/s)
    const float phase = 6.2831853f * hashUnit(k, 3);
    const float angle = phase + omega * static_cast<float>(t);
    const vec3 position = d.centre + vec3(d.radius * std::cos(angle),
                                          0.2f * d.radius * std::sin(2.0f * angle),
                                          d.radius * std::sin(angle));
    vec3 axis(2.0f * hashUnit(k, 6) - 1.0f, 2.0f * hashUnit(k, 7) - 1.0f,
              2.0f * hashUnit(k, 8) - 1.0f);
    axis = dot(axis, axis) > 1e-6f ? normalize(axis) : vec3(0.0f, 1.0f, 0.0f);
    const float spin = 1.0f + 2.0f * hashUnit(k, 4); // tumble rate (rad/s)
    voxel::RigidTransform transform;
    transform.rotation = voxel::quatFromAxisAngle(axis, spin * static_cast<float>(t));
    transform.position = position;
    transform.pivot = demoPivot(d.kind); // rotate about the shape's centre, not its corner
    transform.scale = d.scale;
    return transform;
}

struct ObjectDemo {
    std::array<std::unique_ptr<voxel::VoxelTree>, kDemoShapeCount> shapes; // stable addresses
    std::vector<DemoObject> specs;            // parallel to objects
    std::vector<voxel::SceneObject> objects;  // slot s = objects[s], persistent
};

// `count` objects for the scene of `sceneSize` voxels, placed at t = 0 (prevTransform = transform).
// objectScale K (--object-scale): each object is K times larger, so its orbit is K times wider too (the spacing
// between the orbits and the objects stays as it is at K = 1).
void buildObjectDemo(ObjectDemo& demo, const Camera& camera, uint32_t sceneSize, uint32_t count,
                     uint32_t objectScale) {
    for (uint32_t kind = 0; kind < kDemoShapeCount; ++kind) {
        demo.shapes[kind] = makeDemoShape(kind);
    }
    const float size = static_cast<float>(sceneSize);
    const vec3 centre = camera.position + camera.forward() * (kDemoCentreAhead * size);
    demo.specs.reserve(count);
    demo.objects.reserve(count);
    for (uint32_t k = 0; k < count; ++k) {
        DemoObject d;
        d.kind = k % kDemoShapeCount;
        d.k = k;
        d.centre = centre;
        d.scale = static_cast<float>(objectScale);
        d.radius = size * (kDemoOrbitMin + kDemoOrbitSpan * hashUnit(k, 1)) * d.scale;
        voxel::SceneObject object;
        object.shape = demo.shapes[d.kind].get();
        object.transform = demoTransform(d, 0.0);
        object.prevTransform = object.transform;
        demo.specs.push_back(d);
        demo.objects.push_back(object);
    }
}

// Each frame: prevTransform takes last frame's transform, the transform moves to time t.
void updateObjectDemo(ObjectDemo& demo, double t) {
    for (size_t i = 0; i < demo.objects.size(); ++i) {
        demo.objects[i].prevTransform = demo.objects[i].transform;
        demo.objects[i].transform = demoTransform(demo.specs[i], t);
    }
}

// --object-check: the last frame's visibility (traversal check with the objects, which must
// pass), some texels on objects, and a finite HDR image. Returns true when all of that holds.
bool runObjectCheck(const AppOptions& options, const voxel::World& target,
                    const VoxelRenderer& renderer, const ImageReadback& visibility,
                    const ImageReadback& hdr, bool lastFrameRecorded, bool countedLastFrame,
                    bool modelPartsMoved) {
    if (!lastFrameRecorded) {
        TV_LOG_ERROR("object-check: the last frame was not rendered");
        return false;
    }
    const std::vector<voxel::ObjectSlot>& slots = renderer.lastObjectSlots();
    bool passed = true;
    if (slots.empty()) {
        TV_LOG_ERROR("object-check: the last frame had no active object slots");
        passed = false;
    }
    uint64_t objectPixels = 0;
    const std::vector<VisibilityTexel> texels = copyTexels(visibility);
    for (const VisibilityTexel& texel : texels) {
        if (unpackVisibility(texel).instance != 0)
            ++objectPixels;
    }
    if (objectPixels == 0) {
        TV_LOG_ERROR("object-check: no pixel of the last frame hits an object");
        passed = false;
    }
    // M13 --model-objects: the parts must be seen (at least 1 % of the image), and they must move (the
    // clip), unless they are still (--model-objects-still).
    if (!options.modelObjects.empty()) {
        if (objectPixels * 100 < texels.size()) {
            TV_LOG_ERROR("object-check: %llu object pixels of %zu is below 1 %% of the image (model objects)",
                         static_cast<unsigned long long>(objectPixels), texels.size());
            passed = false;
        }
        if (!options.modelObjectsStill && !modelPartsMoved) {
            TV_LOG_ERROR("object-check: no part of the model objects moved between frame 0 and the last frame");
            passed = false;
        }
    }
    const voxel::LodData worldLod = worldLodData(target);
    if (!verifyLastFrame(target.view(), renderer, visibility, options, countedLastFrame, &worldLod,
                         slots))
        passed = false;
    const uint64_t nonFinite = countNonFinite(copyRgb(hdr));
    if (nonFinite != 0) {
        TV_LOG_ERROR("object-check: %llu non-finite HDR values",
                     static_cast<unsigned long long>(nonFinite));
        passed = false;
    }
    TV_LOG_INFO("object-check: %zu objects, %llu of %zu pixels on objects, %llu non-finite HDR values: %s",
                slots.size(), static_cast<unsigned long long>(objectPixels), texels.size(),
                static_cast<unsigned long long>(nonFinite), passed ? "PASSED" : "FAILED");
    return passed;
}

// M10 water (water/water_sim.hpp, water/buoyancy.hpp, voxel/water_surface.hpp; docs/PLAN.md §6.4).
// The water covers the scene's x/z footprint [32768 - size/2, 32768 + size/2) (the scenes' centre).
// Cells are 4 voxels across, or coarser so that there are at most kWaterMaxCellsPerSide per side.
constexpr uint32_t kWaterMaxCellsPerSide = 256;
constexpr float kWaterTerrainLevel = 0.10f;    // flood level above groundY, of the scene size (terrain)
constexpr float kWaterSceneLevel = 0.05f;      // the same for the other scenes
constexpr uint32_t kWaterCheckMinFrames = 120;
constexpr uint32_t kWaterCheckMaxFrames = 3600;
constexpr float kCrateDensity = 0.5f;          // --water: crates float (half submerged)
constexpr float kRockDensity = 2.5f;           // rocks sink
constexpr float kLampDensity = 0.8f;
constexpr float kIslandDensity = 2.5f;         // pieces detached from the world
constexpr int32_t kHullLength = 64;            // the hull: a 64 x 16 x 24 voxel box (rootLevel 4)
constexpr int32_t kHullHeight = 16;
constexpr int32_t kHullWidth = 24;
constexpr float kHullPeriod = 6.0f;            // s per back-and-forth swing (about 0.2 m/s at the peak)
constexpr float kHullSwing = 0.3f;             // swing amplitude, of the scene size
constexpr float kWaterCheckDrop = 40.0f;       // voxels above the water level where the setup bodies start
constexpr float kWaterCheckDepth = 40.0f;      // --water-check: the water at the drop site is at least this deep
constexpr float kWaterCheckRockOffset = 64.0f; // the rock lies this far from the crate row (z)
constexpr float kHullDraft = 0.5f * static_cast<float>(kHullHeight); // the hull's bottom is this far under the level
constexpr float kWaterWetDepth = 4.0f;         // the hull wake's wet cells: depth >= 4 voxels
constexpr float kHullWakeBand = 16.0f;         // ... within this many voxels of the hull's footprint
constexpr float kTwoPi = 6.2831853f;

// Water grid of a scene: origin (x, z) of the footprint and its cell size (log2).
ivec2 waterOrigin(uint32_t sceneSize) {
    const int32_t half = static_cast<int32_t>(sceneSize / 2);
    return ivec2(32768 - half, 32768 - half);
}
uint32_t waterCellLog2(uint32_t sceneSize) {
    uint32_t log2 = 2;
    while ((sceneSize >> log2) > kWaterMaxCellsPerSide) ++log2;
    return log2;
}
// The flood level: --water-level, else groundY + kWaterTerrainLevel (or kWaterSceneLevel) * size.
float waterRestLevel(const AppOptions& options, world::SceneKind kind, int32_t groundY) {
    if (options.hasWaterLevel) return options.waterLevel;
    const float fraction = kind == world::SceneKind::Terrain ? kWaterTerrainLevel : kWaterSceneLevel;
    return static_cast<float>(groundY) + fraction * static_cast<float>(options.sceneSize);
}

// The --water-check drop site: the cell whose window (the cells
// within kWaterSiteCells of it, about the crates' and the rock's footprint) has the lowest highest
// ground, so every body of the setup lies over deep water. x, z: the cell's centre; ground: the
// window's highest ground (the bed the flood must cover by kWaterCheckDepth).
constexpr int32_t kWaterSiteCells = 24;   // window half size: 96 voxels, past the crates' and rock's reach
struct WaterSite {
    float x = 0.0f;
    float z = 0.0f;
    float ground = 0.0f;
};
WaterSite lowestCentralGround(const water::WaterSim& sim) {
    const int32_t w = static_cast<int32_t>(sim.width());
    const int32_t d = static_cast<int32_t>(sim.depth());
    int32_t bestI = w / 2;
    int32_t bestK = d / 2;
    float best = std::numeric_limits<float>::infinity();
    // Sites keep the whole window inside the grid, so no setup body starts outside the water.
    for (int32_t k = kWaterSiteCells; k < d - kWaterSiteCells; ++k) {
        for (int32_t i = kWaterSiteCells; i < w - kWaterSiteCells; ++i) {
            float high = -std::numeric_limits<float>::infinity();
            for (int32_t kk = std::max(0, k - kWaterSiteCells); kk <= std::min(d - 1, k + kWaterSiteCells); ++kk)
                for (int32_t ii = std::max(0, i - kWaterSiteCells); ii <= std::min(w - 1, i + kWaterSiteCells); ++ii)
                    high = std::max(high, sim.ground(static_cast<uint32_t>(ii), static_cast<uint32_t>(kk)));
            if (high < best) {
                best = high;
                bestI = i;
                bestK = k;
            }
        }
    }
    const float cell = static_cast<float>(sim.cellSize());
    WaterSite site;
    site.x = static_cast<float>(sim.origin().x) + (static_cast<float>(bestI) + 0.5f) * cell;
    site.z = static_cast<float>(sim.origin().y) + (static_cast<float>(bestK) + 0.5f) * cell;
    site.ground = best;
    return site;
}

// Density of a demo shape kind (0 crate, 1 rock, 2 lamp) for addBody: the M10 values with --water,
// else 0 (the settings default, as M9).
float demoDensity(uint32_t kind, bool water) {
    if (!water) return 0.0f;
    constexpr float kDensity[kDemoShapeCount] = {kCrateDensity, kRockDensity, kLampDensity};
    return kDensity[kind];
}
float islandDensity(bool water) { return water ? kIslandDensity : 0.0f; }

// The kinematic hull (M10 --water): a box drawn as an object in the slot after the bodies (or the
// demo objects), moving along x at the water level, half submerged. Its pressure is added to the
// water by addBoxLoad before each water step. The clock counts simulated seconds (the steps); the
// load and the drawn pose of a frame both use the clock after that frame's last step. --water-still
// never steps, so the hull stays at its clock-0 pose. The hull's z (the strip of water it swings
// over) is chosen by chooseHullZ.
struct Hull {
    std::unique_ptr<voxel::VoxelTree> shape;
    voxel::SceneObject object;     // transform = the current pose, prevTransform = the last frame's
    bool on = false;
    double clock = 0.0;            // simulated seconds
    vec3 centre{};                 // the swing centre (world); the hull's z and the level are fixed
    float swing = 0.0f;           // swing amplitude (voxels)
};

std::unique_ptr<voxel::VoxelTree> makeHullShape() {
    auto tree = std::make_unique<voxel::VoxelTree>(4u);
    tree->fillBox({0, 0, 0}, {kHullLength, kHullHeight, kHullWidth}, materialAttr(world::kRed));
    return tree;
}

// The hull's centre at its clock, on the water level (the box's centre sits at the level).
vec3 hullPosition(const Hull& hull, float level) {
    const float phase = kTwoPi * static_cast<float>(hull.clock) / kHullPeriod;
    return vec3(hull.centre.x + hull.swing * std::sin(phase), level, hull.centre.z);
}

voxel::RigidTransform hullTransform(const Hull& hull, float level) {
    voxel::RigidTransform transform;
    transform.rotation = voxel::quatFromAxisAngle(vec3(0.0f, 1.0f, 0.0f), 0.0f);
    transform.position = hullPosition(hull, level);
    transform.pivot = vec3(kHullLength * 0.5f, kHullHeight * 0.5f, kHullWidth * 0.5f);
    return transform;
}

// The hull's footprint (x, z) of its box: the rectangle [x0, x1) x [z0, z1) at its centre p.
struct Footprint {
    float x0, z0, x1, z1;
};
Footprint hullFootprint(vec3 p) {
    return {p.x - kHullLength * 0.5f, p.z - kHullWidth * 0.5f, p.x + kHullLength * 0.5f,
            p.z + kHullWidth * 0.5f};
}

// The hull's box in the world at its clock (addBoxLoad).
void addHullLoad(water::WaterSim& sim, const Hull& hull, float level) {
    const vec3 p = hullPosition(hull, level);
    // The submerged part: the hull's bottom kHullDraft under the rest level, up to the level.
    const vec3 half(kHullLength * 0.5f, 0.0f, kHullWidth * 0.5f);
    water::addBoxLoad(sim, vec3(p.x - half.x, level - kHullDraft, p.z - half.z),
                      vec3(p.x + half.x, level, p.z + half.z));
}

// The hull's wake after a water step (--water-check criterion (b)): the largest |level - rest| over
// the wet cells (depth >= kWaterWetDepth) within kHullWakeBand voxels of the footprint but not under
// it. level = b + h + s there, so it is the level beside the hull (no load of the hull is in it).
float hullWake(const water::WaterSim& sim, const Footprint& f, float rest) {
    const ivec2 origin = sim.origin();
    const float cell = static_cast<float>(sim.cellSize());
    float worst = 0.0f;
    for (uint32_t k = 0; k < sim.depth(); ++k)
        for (uint32_t i = 0; i < sim.width(); ++i) {
            if (sim.depthAt(i, k) < kWaterWetDepth) continue;
            const float x = static_cast<float>(origin.x) + (static_cast<float>(i) + 0.5f) * cell;
            const float z = static_cast<float>(origin.y) + (static_cast<float>(k) + 0.5f) * cell;
            if (x >= f.x0 && x < f.x1 && z >= f.z0 && z < f.z1) continue; // under the hull
            const float dx = std::max({f.x0 - x, 0.0f, x - f.x1});
            const float dz = std::max({f.z0 - z, 0.0f, z - f.z1});
            if (std::sqrt(dx * dx + dz * dz) > kHullWakeBand) continue;
            worst = std::max(worst, std::abs(sim.level(i, k) - rest));
        }
    return worst;
}

// The hull's z (item 2 of M10 water): the first z of the strip of cell rows, kHullWidth voxels wide,
// that lies over the deepest water along the hull's reach (its swing range, x0..x1). Only strips
// whose cells are all at least kHullDraft deep across that reach qualify (the hull never sits on
// land); among them the largest summed depth wins. With no qualifying strip, the deepest strip is
// taken and a warning says the hull may sit on land.
float chooseHullZ(const water::WaterSim& sim, float x0, float x1) {
    const ivec2 origin = sim.origin();
    const float cell = static_cast<float>(sim.cellSize());
    const int32_t w = static_cast<int32_t>(sim.width());
    const int32_t d = static_cast<int32_t>(sim.depth());
    const int32_t i0 = std::clamp(static_cast<int32_t>(std::floor((x0 - static_cast<float>(origin.x)) / cell)), 0, w - 1);
    const int32_t i1 = std::clamp(static_cast<int32_t>(std::floor((x1 - static_cast<float>(origin.x)) / cell)), 0, w - 1);
    const int32_t strip = std::max(1, static_cast<int32_t>(std::ceil(static_cast<float>(kHullWidth) / cell)));
    int32_t bestK = -1;
    bool bestDraft = false;
    double bestSum = -1.0;
    for (int32_t k = 0; k + strip <= d; ++k) {
        double sum = 0.0;
        bool draft = true;
        for (int32_t kk = k; kk < k + strip; ++kk)
            for (int32_t ii = i0; ii <= i1; ++ii) {
                const float h = sim.depthAt(static_cast<uint32_t>(ii), static_cast<uint32_t>(kk));
                sum += h;
                if (h < kHullDraft) draft = false;
            }
        // A qualifying strip beats any other; then the larger summed depth.
        if ((draft && !bestDraft) || (draft == bestDraft && sum > bestSum)) {
            bestK = k;
            bestDraft = draft;
            bestSum = sum;
        }
    }
    if (bestK < 0) {
        TV_LOG_WARN("water: the grid is narrower than the hull's strip; the hull is placed at the grid's first row");
        return static_cast<float>(origin.y);
    }
    if (!bestDraft)
        TV_LOG_WARN("water: no strip of water %.0f voxels deep spans the hull's reach; the hull may sit on land",
                    static_cast<double>(kHullDraft));
    return static_cast<float>(origin.y) + static_cast<float>(bestK) * cell;
}

// Turns the hull on or off. On: its previous pose is its current one (no jump in the first frame).
// When the water will not step (paused or --water-still) the loads are cleared, so the drawn surface
// has no dent from a hull that is not pressing; the bodies' loads are rebuilt by the next step.
void setHullOn(Hull& hull, bool on, float level, water::WaterSim& sim, bool stepping) {
    hull.on = on;
    if (on) {
        hull.object.transform = hullTransform(hull, level);
        hull.object.prevTransform = hull.object.transform;
    }
    if (!stepping) sim.clearLoads();
}

// M9 rigid bodies (--physics, --physics-check; physics/scene.hpp, physics/islands.hpp, docs/PLAN.md
// §6.3). The bodies are the frame's objects (PhysicsScene::sceneObjects); detachment and baking
// write the world, which the frame's commit then uploads.
constexpr uint32_t kPhysicsCheckMinFrames = 60;
constexpr uint32_t kPhysicsCheckMaxFrames = 3600;
constexpr uint32_t kPhysicsMaxStepsPerFrame = 4;   // interactive: wall-clock steps per frame, at most
constexpr float kPhysicsSpawnSpeed = 120.0f;       // O: forward speed of a dropped crate (0.3 m/s)
constexpr float kPileHeight = 200.0f;              // --physics --objects: lowest body above the view centre
constexpr int32_t kPileStep = 74;                  // 64-voxel shapes with 10-voxel gaps (vertical)
constexpr uint32_t kPileColumn = 8;                // bodies per pile column
constexpr float kPileColumnSpacing = 96.0f;        // voxels between pile columns
constexpr int32_t kPillarHalf = 24;                // --physics-check pillar: 48 x 400 x 48 voxels
constexpr int32_t kPillarHeight = 400;
constexpr int32_t kPillarBury = 4;                 // base: this far below the lowest terrain top of the footprint
constexpr int32_t kPillarCutHeight = 40;           // the cut's bottom sits this far above the base
constexpr int32_t kPillarCutThickness = 8;
constexpr int32_t kPillarGap = 8;                  // voxels between the pillar and the crates (x)
constexpr uint32_t kPhysicsCheckCrates = 3;       // a row along z, kCrateSize + kCrateGap apart
constexpr int32_t kCrateGap = 16;
constexpr float kPhysicsCheckDrop = 40.0f;        // voxels between a crate and the terrain under it
constexpr float kPhysicsKillDepth = 4096.0f;      // bodies centred this far below groundY are removed
constexpr uint32_t kNoBody = std::numeric_limits<uint32_t>::max();

// The lowest voxel y of a scene's content (scenes.cpp): the ground for detachIslands and the checks.
int32_t sceneGroundY(world::SceneKind kind, uint32_t size) {
    constexpr int32_t kCentre = 32768; // scenes.cpp: the centre of the rootLevel 8 extent
    constexpr int32_t kBaseY = 30000;  // scenes.cpp: terrain, room, lights and occluder bottoms
    const int32_t half = static_cast<int32_t>(size / 2);
    if (kind == world::SceneKind::Blobs) return kCentre - static_cast<int32_t>(size / 4);
    if (kind == world::SceneKind::Spheres) return kCentre - half;
    return kBaseY;
}

// Height of the top face of the solid column at (x, z): the first solid voxel a ray down from
// above the scene meets (groundY when the column is empty). Reads the committed view.
float columnTop(const voxel::World& target, float x, float z, int32_t groundY, uint32_t sceneSize) {
    const float top = static_cast<float>(groundY) + 2.0f * static_cast<float>(sceneSize);
    const voxel::RayHit hit = pickVoxel(target, voxel::Ray{vec3(x, top, z), vec3(0.0f, -1.0f, 0.0f)});
    return hit.hit ? top - hit.t : static_cast<float>(groundY);
}

// The surface under the screen centre of the camera (its column when the ray misses).
struct SurfacePoint {
    float x = 0.0f;
    float z = 0.0f;
    float top = 0.0f;
};
SurfacePoint viewCentreSurface(const voxel::World& target, const Camera& camera, int32_t groundY,
                               uint32_t sceneSize) {
    const voxel::Ray ray = screenRay(camera, 0.0f, 0.0f, 1.0f);
    const voxel::RayHit hit = pickVoxel(target, ray);
    SurfacePoint p;
    p.x = hit.hit ? (ray.origin + ray.direction * hit.t).x : camera.position.x;
    p.z = hit.hit ? (ray.origin + ray.direction * hit.t).z : camera.position.z;
    p.top = columnTop(target, p.x, p.z, groundY, sceneSize);
    return p;
}

// A body added by detachToBodies: its id and its solid voxel count.
struct DetachedBody {
    uint32_t id = 0;
    uint64_t voxels = 0;
};

// Detaches the world pieces disconnected by the edit in [lo, hi) and adds each as a body; then
// wakes the bodies touching the edit. Returns the bodies added, in island order.
// density: the islands' density (0 = the settings default; M10 islandDensity with --water).
std::vector<DetachedBody> detachToBodies(voxel::World& target, physics::PhysicsScene& scene, ivec3 lo,
                                         ivec3 hi, const physics::DetachSettings& detach,
                                         float density = 0.0f) {
    std::vector<physics::Island> islands = physics::detachIslands(target, lo, hi, detach);
    std::vector<DetachedBody> bodies;
    bodies.reserve(islands.size());
    for (physics::Island& island : islands) {
        const uint64_t voxels = island.voxels;
        const uint32_t id = scene.addBody(std::move(island.shape), vec3(island.origin), vec3(0.0f),
                                          vec3(0.0f), density);
        bodies.push_back({id, voxels});
    }
    scene.wakeInBox(lo, hi);
    return bodies;
}

// --physics --objects N: the N demo shapes as a pile above the view centre. Columns of kPileColumn
// bodies, each kPileStep voxels above the one below, columns kPileColumnSpacing apart; x and z
// jittered from a hash of k.
void buildPhysicsPile(physics::PhysicsScene& scene, const SurfacePoint& centre, uint32_t count, bool water) {
    for (uint32_t k = 0; k < count; ++k) {
        const float column = static_cast<float>(k / kPileColumn) * kPileColumnSpacing;
        const float jitterX = (hashUnit(k, 11) - 0.5f) * 16.0f;
        const float jitterZ = (hashUnit(k, 12) - 0.5f) * 16.0f;
        const float height = centre.top + kPileHeight + static_cast<float>((k % kPileColumn) * kPileStep);
        // The shapes are 64 voxels (rock, crate) or 12 (lamp); the origin is their min corner.
        const uint32_t kind = k % kDemoShapeCount;
        scene.addBody(makeDemoShape(kind),
                      vec3(centre.x - 32.0f + column + jitterX, height, centre.z - 32.0f + jitterZ),
                      vec3(0.0f), vec3(0.0f), demoDensity(kind, water));
    }
}

// A crate dropped at `origin` (its min corner) with the given velocity (O key).
uint32_t addCrate(physics::PhysicsScene& scene, vec3 origin, vec3 velocity, bool water) {
    return scene.addBody(makeDemoShape(0), origin, velocity, vec3(0.0f), demoDensity(0, water));
}

// Lowest world y of any solid voxel of a body (the lowest corner of its voxels, rotated).
float lowestVoxelY(const physics::RigidBody& body) {
    float lowest = std::numeric_limits<float>::infinity();
    if (!body.shape || body.collision.cellSize == 0) return lowest;
    const physics::CollisionShape& cs = body.collision;
    const int32_t c = static_cast<int32_t>(cs.cellSize);
    const vec3 com = body.massProps.centreOfMass;
    const physics::mat3 rotation = physics::rotationMatrix(body.orientation);
    for (int32_t cz = cs.cellLo.z; cz < cs.cellHi.z; ++cz) {
        for (int32_t cy = cs.cellLo.y; cy < cs.cellHi.y; ++cy) {
            for (int32_t cx = cs.cellLo.x; cx < cs.cellHi.x; ++cx) {
                if (!cs.solidCell(ivec3(cx, cy, cz))) continue;
                for (int32_t vz = cz * c; vz < (cz + 1) * c; ++vz) {
                    for (int32_t vy = cy * c; vy < (cy + 1) * c; ++vy) {
                        for (int32_t vx = cx * c; vx < (cx + 1) * c; ++vx) {
                            if (!body.shape->isSolid(ivec3(vx, vy, vz))) continue;
                            for (int32_t corner = 0; corner < 8; ++corner) {
                                const vec3 p = vec3(static_cast<float>(vx + (corner & 1)),
                                                    static_cast<float>(vy + ((corner >> 1) & 1)),
                                                    static_cast<float>(vz + ((corner >> 2) & 1))) - com;
                                lowest = std::min(lowest, (rotation * p).y + body.position.y);
                            }
                        }
                    }
                }
            }
        }
    }
    return lowest;
}

bool finiteVec(vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

// Solid voxels of the current world state in [lo, hi) with y < limit (counted brick by brick;
// baked voxels are written into the chunks at once, before the commit).
uint64_t countSolidBelow(const voxel::World& target, ivec3 lo, ivec3 hi, int32_t limit) {
    uint64_t count = 0;
    const int32_t yEnd = std::min(hi.y, limit);
    for (int32_t bz = lo.z & ~3; bz < hi.z; bz += 4) {
        for (int32_t by = lo.y & ~3; by < yEnd; by += 4) {
            for (int32_t bx = lo.x & ~3; bx < hi.x; bx += 4) {
                const uint64_t mask = target.readBrick(ivec3(bx, by, bz));
                if (mask == 0) continue;
                for (int32_t lz = 0; lz < 4; ++lz)
                    for (int32_t ly = 0; ly < 4; ++ly)
                        for (int32_t lx = 0; lx < 4; ++lx) {
                            const ivec3 v(bx + lx, by + ly, bz + lz);
                            if (v.x < lo.x || v.x >= hi.x || v.y < lo.y || v.y >= yEnd || v.z < lo.z ||
                                v.z >= hi.z)
                                continue;
                            if ((mask >> voxel::childIndex(ivec3(lx, ly, lz))) & 1u) ++count;
                        }
            }
        }
    }
    return count;
}

// Totals of a --physics-check run, filled by the setup and the frame loop.
struct PhysicsCheckRecord {
    int32_t groundY = 0;
    uint32_t islands = 0;                  // detached by the setup cut
    uint32_t crates = 0;                   // dropped by the setup
    uint32_t topIsland = kNoBody;          // the pillar top: the cut's largest island
    std::vector<uint32_t> setupBodies;     // the setup's bodies: the cut's islands, then the crates
    std::vector<uint32_t> bakedIds;        // ids of the bodies baked over the run (StepStats::baked)
    uint64_t setupVoxelCount = 0;          // world voxels right after the setup's edits
    uint64_t bodyVoxels = 0;               // solid voxels of the setup's bodies
    uint64_t bakedBodies = 0;              // bodies baked over the run
    uint64_t bakedBelow = 0;               // solid voxels below groundY - 1 inside the bake boxes
    uint64_t killed = 0;                   // bodies removed by the kill plane
    uint64_t steps = 0;
    double stepMsTotal = 0.0;
};

// --physics-check setup (before the first frame): a stone pillar on the terrain at the view centre
// (its footprint's lowest top, buried kPillarBury), a horizontal cut through it kPillarCutHeight
// above its base (the part above detaches), and kPhysicsCheckCrates crates in a row along z on the
// far side of the pillar (kPillarGap clear of it, kCrateGap apart), each kPhysicsCheckDrop above the
// highest terrain top under its footprint. Fills the record's setup fields.
void setupPhysicsCheck(voxel::World& target, physics::PhysicsScene& scene,
                       const physics::DetachSettings& detach, const SurfacePoint& centre,
                       uint32_t sceneSize, PhysicsCheckRecord& record) {
    const int32_t cx = static_cast<int32_t>(std::floor(centre.x));
    const int32_t cz = static_cast<int32_t>(std::floor(centre.z));
    float lowestTop = std::numeric_limits<float>::infinity();
    for (int32_t z = cz - kPillarHalf; z < cz + kPillarHalf; ++z)
        for (int32_t x = cx - kPillarHalf; x < cx + kPillarHalf; ++x)
            lowestTop = std::min(lowestTop, columnTop(target, static_cast<float>(x) + 0.5f,
                                                      static_cast<float>(z) + 0.5f, detach.groundY,
                                                      sceneSize));
    const int32_t base = static_cast<int32_t>(std::floor(lowestTop)) - kPillarBury;
    voxel::VoxelAttr stone{};
    stone.material = world::kStone;
    target.fillBox({cx - kPillarHalf, base, cz - kPillarHalf},
                   {cx + kPillarHalf, base + kPillarHeight, cz + kPillarHalf}, stone);

    const ivec3 cutLo(cx - kPillarHalf, base + kPillarCutHeight, cz - kPillarHalf);
    const ivec3 cutHi(cx + kPillarHalf, base + kPillarCutHeight + kPillarCutThickness, cz + kPillarHalf);
    target.eraseBox(cutLo, cutHi);
    const std::vector<DetachedBody> islands = detachToBodies(target, scene, cutLo, cutHi, detach);
    record.islands = static_cast<uint32_t>(islands.size());
    uint64_t largest = 0;
    for (const DetachedBody& island : islands) {
        record.setupBodies.push_back(island.id);
        record.bodyVoxels += island.voxels;
        if (island.voxels > largest) {
            largest = island.voxels;
            record.topIsland = island.id;
        }
    }
    record.setupVoxelCount = target.voxelCount();

    // The crates: a row along z on the +x side of the pillar, kPillarGap clear of it. Each is dropped
    // from kPhysicsCheckDrop above the highest terrain top of its footprint (corners and centre).
    const int32_t crateX = cx + kPillarHalf + kPillarGap;
    const int32_t crateStride = kCrateSize + kCrateGap;
    for (uint32_t i = 0; i < kPhysicsCheckCrates; ++i) {
        const int32_t crateZ = cz - kCrateSize / 2 + (static_cast<int32_t>(i) - 1) * crateStride;
        float top = static_cast<float>(detach.groundY);
        const float far = static_cast<float>(kCrateSize) - 0.5f;
        for (const float sx : {0.5f, far, 0.5f * static_cast<float>(kCrateSize)})
            for (const float sz : {0.5f, far, 0.5f * static_cast<float>(kCrateSize)})
                top = std::max(top, columnTop(target, static_cast<float>(crateX) + sx,
                                              static_cast<float>(crateZ) + sz, detach.groundY, sceneSize));
        const vec3 origin(static_cast<float>(crateX), top + kPhysicsCheckDrop, static_cast<float>(crateZ));
        const uint64_t voxels = makeDemoShape(0)->stats().voxelCount;
        record.setupBodies.push_back(addCrate(scene, origin, vec3(0.0f), false));
        record.bodyVoxels += voxels;
    }
    record.crates = kPhysicsCheckCrates;
    TV_LOG_INFO("physics-check: pillar %d x %d x %d at (%d, %d), base y %d; cut at y %d..%d, %u island(s), %u crates",
                2 * kPillarHalf, kPillarHeight, 2 * kPillarHalf, cx, cz, base, cutLo.y, cutHi.y,
                record.islands, kPhysicsCheckCrates);
}

// --physics-check: the bodies at the end of the run and the record of the frames. Passing needs
// every criterion of app.hpp (islands, ground, sleep, bake, finite states, validate, --verify).
bool runPhysicsCheck(const AppOptions& options, const voxel::World& target,
                     const physics::PhysicsScene& scene, const VoxelRenderer& renderer,
                     const ImageReadback& visibility, bool lastFrameRecorded, bool countedLastFrame,
                     const PhysicsCheckRecord& record) {
    if (!lastFrameRecorded) {
        TV_LOG_ERROR("physics-check: the last frame was not rendered");
        return false;
    }
    bool passed = true;
    if (record.islands == 0) {
        TV_LOG_ERROR("physics-check: the cut detached no island");
        passed = false;
    }
    const auto baked = [&record](uint32_t id) {
        return std::find(record.bakedIds.begin(), record.bakedIds.end(), id) != record.bakedIds.end();
    };
    if (record.topIsland != kNoBody && !baked(record.topIsland)) {
        TV_LOG_ERROR("physics-check: the pillar top (body %u) was not baked into the world", record.topIsland);
        passed = false;
    }
    uint32_t unsettled = 0;   // setup bodies neither baked nor asleep (a removed body is not baked)
    for (uint32_t id : record.setupBodies) {
        if (baked(id)) continue;
        const physics::RigidBody* body = scene.body(id);
        if (!body || body->awake) ++unsettled;
    }
    if (unsettled != 0) {
        TV_LOG_ERROR("physics-check: %u setup bodies neither baked nor asleep", unsettled);
        passed = false;
    }
    // Every voxel of the world is the setup's count plus the bodies' voxels, up to the resampling
    // of the bakes (2% of the bodies' voxels).
    const uint64_t voxelsNow = target.voxelCount();
    const uint64_t expected = record.setupVoxelCount + record.bodyVoxels;
    const uint64_t drift = voxelsNow > expected ? voxelsNow - expected : expected - voxelsNow;
    const uint64_t tolerance = record.bodyVoxels / 50;
    TV_LOG_INFO("physics-check: %llu world voxels, %llu expected (setup %llu + bodies %llu), tolerance %llu",
                static_cast<unsigned long long>(voxelsNow), static_cast<unsigned long long>(expected),
                static_cast<unsigned long long>(record.setupVoxelCount),
                static_cast<unsigned long long>(record.bodyVoxels), static_cast<unsigned long long>(tolerance));
    if (drift > tolerance) {
        TV_LOG_ERROR("physics-check: the world's voxel count is off by %llu",
                     static_cast<unsigned long long>(drift));
        passed = false;
    }
    if (record.killed != 0) {
        TV_LOG_ERROR("physics-check: %llu bodies removed by the kill plane",
                     static_cast<unsigned long long>(record.killed));
        passed = false;
    }
    uint32_t total = 0;
    uint32_t awake = 0;
    uint32_t nonFinite = 0;
    float lowest = std::numeric_limits<float>::infinity();
    for (uint32_t id = 0; id < scene.slotCount(); ++id) {
        const physics::RigidBody* body = scene.body(id);
        if (!body) continue;
        ++total;
        if (body->awake) ++awake;
        const bool ok = finiteVec(body->position) && finiteVec(body->linearVelocity) &&
                            finiteVec(body->angularVelocity) &&
                            std::isfinite(body->orientation.x) && std::isfinite(body->orientation.y) &&
                            std::isfinite(body->orientation.z) && std::isfinite(body->orientation.w);
        if (!ok) ++nonFinite;
        lowest = std::min(lowest, lowestVoxelY(*body));
    }
    const float ground = static_cast<float>(record.groundY);
    TV_LOG_INFO("physics-check: %u bodies (%u awake), lowest voxel y %.2f (ground %d), %llu baked (%llu "
                "solid voxels below the ground), %llu steps, %.3f ms per step on average",
                total, awake, static_cast<double>(lowest), record.groundY,
                static_cast<unsigned long long>(record.bakedBodies),
                static_cast<unsigned long long>(record.bakedBelow),
                static_cast<unsigned long long>(record.steps),
                record.steps != 0 ? record.stepMsTotal / static_cast<double>(record.steps) : 0.0);
    if (lowest < ground - 1.0f) {
        TV_LOG_ERROR("physics-check: a body reaches y %.2f, below the ground %d", static_cast<double>(lowest),
                     record.groundY);
        passed = false;
    }
    if (record.bakedBelow != 0) {
        TV_LOG_ERROR("physics-check: %llu baked voxels below groundY - 1",
                     static_cast<unsigned long long>(record.bakedBelow));
        passed = false;
    }
    if (awake != 0) {
        TV_LOG_ERROR("physics-check: %u bodies still awake after %u frames", awake, options.physicsCheck);
        passed = false;
    }
    if (record.bakedBodies == 0) {
        TV_LOG_ERROR("physics-check: no body was baked into the world");
        passed = false;
    }
    if (nonFinite != 0) {
        TV_LOG_ERROR("physics-check: %u bodies with non-finite states", nonFinite);
        passed = false;
    }
    if (target.dirty()) {
        TV_LOG_ERROR("physics-check: the world has uncommitted edits after the last frame");
        passed = false;
    }
    if (!target.validate()) {
        TV_LOG_ERROR("physics-check: world.validate() failed");
        passed = false;
    }
    const voxel::LodData worldLod = worldLodData(target);
    if (!verifyLastFrame(target.view(), renderer, visibility, options, countedLastFrame, &worldLod,
                         renderer.lastObjectSlots()))
        passed = false;
    TV_LOG_INFO("physics-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

// Totals of a --water-check run (the flood, the setup bodies and the wake).
struct WaterCheckRecord {
    double volume0 = 0.0;               // the volume right after the flood
    float level = 0.0f;                 // the flood (rest) level
    float maxWave = 0.0f;               // max over the water steps (hull on) of hullWake(level)
    std::vector<uint32_t> crates;       // the setup's three crates
    uint32_t rock = kNoBody;            // the setup's rock
    float siteX = 0.0f;                 // the drop site: the lowest ground of the central half
    float siteZ = 0.0f;
    bool dropped = false;               // the setup's bodies are in the scene (dropped at kWaterCheckDropAt)
};

constexpr double kWaterCheckDriftLimit = 1e-3;  // |V - V0| / V0
constexpr float kWaterCheckWaveLimit = 1.0f;     // voxels: the hull's wake (beside it) must exceed this
constexpr double kWaterCheckDropAt = 1.0;  // s: the setup bodies drop here (the hull's wake is measured before)
constexpr float kWaterCheckFloatLimit = 0.75f;   // of a crate's height: centre of mass vs the surface

// --water-check setup (after the flood, before the first frame): the drop site (lowestCentralGround).
// The setup's bodies are not in the scene yet: dropWaterCheckBodies adds them at kWaterCheckDropAt, so
// the hull's wake (criterion (b)) is measured on the flat flood before the bodies disturb it.
void setupWaterCheck(const water::WaterSim& sim, WaterCheckRecord& record) {
    const WaterSite site = lowestCentralGround(sim);
    record.siteX = site.x;
    record.siteZ = site.z;
    TV_LOG_INFO("water-check: flood level %.2f, drop site (%.1f, %.1f) window ground up to %.2f; 3 crates "
                "and a rock drop at %.1f s",
                static_cast<double>(record.level), static_cast<double>(site.x), static_cast<double>(site.z),
                static_cast<double>(site.ground), kWaterCheckDropAt);
}

// Adds the setup's bodies (--water-check, at kWaterCheckDropAt s): three crates in a row along x
// (kCrateGap apart) and a rock kWaterCheckRockOffset along z from the row; all start kWaterCheckDrop
// above the flood level. Fills the water record and the physics record's bodies.
void dropWaterCheckBodies(physics::PhysicsScene& scene, double clock, PhysicsCheckRecord& physics,
                          WaterCheckRecord& record) {
    const float siteX = record.siteX;
    const float siteZ = record.siteZ;
    const float dropY = record.level + kWaterCheckDrop;
    constexpr float kHalf = 0.5f * static_cast<float>(kCrateSize);
    const float stride = static_cast<float>(kCrateSize + kCrateGap);
    for (int32_t i = -1; i <= 1; ++i) {
        const uint32_t id = scene.addBody(makeDemoShape(0),
                                          vec3(siteX + static_cast<float>(i) * stride - kHalf, dropY,
                                               siteZ - kHalf),
                                          vec3(0.0f), vec3(0.0f), demoDensity(0, true));
        record.crates.push_back(id);
        physics.setupBodies.push_back(id);
    }
    record.rock = scene.addBody(makeDemoShape(1), vec3(siteX - 32.0f, dropY, siteZ + kWaterCheckRockOffset - 32.0f),
                                vec3(0.0f), vec3(0.0f), demoDensity(1, true));
    physics.setupBodies.push_back(record.rock);
    physics.crates = static_cast<uint32_t>(record.crates.size());
    record.dropped = true;
    TV_LOG_INFO("water-check: 3 crates and a rock dropped from y %.1f at %.2f s", static_cast<double>(dropY), clock);
}

// --water-check: the criteria of app.hpp (a)-(f), each logged with its numbers. Returns true when
// all hold.
bool runWaterCheck(const AppOptions& options, const voxel::World& target,
                   const physics::PhysicsScene& scene, const water::WaterSim& sim,
                   const voxel::WaterSurface& surface, const VoxelRenderer& renderer,
                   const ImageReadback& visibility, bool lastFrameRecorded, bool countedLastFrame,
                   const PhysicsCheckRecord& physics, const WaterCheckRecord& record) {
    if (!lastFrameRecorded) {
        TV_LOG_ERROR("water-check: the last frame was not rendered");
        return false;
    }
    bool passed = true;
    if (!record.dropped) { // the run ended before kWaterCheckDropAt: the setup never happened
        TV_LOG_ERROR("water-check: the setup bodies were never dropped (the run is shorter than %.1f s)",
                     kWaterCheckDropAt);
        return false;
    }

    // (a) the volume: sum(h) * c^2 changes only by rounding.
    const double volume = sim.totalVolume();
    const double drift = record.volume0 > 0.0 ? std::abs(volume - record.volume0) / record.volume0 : 1.0;
    const bool volumeOk = drift < kWaterCheckDriftLimit;
    TV_LOG_INFO("water-check: volume %.1f, %.1f after the flood, drift %.3g (limit %.0e): %s", volume,
                record.volume0, drift, kWaterCheckDriftLimit, volumeOk ? "ok" : "FAILED");
    passed = passed && volumeOk;

    // (b) the wake: while the hull moved over the flat flood (before the setup drops at
    // kWaterCheckDropAt), the level beside it (wet cells within kHullWakeBand of its footprint, not
    // under it) rose or fell by more than a voxel somewhere.
    const bool wakeOk = record.maxWave > kWaterCheckWaveLimit;
    TV_LOG_INFO("water-check: hull wake %.2f voxels before the drop at %.1f s (wet cells >= %.0f deep "
                "within %.0f of the hull, not under it; max |level - rest|; limit > %.1f): %s",
                static_cast<double>(record.maxWave), kWaterCheckDropAt, static_cast<double>(kWaterWetDepth),
                static_cast<double>(kHullWakeBand), static_cast<double>(kWaterCheckWaveLimit),
                wakeOk ? "ok" : "FAILED");
    passed = passed && wakeOk;

    // (c) the crates are at rest (or asleep), not touching the world, and float: the centre of
    // mass lies within kWaterCheckFloatLimit crate heights of the displayed surface.
    const auto baked = [&physics](uint32_t id) {
        return std::find(physics.bakedIds.begin(), physics.bakedIds.end(), id) != physics.bakedIds.end();
    };
    for (uint32_t id : record.crates) {
        const physics::RigidBody* body = scene.body(id);
        if (!body) {
            TV_LOG_ERROR("water-check: crate %u is gone (removed or baked)", id);
            passed = false;
            continue;
        }
        const vec3 v = body->linearVelocity;
        const float speed = std::sqrt(dot(v, v));
        const bool rest = !body->awake || speed < scene.settings().sleepLinear;
        uint32_t ci = 0;
        uint32_t ck = 0;
        // The displayed surface is the level b + h + s (the crate's own load included).
        const bool over = sim.cellAt(body->position.x, body->position.z, ci, ck) &&
                          sim.depthAt(ci, ck) + sim.load(ci, ck) > 0.0f;
        const float surfaceY = over ? sim.level(ci, ck) : 0.0f;
        const float gap = over ? std::abs(body->position.y - surfaceY) : std::numeric_limits<float>::infinity();
        const bool floats = over && !body->touchingWorld && gap < kWaterCheckFloatLimit * static_cast<float>(kCrateSize);
        TV_LOG_INFO("water-check: crate %u: %s, speed %.2f, centre y %.2f, surface %.2f (gap %.2f), %s: %s",
                    id, body->awake ? "awake" : "asleep", static_cast<double>(speed),
                    static_cast<double>(body->position.y), static_cast<double>(surfaceY),
                    static_cast<double>(gap), body->touchingWorld ? "touching the world" : "free",
                    (rest && floats) ? "ok" : "FAILED");
        if (!rest || !floats) passed = false;
    }

    // (d) the rock rests on the ground: touching the world, or baked into it.
    const physics::RigidBody* rock = scene.body(record.rock);
    const bool rockRests = baked(record.rock) || (rock && rock->touchingWorld);
    TV_LOG_INFO("water-check: rock %u %s (%s): %s", record.rock,
                rock ? (rock->awake ? "awake" : "asleep") : "removed",
                baked(record.rock) ? "baked" : (rock && rock->touchingWorld ? "touching the world" : "not touching"),
                rockRests ? "ok" : "FAILED");
    passed = passed && rockRests;

    // (e) no body removed by the kill plane.
    const bool killedOk = physics.killed == 0;
    TV_LOG_INFO("water-check: %llu bodies killed: %s", static_cast<unsigned long long>(physics.killed),
                killedOk ? "ok" : "FAILED");
    passed = passed && killedOk;

    // (f) the traversal of the last frame, with the water (GPU against the CPU ray cast).
    const voxel::LodData worldLod = worldLodData(target);
    if (!verifyLastFrame(target.view(), renderer, visibility, options, countedLastFrame, &worldLod,
                         renderer.lastObjectSlots(), &surface))
        passed = false;

    TV_LOG_INFO("water-check: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

AppOptions parseOptions(int argc, char** argv) {
    AppOptions opts; // validation defaults to kDefaultValidation (on in debug builds)
    bool framesGiven = false;
    bool ratioGiven = false;
    bool tileGiven = false;
    bool backendGiven = false;
    bool streamOptionGiven = false; // --stream-bias, --stream-distance, --stream-budget, --stream-wait
    bool bouncesGiven = false;      // M13b: --furnace defaults --bounces to 8
    bool modelVpmGiven = false;     // M13: --model-vpm, --model-palette-vpm, --model-anim (checked below)
    bool modelPaletteGiven = false;
    bool modelAnimGiven = false;
    bool detailGiven = false;       // M13c: --detail
    bool objectScaleGiven = false;  // M13c: --model-objects-scale
    bool objectScaleDemoGiven = false; // M13c: --object-scale (the --objects demo objects)
    bool validationGiven = false;   // M14a: --benchmark turns validation off unless it is given
    bool benchOptionGiven = false;  // M14a: --bench-warmup, --bench-small, --bench-content, --bench-out, --bench-frames

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0) {
            printUsage(stdout);
            std::exit(0);
        } else if (std::strcmp(arg, "--width") == 0) {
            opts.width = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--height") == 0) {
            opts.height = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--frames") == 0) {
            opts.frames = parseUnsigned(arg, takeValue(argc, argv, i), 0, UINT32_MAX);
            framesGiven = true;
        } else if (std::strcmp(arg, "--validation") == 0) {
            opts.validation = true;
            validationGiven = true;
        } else if (std::strcmp(arg, "--no-validation") == 0) {
            opts.validation = false;
        } else if (std::strcmp(arg, "--no-vsync") == 0) {
            opts.vsync = false;
        } else if (std::strcmp(arg, "--benchmark") == 0) {
            opts.benchmark = takeValue(argc, argv, i);
            if (!bench::isScenarioName(opts.benchmark)) {
                std::string names;
                for (const std::string& n : bench::scenarioNames()) names += ", " + n;
                usageError(std::string(arg) + " expects all" + names + ", got '" + opts.benchmark + "'");
            }
        } else if (std::strcmp(arg, "--bench-out") == 0) {
            opts.benchOut = takeValue(argc, argv, i);
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--bench-frames") == 0) {
            opts.benchFrames = parseUnsigned(arg, takeValue(argc, argv, i), 1, 100000);
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--bench-warmup") == 0) {
            opts.benchWarmup = parseUnsigned(arg, takeValue(argc, argv, i), 0, 10000);
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--bench-terrain-size") == 0) {
            opts.benchTerrainSize = parseUnsigned(arg, takeValue(argc, argv, i), 1024, kMaxStreamSceneSize);
            if (opts.benchTerrainSize % kMinSceneSize != 0)
                usageError(std::string(arg) + " must be a multiple of " + std::to_string(kMinSceneSize));
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--bench-small") == 0) {
            opts.benchSmall = true;
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--bench-content") == 0) {
            opts.benchContent = takeValue(argc, argv, i);
            benchOptionGiven = true;
        } else if (std::strcmp(arg, "--beam") == 0) {
            const char* value = takeValue(argc, argv, i);
            BeamMode beam = BeamMode::On;
            if (!parseBeamMode(value, beam)) usageError(std::string(arg) + " expects on, off or check, got '" + value + "'");
            setBeamMode(beam);
        } else if (std::strcmp(arg, "--restir") == 0) {
            const char* value = takeValue(argc, argv, i);
            RestirMode restir = RestirMode::Off;
            if (!parseRestirMode(value, restir)) usageError(std::string(arg) + " expects off, ris, temporal or full, got '" + value + "'");
            setRestirMode(restir);
        } else if (std::strcmp(arg, "--restir-m") == 0) {
            setRestirCandidates(parseUnsigned(arg, takeValue(argc, argv, i), 1, 64));
        } else if (std::strcmp(arg, "--render-size") == 0) {
            const char* value = takeValue(argc, argv, i);
            const char* x = std::strchr(value, 'x');
            if (!x) usageError(std::string(arg) + " expects WxH, got '" + value + "'");
            const std::string width(value, static_cast<size_t>(x - value));
            const uint32_t renderWidth = parseUnsigned(arg, width.c_str(), 1, kMaxDimension);
            const uint32_t renderHeight = parseUnsigned(arg, x + 1, 1, kMaxDimension);
            if (static_cast<uint64_t>(renderWidth) * renderHeight > kMaxRenderPixels)
                usageError(std::string(arg) + " is limited to " +
                           std::to_string(kMaxRenderPixels) + " pixels in total, got '" + value + "'");
            opts.renderWidth = renderWidth;
            opts.renderHeight = renderHeight;
        } else if (std::strcmp(arg, "--scene") == 0) {
            const char* value = takeValue(argc, argv, i);
            // M13: "models" is not a world::SceneKind (scenes.cpp cannot depend on content); it sets
            // opts.models and the terrain's kind (the models' ground is the terrain's height). Every
            // --scene sets opts.models, so the last --scene wins.
            if (std::strcmp(value, "materials") == 0) {
                opts.materials = true;
                opts.models = false;
                opts.scene = static_cast<uint32_t>(world::SceneKind::Box);
                continue;
            }
            if (std::strcmp(value, "models") == 0) {
                opts.materials = false;
                opts.models = true;
                opts.scene = static_cast<uint32_t>(world::SceneKind::Terrain);
                continue;
            }
            world::SceneKind kind{};
            if (!world::parseSceneKind(value, kind))
                usageError(std::string(arg) + " expects terrain, blobs, spheres, box, furnace, lights, lamps, occluder, models or materials, got '" + value + "'");
            opts.models = false;
            opts.materials = false;
            opts.scene = static_cast<uint32_t>(kind);
        } else if (std::strcmp(arg, "--model") == 0) {
            opts.modelFiles.emplace_back(takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--model-vpm") == 0) {
            opts.modelVpm = parseUnsigned(arg, takeValue(argc, argv, i), 8, 400);
            modelVpmGiven = true;
        } else if (std::strcmp(arg, "--model-palette-vpm") == 0) {
            opts.modelPaletteVpm = parseUnsigned(arg, takeValue(argc, argv, i), 1, 400);
            modelPaletteGiven = true;
        } else if (std::strcmp(arg, "--model-objects") == 0) {
            opts.modelObjects = takeValue(argc, argv, i);
        } else if (std::strcmp(arg, "--model-anim") == 0) {
            opts.modelAnim = takeValue(argc, argv, i);
            modelAnimGiven = true;
        } else if (std::strcmp(arg, "--model-objects-still") == 0) {
            opts.modelObjectsStill = true;
        } else if (std::strcmp(arg, "--scene-size") == 0) {
            // Above kMaxSceneSize only with --stream (checked after the loop).
            const uint32_t size = parseUnsigned(arg, takeValue(argc, argv, i), kMinSceneSize, kMaxStreamSceneSize);
            if (size % kMinSceneSize != 0)
                usageError(std::string(arg) + " must be a multiple of " + std::to_string(kMinSceneSize));
            opts.sceneSize = size;
        } else if (std::strcmp(arg, "--view") == 0) {
            const char* value = takeValue(argc, argv, i);
            DebugView view{};
            if (!parseDebugView(value, view))
                usageError(std::string(arg) + " expects shaded, normal, depth, steps, material, voxel, face, path or history, got '" + value + "'");
            opts.view = static_cast<uint32_t>(view);
        } else if (std::strcmp(arg, "--camera") == 0) {
            const char* value = takeValue(argc, argv, i);
            Camera camera;
            if (!parseCamera(value, camera))
                usageError(std::string(arg) + " expects x,y,z,yawDegrees,pitchDegrees, got '" + value + "'");
            opts.hasCamera = true;
            opts.camera[0] = camera.position.x;
            opts.camera[1] = camera.position.y;
            opts.camera[2] = camera.position.z;
            opts.camera[3] = static_cast<float>(camera.yaw * kRadToDeg);
            opts.camera[4] = static_cast<float>(camera.pitch * kRadToDeg);
        } else if (std::strcmp(arg, "--count") == 0) {
            opts.countUnique = true;
        } else if (std::strcmp(arg, "--no-count") == 0) {
            opts.countUnique = false;
        } else if (std::strcmp(arg, "--exposure") == 0) {
            opts.exposure = static_cast<float>(parseExposure(arg, takeValue(argc, argv, i)));
        } else if (std::strcmp(arg, "--verify") == 0) {
            opts.verify = true;
        } else if (std::strcmp(arg, "--verify-stride") == 0) {
            opts.verifyStride = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--screenshot") == 0) {
            opts.screenshot = takeValue(argc, argv, i);
        } else if (std::strcmp(arg, "--furnace") == 0) {
            opts.furnace = true;
        } else if (std::strcmp(arg, "--bounces") == 0) {
            bouncesGiven = true;
            opts.bounces = parseUnsigned(arg, takeValue(argc, argv, i), 0, kMaxBounces);
        } else if (std::strcmp(arg, "--spp") == 0) {
            opts.maxSamples = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxPtSamples);
        } else if (std::strcmp(arg, "--sun") == 0) {
            const char* value = takeValue(argc, argv, i);
            const char* comma = std::strchr(value, ',');
            if (!comma) usageError(std::string(arg) + " expects AZ,EL in degrees, got '" + value + "'");
            if (std::strchr(comma + 1, ','))
                usageError(std::string(arg) + " expects exactly two values AZ,EL, got '" + value + "'");
            const std::string azimuth(value, static_cast<size_t>(comma - value));
            opts.sun[0] = static_cast<float>(parseReal("--sun azimuth", azimuth.c_str(), -360.0, 360.0));
            opts.sun[1] = static_cast<float>(parseReal("--sun elevation", comma + 1, -90.0, 90.0));
            opts.hasSun = true;
        } else if (std::strcmp(arg, "--sun-size") == 0) {
            // 0 keeps the renderer's default radius; anything else must be a visible disk.
            const double degrees = parseReal(arg, takeValue(argc, argv, i), 0.0, kMaxSunSizeDeg);
            if (degrees != 0.0 && degrees < kMinSunSizeDeg)
                usageError(std::string(arg) + " must be 0 or between " + formatG(kMinSunSizeDeg) +
                           " and " + formatG(kMaxSunSizeDeg) + ", got '" + formatG(degrees) + "'");
            opts.sunSize = static_cast<float>(degrees);
        } else if (std::strcmp(arg, "--pt-reference") == 0) {
            opts.ptReference = parseUnsigned(arg, takeValue(argc, argv, i), kPtMinReferenceSpp, kMaxPtSamples);
        } else if (std::strcmp(arg, "--pt-reference-spp") == 0) {
            opts.ptReferenceSpp = parseUnsigned(arg, takeValue(argc, argv, i), kPtMinReferenceSpp, kMaxPtSamples);
        } else if (std::strcmp(arg, "--denoise") == 0) {
            opts.denoise = parseOnOff(arg, takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--taa") == 0) {
            opts.taa = parseOnOff(arg, takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--history") == 0) {
            opts.historyCap = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxHistory);
            opts.historyGiven = true;
        } else if (std::strcmp(arg, "--temporal-check") == 0) {
            opts.temporalCheck = true;
        } else if (std::strcmp(arg, "--denoise-check") == 0) {
            opts.denoiseCheck = parseUnsigned(arg, takeValue(argc, argv, i), kDenoiseMinFrames, kDenoiseMaxFrames);
        } else if (std::strcmp(arg, "--denoise-check-ratio") == 0) {
            opts.denoiseCheckRatio = parseReal(arg, takeValue(argc, argv, i), kDenoiseRatioMin, kDenoiseRatioMax);
            ratioGiven = true;
        } else if (std::strcmp(arg, "--taa-check") == 0) {
            opts.taaCheck = true;
        } else if (std::strcmp(arg, "--cache") == 0) {
            opts.lightCache = parseOnOff(arg, takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--cache-entries") == 0) {
            const uint32_t entries = parseUnsigned(arg, takeValue(argc, argv, i), kCacheMinEntries, kCacheMaxEntries);
            if ((entries & (entries - 1)) != 0)
                usageError(std::string(arg) + " must be a power of two, got '" + std::to_string(entries) + "'");
            opts.cacheEntries = entries;
        } else if (std::strcmp(arg, "--cache-samples") == 0) {
            opts.cacheSamples = parseUnsigned(arg, takeValue(argc, argv, i), 1, kCacheSamplesMax);
        } else if (std::strcmp(arg, "--cache-detect") == 0) {
            opts.cacheDetect = parseOnOff(arg, takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--cache-cap") == 0) {
            opts.cacheCap = parseUnsigned(arg, takeValue(argc, argv, i), kCacheCapMin, kCacheCapMax);
        } else if (std::strcmp(arg, "--cache-budget") == 0) {
            opts.cacheBudget = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), 0.0, kCacheBudgetMax));
        } else if (std::strcmp(arg, "--cache-footprint") == 0) {
            opts.cacheFootprint = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), 0.0, kCacheFootprintMax));
        } else if (std::strcmp(arg, "--cache-reference-tile") == 0) {
            opts.cacheReferenceTile = parseUnsigned(arg, takeValue(argc, argv, i), kCacheReferenceTileMin, kCacheReferenceTileMax);
            tileGiven = true;
        } else if (std::strcmp(arg, "--log-gpu-timings") == 0) {
            opts.logGpuTimings = true;
        } else if (std::strcmp(arg, "--cache-reference") == 0) {
            opts.cacheReference = parseUnsigned(arg, takeValue(argc, argv, i), kCacheRefMinFrames, kCacheRefMaxFrames);
        } else if (std::strcmp(arg, "--cache-revisit-check") == 0) {
            opts.cacheRevisitCheck = true;
        } else if (std::strcmp(arg, "--cache-shadow-check") == 0) {
            opts.cacheShadowCheck = true;
        } else if (std::strcmp(arg, "--cache-noise-check") == 0) {
            opts.cacheNoiseCheck = parseUnsigned(arg, takeValue(argc, argv, i), kCacheNoiseMinFrames, kCacheNoiseMaxFrames);
        } else if (std::strcmp(arg, "--lod") == 0) {
            opts.lod = parseOnOff(arg, takeValue(argc, argv, i));
        } else if (std::strcmp(arg, "--lod-bias") == 0) {
            opts.lodBias = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), kLodBiasMin, kLodBiasMax));
        } else if (std::strcmp(arg, "--detail") == 0) {
            opts.detail = parseUnsigned(arg, takeValue(argc, argv, i), 0, kMaxDetail);
            detailGiven = true;
        } else if (std::strcmp(arg, "--model-objects-scale") == 0) {
            opts.modelObjectsScale = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxObjectScale);
            objectScaleGiven = true;
        } else if (std::strcmp(arg, "--stability-check") == 0) {
            opts.stabilityCheck = true;
        } else if (std::strcmp(arg, "--lod-check") == 0) {
            opts.lodCheck = parseUnsigned(arg, takeValue(argc, argv, i), kLodCheckMinFrames, kLodCheckMaxFrames);
        } else if (std::strcmp(arg, "--brush-radius") == 0) {
            opts.brushRadius = parseUnsigned(arg, takeValue(argc, argv, i), 1, 256);
        } else if (std::strcmp(arg, "--edit-budget") == 0) {
            opts.editBudget = parseUnsigned(arg, takeValue(argc, argv, i), 1, 65536);
        } else if (std::strcmp(arg, "--pool-compact") == 0) {
            opts.poolCompactMiB = parseUnsigned(arg, takeValue(argc, argv, i), 0, 1024);
        } else if (std::strcmp(arg, "--edit-settle") == 0) {
            opts.editSettleMs = parseUnsigned(arg, takeValue(argc, argv, i), 0, 1000);
        } else if (std::strcmp(arg, "--edit-workers") == 0) {
            opts.editWorkers = parseUnsigned(arg, takeValue(argc, argv, i), 0, 256);
        } else if (std::strcmp(arg, "--edit-check") == 0) {
            opts.editCheck = true;
        } else if (std::strcmp(arg, "--objects") == 0) {
            opts.objects = parseUnsigned(arg, takeValue(argc, argv, i), 0, kMaxObjectSlots);
        } else if (std::strcmp(arg, "--objects-still") == 0) {
            opts.objectsStill = true;
        } else if (std::strcmp(arg, "--object-scale") == 0) {
            opts.objectScale = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxObjectScale);
            objectScaleDemoGiven = true;
        } else if (std::strcmp(arg, "--object-check") == 0) {
            opts.objectCheck = parseUnsigned(arg, takeValue(argc, argv, i), kObjectCheckMinFrames,
                                             kObjectCheckMaxFrames);
        } else if (std::strcmp(arg, "--physics") == 0) {
            opts.physics = true;
        } else if (std::strcmp(arg, "--physics-check") == 0) {
            opts.physicsCheck = parseUnsigned(arg, takeValue(argc, argv, i), kPhysicsCheckMinFrames,
                                              kPhysicsCheckMaxFrames);
        } else if (std::strcmp(arg, "--water") == 0) {
            opts.water = true;
        } else if (std::strcmp(arg, "--water-level") == 0) {
            opts.waterLevel = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), -1.0e6, 1.0e6));
            opts.hasWaterLevel = true;
        } else if (std::strcmp(arg, "--water-still") == 0) {
            opts.waterStill = true;
        } else if (std::strcmp(arg, "--water-check") == 0) {
            opts.waterCheck = parseUnsigned(arg, takeValue(argc, argv, i), kWaterCheckMinFrames,
                                            kWaterCheckMaxFrames);
        } else if (std::strcmp(arg, "--backend") == 0) {
            opts.backend = parseBackend(arg, takeValue(argc, argv, i));
            backendGiven = true;
        } else if (std::strcmp(arg, "--backend-check") == 0) {
            opts.backendCheck = parseUnsigned(arg, takeValue(argc, argv, i), kBackendCheckMinFrames,
                                              kBackendCheckMaxFrames);
        } else if (std::strcmp(arg, "--hw-expect") == 0) {
            opts.hwExpect = parseHwExpect(arg, takeValue(argc, argv, i), opts.hwExpect);
        } else if (std::strcmp(arg, "--hw-compact-min") == 0) {
            opts.hwCompactMinKiB = parseUnsigned(arg, takeValue(argc, argv, i), 0, 1048576);
        } else if (std::strcmp(arg, "--stream") == 0) {
            opts.stream = true;
        } else if (std::strcmp(arg, "--stream-bias") == 0) {
            opts.streamBias = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), kStreamBiasMin, kStreamBiasMax));
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-distance") == 0) {
            opts.streamDistance = static_cast<float>(parseReal(arg, takeValue(argc, argv, i), 0.0, kStreamDistanceMax));
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-budget") == 0) {
            opts.streamBudget = parseUnsigned(arg, takeValue(argc, argv, i), 1, kStreamBudgetMax);
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-memory") == 0) {
            opts.streamMemoryMiB = parseUnsigned(arg, takeValue(argc, argv, i), 0, kStreamMemoryMaxMiB);
            opts.streamMemoryGiven = true;
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-wait") == 0) {
            opts.streamWait = true;
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-check") == 0) {
            opts.streamCheck = true;
        } else if (std::strcmp(arg, "--stream-fly") == 0) {
            opts.streamFly = true;
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--stream-exact") == 0) {
            opts.streamExact = true;
            streamOptionGiven = true;
        } else if (std::strcmp(arg, "--coarse-check") == 0) {
            opts.coarseCheck = true;
        } else {
            usageError(std::string("unknown option '") + arg + "'");
        }
    }

    // M12: --stream-check implies --stream. The streamed scene is terrain only, and the scene size
    // above kMaxSceneSize is streamed only (the whole tree is never built for it).
    if (opts.streamCheck) opts.stream = true;
    if (opts.coarseCheck) opts.stream = true;
    // M13b: --scene materials is built whole (not streamed), without the terrain's checks and options.
    if (opts.furnace && !opts.materials) usageError("--furnace needs --scene materials");
    if (opts.materials) {
        if (opts.stream) usageError("--scene materials is not streamed");
        if (opts.water || opts.physics || opts.waterCheck != 0 || opts.physicsCheck != 0)
            usageError("--scene materials has no water or physics");
        if (opts.furnace && !bouncesGiven) opts.bounces = 8;
        if (!opts.hasSun) {
            opts.hasSun = true;
            opts.sun[0] = 150.0f;
            opts.sun[1] = 45.0f;
        }
    }
    if (opts.models) opts.stream = true; // M13: --scene models is streamed (as the terrain)
    if (!opts.stream && streamOptionGiven)
        usageError("--stream-bias, --stream-distance, --stream-budget, --stream-wait, --stream-fly and --stream-exact need --stream");
    if (opts.streamFly && opts.poolCompactMiB == 0)
        usageError("--stream-fly checks the pool compaction: it cannot be combined with --pool-compact 0");
    if (opts.streamWait && opts.streamCheck)
        usageError("--stream-wait cannot be combined with --stream-check (it settles at its own frames)");
    if (opts.streamWait && opts.coarseCheck)
        usageError("--stream-wait cannot be combined with --coarse-check (it settles at its own frames)");
    if (opts.streamExact && opts.coarseCheck)
        usageError("--stream-exact cannot be combined with --coarse-check (it compares coarse with exact generation)");
    // M13: --scene models is streamed (as the terrain); its ground and models need 1024 voxels or more.
    if (opts.models) {
        if (opts.modelFiles.empty())
            usageError("--scene models needs --model");
        if (opts.sceneSize < kMinModelSceneSize)
            usageError("--scene models needs --scene-size of at least " + std::to_string(kMinModelSceneSize));
    } else if (!opts.modelFiles.empty()) {
        usageError("--model needs --scene models");
    }
    if (modelVpmGiven && !opts.models && opts.modelObjects.empty())
        usageError("--model-vpm needs --scene models or --model-objects");
    if (modelPaletteGiven && !opts.models && opts.modelObjects.empty())
        usageError("--model-palette-vpm needs --scene models or --model-objects");
    if ((modelAnimGiven || opts.modelObjectsStill) && opts.modelObjects.empty())
        usageError("--model-anim and --model-objects-still need --model-objects FILE");
    if (modelAnimGiven && opts.modelAnim.empty())
        usageError("--model-anim needs a clip name");
    // M13c density settings: --model-objects-scale is 1, 2, 4 or 8 and needs --model-objects; without it the
    // object scale follows --detail (min(2^N, 8)) when --detail is given, else 1.
    if (objectScaleGiven && opts.modelObjects.empty())
        usageError("--model-objects-scale needs --model-objects FILE");
    if (objectScaleGiven) {
        const uint32_t k = opts.modelObjectsScale;
        if (k != 1 && k != 2 && k != 4 && k != 8)
            usageError("--model-objects-scale expects 1, 2, 4 or 8, got " + std::to_string(k));
    } else {
        opts.modelObjectsScale = detailGiven ? std::min(1u << opts.detail, kMaxObjectScale) : 1u;
    }
    if (opts.detail == 0)
        TV_LOG_INFO("detail floor: none (--detail 0)");
    else
        TV_LOG_INFO("detail floor: nothing finer than %u voxels (--detail %u)", 1u << opts.detail, opts.detail);
    if (!opts.modelObjects.empty())
        TV_LOG_INFO("model objects scale %u: parts voxelized at 1/%u density, drawn at object scale %u",
                    opts.modelObjectsScale, opts.modelObjectsScale, opts.modelObjectsScale);
    if (opts.stream) {
        if (opts.scene != static_cast<uint32_t>(world::SceneKind::Terrain) && !opts.models)
            usageError("--stream needs --scene terrain or models (the other scenes are not streamed)");
        if (opts.sceneSize > 32768 && opts.scene != static_cast<uint32_t>(world::SceneKind::Terrain))
            usageError("--scene-size above 32768 needs --scene terrain");
    } else if (opts.sceneSize > kMaxSceneSize) {
        usageError("--scene-size above " + std::to_string(kMaxSceneSize) + " needs --stream");
    }

    const bool cacheChecks = opts.cacheReference != 0 || opts.cacheRevisitCheck ||
                             opts.cacheShadowCheck || opts.cacheNoiseCheck != 0;
    const int modes = (opts.verify ? 1 : 0) + (opts.ptReference != 0 ? 1 : 0) +
                      (opts.temporalCheck ? 1 : 0) + (opts.denoiseCheck != 0 ? 1 : 0) +
                      (opts.taaCheck ? 1 : 0) + (opts.cacheReference != 0 ? 1 : 0) +
                      (opts.cacheRevisitCheck ? 1 : 0) + (opts.cacheShadowCheck ? 1 : 0) +
                      (opts.cacheNoiseCheck != 0 ? 1 : 0) + (opts.stabilityCheck ? 1 : 0) +
                      (opts.lodCheck != 0 ? 1 : 0) + (opts.editCheck ? 1 : 0) +
                      (opts.objectCheck != 0 ? 1 : 0) + (opts.physicsCheck != 0 ? 1 : 0) +
                      (opts.waterCheck != 0 ? 1 : 0) + (opts.backendCheck != 0 ? 1 : 0) +
                      (opts.streamCheck ? 1 : 0) + (opts.coarseCheck ? 1 : 0);
    if (modes > 1)
        usageError("--verify, --pt-reference, --temporal-check, --denoise-check, --taa-check, the "
                   "--cache-* checks, --stability-check, --lod-check, --edit-check, --object-check, "
                   "--physics-check, --water-check, --backend-check, --stream-check and --coarse-check are "
                   "mutually exclusive");
    // The checks that spawn no demo objects (see objectsEnabled in the run). --objects is warned about
    // below; --model-objects follows the same rule, and its parts are dropped here (not loaded).
    const bool objectsIgnored = opts.temporalCheck || opts.denoiseCheck != 0 || opts.taaCheck ||
                                cacheChecks || opts.stabilityCheck || opts.lodCheck != 0 ||
                                opts.editCheck;
    if (!opts.modelObjects.empty() && (objectsIgnored || opts.physicsCheck != 0 || opts.waterCheck != 0)) {
        TV_LOG_WARN("--model-objects is ignored with --temporal-check, --denoise-check, --taa-check, the "
                    "--cache-* checks, --stability-check, --lod-check, --edit-check, --physics-check and "
                    "--water-check");
        opts.modelObjects.clear();
        opts.modelAnim.clear();
        opts.modelObjectsStill = false;
    }
    if (!opts.modelObjects.empty() && !opts.modelAnim.empty()) {
        // The clip names are known from the file: --model-anim is checked here, so an unknown name is a
        // usage error. Only then is the file read at parse time; the parts are voxelized once, in the run.
        content::GltfModel gltf;
        std::string gltfError;
        if (!content::loadGltf(opts.modelObjects, gltf, &gltfError))
            usageError("--model-objects: cannot load '" + opts.modelObjects + "': " + gltfError);
        std::string available;
        bool found = false;
        for (const content::GltfAnimation& a : gltf.animations) {
            if (a.name == opts.modelAnim) found = true;
            available += (available.empty() ? "" : ", ") + a.name;
        }
        if (!found)
            usageError("--model-anim: '" + opts.modelAnim + "' is not an animation of '" + opts.modelObjects +
                       "' (available: " + (available.empty() ? std::string("none") : available) + ")");
    }
    // M12 streaming: the world is read far from the camera by water and physics (sampleGround, the
    // pile and the body loads), so both are refused; the other checks need the whole tree.
    if (opts.stream) {
        if (opts.water || opts.waterCheck != 0 || opts.physics || opts.physicsCheck != 0)
            usageError("--stream is not supported with --water, --physics, --water-check or --physics-check");
        // M13: the models scene also runs --object-check and --backend-check (they read the streamed world
        // through its view; the other checks read the whole tree, which a streamed scene does not build).
        const bool modelChecks = opts.models && (opts.objectCheck != 0 || opts.backendCheck != 0);
        if (modes != 0 && !opts.verify && !opts.streamCheck && !opts.coarseCheck && !modelChecks)
            usageError("--stream allows only --verify, --stream-check and --coarse-check among the check modes");
        if (opts.verify && !opts.lod)
            usageError("--stream --verify needs --lod on (the CPU check traverses the truncated nodes with LOD)");
        // --verify is checked on a settled world: the startup settle runs first (as --stream-wait).
        if (opts.verify) opts.streamWait = true;
        // --backend-check compares two phases of the same frames: the tiers must not change between them,
        // so the world settles before the first frame (as --stream-wait).
        if (opts.backendCheck != 0 && !opts.streamWait) {
            TV_LOG_INFO("--backend-check with --stream: implies --stream-wait (the world settles before the first frame)");
            opts.streamWait = true;
        }
    }
    if (objectScaleDemoGiven && opts.objects == 0)
        usageError("--object-scale needs --objects N (N >= 1)");
    if (objectScaleDemoGiven && opts.objectScale != 1 && opts.objectScale != 2 && opts.objectScale != 4 &&
        opts.objectScale != 8)
        usageError("--object-scale expects 1, 2, 4 or 8, got " + std::to_string(opts.objectScale));
    // Physics bodies are rigid at scale 1 (physics/scene.hpp): the demo objects cannot be scaled with them.
    // --physics-check and --water-check imply physics (their bodies are the setup's, at scale 1 too).
    if (objectScaleDemoGiven && (opts.physics || opts.physicsCheck != 0 || opts.waterCheck != 0))
        usageError("--object-scale is not allowed with --physics (rigid bodies are at scale 1)");
    if (opts.objects != 0 && opts.objectScale != 1)
        TV_LOG_INFO("demo objects: object scale %u (each object %u world voxels across per shape voxel)",
                    opts.objectScale, opts.objectScale);
    if (opts.objectsStill && opts.objects == 0)
        usageError("--objects-still requires --objects N");
    if (opts.ptReference != 0 && opts.objects != 0 && !opts.objectsStill)
        usageError("--pt-reference with --objects requires --objects-still");
    if (opts.ptReference != 0 && !opts.modelObjects.empty() && !opts.modelObjectsStill)
        usageError("--pt-reference with --model-objects requires --model-objects-still");
    // Logged once, here (objectsIgnored, above).
    if (opts.objects != 0 && objectsIgnored)
        TV_LOG_WARN("--objects is ignored with --temporal-check, --denoise-check, --taa-check, the "
                    "--cache-* checks, --stability-check, --lod-check and --edit-check");
    if (opts.objectCheck != 0) {
        if (opts.objects == 0 && opts.modelObjects.empty())
            usageError("--object-check requires --objects N (N >= 1) or --model-objects FILE");
        if (framesGiven && opts.frames != opts.objectCheck)
            usageError("--object-check " + std::to_string(opts.objectCheck) + " needs --frames " +
                       std::to_string(opts.objectCheck) + ", got " + std::to_string(opts.frames));
        opts.frames = opts.objectCheck;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.countUnique = true; // --verify's unique count is compared on the last frame
    }
    if (opts.physicsCheck != 0) {
        if (!opts.physics)
            usageError("--physics-check requires --physics");
        // The pillar (48 x 400 x 48) and the crates are sized for the terrain patch: 256 voxels or more.
        if (opts.scene != static_cast<uint32_t>(world::SceneKind::Terrain) || opts.sceneSize < 256)
            usageError("--physics-check needs --scene terrain and --scene-size of at least 256");
        if (framesGiven && opts.frames != opts.physicsCheck)
            usageError("--physics-check " + std::to_string(opts.physicsCheck) + " needs --frames " +
                       std::to_string(opts.physicsCheck) + ", got " + std::to_string(opts.frames));
        opts.frames = opts.physicsCheck;
        opts.countUnique = true; // --verify's unique count is compared on the last frame
        if (opts.objects != 0)
            TV_LOG_WARN("--objects is ignored with --physics-check (its bodies are the setup's)");
    }
    // M10 water: --water-check implies --water and --physics and needs the terrain; --water-still and
    // --water-level need --water; --pt-reference with --water needs --water-still (the water must not
    // move between the GPU and the CPU reference, as the objects).
    if (opts.waterCheck != 0) {
        opts.water = true; // implies --water and --physics
        if (opts.scene != static_cast<uint32_t>(world::SceneKind::Terrain) || opts.sceneSize < 256)
            usageError("--water-check needs --scene terrain and --scene-size of at least 256");
        if (framesGiven && opts.frames != opts.waterCheck)
            usageError("--water-check " + std::to_string(opts.waterCheck) + " needs --frames " +
                       std::to_string(opts.waterCheck) + ", got " + std::to_string(opts.frames));
        opts.frames = opts.waterCheck;
        opts.physics = true;
        opts.countUnique = true; // --verify's unique count is compared on the last frame
        if (opts.objects != 0)
            TV_LOG_WARN("--objects is ignored with --water-check (its bodies are the setup's)");
    }
    if (opts.waterStill && !opts.water)
        usageError("--water-still requires --water");
    if (opts.waterStill && opts.waterCheck != 0)
        usageError("--water-still and --water-check are mutually exclusive (the check steps the water)");
    if (opts.hasWaterLevel && !opts.water)
        usageError("--water-level requires --water");
    if (opts.hasWaterLevel && opts.waterCheck != 0)
        usageError("--water-level and --water-check are mutually exclusive (the check floods to its drop site)");
    if (opts.ptReference != 0 && opts.water && !opts.waterStill)
        usageError("--pt-reference with --water requires --water-still");
    // Water runs in the window, under --verify, under --pt-reference and under --water-check; every
    // other check turns it off.
    if (opts.water && opts.waterCheck == 0 && opts.ptReference == 0 && modes != 0 && !opts.verify) {
        TV_LOG_WARN("--water is ignored with the other checks");
        opts.water = false;
        opts.waterStill = false;
        opts.hasWaterLevel = false;
    }
    // Physics runs in the window, under --verify, under --physics-check and under --water-check; every
    // other check turns it off.
    if (opts.physics && opts.physicsCheck == 0 && opts.waterCheck == 0 && modes != 0 && !opts.verify)
        TV_LOG_WARN("--physics is interactive: it is ignored with the other checks");
    if (opts.physics && opts.objectsStill)
        TV_LOG_WARN("--objects-still is ignored with --physics (the bodies replace the demo objects)");
    if (ratioGiven && opts.denoiseCheck == 0)
        usageError("--denoise-check-ratio requires --denoise-check");
    if (tileGiven && opts.cacheReference == 0)
        usageError("--cache-reference-tile requires --cache-reference");
    if (opts.ptReferenceSpp != 0 && opts.ptReference == 0 && opts.denoiseCheck == 0 &&
        opts.cacheReference == 0 && !opts.cacheShadowCheck && opts.cacheNoiseCheck == 0)
        usageError("--pt-reference-spp requires --pt-reference, --denoise-check, --cache-reference, "
                   "--cache-shadow-check or --cache-noise-check");
    if (opts.ptReference != 0) {
        // The render size is the --render-size, or the window size when it is not given (the
        // framebuffer is at least the window size, so this is a safe lower bound).
        const uint32_t sideW = opts.renderWidth != 0 ? opts.renderWidth : opts.width;
        const uint32_t sideH = opts.renderHeight != 0 ? opts.renderHeight : opts.height;
        if (sideW < kPtMinRenderSide || sideH < kPtMinRenderSide)
            usageError("--pt-reference needs a render size of at least " + std::to_string(kPtMinRenderSide) +
                       "x" + std::to_string(kPtMinRenderSide) + ", got " + std::to_string(sideW) + "x" +
                       std::to_string(sideH));
        // Warm-up frames, then N traced frames, then one idle frame: the last frame traces nothing.
        const uint32_t minFrames = opts.ptReference + kPtWarmupFrames + 1;
        if (framesGiven && opts.frames < minFrames)
            usageError("--pt-reference " + std::to_string(opts.ptReference) + " needs --frames of at least " +
                       std::to_string(minFrames) + ", got " + std::to_string(opts.frames));
        if (!framesGiven) opts.frames = minFrames + 1;
        if (opts.ptReferenceSpp == 0) opts.ptReferenceSpp = opts.ptReference;
        if (opts.ptReference > kMaxHistory)
            usageError("--pt-reference above " + std::to_string(kMaxHistory) +
                       " is not supported: the history holds at most " + std::to_string(kMaxHistory) +
                       " samples per pixel");
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.maxSamples = opts.ptReference;
        opts.denoise = false;
        opts.taa = false;
        // M14c: an explicit --history below N keeps the cap (a windowed mean: the variance check of
        // the ReSTIR modes compares the last frame's samples, --history 1); the run then only logs
        // the luminance RMSE against the reference (runPtReference).
        if (!opts.historyGiven) opts.historyCap = std::max(opts.historyCap, opts.ptReference);
    }

    // The M5 checks test the per-pixel path tracer, so the light cache is off for them.
    const bool m5Checks = opts.ptReference != 0 || opts.temporalCheck || opts.denoiseCheck != 0 ||
                          opts.taaCheck;
    if (m5Checks) opts.lightCache = false;
    // M7: every M4..M6 check and --stability-check force LOD off (--verify and --lod-check do not;
    // --lod-check sets LOD per phase).
    if (m5Checks || cacheChecks || opts.stabilityCheck) opts.lod = false;

    if (opts.temporalCheck) {
        if (framesGiven && opts.frames < kTemporalMinFrames)
            usageError("--temporal-check needs --frames of at least " + std::to_string(kTemporalMinFrames) +
                       ", got " + std::to_string(opts.frames));
        if (!framesGiven) opts.frames = kTemporalDefaultFrames;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.taa = false;
    }
    if (opts.denoiseCheck != 0) {
        // The history must hold exactly N + 2 samples (the still camera, one per frame).
        const uint32_t frames = opts.denoiseCheck + kDenoiseExtraFrames;
        if (framesGiven && opts.frames != frames)
            usageError("--denoise-check " + std::to_string(opts.denoiseCheck) + " needs --frames " +
                       std::to_string(frames) + " (N + 2), got " + std::to_string(opts.frames));
        opts.frames = frames;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.denoise = true;
        opts.taa = false;
    }
    if (opts.taaCheck) {
        if (framesGiven && opts.frames < kTaaCheckMinFrames)
            usageError("--taa-check needs --frames of at least " + std::to_string(kTaaCheckMinFrames) +
                       ", got " + std::to_string(opts.frames));
        if (!framesGiven) opts.frames = kTaaCheckFrames;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.denoise = true;
        opts.taa = true;
        opts.sunSize = static_cast<float>(kTaaCheckSunSizeDeg);
    }

    // The light cache checks (M6): path view, cache on, denoise and TAA off, a still camera
    // except where stated (the revisit turns it, the shadow check moves the occluder).
    if (cacheChecks) {
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.denoise = false;
        opts.taa = false;
        opts.lightCache = true;
    }
    if (opts.cacheReference != 0) {
        if (framesGiven && opts.frames < opts.cacheReference)
            usageError("--cache-reference " + std::to_string(opts.cacheReference) + " needs --frames of at least " +
                       std::to_string(opts.cacheReference) + ", got " + std::to_string(opts.frames));
        if (!framesGiven) opts.frames = opts.cacheReference;
    }
    if (opts.cacheRevisitCheck) {
        if (framesGiven && opts.frames != kCacheRevisitFrames)
            usageError("--cache-revisit-check needs --frames " + std::to_string(kCacheRevisitFrames) +
                       ", got " + std::to_string(opts.frames));
        opts.frames = kCacheRevisitFrames;
    }
    if (opts.cacheShadowCheck) {
        if (opts.scene != static_cast<uint32_t>(world::SceneKind::Occluder))
            usageError("--cache-shadow-check needs --scene occluder");
        if (framesGiven && opts.frames != kCacheShadowFrames)
            usageError("--cache-shadow-check needs --frames " + std::to_string(kCacheShadowFrames) +
                       ", got " + std::to_string(opts.frames));
        opts.frames = kCacheShadowFrames;
        opts.hasSun = true;
        opts.sun[0] = static_cast<float>(kCacheShadowSunAzimuthDeg);
        opts.sun[1] = static_cast<float>(kCacheShadowSunElevationDeg);
    }
    if (opts.cacheNoiseCheck != 0) {
        const uint32_t frames = kCacheNoisePhases * opts.cacheNoiseCheck; // four phases of F frames
        if (framesGiven && opts.frames != frames)
            usageError("--cache-noise-check " + std::to_string(opts.cacheNoiseCheck) + " needs --frames " +
                       std::to_string(frames) + " (4 F), got " + std::to_string(opts.frames));
        opts.frames = frames;
    }

    if (opts.stabilityCheck) {
        if (framesGiven && opts.frames != kStabilityFrames)
            usageError("--stability-check needs --frames " + std::to_string(kStabilityFrames) +
                       ", got " + std::to_string(opts.frames));
        opts.frames = kStabilityFrames;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.denoise = true;
        opts.taa = true;
    }
    if (opts.lodCheck != 0) {
        const uint32_t frames = kLodCheckPhases * opts.lodCheck; // two phases of F frames
        if (framesGiven && opts.frames != frames)
            usageError("--lod-check " + std::to_string(opts.lodCheck) + " needs --frames " +
                       std::to_string(frames) + " (2 F), got " + std::to_string(opts.frames));
        opts.frames = frames;
        opts.view = static_cast<uint32_t>(DebugView::PathTraced);
        opts.countUnique = true; // the phases' stats (averageSteps)
    }
    if (opts.streamCheck) {
        if (framesGiven && opts.frames != kStreamCheckFrames)
            usageError("--stream-check runs " + std::to_string(kStreamCheckFrames) + " frames; --frames " +
                       std::to_string(kStreamCheckFrames) + " or none");
        opts.frames = kStreamCheckFrames;
        opts.view = static_cast<uint32_t>(DebugView::Shaded);
        opts.countUnique = true;  // the traversal check compares the unique count on its frames
        opts.lod = true;          // the exact comparison is with LOD on ...
        opts.lodBias = opts.streamBias; // ... at the streaming bias (a streamed view is exact then)
    }
    if (opts.coarseCheck) {
        if (framesGiven && opts.frames != kCoarseCheckFrames)
            usageError("--coarse-check runs " + std::to_string(kCoarseCheckFrames) + " frames; --frames " +
                       std::to_string(kCoarseCheckFrames) + " or none");
        opts.frames = kCoarseCheckFrames;
        opts.view = static_cast<uint32_t>(DebugView::Shaded);
        opts.lod = true;                // the image is rendered with LOD on ...
        opts.lodBias = opts.streamBias; // ... at the streaming bias, as the CPU rays are
    }
    if (opts.editCheck) {
        if (framesGiven) usageError("--edit-check runs its script to the end; --frames is not allowed");
        opts.frames = kEditCheckMaxFrames; // a cap: the script ends the run when every edit has settled
        opts.view = static_cast<uint32_t>(DebugView::Shaded); // the traversal check does not need the path view
        opts.countUnique = true;  // the unique count is compared on the last frame
    }

    const bool needsLastFrame = opts.verify || !opts.screenshot.empty();
    if (needsLastFrame && framesGiven && opts.frames == 0)
        usageError("--verify and --screenshot need at least one frame; --frames 0 is not allowed with them");
    // A verify or screenshot run needs a last frame to read back, so it defaults to a few frames.
    if (needsLastFrame && !framesGiven && opts.ptReference == 0 && !opts.temporalCheck &&
        opts.denoiseCheck == 0 && !cacheChecks)
        opts.frames = kVerifyFrames;
    // M11 --backend-check: 2 F frames, still, shaded; the verify check runs on the last (hardware)
    // frame. Set here, after the defaults above, which would otherwise pick --frames for verify.
    if (opts.backendCheck != 0) {
        if (framesGiven) usageError("--backend-check runs 2 F frames; --frames is not allowed");
        if (backendGiven) usageError("--backend-check fixes the backends; --backend is not allowed");
        if (opts.renderWidth == 0 || opts.renderHeight == 0)
            usageError("--backend-check needs --render-size WxH");
        opts.frames = 2 * opts.backendCheck; // F compute frames, then F hardware frames
        opts.view = static_cast<uint32_t>(DebugView::Shaded);
        opts.verify = true;
    }
    // --verify always counts unique voxels so the GPU count can be compared (--no-count does not
    // turn that off).
    if (opts.verify) opts.countUnique = true;
    if (opts.hwExpect != 0) {
        if (!opts.verify)
            usageError("--hw-expect needs --verify (or --backend-check)");
        if (opts.backend != BackendOption::Hardware && opts.backendCheck == 0)
            usageError("--hw-expect needs --backend hw (or --backend-check)");
    }
    // M14a: --benchmark runs the scenarios' own scenes and settings (bench::configureScenario); it is not a check.
    if (benchOptionGiven && opts.benchmark.empty())
        usageError("--bench-out, --bench-frames, --bench-warmup, --bench-small, --bench-terrain-size and --bench-content need --benchmark");
    if (!opts.benchmark.empty()) {
        if (modes != 0 || opts.verify || opts.backendCheck != 0)
            usageError("--benchmark cannot be combined with --verify or a check mode");
        if (framesGiven) usageError("--benchmark sets its own frame count (--bench-frames, --bench-warmup)");
        opts.vsync = false;
        if (!validationGiven) opts.validation = false;
    }
    // Last, so that no option above can change the check modes after this count.
    opts.checkRun = modes != 0;
    return opts;
}

// True when the framebuffer no longer matches the swapchain extent (used for SUBOPTIMAL).
static bool framebufferDiffers(const Window& window, VkExtent2D extent) {
    int w = 0;
    int h = 0;
    window.framebufferSize(w, h);
    return w < 0 || h < 0 || static_cast<uint32_t>(w) != extent.width ||
           static_cast<uint32_t>(h) != extent.height;
}

// Owns every object that holds Vulkan or GLFW state. Everything is destroyed when this returns
// (in reverse declaration order), so validation messages emitted during teardown are counted by
// the caller. validationActive receives Context::validationActive(). runFailed is set when
// --verify found a mismatch or could not run, when --screenshot could not be written, or when
// the last frame of a verify/screenshot run was not rendered. skipped is set (and nothing is
// rendered) when a check run needs hardware ray tracing that the device does not have.
// ---------------------------------------------------------------------------------------------
// M13 content (src/content, docs/PLAN.md M13): --scene models (content::modelScene, streamed like the
// terrain) and --model-objects (one moving voxel object per part of a glTF). Everything that needs no
// GPU is loaded before the window (loadImportedContent), so the material table is complete before the
// first upload; the model objects are placed once the scene's default camera is known.

// --model-objects placement (metres; voxels per metre are the model's --model-vpm, see placeModelParts).
// Other scenes: the parts stand this far ahead of the camera, and the camera is kept this far in front of
// the parts in --scene models.
constexpr double kModelObjectMetres = 3.0;
constexpr double kModelObjectStillFraction = 0.25; // --model-objects-still: the pose at 25 % of the clip
// --scene models (content::modelScene): the row's centre and ground (the scene's layout, model.hpp) and the
// gap between the row's front and the parts' back.
constexpr double kModelRowCentre = 32768.0;
constexpr double kModelRowGroundY = 30000.0;
constexpr double kModelRowGapMetres = 1.0;
// --model-objects with more than this many voxels in their parts is worth a warning (memory, build time).
constexpr uint64_t kModelPartVoxelsWarn = 20000000ull;

// --model-objects: one glTF, voxelized into its parts (one object slot each, after the demo objects).
struct ModelParts {
    std::unique_ptr<content::VoxelModel> model;
    std::vector<content::VoxelModel::Part> parts; // the shapes (the objects point at them)
    int32_t animation = -1;                       // the clip's index; -1 = the rest pose
    double duration = 0.0;                        // the clip's duration (s); 0 without a clip
    bool still = false;                           // --model-objects-still
    content::Placement placement;                 // set by placeModelParts
    std::vector<voxel::RigidTransform> transforms; // scratch for partTransforms
    std::vector<voxel::SceneObject> objects;       // one per part, in part order
};

// The settings of every model of the run (--model-vpm, --model-palette-vpm).
content::ModelSettings modelSettings(const AppOptions& options) {
    content::ModelSettings settings;
    settings.voxelsPerMetre = static_cast<double>(options.modelVpm);
    settings.paletteVoxelsPerMetre = static_cast<double>(options.modelPaletteVpm);
    return settings;
}

// One line per model of --scene models, from the instances content::modelScene built (each file is
// loaded once; instance i is --model i): triangles, groups, palette sizes and the loader's warnings.
void logModelInstances(const std::vector<std::string>& files, const content::ModelSceneSource& source) {
    for (size_t i = 0; i < source.instanceCount(); ++i) {
        const content::VoxelModel& model = *source.instance(i).model;
        const std::string name = i < files.size() ? files[i] : "model " + std::to_string(i);
        content::TriangleSoup soup;
        model.buildSoup(-1, 0.0, content::Placement{}, soup);
        std::string palettes;
        size_t colours = 0;
        for (const content::SoupGroup& group : model.groups()) {
            palettes += (palettes.empty() ? "" : ",") + std::to_string(group.palette.size());
            colours += group.palette.size();
        }
        for (const std::string& warning : model.gltf().warnings)
            TV_LOG_WARN("model '%s': %s", name.c_str(), warning.c_str());
        TV_LOG_INFO("model '%s': %zu triangles, %zu groups, palette sizes [%s] (%zu colours)",
                    name.c_str(), soup.triangles.size(), model.groups().size(), palettes.c_str(), colours);
    }
}

// The pose time (s) of the parts at `clock` (s, advanced per frame): the clip modulo its duration, or
// 25 % of it with --model-objects-still; 0 without a clip.
double modelPoseTime(const ModelParts& mp, double clock) {
    if (mp.animation < 0 || mp.duration <= 0.0) return 0.0;
    if (mp.still) return kModelObjectStillFraction * mp.duration;
    return std::fmod(clock, mp.duration);
}

// Each part's transform at `clock` (partTransforms): prevTransform takes last frame's transform.
void updateModelParts(ModelParts& mp, double clock) {
    mp.model->partTransforms(mp.animation, modelPoseTime(mp, clock), mp.placement, mp.transforms);
    for (size_t i = 0; i < mp.objects.size(); ++i) {
        mp.objects[i].prevTransform = mp.objects[i].transform;
        mp.objects[i].transform = mp.transforms[i];
    }
}

// --model-objects: loads `file` into `table` and voxelizes its parts. `animName` picks the clip ("" = the
// first clip, or the rest pose when the file has none). Logs the parts, voxels and build time.
bool loadModelParts(const std::string& file, const std::string& animName, bool still,
                    content::MaterialTable& table, const content::ModelSettings& settings,
                    std::unique_ptr<ModelParts>& out) {
    const auto start = std::chrono::steady_clock::now();
    auto mp = std::make_unique<ModelParts>();
    mp->model = std::make_unique<content::VoxelModel>();
    mp->still = still;
    std::string error;
    if (!mp->model->load(file, table, settings, &error)) {
        TV_LOG_ERROR("model objects '%s': %s", file.c_str(), error.c_str());
        return false;
    }
    const content::GltfModel& gltf = mp->model->gltf();
    if (!animName.empty()) {
        mp->animation = mp->model->animation(animName); // --model-anim was checked against the file at parse
        if (mp->animation < 0) {
            TV_LOG_ERROR("model objects '%s': no animation '%s'", file.c_str(), animName.c_str());
            return false;
        }
    } else if (!gltf.animations.empty()) {
        mp->animation = 0;
    }
    if (mp->animation >= 0) mp->duration = static_cast<double>(gltf.animations[static_cast<size_t>(mp->animation)].duration);
    if (!mp->model->buildParts(mp->parts, &error)) {
        TV_LOG_ERROR("model objects '%s': %s", file.c_str(), error.c_str());
        return false;
    }
    if (mp->parts.empty()) {
        TV_LOG_ERROR("model objects '%s': no mesh parts", file.c_str());
        return false;
    }
    uint64_t voxels = 0;
    for (const content::VoxelModel::Part& part : mp->parts) voxels += part.shape->stats().voxelCount;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const std::string clip = mp->animation >= 0 ? gltf.animations[static_cast<size_t>(mp->animation)].name : "rest pose";
    TV_LOG_INFO("model objects '%s': %zu parts, %llu part voxels (%.2f M) at object scale %u, clip '%s' (%.2f s%s), "
                "built in %.1f ms",
                file.c_str(), mp->parts.size(), static_cast<unsigned long long>(voxels),
                static_cast<double>(voxels) / 1e6, settings.objectScale, clip.c_str(), mp->duration,
                still ? ", still at 25 %" : "", ms);
    if (voxels > kModelPartVoxelsWarn)
        TV_LOG_WARN("model objects '%s': %llu part voxels is above %llu (memory and build time grow with the "
                    "voxels per metre; lower --model-vpm to shrink them)",
                    file.c_str(), static_cast<unsigned long long>(voxels),
                    static_cast<unsigned long long>(kModelPartVoxelsWarn));
    out = std::move(mp);
    return true;
}

// The model's rest bounds relative to its origin (the placement's position), in voxels: metres times the
// model's own voxels per metre (--model-vpm), per axis.
void modelBoundsVoxels(const ModelParts& mp, double lo[3], double hi[3]) {
    double mn[3] = {0.0, 0.0, 0.0};
    double mx[3] = {0.0, 0.0, 0.0};
    mp.model->boundsMetres(mn, mx);
    const double vpm = mp.model->settings().voxelsPerMetre;
    for (int i = 0; i < 3; ++i) {
        lo[i] = mn[i] * vpm;
        hi[i] = mx[i] * vpm;
    }
}

// The objects of the parts, at their pose at the start (prevTransform = transform), and the log line.
void finishModelParts(ModelParts& mp) {
    mp.objects.assign(mp.parts.size(), voxel::SceneObject{});
    for (size_t i = 0; i < mp.parts.size(); ++i) mp.objects[i].shape = mp.parts[i].shape.get();
    updateModelParts(mp, 0.0);
    for (voxel::SceneObject& object : mp.objects) object.prevTransform = object.transform;
    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};
    modelBoundsVoxels(mp, lo, hi);
    TV_LOG_INFO("model objects: origin at (%.0f, %.0f, %.0f) voxels, bottom at y %.0f, %.0f voxels per metre",
                mp.placement.position[0], mp.placement.position[1], mp.placement.position[2],
                mp.placement.position[1] + lo[1], mp.model->settings().voxelsPerMetre);
}

// --scene models: the parts stand in front of the row, the way the row faces (its fronts face +z, the camera's
// side): x centred on the scene centre, the parts' back (min z) kModelRowGapMetres in front of the deepest
// instance's max z (the largest max z over the instances), the bottom at kModelRowGroundY. Then the camera
// is moved back in +z if it is not kModelObjectMetres in front of the parts' front (its yaw and pitch stay).
void placeModelPartsInRow(ModelParts& mp, const content::ModelSceneSource& row, Camera& camera) {
    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};
    modelBoundsVoxels(mp, lo, hi);
    const double vpm = mp.model->settings().voxelsPerMetre;
    double rowMaxZ = kModelRowCentre;
    bool any = false;
    for (size_t i = 0; i < row.instanceCount(); ++i) {
        ivec3 lo3{};
        ivec3 hi3{};
        row.instanceBounds(i, lo3, hi3);
        rowMaxZ = any ? std::max(rowMaxZ, static_cast<double>(hi3.z)) : static_cast<double>(hi3.z);
        any = true;
    }
    mp.placement = content::Placement{};
    mp.placement.position[0] = std::round(kModelRowCentre - 0.5 * (lo[0] + hi[0]));
    mp.placement.position[1] = std::round(kModelRowGroundY - lo[1]);
    mp.placement.position[2] = std::round(rowMaxZ + kModelRowGapMetres * vpm - lo[2]);
    const double front = mp.placement.position[2] + hi[2];
    const double minCameraZ = front + kModelObjectMetres * vpm;
    if (static_cast<double>(camera.position.z) < minCameraZ) {
        TV_LOG_INFO("model objects: camera moved back %.0f voxels (3 m in front of the parts)",
                    minCameraZ - static_cast<double>(camera.position.z));
        camera.position.z = static_cast<float>(minCameraZ);
    }
    finishModelParts(mp);
}

// The origin v that keeps the footprint [v + lo, v + hi] inside [min, max]; centred when it is wider.
double clampFootprint(double v, double lo, double hi, double min, double max) {
    const double a = min - lo;
    const double b = max - hi;
    if (a > b) return 0.5 * (a + b);
    return std::clamp(v, a, b);
}

// Other scenes: the parts stand kModelObjectMetres ahead of the camera (horizontally, along its view), their
// footprint clamped inside the scene's horizontal bounds (the streamed source's; for a resident scene the
// centred square of sceneSize), unrotated, on the surface under the footprint's centre. A streamed scene reads
// the source itself (contentRange, then the voxel column generated chunk by chunk from the top; its
// chunks need not be resident yet; top = the highest solid voxel + 1, or groundY when it has none); a resident one reads columnTop (groundY where the column is empty).
void placeModelPartsAhead(ModelParts& mp, const Camera& camera, const voxel::World& target,
                          const voxel::ChunkSource* streamed, int32_t groundY, uint32_t sceneSize) {
    double lo[3] = {0.0, 0.0, 0.0};
    double hi[3] = {0.0, 0.0, 0.0};
    modelBoundsVoxels(mp, lo, hi);
    const double vpm = mp.model->settings().voxelsPerMetre;
    const vec3 forward = camera.forward();
    double dx = static_cast<double>(forward.x);
    double dz = static_cast<double>(forward.z);
    double length = std::sqrt(dx * dx + dz * dz);
    if (length < 1e-6) {
        dx = 0.0;
        dz = -1.0;
        length = 1.0;
    }
    const double distance = kModelObjectMetres * vpm;
    double x = static_cast<double>(camera.position.x) + dx / length * distance;
    double z = static_cast<double>(camera.position.z) + dz / length * distance;
    ivec3 bMin{};
    ivec3 bMax{};
    if (streamed) {
        bMin = streamed->boundsMin();
        bMax = streamed->boundsMax();
    } else {
        const int32_t half = static_cast<int32_t>(sceneSize / 2);
        bMin = ivec3(32768 - half, 32768 - half, 32768 - half);
        bMax = ivec3(32768 + half, 32768 + half, 32768 + half);
    }
    x = clampFootprint(x, lo[0], hi[0], bMin.x, bMax.x);
    z = clampFootprint(z, lo[2], hi[2], bMin.z, bMax.z);
    const double cx = x + 0.5 * (lo[0] + hi[0]);
    const double cz = z + 0.5 * (lo[2] + hi[2]);
    double top = static_cast<double>(groundY);
    if (streamed) {
        // contentRange takes the chunk column's min corner (a multiple of the chunk size).
        const double size = static_cast<double>(voxel::kChunkSize);
        const int32_t colX = static_cast<int32_t>(std::floor(cx / size) * size);
        const int32_t colZ = static_cast<int32_t>(std::floor(cz / size) * size);
        int32_t yMin = 0;
        int32_t yMax = 0;
        if (streamed->contentRange(colX, colZ, yMin, yMax) && yMax > yMin) {
            // contentRange is conservative, so generate the single voxel column under the footprint
            // centre, chunk by chunk from the top, and stand on its highest solid voxel.
            const ivec3 local(static_cast<int32_t>(std::floor(cx)) - colX, 0,
                              static_cast<int32_t>(std::floor(cz)) - colZ);
            const int32_t chunk = static_cast<int32_t>(voxel::kChunkSize);
            const int32_t firstY = static_cast<int32_t>(std::floor(static_cast<double>(yMin) / size)) * chunk;
            bool found = false;
            for (int32_t cy = static_cast<int32_t>(std::floor(static_cast<double>(yMax - 1) / size)) * chunk;
                 cy >= firstY && !found; cy -= chunk) {
                voxel::VoxelTree column(voxel::kChunkLevel);
                const ivec3 chunkMin(colX, cy, colZ);
                streamed->generate(chunkMin, local, ivec3(local.x + 1, chunk, local.z + 1), column);
                for (int32_t y = chunk - 1; y >= 0; --y) {
                    if (column.isSolid(ivec3(local.x, y, local.z))) {
                        top = static_cast<double>(cy + y + 1);
                        found = true;
                        break;
                    }
                }
            }
        }
    } else {
        top = static_cast<double>(columnTop(target, static_cast<float>(cx), static_cast<float>(cz), groundY, sceneSize));
    }
    mp.placement = content::Placement{};
    mp.placement.position[0] = std::round(x);
    mp.placement.position[1] = std::round(top - lo[1]);
    mp.placement.position[2] = std::round(z);
    finishModelParts(mp);
}

// The resident tree of a chunk source (--stream-check with --scene models): every chunk of the source's
// columns, within their content ranges, that may have content, generated whole and copied brick by brick
// (the same voxels as the stream makes). The stream's own check compares against it.
void buildResidentFromSource(const voxel::ChunkSource& source, voxel::VoxelTree& full) {
    constexpr int32_t kSize = voxel::kChunkSize;
    constexpr int32_t kBrick = 4;
    constexpr size_t kMaxThreads = 8;
    auto floorChunk = [](int32_t v) { return v - (((v % kSize) + kSize) % kSize); };
    const ivec3 lo = source.boundsMin();
    const ivec3 hi = source.boundsMax();
    // The chunks with content, in scan order (x, z, then y from the bottom).
    std::vector<ivec3> chunks;
    for (int32_t x = floorChunk(lo.x); x < hi.x; x += kSize) {
        for (int32_t z = floorChunk(lo.z); z < hi.z; z += kSize) {
            int32_t yMin = 0;
            int32_t yMax = 0;
            if (!source.contentRange(x, z, yMin, yMax)) continue;
            for (int32_t y = floorChunk(yMin); y < yMax; y += kSize) {
                const ivec3 chunkMin(x, y, z);
                if (source.mayHaveContent(chunkMin)) chunks.push_back(chunkMin);
            }
        }
    }
    // M13c: the chunks are generated in batches of up to kMaxThreads at once (ChunkSource::generate is thread-safe,
    // and the chunks are disjoint), then copied into `full` brick by brick on this thread, in scan order.
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, kMaxThreads);
    std::vector<std::unique_ptr<voxel::VoxelTree>> batch;
    std::vector<voxel::VoxelAttr> attrs;
    for (size_t first = 0; first < chunks.size(); first += threads) {
        const size_t count = std::min(threads, chunks.size() - first);
        batch.clear();
        batch.resize(count);
        std::vector<std::exception_ptr> errors(count);
        std::vector<std::thread> pool;
        pool.reserve(count);
        try {
            for (size_t i = 0; i < count; ++i) {
                pool.emplace_back([&, i] {
                    try {
                        batch[i] = std::make_unique<voxel::VoxelTree>(voxel::kChunkLevel);
                        source.generate(chunks[first + i], ivec3(0, 0, 0), ivec3(kSize, kSize, kSize), *batch[i]);
                    } catch (...) {
                        errors[i] = std::current_exception();
                    }
                });
            }
        } catch (...) {
            // A thread could not start: the started ones must finish before the error leaves (a joinable
            // std::thread destroyed on unwind would call std::terminate).
            for (std::thread& t : pool) t.join();
            throw;
        }
        for (std::thread& t : pool) t.join();
        for (const std::exception_ptr& e : errors)
            if (e) std::rethrow_exception(e);
        for (size_t i = 0; i < count; ++i) {
            const ivec3 chunkMin = chunks[first + i];
            for (int32_t bz = 0; bz < kSize; bz += kBrick) {
                for (int32_t by = 0; by < kSize; by += kBrick) {
                    for (int32_t bx = 0; bx < kSize; bx += kBrick) {
                        attrs.clear();
                        const uint64_t mask = batch[i]->readBrick(ivec3(bx, by, bz), &attrs);
                        if (mask != 0) full.writeBrick(chunkMin + ivec3(bx, by, bz), mask, attrs.data());
                    }
                }
            }
        }
    }
}

// Everything M13 loads before the window (runApp): the material table (the built-in entries, then the
// imports) and the models of --scene models and the parts of --model-objects.
struct ImportedContent {
    content::MaterialTable materials{content::kFirstImportedMaterial};
    std::shared_ptr<content::ModelSceneSource> models;
    world::SceneInfo modelsInfo;
    std::unique_ptr<ModelParts> parts;
    MaterialsLayout materialsLayout; // M13b --scene materials: the objects and their interned materials
};

// The M13 content loaded before the window: the models of --scene models (content::modelScene, with a
// log line per file) and the parts of --model-objects. Both intern their palettes into `table`.
bool loadImportedContent(const AppOptions& options, ImportedContent& imported) {
    content::MaterialTable& table = imported.materials;
    // The built-in entries are those of defaultMaterials: the ids below the reserved count with set(), the
    // rest copied as they were, so a run without imports has exactly the array it had before.
    {
        std::vector<GpuMaterial> builtin(kMaxMaterials);
        defaultMaterials(std::span<GpuMaterial, kMaxMaterials>(builtin));
        for (uint32_t id = 0; id < content::kFirstImportedMaterial; ++id)
            table.set(static_cast<uint16_t>(id), builtin[id]);
        const std::span<GpuMaterial, kMaxMaterials> entries = table.entries();
        std::copy(builtin.begin() + content::kFirstImportedMaterial, builtin.end(),
                  entries.begin() + content::kFirstImportedMaterial);
    }
    if (options.materials) imported.materialsLayout = internMaterialsScene(table, options.sceneSize, options.furnace);
    const content::ModelSettings settings = modelSettings(options);
    if (options.models) {
        // Each file is loaded once: modelScene builds the instances (and their palettes); the per-model
        // lines come from those instances.
        std::vector<std::filesystem::path> files;
        for (const std::string& file : options.modelFiles) files.emplace_back(file);
        const auto start = std::chrono::steady_clock::now();
        std::string error;
        imported.models = content::modelScene(files, options.sceneSize, settings, table, &imported.modelsInfo, &error);
        if (!imported.models) {
            TV_LOG_ERROR("--scene models: %s", error.c_str());
            return false;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        logModelInstances(options.modelFiles, *imported.models);
        TV_LOG_INFO("models scene: %s (built in %.1f ms)", imported.modelsInfo.description.c_str(), ms);
    }
    if (!options.modelObjects.empty()) {
        // M13c: --model-objects-scale applies to the parts only (the --scene models rows are not scaled).
        content::ModelSettings partSettings = settings;
        partSettings.objectScale = options.modelObjectsScale;
        if (!loadModelParts(options.modelObjects, options.modelAnim, options.modelObjectsStill, table, partSettings,
                            imported.parts))
            return false;
    }
    // Object slots: the demo objects, then the parts, then the hull (--water, the last slot). The hull's slot
    // is always counted, so the limit holds whether or not the hull is on.
    if (imported.parts) {
        const uint64_t slots = static_cast<uint64_t>(imported.parts->parts.size()) + options.objects + 1;
        if (slots > kMaxObjectSlots) {
            TV_LOG_ERROR("--model-objects: %zu parts with --objects %u and the hull need %llu object slots, "
                         "more than the %u available (lower --objects or use a smaller model)",
                         imported.parts->parts.size(), options.objects, static_cast<unsigned long long>(slots),
                         kMaxObjectSlots);
            return false;
        }
    }
    return true;
}

static void runScoped(const AppOptions& options, ImportedContent& imported, bool& validationActive,
                      bool& runFailed, bool& skipped, bench::Run* bench = nullptr) {
    // M13: the imported content (runApp) is the material table's owner: its built-in entries, then the imports.
    content::MaterialTable& materialTable = imported.materials;
    std::shared_ptr<content::ModelSceneSource>& modelsSource = imported.models;
    const world::SceneInfo& modelsInfo = imported.modelsInfo;
    std::unique_ptr<ModelParts>& modelParts = imported.parts;

    // Declaration order matters for destruction: the render-side objects declared last go first,
    // then Swapchain, Context and Window.
    WindowDesc windowDesc;
    windowDesc.width = static_cast<int>(options.width);
    windowDesc.height = static_cast<int>(options.height);
    Window window(windowDesc);
    window.setTitle("TruVoxel M6 - light cache");

    ContextDesc contextDesc;
    contextDesc.enableValidation = options.validation;
    Context context(contextDesc, window);
    validationActive = context.validationActive();

    window.waitWhileMinimized();
    if (window.shouldClose()) {
        if (options.verify || !options.screenshot.empty() || options.ptReference != 0)
            runFailed = true; // no frame was rendered
        return;
    }

    int fbWidth = 0;
    int fbHeight = 0;
    window.framebufferSize(fbWidth, fbHeight);
    Swapchain swapchain(context, static_cast<uint32_t>(fbWidth), static_cast<uint32_t>(fbHeight),
                        options.vsync);

    const VkDevice device = context.device();

    std::vector<FrameSync> frames;
    frames.reserve(kFramesInFlight);
    for (uint32_t i = 0; i < kFramesInFlight; ++i)
        frames.push_back(createFrameSync(device, context.queueFamily()));

    // The CPU scene. Built once; uploaded to the GPU below. Lives until the end of the function
    // (--verify reads it after the frames).
    const auto sceneKind = static_cast<world::SceneKind>(options.scene);
    // M12 --stream: no tree is built. The terrain is a chunk source (world::terrainSource) that the
    // world asks for the chunks its tiers need; the tree stays empty for the checks that read it.
    const bool streaming = options.stream;
    voxel::VoxelTree tree(8);
    world::SceneInfo sceneInfo;
    std::shared_ptr<voxel::ChunkSource> streamSource;
    if (options.models) {
        // M13: --scene models is streamed like the terrain; its source and info were loaded above.
        streamSource = modelsSource;
        sceneInfo = modelsInfo;
        TV_LOG_INFO("scene: %s (streamed: chunks made as the camera moves; no whole tree)",
                    sceneInfo.description.c_str());
    } else if (options.materials) {
        sceneInfo = buildMaterialsScene(tree, imported.materialsLayout, options.sceneSize, options.furnace);
        const voxel::TreeStats treeStats = tree.stats();
        TV_LOG_INFO("scene: %s (%llu voxels, %llu nodes, %.2f MiB CPU, built in %.3f s)",
                    sceneInfo.description.c_str(), static_cast<unsigned long long>(treeStats.voxelCount),
                    static_cast<unsigned long long>(treeStats.nodeCount),
                    static_cast<double>(treeStats.bytes) / kMiB, sceneInfo.buildSeconds);
    } else if (streaming) {
        streamSource = world::terrainSource(options.sceneSize, /*watertight*/ true, &sceneInfo);
        TV_LOG_INFO("scene: %s (streamed: chunks made as the camera moves; no whole tree)",
                    sceneInfo.description.c_str());
    } else {
        sceneInfo = world::buildScene(tree, sceneKind, options.sceneSize);
        const voxel::TreeStats treeStats = tree.stats();
        TV_LOG_INFO("scene: %s (%llu voxels, %llu nodes, %.2f MiB CPU, built in %.3f s)",
                    sceneInfo.description.c_str(), static_cast<unsigned long long>(treeStats.voxelCount),
                    static_cast<unsigned long long>(treeStats.nodeCount),
                    static_cast<double>(treeStats.bytes) / kMiB, sceneInfo.buildSeconds);
    }

    // Render-side objects. Declared after Swapchain so they are destroyed before it.
    // Construction order: allocator and heap first (everything below may allocate or hold indices
    // from them), then the deletion queue (pushed to by the pipelines, the graph, the scene and
    // the renderer, and the swapchain recreation), then the objects that hold references to any
    // of those. Teardown is the reverse: renderer, readbacks, scene, uploader, graph, debugText,
    // profiler, pipelines, deletions (already flushed explicitly at shutdown), heap, allocator.
    DeviceAllocator allocator(context);
    BindlessHeap heap(context);
    DeletionQueue deletions;
    PipelineManager pipelines(context, heap);
    GpuProfiler profiler(context, kFramesInFlight);
    DebugText debugText(context, allocator, kFramesInFlight);
    RenderGraph graph(context, allocator, heap, profiler, deletions);
    Uploader uploader(context, allocator);
    GpuVoxelScene gpuScene(context, allocator);
    GpuObjectPool objectPool(context, allocator, uploader, deletions); // M8 object shapes
    ImageReadback verifyReadback(context, allocator);
    ImageReadback screenshotReadback(context, allocator);
    ImageReadback denoiseReadback(context, allocator);
    ImageReadback taaReadback(context, allocator);
    ImageReadback hdrA(context, allocator); // --stability-check, --lod-check: frames period-2
    ImageReadback hdrB(context, allocator); // ... and period-1 (the HDR image, after TAA)
    VoxelRenderer renderer(context, allocator, heap, pipelines, deletions, kFramesInFlight);
    // M11: --backend-check and a check run with --backend hw need hardware ray tracing; without it
    // they skip (exit code 77). Other runs warn and render with compute (see hwOn below).
    if (options.hwCompactMinKiB != AppOptions::kHwCompactDefault) renderer.setHwCompactMinKiB(options.hwCompactMinKiB);
    const bool hwAvailable = renderer.hardwareRtAvailable();
    const bool hwRequired = options.backendCheck != 0 ||
                            (options.checkRun && options.backend == BackendOption::Hardware);
    if (hwRequired && !hwAvailable) {
        TV_LOG_WARN("skipped: hardware ray tracing is not available (--backend hw or --backend-check)");
        skipped = true;
        deletions.flush();
        for (FrameSync& frame : frames) {
            vkDestroySemaphore(device, frame.imageAvailable, nullptr);
            vkDestroyFence(device, frame.inFlight, nullptr);
            vkDestroyCommandPool(device, frame.pool, nullptr);
        }
        frames.clear();
        return;
    }

    // 4096 entries are 128 KiB: the table lives on the heap (MaterialTable), the span is what the code
    // passes on. M13: its built-in entries are the defaultMaterials of the run's start, its imports
    // (--scene models, --model-objects) are interned already.
    const std::span<const GpuMaterial, kMaxMaterials> materials(materialTable.entries());
    if (options.models || modelParts || options.materials)
        TV_LOG_INFO("material table: %u entries of %u (%u built-in), %llu full hits",
                    materialTable.size(), kMaxMaterials, materialTable.reserved(),
                    static_cast<unsigned long long>(materialTable.fullHits()));
    // M8: the scene is a voxel::World built from the tree (the same voxels, LOD and lights). Edits
    // change the world; the GPU copy is updated in place per commit. The tree stays for the checks
    // that read it.
    voxel::World voxelWorld = streaming
                                  ? voxel::World(8, lodMaterials(materials), options.editWorkers)
                                  : voxel::World::fromTree(tree, lodMaterials(materials), options.editWorkers);
    if (streaming) {
        voxelWorld.setSource(streamSource);
        // M13e: coarse generation is on (the default) unless --stream-exact. The checks that compare the streamed
        // world with the resident one, or read its GPU copy against the CPU traversal (--verify), run exact.
        voxelWorld.setCoarseGeneration(!(options.streamExact || options.streamCheck || options.verify));
    }
    LightList lights = buildLightList(voxelWorld.view(), materials);
    gpuScene.upload(voxelWorld, materials, lights, uploader, deletions, 0);
    // M11: the hardware scene follows the world. It is built by the first frame whose backend is
    // hardware (hwSceneStale), so a compute run never builds the boxes.
    bool hwSceneStale = true;
    TV_LOG_INFO("GPU scene: %.2f MiB (%llu voxels, %llu live nodes)",
                static_cast<double>(gpuScene.bytes()) / kMiB,
                static_cast<unsigned long long>(gpuScene.voxelCount()),
                static_cast<unsigned long long>(gpuScene.nodeCount()));

    // --cache-shadow-check: the occluder moved (variant 1). Its tree, materials and light list are
    // built as at startup and uploaded mid-run; the variant-0 tree stays for the shadow masks.
    voxel::VoxelTree movedTree(8);
    std::vector<GpuMaterial> movedStore(kMaxMaterials);
    const std::span<const GpuMaterial, kMaxMaterials> movedMaterials(movedStore);
    LightList movedLights;
    if (options.cacheShadowCheck) {
        const world::SceneInfo movedInfo = world::buildScene(movedTree, sceneKind, options.sceneSize, 1);
        defaultMaterials(std::span<GpuMaterial, kMaxMaterials>(movedStore));
        movedLights = buildLightList(movedTree, movedMaterials);
        TV_LOG_INFO("cache-shadow: variant 1 built (%s), uploaded at frame %u", movedInfo.description.c_str(),
                    kCacheShadowChangeFrame);
    }

    // Wait stage for the swapchain's acquire semaphore. The first use of the swapchain image is
    // the present-pass colour attachment, so the layout transition only has to wait for colour
    // output; the compute passes that precede it may run before the image is acquired.
    constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    GraphicsPipelineDesc presentDesc;
    presentDesc.vertexShader = "fullscreen.vert";
    presentDesc.fragmentShader = "present.frag";
    presentDesc.colorFormats = {swapchain.format()};
    const PipelineHandle present = pipelines.createGraphics(presentDesc);
    VkFormat presentFormat = swapchain.format();

    // Rebuilds the swapchain for the current framebuffer size. Returns false if the surface is
    // not ready (the swapchain is then unchanged); the caller retries on a later frame. The
    // present pipeline is updated only when the swapchain format changed.
    uint64_t frameNumber = 0;
    auto recreateSwapchain = [&]() -> bool {
        int w = 0;
        int h = 0;
        window.framebufferSize(w, h);
        if (w <= 0 || h <= 0) return false;
        if (!swapchain.recreate(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) return false;
        if (swapchain.format() != presentFormat) {
            presentFormat = swapchain.format();
            pipelines.setColorFormats(present, {presentFormat}, deletions, frameNumber);
        }
        return true;
    };

    // Interactive state. The camera starts at the scene's view or the --camera override.
    Camera camera = sceneInfo.defaultCamera;
    if (options.hasCamera) {
        camera.position = vec3(options.camera[0], options.camera[1], options.camera[2]);
        camera.yaw = static_cast<float>(options.camera[3] * kDegToRad);
        camera.pitch = static_cast<float>(options.camera[4] * kDegToRad);
    }
    // --taa-check: the scene's position, looking along the sun direction (towards the sun).
    if (options.taaCheck) {
        const VoxelFrameParams defaults;
        const vec3 sun = options.hasSun ? sunDirection(options.sun[0], options.sun[1]) : defaults.sunDirection;
        const vec3 dir = normalize(sun);
        camera.position = sceneInfo.defaultCamera.position;
        camera.yaw = static_cast<float>(std::atan2(dir.x, dir.z));
        camera.pitch = std::clamp(std::asin(std::clamp(dir.y, -1.0f, 1.0f)), -1.55f, 1.55f);
    }
    // --edit-check: the camera backs off along its view, so the scripted edits (up to 40 voxels
    // across) do not carve out the space around the camera.
    if (options.editCheck) camera.position = camera.position - camera.forward() * kEditCheckBackOff;
    // M13: --model-objects are placed once the run's camera is known (parseOptions dropped them in the modes
    // that run no objects, so they exist only when the objects are on). --scene models: in front of the row,
    // and the camera is moved back if it is too close to the parts. Other scenes: 3 m ahead of the camera;
    // a streamed scene reads the source's contentRange for the height (its chunks need not be resident).
    if (modelParts) {
        if (options.models)
            placeModelPartsInRow(*modelParts, *modelsSource, camera);
        else
            placeModelPartsAhead(*modelParts, camera, voxelWorld, streaming ? streamSource.get() : nullptr,
                                 sceneGroundY(sceneKind, options.sceneSize), options.sceneSize);
    }
    // M14a: the benchmark's device, scene and path. The camera becomes the path's start before the startup
    // settle below (the measured frames start from a settled world); a streamed scene's ground is read from the
    // source's content ranges (the top of the chunk columns around a point).
    if (bench) {
        const VkPhysicalDeviceProperties& props = context.properties();
        auto versionText = [](uint32_t v) {
            return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." +
                   std::to_string(VK_API_VERSION_PATCH(v));
        };
        bench::DeviceInfo info;
        info.name = props.deviceName;
        info.driver = versionText(props.driverVersion) + " (0x" + [&] {
            char hex[16];
            std::snprintf(hex, sizeof hex, "%x", props.driverVersion);
            return std::string(hex);
        }() + ")";
        info.api = versionText(props.apiVersion);
        info.vendorId = props.vendorID;
        switch (props.deviceType) {
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: info.type = "integrated"; break;
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: info.type = "discrete"; break;
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: info.type = "virtual"; break;
        case VK_PHYSICAL_DEVICE_TYPE_CPU: info.type = "cpu"; break;
        default: info.type = "other"; break;
        }
        bench->setDevice(info);
        bench::Run::GroundFn ground;
        if (streamSource) {
            const voxel::ChunkSource* source = streamSource.get();
            ground = [source](int32_t x, int32_t z, int32_t& top) {
                constexpr int32_t kChunk = voxel::kChunkSize;
                const int32_t cx = (x >= 0 ? x / kChunk : -((-x + kChunk - 1) / kChunk)) * kChunk;
                const int32_t cz = (z >= 0 ? z / kChunk : -((-z + kChunk - 1) / kChunk)) * kChunk;
                bool any = false;
                top = std::numeric_limits<int32_t>::min();
                for (int32_t dz = -1; dz <= 1; ++dz) {
                    for (int32_t dx = -1; dx <= 1; ++dx) {
                        int32_t lo = 0;
                        int32_t hi = 0;
                        if (source->contentRange(cx + dx * kChunk, cz + dz * kChunk, lo, hi)) {
                            top = std::max(top, hi);
                            any = true;
                        }
                    }
                }
                return any;
            };
        }
        bench->begin(camera, options.sceneSize, ground);
        bench->setSceneInfo(sceneInfo.description, streaming, static_cast<double>(gpuScene.bytes()) / kMiB);
    }
    const float flySpeed = static_cast<float>(options.sceneSize) * 0.25f; // voxels per second
    const float exposure = options.exposure;
    uint32_t view = options.view;
    bool counting = options.countUnique;
    bool showOverlay = true;
    bool denoiseOn = options.denoise;
    bool taaOn = options.taa;

    // M12 streaming (voxel/stream.hpp, voxel/world.hpp "Streaming"). The policy's settings come from
    // the streaming options. It reruns when the camera has moved kStreamPolicyMoveVoxels since its last
    // run, when a tier changed in the last commit, or every kStreamPolicyFrames frames. --stream-check
    // settles the world at its frames kStreamSettleFrame and kStreamFinalFrame (below).
    const bool streamChecking = options.streamCheck;
    const bool coarseChecking = options.coarseCheck; // M13e: settles at frame 0, compares at frame 1
    voxel::StreamSettings streamSettings;
    streamSettings.streamBias = options.streamBias;
    streamSettings.viewDistance = static_cast<float>(options.streamDistance / kMetresPerVoxel); // 0 = unlimited
    streamSettings.prefetch = 0.0f;
    streamSettings.minCell = detailMinCell(options); // M13c: the detail floor (chunks coarser than it are allowed)
    // M13c: the floor applies only beyond the editing reach of an interactive run (nearer chunks stay Full and
    // editable). The check runs have no editing: the floor applies at every distance.
    streamSettings.floorNear = options.checkRun ? 0.0f : kEditReachVoxels;
    bool streamPolicyRun = false;      // the policy has run
    vec3 streamPolicyCamera{};         // the camera at its last run
    uint64_t streamPolicyFrame = 0;    // the frame of its last run
    bool streamTiersChanged = false;   // the last commit integrated tier requests
    uint64_t editsDroppedSeen = 0;     // World::StreamStats::editsDropped at the last logged batch (M13c)
    bool streamWholeUpload = false;    // this frame settled the world: the GPU copy is uploaded whole
    // --stream-check: the fly goes along +x from the start camera (frame 0) to kStreamFinalFrame.
    const vec3 streamStart = camera.position;
    const vec3 streamDirection(1.0f, 0.0f, 0.0f);
    const float streamLength = static_cast<float>(kStreamFlyFraction * static_cast<double>(options.sceneSize));

    // M14d: the GPU memory budget of the streamed chunks (voxel/stream.hpp "GPU memory budget"): --stream-memory
    // MiB (0 = none), else a fraction of a heap less the device-local memory the allocator holds now (the render
    // targets and pools exist by here; host-visible and staging blocks are not subtracted; the scene's own
    // buffers grow with the world). Discrete: 35 % of the largest DEVICE_LOCAL heap. Integrated, CPU, virtual
    // (the DEVICE_LOCAL heap may be a small carve-out of the system memory): 25 % of the largest heap of any
    // kind. At least 64 MiB. The check runs compare the streamed world with an unbudgeted one, so they have
    // none unless it is given (which breaks their comparison: documented at --stream-memory).
    voxel::StreamBudget streamBudget;
    const char* streamBudgetSource = "none";
    uint64_t streamBudgetHeap = 0;
    uint64_t streamBudgetBasis = 0; // what was deducted from the heap's share
    if (streaming) {
        if (options.streamMemoryGiven) {
            streamBudget.bytes = uint64_t(options.streamMemoryMiB) << 20;
            streamBudgetSource = "option";
        } else if (!options.checkRun) {
            const VkPhysicalDeviceType deviceType = context.properties().deviceType;
            const bool discrete = deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            streamBudgetHeap = discrete ? allocator.deviceLocalHeapBytes() : allocator.largestHeapBytes();
            streamBudgetBasis = allocator.stats().deviceLocalReservedBytes;
            streamBudgetSource = discrete ? "device-local" : "system-heap";
            const double share = (discrete ? kStreamMemoryHeapFraction : kStreamMemoryIntegratedFraction) *
                                 static_cast<double>(streamBudgetHeap);
            streamBudget.bytes = std::max<uint64_t>(
                kStreamMemoryMinBytes,
                share > static_cast<double>(streamBudgetBasis) ? static_cast<uint64_t>(share) - streamBudgetBasis : 0);
        }
        if (bench != nullptr)
            bench->setStreamBudgetInfo(streamBudgetSource, static_cast<double>(streamBudgetHeap) / kMiB,
                                       static_cast<double>(streamBudgetBasis) / kMiB);
        if (streamBudget.bytes != 0)
            TV_LOG_INFO("stream memory budget: %.1f MiB (%s; heap %.1f MiB, device-local allocated %.1f MiB)",
                        static_cast<double>(streamBudget.bytes) / kMiB, streamBudgetSource,
                        static_cast<double>(streamBudgetHeap) / kMiB, static_cast<double>(streamBudgetBasis) / kMiB);
        else
            TV_LOG_INFO("stream memory budget: none");
    }
    // The tiers the policy asks for at `at` (nearest first), requested in the world. Returns how many.
    auto requestStreamTiers = [&](const Camera& at, uint32_t renderHeight) -> size_t {
        const float scale = voxel::lodScale(options.streamBias, std::tan(0.5f * at.verticalFov), renderHeight);
        const std::vector<voxel::StreamRequest> requests =
            streamPolicyUpdate(voxelWorld, *streamSource, streamSettings, at.position, scale, &streamBudget);
        for (const voxel::StreamRequest& r : requests) voxelWorld.requestTier(r.chunkMin, r.tier, r.distance);
        return requests.size();
    };
    // Settles the policy at `at`: requests, then waiting commits until none is pending (at most
    // kStreamSettleRounds rounds). The commits are not recorded: the caller uploads the GPU copy whole.
    // Returns the rounds used.
    auto settleStream = [&](const Camera& at, uint32_t renderHeight) -> uint32_t {
        const float scale = voxel::lodScale(options.streamBias, std::tan(0.5f * at.verticalFov), renderHeight);
        return settleStreamAt(voxelWorld, *streamSource, streamSettings, at.position, scale, &streamBudget);
    };
    // Logs the streaming state after a settle or an upload (the GPU copy is current).
    auto logStreamState = [&](const char* label, double ms) {
        const voxel::World::StreamStats s = voxelWorld.streamStats();
        TV_LOG_INFO("stream %s: %.1f ms; tiers Full %u, L2 %u, L3 %u, L4 %u; pending %u; retained %u (%.1f MiB); "
                    "generated %llu; content %llu voxels; GPU scene %.1f MiB; chunks %.1f MiB of budget %.1f MiB",
                    label, ms, s.chunks[1], s.chunks[2], s.chunks[3], s.chunks[4], s.requestsPending, s.retained,
                    static_cast<double>(s.retainedBytes) / kMiB, static_cast<unsigned long long>(s.generated),
                    static_cast<unsigned long long>(s.contentVoxels), static_cast<double>(gpuScene.bytes()) / kMiB,
                    static_cast<double>(s.gpuBytes) / kMiB, static_cast<double>(s.budget.bytes) / kMiB);
        TV_LOG_INFO("stream pool: free %.2f MiB of reserved %.2f MiB; compaction moved %.2f MiB; capacity %.1f MiB",
                    static_cast<double>(s.freeBytes) / kMiB, static_cast<double>(s.reservedBytes) / kMiB,
                    static_cast<double>(s.compactMovedBytes) / kMiB, static_cast<double>(s.capacityBytes) / kMiB);
        TV_LOG_INFO("stream pool: used %.2f MiB, at size classes %.2f MiB (power-of-two classes would be %.2f MiB); "
                    "%.3f MiB per million content voxels",
                    static_cast<double>(s.usedBytes) / kMiB, static_cast<double>(s.gpuBytes) / kMiB,
                    static_cast<double>(s.pow2Bytes) / kMiB,
                    s.contentVoxels != 0 ? static_cast<double>(s.gpuBytes) / kMiB / (static_cast<double>(s.contentVoxels) * 1e-6)
                                         : 0.0);
        TV_LOG_INFO("stream memory per tier (MiB): Full %.2f  L2 %.2f  L3 %.2f  L4 %.2f; reserved %.1f MiB",
                    static_cast<double>(s.tierBytes[1]) / kMiB, static_cast<double>(s.tierBytes[2]) / kMiB,
                    static_cast<double>(s.tierBytes[3]) / kMiB, static_cast<double>(s.tierBytes[4]) / kMiB,
                    static_cast<double>(s.reservedBytes) / kMiB);
        // M14d: a settled world is under its budget (the policy projects from the committed sizes and no
        // request is left), unless nothing coarsenable is left (budget.exceeded).
        if (s.budget.bytes != 0 && s.requestsPending == 0 && s.gpuBytes > s.budget.bytes)
            TV_LOG_ERROR("stream memory: the settled world holds %.1f MiB of chunks, over its %.1f MiB budget%s",
                         static_cast<double>(s.gpuBytes) / kMiB, static_cast<double>(s.budget.bytes) / kMiB,
                         s.budget.exceeded ? " (nothing left to coarsen)" : "");
    };
    // --stream-wait: the startup settle, then the GPU copy uploaded whole (no frame has used it yet).
    if (streaming && options.streamWait && !streamChecking) {
        const auto settleStart = std::chrono::steady_clock::now();
        const uint32_t rounds = settleStream(camera, streamRenderHeight(options, swapchain.extent()));
        if (rounds >= settleRoundLimit(&streamBudget))
            TV_LOG_WARN("stream: the startup settle did not finish in %u rounds (requests remain)", rounds);
        lights = buildLightList(voxelWorld.view(), materials);
        gpuScene.upload(voxelWorld, materials, lights, uploader, deletions, 0);
        logStreamState("startup settle", std::chrono::duration<double, std::milli>(
                                             std::chrono::steady_clock::now() - settleStart).count());
    }

    // The check modes keep the camera and view fixed, so the accumulation is not reset by input.
    // They also force the path view and fix denoise/TAA (parseOptions), so F5/F6 are locked too.
    const bool referencing = options.ptReference != 0;
    const bool temporalChecking = options.temporalCheck;
    const bool denoiseChecking = options.denoiseCheck != 0;
    const bool taaChecking = options.taaCheck;
    // The light cache checks (M6) fix the view and the camera the same way; their own camera
    // script (revisit) and occluder move (shadow) are below.
    const bool cacheReferencing = options.cacheReference != 0;
    const bool cacheRevisiting = options.cacheRevisitCheck;
    const bool cacheShadowing = options.cacheShadowCheck;
    const bool cacheNoising = options.cacheNoiseCheck != 0;
    const bool cacheChecking = cacheReferencing || cacheRevisiting || cacheShadowing || cacheNoising;
    // M7: --stability-check (still, LOD off, cache as --cache) and --lod-check (LOD per phase) fix the
    // view, the camera and the settings too. The HDR frames they read: period-2 and period-1.
    const bool stabilityChecking = options.stabilityCheck;
    const bool lodChecking = options.lodCheck != 0;
    const uint32_t hdrPeriod = lodChecking ? options.lodCheck : (stabilityChecking ? kStabilityFrames : 0);
    // M8: --edit-check runs its own edits (the interactive edit tools are off in every scripted mode).
    const bool editChecking = options.editCheck;
    // M8: --object-check runs on a still camera (scripted). The demo objects are on for the plain
    // run, --verify and --pt-reference only; every other check spawns none.
    const bool objectChecking = options.objectCheck != 0;
    // M9: --physics-check is scripted too (one physics step per frame, its own setup).
    const bool physicsChecking = options.physicsCheck != 0;
    // M10: --water-check is scripted (one physics and water step per frame, its own setup).
    const bool waterChecking = options.waterCheck != 0;
    // M11: --backend-check runs compute then hardware (scripted, still). Otherwise the backend is
    // --backend (Auto: hardware when available), and F9 toggles it in the window.
    const bool backendChecking = options.backendCheck != 0;
    // M10: --water is on in the window, under --verify and --pt-reference (with --water-still), and
    // in --water-check; parseOptions turns it off for the other checks.
    const bool waterOn = options.water;
    const bool waterFrozen = options.waterStill;
    const bool benchmarking = bench != nullptr; // M14a: scripted camera, one world step per frame
    const bool scripted = referencing || temporalChecking || denoiseChecking || taaChecking ||
                          cacheChecking || stabilityChecking || lodChecking || editChecking ||
                          objectChecking || physicsChecking || waterChecking || backendChecking ||
                          streamChecking || options.streamFly || benchmarking;
    // --backend-check spawns them too (still, so both backends see the same objects).
    // M13: --model-objects are object slots too (after the demo objects), so they are on whenever the
    // demo objects are.
    const bool objectsEnabled = (options.objects != 0 || modelParts != nullptr) &&
                                !(temporalChecking || denoiseChecking || taaChecking || cacheChecking ||
                                  stabilityChecking || lodChecking || editChecking || physicsChecking ||
                                  waterChecking);
    // The model parts follow the same rule as the demo objects (parseOptions drops them in the other modes).
    const bool modelPartsOn = modelParts != nullptr && objectsEnabled;
    // M11: the hardware backend when the frame is hardware (--backend, F9 in the window; --backend-check
    // switches from compute to hardware at frame F). hwOn is the window's choice.
    // Auto (the default): hardware only where the device is expected to be faster with it
    // (Context::prefersHardwareRt: NVIDIA RTX; Intel Arc and the rest stay on compute).
    std::string autoReason;
    const bool autoHw = hwAvailable && context.prefersHardwareRt(&autoReason);
    if (options.backend == BackendOption::Auto)
        TV_LOG_INFO("backend auto: %s (%s)", autoHw ? "hardware" : "compute",
                    hwAvailable ? autoReason.c_str() : "hardware ray tracing is not available");
    bool hwOn = options.backend == BackendOption::Hardware ||
                (options.backend == BackendOption::Auto && autoHw);
    if (options.backend == BackendOption::Hardware && !hwAvailable)
        TV_LOG_WARN("--backend hw: hardware ray tracing is not available; rendering with the compute backend");
    // The frame's resolved backend is hardware (the same rule as params.backend below). The hardware
    // scene is only updated while it is true (see hwSceneStale).
    auto hwActiveAt = [&](uint64_t frame) {
        return hwAvailable && (backendChecking ? frame >= options.backendCheck : hwOn);
    };
    BackendCheckRecord backendRecord;
    ImageReadback backendReadback(context, allocator); // --backend-check: the compute frame
    const bool denoiseLocked = referencing || denoiseChecking || taaChecking || cacheChecking ||
                               stabilityChecking || lodChecking;
    const bool taaLocked = referencing || temporalChecking || denoiseChecking || taaChecking ||
                           cacheChecking || stabilityChecking || lodChecking;
    const bool verifying = options.verify;
    const bool screenshotting = !options.screenshot.empty();
    bool lastFrameRecorded = false;
    bool lastFrameCounted = false;
    bool temporalRecorded = false;
    bool lightCacheOn = options.lightCache;  // F7 toggles (scripted modes lock it)
    bool lodOn = options.lod;                // level of detail (--lod-check sets it per phase)
    std::vector<LodCheckPhase> lodPhases(kLodCheckPhases);
    std::chrono::steady_clock::time_point lodPhaseStart{};
    // --cache-revisit-check: the camera the still frames use, restored exactly at the end.
    const Camera revisitStart = camera;
    std::vector<GpuHistory> revisitBefore;   // history of the last still frame
    std::vector<CacheNoisePhase> noisePhases(kCacheNoisePhases); // --cache-noise-check: F-frame phases
    std::chrono::steady_clock::time_point noisePhaseStart{};     // set with startTime

    const auto startTime = std::chrono::steady_clock::now();
    noisePhaseStart = startTime;
    auto lastFrameTime = startTime;
    auto statsTime = startTime;
    uint32_t statsFrames = 0;
    double frameMs = 0.0;
    double fps = 0.0;
    bool haveFrameSample = false;
    bool needRebuild = false;
    // M8 editing: the interactive brush's repeat clocks (seconds since startTime; 0 = a press
    // acts at once), the last commit that changed the scene (overlay), and --edit-check's records.
    const bool editing = !scripted;
    // M8 demo objects, built around the scene's default camera (the orbit centre does not follow
    // the fly camera).
    // Interactive runs build the shapes even without --objects, so O can spawn crates.
    // M9: with --physics the bodies replace the demo objects (below).
    const bool physicsOn = options.physics && (editing || physicsChecking || waterChecking);
    ObjectDemo objectDemo;
    if (!physicsOn && (objectsEnabled || editing))
        buildObjectDemo(objectDemo, sceneInfo.defaultCamera, options.sceneSize,
                        objectsEnabled ? options.objects : 0, options.objectScale);
    double objectClock = 0.0;     // demo time (s): advances 1/kObjectFramesPerSecond per frame
    double modelClock = 0.0;      // M13: the --model-objects clip time (s), the same rate and pause
    std::vector<voxel::RigidTransform> modelFirstPose; // --object-check: the parts' transforms of frame 0
    bool objectsPaused = false;   // P toggles (interactive)
    double nextEraseAt = 0.0;
    double nextPlaceAt = 0.0;
    CommitRecord lastCommit;
    uint32_t hudInFlight = 0;
    uint32_t hudPending = 0;
    std::vector<EditCheckRecord> editRecords(kEditCheckEdits);
    uint32_t editIndex = 0;        // --edit-check: the next (or current) edit
    bool editWaiting = false;      // an edit was applied and its frames are still settling
    uint64_t editStartFrame = 0;
    bool editFinalNow = false;     // this frame settled the last edit: it is the script's last frame

    // M9 rigid bodies (--physics, --physics-check; docs/PLAN.md §6.3). The scene's bodies live
    // next to the world: interactive edits detach the pieces they disconnect into bodies, the
    // bodies step in the frame before the commit (so their bakes are committed in that frame) and
    // are drawn as the frame's objects. A removed body's shape leaves the GPU pool at the step that
    // removes it (takeRetiredShapes, then forget).
    physics::PhysicsScene physicsScene;
    physics::DetachSettings detachSettings;
    detachSettings.groundY = sceneGroundY(sceneKind, options.sceneSize);
    {
        // The scene's x/z footprint: content that reaches its sides (the terrain shell, which never
        // reaches groundY; floors and slabs) is anchored.
        const int32_t half = static_cast<int32_t>(options.sceneSize / 2);
        detachSettings.anchorLo = ivec3(32768 - half, 0, 32768 - half);
        detachSettings.anchorHi = ivec3(32768 + half, INT32_MAX, 32768 + half);
    }
    // Bodies that fall far below the scene are removed (StepStats::killed).
    physicsScene.settings().killY = static_cast<float>(detachSettings.groundY) - kPhysicsKillDepth;
    PhysicsCheckRecord physicsRecord;
    physicsRecord.groundY = detachSettings.groundY;
    std::vector<voxel::SceneObject> bodyObjects; // the frame's bodies (sceneObjects)
    double physicsAccumulator = 0.0;             // wall-clock seconds not yet stepped (interactive)
    bool physicsPaused = false;                  // P (interactive)
    physics::StepStats lastStep;
    double lastStepMs = 0.0;
    bool bakedThisFrame = false;                 // a step of the current frame baked a body
    // M10 water (--water, --water-still, --water-check; water/water_sim.hpp, water/buoyancy.hpp,
    // voxel/water_surface.hpp, docs/PLAN.md §6.4). The simulation covers the scene's footprint and
    // its surface is drawn (params.water). It steps with the physics clock (the accumulator in the
    // window, once per frame in --water-check, never with --water-still). With physics on, buoyancy
    // runs before each physics step; the hull's load and the water step follow it. Edits and bakes
    // re-sample the ground under them.
    std::unique_ptr<water::WaterSim> waterSim;
    voxel::WaterSurface waterSurface;
    water::BuoyancyState buoyancyState;
    Hull hull;
    WaterCheckRecord waterRecord;
    float waterRest = 0.0f;                      // the flood level (rest level of the surface)
    double waterVolume0 = 0.0;                   // the volume right after the flood
    bool waterMoved = false;                     // the surface changed this frame (step, edit or bake)
    uint32_t waterSubsteps = 0;                  // of the last water step
    double waterStepMs = 0.0;                    // wall time of the last water step
    double waterVolume = 0.0;                    // this frame's volume (overlay)
    float waterWave = 0.0f;                      // this frame's max |level - rest| (overlay)
    std::vector<voxel::SceneObject> frameObjects; // the frame's objects with the hull last
    std::vector<voxel::SceneObject> modelFrame;   // M13: the frame's objects with the model parts last
    if (waterOn) {
        const uint32_t size = options.sceneSize;
        water::WaterSettings waterSettings;
        waterSettings.cellLog2 = waterCellLog2(size);
        const uint32_t cells = size >> waterSettings.cellLog2;
        waterSim = std::make_unique<water::WaterSim>(waterOrigin(size), cells, cells, waterSettings);
        waterSim->sampleGround(voxelWorld, detachSettings.groundY,
                               detachSettings.groundY + static_cast<int32_t>(size));
        waterRest = waterRestLevel(options, sceneKind, detachSettings.groundY);
        if (waterChecking) // the drop site is deep enough for the crates to float clear of the bed
            waterRest = std::max(waterRest, lowestCentralGround(*waterSim).ground + kWaterCheckDepth);
        waterSim->fillToLevel(waterRest);
        waterVolume0 = waterSim->totalVolume();
        if (waterVolume0 <= 0.0)
            TV_LOG_WARN("water: the level %.2f floods no cell (the ground is at or above it everywhere): "
                        "the volume is 0",
                        static_cast<double>(waterRest));
        const ivec2 origin = waterOrigin(size);
        hull.shape = makeHullShape();
        hull.object.shape = hull.shape.get();
        hull.swing = kHullSwing * static_cast<float>(size);
        // The hull swings about the grid's centre in x, over the deepest strip of its reach in z.
        const float centreX = static_cast<float>(origin.x) + 0.5f * static_cast<float>(size);
        const float reach = hull.swing + 0.5f * static_cast<float>(kHullLength);
        const float stripZ = chooseHullZ(*waterSim, centreX - reach, centreX + reach);
        hull.centre = vec3(centreX, 0.0f, stripZ + 0.5f * static_cast<float>(kHullWidth));
        TV_LOG_INFO("water: %u x %u cells of %u voxels, level %.2f, volume %.0f voxel^3 (%s)",
                    cells, cells, 1u << waterSettings.cellLog2, static_cast<double>(waterRest), waterVolume0,
                    options.waterStill ? "still" : "stepping");
    }
    if (physicsOn) {
        if (physicsChecking) {
            const SurfacePoint centre = viewCentreSurface(voxelWorld, camera, detachSettings.groundY,
                                                          options.sceneSize);
            setupPhysicsCheck(voxelWorld, physicsScene, detachSettings, centre, options.sceneSize,
                              physicsRecord);
        } else if (waterChecking) {
            waterVolume0 = waterSim->totalVolume();
            waterRecord.volume0 = waterVolume0;
            waterRecord.level = waterRest;
            setupWaterCheck(*waterSim, waterRecord);
            setHullOn(hull, true, waterRest, *waterSim, true);
        } else if (options.objects != 0) {
            buildPhysicsPile(physicsScene,
                             viewCentreSurface(voxelWorld, camera, detachSettings.groundY, options.sceneSize),
                             options.objects, waterOn);
        }
    }
    // M14a: the benchmark's water scene floods and runs its hull (waves), stepped once per frame.
    if (benchmarking && waterOn) setHullOn(hull, true, waterRest, *waterSim, !waterFrozen);
    // One physics step. The bakes write the world (the frame's commit uploads them); the shapes of
    // the bodies removed by the step leave the GPU pool, frames in flight keep their buffers.
    auto stepPhysics = [&]() {
        const auto stepStart = std::chrono::steady_clock::now();
        lastStep = physicsScene.step(voxelWorld);
        lastStepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - stepStart).count();
        ++physicsRecord.steps;
        physicsRecord.stepMsTotal += lastStepMs;
        physicsRecord.killed += lastStep.killed.size();
        if (!lastStep.baked.empty()) {
            // The scene wakes the bodies over the bake boxes itself (physics/scene.hpp).
            bakedThisFrame = true;
            physicsRecord.bakedBodies += lastStep.baked.size();
            physicsRecord.bakedIds.insert(physicsRecord.bakedIds.end(), lastStep.baked.begin(),
                                          lastStep.baked.end());
            physicsRecord.bakedBelow += countSolidBelow(voxelWorld, lastStep.bakedLo, lastStep.bakedHi,
                                                        detachSettings.groundY - 1);
            if (waterOn) {
                waterSim->resampleGround(voxelWorld, lastStep.bakedLo, lastStep.bakedHi);
                waterMoved = true;
            }
        }
        for (const auto& shape : physicsScene.takeRetiredShapes())
            objectPool.forget(shape.get(), frameNumber);
    };
    // One fixed step of the world (M10 order): buoyancy (it clears the water loads and refills them
    // from the bodies), the physics step, then the hull's load and the water step. Without physics the
    // loads are cleared here, so the hull's load is not counted twice. --water-still: no water step.
    auto stepWorld = [&]() {
        const float dt = physicsScene.settings().dt;
        if (waterChecking && !waterRecord.dropped && hull.clock >= kWaterCheckDropAt)
            dropWaterCheckBodies(physicsScene, hull.clock, physicsRecord, waterRecord);
        if (waterOn) {
            if (physicsOn) water::applyBuoyancy(physicsScene, *waterSim, buoyancyState, dt);
            else waterSim->clearLoads();
        }
        if (physicsOn) stepPhysics();
        if (waterOn && !waterFrozen) {
            // The clock advances first: this step's hull load and the frame's drawn pose (set from
            // hull.clock after the steps) are the same instant.
            hull.clock += dt;
            if (hull.on) addHullLoad(*waterSim, hull, waterRest);
            const auto waterStart = std::chrono::steady_clock::now();
            waterSubsteps = waterSim->step(dt);
            waterStepMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waterStart).count();
            waterMoved = true;
            if (hull.on && !waterRecord.dropped) // the wake is measured on the flat flood, before the setup drops
                waterRecord.maxWave = std::max(
                    waterRecord.maxWave,
                    hullWake(*waterSim, hullFootprint(hullPosition(hull, waterRest)), waterRest));
        }
    };

    while (!window.shouldClose() && (options.frames == 0 || frameNumber < options.frames) &&
           !editFinalNow && !(bench && bench->finished(frameNumber))) {
        window.pollEvents();
        int minWidth = 0;
        int minHeight = 0;
        window.framebufferSize(minWidth, minHeight);
        const bool wasMinimized = minWidth <= 0 || minHeight <= 0;
        window.waitWhileMinimized();
        if (window.shouldClose()) break;
        // The time spent minimized is not a frame interval.
        if (wasMinimized) lastFrameTime = std::chrono::steady_clock::now();

        if (window.consumeResized()) needRebuild = true;
        if (needRebuild) {
            // Surface not ready yet: keep the request and try again on a later iteration, waiting
            // for events briefly so this does not spin.
            if (!recreateSwapchain()) {
                window.waitEventsTimeout(0.01);
                continue;
            }
            needRebuild = false;
            lastFrameTime = std::chrono::steady_clock::now(); // a rebuild is not a frame interval
        }

        const uint32_t slot = static_cast<uint32_t>(frameNumber % kFramesInFlight);
        FrameSync& frame = frames[slot];
        TV_VK_CHECK(vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX));
        const auto benchCpuStart = std::chrono::steady_clock::now(); // M14a: this frame's CPU work starts here

        // The slot's previous frame is complete now, so everything it released can go.
        if (frameNumber >= kFramesInFlight) deletions.collect(frameNumber - kFramesInFlight);
        pipelines.pollHotReload(deletions, frameNumber);

        // --cache-shadow-check: the occluder moves to variant 1 before frame kCacheShadowChangeFrame.
        // The upload blocks until it is on the GPU; the previous buffers may still be read by the
        // frames before this one.
        if (cacheShadowing && frameNumber == kCacheShadowChangeFrame) {
            gpuScene.upload(movedTree, movedMaterials, movedLights, uploader, deletions, frameNumber - 1);
            // M11: the hardware scene only while the hardware backend runs (a scripted run keeps its
            // backend, so no deferred update of the world would be due).
            if (hwActiveAt(frameNumber)) {
                renderer.hwSceneUploaded(movedTree, movedTree.rootLevel());
                hwSceneStale = false; // the world's deferred update would be the other tree
            }
        }

        uint32_t imageIndex = 0;
        const VkResult acquired = swapchain.acquire(frame.imageAvailable, imageIndex);
        if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
            // Nothing was submitted and the fence is still signalled. Rebuild at the top of the
            // next iteration, after pollEvents/waitWhileMinimized, so a not-ready surface does
            // not spin here.
            needRebuild = true;
            continue;
        }

        const auto now = std::chrono::steady_clock::now();
        const double benchIntervalMs = std::chrono::duration<double, std::milli>(now - lastFrameTime).count(); // M14a: unclamped
        const double intervalMs = std::min(
            kMaxFrameSampleMs, std::chrono::duration<double, std::milli>(now - lastFrameTime).count());
        lastFrameTime = now;
        frameMs = haveFrameSample ? frameMs * 0.9 + intervalMs * 0.1 : intervalMs;
        haveFrameSample = true;
        fps = frameMs > 0.0 ? 1000.0 / frameMs : 0.0;

        waterMoved = false; // M10: set again by an edit, a bake or a water step of this frame
        // Input for this frame: fly camera, debug view, counting and overlay toggles. Presses
        // since the previous rendered frame are taken here, so none is lost.
        window.beginFrameInput();
        const float dt = static_cast<float>(std::min(intervalMs, 100.0) * 0.001);
        FlyInput fly;
        fly.moveForward = (window.keyDown(Key::W) ? 1.0f : 0.0f) - (window.keyDown(Key::S) ? 1.0f : 0.0f);
        fly.moveRight = (window.keyDown(Key::D) ? 1.0f : 0.0f) - (window.keyDown(Key::A) ? 1.0f : 0.0f);
        fly.moveUp = (window.keyDown(Key::E) ? 1.0f : 0.0f) - (window.keyDown(Key::Q) ? 1.0f : 0.0f);
        fly.fast = window.keyDown(Key::Shift);
        fly.slow = window.keyDown(Key::Ctrl);
        window.mouseDelta(fly.lookDeltaX, fly.lookDeltaY);
        if (!scripted) updateFlyCamera(camera, fly, dt, flySpeed);
        // --taa-check: the camera turns a quarter degree per frame from frame kTaaCheckTurnFrame on.
        if (taaChecking && frameNumber >= kTaaCheckTurnFrame)
            camera.yaw += static_cast<float>(kTaaCheckYawDeg * kDegToRad);
        // --cache-revisit-check: turned 180 degrees from frame kCacheRevisitTurnFrame, back to the
        // first camera (exactly) at frame kCacheRevisitBackFrame.
        if (cacheRevisiting && frameNumber >= kCacheRevisitBackFrame) {
            camera = revisitStart;
        } else if (cacheRevisiting && frameNumber >= kCacheRevisitTurnFrame) {
            camera.yaw = revisitStart.yaw + static_cast<float>(kPi);
        }
        // --temporal-check: the camera steps once, at frame kTemporalMoveFrame, to the right by a
        // fraction of the scene size (along the right vector before the turn) and turns 1 degree.
        const bool temporalFrame = temporalChecking && frameNumber == kTemporalMoveFrame;
        if (temporalFrame) {
            camera.position = camera.position +
                              camera.right() * static_cast<float>(kTemporalMoveFraction * options.sceneSize);
            camera.yaw += static_cast<float>(kTemporalYawDeg * kDegToRad);
        }
        // --stream-check: the camera flies along +x from its start to the final position at frame
        // kStreamFinalFrame (frame 0 is at the start).
        if (streamChecking || options.streamFly) {
            const float t = static_cast<float>(std::min<uint64_t>(frameNumber, kStreamFinalFrame)) /
                            static_cast<float>(kStreamFinalFrame);
            camera.position = streamStart + streamDirection * (streamLength * t);
        }
        if (bench) bench->applyCamera(frameNumber, camera); // M14a: the benchmark's camera path
        // M8 edit tools (interactive): the left button erases and the right button places stone at
        // the voxel under the screen centre, repeated while held. --edit-check: its scripted edit
        // for this frame (committed below, in this frame).
        if (editing) {
            const double tNow = std::chrono::duration<double>(now - startTime).count();
            // The edit buttons only act while the mouse is captured (a capturing click is consumed).
            const bool captured = window.mouseCaptured();
            // M12: a streamed world's coarse chunks are picked through their LOD view (at the stream scale).
            // The truncated groups are leaves at the LOD scale when LOD is on; with LOD off the view has
            // scale 0 (no LOD leaves) and the truncated nodes still stop the walk.
            const float pickScale = lodOn ? voxel::lodScale(options.lodBias, std::tan(0.5f * camera.verticalFov),
                                                            streamRenderHeight(options, swapchain.extent()))
                                          : 0.0f;
            const std::optional<voxel::LodView> pick =
                pickTruncatedView(voxelWorld, camera.position, pickScale, detailMinCell(options));
            const voxel::LodView* pickLod = pick ? &*pick : nullptr;
            if (!captured || !window.mouseDown(MouseButton::Left)) nextEraseAt = 0.0;
            if (!captured || !window.mouseDown(MouseButton::Right)) nextPlaceAt = 0.0;
            if (captured && window.mouseDown(MouseButton::Left) && tNow >= nextEraseAt) {
                ivec3 lo, hi;
                if (brushAtCentre(voxelWorld, camera, options.brushRadius, false, lo, hi, pickLod)) {
                    if (physicsOn)
                        detachToBodies(voxelWorld, physicsScene, lo, hi, detachSettings, islandDensity(waterOn));
                    if (waterOn) waterSim->resampleGround(voxelWorld, lo, hi);
                    waterMoved = waterMoved || waterOn;
                }
                nextEraseAt = tNow + kEditRepeatSeconds;
            }
            if (captured && window.mouseDown(MouseButton::Right) && tNow >= nextPlaceAt) {
                ivec3 lo, hi;
                if (brushAtCentre(voxelWorld, camera, options.brushRadius, true, lo, hi, pickLod)) {
                    if (physicsOn)
                        detachToBodies(voxelWorld, physicsScene, lo, hi, detachSettings, islandDensity(waterOn));
                    if (waterOn) waterSim->resampleGround(voxelWorld, lo, hi);
                    waterMoved = waterMoved || waterOn;
                }
                nextPlaceAt = tNow + kEditRepeatSeconds;
            }
        }
        if (editChecking && !editWaiting && editIndex < kEditCheckEdits && frameNumber >= kEditCheckWarmup) {
            const VkExtent2D shown = swapchain.extent();
            const float aspect = static_cast<float>(shown.width) / static_cast<float>(shown.height);
            editRecords[editIndex] = scriptedEdit(voxelWorld, camera, aspect, editIndex);
            editWaiting = true;
            editStartFrame = frameNumber;
        }
        for (uint32_t i = 0; i < kDebugViewCount; ++i) {
            if (!scripted && window.keyPressed(kViewKeys[i])) view = i;
        }
        if (!referencing && !lodChecking && !streamChecking && window.keyPressed(Key::Tab)) counting = !counting;
        if (!denoiseLocked && window.keyPressed(Key::F5)) denoiseOn = !denoiseOn;
        if (!taaLocked && window.keyPressed(Key::F6)) taaOn = !taaOn;
        if (!scripted && window.keyPressed(Key::F7)) lightCacheOn = !lightCacheOn;
        if (!scripted && window.keyPressed(Key::F8)) lodOn = !lodOn;
        if (window.keyPressed(Key::F1)) showOverlay = !showOverlay;
        // M11: F9 toggles the backend (the scripted runs and --verify keep their backend).
        if (!scripted && !options.verify && window.keyPressed(Key::F9)) {
            if (hwAvailable) hwOn = !hwOn;
            else TV_LOG_WARN("F9: hardware ray tracing is not available; the backend stays compute");
        }
        if (editing && window.keyPressed(Key::P)) {
            // Bodies and water pause together (physicsPaused); the demo objects have their own pause.
            if (physicsOn || waterOn) physicsPaused = !physicsPaused;
            if (!physicsOn) objectsPaused = !objectsPaused;
        }
        // M10: the hull (--water) toggles with B.
        if (waterOn && editing && window.keyPressed(Key::B))
            setHullOn(hull, !hull.on, waterRest, *waterSim, !waterFrozen && !physicsPaused);
        if (physicsOn && editing && window.keyPressed(Key::O)) {
            // A crate 2 m ahead of the camera (its centre there), with a small forward velocity.
            addCrate(physicsScene, camera.position + camera.forward() * kSpawnDistance - vec3(kCrateSize * 0.5f),
                     camera.forward() * kPhysicsSpawnSpeed, waterOn);
        }
        if (!physicsOn && editing && window.keyPressed(Key::O) &&
            objectDemo.objects.size() + (modelPartsOn ? modelParts->objects.size() : 0) < kMaxObjectSlots) {
            // A crate 2 m ahead of the camera, tumbling in place (orbit radius 0).
            DemoObject d;
            d.kind = 0;
            d.k = static_cast<uint32_t>(objectDemo.objects.size());
            d.centre = camera.position + camera.forward() * kSpawnDistance;
            voxel::SceneObject object;
            object.shape = objectDemo.shapes[0].get();
            object.transform = demoTransform(d, options.objectsStill ? 0.0 : objectClock);
            object.prevTransform = object.transform;
            objectDemo.specs.push_back(d);
            objectDemo.objects.push_back(object);
        }

        // Only reset the fence once we know work will be submitted for it.
        TV_VK_CHECK(vkResetFences(device, 1, &frame.inFlight));
        TV_VK_CHECK(vkResetCommandBuffer(frame.cmd, 0));

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        TV_VK_CHECK(vkBeginCommandBuffer(frame.cmd, &beginInfo));

        // The slot's previous frame has completed, so its stats readback can be read now.
        renderer.beginFrame(slot, frameNumber);

        // M9: the bodies step before the commit, so this frame's commit includes their bakes.
        // Interactive: wall-clock steps (the frame times accumulated, at most
        // kPhysicsMaxStepsPerFrame a frame); physics-check: exactly one step per frame.
        bakedThisFrame = false;
        if (physicsOn || waterOn) {
            if (physicsChecking || waterChecking || benchmarking) {
                stepWorld();
            } else if (!physicsPaused) {
                physicsAccumulator += std::min(intervalMs, 100.0) * 0.001;
                const double stepSeconds = physicsScene.settings().dt;
                for (uint32_t steps = 0; steps < kPhysicsMaxStepsPerFrame && physicsAccumulator >= stepSeconds;
                     ++steps) {
                    stepWorld();
                    physicsAccumulator -= stepSeconds;
                }
                physicsAccumulator = std::min(physicsAccumulator, stepSeconds);
            }
        }
        // M10: the surface of this frame's water, and the hull's pose (its previous pose is last
        // frame's, for reprojection).
        if (waterOn) {
            waterSim->surface(waterSurface);
            waterVolume = waterSim->totalVolume();
            waterWave = waterSim->maxDeviation(waterRest);
        }
        if (hull.on) {
            hull.object.prevTransform = hull.object.transform;
            hull.object.transform = hullTransform(hull, waterRest);
        }

        // M12 streaming: the policy's tier requests for this frame (they are submitted by the commit
        // below). --stream-check settles at its two frames instead: the policy is run until nothing is
        // pending, then the GPU copy is uploaded whole after the commit (streamWholeUpload).
        streamWholeUpload = false;
        double streamSettleMs = 0.0; // the settle of this frame (logged after its upload)
        if (streaming) {
            const uint32_t renderHeight = streamRenderHeight(options, swapchain.extent());
            const bool settleHere = streamChecking ? (frameNumber == kStreamSettleFrame || frameNumber == kStreamFinalFrame)
                                                   : (coarseChecking && frameNumber == kStreamSettleFrame);
            if (settleHere) {
                context.waitIdle(); // the GPU copy is replaced whole below; nothing may still read it
                const auto settleStart = std::chrono::steady_clock::now();
                const uint32_t rounds = settleStream(camera, renderHeight);
                if (rounds >= settleRoundLimit(&streamBudget))
                    TV_LOG_ERROR("stream-check: frame %llu did not settle in %u rounds",
                                 static_cast<unsigned long long>(frameNumber), rounds);
                streamWholeUpload = true;
                streamPolicyRun = true;
                streamPolicyCamera = camera.position;
                streamPolicyFrame = frameNumber;
                streamSettleMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - settleStart).count();
            } else {
                const bool moved = !streamPolicyRun ||
                                   length(camera.position - streamPolicyCamera) > kStreamPolicyMoveVoxels;
                // A tier change (loading) reruns the policy at most every kStreamTiersFrames frames.
                const bool tiersDue = streamTiersChanged && frameNumber >= streamPolicyFrame + kStreamTiersFrames;
                if (moved || tiersDue || frameNumber >= streamPolicyFrame + kStreamPolicyFrames) {
                    requestStreamTiers(camera, renderHeight);
                    streamPolicyRun = true;
                    streamPolicyCamera = camera.position;
                    streamPolicyFrame = frameNumber;
                }
            }
        }

        // M8: commit the world's edits and update the GPU scene in place, recorded before any pass
        // of this frame. Commits never wait for the chunk workers (--edit-check settles each edit
        // over the following frames). An update that cannot be done in place (a grown array, or
        // more than the staging buffer holds) uploads the whole world, after the device is idle.
        // M13c: edits that hit a chunk that is not Full are dropped (voxel/world.hpp "Edits"). Logged when the
        // count rises: once per batch that lost edits.
        if (streaming) {
            const uint64_t dropped = voxelWorld.streamStats().editsDropped;
            if (dropped > editsDroppedSeen) {
                TV_LOG_INFO("stream: %llu edit(s) dropped in chunks that are not Full (%llu in total)",
                            static_cast<unsigned long long>(dropped - editsDroppedSeen),
                            static_cast<unsigned long long>(dropped));
                editsDroppedSeen = dropped;
            }
        }
        {
            voxel::CommitOptions commitOptions;
            // M12: a streamed world takes the tier results of --stream-budget per commit; while an edit
            // waits, the edit budget is added (World has one maxChunks for both; dirty chunks go first).
            commitOptions.maxChunks = streaming ? options.streamBudget + (hudPending > 0 ? options.editBudget : 0)
                                                : options.editBudget;
            commitOptions.now = std::chrono::duration<double>(now - startTime).count();
            commitOptions.compactBytes = uint64_t(options.poolCompactMiB) << 20;
            commitOptions.settleSeconds = options.editSettleMs * 0.001;
            // --physics-check: every commit completes, so the last frame's world is clean. A frame whose
            // step baked a body waits too: the baked voxels show in the frame the body disappears.
            commitOptions.wait = physicsChecking || waterChecking || bakedThisFrame;
            if (bench) { // M14a: the edit-latency scenario's edit (applied before the commit, as a mouse edit)
                const VkExtent2D shown = swapchain.extent();
                const uint32_t aw = options.renderWidth != 0 ? options.renderWidth : shown.width;
                const uint32_t ah = options.renderHeight != 0 ? options.renderHeight : shown.height;
                bench->beforeCommit(frameNumber, voxelWorld, camera,
                                    static_cast<float>(aw) / static_cast<float>(ah), commitOptions);
            }
            const auto commitStart = std::chrono::steady_clock::now();
            // A settled frame's commits were drained by the settle (its GPU copy is uploaded whole below).
            const voxel::CommitResult commit = streamWholeUpload ? voxel::CommitResult{}
                                                                 : voxelWorld.commit(commitOptions);
            streamTiersChanged = commit.chunksStreamed != 0;
            const auto updateStart = std::chrono::steady_clock::now();
            CommitRecord record;
            // Growth counts too: a grown array is uploaded whole even when no range was written
            // (World::CommitResult::needsUpload: changed() or a grown array).
            record.valid = commit.needsUpload() || commit.lightsChanged;
            record.chunksRebuilt = commit.chunksRebuilt;
            record.chunksPending = commit.chunksPending;
            record.compactMs = commit.compactSeconds * 1000.0;
            record.commitMs = std::chrono::duration<double, std::milli>(updateStart - commitStart).count() -
                              record.compactMs;
            hudInFlight = commit.chunksInFlight;
            hudPending = commit.chunksPending;
            bool inPlace = true;
            if (record.valid) {
                if (commit.lightsChanged) lights = buildLightList(voxelWorld.view(), materials);
                inPlace = gpuScene.recordUpdate(voxelWorld, commit, frame.cmd, slot,
                                                commit.lightsChanged ? &lights : nullptr, deletions,
                                                frameNumber);
                if (!inPlace) {
                    context.waitIdle();
                    gpuScene.upload(voxelWorld, materials, lights, uploader, deletions, frameNumber);
                }
                renderer.sceneEdited();
                const uint64_t totalBytes = commitBytes(commit);
                record.compactBytes = std::min(commit.compactUploadBytes, totalBytes);
                record.bytes = totalBytes - record.compactBytes;
                record.inPlace = inPlace;
                record.updateMs = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - updateStart).count();
                lastCommit = record;
            }
            if (streamWholeUpload) {
                context.waitIdle();
                lights = buildLightList(voxelWorld.view(), materials);
                gpuScene.upload(voxelWorld, materials, lights, uploader, deletions, frameNumber);
                renderer.sceneEdited();
                inPlace = false;
                logStreamState(streamChecking ? "settle (stream-check)" : "settle (coarse-check)", streamSettleMs);
            }
            // M11: the hardware scene follows the world. While the hardware backend is active it is
            // updated here: a full build when it is stale (the first hardware frame, or a change made
            // while compute ran) or when the GPU scene was uploaded whole (that build already has
            // every chunk, so no chunk update precedes it), else the chunks this commit integrated.
            // While compute runs, changes only mark the scene stale; no box work is done.
            if (hwActiveAt(frameNumber)) {
                if (hwSceneStale || !inPlace) {
                    renderer.hwSceneUploaded(voxelWorld.view(), voxelWorld.view().rootLevel);
                    hwSceneStale = false;
                } else if (!commit.chunksChanged.empty()) {
                    renderer.hwChunksChanged(voxelWorld.view(), voxelWorld.view().rootLevel, commit.chunksChanged);
                }
            } else if (!commit.chunksChanged.empty() || !inPlace) {
                hwSceneStale = true;
            }
            if (bench)
                bench->afterCommit(frameNumber, voxelWorld.dirty(), record.commitMs, record.updateMs,
                                   record.chunksRebuilt, record.bytes, record.compactBytes, record.compactMs);
            // --edit-check: the frames of the current edit accumulate; the edit settles when the
            // world is clean (or after kEditCheckMaxSettle frames, which fails the check).
            if (editChecking && editWaiting) {
                EditCheckRecord& edit = editRecords[editIndex];
                edit.commit.commitMs += record.commitMs;
                edit.commit.updateMs += record.updateMs;
                edit.commit.chunksRebuilt += record.chunksRebuilt;
                edit.commit.bytes += record.bytes;
                edit.commit.chunksPending = record.chunksPending;
                edit.commit.inPlace = edit.commit.inPlace && inPlace;
                edit.integrateMs += commit.integrateSeconds * 1000.0;
                edit.frames = static_cast<uint32_t>(frameNumber - editStartFrame + 1);
                const bool clean = !voxelWorld.dirty();
                if (clean || edit.frames >= kEditCheckMaxSettle) {
                    edit.settled = clean;
                    editWaiting = false;
                    ++editIndex;
                    if (editIndex == kEditCheckEdits) editFinalNow = true;
                }
            }
        }

        profiler.beginFrame(frame.cmd, slot);
        if (bench) bench->gpuResolved(frameNumber, profiler, renderer.lastStats()); // results of frame - K
        // M11 --backend-check: this call resolved the slot's previous frame (frameNumber - kFramesInFlight).
        // Its primary pass time goes to that frame's backend; the first frame of each phase is not
        // timed (it builds the pipelines' first use and, for hardware, the first BLASes).
        if (backendChecking && profiler.supported() && frameNumber >= kFramesInFlight) {
            const uint64_t resolved = frameNumber - kFramesInFlight;
            if (resolved != 0 && resolved != options.backendCheck) {
                const uint32_t phase = resolved > options.backendCheck ? 1u : 0u;
                for (const GpuTiming& timing : profiler.timings()) {
                    if (timing.name == "primary") {
                        backendRecord.primarySumMs[phase] += timing.lastMs;
                        ++backendRecord.primaryCount[phase];
                    }
                }
            }
        }
        graph.reset(frameNumber);

        const VkExtent2D extent = swapchain.extent();
        const VkExtent2D renderExtent = (options.renderWidth != 0 && options.renderHeight != 0)
                                            ? VkExtent2D{options.renderWidth, options.renderHeight}
                                            : extent;
        const float elapsed = std::chrono::duration<float>(now - startTime).count();

        const ImageHandle swap = graph.importImage(
            "swapchain", swapchain.image(imageIndex), swapchain.view(imageIndex), swapchain.format(),
            extent, Access::None, Access::Present, kAcquireWaitStage);

        GraphImageDesc hdrDesc;
        hdrDesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        hdrDesc.width = renderExtent.width;
        hdrDesc.height = renderExtent.height;
        const ImageHandle hdr = graph.createImage("hdr", hdrDesc);

        VoxelFrameParams params;
        params.camera = camera;
        params.renderExtent = renderExtent;
        params.view = static_cast<DebugView>(view);
        params.countUnique = counting;
        params.exposure = exposure;
        params.time = elapsed;
        params.pathTrace.maxBounces = options.bounces;
        params.pathTrace.maxSamples = options.maxSamples;
        if (options.furnace) { // M13b: the white furnace sky: radiance 1 everywhere, no sun
            params.pathTrace.skyZenith = vec3(1.0f);
            params.pathTrace.skyHorizon = vec3(1.0f);
            params.pathTrace.skyGround = vec3(1.0f);
            params.pathTrace.sunIrradiance = vec3(0.0f);
        }
        params.pathTrace.denoise = denoiseOn;
        params.pathTrace.taa = taaOn;
        params.pathTrace.historyCap = options.historyCap;
        // --cache-noise-check: phase p = frameNumber / F; phases 0 and 1 (cache on) and 2 and 3
        // (cache off) use seeds 1 and 2 in turn. A seed change resets the cache and the history.
        const uint32_t noisePhase =
            cacheNoising ? static_cast<uint32_t>(frameNumber / options.cacheNoiseCheck) : 0;
        params.pathTrace.lightCache = cacheNoising ? noisePhase < 2 : lightCacheOn;
        params.pathTrace.cacheEntries = options.cacheEntries;
        params.pathTrace.cacheSamples = options.cacheSamples;
        params.pathTrace.cacheDetect = options.cacheDetect;
        params.pathTrace.cacheCap = options.cacheCap;
        params.pathTrace.cacheBudget = options.cacheBudget;
        params.pathTrace.cacheShowFootprint = options.cacheFootprint;
        // --lod-check: phase p = frameNumber / F; phase 0 is LOD off, phase 1 LOD on (--lod-bias).
        params.lod.enabled = lodChecking ? frameNumber / options.lodCheck == 1 : lodOn;
        params.lod.bias = options.lodBias;
        params.lod.truncated = voxelWorld.hasTruncation(); // M12: coarse chunks (their nodes are bound)
        params.lod.minCell = detailMinCell(options);      // M13c: the detail floor (the LOD data is bound with it)
        if (cacheNoising) params.pathTrace.seed = kCacheNoiseSeeds[noisePhase % 2];
        if (options.hasSun) params.sunDirection = sunDirection(options.sun[0], options.sun[1]);
        // --pt-reference warm-up: the sun is turned by 90 degrees, then the real sun returns and
        // must reset the accumulation.
        if (referencing && frameNumber < kPtWarmupFrames)
            params.sunDirection = turnSunQuarter(params.sunDirection);
        if (options.sunSize != 0.0f)
            params.pathTrace.sunAngularRadius = static_cast<float>(options.sunSize * kDegToRad);
        // M8: the objects move to their time for this frame. The pool uploads any new shape before
        // the frame is recorded (the frames in flight keep the buffers they read).
        // M10: the water and its hull. The hull is the last object (slot = the other objects' count).
        params.water = waterOn ? &waterSurface : nullptr;
        params.waterMoved = waterOn && waterMoved;
        // M11: the frame's backend (--backend-check: compute for frames below F, hardware from F on).
        const bool hwFrame = backendChecking ? frameNumber >= options.backendCheck : hwOn;
        params.backend = hwFrame && hwAvailable ? TraceBackend::Hardware : TraceBackend::Compute;
        const std::vector<voxel::SceneObject>* base = nullptr;
        if (physicsOn) {
            physicsScene.sceneObjects(bodyObjects);
            base = &bodyObjects;
        } else if (!objectDemo.objects.empty()) {
            const double objectTime = options.objectsStill ? 0.0 : objectClock;
            if (!objectsPaused)
                objectClock += 1.0 / kObjectFramesPerSecond;
            updateObjectDemo(objectDemo, objectTime);
            base = &objectDemo.objects;
        }
        // M13: the model parts are the last object slots (after the demo objects; the hull, when on,
        // comes after them). Their pose is the clip at modelClock, advanced like the demo objects.
        if (modelPartsOn) {
            updateModelParts(*modelParts, modelClock);
            if (frameNumber == 0) {
                modelFirstPose.clear();
                for (const voxel::SceneObject& object : modelParts->objects) modelFirstPose.push_back(object.transform);
            }
            if (!objectsPaused) modelClock += 1.0 / kObjectFramesPerSecond;
            modelFrame.clear();
            if (base) modelFrame = *base;
            modelFrame.insert(modelFrame.end(), modelParts->objects.begin(), modelParts->objects.end());
            base = &modelFrame;
        }
        if (hull.on) {
            frameObjects.clear();
            if (base) frameObjects = *base;
            frameObjects.push_back(hull.object);
            base = &frameObjects;
        }
        if (base) {
            objectPool.sync(*base);
            params.objects = std::span<const voxel::SceneObject>(*base);
            params.objectPool = &objectPool;
        }
        const ImageHandle visibility = renderer.addPasses(graph, gpuScene, hdr, params);
        if (physicsOn) physicsScene.markFrame(); // this frame's transforms are the next frame's previous

        // Readbacks for --verify and --screenshot happen on the last frame, before present.
        const bool lastFrame = editFinalNow || (options.frames != 0 && frameNumber + 1 == options.frames) ||
                               (bench && bench->lastFrame(frameNumber));
        if (lastFrame) {
            lastFrameRecorded = true;
            lastFrameCounted = counting;
            if (bench) hdrB.addPass(graph, "hdr_bench_readback", hdr, renderExtent, 8); // the NaN check
            if (verifying || cacheChecking || editChecking || objectChecking || physicsChecking || waterChecking ||
                streamChecking)
                verifyReadback.addPass(graph, "verify_readback", visibility, renderExtent,
                                       static_cast<uint32_t>(sizeof(VisibilityTexel)));
            if (objectChecking)
                hdrB.addPass(graph, "hdr_object_readback", hdr, renderExtent, 8);
            if (screenshotting)
                screenshotReadback.addPass(graph, "screenshot_readback", hdr, renderExtent, 8);
            if (denoiseChecking)
                denoiseReadback.addPass(graph, "denoise_readback", hdr, renderExtent, 8);
            if (taaChecking)
                taaReadback.addPass(graph, "taa_readback", hdr, renderExtent, 8);
        }
        // M11 --backend-check: the compute phase's last frame (frame F - 1); the hardware phase's
        // last frame is the verify readback above.
        if (backendChecking && frameNumber + 1 == options.backendCheck) {
            backendReadback.addPass(graph, "backend_readback", visibility, renderExtent,
                                    static_cast<uint32_t>(sizeof(VisibilityTexel)));
            backendRecord.recorded = true;
        }
        // --stream-check: frame 0 (the settled world) is verified after the frame, as the temporal check.
        if (streamChecking && frameNumber == kStreamSettleFrame)
            verifyReadback.addPass(graph, "stream_readback", visibility, renderExtent,
                                   static_cast<uint32_t>(sizeof(VisibilityTexel)));
        if (temporalFrame) {
            temporalRecorded = true;
            verifyReadback.addPass(graph, "temporal_readback", visibility, renderExtent,
                                   static_cast<uint32_t>(sizeof(VisibilityTexel)));
        }
        // --cache-noise-check: each phase's last frame's visibility, read once the device is idle
        // (the last phase's is the lastFrame readback above).
        if (cacheNoising && !lastFrame && (frameNumber + 1) % options.cacheNoiseCheck == 0)
            verifyReadback.addPass(graph, "cache_noise_readback", visibility, renderExtent,
                                   static_cast<uint32_t>(sizeof(VisibilityTexel)));
        // --stability-check, --lod-check: the HDR image of frames period-2 (A) and period-1 (B),
        // read back when the device is idle at the period's end.
        if (hdrPeriod != 0 && frameNumber % hdrPeriod == hdrPeriod - 2)
            hdrA.addPass(graph, "hdr_a_readback", hdr, renderExtent, 8);
        if (hdrPeriod != 0 && frameNumber % hdrPeriod == hdrPeriod - 1)
            hdrB.addPass(graph, "hdr_b_readback", hdr, renderExtent, 8);

        // Overlay text is built after addPasses so the sample count shows this frame, and before
        // graph.execute, since the present pass reads its address.
        if (showOverlay) {
            const MemoryStats memoryStats = allocator.stats();
            const voxel::World::StreamStats streamNow =
                streaming ? voxelWorld.streamStats() : voxel::World::StreamStats{};
            const OverlayInfo info{context,
                                   extent,
                                   renderExtent,
                                   frameMs,
                                   fps,
                                   profiler,
                                   memoryStats,
                                   graph.lastBarrierCount(),
                                   pipelines,
                                   sceneInfo.description,
                                   gpuScene.voxelCount(),
                                   gpuScene.nodeCount(),
                                   gpuScene.bytes(),
                                   renderer.lastStats(),
                                   counting,
                                   static_cast<DebugView>(view),
                                   camera,
                                   renderer.accumulatedSamples(),
                                   options.maxSamples,
                                   denoiseOn,
                                   taaOn,
                                   options.historyCap,
                                   renderer.cacheStats(),
                                   params.pathTrace.lightCache,
                                   options.cacheDetect,
                                   params.lod.enabled,
                                   options.lodBias,
                                   editing,
                                   options.brushRadius,
                                   lastCommit,
                                   hudInFlight,
                                   hudPending,
                                   static_cast<uint32_t>(objectDemo.objects.size() +
                                                         (modelPartsOn ? modelParts->objects.size() : 0)),
                                   options.objectsStill || objectsPaused,
                                   physicsOn,
                                   lastStep.awakeBodies,
                                   physicsScene.bodyCount(),
                                   lastStep.contacts,
                                   lastStepMs,
                                   physicsPaused,
                                   waterOn,
                                   waterFrozen,
                                   waterVolume0,
                                   waterVolume,
                                   waterWave,
                                   waterSubsteps,
                                   waterStepMs,
                                   hull.on,
                                   renderer.lastBackend(),
                                   hwAvailable,
                                   renderer.hwStats(),
                                   streaming,
                                   streamNow};
            buildOverlay(debugText, info);
        } else {
            debugText.clear();
        }
        const VkDeviceAddress textCells = debugText.upload(slot);
        graph.addPass(
            "present",
            [&](PassBuilder& pass) {
                pass.use(hdr, Access::FragmentSampled);
                pass.use(swap, Access::ColorAttachment);
            },
            [&heap, &pipelines, present, hdr, swap, extent, textCells, showOverlay, exposure](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();

                VkRenderingAttachmentInfo colorAttachment{};
                colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                colorAttachment.imageView = ctx.view(swap);
                colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // fully overwritten
                colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo renderingInfo{};
                renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                renderingInfo.renderArea.offset = {0, 0};
                renderingInfo.renderArea.extent = extent;
                renderingInfo.layerCount = 1;
                renderingInfo.colorAttachmentCount = 1;
                renderingInfo.pColorAttachments = &colorAttachment;
                vkCmdBeginRendering(cmd, &renderingInfo);

                VkViewport viewport{};
                viewport.x = 0.0f;
                viewport.y = 0.0f;
                viewport.width = static_cast<float>(extent.width);
                viewport.height = static_cast<float>(extent.height);
                viewport.minDepth = 0.0f;
                viewport.maxDepth = 1.0f;
                vkCmdSetViewport(cmd, 0, 1, &viewport);

                VkRect2D scissor{};
                scissor.offset = {0, 0};
                scissor.extent = extent;
                vkCmdSetScissor(cmd, 0, 1, &scissor);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines.get(present));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

                // The HDR image is sampled at the swapchain size (bilinear when they differ).
                PresentPush push{};
                push.hdrTexture = ctx.sampledIndex(hdr);
                push.samplerIndex = BindlessHeap::LinearClamp;
                push.textCells = textCells;
                push.exposure = exposure;
                push.showText = showOverlay ? 1u : 0u;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);
            });

        graph.execute(frame.cmd);
        TV_VK_CHECK(vkEndCommandBuffer(frame.cmd));

        VkCommandBufferSubmitInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cmdInfo.commandBuffer = frame.cmd;

        // Must match kAcquireWaitStage, which the graph uses to chain the swapchain image's first
        // layout transition after this wait.
        VkSemaphoreSubmitInfo waitInfo{};
        waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waitInfo.semaphore = frame.imageAvailable;
        waitInfo.stageMask = kAcquireWaitStage;

        VkSemaphoreSubmitInfo signalInfo{};
        signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signalInfo.semaphore = swapchain.renderFinished(imageIndex);
        signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSubmitInfo2 submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.waitSemaphoreInfoCount = 1;
        submit.pWaitSemaphoreInfos = &waitInfo;
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &cmdInfo;
        submit.signalSemaphoreInfoCount = 1;
        submit.pSignalSemaphoreInfos = &signalInfo;
        TV_VK_CHECK(vkQueueSubmit2(context.queue(), 1, &submit, frame.inFlight));

        const VkResult presented = swapchain.present(context.queue(), imageIndex);
        if (presented == VK_ERROR_OUT_OF_DATE_KHR) {
            needRebuild = true;
        } else if (presented == VK_SUBOPTIMAL_KHR && framebufferDiffers(window, swapchain.extent())) {
            // SUBOPTIMAL can persist on some platforms; only rebuild when the size really changed.
            needRebuild = true;
        }

        // M14a: the frame's record. The CPU time ends with the present; the edit scenario's visible frame is
        // waited for (its latency ends when the GPU has finished it).
        if (bench) {
            const double benchCpuMs =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - benchCpuStart).count();
            if (bench->wantsFenceWait(frameNumber))
                TV_VK_CHECK(vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX));
            const MemoryStats benchMemory = allocator.stats();
            const voxel::World::StreamStats benchStream =
                streaming ? voxelWorld.streamStats() : voxel::World::StreamStats{};
            bench::FrameSample sample;
            sample.frame = frameNumber;
            sample.intervalMs = benchIntervalMs;
            sample.cpuMs = benchCpuMs;
            sample.camera = &camera;
            sample.sceneMiB = static_cast<double>(gpuScene.bytes()) / kMiB;
            sample.allocReserved = benchMemory.reservedBytes;
            sample.allocUsed = benchMemory.usedBytes;
            sample.hardware = renderer.lastBackend() == TraceBackend::Hardware;
            sample.streaming = streaming;
            sample.streamPending = benchStream.requestsPending;
            sample.streamRetainedBytes = benchStream.retainedBytes;
            sample.streamGenerated = benchStream.generated;
            sample.streamGpuBytes = benchStream.gpuBytes;
            sample.streamBudgetBytes = benchStream.budget.bytes;
            sample.streamLimited = benchStream.budget.limited;
            sample.streamCoarsened = benchStream.budget.coarsened;
            sample.streamDropped = benchStream.budget.dropped;
            bench->endFrame(sample);
        }

        ++frameNumber;

        // --lod-check: the phase clock starts when its first frame is done (device idle), so the
        // startup and the first frame of each phase are not timed.
        if (lodChecking && frameNumber % options.lodCheck == 1) {
            context.waitIdle();
            lodPhaseStart = std::chrono::steady_clock::now();
        }

        // Idle the device at the frames the checks read back (the readbacks then belong to them).
        if (cacheRevisiting && frameNumber == kCacheRevisitTurnFrame) {
            context.waitIdle();
            revisitBefore = downloadHistory(renderer, uploader);
        }
        // --cache-noise-check: at the end of each phase (frameNumber = p F, p = 1..4) the device is
        // idle, so the history and the visibility readback are that phase's last frame.
        if (cacheNoising && frameNumber % options.cacheNoiseCheck == 0) {
            context.waitIdle();
            const auto split = std::chrono::steady_clock::now();
            CacheNoisePhase& phase = noisePhases[frameNumber / options.cacheNoiseCheck - 1];
            PtImage image;
            renderer.readHistoryNow(uploader, image);
            phase.captured = true;
            phase.samples = image.samples;
            phase.mean = std::move(image.mean);
            phase.texels = copyTexels(verifyReadback);
            phase.msPerFrame = millisecondsPer(noisePhaseStart, split, options.cacheNoiseCheck);
            noisePhaseStart = split;
        }
        // --lod-check: at each phase end (device idle) the phase's stats and its last two HDR frames.
        if (lodChecking && frameNumber % options.lodCheck == 0) {
            context.waitIdle();
            const auto split = std::chrono::steady_clock::now();
            LodCheckPhase& phase = lodPhases[frameNumber / options.lodCheck - 1];
            phase.captured = true;
            phase.stats = renderer.lastStats();
            phase.hdr = captureHdrPair(hdrA, hdrB);
            phase.msPerFrame = millisecondsPer(lodPhaseStart, split, options.lodCheck - 1);
        }

        // --stream-check, frame 0 (settled from empty): the policy's tiers, the full-world comparison (b)
        // and the traversal check of frame 0 (its readback was added with the frame). Nothing changed the
        // world since frame 0's settle: the camera moves only in the next frame.
        if (streamChecking && frameNumber == kStreamSettleFrame + 1) {
            context.waitIdle();
            const uint32_t renderHeight = streamRenderHeight(options, swapchain.extent());
            const float scale = voxel::lodScale(options.lodBias, std::tan(0.5f * camera.verticalFov), renderHeight);
            bool passed = checkStreamTiers(voxelWorld, *streamSource, streamSettings, camera.position, scale,
                                           /*strict*/ true, "stream-check (a) frame 0");
            if (options.sceneSize <= kStreamValidateMaxSize && !voxelWorld.validate()) {
                TV_LOG_ERROR("stream-check (a): World::validate failed at frame 0");
                passed = false;
            }
            if (options.sceneSize <= kStreamExactMaxSize) {
                voxel::VoxelTree full(8);
                if (options.models)
                    buildResidentFromSource(*streamSource, full); // M13: the chunks of the source
                else
                    world::buildTerrain(full, options.sceneSize, /*watertight*/ true);
                const std::vector<voxel::LodMaterial> lodMats = lodMaterials(materials);
                passed = checkStreamExact(voxelWorld, full, lodMats, camera, scale, options.editWorkers,
                                                          detailMinCell(options)) && passed;
            } else {
                TV_LOG_INFO("stream-check (b): skipped (--scene-size above %u)", kStreamExactMaxSize);
            }
            const voxel::LodData worldLod = worldLodData(voxelWorld);
            if (!verifyLastFrame(voxelWorld.view(), renderer, verifyReadback, options, counting, &worldLod,
                                 renderer.lastObjectSlots(), nullptr))
                passed = false;
            TV_LOG_INFO("stream-check frame 0: %s", passed ? "PASSED" : "FAILED");
            if (!passed) runFailed = true;
        }
        // --coarse-check, frame 1 (the coarse world settled at frame 0 and not changed since): the coarse world's
        // World::validate() at the small sizes, then the exact world and the CPU images of both (runCoarseCheck).
        if (coarseChecking && frameNumber == kStreamSettleFrame + 1) {
            context.waitIdle();
            const uint32_t renderHeight = streamRenderHeight(options, swapchain.extent());
            const float scale = voxel::lodScale(options.streamBias, std::tan(0.5f * camera.verticalFov), renderHeight);
            bool passed = true;
            if (options.sceneSize <= kStreamValidateMaxSize && !voxelWorld.validate()) {
                TV_LOG_ERROR("coarse-check: World::validate failed on the coarse world");
                passed = false;
            }
            passed = runCoarseCheck(voxelWorld, streamSource, streamSettings, camera, scale, materials,
                                    lodMaterials(materials), options.editWorkers, detailMinCell(options)) && passed;
            TV_LOG_INFO("coarse-check: %s", passed ? "PASSED" : "FAILED");
            if (!passed) runFailed = true;
        }
        if (temporalFrame) {
            // Idle the device, so the history and the visibility readback are both this frame's.
            context.waitIdle();
            if (!runTemporalCheck(tree, renderer, uploader, verifyReadback)) runFailed = true;
        }

        if (++statsFrames == kStatsInterval) {
            const auto statsNow = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(statsNow - statsTime).count();
            const double count = static_cast<double>(statsFrames);
            TV_LOG_INFO("avg %.1f fps, %.3f ms/frame", count / seconds, seconds * 1000.0 / count);
            statsTime = statsNow;
            statsFrames = 0;
        }
    }

    // The last frame is complete once the device is idle; then the readbacks can be read.
    context.waitIdle();
    if (bench) { // M14a: every pixel of the last frame's HDR image must be finite
        bench->setNonFinite(lastFrameRecorded ? countNonFinite(copyRgb(hdrB)) : 0);
    }
    if (options.logGpuTimings && profiler.supported()) {
        TV_LOG_INFO("gpu: total %.3f ms", profiler.totalMs());
        for (const GpuTiming& timing : profiler.timings())
            TV_LOG_INFO("gpu: %*s%s %.3f ms", static_cast<int>(2 * timing.depth), "", timing.name.c_str(),
                        timing.smoothedMs);
    }
    if (editChecking && lastFrameRecorded) {
        // The drain: every dirty chunk rebuilt and integrated (the device is idle, so none is in flight).
        voxel::CommitOptions drain;
        drain.wait = true;
        drain.compactBytes = 0; // the check expects the drain to change nothing
        const voxel::CommitResult drained = voxelWorld.commit(drain);
        // M11: keep the hardware scene in step (no frame follows); deferred while compute runs.
        if (hwActiveAt(frameNumber)) {
            if (hwSceneStale)
                renderer.hwSceneUploaded(voxelWorld.view(), voxelWorld.view().rootLevel);
            else if (!drained.chunksChanged.empty())
                renderer.hwChunksChanged(voxelWorld.view(), voxelWorld.view().rootLevel, drained.chunksChanged);
            hwSceneStale = false;
        } else if (!drained.chunksChanged.empty()) {
            hwSceneStale = true;
        }
        if (drained.needsUpload() || drained.lightsChanged) {
            TV_LOG_ERROR("edit-check: the drain integrated changes after the last frame (not uploaded)");
            runFailed = true;
        }
    }
    // --stream-check, the last frame (settled at the fly's end): the tiers within the hysteresis band,
    // the world's own checks and the traversal check of that frame.
    if (streamChecking) {
        if (!lastFrameRecorded) {
            TV_LOG_ERROR("stream-check: the last frame was not rendered");
            runFailed = true;
        } else {
            const uint32_t renderHeight = streamRenderHeight(options, swapchain.extent());
            const float scale = voxel::lodScale(options.lodBias, std::tan(0.5f * camera.verticalFov), renderHeight);
            bool passed = checkStreamTiers(voxelWorld, *streamSource, streamSettings, camera.position, scale,
                                           /*strict*/ false, "stream-check (c) last frame");
            if (options.sceneSize <= kStreamValidateMaxSize && !voxelWorld.validate()) {
                TV_LOG_ERROR("stream-check (c): World::validate failed at the last frame");
                passed = false;
            }
            // (b) again at the fly's end, against the resident world at the final camera.
            if (options.sceneSize <= kStreamExactMaxSize) {
                voxel::VoxelTree full(8);
                if (options.models)
                    buildResidentFromSource(*streamSource, full); // M13: the chunks of the source
                else
                    world::buildTerrain(full, options.sceneSize, /*watertight*/ true);
                const std::vector<voxel::LodMaterial> lodMats = lodMaterials(materials);
                passed = checkStreamExact(voxelWorld, full, lodMats, camera, scale, options.editWorkers,
                                                          detailMinCell(options)) && passed;
            }
            const voxel::LodData worldLod = worldLodData(voxelWorld);
            if (!verifyLastFrame(voxelWorld.view(), renderer, verifyReadback, options, lastFrameCounted, &worldLod,
                                 renderer.lastObjectSlots(), nullptr))
                passed = false;
            TV_LOG_INFO("stream-check last frame: %s", passed ? "PASSED" : "FAILED");
            if (!passed) runFailed = true;
        }
    }
    if (verifying || editChecking || screenshotting) {
        if (!lastFrameRecorded) {
            TV_LOG_ERROR("verify/screenshot: the last frame was not rendered");
            runFailed = true;
        } else {
            if (verifying || editChecking) {
                // The world's own LOD (the arrays the GPU reads) and its committed voxels.
                const voxel::LodData worldLod = worldLodData(voxelWorld);
                if (!verifyLastFrame(voxelWorld.view(), renderer, verifyReadback, options,
                                     lastFrameCounted, &worldLod, renderer.lastObjectSlots(),
                                     waterOn ? &waterSurface : nullptr))
                    runFailed = true;
                // The world's LOD against a full rebuild, so the check above is not only
                // comparing the world with itself (--edit-check validates in runEditCheck).
                // A streamed world has tier requests pending after the last frame: drain them (the GPU
                // copy is not used after this) before the validation.
                if (verifying && streaming) settleStream(camera, streamRenderHeight(options, swapchain.extent()));
                if (verifying && !voxelWorld.validate()) runFailed = true;
                // M13 --scene models: the verified frame must show the models (some world hit on an imported
                // material). "models-check: PASSED" is logged only when every check above passed too.
                if (verifying && options.models) {
                    if (!runModelHitCheck(verifyReadback, worldLod)) runFailed = true;
                    TV_LOG_INFO("models-check: %s", runFailed ? "FAILED" : "PASSED");
                }
            }
            if (screenshotting) {
                const VkExtent2D shotExtent = screenshotReadback.extent();
                if (writeHdrScreenshotPpm(options.screenshot.c_str(), screenshotReadback.data(),
                                          shotExtent.width, shotExtent.height, exposure)) {
                    TV_LOG_INFO("screenshot: %s (%ux%u)", options.screenshot.c_str(), shotExtent.width,
                                shotExtent.height);
                } else {
                    runFailed = true;
                }
            }
        }
    }

    // --stream-fly (M14d), after the verified frame (the GPU copy is not used any more): one waiting commit
    // with a large compaction budget. Each pool must then be within its contract (free bytes at most 25 % of
    // its extent, or under its threshold), and if the pools were above the trigger before it, blocks must
    // have moved (during the fly or in this commit). A fly that never needed compaction passes: the
    // in-place updates were exercised by the verified frame whenever blocks did move.
    if (options.streamFly && streaming) {
        logStreamState("fly end", 0.0);
        const auto contract = [](const voxel::World::StreamStats& s) {
            for (const auto& a : s.arenas)
                if (a.freeBytes * 4 > a.extentBytes && a.freeBytes > a.thresholdBytes) return false;
            return true;
        };
        const voxel::World::StreamStats pre = voxelWorld.streamStats();
        voxel::CommitOptions finalCommit;
        finalCommit.wait = true;
        finalCommit.compactBytes = kStreamFlyFinalCompactBytes;
        voxelWorld.commit(finalCommit);
        const voxel::World::StreamStats post = voxelWorld.streamStats();
        TV_LOG_INFO("stream-fly: pools before the final commit %s the contract; moved %.2f MiB in all (%.2f MiB in the final "
                    "commit); free %.2f MiB of extent %.2f MiB, reserved %.1f MiB, capacity %.1f MiB",
                    contract(pre) ? "within" : "above", static_cast<double>(post.compactMovedBytes) / kMiB,
                    static_cast<double>(post.compactMovedBytes - pre.compactMovedBytes) / kMiB,
                    static_cast<double>(post.freeBytes) / kMiB,
                    static_cast<double>(post.arenas[0].extentBytes + post.arenas[1].extentBytes +
                                        post.arenas[2].extentBytes) / kMiB,
                    static_cast<double>(post.reservedBytes) / kMiB, static_cast<double>(post.capacityBytes) / kMiB);
        if (!contract(post)) {
            TV_LOG_ERROR("stream-fly: a pool is above its free-space contract after the final compaction");
            runFailed = true;
        }
        if (!contract(pre) && post.compactMovedBytes == 0) {
            TV_LOG_ERROR("stream-fly: the pools were above the compaction trigger but no block ever moved");
            runFailed = true;
        }
    }

    // M11 --backend-check: compute frame against hardware frame (the hardware frame's verify ran above).
    if (backendChecking) {
        if (!backendRecord.recorded || !lastFrameRecorded) {
            TV_LOG_ERROR("backend-check: the frames were not rendered (the window closed early?)");
            runFailed = true;
        } else if (!runBackendCheck(backendReadback, verifyReadback, backendRecord, !runFailed)) {
            runFailed = true;
        }
    }
    // M11: a run that asked for the hardware backend (a check run with --backend hw, or --backend-check)
    // must have traced its last frame in hardware, with chunk BLASes built; --hw-expect adds coverage.
    // Without this, a run could pass on the compute backend.
    const bool hwRequested = backendChecking || (options.checkRun && options.backend == BackendOption::Hardware);
    if (hwRequested) {
        const HwSceneStats hw = renderer.hwStats();
        const bool lastHardware = renderer.lastBackend() == TraceBackend::Hardware;
        if (!lastFrameRecorded) {
            TV_LOG_ERROR("hw: no frame was rendered (hardware backend requested)");
            runFailed = true;
        } else if (!lastHardware) {
            TV_LOG_ERROR("hw: the last frame was traced with the compute backend (hardware backend requested)");
            runFailed = true;
        }
        // A streamed view may hold only coarse (truncated) chunks: no fine BLAS, but coarse boxes.
        if (hw.chunkBlases == 0 && hw.coarseBoxes == 0) {
            TV_LOG_ERROR("hw: no chunk BLASes and no coarse boxes in the hardware scene");
            runFailed = true;
        }
        HwCoverage coverage;
        if (options.hwExpect != 0 && lastFrameRecorded) coverage = countHwCoverage(verifyReadback);
        if ((options.hwExpect & kHwExpectCoarse) != 0) {
            if (hw.coarseBoxes == 0) {
                TV_LOG_ERROR("hw: --hw-expect coarse: no coarse boxes in the hardware scene");
                runFailed = true;
            }
            if (coverage.largeCellHits == 0) {
                TV_LOG_ERROR("hw: --hw-expect coarse: the verified frame has no hit in a cell larger than 16");
                runFailed = true;
            }
        }
        if ((options.hwExpect & kHwExpectObjects) != 0) {
            if (hw.instances <= hw.chunkBlases) {
                TV_LOG_ERROR("hw: --hw-expect objects: no object instances (%u instances, %u chunk BLASes)",
                             hw.instances, hw.chunkBlases);
                runFailed = true;
            }
            if (coverage.objectHits == 0) {
                TV_LOG_ERROR("hw: --hw-expect objects: the verified frame has no hit on an object");
                runFailed = true;
            }
        }
        if ((options.hwExpect & kHwExpectUpdates) != 0) {
            // The TLAS is refitted while its instance list is unchanged, and a full BUILD is forced every
            // 64 updates of a slot: a run that expects updates must see both.
            if (hw.tlasUpdatesTotal == 0) {
                TV_LOG_ERROR("hw: --hw-expect updates: no TLAS update was recorded");
                runFailed = true;
            }
            if (hw.tlasPeriodicRebuildsTotal == 0) {
                TV_LOG_ERROR("hw: --hw-expect updates: %llu updates but no periodic rebuild (every 64 per slot)",
                             static_cast<unsigned long long>(hw.tlasUpdatesTotal));
                runFailed = true;
            }
        }
        if ((options.hwExpect & kHwExpectCompaction) != 0) {
            if (hw.blasCompactedTotal == 0) {
                TV_LOG_ERROR("hw: --hw-expect compaction: no BLAS was compacted (%llu BLAS built)",
                             static_cast<unsigned long long>(hw.blasBuiltTotal));
                runFailed = true;
            }
        }
        TV_LOG_INFO("hw accel: TLAS updates %llu, builds %llu (%llu periodic), static frames %llu; BLAS built %llu, compacted %llu, saved %llu bytes; "
                    "device %llu bytes, host %llu bytes (staging of the last frame %llu), prims %llu/%llu boxes, fine boxes %u, coarse boxes %u",
                    static_cast<unsigned long long>(hw.tlasUpdatesTotal),
                    static_cast<unsigned long long>(hw.tlasBuildsTotal),
                    static_cast<unsigned long long>(hw.tlasPeriodicRebuildsTotal),
                    static_cast<unsigned long long>(hw.tlasStaticFramesTotal),
                    static_cast<unsigned long long>(hw.blasBuiltTotal),
                    static_cast<unsigned long long>(hw.blasCompactedTotal),
                    static_cast<unsigned long long>(hw.compactionBytesSaved),
                    static_cast<unsigned long long>(hw.deviceLocalBytes),
                    static_cast<unsigned long long>(hw.hostVisibleBytes),
                    static_cast<unsigned long long>(hw.stagingBytes),
                    static_cast<unsigned long long>(hw.primsUsedBoxes),
                    static_cast<unsigned long long>(hw.primsCapacityBoxes), hw.fineBoxes, hw.coarseBoxes);
        TV_LOG_INFO("hw: last frame %s; chunk BLASes %u, coarse boxes %u, instances %u; verified hits: "
                    "%llu in cells larger than 16, %llu on objects",
                    lastHardware ? "hardware" : "compute", hw.chunkBlases, hw.coarseBoxes, hw.instances,
                    static_cast<unsigned long long>(coverage.largeCellHits),
                    static_cast<unsigned long long>(coverage.objectHits));
    }
    if (referencing &&
        !runPtReference(options, tree, materials, lights, renderer, uploader, lastFrameRecorded,
                        waterOn ? &waterSurface : nullptr, options.materials ? &imported.materialsLayout : nullptr))
        runFailed = true;
    if (temporalChecking && !temporalRecorded) {
        TV_LOG_ERROR("temporal-check: frame %u was not rendered (the window closed early?)",
                     kTemporalMoveFrame);
        runFailed = true;
    }
    if (denoiseChecking &&
        !runDenoiseCheck(options, tree, materials, lights, renderer, uploader, denoiseReadback,
                         lastFrameRecorded))
        runFailed = true;
    if (taaChecking && !runTaaCheck(options, renderer, uploader, taaReadback, lastFrameRecorded))
        runFailed = true;
    if (cacheReferencing && !runCacheReference(options, tree, materials, lights, renderer, uploader,
                                               verifyReadback, lastFrameRecorded))
        runFailed = true;
    if (cacheRevisiting &&
        !runCacheRevisit(renderer, uploader, verifyReadback, revisitBefore, lastFrameRecorded))
        runFailed = true;
    if (cacheShadowing &&
        !runCacheShadow(options, tree, movedTree, movedMaterials, movedLights, renderer, uploader,
                        verifyReadback, lastFrameRecorded))
        runFailed = true;
    if (cacheNoising && !runCacheNoise(options, noisePhases))
        runFailed = true;
    if (stabilityChecking) {
        HdrPair pair;
        if (lastFrameRecorded) pair = captureHdrPair(hdrA, hdrB); // the device is idle here
        if (!runStabilityCheck(pair, lightCacheOn)) runFailed = true;
    }
    if (lodChecking && !runLodCheck(options, lodPhases))
        runFailed = true;
    if (editChecking && !runEditCheck(voxelWorld, editRecords, lastFrameRecorded))
        runFailed = true;
    if (objectChecking) {
        // M13: did any part's transform change between frame 0 and the last frame?
        bool modelPartsMoved = false;
        if (modelPartsOn && modelFirstPose.size() == modelParts->objects.size()) {
            for (size_t i = 0; i < modelFirstPose.size(); ++i) {
                if (std::memcmp(&modelFirstPose[i], &modelParts->objects[i].transform, sizeof(voxel::RigidTransform)) != 0)
                    modelPartsMoved = true;
            }
        }
        if (!runObjectCheck(options, voxelWorld, renderer, verifyReadback, hdrB, lastFrameRecorded,
                            lastFrameCounted, modelPartsMoved))
            runFailed = true;
    }
    if (physicsChecking &&
        !runPhysicsCheck(options, voxelWorld, physicsScene, renderer, verifyReadback, lastFrameRecorded,
                         lastFrameCounted, physicsRecord))
        runFailed = true;
    if (waterChecking &&
        !runWaterCheck(options, voxelWorld, physicsScene, *waterSim, waterSurface, renderer, verifyReadback,
                       lastFrameRecorded, lastFrameCounted, physicsRecord, waterRecord))
        runFailed = true;

    // M14b --beam check: a pixel whose beam texel differs from the no-beam reference fails the run.
    // The renderer's checks are read after the device is idle (the last frame may still be in flight).
    if (beamMode() == BeamMode::Check) {
        context.waitIdle();
        if (renderer.beamCheckFailed()) runFailed = true;
    }

    // Release everything this function created. Pending deletions reference the heap and the
    // allocator, so they run now, while both still exist. The remaining objects are destroyed
    // by their destructors in reverse declaration order when this function returns.
    deletions.flush();
    for (FrameSync& frame : frames) {
        vkDestroySemaphore(device, frame.imageAvailable, nullptr);
        vkDestroyFence(device, frame.inFlight, nullptr);
        vkDestroyCommandPool(device, frame.pool, nullptr); // frees frame.cmd
    }
    frames.clear();
}

// One whole run: the imported content, the window and the frame loop. `bench` (M14a) is the scenario's record.
static int runOnce(const AppOptions& options, bench::Run* bench) {
    TV_LOG_INFO("options: %ux%u frames=%u validation=%s vsync=%s", options.width, options.height,
                options.frames, options.validation ? "on" : "off", options.vsync ? "on" : "off");

    // M13: the imported content is loaded before the window (no GPU object yet).
    ImportedContent imported;
    if (!loadImportedContent(options, imported)) return 1;

    bool validationActive = false;
    bool runFailed = false;
    bool skipped = false;
    runScoped(options, imported, validationActive, runFailed, skipped, bench);

    // Read the counters only now: teardown messages (leaked objects reported by vkDestroyDevice /
    // vkDestroyInstance) are emitted while the render objects, Swapchain, Context and Window are
    // destroyed above. A skip goes through the same validation checks as a run: a skipped run whose
    // validation is missing or reported errors fails (1), not skips.
    bool failed = runFailed;
    if (options.validation) {
        if (!validationActive) {
            TV_LOG_ERROR("validation requested but not active");
            return 1;
        }
        const uint32_t errors = Context::validationErrorCount();
        const uint32_t warnings = Context::validationWarningCount();
        TV_LOG_INFO("validation: %u errors, %u warnings", errors, warnings);
        if (errors > 0) failed = true;
        if (bench) bench->setValidationErrors(errors);
    }
    if (failed) return 1;
    return skipped ? kSkipReturnCode : 0;
}

int runApp(const AppOptions& options) {
    if (!options.benchmark.empty())
        return bench::runSuite(options, [](const AppOptions& scenario, bench::Run& run) {
            return runOnce(scenario, &run);
        });
    return runOnce(options, nullptr);
}

} // namespace tv
