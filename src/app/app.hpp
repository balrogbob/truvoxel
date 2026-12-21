#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tv {

#ifdef NDEBUG
inline constexpr bool kDefaultValidation = false;
#else
inline constexpr bool kDefaultValidation = true;
#endif

// Ray tracing backend (M11, render/voxel_renderer.hpp TraceBackend). --backend compute|hw|auto:
// Compute (default) traces with the compute traversal; Hardware traces the world and the objects
// with ray queries on the TLAS (HwScene); Auto is Hardware when hardwareRtAvailable(), else
// Compute. Hardware without hardware RT warns once and renders with Compute; in a check run
// (--verify, any check mode, --backend-check) it is a skip: the app exits with 77 (CTest's
// SKIP_RETURN_CODE). In the window F9 toggles between Compute and Hardware (no toggle when the
// hardware is unavailable; scripted runs and --verify lock it). The overlay shows the backend in
// use and, for Hardware, the HwSceneStats.
enum class BackendOption : uint8_t { Compute, Hardware, Auto };

// --hw-expect bit flags (AppOptions::hwExpect).
enum HwExpect : uint32_t {
    kHwExpectCoarse = 1u << 0,
    kHwExpectObjects = 1u << 1,
    kHwExpectUpdates = 1u << 2,    // at least one TLAS UPDATE (refit) and one periodic rebuild happened
    kHwExpectCompaction = 1u << 3, // at least one BLAS was compacted (see hwCompactMinKiB: below that saving a BLAS is not compacted)
};

struct AppOptions {
    uint32_t width = 1280;   // window size in screen coordinates (framebuffer may differ on HiDPI)
    uint32_t height = 720;
    uint32_t frames = 0;     // 0 = run until window closed; N = render N frames then exit
    bool validation = kDefaultValidation;
    bool vsync = true;
    // M3 scene and rendering.
    uint32_t scene = 0;          // world::SceneKind (--scene terrain|blobs|spheres)
    uint32_t sceneSize = 2048;   // --scene-size N (64..16384, multiple of 64)
    uint32_t renderWidth = 0;    // --render-size WxH; 0 = follow the framebuffer
    uint32_t renderHeight = 0;
    uint32_t view = 7;           // DebugView (--view shaded|normal|depth|steps|material|voxel|face|path|
                                 // history|cache; default path; keys 1-9 and 0 at runtime)
    bool countUnique = false;    // --count enables exact unique-visible-voxel counting (also Tab
                                 // at runtime; --verify turns it on); --no-count disables it
    float exposure = 0.8f;       // --exposure X (0.01..100)
    bool hasCamera = false;      // --camera x,y,z,yawDeg,pitchDeg overrides the scene's camera
    float camera[5] = {};
    // --verify: after the last frame (--frames N, default 3 when --verify or --screenshot is
    // given without --frames; an explicit --frames 0 with either is a usage error), read back the visibility buffer, compare with the CPU ray cast every
    // verifyStride-th pixel (--verify-stride N, default 1), check the GPU unique count against
    // the CPU count of the visibility buffer, print a report; failure makes the exit code 1.
    bool verify = false;
    uint32_t verifyStride = 1;
    std::string screenshot;      // --screenshot PATH: write the last frame's shaded image (PPM);
                                 // failing to write it makes the exit code 1
    // M4 path tracing.
    uint32_t bounces = 2;        // --bounces N (0..8)
    uint32_t maxSamples = 0;     // --spp N: stop accumulating at N samples per pixel (0 = never)
    bool hasSun = false;         // --sun AZ,EL (degrees; azimuth 0 = +z, 90 = +x; elevation
    float sun[2] = {};           // above the horizon, -90..90); default direction (0.4, 0.8, 0.3)
    float sunSize = 0.0f;        // --sun-size DEG: angular radius of the sun disk in degrees
                                 // (0.115..11.4, i.e. 0.002..0.2 rad); 0 = renderer default
    // M5 (render/denoise.hpp, render/reprojection.hpp).
    bool denoise = true;         // --denoise on|off (also key F5 at runtime)
    bool taa = true;             // --taa on|off (also key F6 at runtime)
    uint32_t historyCap = 512;   // --history N (1..65535)
    bool historyGiven = false;   // --history was given (--pt-reference keeps a cap below its N, M14c)
    // Light cache (M6, render/light_cache.hpp): --cache on|off (default on; key F7 toggles),
    // --cache-entries N (power of two 65536..67108864), --cache-samples N (1..16, default 1),
    // --cache-detect on|off (change detection, default on), --cache-cap N (16..65535,
    // default 512), --cache-budget F (refresh paths per pixel, 0..4, default 0.5; 0 = every
    // entry takes --cache-samples), --cache-footprint F (show converged faces up to F pixels
    // wide, gather larger ones per pixel; 0..1e6, default 2; 0 gathers every pixel). The
    // "cache" debug view is key 0 (--view cache).
    bool lightCache = true;
    uint32_t cacheEntries = 1u << 21;
    uint32_t cacheSamples = 1;
    bool cacheDetect = true;
    uint32_t cacheCap = 512;
    float cacheBudget = 0.5f;
    float cacheFootprint = 2.0f;
    // Level of detail (M7, voxel/lod.hpp): --lod on|off (default on; key F8 toggles),
    // --lod-bias F (0.25..8, default 1: a cell becomes a leaf when it is at most F pixels
    // across). The overlay shows "lod: on (bias F, F8)" / "lod: off (F8)". Every M4..M6 check
    // (--pt-reference, --temporal-check, --denoise-check, --taa-check, the four --cache-*
    // checks) forces LOD off, so it tests what it tested before; --verify keeps the setting
    // (the CPU side uses buildLod(tree, lodMaterials(materials)) with the frame's camera and
    // lodScale).
    bool lod = true;
    float lodBias = 1.0f;
    // --stability-check: still-camera flicker guard for TAA (the fdb147c jitter fix) and, with
    // the cache on, for shown cache faces under jitter (light_cache.hpp, "shown pixels"). Forces
    // the path view, denoise and TAA on and LOD off, the scene camera unmoved; the cache
    // follows --cache (default on; CI runs it both ways);
    // renders 64 frames (--frames is fixed: 64) and downloads the final HDR image (the image
    // present samples, after TAA) of frames 62 and 63. d = frameDifference(f62, f63, all
    // rows) (render/stability.hpp). Logs d.meanAbs, d.relative; passes if d.nonFinite == 0 and
    // d.relative <= kStabilityLimit and d.meanLum >= kMinMeanLum (0.01: not a black image)
    // (0.012: lavapipe measures, on the CI scene, 0.005 with the cache off and 0.042 with the
    // jitter correction removed; with the cache on the limit is
    // kStabilityCacheLimit = 0.008: 0.0049 measured, 0.0117 with the pre-fix shown pixels).
    // The M7 --lod-check is unchanged.
    bool stabilityCheck = false;
    // --lod-check F (16..256): two phases of F frames each with a still camera, path view,
    // denoise, TAA and cache at their option values, unique counting on (FrameStats): LOD
    // off, then LOD on at --lod-bias (the switch resets history and cache). Per phase: the
    // averageSteps of its last counted frame, and the final HDR image of its last two frames
    // (A = frame F-2, B = frame F-1 of the phase). Metrics: stepsRatio = stepsOn / stepsOff;
    // flickerOff / flickerOn = frameDifference(A, B, rows [0, height / 3)).relative (the top
    // third: the far field in the terrain views); imageDiff = tileDifference(B_off, B_on,
    // tile 8). Logs all of them and the wall-clock ms per frame of each phase (timed from the end
    // of the phase's first frame, so startup is excluded). Passes if no image has non-finite
    // pixels, both phases' B images have mean luminance >= kMinMeanLum (frameDifference over
    // all rows), stepsRatio <= kLodStepsLimit, flickerOn <=
    // kLodFlickerLimit * flickerOff + 1e-4 and imageDiff <= kLodImageLimit (constants in
    // app.cpp: 0.9, 1.5 and 0.10; measured 0.83, 1.26 and 0.07 on the CI scene; the flicker
    // bound is a regression guard, since after 32 frames both phases are still converging). (--frames is fixed: 2 F.)
    uint32_t lodCheck = 0;
    // --log-gpu-timings: at exit, log the GPU profiler's smoothed time of every pass and the
    // total ("gpu: <pass> <ms>"; nothing when timestamps are unsupported).
    bool logGpuTimings = false;
    // --temporal-check: forces the path view and TAA off; renders 16 frames with a still
    // camera, then moves it by 0.02 * scene size voxels along the camera's right vector and
    // turns it 1 degree (yaw +), renders frame 16 with the moved camera and captures it
    // (--frames defaults to 19, must be >= 17 if given): downloads the history counts and the
    // visibility buffer of that frame and runs checkTemporalReuse; logs the counts (including
    // ambiguous) and fractions; failure makes the exit code 1.
    bool temporalCheck = false;
    // --denoise-check N (1..64): forces the path view, denoise on and TAA off; renders N + 2
    // frames with a still camera (history n = N + 2; --frames defaults to N + 2), downloads
    // the history (raw
    // estimate) and the hdr image (denoised), renders the CPU reference with
    // --pt-reference-spp M samples (default 256) and seed 0x5EED0001, runs checkDenoised and
    // logs it; failure makes the exit code 1.
    uint32_t denoiseCheck = 0;
    // --denoise-check-ratio R (0.05..1.0, default 0.6): DenoiseCheckResult::ratioLimit.
    // Requires --denoise-check.
    double denoiseCheckRatio = 0.6;
    // --taa-check: forces the path view, denoise and TAA on, --sun-size 0.115 (the smallest
    // disk: its radiance, about 2.4e5, is far above the half-float range) and a camera at the scene's default position looking
    // along the sun direction (towards the sun); renders 12 frames, turning the camera by
    // yaw +0.25 degrees per frame from frame 4 on (--frames defaults to 12, must be >= 8 if
    // given). Downloads the hdr image and the TAA history of the last frame and fails if any
    // value is non-finite, negative or above 65504, or if no hdr pixel has a channel above
    // 1000 (the sun must be in view; at 96x54 the disk is a fraction of a pixel and TAA's
    // neighbourhood clamp removes isolated hits, so the test runs at 640x360). Note: lavapipe
    // saturates out-of-range float -> half conversions instead of producing inf (Vulkan leaves
    // this to the implementation), so on lavapipe this check cannot detect a missing
    // tvHalfSafe; it guards range and finiteness of the TAA path on every driver. Logs the counts; failure makes the exit
    // code 1. Mutually exclusive with the other checks.
    bool taaCheck = false;
    // Light cache checks (render/light_cache.hpp has the criteria). Each forces the path view,
    // the cache on, denoise and TAA off, a still camera except where stated, and makes a
    // failure exit code 1. The M5 checks (--pt-reference, --temporal-check, --denoise-check,
    // --taa-check) force the cache off, so they test the per-pixel path tracer as before.
    // --cache-reference N (16..4096): N frames (--frames defaults to N); then
    //   checkCacheReference: the furnace scene against the analytic Le / (1 - a) (= 2 for
    //   world::kFurnace), every other scene against the M4 CPU reference rendered with
    //   kCacheReferenceBounces bounces and --pt-reference-spp M samples (default 128).
    //   --cache-reference-tile T (2..16, default 8): the tile size of the image comparison.
    uint32_t cacheReference = 0;
    uint32_t cacheReferenceTile = 8;
    // --cache-revisit-check: 48 still frames, capture the history ("before"); turn the camera
    //   yaw +180 degrees for 8 frames; turn it back to exactly the first camera; capture the
    //   first frame back ("after"); checkCacheRevisit. (--frames is fixed: 57.)
    bool cacheRevisitCheck = false;
    // --cache-shadow-check: scene occluder only (usage error otherwise), sun forced to azimuth
    //   0, elevation 70 degrees. 48 frames with occluder variant 0, then the scene is rebuilt
    //   with variant 1 and re-uploaded (GpuVoxelScene::upload; the cache is not reset), 12 more
    //   frames; captures the history and visibility of the last frame; shadow masks by CPU
    //   rays from each hit point towards the sun direction (voxel::raycast from
    //   offsetFromFace, tMax TV_FAR) against the variant-0 and variant-1 trees; floor = the
    //   hit is the floor's top face (+y); reference = M4 CPU reference of variant 1 with
    //   kCacheReferenceBounces bounces and --pt-reference-spp M (default 64);
    //   checkCacheShadow. (--frames is fixed: 60.)
    bool cacheShadowCheck = false;
    // --cache-noise-check F (8..256): four phases of F frames each, still camera: cache on
    //   with seed 1, cache on with seed 2, cache off with seed 1, cache off with seed 2 (each
    //   change resets the cache and the history), capturing the history mean after each;
    //   relativeNoise of the two cache images and of the two plain images; passes if
    //   noiseCache <= 0.9 * noisePlain (light_cache.hpp, relativeNoise). Logs both, their ratio,
    //   the wall-clock frame time of each mode and the equal-time figure of merit
    //   noise^2 * ms for each (lower is better; logged, not tested). (--frames is fixed: 4 F.)
    uint32_t cacheNoiseCheck = 0;
    // --pt-reference N (16..65536): render N path-traced samples per pixel (forces the path
    // view and --spp N, denoise and TAA off, history cap at least N; render size at least 8x8;
    // with no camera input; every pixel's history n must equal N). The first
    // kPtWarmupFrames = 3 frames are rendered with the sun azimuth turned by 90 degrees, so the
    // switch to the real settings must reset the accumulation (tests reset detection and the
    // reset flag); --frames defaults to N + 3 + 2 and must be >= N + 3 + 1 if given. Then it
    // downloads the accumulation, render the CPU reference (render/
    // path_reference.hpp) with --pt-reference-spp M samples (16..65536, default N) and seed 0x5EED0001,
    // compare with comparePtImages (default options) and log the result; for the furnace
    // scene also compare the GPU image with the analytic constant sum_{d<=bounces} 0.5^d.
    // Any failure makes the exit code 1. --verify, --pt-reference, --temporal-check,
    // --denoise-check, --taa-check, the four --cache-* checks, --stability-check and
    // --lod-check are mutually exclusive.
    uint32_t ptReference = 0;
    uint32_t ptReferenceSpp = 0;
    // M8 chunked editing (voxel/world.hpp). The scene is a voxel::World, uploaded once and then
    // updated in place per commit. Interactive edit tools: while the mouse is captured (a click
    // captures it, Esc releases), the left mouse button erases a sphere of --brush-radius N
    // (1..256 voxels, default 8) at the voxel under the screen centre, the right button places a
    // sphere of stone that touches the hit face. A held button repeats every 100 ms. --edit-budget N
    // (1..65536, default 64) caps the dirty chunks rebuilt per commit; --edit-settle MS (0..1000,
    // default 0) is the settle window of world.hpp.
    uint32_t brushRadius = 8;
    uint32_t editBudget = 64;
    uint32_t editSettleMs = 0;
    uint32_t poolCompactMiB = 2; // --pool-compact MiB (0..1024): CommitOptions::compactBytes of the frame commits; 0 = off
    uint32_t editWorkers = 0;    // --edit-workers N (0..256): chunk rebuild threads; 0 = automatic
    // --edit-check: 4 warm-up frames, then 8 scripted sphere edits (radii 6..40, some straddling a
    // chunk plane). Each edit is applied in one frame and the following frames run non-blocking
    // commits until the world is clean (at most 200 frames); the GPU copy follows in place.
    // Then a drain commit (wait) and the --verify check on the world (GPU visibility vs the CPU
    // ray cast on world.view(), LOD on) plus world.validate(). Logged per edit: frames until
    // integrated, integrate time, chunks rebuilt, bytes uploaded. Exit code 1 on failure. The
    // frame count is set by the script (--frames is not allowed). Mutually exclusive with the
    // other checks; the view is Shaded and the unique count is on.
    bool editCheck = false;
    // M8 moving voxel objects (voxel/object.hpp, render/object_pool.hpp). --objects N (0..4096):
    // N demo objects (a crate, a rock and a lamp in turn: object k has shape k % 3) orbiting
    // ahead of the scene's default camera. Their motion is a function of the frame number
    // (60 frames per second of t); --objects-still holds them at t = 0. Objects are on for the
    // plain run, --verify and --pt-reference (the CPU reference takes the last frame's objects,
    // so --pt-reference also needs --objects-still); the other checks spawn none.
    // --object-check N (2..256): N frames, path-traced, objects moving, a still camera; then the
    // --verify traversal check with the objects (must pass), some pixels must hit objects, and
    // the final HDR image must be finite. Needs --objects; --frames is N. Mutually exclusive
    // with the other checks.
    uint32_t objects = 0;
    bool objectsStill = false;
    uint32_t objectCheck = 0;
    // M9 rigid bodies and destruction (physics/scene.hpp, physics/islands.hpp, docs/PLAN.md §6.3).
    // --physics: each interactive edit (erase, place) detaches the world pieces it disconnects from
    // the ground; they become bodies. Bodies step at the wall clock (60 Hz, at most 4 steps a frame;
    // P pauses), are drawn as objects and bake back into the world when they rest. With --objects N
    // the N demo shapes start as a pile above the view centre instead of orbiting. In the window O
    // drops a crate 2 m ahead of the camera with a small forward velocity. The overlay shows the
    // awake and total bodies, the contacts and the last step's time.
    bool physics = false;
    // --physics-check N (60..3600; needs --physics, --scene terrain and --scene-size 256 or more;
    // N frames, --frames is set to N): a scripted run, one step per frame, path view not required.
    // Setup after load: a stone pillar on the terrain at the view centre, a horizontal 8-voxel cut
    // through it 40 voxels above its base (the part above detaches), and three crates in a row
    // beside it, side by side along z. Passes when at least one island detached, the pillar top
    // (the cut's largest island) was baked, every setup body is baked or asleep (none removed by
    // the kill plane), no body or baked voxel is below groundY - 1, no body state is non-finite,
    // the world's voxel count equals the setup's count plus the bodies' voxels (2% tolerance), the
    // world validates and the --verify traversal check of the last frame passes. Mutually
    // exclusive with the other checks.
    uint32_t physicsCheck = 0;
    // M10 water (water/water_sim.hpp, water/buoyancy.hpp, voxel/water_surface.hpp, docs/PLAN.md
    // §6.4). --water: a shallow-water simulation over the scene's x/z footprint, flooded to
    // groundY + 0.10 size (terrain) or 0.05 size (other scenes); --water-level Y overrides the
    // level (absolute y; refused with --water-check; a warning when it floods no cell). Interactive:
    // it steps with the physics clock (60 Hz, at most 4 steps a frame; P pauses water and bodies
    // together); --physics adds buoyancy and the body loads. Edits and bakes re-sample the ground
    // under them and keep each column's depth h: placing stone raises the local surface (the extra
    // water flows away), erasing lowers it; the volume is conserved. In the window B toggles a
    // kinematic hull (64 x 16 x 24 voxels, half submerged) that swings back and forth along x over
    // the middle of the footprint, in the strip of rows (its z) with the largest summed depth along
    // its reach, every cell of which is at least 8 voxels deep (the hull never sits on land). It
    // presses on the water as a box load. With --water-still the water never steps, so the hull
    // stays at its start pose; while the water is paused (P) or still, B clears the loads so the
    // drawn surface has no dent from a hull that is not pressing. Bodies get densities with --water
    // (crates 0.5, rocks 2.5, lamps 0.8, islands 2.5). The overlay shows the volume, its drift, the
    // wave height, the substeps and the step time, and the keys include B.
    bool water = false;
    bool hasWaterLevel = false;
    float waterLevel = 0.0f;
    // --water-still: the simulation never steps (a static surface); required with --pt-reference.
    bool waterStill = false;
    // --water-check N (120..3600; needs --water, --scene terrain, --scene-size 256 or more; implies
    // --physics; N frames, --frames is N; refused with --water-level and --water-still). Flood, then
    // the hull moves over the flat flood for the first second; at 1 s three crates and a rock are
    // dropped from 40 voxels above the level over the deepest water of the footprint (the hull keeps
    // moving). Passes when: the volume drift is below 1e-3; the hull wake exceeds one voxel, where the
    // wake is the largest |level - rest| over the wet cells (depth >= 4 voxels) within 16 voxels of
    // the hull's footprint but not under it, over the water steps before the drop (with the hull's
    // load disabled it is 0 and the check fails); the crates float without touching the world; the
    // rock rests on the ground; no body is killed; and the --verify traversal check of the last frame
    // (with the water) passes. Mutually exclusive with the other checks.
    uint32_t waterCheck = 0;
    // M11 hardware ray tracing (render/hw_scene.hpp). --backend compute|hw|auto (default compute,
    // see BackendOption above). Under --backend-check the --backend option is ignored.
    BackendOption backend = BackendOption::Auto;
    // --backend-check F (8..256; needs --render-size; --frames is 2 F): still camera, shaded view,
    // F frames with the compute backend, then F frames with the hardware backend. The visibility
    // buffer of each backend's last frame is read back and compared per pixel (hit, instance,
    // voxel, normal, lodLevel and t; t within 1e-4 relative), and the GPU time of the "primary"
    // pass of each backend is logged (profiler timestamps; the first frame of each phase is not
    // timed). The --verify traversal check runs on the hardware frame (--verify is implied; with --stream, --stream-wait is implied too). Passes
    // iff that verify passes and the differing pixels are at most 0.1 % of all pixels. Exit code
    // 1 on failure; 77 (skip) without hardware ray tracing. Mutually exclusive with the other checks
    // and with --backend (the backend is fixed by the check).
    uint32_t backendCheck = 0;
    // --hw-expect coarse,objects (repeatable; needs --verify and --backend hw or --backend-check):
    // hardware-scene coverage that the run must show, on top of the hardware backend being used.
    // coarse: coarse boxes exist and the verified frame has a hit in a LOD cell larger than 16
    // (lodLevel > 4). objects: object instances exist in the TLAS and the verified frame has a hit
    // on an object. Bit flags (HwExpect).
    uint32_t hwExpect = 0;
    // --hw-compact-min KiB (0..1048576): the least saving (KiB) that makes the hardware scene compact a
    // BLAS (HwScene::setCompactMinKiB); 0 = compact whenever the compacted size is not larger (tests: lavapipe
    // reports the original size, so --hw-expect compaction needs 0). kHwCompactDefault = the scene's default,
    // max(10 % of the BLAS, 4 KiB).
    static constexpr uint32_t kHwCompactDefault = 0xFFFFFFFFu;
    uint32_t hwCompactMinKiB = kHwCompactDefault;
    // M12 streaming (voxel/stream.hpp, voxel/world.hpp "Streaming", docs/PLAN.md §6 "As built
    // (M12)"). --stream (terrain only; --scene-size up to 65536 with it, 16384 otherwise): the scene
    // is the streamed terrain source of world::terrainSource (watertight), the world starts empty
    // and each frame asks the policy (StreamPolicy::update, lodScale(--stream-bias)) for the tiers
    // of the chunks around the camera. The policy runs when the camera has moved 32 voxels (1/8
    // chunk) since its last run, when a tier changed in the last commit, or every 30 frames. Edits
    // keep their budget; the commit's budget is --stream-budget N tier results per commit, plus
    // --edit-budget while an edit waits (World has one maxChunks for both). Refused with --water,
    // --physics, --water-check and --physics-check (they read the world far from the camera), and
    // with every check mode but --verify, --stream-check and --coarse-check. The overlay shows the tier counts, the
    // pending and retained chunks, the content voxels (streamStats().contentVoxels) and the GPU bytes.
    // --stream-bias PX (0.25..16, default 2): pixels per truncated cell (a larger bias coarsens
    // more at mid distance, for less memory). --stream-distance M (0..1000 m, default 0 =
    // unlimited): chunks beyond it are not resident. --stream-wait: at startup, settle the policy
    // (wait commits until every requested tier is integrated) before the first frame. --stream
    // needs --lod on together with --verify (the CPU side traverses the truncated nodes with LOD).
    bool stream = false;
    float streamBias = 2.0f;      // --stream-bias PX (0.25..16)
    float streamDistance = 0.0f;  // --stream-distance M (0..1000); 0 = unlimited
    uint32_t streamBudget = 16;   // --stream-budget N (1..65536): tier results per commit
    uint32_t streamMemoryMiB = 0; // --stream-memory MiB: GPU budget of the streamed chunks (0 = none)
    bool streamMemoryGiven = false; // ... given (else the default from the device's memory)
    bool streamWait = false;      // --stream-wait
    // --stream-check (implies --stream; 42 frames, shaded, count on, LOD on at lodBias = streamBias:
    // --lod-bias is overridden so that the streamed image equals the resident one). Scripted:
    //  (a) frame 0: settle the policy from empty (wait commits until no request is pending), then
    //      the --verify traversal check of frame 0 (GPU visibility vs CPU ray cast of world.view()
    //      with LOD and truncation), World::validate() when --scene-size <= 1024, and every chunk
    //      that may have content has committed tier == StreamPolicy::desiredTier (Absent only for
    //      chunks without content);
    //  (b) when --scene-size <= 2048: the full world (buildTerrain, World::fromTree) against the
    //      streamed one: CPU primary rays on a 160x90 grid from the camera, LOD on at the same scale;
    //      hit, t, voxel, lodLevel, normal and the record content must match, except at most 0.1 %
    //      of the rays (grazing); at least 1 % of the rays must hit (a non-vacuous comparison: the LOD
    //      bias thins distant terrain, so a large --stream-bias gives sparse default views). The hits
    //      are bucketed by the committed tier of their chunk: every tier with hits needs >= 50 of them;
    //  (c) frames 1..40: the camera moves 0.4 * size voxels along +x with non-waiting commits (budget
    //      --stream-budget); frame 41: the policy is settled again at the final camera (commits wait,
    //      the GPU copy is uploaded whole), then the traversal check, (b) again, and (a)'s tier checks
    //      in the hysteresis band: rank(desiredTier at scale / kStreamHysteresis) <= rank(committed)
    //      <= rank(desiredTier at scale).
    // --stream-check and --stream-wait are mutually exclusive; --stream --verify implies --stream-wait
    // (the verified frame runs on a settled world; the end drain settles too).
    // Logs tier counts, content voxels, GPU MiB, generated chunks and the settle times. Exit 1 on failure.
    bool streamCheck = false;
    // --stream-fly (needs --stream; M14d): the camera flies 0.4 * size voxels along +x over 41 frames as in
    // --stream-check (c), with non-waiting commits and no settle: chunks stream in and out, the pool
    // compacts, and the GPU scene follows by in-place updates. Meant for --verify (the last frame's GPU
    // traversal against the CPU's on the world as the fly left it) and --frames >= 42.
    bool streamFly = false;
    // --stream-exact (needs --stream; M13e): the streamed coarse tiers (L2..L4) are generated at full
    // resolution, as in M12, instead of by ChunkSource::generateCoarse (World::setCoarseGeneration off).
    // --stream-check and --verify always run exact: they compare the streamed world with the resident
    // one or with its CPU traversal.
    bool streamExact = false;
    // --coarse-check (implies --stream; 2 frames; M13e): the streamed world with coarse generation, settled
    // at the start camera (frame 0), against the same source generated exactly (a second World, coarse off,
    // settled from empty at the same camera, scale and settings). Both are rendered on the CPU (shaded
    // primary rays on a grid) at frame 1: the mean absolute per-channel difference and the fraction of
    // pixels whose largest channel difference exceeds a threshold must be within the tolerances. Also the
    // tier checks of both worlds. Mutually exclusive with the other check modes.
    bool coarseCheck = false;
    // M13 content (src/content, docs/PLAN.md M13). --scene models: the models in modelFiles (--model
    // FILE, repeatable, at least one) in a row on a flat ground (content::modelScene), streamed like the
    // terrain (so it implies --stream). --model-vpm V (8..400, default 400) is the voxels per metre of
    // every model (2.5 mm voxels at 400); --model-palette-vpm V (1..400, default 64) the density of the
    // palette pass. --model-objects FILE: one moving object per part of that glTF (any scene), placed on
    // the ground (see below); --model-anim NAME picks its clip (default: the first
    // clip, or the rest pose without clips; an unknown name is a usage error); --model-objects-still
    // fixes the pose at 25 % of the clip. The model objects follow the demo objects in the object slots;
    // with --scene models they stand in front of the row (the camera backs off to 3 m from them), otherwise
    // 3 m ahead of the camera. Dropped with a warning in the modes that run no objects (as --objects).
    bool models = false;
    // M13b --scene materials (app/materials_scene.hpp): eight objects of the specular materials on a checkered
    // ground, under the sun (default --sun 150,45; the scene kind is Box, the scene is not streamed).
    // --furnace (needs it): the white furnace variant: no ground, no lamp, every albedo 1, a uniform sky of
    // radiance 1, no sun, --bounces 8 unless given. --pt-reference then also checks the objects' centres
    // (smooth metal, glass, pane and dielectrics) against 1 and every object against the CPU reference.
    bool materials = false;
    bool furnace = false;
    std::vector<std::string> modelFiles;
    uint32_t modelVpm = 400;
    uint32_t modelPaletteVpm = 64;
    std::string modelObjects;
    std::string modelAnim;
    bool modelObjectsStill = false;
    // M13c density settings (docs/PLAN.md §6.5, "Density settings"). --detail N (0..4, default 0 = none): the
    // world detail floor. The descent stops at LOD cells of 2^N voxels whatever the distance (nothing finer is drawn) (LodView::minCell
    // = 1 << N, FrameUniforms::lodMinCell, StreamSettings::minCell); the LOD data is bound with it even when
    // --lod is off, and the streamed tiers coarser than the floor are allowed.
    uint32_t detail = 0;
    // --model-objects-scale K (1, 2, 4 or 8; needs --model-objects): the parts are voxelized at 1/K density and
    // drawn with object scale K (ModelSettings::objectScale). Default: --detail N given ? min(1 << N, 8) : 1.
    uint32_t modelObjectsScale = 1;
    // --object-scale K (1, 2, 4 or 8; needs --objects N): the demo objects are drawn with object scale K
    // (RigidTransform::scale, so each shape voxel is K world voxels across). Their orbits scale with them.
    // Not with --physics (rigid bodies are at scale 1): a usage error.
    uint32_t objectScale = 1;
    // Set by parseOptions when a --verify or check mode is on (--backend hw is then required: it
    // skips, exit code 77, when hardware ray tracing is unavailable).
    bool checkRun = false;
    // M14a benchmark suite (src/app/benchmark.hpp; docs/PLAN.md §8): --benchmark NAME|all runs fixed scenes
    // along fixed camera paths with the full frame and writes a JSON result. A scenario sets the scene
    // options itself (the other scene options are ignored); --render-size, --backend, --validation and the
    // rendering settings (--bounces, --denoise, --lod ...) are the user's.
    std::string benchmark;           // "" = off; a scenario name or "all"
    std::string benchOut;            // --bench-out PATH (default bench-<name>.json)
    uint32_t benchFrames = 300;      // --bench-frames N: measured frames per camera path (1..100000)
    uint32_t benchWarmup = 16;       // --bench-warmup N: frames before the path starts (0..10000)
    bool benchSmall = false;         // --bench-small: small scenes and render size (smoke runs)
    uint32_t benchTerrainSize = 16384; // --bench-terrain-size N (1024..65536, multiple of 64): terrain_large's scene size
    std::string benchContent;        // --bench-content DIR: the Procibattle test models (default: the source tree)
    // Option values may not start with "--" (a missing value is reported, not swallowed).
    // --render-size is capped at 67108864 pixels (8192x8192).
};

// Parses: --width N --height N --frames N --validation --no-validation --no-vsync --help,
// plus the M3 options documented in AppOptions.
// On --help prints usage and exits(0); on bad input prints usage and exits(2).
AppOptions parseOptions(int argc, char** argv);

// Runs the app. Escape or closing the window quits. Returns the process exit code:
// 0 on success; 1 if --verify or --pt-reference failed, if --screenshot could not be written, if validation was requested but is not active (layer or debug_utils
// missing), or if any validation error was reported during the run, including during
// teardown (counts are read after the Window/Context/Swapchain are destroyed). Returns 77 (skip)
// when a check run asked for --backend hw (or --backend-check) and hardware ray tracing is
// unavailable; nothing is rendered then. A skip still fails (1) when validation was requested and
// is not active, or reported errors, or a run failed; only a clean skip returns 77.
int runApp(const AppOptions& options);

} // namespace tv
