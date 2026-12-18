#pragma once
#include <cstdint>
#include <string>

namespace tv {

#ifdef NDEBUG
inline constexpr bool kDefaultValidation = false;
#else
inline constexpr bool kDefaultValidation = true;
#endif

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
    uint32_t view = 7;           // DebugView (--view shaded|normal|depth|steps|material|voxel|face|path;
                                 // default path; keys 1-8 at runtime)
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
    // --pt-reference N (16..65536): render N path-traced samples per pixel (forces the path
    // view and --spp N; render size at least 8x8; with no camera input). The first
    // kPtWarmupFrames = 3 frames are rendered with the sun azimuth turned by 90 degrees, so the
    // switch to the real settings must reset the accumulation (tests reset detection and the
    // reset flag); --frames defaults to N + 3 + 2 and must be >= N + 3 + 1 if given. Then it
    // downloads the accumulation, render the CPU reference (render/
    // path_reference.hpp) with --pt-reference-spp M samples (16..65536, default N) and seed 0x5EED0001,
    // compare with comparePtImages (default options) and log the result; for the furnace
    // scene also compare the GPU image with the analytic constant sum_{d<=bounces} 0.5^d.
    // Any failure makes the exit code 1. Not combinable with --verify.
    uint32_t ptReference = 0;
    uint32_t ptReferenceSpp = 0;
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
// teardown (counts are read after the Window/Context/Swapchain are destroyed).
int runApp(const AppOptions& options);

} // namespace tv
