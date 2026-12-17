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
    uint32_t view = 0;           // DebugView (--view shaded|normal|depth|steps|material|voxel|face)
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
    // Option values may not start with "--" (a missing value is reported, not swallowed).
    // --render-size is capped at 67108864 pixels (8192x8192).
};

// Parses: --width N --height N --frames N --validation --no-validation --no-vsync --help,
// plus the M3 options documented in AppOptions.
// On --help prints usage and exits(0); on bad input prints usage and exits(2).
AppOptions parseOptions(int argc, char** argv);

// Runs the app. Escape or closing the window quits. Returns the process exit code:
// 0 on success; 1 if --verify failed, if --screenshot could not be written, if validation was requested but is not active (layer or debug_utils
// missing), or if any validation error was reported during the run, including during
// teardown (counts are read after the Window/Context/Swapchain are destroyed).
int runApp(const AppOptions& options);

} // namespace tv
