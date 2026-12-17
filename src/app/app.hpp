#pragma once
#include <cstdint>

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
};

// Parses: --width N --height N --frames N --validation --no-validation --no-vsync --help.
// On --help prints usage and exits(0); on bad input prints usage and exits(2).
AppOptions parseOptions(int argc, char** argv);

// Runs the app. Escape or closing the window quits. Returns the process exit code:
// 0 on success; 1 if validation was requested but is not active (layer or debug_utils
// missing), or if any validation error was reported during the run, including during
// teardown (counts are read after the Window/Context/Swapchain are destroyed).
int runApp(const AppOptions& options);

} // namespace tv
