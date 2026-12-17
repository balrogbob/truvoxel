#pragma once
#include <cstdint>

namespace tv {

struct AppOptions {
    uint32_t width = 1280;
    uint32_t height = 720;
    uint32_t frames = 0;     // 0 = run until window closed; N = render N frames then exit
    bool validation = false; // default: true in debug builds (no NDEBUG), false in release
    bool vsync = true;
};

// Parses: --width N --height N --frames N --validation --no-validation --no-vsync --help.
// On --help prints usage and exits(0); on bad input prints usage and exits(2).
AppOptions parseOptions(int argc, char** argv);

// Runs the app. Returns process exit code: 0 on success; 1 if validation was enabled and
// any validation error was reported during the run.
int runApp(const AppOptions& options);

} // namespace tv
