#include "core/paths.hpp"

#include <system_error>

#include "core/log.hpp"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <string>
#include <vector>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <cstdint>
#include <vector>
#endif

namespace tv {
namespace {

std::filesystem::path computeExecutablePath() {
#if defined(_WIN32)
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (length == 0)
            TV_FATAL("GetModuleFileNameW failed (error %lu)", static_cast<unsigned long>(GetLastError()));
        // Truncated results fill the buffer completely (no room for the terminator).
        if (static_cast<std::size_t>(length) < buffer.size())
            return std::filesystem::path(std::wstring(buffer.data(), static_cast<std::size_t>(length)));
        buffer.resize(buffer.size() * 2);
    }
#elif defined(__APPLE__)
    std::vector<char> buffer(1024);
    for (;;) {
        uint32_t size = static_cast<uint32_t>(buffer.size());
        if (_NSGetExecutablePath(buffer.data(), &size) == 0) {
            std::filesystem::path path(buffer.data());
            std::error_code ec;
            const std::filesystem::path canonical = std::filesystem::canonical(path, ec);
            return ec ? path : canonical;
        }
        // On failure, size holds the required length (including the terminator).
        buffer.resize(static_cast<std::size_t>(size) + 1);
    }
#else
    std::error_code ec;
    std::filesystem::path path = std::filesystem::read_symlink("/proc/self/exe", ec);
    if (ec)
        TV_FATAL("cannot read /proc/self/exe: %s", ec.message().c_str());
    return path;
#endif
}

} // namespace

std::filesystem::path executableDirectory() {
    static const std::filesystem::path directory = computeExecutablePath().parent_path();
    return directory;
}

} // namespace tv
