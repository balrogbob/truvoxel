#pragma once
// Logging and assertions. No Vulkan dependency.
#include <cstdarg>

namespace tv {

enum class LogLevel { Debug, Info, Warn, Error };

// printf-style; thread-safe; writes "[level] message\n" to stderr (Warn/Error) or stdout.
void logMessage(LogLevel level, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

// Logs "[fatal] <file basename>:line: message" then aborts.
[[noreturn]] void fatal(const char* file, int line, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

// Assertion failure: logs "[fatal] <file>:<line>: assertion failed: <cond>" and, in the
// second overload, " -- <formatted message>"; then aborts. cond is printed with %s, so it
// may contain '%'.
[[noreturn]] void fatalAssert(const char* file, int line, const char* cond);
[[noreturn]] void fatalAssert(const char* file, int line, const char* cond, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 4, 5)))
#endif
    ;

} // namespace tv

#define TV_LOG_DEBUG(...) ::tv::logMessage(::tv::LogLevel::Debug, __VA_ARGS__)
#define TV_LOG_INFO(...) ::tv::logMessage(::tv::LogLevel::Info, __VA_ARGS__)
#define TV_LOG_WARN(...) ::tv::logMessage(::tv::LogLevel::Warn, __VA_ARGS__)
#define TV_LOG_ERROR(...) ::tv::logMessage(::tv::LogLevel::Error, __VA_ARGS__)
#define TV_FATAL(...) ::tv::fatal(__FILE__, __LINE__, __VA_ARGS__)

// Always-on assertion (also in release builds). Optional printf-style message:
// TV_ASSERT(x > 0) or TV_ASSERT(x > 0, "x=%d", x). Uses __VA_OPT__ (C++20; MSVC needs
// /Zc:preprocessor, which the build sets).
#define TV_ASSERT(cond, ...)                                                               \
    do {                                                                                   \
        if (!(cond)) ::tv::fatalAssert(__FILE__, __LINE__, #cond __VA_OPT__(, ) __VA_ARGS__); \
    } while (0)
