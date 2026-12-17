#include "core/log.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace tv {
namespace {

std::mutex& logMutex() {
    static std::mutex mutex;
    return mutex;
}

// Formats into a std::string, allocating only when the message does not fit a stack buffer.
std::string formatMessage(const char* fmt, va_list args) {
    char buffer[512];
    va_list copy;
    va_copy(copy, args);
    const int needed = std::vsnprintf(buffer, sizeof buffer, fmt, copy);
    va_end(copy);
    if (needed < 0)
        return std::string("<log format error>");
    const auto length = static_cast<std::size_t>(needed);
    if (length < sizeof buffer)
        return std::string(buffer, length);

    std::string message;
    message.resize(length + 1); // vsnprintf writes the terminating NUL into the extra byte
    std::vsnprintf(message.data(), message.size(), fmt, args);
    message.resize(length);
    return message;
}

// Writes one complete line under the lock so lines from different threads never interleave.
void writeLine(std::FILE* stream, const std::string& line) {
    std::lock_guard<std::mutex> lock(logMutex());
    static_cast<void>(std::fwrite(line.data(), 1, line.size(), stream));
    std::fflush(stream);
}

const char* levelPrefix(LogLevel level) {
    switch (level) {
    case LogLevel::Debug:
        return "[debug] ";
    case LogLevel::Info:
        return "[info] ";
    case LogLevel::Warn:
        return "[warn] ";
    case LogLevel::Error:
        return "[error] ";
    }
    return "[info] ";
}

// Strips the directory part of a path, treating both '/' and '\\' as separators.
const char* baseName(const char* path) {
    if (!path)
        return "<unknown>";
    const char* base = path;
    for (const char* p = path; *p != '\0'; ++p) {
        if (*p == '/' || *p == '\\')
            base = p + 1;
    }
    return base;
}

// Writes "[fatal] <basename>:<line>: <body>\n" to stderr and aborts. Never returns.
[[noreturn]] void failWithText(const char* file, int line, const std::string& body) {
    std::string text = "[fatal] ";
    text += baseName(file);
    text += ':';
    text += std::to_string(line);
    text += ": ";
    text += body;
    text += '\n';

    writeLine(stderr, text);
    std::fflush(stderr);
    std::abort();
}

} // namespace

void logMessage(LogLevel level, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const std::string message = formatMessage(fmt, args);
    va_end(args);

    std::string line;
    line.reserve(message.size() + 16);
    line += levelPrefix(level);
    line += message;
    line += '\n';

    const bool toStderr = level == LogLevel::Warn || level == LogLevel::Error;
    writeLine(toStderr ? stderr : stdout, line);
}

void fatal(const char* file, int line, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const std::string message = formatMessage(fmt, args);
    va_end(args);
    failWithText(file, line, message);
}

void fatalAssert(const char* file, int line, const char* cond) {
    std::string body = "assertion failed: ";
    body += cond ? cond : "<null>";
    failWithText(file, line, body);
}

void fatalAssert(const char* file, int line, const char* cond, const char* fmt, ...) {
    va_list args;
    va_start(args, fmt);
    const std::string message = formatMessage(fmt, args);
    va_end(args);

    std::string body = "assertion failed: ";
    body += cond ? cond : "<null>";
    body += " -- ";
    body += message;
    failWithText(file, line, body);
}

} // namespace tv
