#pragma once
#include <filesystem>

namespace tv {

// Directory containing the running executable (Linux: /proc/self/exe, Windows: GetModuleFileNameW).
std::filesystem::path executableDirectory();

} // namespace tv
