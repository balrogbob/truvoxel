#pragma once
#include <filesystem>
#include <string_view>

#include "gpu/vk.hpp"

namespace tv {

// <executable dir>/shaders, where the build places compiled .spv files.
std::filesystem::path shaderDirectory();

// Loads <shaderDirectory()>/<name>.spv (e.g. name = "fullscreen.vert") and creates a module.
// Fatal if the file is missing, empty, or not a multiple of 4 bytes.
VkShaderModule loadShaderModule(VkDevice device, std::string_view name);

} // namespace tv
