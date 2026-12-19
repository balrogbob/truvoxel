#include "gpu/shader.hpp"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <ios>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#include "core/log.hpp"
#include "core/paths.hpp"
#include "gpu/vk.hpp"

namespace tv {

namespace {
constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr std::streamoff kMaxShaderBytes = std::streamoff{64} * 1024 * 1024;
} // namespace

std::filesystem::path shaderDirectory()
{
    return executableDirectory() / "shaders";
}

VkShaderModule loadShaderModule(VkDevice device, std::string_view name)
{
    const std::filesystem::path path = shaderDirectory() / (std::string(name) + ".spv");
    const std::string pathString = path.string();

    std::error_code ec;
    const bool regular = std::filesystem::is_regular_file(path, ec);
    if (ec || !regular)
        TV_FATAL("shader '%s' not found or not a regular file", pathString.c_str());

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        TV_FATAL("cannot open shader '%s'", pathString.c_str());

    const std::streamoff size = file.tellg();
    if (size < 0)
        TV_FATAL("cannot determine size of shader '%s'", pathString.c_str());
    if (size > kMaxShaderBytes)
        TV_FATAL("shader '%s' is %lld bytes, above the 64 MiB limit", pathString.c_str(),
                 static_cast<long long>(size));
    if (size == 0 || size % 4 != 0)
        TV_FATAL("shader '%s' has invalid size %lld (must be non-zero and a multiple of 4)",
                 pathString.c_str(), static_cast<long long>(size));

    file.seekg(0, std::ios::beg);
    std::vector<uint32_t> code(static_cast<size_t>(size) / sizeof(uint32_t));
    file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(size));
    if (!file)
        TV_FATAL("failed to read shader '%s'", pathString.c_str());

    if (code.front() != kSpirvMagic)
        TV_FATAL("shader '%s' is not SPIR-V (bad magic)", pathString.c_str());

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size() * sizeof(uint32_t);
    info.pCode = code.data();

    VkShaderModule module = VK_NULL_HANDLE;
    TV_VK_CHECK(vkCreateShaderModule(device, &info, nullptr, &module));
    return module;
}

} // namespace tv
