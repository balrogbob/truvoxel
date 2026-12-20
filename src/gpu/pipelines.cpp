#include "gpu/pipelines.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/log.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/resources.hpp"
#include "gpu/shader.hpp"
#include "gpu/vk.hpp"

#if defined(_WIN32)
#include <windows.h>
#endif

#ifndef TV_SHADER_HOT_RELOAD
#define TV_SHADER_HOT_RELOAD 0
#endif

namespace tv {

using MtimeMap = std::map<std::string, std::filesystem::file_time_type>;

struct PipelineManager::Entry {
    bool compute = false;
    ComputePipelineDesc computeDesc;
    GraphicsPipelineDesc graphicsDesc;
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::string debugName;
};

struct PipelineManager::WatchState {
    std::chrono::steady_clock::time_point lastPoll{};
    MtimeMap mtimes;
};

namespace {

constexpr uint32_t kSpirvMagic = 0x07230203u;
constexpr uintmax_t kMaxShaderBytes = uintmax_t{64} * 1024 * 1024;

// True when <shaderDirectory()>/<name>.spv is a regular file that loadShaderModule() will
// accept, so that the non-fatal build paths never reach its fatal checks.
bool shaderFileUsable(std::string_view name)
{
    const std::filesystem::path path = shaderDirectory() / (std::string(name) + ".spv");
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec) || ec)
        return false;
    const uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec || size == 0 || size % 4 != 0 || size > kMaxShaderBytes)
        return false;
    std::ifstream file(path, std::ios::binary);
    uint32_t magic = 0;
    if (!file.read(reinterpret_cast<char*>(&magic), sizeof magic))
        return false;
    return magic == kSpirvMagic;
}

// Shader name -> SPIR-V file to build from instead of <shaderDirectory()>/<name>.spv. Used by
// hot reload to build from the freshly compiled temporaries before anything is installed.
using StagedShaders = std::map<std::string, std::filesystem::path>;

#if TV_SHADER_HOT_RELOAD
// Creates a module from the SPIR-V file at `path`. Returns VK_NULL_HANDLE on any problem
// (missing, empty, too large, not a multiple of 4 bytes, bad magic, or rejected by the driver).
VkShaderModule loadModuleFromFile(VkDevice device, const std::filesystem::path& path)
{
    std::error_code ec;
    const uintmax_t fileSize = std::filesystem::file_size(path, ec);
    if (ec || fileSize == 0 || fileSize % 4 != 0 || fileSize > kMaxShaderBytes)
        return VK_NULL_HANDLE;
    std::ifstream file(path, std::ios::binary);
    if (!file)
        return VK_NULL_HANDLE;
    std::vector<uint32_t> code(static_cast<size_t>(fileSize) / sizeof(uint32_t));
    if (!file.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(fileSize)))
        return VK_NULL_HANDLE;
    if (code.front() != kSpirvMagic)
        return VK_NULL_HANDLE;

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = static_cast<size_t>(fileSize);
    info.pCode = code.data();
    VkShaderModule module = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device, &info, nullptr, &module) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    return module;
}
#endif

// Module for a shader name: from the staged file when one is given for it, otherwise from the
// installed <name>.spv (checked first, so loadShaderModule's fatal paths are never reached).
// Returns VK_NULL_HANDLE on any problem.
VkShaderModule makeModule(VkDevice device, const std::string& name,
                          [[maybe_unused]] const StagedShaders* staged)
{
#if TV_SHADER_HOT_RELOAD
    if (staged != nullptr) {
        const auto it = staged->find(name);
        if (it != staged->end())
            return loadModuleFromFile(device, it->second);
    }
#endif
    if (!shaderFileUsable(name))
        return VK_NULL_HANDLE;
    return loadShaderModule(device, name);
}

// True when the pipeline is built from the "nospec" module (ComputePipelineDesc::specVariants and
// no specular material in the scene).
bool usesNoSpecModule(const ComputePipelineDesc& desc)
{
    return desc.specVariants && (desc.specFlags & kSpecSpecular) == 0u;
}

// Name (without ".spv") of the module file of a compute pipeline: "<stem>.comp" for the plain
// shader, "<stem>_<variant>.comp" for a variant (ComputePipelineDesc::variant), with "_nospec"
// appended to the variant when usesNoSpecModule ("<stem>_hw_nospec.comp", "<stem>_nospec.comp").
std::string computeModuleName(const ComputePipelineDesc& desc)
{
    std::string variant = desc.variant;
    if (usesNoSpecModule(desc))
        variant += variant.empty() ? "nospec" : "_nospec";
    if (variant.empty())
        return desc.shader;
    const size_t dot = desc.shader.rfind('.');
    if (dot == std::string::npos)
        return desc.shader + "_" + variant;
    return desc.shader.substr(0, dot) + "_" + variant + desc.shader.substr(dot);
}

// Returns VK_NULL_HANDLE (after logging) on failure. `staged` is null outside hot reload.
VkPipeline buildCompute(const Context& context, const BindlessHeap& heap,
                        const ComputePipelineDesc& desc, const char* debugName,
                        const StagedShaders* staged)
{
    const VkDevice device = context.device();
    const VkShaderModule module = makeModule(device, computeModuleName(desc), staged);
    if (module == VK_NULL_HANDLE) {
        TV_LOG_ERROR("pipeline '%s': shader '%s.spv' is missing or invalid", debugName,
                     computeModuleName(desc).c_str());
        return VK_NULL_HANDLE;
    }

    VkComputePipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.module = module;
    info.stage.pName = "main";
    info.layout = heap.pipelineLayout();
    const VkBool32 specValues[2] = {(desc.specFlags & kSpecSpecular) != 0u ? VK_TRUE : VK_FALSE,
                                    (desc.specFlags & kSpecGlass) != 0u ? VK_TRUE : VK_FALSE};
    const VkSpecializationMapEntry specEntries[2] = {{0, 0, sizeof(VkBool32)},
                                                     {1, sizeof(VkBool32), sizeof(VkBool32)}};
    VkSpecializationInfo specInfo{};
    specInfo.mapEntryCount = 2;
    specInfo.pMapEntries = specEntries;
    specInfo.dataSize = sizeof specValues;
    specInfo.pData = specValues;
    info.stage.pSpecializationInfo = &specInfo;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result =
        vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    vkDestroyShaderModule(device, module, nullptr);

    if (result != VK_SUCCESS) {
        TV_LOG_ERROR("pipeline '%s': vkCreateComputePipelines failed: %s", debugName,
                     vkResultString(result));
        return VK_NULL_HANDLE;
    }
    context.setDebugName(VK_OBJECT_TYPE_PIPELINE, pipeline, debugName);
    return pipeline;
}

// Returns VK_NULL_HANDLE (after logging) on failure.
VkPipeline buildGraphics(const Context& context, const BindlessHeap& heap,
                         const GraphicsPipelineDesc& desc, const char* debugName,
                         const StagedShaders* staged)
{
    TV_ASSERT(desc.depthFormat != VK_FORMAT_S8_UINT,
              "pipeline '%s': VK_FORMAT_S8_UINT is not a valid depthFormat (use a combined format)",
              debugName);
    const VkDevice device = context.device();
    const VkShaderModule vertModule = makeModule(device, desc.vertexShader, staged);
    const VkShaderModule fragModule = makeModule(device, desc.fragmentShader, staged);
    if (vertModule == VK_NULL_HANDLE || fragModule == VK_NULL_HANDLE) {
        TV_LOG_ERROR("pipeline '%s': shader '%s' or '%s' is missing or invalid", debugName,
                     desc.vertexShader.c_str(), desc.fragmentShader.c_str());
        if (vertModule != VK_NULL_HANDLE)
            vkDestroyShaderModule(device, vertModule, nullptr);
        if (fragModule != VK_NULL_HANDLE)
            vkDestroyShaderModule(device, fragModule, nullptr);
        return VK_NULL_HANDLE;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertModule;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragModule;
    stages[1].pName = "main";

    // No vertex input: shaders generate their vertices (e.g. from gl_VertexIndex).
    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = desc.topology;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    // Viewport and scissor are dynamic; only their counts are fixed.
    VkPipelineViewportStateCreateInfo viewport{};
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1;
    viewport.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.depthClampEnable = VK_FALSE;
    raster.rasterizerDiscardEnable = VK_FALSE;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = desc.cullMode;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthBiasEnable = VK_FALSE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    // Reverse-Z: depth 1.0 is near, 0.0 is far, so a fragment passes when its depth is
    // greater than or equal to the stored value. Depth test and write are only enabled when
    // the pipeline has a depth attachment.
    const bool hasDepth = desc.depthFormat != VK_FORMAT_UNDEFINED;
    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = hasDepth ? VK_TRUE : VK_FALSE;
    depthStencil.depthWriteEnable = hasDepth ? VK_TRUE : VK_FALSE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    const auto attachmentCount = static_cast<uint32_t>(desc.colorFormats.size());
    std::vector<VkPipelineColorBlendAttachmentState> blendAttachments(attachmentCount);
    for (VkPipelineColorBlendAttachmentState& attachment : blendAttachments) {
        attachment = {};
        attachment.blendEnable = desc.alphaBlend ? VK_TRUE : VK_FALSE;
        attachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        attachment.colorBlendOp = VK_BLEND_OP_ADD;
        attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        attachment.alphaBlendOp = VK_BLEND_OP_ADD;
        attachment.colorWriteMask = static_cast<VkColorComponentFlags>(
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
            VK_COLOR_COMPONENT_A_BIT);
    }
    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.logicOpEnable = VK_FALSE;
    blend.attachmentCount = attachmentCount;
    blend.pAttachments = blendAttachments.empty() ? nullptr : blendAttachments.data();

    const VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamicStates;

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = attachmentCount;
    rendering.pColorAttachmentFormats = desc.colorFormats.empty() ? nullptr : desc.colorFormats.data();
    rendering.depthAttachmentFormat = desc.depthFormat;
    // A combined depth-stencil format carries the stencil attachment too.
    const bool combinedDepthStencil = desc.depthFormat == VK_FORMAT_D16_UNORM_S8_UINT ||
                                      desc.depthFormat == VK_FORMAT_D24_UNORM_S8_UINT ||
                                      desc.depthFormat == VK_FORMAT_D32_SFLOAT_S8_UINT;
    rendering.stencilAttachmentFormat = combinedDepthStencil ? desc.depthFormat : VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &inputAssembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthStencil;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = heap.pipelineLayout();
    info.renderPass = VK_NULL_HANDLE; // dynamic rendering
    info.subpass = 0;

    VkPipeline pipeline = VK_NULL_HANDLE;
    const VkResult result =
        vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
    vkDestroyShaderModule(device, vertModule, nullptr);
    vkDestroyShaderModule(device, fragModule, nullptr);

    if (result != VK_SUCCESS) {
        TV_LOG_ERROR("pipeline '%s': vkCreateGraphicsPipelines failed: %s", debugName,
                     vkResultString(result));
        return VK_NULL_HANDLE;
    }
    context.setDebugName(VK_OBJECT_TYPE_PIPELINE, pipeline, debugName);
    return pipeline;
}

// Defers destruction of a replaced pipeline until the frame that may still use it is done.
void retirePipeline(VkDevice device, VkPipeline pipeline, DeletionQueue& deletions,
                    uint64_t currentFrame)
{
    if (pipeline == VK_NULL_HANDLE)
        return;
    deletions.push(currentFrame,
                   [device, pipeline]() { vkDestroyPipeline(device, pipeline, nullptr); });
}

#if TV_SHADER_HOT_RELOAD

constexpr std::chrono::milliseconds kPollInterval{250};

bool isShaderSourceExtension(const std::string& ext)
{
    return ext == ".vert" || ext == ".frag" || ext == ".comp" || ext == ".glsl";
}

// Records the mtime of every shader source under dir (recursively). Returns false when the
// tree cannot be fully enumerated (for example, the directory does not exist).
bool scanSources(const std::filesystem::path& dir, MtimeMap& out)
{
    out.clear();
    std::error_code ec;
    std::filesystem::recursive_directory_iterator it(
        dir, std::filesystem::directory_options::skip_permission_denied, ec);
    if (ec)
        return false;
    const std::filesystem::recursive_directory_iterator end;
    while (it != end) {
        const std::filesystem::path path = it->path();
        if (isShaderSourceExtension(path.extension().string())) {
            std::error_code fileEc;
            if (it->is_regular_file(fileEc) && !fileEc) {
                const auto mtime = std::filesystem::last_write_time(path, fileEc);
                if (!fileEc)
                    out.emplace(path.string(), mtime);
            }
        }
        it.increment(ec);
        if (ec)
            return false;
    }
    return true;
}

std::string quoteArg(const std::string& arg)
{
#if defined(_WIN32)
    return "\"" + arg + "\"";
#else
    std::string out = "\"";
    for (const char c : arg) {
        if (c == '"' || c == '\\' || c == '$' || c == '`')
            out += '\\';
        out += c;
    }
    out += '"';
    return out;
#endif
}

// Runs a shell command, appending its stdout to `output`. True when it exited with status 0.
bool runCapturing(const std::string& command, std::string& output)
{
#if defined(_WIN32)
    // cmd.exe strips one pair of outer quotes; wrap the whole command to keep quoted paths.
    const std::string shellCommand = "\"" + command + "\"";
    FILE* pipe = _popen(shellCommand.c_str(), "r");
#else
    FILE* pipe = popen(command.c_str(), "r");
#endif
    if (pipe == nullptr) {
        output += "popen failed";
        return false;
    }
    char buffer[4096];
    size_t count = 0;
    while ((count = std::fread(buffer, 1, sizeof buffer, pipe)) > 0)
        output.append(buffer, count);
#if defined(_WIN32)
    const int status = _pclose(pipe);
#else
    const int status = pclose(pipe);
#endif
    return status == 0;
}

struct ShaderJob {
    std::string name;             // e.g. "fullscreen.vert" or the variant file "primary_hw.comp"
    std::filesystem::path source; // <srcdir>/<name>, or <srcdir>/<stem>.comp for a variant
    std::filesystem::path spv;    // <shaderDirectory()>/<name>.spv (installed target)
    std::filesystem::path tmp;    // <spv>.tmp (compiler output)
    bool hwRt = false;            // compile with -DTV_HW_RT=1 (the "hw" variant)
    bool noSpec = false;          // compile with -DTV_NO_SPEC=1 (the "nospec" variant)
};

// Adds the variant job of a compute pipeline (once per file name) so that hot reload rebuilds
// "<stem>_<variant>.comp.spv" from the base source with the variant's defines.
void addVariantJob(std::vector<ShaderJob>& jobs, const std::filesystem::path& sourceDir,
                   const ComputePipelineDesc& desc)
{
    if (desc.variant.empty() && !usesNoSpecModule(desc))
        return;
    const std::string name = computeModuleName(desc);
    for (const ShaderJob& job : jobs) {
        if (job.name == name)
            return;
    }
    ShaderJob job;
    job.name = name;
    job.source = sourceDir / desc.shader;
    job.spv = shaderDirectory() / (name + ".spv");
    job.tmp = std::filesystem::path(job.spv.string() + ".tmp");
    job.hwRt = desc.variant == "hw";
    job.noSpec = usesNoSpecModule(desc);
    jobs.push_back(std::move(job));
}

// Top-level .vert/.frag/.comp sources (subdirectories are includes) that already have a .spv.
std::vector<ShaderJob> collectShaderJobs(const std::filesystem::path& sourceDir)
{
    std::vector<ShaderJob> jobs;
    std::error_code ec;
    std::filesystem::directory_iterator it(sourceDir, ec);
    if (ec)
        return jobs;
    const std::filesystem::directory_iterator end;
    while (it != end) {
        const std::filesystem::path source = it->path();
        const std::string ext = source.extension().string();
        std::error_code fileEc;
        const bool isSource = ext == ".vert" || ext == ".frag" || ext == ".comp";
        if (isSource && it->is_regular_file(fileEc) && !fileEc) {
            ShaderJob job;
            job.name = source.filename().string();
            job.source = source;
            job.spv = shaderDirectory() / (job.name + ".spv");
            job.tmp = std::filesystem::path(job.spv.string() + ".tmp");
            std::error_code spvEc;
            if (std::filesystem::is_regular_file(job.spv, spvEc) && !spvEc)
                jobs.push_back(std::move(job));
        }
        it.increment(ec);
        if (ec)
            break;
    }
    return jobs;
}

bool compileShader(const std::string& glslang, const std::string& sourceDir, const ShaderJob& job,
                   std::string& output)
{
    const std::string defines =
        std::string(job.hwRt ? " -DTV_HW_RT=1" : "") + (job.noSpec ? " -DTV_NO_SPEC=1" : "");
    const std::string command = quoteArg(glslang) + " -V --target-env vulkan1.3 -I" +
                                quoteArg(sourceDir) + defines + " -o " + quoteArg(job.tmp.string()) + " " +
                                quoteArg(job.source.string()) + " 2>&1";
    return runCapturing(command, output);
}

void discardTemporaries(const std::vector<ShaderJob>& jobs)
{
    for (const ShaderJob& job : jobs) {
        std::error_code ec;
        std::filesystem::remove(job.tmp, ec);
    }
}

// Moves the compiled temporary over the installed .spv. Returns false (after logging) on error.
bool installShader(const ShaderJob& job)
{
    std::error_code ec;
#if defined(_WIN32)
    // Replaces an existing file in one call (std::filesystem::rename does not on Windows).
    if (MoveFileExW(job.tmp.c_str(), job.spv.c_str(), MOVEFILE_REPLACE_EXISTING) == 0)
        ec = std::error_code(static_cast<int>(GetLastError()), std::system_category());
#else
    // POSIX rename replaces the destination atomically.
    std::filesystem::rename(job.tmp, job.spv, ec);
#endif
    if (ec) {
        TV_LOG_ERROR("shader hot reload: cannot install '%s': %s", job.spv.string().c_str(),
                     ec.message().c_str());
        discardTemporaries({job});
        return false;
    }
    return true;
}

std::string joinNames(const std::vector<std::string>& names)
{
    std::string out;
    for (const std::string& name : names) {
        if (!out.empty())
            out += ", ";
        out += name;
    }
    return out;
}

std::string timeOfDay()
{
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    char buffer[16] = {};
    std::strftime(buffer, sizeof buffer, "%H:%M:%S", &local);
    return buffer;
}

#endif // TV_SHADER_HOT_RELOAD

} // namespace

PipelineManager::PipelineManager(const Context& context, const BindlessHeap& heap)
    : m_context(context), m_heap(heap)
{
#if TV_SHADER_HOT_RELOAD
    const std::filesystem::path sourceDir = TV_SHADER_SOURCE_DIR;
    auto watch = std::make_unique<WatchState>();
    watch->lastPoll = std::chrono::steady_clock::now();
    if (scanSources(sourceDir, watch->mtimes)) {
        m_watch = std::move(watch);
    } else {
        TV_LOG_WARN("shader hot reload disabled: cannot scan '%s'", sourceDir.string().c_str());
    }
#endif
}

PipelineManager::~PipelineManager()
{
    // The caller has waited for the device, so pipelines can be destroyed directly.
    for (const std::unique_ptr<Entry>& entry : m_entries) {
        if (entry && entry->pipeline != VK_NULL_HANDLE) {
            vkDestroyPipeline(m_context.device(), entry->pipeline, nullptr);
            entry->pipeline = VK_NULL_HANDLE;
        }
    }
}

PipelineHandle PipelineManager::createCompute(const ComputePipelineDesc& desc)
{
    TV_ASSERT(desc.variant.empty() || desc.variant == "hw", "unknown shader variant '%s' for '%s'",
              desc.variant.c_str(), desc.shader.c_str());
    auto entry = std::make_unique<Entry>();
    entry->compute = true;
    entry->computeDesc = desc;
    entry->debugName = desc.variant.empty() ? desc.shader : desc.shader + " [" + desc.variant + "]";
    entry->pipeline =
        buildCompute(m_context, m_heap, entry->computeDesc, entry->debugName.c_str(), nullptr);
    if (entry->pipeline == VK_NULL_HANDLE)
        TV_FATAL("failed to create compute pipeline '%s'", desc.shader.c_str());

    m_entries.push_back(std::move(entry));
    return static_cast<PipelineHandle>(m_entries.size() - 1);
}

PipelineHandle PipelineManager::createGraphics(const GraphicsPipelineDesc& desc)
{
    auto entry = std::make_unique<Entry>();
    entry->compute = false;
    entry->graphicsDesc = desc;
    entry->debugName = desc.vertexShader + " + " + desc.fragmentShader;
    entry->pipeline =
        buildGraphics(m_context, m_heap, entry->graphicsDesc, entry->debugName.c_str(), nullptr);
    if (entry->pipeline == VK_NULL_HANDLE)
        TV_FATAL("failed to create graphics pipeline '%s'", entry->debugName.c_str());

    m_entries.push_back(std::move(entry));
    return static_cast<PipelineHandle>(m_entries.size() - 1);
}

VkPipeline PipelineManager::get(PipelineHandle handle) const
{
    TV_ASSERT(handle < m_entries.size(), "handle=%u count=%zu", handle, m_entries.size());
    return m_entries[handle]->pipeline;
}

void PipelineManager::setComputeSpecFlags(PipelineHandle handle, uint32_t specFlags,
                                          DeletionQueue& deletions, uint64_t currentFrame)
{
    TV_ASSERT(handle < m_entries.size(), "handle=%u count=%zu", handle, m_entries.size());
    Entry& entry = *m_entries[handle];
    TV_ASSERT(entry.compute, "setComputeSpecFlags on graphics pipeline '%s'", entry.debugName.c_str());
    if (entry.computeDesc.specFlags == specFlags)
        return;
    ComputePipelineDesc next = entry.computeDesc;
    next.specFlags = specFlags;
    const VkPipeline fresh = buildCompute(m_context, m_heap, next, entry.debugName.c_str(), nullptr);
    if (fresh == VK_NULL_HANDLE) {
        TV_LOG_ERROR("setComputeSpecFlags: keeping previous pipeline '%s'", entry.debugName.c_str());
        return;
    }
    entry.computeDesc = std::move(next);
    retirePipeline(m_context.device(), entry.pipeline, deletions, currentFrame);
    entry.pipeline = fresh;
}

void PipelineManager::setColorFormats(PipelineHandle handle, const std::vector<VkFormat>& formats,
                                      DeletionQueue& deletions, uint64_t currentFrame)
{
    TV_ASSERT(handle < m_entries.size(), "handle=%u count=%zu", handle, m_entries.size());
    Entry& entry = *m_entries[handle];
    TV_ASSERT(!entry.compute, "setColorFormats on compute pipeline '%s'",
              entry.debugName.c_str());

    GraphicsPipelineDesc next = entry.graphicsDesc;
    next.colorFormats = formats;
    const VkPipeline fresh = buildGraphics(m_context, m_heap, next, entry.debugName.c_str(), nullptr);
    if (fresh == VK_NULL_HANDLE) {
        TV_LOG_ERROR("setColorFormats: keeping previous pipeline '%s'", entry.debugName.c_str());
        return;
    }
    entry.graphicsDesc = std::move(next);
    retirePipeline(m_context.device(), entry.pipeline, deletions, currentFrame);
    entry.pipeline = fresh;
}

bool PipelineManager::hotReloadEnabled() const
{
    return m_watch != nullptr;
}

uint32_t PipelineManager::pollHotReload([[maybe_unused]] DeletionQueue& deletions,
                                        [[maybe_unused]] uint64_t currentFrame)
{
#if TV_SHADER_HOT_RELOAD
    if (!m_watch)
        return 0;
    const auto now = std::chrono::steady_clock::now();
    if (now - m_watch->lastPoll < kPollInterval)
        return 0;
    m_watch->lastPoll = now;

    const std::filesystem::path sourceDir = TV_SHADER_SOURCE_DIR;
    MtimeMap current;
    if (!scanSources(sourceDir, current))
        return 0;
    if (current == m_watch->mtimes)
        return 0;
    // Store the new times before compiling: a broken state is not retried every poll, and
    // the next save changes the mtime again.
    m_watch->mtimes = std::move(current);

    const std::string glslang = TV_GLSLANG_EXECUTABLE;
    const std::string sourceDirString = sourceDir.string();
    std::vector<ShaderJob> jobs = collectShaderJobs(sourceDir);
    for (const std::unique_ptr<Entry>& entry : m_entries) {
        if (entry->compute)
            addVariantJob(jobs, sourceDir, entry->computeDesc);
    }

    // Compile every shader to a temporary. Any compile failure keeps everything as it is.
    std::vector<std::string> compileFailed;
    for (const ShaderJob& job : jobs) {
        std::string output;
        if (!compileShader(glslang, sourceDirString, job, output)) {
            compileFailed.push_back(job.name);
            TV_LOG_ERROR("shader '%s' failed to compile:\n%s", job.name.c_str(), output.c_str());
        }
    }
    if (!compileFailed.empty()) {
        discardTemporaries(jobs);
        m_status = "shader compile failed: " + joinNames(compileFailed);
        TV_LOG_ERROR("shader hot reload: %s", m_status.c_str());
        return 0;
    }

    // Build every pipeline from the temporaries. Nothing is installed or swapped yet, so a
    // failure here leaves the files on disk and the live pipelines untouched.
    StagedShaders staged;
    for (const ShaderJob& job : jobs)
        staged.emplace(job.name, job.tmp);

    const VkDevice device = m_context.device();
    std::vector<VkPipeline> fresh;
    fresh.reserve(m_entries.size());
    std::string buildFailed;
    for (const std::unique_ptr<Entry>& entry : m_entries) {
        const VkPipeline pipeline =
            entry->compute
                ? buildCompute(m_context, m_heap, entry->computeDesc, entry->debugName.c_str(), &staged)
                : buildGraphics(m_context, m_heap, entry->graphicsDesc, entry->debugName.c_str(), &staged);
        if (pipeline == VK_NULL_HANDLE) {
            buildFailed = entry->debugName;
            break;
        }
        fresh.push_back(pipeline);
    }
    if (!buildFailed.empty()) {
        for (const VkPipeline pipeline : fresh)
            vkDestroyPipeline(device, pipeline, nullptr); // never bound, so safe to destroy now
        discardTemporaries(jobs);
        m_status = "pipeline rebuild failed: " + buildFailed + " (kept previous shaders and pipelines)";
        TV_LOG_ERROR("shader hot reload: %s", m_status.c_str());
        return 0;
    }

    // Every pipeline built: install the compiled files, then swap the pipelines in. A failed
    // install is reported, but the pipelines built from the temporaries are still used.
    std::vector<std::string> installFailed;
    for (const ShaderJob& job : jobs) {
        if (!installShader(job))
            installFailed.push_back(job.name);
    }
    for (size_t i = 0; i < fresh.size(); ++i) {
        retirePipeline(device, m_entries[i]->pipeline, deletions, currentFrame);
        m_entries[i]->pipeline = fresh[i];
    }
    const auto rebuilt = static_cast<uint32_t>(fresh.size());

    std::string status = "reloaded " + std::to_string(rebuilt) + " pipelines";
    if (!installFailed.empty())
        status += ", install failed: " + joinNames(installFailed);
    status += " at " + timeOfDay();
    m_status = std::move(status);
    if (installFailed.empty())
        TV_LOG_INFO("shader hot reload: %s", m_status.c_str());
    else
        TV_LOG_WARN("shader hot reload: %s", m_status.c_str());
    return rebuilt;
#else
    return 0;
#endif
}

} // namespace tv
