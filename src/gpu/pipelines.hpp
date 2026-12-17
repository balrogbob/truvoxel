#pragma once
// Pipeline creation with stable handles and shader hot reload.
// Every pipeline uses BindlessHeap::pipelineLayout(). Shaders are loaded with
// loadShaderModule(name) from shaderDirectory() (<name>.spv, e.g. "present.frag").
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpu/vk.hpp"

namespace tv {

class Context;
class BindlessHeap;
class DeletionQueue;

struct ComputePipelineDesc {
    std::string shader; // e.g. "test_pattern.comp"
};

struct GraphicsPipelineDesc {
    std::string vertexShader;   // e.g. "fullscreen.vert"
    std::string fragmentShader; // e.g. "present.frag"
    std::vector<VkFormat> colorFormats;            // dynamic rendering formats
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;     // UNDEFINED = no depth
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkCullModeFlags cullMode = VK_CULL_MODE_NONE;   // front face counter-clockwise
    bool alphaBlend = false;                        // src-alpha / one-minus-src-alpha on all attachments
};

using PipelineHandle = uint32_t;
inline constexpr PipelineHandle kInvalidPipeline = ~0u;

// Hot reload (when built with TV_SHADER_HOT_RELOAD=1): pollHotReload() checks the shader
// source directory TV_SHADER_SOURCE_DIR (compile definition) at most every 250 ms. When the
// mtime of any .vert/.frag/.comp/.glsl file there (recursively) changes, it recompiles every
// shader source that has a .spv in shaderDirectory() with TV_GLSLANG_EXECUTABLE, using the
// same flags as the build (-V --target-env vulkan1.3 -I<source dir>), capturing the
// compiler output. If any compile fails it logs the output, keeps every current pipeline
// and stops. Otherwise it rebuilds every pipeline; a pipeline whose rebuild fails keeps its
// old VkPipeline. Replaced VkPipelines are destroyed through the DeletionQueue at
// `currentFrame`. Without TV_SHADER_HOT_RELOAD, pollHotReload() returns 0 and does nothing.
class PipelineManager {
public:
    PipelineManager(const Context& context, const BindlessHeap& heap);
    ~PipelineManager(); // destroys all pipelines (caller has waited for the device)
    PipelineManager(const PipelineManager&) = delete;
    PipelineManager& operator=(const PipelineManager&) = delete;

    // Fatal when the initial build fails.
    PipelineHandle createCompute(const ComputePipelineDesc& desc);
    PipelineHandle createGraphics(const GraphicsPipelineDesc& desc);

    VkPipeline get(PipelineHandle handle) const;

    // Rebuild a graphics pipeline for new attachment formats (e.g. after a swapchain format
    // change). The old pipeline goes to the DeletionQueue at currentFrame.
    void setColorFormats(PipelineHandle handle, const std::vector<VkFormat>& formats,
                         DeletionQueue& deletions, uint64_t currentFrame);

    // Returns the number of pipelines rebuilt (0 when nothing changed or a compile failed).
    uint32_t pollHotReload(DeletionQueue& deletions, uint64_t currentFrame);
    bool hotReloadEnabled() const;
    // Human-readable status of the last reload attempt ("" before any), for the overlay.
    const std::string& hotReloadStatus() const { return m_status; }

private:
    struct Entry;
    const Context& m_context;
    const BindlessHeap& m_heap;
    std::vector<std::unique_ptr<Entry>> m_entries;
    std::string m_status;
    // Hot reload bookkeeping (implementation-defined): last poll time, last seen mtimes.
    struct WatchState;
    std::unique_ptr<WatchState> m_watch;
};

} // namespace tv
