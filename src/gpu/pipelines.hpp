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
    // M11 shader variant: "" (the plain shader) or "hw" (hardware ray tracing). Variant v of
    // "<stem>.comp" is "<stem>_<v>.comp.spv", compiled from the same source "<stem>.comp" with
    // -DTV_HW_RT=1 (cmake/Shaders.cmake, HW_SOURCES; hot reload rebuilds it the same way).
    std::string variant;
    // Specialization constants 0 (TV_HAS_SPECULAR) and 1 (TV_HAS_GLASS) of shaders/common/
    // gpu_types.glsl, from these bits (kSpecSpecular, kSpecGlass). With a bit clear the compiler drops
    // the code behind it (a scene with only diffuse materials pays nothing for M13b). A shader that
    // declares no such constant ignores them.
    uint32_t specFlags = 0;
    // The shader has "nospec" module variants ("<stem>_nospec.comp.spv", and with variant "hw"
    // "<stem>_hw_nospec.comp.spv": the same source compiled with -DTV_NO_SPEC=1, which leaves the
    // specular and glass code out of the SPIR-V altogether; cmake NOSPEC_SOURCES). They are used
    // while kSpecSpecular is clear in specFlags. Compiling dead code out of the SPIR-V is needed:
    // with only the specialization constants the drivers (lavapipe: NIR inlining before dead code
    // removal) still pay for it at pipeline creation.
    bool specVariants = false;
};
inline constexpr uint32_t kSpecSpecular = 1u; // the material table has a non-diffuse-kind material
inline constexpr uint32_t kSpecGlass = 2u;    // the material table has a glass material

struct GraphicsPipelineDesc {
    std::string vertexShader;   // e.g. "fullscreen.vert"
    std::string fragmentShader; // e.g. "present.frag"
    std::vector<VkFormat> colorFormats;            // dynamic rendering formats
    // UNDEFINED = no depth. A combined depth-stencil format also sets the stencil attachment
    // format. Depth test/write use reverse-Z (GREATER_OR_EQUAL).
    VkFormat depthFormat = VK_FORMAT_UNDEFINED;
    VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkCullModeFlags cullMode = VK_CULL_MODE_NONE;   // front face counter-clockwise
    // Premultiplied-style alpha over on all attachments:
    // color = src.rgb*src.a + dst.rgb*(1-src.a), alpha = src.a + dst.a*(1-src.a).
    bool alphaBlend = false;
};

using PipelineHandle = uint32_t;
inline constexpr PipelineHandle kInvalidPipeline = ~0u;

// Hot reload (when built with TV_SHADER_HOT_RELOAD=1): pollHotReload() checks the shader
// source directory TV_SHADER_SOURCE_DIR (compile definition) at most every 250 ms. When the
// mtime of any .vert/.frag/.comp/.glsl file there (recursively) changes, it recompiles every
// shader source that has a .spv in shaderDirectory() with TV_GLSLANG_EXECUTABLE, using the
// same flags as the build (-V --target-env vulkan1.3 -I<source dir>), into temporary files.
// Every "hw" variant pipeline's "<stem>_hw.comp.spv" is recompiled too, from "<stem>.comp" with
// -DTV_HW_RT=1 (it is a job like any other: installed and swapped in atomically with the rest),
// capturing the compiler output. If any compile fails it logs the output, keeps every
// current pipeline and stops. Otherwise it builds every pipeline from the temporary SPIR-V;
// only if all of them build does it install the new .spv files (atomic replace: rename on
// POSIX, MoveFileExW(MOVEFILE_REPLACE_EXISTING) on Windows) and swap the pipelines in, so
// the files on disk always match a set of pipelines that built. Replaced VkPipelines are
// destroyed through the DeletionQueue at `currentFrame`. Compilation runs synchronously on
// the calling thread (a frame hitch while reloading is accepted for now). Without
// TV_SHADER_HOT_RELOAD (it is off in Release builds), pollHotReload() returns 0.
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

    // Rebuilds a compute pipeline with other specialization flags (ComputePipelineDesc::specFlags);
    // no-op when they are unchanged. The old pipeline goes to the DeletionQueue at currentFrame.
    // On a failed build the previous pipeline is kept (logged).
    void setComputeSpecFlags(PipelineHandle handle, uint32_t specFlags, DeletionQueue& deletions,
                             uint64_t currentFrame);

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
