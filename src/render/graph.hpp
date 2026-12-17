#pragma once
// Render graph v1. Rebuilt every frame: reset(), declare resources and passes, execute().
// Passes run in declaration order (no reordering or culling in v1). The graph emits one
// vkCmdPipelineBarrier2 before each pass covering every transition that pass needs
// (layout changes and memory dependencies from each resource's previous use), wraps each
// pass in a GpuProfiler scope named after the pass, and after the last pass transitions
// imported resources to their declared final access.
//
// Transient images are created by the graph, cached across frames keyed by name, and
// recreated (old one destroyed through the DeletionQueue) when their description or
// required usage changes. Their contents are undefined at their first use in a frame: the
// first barrier uses oldLayout UNDEFINED, srcStage = the stage of the image's last use in
// any earlier frame (NONE if never used), srcAccess 0 — this orders the write after the
// previous frame's reads on the same queue. Transient images get bindless indices
// automatically: a storage index if any pass uses them with ComputeRead/ComputeWrite, a
// sampled index if any pass samples them. Indices are freed with the image.
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "gpu/vk.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class BindlessHeap;
class GpuProfiler;
class DeletionQueue;

enum class Access : uint8_t {
    None,            // undefined contents / no prior use (valid only as an import's initial access)
    ComputeRead,     // storage image or storage buffer, read in compute
    ComputeWrite,    // storage image or storage buffer, written (or read-written) in compute
    ComputeSampled,  // sampled image read in compute
    FragmentSampled, // sampled image read in fragment shaders
    ColorAttachment, // color attachment written (load/store) in a graphics pass
    TransferSrc,
    TransferDst,
    Present,         // swapchain image handed to presentation (valid only as an import's final access)
};

// For reference, the mapping the implementation uses:
//   ComputeRead     COMPUTE_SHADER / SHADER_STORAGE_READ                       / GENERAL
//   ComputeWrite    COMPUTE_SHADER / SHADER_STORAGE_READ|SHADER_STORAGE_WRITE / GENERAL
//   ComputeSampled  COMPUTE_SHADER / SHADER_SAMPLED_READ                      / SHADER_READ_ONLY_OPTIMAL
//   FragmentSampled FRAGMENT_SHADER / SHADER_SAMPLED_READ                     / SHADER_READ_ONLY_OPTIMAL
//   ColorAttachment COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_READ|WRITE     / COLOR_ATTACHMENT_OPTIMAL
//   TransferSrc     COPY|BLIT / TRANSFER_READ                                 / TRANSFER_SRC_OPTIMAL
//   TransferDst     COPY|BLIT|CLEAR / TRANSFER_WRITE                          / TRANSFER_DST_OPTIMAL
//   Present         NONE / 0                                                  / PRESENT_SRC_KHR
//   None            NONE / 0                                                  / UNDEFINED
// Buffers ignore layouts. A barrier is needed when either use writes, or when the image
// layout changes; read-after-read in the same layout needs none.

struct ImageHandle {
    uint32_t index = ~0u;
    bool valid() const { return index != ~0u; }
};
struct BufferHandle {
    uint32_t index = ~0u;
    bool valid() const { return index != ~0u; }
};

struct GraphImageDesc {
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    VkImageUsageFlags extraUsage = 0; // usage beyond what the declared accesses imply
};

class RenderGraph;

class PassBuilder {
public:
    void use(ImageHandle image, Access access);
    void use(BufferHandle buffer, Access access);

private:
    friend class RenderGraph;
    PassBuilder(RenderGraph& graph, uint32_t pass) : m_graph(graph), m_pass(pass) {}
    RenderGraph& m_graph;
    uint32_t m_pass;
};

class PassContext {
public:
    VkCommandBuffer cmd() const { return m_cmd; }
    VkImage image(ImageHandle h) const;
    VkImageView view(ImageHandle h) const;
    VkExtent2D extent(ImageHandle h) const;
    VkFormat format(ImageHandle h) const;
    uint32_t storageIndex(ImageHandle h) const; // BindlessHeap index; fatal if not a storage-used transient
    uint32_t sampledIndex(ImageHandle h) const; // BindlessHeap index; fatal if not a sampled transient
    VkBuffer buffer(BufferHandle h) const;
    VkDeviceAddress address(BufferHandle h) const;

private:
    friend class RenderGraph;
    PassContext(const RenderGraph& graph, VkCommandBuffer cmd) : m_graph(graph), m_cmd(cmd) {}
    const RenderGraph& m_graph;
    VkCommandBuffer m_cmd;
};

class RenderGraph {
public:
    RenderGraph(const Context& context, DeviceAllocator& allocator, BindlessHeap& heap,
                GpuProfiler& profiler, DeletionQueue& deletions);
    ~RenderGraph(); // destroys cached transient images immediately (caller waited for idle)
    RenderGraph(const RenderGraph&) = delete;
    RenderGraph& operator=(const RenderGraph&) = delete;

    // Starts a new frame's graph; frameNumber is used for deferred deletion.
    void reset(uint64_t frameNumber);

    // External image (e.g. swapchain). `initial` describes its state before the graph runs
    // (None = contents may be discarded); `final` the state required afterwards.
    ImageHandle importImage(const char* name, VkImage image, VkImageView view, VkFormat format,
                            VkExtent2D extent, Access initial, Access final);
    // Transient 2D image, single mip and layer, sized and formatted as desc.
    ImageHandle createImage(const char* name, const GraphImageDesc& desc);
    BufferHandle importBuffer(const char* name, VkBuffer buffer, VkDeviceSize size,
                              VkDeviceAddress address, Access initial, Access final);

    // setup runs immediately and declares the pass's resource uses; execute runs inside
    // RenderGraph::execute. A resource may be used once per pass.
    void addPass(const char* name, const std::function<void(PassBuilder&)>& setup,
                 std::function<void(PassContext&)> execute);

    // Creates/refreshes transient images, then records every pass into cmd.
    void execute(VkCommandBuffer cmd);

    // Number of image barriers emitted by the last execute() (for tests/overlay).
    uint32_t lastBarrierCount() const { return m_lastBarrierCount; }

private:
    friend class PassBuilder;
    friend class PassContext;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    uint32_t m_lastBarrierCount = 0;
};

} // namespace tv
