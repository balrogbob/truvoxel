#pragma once
// Render graph v1. Rebuilt every frame: reset(), declare resources and passes, execute().
// Passes run in declaration order (no reordering or culling in v1). The graph emits one
// vkCmdPipelineBarrier2 before each pass covering every transition that pass needs
// (layout changes and memory dependencies from each resource's previous use), wraps each
// pass in a GpuProfiler scope named after the pass, and after the last pass transitions
// imported resources to their declared final access.
//
// Barrier rule. Each resource tracks its state: the stages/accesses of the last write (or of
// the reads since it), the layout, and the "visible" stages/accesses (the dst scope of the
// last barrier plus reads merged since). A use needs a barrier when it writes, when the
// previous use wrote, when the layout changes, or when it is a read whose stage/access is
// not already covered by the visible scope (e.g. a fragment read after a barrier that only
// made a compute write visible to compute). Read-after-read that is covered merges its
// stages into the state so a later writer waits for every reader.
//
// Transient images are created by the graph, cached across frames keyed by name, and
// recreated (old one destroyed through the DeletionQueue) when their size/format changes
// or they need a usage bit they lack (the new image gets the union of old and new usage,
// so usage only grows). Their contents are undefined at their first use in a frame, which
// must therefore be a write (ComputeWrite, ColorAttachment or TransferDst; asserted): the
// first barrier uses oldLayout UNDEFINED, srcStage = the stages of the image's last use in
// any earlier frame (NONE if never used) and srcAccess = the access of that last use if it
// was a write (else 0), ordering this frame's write after the previous frame's reads and
// writes on the same queue. Transient images get bindless indices automatically: a storage
// index if any pass uses them with ComputeRead/ComputeWrite, a sampled index if any pass
// samples them. Indices are freed with the image.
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
    IndirectRead,    // buffer read as indirect dispatch arguments (DRAW_INDIRECT stage, INDIRECT_COMMAND_READ).
                     // Also allowed once more in the same pass next to ComputeRead or ComputeWrite on the
                     // same buffer: the pass's barrier then covers both (stages and accesses combined).
    Present,         // swapchain image handed to presentation (valid only as an import's final access)
};

// For reference, the mapping the implementation uses:
//   ComputeRead     COMPUTE_SHADER / SHADER_STORAGE_READ                       / GENERAL
//   ComputeWrite    COMPUTE_SHADER / SHADER_STORAGE_READ|SHADER_STORAGE_WRITE / GENERAL
//   ComputeSampled  COMPUTE_SHADER / SHADER_SAMPLED_READ                      / SHADER_READ_ONLY_OPTIMAL
//   FragmentSampled FRAGMENT_SHADER / SHADER_SAMPLED_READ                     / SHADER_READ_ONLY_OPTIMAL
//   ColorAttachment COLOR_ATTACHMENT_OUTPUT / COLOR_ATTACHMENT_READ|WRITE     / COLOR_ATTACHMENT_OPTIMAL
//   TransferSrc     ALL_TRANSFER / TRANSFER_READ                              / TRANSFER_SRC_OPTIMAL
//   TransferDst     ALL_TRANSFER / TRANSFER_WRITE                             / TRANSFER_DST_OPTIMAL
//   IndirectRead    DRAW_INDIRECT / INDIRECT_COMMAND_READ                     / UNDEFINED (buffers only)
//   Present         BOTTOM_OF_PIPE / 0                                        / PRESENT_SRC_KHR
//   None            NONE / 0                                                  / UNDEFINED
// Buffers ignore layouts and accept only ComputeRead, ComputeWrite, TransferSrc, TransferDst,
// IndirectRead.

// Handles are valid only until the next reset(): `generation` is checked on every lookup
// (fatal on a stale handle).
struct ImageHandle {
    uint32_t index = ~0u;
    uint32_t generation = 0;
    bool valid() const { return index != ~0u; }
};
struct BufferHandle {
    uint32_t index = ~0u;
    uint32_t generation = 0;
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

    // Starts a new frame's graph; frameNumber is used for deferred deletion. Invalidates all
    // handles. Does not change lastBarrierCount().
    void reset(uint64_t frameNumber);

    // External image (e.g. swapchain). `initial` describes its state before the graph runs
    // (None = contents may be discarded); `final` the state required afterwards.
    // `waitStage` is used as the first barrier's srcStage when initial is None: pass the
    // stage at which the submission waits on the semaphore guarding the resource (for a
    // swapchain image, the acquire semaphore's wait stage) so the layout transition is
    // chained after that wait. ALL_COMMANDS is always correct but serialises more.
    ImageHandle importImage(const char* name, VkImage image, VkImageView view, VkFormat format,
                            VkExtent2D extent, Access initial, Access final,
                            VkPipelineStageFlags2 waitStage = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
    // Transient 2D image, single mip and layer, sized and formatted as desc.
    ImageHandle createImage(const char* name, const GraphImageDesc& desc);
    // `initial` None means the caller has already ordered any earlier writes (e.g. by a
    // fence or semaphore); the graph then emits no barrier before a first read.
    BufferHandle importBuffer(const char* name, VkBuffer buffer, VkDeviceSize size,
                              VkDeviceAddress address, Access initial, Access final);

    // setup runs immediately and declares the pass's resource uses; execute runs inside
    // RenderGraph::execute. A resource may be used once per pass (a buffer may also be used
    // once as IndirectRead next to ComputeRead or ComputeWrite, see Access::IndirectRead).
    void addPass(const char* name, const std::function<void(PassBuilder&)>& setup,
                 std::function<void(PassContext&)> execute);

    // Creates/refreshes transient images, then records every pass into cmd.
    void execute(VkCommandBuffer cmd);

    // Number of image and buffer barriers emitted by the last execute() (for the overlay).
    uint32_t lastBarrierCount() const { return m_lastBarrierCount; }

private:
    friend class PassBuilder;
    friend class PassContext;
    struct Impl;
    std::unique_ptr<Impl> m_impl;
    uint32_t m_lastBarrierCount = 0;
};

} // namespace tv
