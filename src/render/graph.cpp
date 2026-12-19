#include "render/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/profiler.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {
namespace {

constexpr uint32_t kNone = ~0u;
// A transient image not declared for this many consecutive frames is destroyed.
constexpr uint32_t kUnusedFramesBeforeEviction = 60;

constexpr VkPipelineStageFlags2 kAllStages = ~static_cast<VkPipelineStageFlags2>(0);
constexpr VkAccessFlags2 kAllAccesses = ~static_cast<VkAccessFlags2>(0);

// Access table from graph.hpp: stage, access, layout and whether the use writes.
struct AccessInfo {
    VkPipelineStageFlags2 stage;
    VkAccessFlags2 access;
    VkImageLayout layout;
    bool write;
};

// Union of two accesses of one buffer in one pass (their barrier covers both).
AccessInfo combineAccess(const AccessInfo& a, const AccessInfo& b) {
    return {a.stage | b.stage, a.access | b.access, a.layout, a.write || b.write};
}

constexpr AccessInfo accessInfo(Access access) {
    switch (access) {
    case Access::None:
        return {0, 0, VK_IMAGE_LAYOUT_UNDEFINED, false};
    case Access::ComputeRead:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                VK_IMAGE_LAYOUT_GENERAL, false};
    case Access::ComputeWrite:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_IMAGE_LAYOUT_GENERAL, true};
    case Access::ComputeSampled:
        return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false};
    case Access::FragmentSampled:
        return {VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false};
    case Access::ColorAttachment:
        return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true};
    case Access::TransferSrc:
        return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false};
    case Access::TransferDst:
        return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true};
    case Access::IndirectRead:
        return {VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
                VK_IMAGE_LAYOUT_UNDEFINED, false};
    case Access::Present:
        return {VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                false};
    }
    return {0, 0, VK_IMAGE_LAYOUT_UNDEFINED, false};
}

// Image usage bit implied by an access (0 for None/Present).
VkImageUsageFlags usageForAccess(Access access) {
    switch (access) {
    case Access::ComputeRead:
    case Access::ComputeWrite:
        return VK_IMAGE_USAGE_STORAGE_BIT;
    case Access::ComputeSampled:
    case Access::FragmentSampled:
        return VK_IMAGE_USAGE_SAMPLED_BIT;
    case Access::ColorAttachment:
        return VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    case Access::TransferSrc:
        return VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    case Access::TransferDst:
        return VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    default:
        return 0;
    }
}

bool isStorageAccess(Access access) {
    return access == Access::ComputeRead || access == Access::ComputeWrite;
}

bool isSampledAccess(Access access) {
    return access == Access::ComputeSampled || access == Access::FragmentSampled;
}

bool isBufferAccess(Access access) {
    return access == Access::ComputeRead || access == Access::ComputeWrite ||
           access == Access::TransferSrc || access == Access::TransferDst ||
           access == Access::IndirectRead;
}

// Synchronization state of one virtual resource, as left by its uses so far this frame.
struct ResState {
    // Last write: its stages and access. writeAccess is the srcAccess of every barrier, so the
    // write is made available by the first barrier after it and stays available afterwards.
    VkPipelineStageFlags2 writeStage = 0;
    VkAccessFlags2 writeAccess = 0;
    // Stages of the reads since the last write (merged, including covered reads), so a later
    // writer waits for every reader.
    VkPipelineStageFlags2 readStages = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    bool wrote = false; // the last use wrote
    // Visible scope: dst scope of the last barrier plus reads merged since it.
    VkPipelineStageFlags2 visStage = 0;
    VkAccessFlags2 visAccess = 0;

    // Stages a barrier must wait on: the last write and the reads since it.
    VkPipelineStageFlags2 srcStage() const { return writeStage | readStages; }
};

} // namespace

struct RenderGraph::Impl {
    struct VImage {
        std::string name;
        bool imported = false;
        GraphImageDesc desc{};            // transient only
        Access initialAccess = Access::None; // import only
        Access finalAccess = Access::None;   // import only
        VkImage image = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkFormat format = VK_FORMAT_UNDEFINED;
        VkExtent2D extent{};
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t cacheIndex = kNone; // transient only; kNone if no pass uses it this frame
        uint32_t storageIndex = kNone;
        uint32_t sampledIndex = kNone;
        bool touched = false; // a pass has used it this frame (transients: first use must write)
        ResState state{};
    };

    struct VBuffer {
        std::string name;
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize size = 0;
        VkDeviceAddress address = 0;
        Access initialAccess = Access::None;
        Access finalAccess = Access::None;
        ResState state{};
    };

    struct PassUse {
        bool isImage = false;
        uint32_t index = 0;
        Access access = Access::None;
        Access second = Access::None; // buffers: the IndirectRead merged into this use (or None)
    };

    struct Pass {
        std::string name;
        std::vector<PassUse> uses;
        std::function<void(PassContext&)> execute;
    };

    // Persistent transient image, keyed by name.
    struct CachedImage {
        std::string name;
        GraphImageDesc desc{};
        VkImageUsageFlags usage = 0; // only grows: a recreated image gets old | required
        Image image{};
        uint32_t storageIndex = kNone;
        uint32_t sampledIndex = kNone;
        // State the next frame's first barrier is ordered after (see execute step 5).
        VkPipelineStageFlags2 lastStage = 0;
        VkAccessFlags2 lastWriteAccess = 0; // 0 unless the last use of the last frame wrote
        bool usedThisFrame = false;
        uint32_t unusedFrames = 0;
    };

    Impl(const Context& ctx, DeviceAllocator& alloc, BindlessHeap& bindless,
         GpuProfiler& gpuProfiler, DeletionQueue& deletionQueue)
        : context(ctx), allocator(alloc), heap(bindless), profiler(gpuProfiler),
          deletions(deletionQueue) {}

    const Context& context;
    DeviceAllocator& allocator;
    BindlessHeap& heap;
    GpuProfiler& profiler;
    DeletionQueue& deletions;

    uint64_t frameNumber = 0;
    uint32_t generation = 1; // bumped by reset(); handles carry the generation they were made in
    std::vector<VImage> images;
    std::vector<VBuffer> buffers;
    std::vector<Pass> passes;
    std::vector<CachedImage> cache;

    const VImage& imageAt(ImageHandle h) const {
        TV_ASSERT(h.valid() && h.generation == generation && h.index < images.size(),
                  "invalid or stale image handle (index %u, generation %u, current %u)", h.index,
                  h.generation, generation);
        return images[h.index];
    }
    const VBuffer& bufferAt(BufferHandle h) const {
        TV_ASSERT(h.valid() && h.generation == generation && h.index < buffers.size(),
                  "invalid or stale buffer handle (index %u, generation %u, current %u)", h.index,
                  h.generation, generation);
        return buffers[h.index];
    }

    // Defers destruction of a cached image and its bindless indices, then clears the entry.
    void retireImage(CachedImage& entry) {
        const Context* ctx = &context;
        DeviceAllocator* alloc = &allocator;
        BindlessHeap* bindless = &heap;
        Image image = entry.image;
        const uint32_t storage = entry.storageIndex;
        const uint32_t sampled = entry.sampledIndex;
        deletions.push(frameNumber, [ctx, alloc, bindless, image, storage, sampled]() mutable {
            if (storage != kNone) bindless->freeStorageImage(storage);
            if (sampled != kNone) bindless->freeSampledImage(sampled);
            destroyImage(*ctx, *alloc, image);
        });
        entry.image = Image{};
        entry.storageIndex = kNone;
        entry.sampledIndex = kNone;
    }

    // Defers freeing one bindless index.
    void retireIndex(bool storage, uint32_t index) {
        BindlessHeap* bindless = &heap;
        deletions.push(frameNumber, [bindless, storage, index]() {
            if (storage)
                bindless->freeStorageImage(index);
            else
                bindless->freeSampledImage(index);
        });
    }
};

// ---- PassBuilder -----------------------------------------------------------------------

void PassBuilder::use(ImageHandle image, Access access) {
    RenderGraph::Impl& g = *m_graph.m_impl;
    const RenderGraph::Impl::VImage& img = g.imageAt(image);
    TV_ASSERT(access != Access::None && access != Access::Present,
              "pass '%s': None/Present are only valid as import states", g.passes[m_pass].name.c_str());
    RenderGraph::Impl::Pass& pass = g.passes[m_pass];
    for (const RenderGraph::Impl::PassUse& use : pass.uses) {
        TV_ASSERT(!(use.isImage && use.index == image.index),
                  "pass '%s': image '%s' used more than once", pass.name.c_str(), img.name.c_str());
    }
    pass.uses.push_back(RenderGraph::Impl::PassUse{true, image.index, access});
}

void PassBuilder::use(BufferHandle buffer, Access access) {
    RenderGraph::Impl& g = *m_graph.m_impl;
    const RenderGraph::Impl::VBuffer& buf = g.bufferAt(buffer);
    TV_ASSERT(isBufferAccess(access), "pass '%s': access not valid for a buffer",
              g.passes[m_pass].name.c_str());
    RenderGraph::Impl::Pass& pass = g.passes[m_pass];
    for (RenderGraph::Impl::PassUse& use : pass.uses) {
        if (use.isImage || use.index != buffer.index) continue;
        // The one allowed second use: IndirectRead next to a compute read or write.
        const bool computeUse = use.access == Access::ComputeRead || use.access == Access::ComputeWrite;
        const bool computeNew = access == Access::ComputeRead || access == Access::ComputeWrite;
        const bool mergeable = use.second == Access::None &&
                               ((use.access == Access::IndirectRead && computeNew) ||
                                (access == Access::IndirectRead && computeUse));
        TV_ASSERT(mergeable, "pass '%s': buffer '%s' used more than once",
                  pass.name.c_str(), buf.name.c_str());
        use.second = access;
        return;
    }
    pass.uses.push_back(RenderGraph::Impl::PassUse{false, buffer.index, access});
}

// ---- PassContext -----------------------------------------------------------------------

VkImage PassContext::image(ImageHandle h) const { return m_graph.m_impl->imageAt(h).image; }
VkImageView PassContext::view(ImageHandle h) const { return m_graph.m_impl->imageAt(h).view; }

VkExtent2D PassContext::extent(ImageHandle h) const { return m_graph.m_impl->imageAt(h).extent; }

VkFormat PassContext::format(ImageHandle h) const { return m_graph.m_impl->imageAt(h).format; }

uint32_t PassContext::storageIndex(ImageHandle h) const {
    const auto& img = m_graph.m_impl->imageAt(h);
    TV_ASSERT(img.storageIndex != kNone,
              "image '%s' has no storage index (not used ComputeRead/ComputeWrite by any pass)",
              img.name.c_str());
    return img.storageIndex;
}

uint32_t PassContext::sampledIndex(ImageHandle h) const {
    const auto& img = m_graph.m_impl->imageAt(h);
    TV_ASSERT(img.sampledIndex != kNone,
              "image '%s' has no sampled index (not sampled by any pass)", img.name.c_str());
    return img.sampledIndex;
}

VkBuffer PassContext::buffer(BufferHandle h) const { return m_graph.m_impl->bufferAt(h).buffer; }

VkDeviceAddress PassContext::address(BufferHandle h) const {
    return m_graph.m_impl->bufferAt(h).address;
}

// ---- RenderGraph -----------------------------------------------------------------------

RenderGraph::RenderGraph(const Context& context, DeviceAllocator& allocator, BindlessHeap& heap,
                         GpuProfiler& profiler, DeletionQueue& deletions)
    : m_impl(std::make_unique<Impl>(context, allocator, heap, profiler, deletions)) {}

RenderGraph::~RenderGraph() {
    if (!m_impl) return;
    Impl& g = *m_impl;
    // The caller has waited for the device to go idle, so free everything immediately.
    for (Impl::CachedImage& entry : g.cache) {
        if (entry.storageIndex != kNone) g.heap.freeStorageImage(entry.storageIndex);
        if (entry.sampledIndex != kNone) g.heap.freeSampledImage(entry.sampledIndex);
        destroyImage(g.context, g.allocator, entry.image);
    }
    g.cache.clear();
}

void RenderGraph::reset(uint64_t frameNumber) {
    Impl& g = *m_impl;
    g.frameNumber = frameNumber;
    ++g.generation; // invalidates every handle handed out so far
    g.images.clear();
    g.buffers.clear();
    g.passes.clear();
    // m_lastBarrierCount is kept until the next execute() sets it.
}

ImageHandle RenderGraph::importImage(const char* name, VkImage image, VkImageView view,
                                     VkFormat format, VkExtent2D extent, Access initial,
                                     Access finalAccess, VkPipelineStageFlags2 waitStage) {
    Impl& g = *m_impl;
    TV_ASSERT(image != VK_NULL_HANDLE, "importImage '%s': null image", name);
    TV_ASSERT(initial != Access::Present, "importImage '%s': Present is not a valid initial access",
              name);

    Impl::VImage v;
    v.name = name;
    v.imported = true;
    v.image = image;
    v.view = view;
    v.format = format;
    v.extent = extent;
    v.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    v.initialAccess = initial;
    v.finalAccess = finalAccess;
    const AccessInfo start = accessInfo(initial);
    // Contents may be discarded: the first barrier is ordered after waitStage (the wait stage
    // of the semaphore guarding the image) with no access to make available.
    v.state.writeStage = initial == Access::None ? waitStage : start.stage;
    v.state.writeAccess = start.access;
    v.state.layout = start.layout;
    v.state.wrote = start.write;
    g.images.push_back(std::move(v));
    return ImageHandle{static_cast<uint32_t>(g.images.size() - 1), g.generation};
}

ImageHandle RenderGraph::createImage(const char* name, const GraphImageDesc& desc) {
    Impl& g = *m_impl;
    TV_ASSERT(desc.format != VK_FORMAT_UNDEFINED && desc.width > 0 && desc.height > 0,
              "transient '%s' needs a format and a non-zero extent", name);
    for (const Impl::VImage& other : g.images) {
        TV_ASSERT(other.imported || other.name != name, "duplicate transient image name '%s'", name);
    }

    Impl::VImage v;
    v.name = name;
    v.imported = false;
    v.desc = desc;
    v.format = desc.format;
    v.extent = VkExtent2D{desc.width, desc.height};
    v.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    g.images.push_back(std::move(v));
    return ImageHandle{static_cast<uint32_t>(g.images.size() - 1), g.generation};
}

BufferHandle RenderGraph::importBuffer(const char* name, VkBuffer buffer, VkDeviceSize size,
                                       VkDeviceAddress address, Access initial,
                                       Access finalAccess) {
    Impl& g = *m_impl;
    TV_ASSERT(buffer != VK_NULL_HANDLE, "importBuffer '%s': null buffer", name);
    TV_ASSERT(initial == Access::None || isBufferAccess(initial),
              "importBuffer '%s': access not valid for a buffer", name);
    TV_ASSERT(finalAccess == Access::None || isBufferAccess(finalAccess),
              "importBuffer '%s': access not valid for a buffer", name);

    Impl::VBuffer b;
    b.name = name;
    b.buffer = buffer;
    b.size = size;
    b.address = address;
    b.initialAccess = initial;
    b.finalAccess = finalAccess;
    const AccessInfo start = accessInfo(initial);
    b.state.writeStage = start.stage;
    b.state.writeAccess = start.access;
    b.state.wrote = start.write;
    if (initial == Access::None) {
        // The caller has ordered any earlier writes: reads need no barrier, and a later writer
        // waits for the reads (they are merged into readStages).
        b.state.visStage = kAllStages;
        b.state.visAccess = kAllAccesses;
    }
    g.buffers.push_back(std::move(b));
    return BufferHandle{static_cast<uint32_t>(g.buffers.size() - 1), g.generation};
}

void RenderGraph::addPass(const char* name, const std::function<void(PassBuilder&)>& setup,
                          std::function<void(PassContext&)> execute) {
    Impl& g = *m_impl;
    const uint32_t index = static_cast<uint32_t>(g.passes.size());
    Impl::Pass pass;
    pass.name = name;
    pass.execute = std::move(execute);
    g.passes.push_back(std::move(pass));

    PassBuilder builder(*this, index);
    if (setup) setup(builder);
}

namespace {

void recordBarriers(VkCommandBuffer cmd, const std::vector<VkImageMemoryBarrier2>& images,
                    const std::vector<VkBufferMemoryBarrier2>& buffers) {
    if (images.empty() && buffers.empty()) return;
    VkDependencyInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    info.imageMemoryBarrierCount = static_cast<uint32_t>(images.size());
    info.pImageMemoryBarriers = images.empty() ? nullptr : images.data();
    info.bufferMemoryBarrierCount = static_cast<uint32_t>(buffers.size());
    info.pBufferMemoryBarriers = buffers.empty() ? nullptr : buffers.data();
    vkCmdPipelineBarrier2(cmd, &info);
}

// Barrier rule (graph.hpp): a use needs a barrier when it writes, when the previous use wrote,
// when the layout changes (images only), or when it is a read whose stage/access is not in the
// visible scope.
bool needsBarrier(const ResState& cur, const AccessInfo& next, bool usesLayout) {
    if (next.write || cur.wrote) return true;
    if (usesLayout && cur.layout != next.layout) return true;
    return (next.stage & ~cur.visStage) != 0 || (next.access & ~cur.visAccess) != 0;
}

// A covered read: no barrier, but later writers must wait for it.
void mergeRead(ResState& cur, const AccessInfo& next) {
    cur.readStages |= next.stage;
    cur.visStage |= next.stage;
    cur.visAccess |= next.access;
}

// Advances the state past a use that was ordered by a barrier (the barrier's dst is `next`).
void advance(ResState& cur, const AccessInfo& next) {
    if (next.write) {
        cur.writeStage = next.stage;
        cur.writeAccess = next.access;
        cur.readStages = 0;
    } else {
        cur.readStages = next.stage;
    }
    cur.layout = next.layout;
    cur.wrote = next.write;
    cur.visStage = next.stage;
    cur.visAccess = next.access;
}

VkImageMemoryBarrier2 makeImageBarrier(VkImage image, VkImageAspectFlags aspect,
                                       const ResState& cur, const AccessInfo& next) {
    VkImageMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = cur.srcStage();
    b.srcAccessMask = cur.writeAccess;
    b.dstStageMask = next.stage;
    b.dstAccessMask = next.access;
    b.oldLayout = cur.layout;
    b.newLayout = next.layout;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = image;
    b.subresourceRange.aspectMask = aspect;
    b.subresourceRange.baseMipLevel = 0;
    b.subresourceRange.levelCount = VK_REMAINING_MIP_LEVELS;
    b.subresourceRange.baseArrayLayer = 0;
    b.subresourceRange.layerCount = VK_REMAINING_ARRAY_LAYERS;
    return b;
}

VkBufferMemoryBarrier2 makeBufferBarrier(VkBuffer buffer, const ResState& cur,
                                         const AccessInfo& next) {
    VkBufferMemoryBarrier2 b{};
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    b.srcStageMask = cur.srcStage();
    b.srcAccessMask = cur.writeAccess;
    b.dstStageMask = next.stage;
    b.dstAccessMask = next.access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buffer;
    b.offset = 0;
    b.size = VK_WHOLE_SIZE;
    return b;
}

} // namespace

void RenderGraph::execute(VkCommandBuffer cmd) {
    Impl& g = *m_impl;
    m_lastBarrierCount = 0;

    // 1. Transient images: required usage, cache lookup, (re)creation, bindless indices.
    const size_t imageCount = g.images.size();
    std::vector<VkImageUsageFlags> usage(imageCount, 0);
    std::vector<bool> storageUse(imageCount, false);
    std::vector<bool> sampledUse(imageCount, false);
    for (const Impl::Pass& pass : g.passes) {
        for (const Impl::PassUse& use : pass.uses) {
            if (!use.isImage) continue;
            usage[use.index] |= usageForAccess(use.access);
            if (isStorageAccess(use.access)) storageUse[use.index] = true;
            if (isSampledAccess(use.access)) sampledUse[use.index] = true;
        }
    }

    for (size_t i = 0; i < imageCount; ++i) {
        Impl::VImage& img = g.images[i];
        // Imports are not created here; a transient no pass uses is not created at all.
        if (img.imported || usage[i] == 0) continue;

        const VkImageUsageFlags required = usage[i] | img.desc.extraUsage;

        size_t ci = g.cache.size();
        for (size_t c = 0; c < g.cache.size(); ++c) {
            if (g.cache[c].name == img.name) {
                ci = c;
                break;
            }
        }
        if (ci == g.cache.size()) {
            g.cache.emplace_back();
            g.cache.back().name = img.name;
        }
        Impl::CachedImage& entry = g.cache[ci];

        const bool formatChanged = entry.desc.format != img.desc.format ||
                                   entry.desc.width != img.desc.width ||
                                   entry.desc.height != img.desc.height;
        if (!entry.image || formatChanged || (entry.usage & required) != required) {
            if (entry.image) g.retireImage(entry);

            // Usage only grows: the new image carries the old usage as well.
            const VkImageUsageFlags newUsage = entry.usage | required;

            ImageDesc d{};
            d.type = VK_IMAGE_TYPE_2D;
            d.format = img.desc.format;
            d.extent = VkExtent3D{img.desc.width, img.desc.height, 1};
            d.mipLevels = 1;
            d.arrayLayers = 1;
            d.usage = newUsage;
            d.name = img.name.c_str();
            entry.image = ::tv::createImage(g.context, g.allocator, d);
            entry.usage = newUsage;
            entry.lastStage = 0;       // NONE: a new image has no earlier use
            entry.lastWriteAccess = 0;
        }
        entry.desc = img.desc;
        entry.usedThisFrame = true;

        if (storageUse[i]) {
            if (entry.storageIndex == kNone) entry.storageIndex = g.heap.addStorageImage(entry.image.view);
        } else if (entry.storageIndex != kNone) {
            g.retireIndex(true, entry.storageIndex);
            entry.storageIndex = kNone;
        }
        if (sampledUse[i]) {
            if (entry.sampledIndex == kNone) entry.sampledIndex = g.heap.addSampledImage(entry.image.view);
        } else if (entry.sampledIndex != kNone) {
            g.retireIndex(false, entry.sampledIndex);
            entry.sampledIndex = kNone;
        }

        img.cacheIndex = static_cast<uint32_t>(ci);
        img.image = entry.image.handle;
        img.view = entry.image.view;
        img.aspect = entry.image.aspect;
        img.storageIndex = entry.storageIndex;
        img.sampledIndex = entry.sampledIndex;
    }

    // 2. Per-frame state: transients start with contents undefined, ordered after the last
    //    use in an earlier frame (its stages, and its access if that use was a write).
    for (Impl::VImage& img : g.images) {
        img.touched = false;
        if (img.imported || img.cacheIndex == kNone) continue;
        const Impl::CachedImage& entry = g.cache[img.cacheIndex];
        img.state = ResState{};
        img.state.writeStage = entry.lastStage;
        img.state.writeAccess = entry.lastWriteAccess;
        img.state.wrote = entry.lastWriteAccess != 0;
    }

    // 3. Passes in declaration order: barrier for each use, then the pass itself.
    for (const Impl::Pass& pass : g.passes) {
        std::vector<VkImageMemoryBarrier2> imageBarriers;
        std::vector<VkBufferMemoryBarrier2> bufferBarriers;

        for (const Impl::PassUse& use : pass.uses) {
            AccessInfo next = accessInfo(use.access);
            if (use.second != Access::None) next = combineAccess(next, accessInfo(use.second));
            if (use.isImage) {
                Impl::VImage& img = g.images[use.index];
                if (!img.imported && !img.touched) {
                    TV_ASSERT(next.write,
                              "transient image '%s': first use in pass '%s' is a read, but its "
                              "contents are undefined until written",
                              img.name.c_str(), pass.name.c_str());
                }
                img.touched = true;
                ResState& cur = img.state;
                if (needsBarrier(cur, next, true)) {
                    imageBarriers.push_back(makeImageBarrier(img.image, img.aspect, cur, next));
                    advance(cur, next);
                } else {
                    mergeRead(cur, next);
                }
            } else {
                Impl::VBuffer& buf = g.buffers[use.index];
                ResState& cur = buf.state;
                if (needsBarrier(cur, next, false)) {
                    bufferBarriers.push_back(makeBufferBarrier(buf.buffer, cur, next));
                    advance(cur, next);
                } else {
                    mergeRead(cur, next);
                }
            }
        }

        recordBarriers(cmd, imageBarriers, bufferBarriers);
        m_lastBarrierCount += static_cast<uint32_t>(imageBarriers.size() + bufferBarriers.size());

        const uint32_t scope = g.profiler.beginScope(cmd, pass.name.c_str());
        if (pass.execute) {
            PassContext ctx(*this, cmd);
            pass.execute(ctx);
        }
        g.profiler.endScope(cmd, scope);
    }

    // 4. Imports: transition to the declared final access (one barrier per resource that
    //    changes layout or has an unavailable write).
    std::vector<VkImageMemoryBarrier2> finalImages;
    std::vector<VkBufferMemoryBarrier2> finalBuffers;
    for (Impl::VImage& img : g.images) {
        if (!img.imported || img.finalAccess == Access::None) continue;
        ResState& cur = img.state;
        const AccessInfo next = accessInfo(img.finalAccess);
        if (cur.layout == next.layout && !cur.wrote) continue;
        finalImages.push_back(makeImageBarrier(img.image, img.aspect, cur, next));
        advance(cur, next);
    }
    for (Impl::VBuffer& buf : g.buffers) {
        if (buf.finalAccess == Access::None) continue;
        ResState& cur = buf.state;
        if (!cur.wrote) continue;
        const AccessInfo next = accessInfo(buf.finalAccess);
        finalBuffers.push_back(makeBufferBarrier(buf.buffer, cur, next));
        advance(cur, next);
    }
    recordBarriers(cmd, finalImages, finalBuffers);
    m_lastBarrierCount += static_cast<uint32_t>(finalImages.size() + finalBuffers.size());

    // 5. Remember each used transient's state for the next frame, and age the cache. The
    //    write access is kept only if the last use wrote: an earlier write was made available
    //    by the barrier that ordered the read after it.
    for (const Impl::VImage& img : g.images) {
        if (img.imported || img.cacheIndex == kNone) continue;
        Impl::CachedImage& entry = g.cache[img.cacheIndex];
        entry.lastStage = img.state.srcStage();
        entry.lastWriteAccess = img.state.wrote ? img.state.writeAccess : 0;
    }
    for (size_t c = 0; c < g.cache.size();) {
        Impl::CachedImage& entry = g.cache[c];
        if (entry.usedThisFrame) {
            entry.unusedFrames = 0;
        } else if (++entry.unusedFrames >= kUnusedFramesBeforeEviction) {
            g.retireImage(entry);
            g.cache.erase(g.cache.begin() + static_cast<std::ptrdiff_t>(c));
            continue;
        }
        entry.usedThisFrame = false;
        ++c;
    }
}

} // namespace tv
