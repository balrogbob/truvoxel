#include "gpu/upload.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

namespace {

void beginRecording(VkCommandBuffer cmd) {
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    TV_VK_CHECK(vkBeginCommandBuffer(cmd, &begin));
}

// One global memory barrier between two synchronization scopes.
void globalBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                   VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;

    VkDependencyInfo info{};
    info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    info.memoryBarrierCount = 1;
    info.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &info);
}

// Barrier at the start of every transfer command buffer: earlier writes by any stage are
// visible to the transfer.
void barrierBeforeTransfer(VkCommandBuffer cmd) {
    globalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}

// Barrier at the end of every transfer command buffer: transfer results are visible to
// every later stage (and to memory reads/writes made after the submission).
void barrierAfterTransfer(VkCommandBuffer cmd) {
    globalBarrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                  VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
}

// Staging size for a transfer of `size` bytes: the request rounded up to 1 MiB, never more
// than Uploader::kStagingSize.
VkDeviceSize stagingSizeFor(VkDeviceSize size) {
    constexpr VkDeviceSize kGranule = VkDeviceSize(1) << 20;
    const VkDeviceSize rounded = (size + kGranule - 1) / kGranule * kGranule;
    return std::min(Uploader::kStagingSize, rounded);
}

// Makes `staging` at least stagingSizeFor(size) bytes, recreating it larger when needed. Every
// submission is waited for, so the old buffer is not in use and is destroyed directly.
// Returns the staging size to chunk by.
VkDeviceSize ensureStaging(const Context& context, DeviceAllocator& allocator, Buffer& staging,
                           VkDeviceSize size, VkBufferUsageFlags usage, MemoryUsage memory,
                           const char* name) {
    const VkDeviceSize want = stagingSizeFor(size);
    if (!staging || staging.size < want) {
        destroyBuffer(context, allocator, staging);
        BufferDesc desc{};
        desc.size = want;
        desc.usage = usage;
        desc.memory = memory;
        desc.name = name;
        staging = createBuffer(context, allocator, desc);
        TV_ASSERT(staging.mapped() != nullptr, "%s is not host-mapped", name);
    }
    return staging.size;
}

} // namespace

Uploader::Uploader(const Context& context, DeviceAllocator& allocator)
    : m_context(context), m_allocator(allocator) {
    const VkDevice device = m_context.device();

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = m_context.queueFamily();
    TV_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &m_pool));
    m_context.setDebugName(VK_OBJECT_TYPE_COMMAND_POOL, m_pool, "uploader command pool");

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = m_pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    TV_VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &m_cmd));
    m_context.setDebugName(VK_OBJECT_TYPE_COMMAND_BUFFER, m_cmd, "uploader command buffer");

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = 0; // unsignaled
    TV_VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &m_fence));
    m_context.setDebugName(VK_OBJECT_TYPE_FENCE, m_fence, "uploader fence");
}

Uploader::~Uploader() {
    // Every submission is waited for before returning, so nothing is in flight here.
    destroyBuffer(m_context, m_allocator, m_uploadStaging);
    destroyBuffer(m_context, m_allocator, m_downloadStaging);
    const VkDevice device = m_context.device();
    if (m_fence != VK_NULL_HANDLE) vkDestroyFence(device, m_fence, nullptr);
    if (m_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, m_pool, nullptr); // frees m_cmd
    m_fence = VK_NULL_HANDLE;
    m_pool = VK_NULL_HANDLE;
    m_cmd = VK_NULL_HANDLE;
}

void Uploader::upload(const Buffer& dst, VkDeviceSize offset, const void* data, VkDeviceSize size) {
    if (size == 0) return;
    TV_ASSERT(dst.handle != VK_NULL_HANDLE, "Uploader::upload to a null buffer");
    TV_ASSERT(offset <= dst.size && size <= dst.size - offset,
              "Uploader::upload range [%llu, +%llu) exceeds buffer size %llu",
              static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size),
              static_cast<unsigned long long>(dst.size));
    TV_ASSERT(data != nullptr, "Uploader::upload from a null pointer");

    const VkDeviceSize stagingSize =
        ensureStaging(m_context, m_allocator, m_uploadStaging, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      MemoryUsage::Upload, "uploader staging (upload)");

    const auto* source = static_cast<const uint8_t*>(data);
    VkDeviceSize done = 0;
    while (done < size) {
        // The staging buffer is reused for each chunk, so each chunk is its own submission.
        const VkDeviceSize chunk = std::min(stagingSize, size - done);
        std::memcpy(m_uploadStaging.mapped(), source + done, static_cast<size_t>(chunk));

        beginRecording(m_cmd);
        barrierBeforeTransfer(m_cmd);
        VkBufferCopy region{};
        region.srcOffset = 0;
        region.dstOffset = offset + done;
        region.size = chunk;
        vkCmdCopyBuffer(m_cmd, m_uploadStaging.handle, dst.handle, 1, &region);
        barrierAfterTransfer(m_cmd);
        submitAndWait();

        done += chunk;
    }
}

void Uploader::download(const Buffer& src, VkDeviceSize offset, void* out, VkDeviceSize size) {
    if (size == 0) return;
    TV_ASSERT(src.handle != VK_NULL_HANDLE, "Uploader::download from a null buffer");
    TV_ASSERT(offset <= src.size && size <= src.size - offset,
              "Uploader::download range [%llu, +%llu) exceeds buffer size %llu",
              static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size),
              static_cast<unsigned long long>(src.size));
    TV_ASSERT(out != nullptr, "Uploader::download into a null pointer");

    const VkDeviceSize stagingSize =
        ensureStaging(m_context, m_allocator, m_downloadStaging, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                      MemoryUsage::Readback, "uploader staging (download)");

    auto* target = static_cast<uint8_t*>(out);
    VkDeviceSize done = 0;
    while (done < size) {
        const VkDeviceSize chunk = std::min(stagingSize, size - done);

        beginRecording(m_cmd);
        barrierBeforeTransfer(m_cmd);
        VkBufferCopy region{};
        region.srcOffset = offset + done;
        region.dstOffset = 0;
        region.size = chunk;
        vkCmdCopyBuffer(m_cmd, src.handle, m_downloadStaging.handle, 1, &region);
        barrierAfterTransfer(m_cmd);
        submitAndWait();

        // Readback memory is HOST_COHERENT and the fence wait orders the device writes.
        std::memcpy(target + done, m_downloadStaging.mapped(), static_cast<size_t>(chunk));
        done += chunk;
    }
}

void Uploader::submitAndWait() {
    TV_VK_CHECK(vkEndCommandBuffer(m_cmd));

    VkCommandBufferSubmitInfo cmdInfo{};
    cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmdInfo.commandBuffer = m_cmd;

    VkSubmitInfo2 submit{};
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.commandBufferInfoCount = 1;
    submit.pCommandBufferInfos = &cmdInfo;
    TV_VK_CHECK(vkQueueSubmit2(m_context.queue(), 1, &submit, m_fence));

    const VkDevice device = m_context.device();
    TV_VK_CHECK(vkWaitForFences(device, 1, &m_fence, VK_TRUE, UINT64_MAX));
    TV_VK_CHECK(vkResetFences(device, 1, &m_fence));
    TV_VK_CHECK(vkResetCommandBuffer(m_cmd, 0));
}

} // namespace tv
