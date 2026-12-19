#pragma once
// Immediate (blocking) transfers between host memory and device buffers, for load-time work
// (scene upload, verification readback). Owns staging buffers (created on first use, sized to
// the request rounded up to 1 MiB and grown as needed, at most 64 MiB each: MemoryUsage::Upload for upload, MemoryUsage::Readback for download), a command pool
// and a fence; submits on the Context's queue and waits for completion. Not for per-frame
// data. Single-threaded, like the rest of the renderer; may be called between frames (it
// does not touch frame command buffers). Every transfer command buffer begins with a memory
// barrier (ALL_COMMANDS writes -> transfer) and ends with one (transfer -> ALL_COMMANDS,
// MEMORY_READ|MEMORY_WRITE), so it is ordered against earlier and later submissions.
#include <cstdint>

#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;
class DeviceAllocator;

class Uploader {
public:
    static constexpr VkDeviceSize kStagingSize = 64ull << 20;

    Uploader(const Context& context, DeviceAllocator& allocator);
    ~Uploader();
    Uploader(const Uploader&) = delete;
    Uploader& operator=(const Uploader&) = delete;

    // Copies `size` bytes from `data` into `dst` at `offset` (dst needs TRANSFER_DST usage),
    // in chunks of kStagingSize. Blocks until the copy has completed.
    void upload(const Buffer& dst, VkDeviceSize offset, const void* data, VkDeviceSize size);
    // Copies `size` bytes from `src` at `offset` (TRANSFER_SRC usage) into `out`. Blocks.
    void download(const Buffer& src, VkDeviceSize offset, void* out, VkDeviceSize size);

private:
    void submitAndWait(); // ends, submits and waits for m_cmd, then resets it
    const Context& m_context;
    DeviceAllocator& m_allocator;
    Buffer m_uploadStaging;         // MemoryUsage::Upload, TRANSFER_SRC
    Buffer m_downloadStaging;       // MemoryUsage::Readback, TRANSFER_DST
    VkCommandPool m_pool = VK_NULL_HANDLE;
    VkCommandBuffer m_cmd = VK_NULL_HANDLE;
    VkFence m_fence = VK_NULL_HANDLE;
};

} // namespace tv
