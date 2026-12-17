#pragma once
#include <cstdint>
#include <deque>
#include <functional>

#include "gpu/memory.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;

struct BufferDesc {
    VkDeviceSize size = 0;
    VkBufferUsageFlags usage = 0; // SHADER_DEVICE_ADDRESS is always added
    MemoryUsage memory = MemoryUsage::GpuOnly;
    const char* name = nullptr;   // debug name (copied into the Vulkan object name only)
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    MemoryAllocation memory{};
    VkDeviceSize size = 0;
    VkDeviceAddress address = 0;
    void* mapped() const { return memory.mapped; }
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

struct ImageDesc {
    VkImageType type = VK_IMAGE_TYPE_2D; // 2D or 3D
    VkFormat format = VK_FORMAT_UNDEFINED;
    VkExtent3D extent{1, 1, 1};
    uint32_t mipLevels = 1;
    uint32_t arrayLayers = 1;
    VkImageUsageFlags usage = 0;
    const char* name = nullptr; // debug name; not retained after creation
};

struct Image {
    VkImage handle = VK_NULL_HANDLE;
    // Covers all mips and layers and every aspect of the format; 2D, 2D_ARRAY or 3D. Not valid
    // as a descriptor for combined depth-stencil formats (descriptors need a single aspect) or
    // as an attachment when mipLevels > 1; create purpose-specific views for those.
    VkImageView view = VK_NULL_HANDLE;
    MemoryAllocation memory{};
    ImageDesc desc{};                  // desc.name is reset to nullptr
    VkImageAspectFlags aspect = 0;     // COLOR, DEPTH and/or STENCIL from the format
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

// Images are always optimal tiling, exclusive sharing, initial layout UNDEFINED, GpuOnly memory.
Buffer createBuffer(const Context& context, DeviceAllocator& allocator, const BufferDesc& desc);
void destroyBuffer(const Context& context, DeviceAllocator& allocator, Buffer& buffer); // resets; null-safe
Image createImage(const Context& context, DeviceAllocator& allocator, const ImageDesc& desc);
void destroyImage(const Context& context, DeviceAllocator& allocator, Image& image);    // resets; null-safe

// Defers destruction until the GPU has finished the frame that last used an object.
// Frame numbers increase by one per rendered frame; frame N is complete once its
// in-flight fence has been waited on.
class DeletionQueue {
public:
    DeletionQueue() = default;
    ~DeletionQueue(); // runs everything still queued (caller must have waited for the device)
    DeletionQueue(const DeletionQueue&) = delete;
    DeletionQueue& operator=(const DeletionQueue&) = delete;

    // `fn` runs once frame `lastUseFrame` is complete.
    void push(uint64_t lastUseFrame, std::function<void()> fn);
    // Runs, in push order, every entry whose lastUseFrame <= completedFrame.
    void collect(uint64_t completedFrame);
    // Runs everything now (after vkDeviceWaitIdle).
    void flush();
    size_t size() const { return m_entries.size(); }

private:
    struct Entry {
        uint64_t frame;
        std::function<void()> fn;
    };
    std::deque<Entry> m_entries;
};

} // namespace tv
