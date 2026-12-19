#include "gpu/resources.hpp"

#include <string>
#include <utility>
#include <vector>

#include "core/log.hpp"
#include "gpu/context.hpp"

namespace tv {

namespace {

VkImageAspectFlags aspectForFormat(VkFormat format) {
    switch (format) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_X8_D24_UNORM_PACK32:
    case VK_FORMAT_D32_SFLOAT:
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    case VK_FORMAT_S8_UINT:
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    default:
        return VK_IMAGE_ASPECT_COLOR_BIT;
    }
}

VkImageViewType viewTypeFor(const ImageDesc& desc) {
    if (desc.type == VK_IMAGE_TYPE_3D) {
        TV_ASSERT(desc.arrayLayers == 1, "3D images must have one array layer");
        return VK_IMAGE_VIEW_TYPE_3D;
    }
    TV_ASSERT(desc.type == VK_IMAGE_TYPE_2D, "only 2D and 3D images are supported");
    TV_ASSERT(desc.extent.depth == 1, "2D images must have depth 1");
    return desc.arrayLayers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
}

} // namespace

Buffer createBuffer(const Context& context, DeviceAllocator& allocator, const BufferDesc& desc) {
    if (desc.size == 0) TV_FATAL("createBuffer(%s): size is zero", desc.name ? desc.name : "unnamed");

    const VkDevice device = context.device();

    VkBufferCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = desc.size;
    info.usage = desc.usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    Buffer buffer;
    buffer.size = desc.size;
    TV_VK_CHECK(vkCreateBuffer(device, &info, nullptr, &buffer.handle));

    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer.handle, &requirements);
    buffer.memory = allocator.allocate(requirements, desc.memory, ResourceKind::Linear);
    TV_VK_CHECK(vkBindBufferMemory(device, buffer.handle, buffer.memory.memory, buffer.memory.offset));

    VkBufferDeviceAddressInfo addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    addressInfo.buffer = buffer.handle;
    buffer.address = vkGetBufferDeviceAddress(device, &addressInfo);

    context.setDebugName(VK_OBJECT_TYPE_BUFFER, buffer.handle, desc.name);
    return buffer;
}

void destroyBuffer(const Context& context, DeviceAllocator& allocator, Buffer& buffer) {
    if (buffer.handle != VK_NULL_HANDLE) vkDestroyBuffer(context.device(), buffer.handle, nullptr);
    allocator.free(buffer.memory);
    buffer = {};
}

Image createImage(const Context& context, DeviceAllocator& allocator, const ImageDesc& desc) {
    TV_ASSERT(desc.format != VK_FORMAT_UNDEFINED, "image format is undefined");
    TV_ASSERT(desc.extent.width > 0 && desc.extent.height > 0 && desc.extent.depth > 0,
              "image extent must be non-zero");
    TV_ASSERT(desc.mipLevels > 0 && desc.arrayLayers > 0, "mipLevels and arrayLayers must be >= 1");
    TV_ASSERT(desc.usage != 0, "image usage must not be empty");

    const VkDevice device = context.device();
    const VkImageViewType viewType = viewTypeFor(desc);

    Image image;
    image.desc = desc;
    image.desc.name = nullptr;
    image.aspect = aspectForFormat(desc.format);

    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.flags = 0;
    info.imageType = desc.type;
    info.format = desc.format;
    info.extent = desc.extent;
    info.mipLevels = desc.mipLevels;
    info.arrayLayers = desc.arrayLayers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = desc.usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    TV_VK_CHECK(vkCreateImage(device, &info, nullptr, &image.handle));

    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(device, image.handle, &requirements);
    image.memory = allocator.allocate(requirements, MemoryUsage::GpuOnly, ResourceKind::Optimal);
    TV_VK_CHECK(vkBindImageMemory(device, image.handle, image.memory.memory, image.memory.offset));

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = image.handle;
    viewInfo.viewType = viewType;
    viewInfo.format = desc.format;
    viewInfo.subresourceRange.aspectMask = image.aspect;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = desc.mipLevels;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = desc.arrayLayers;
    TV_VK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &image.view));

    context.setDebugName(VK_OBJECT_TYPE_IMAGE, image.handle, desc.name);
    if (desc.name != nullptr) {
        const std::string viewName = std::string(desc.name) + " view";
        context.setDebugName(VK_OBJECT_TYPE_IMAGE_VIEW, image.view, viewName.c_str());
    }
    return image;
}

void destroyImage(const Context& context, DeviceAllocator& allocator, Image& image) {
    const VkDevice device = context.device();
    if (image.view != VK_NULL_HANDLE) vkDestroyImageView(device, image.view, nullptr);
    if (image.handle != VK_NULL_HANDLE) vkDestroyImage(device, image.handle, nullptr);
    allocator.free(image.memory);
    image = {};
}

void DeletionQueue::push(uint64_t lastUseFrame, std::function<void()> fn) {
    m_entries.push_back(Entry{lastUseFrame, std::move(fn)});
}

void DeletionQueue::collect(uint64_t completedFrame) {
    if (m_entries.empty())
        return;
    // Split into due and pending while keeping both in push order; the due callbacks run
    // only after the queue is consistent, so a callback may safely push new entries.
    std::vector<std::function<void()>> due;
    std::deque<Entry> pending;
    for (auto& entry : m_entries) {
        if (entry.frame <= completedFrame)
            due.push_back(std::move(entry.fn));
        else
            pending.push_back(std::move(entry));
    }
    m_entries = std::move(pending);
    for (auto& fn : due) {
        if (fn) fn();
    }
}

void DeletionQueue::flush() {
    while (!m_entries.empty()) {
        std::function<void()> fn = std::move(m_entries.front().fn);
        m_entries.pop_front();
        if (fn) fn();
    }
}

DeletionQueue::~DeletionQueue() {
    flush();
}

} // namespace tv
