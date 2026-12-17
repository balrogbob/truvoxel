#include "gpu/swapchain.hpp"

#include <algorithm>
#include <limits>

#include "gpu/context.hpp"
#include "gpu/vk.hpp"

namespace tv {

namespace {

VkSurfaceFormatKHR chooseSurfaceFormat(const std::vector<VkSurfaceFormatKHR>& formats)
{
    static constexpr VkFormat preferred[] = {VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_SRGB};
    for (VkFormat wanted : preferred) {
        for (const VkSurfaceFormatKHR& f : formats) {
            if (f.format == wanted && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR)
                return f;
        }
    }
    return formats.front();
}

VkPresentModeKHR choosePresentMode(const std::vector<VkPresentModeKHR>& modes, bool vsync)
{
    if (vsync)
        return VK_PRESENT_MODE_FIFO_KHR;
    auto has = [&modes](VkPresentModeKHR m) {
        return std::find(modes.begin(), modes.end(), m) != modes.end();
    };
    if (has(VK_PRESENT_MODE_MAILBOX_KHR))
        return VK_PRESENT_MODE_MAILBOX_KHR;
    if (has(VK_PRESENT_MODE_IMMEDIATE_KHR))
        return VK_PRESENT_MODE_IMMEDIATE_KHR;
    return VK_PRESENT_MODE_FIFO_KHR;
}

VkCompositeAlphaFlagBitsKHR chooseCompositeAlpha(VkCompositeAlphaFlagsKHR supported)
{
    static constexpr VkCompositeAlphaFlagBitsKHR candidates[] = {
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
    };
    for (VkCompositeAlphaFlagBitsKHR c : candidates) {
        if ((supported & c) != 0)
            return c;
    }
    TV_FATAL("surface reports no supported composite alpha mode");
}

} // namespace

Swapchain::Swapchain(const Context& context, uint32_t width, uint32_t height, bool vsync)
    : m_context(context), m_vsync(vsync)
{
    create(width, height, VK_NULL_HANDLE);
}

Swapchain::~Swapchain()
{
    VkDevice device = m_context.device();
    if (device != VK_NULL_HANDLE)
        m_context.waitIdle();
    destroyPerImage();
    if (m_swapchain != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device, m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }
}

void Swapchain::recreate(uint32_t width, uint32_t height)
{
    TV_ASSERT(width != 0 && height != 0, "swapchain recreate with zero extent");
    m_context.waitIdle();
    destroyPerImage();
    VkSwapchainKHR old = m_swapchain;
    m_swapchain = VK_NULL_HANDLE;
    create(width, height, old);
    if (old != VK_NULL_HANDLE)
        vkDestroySwapchainKHR(m_context.device(), old, nullptr);
}

void Swapchain::create(uint32_t width, uint32_t height, VkSwapchainKHR oldSwapchain)
{
    VkPhysicalDevice physicalDevice = m_context.physicalDevice();
    VkSurfaceKHR surface = m_context.surface();
    VkDevice device = m_context.device();

    VkSurfaceCapabilitiesKHR caps{};
    TV_VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physicalDevice, surface, &caps));

    uint32_t formatCount = 0;
    TV_VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &formatCount, nullptr));
    TV_ASSERT(formatCount > 0, "surface reports no formats");
    std::vector<VkSurfaceFormatKHR> formats(formatCount);
    TV_VK_CHECK(vkGetPhysicalDeviceSurfaceFormatsKHR(physicalDevice, surface, &formatCount, formats.data()));

    uint32_t modeCount = 0;
    TV_VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &modeCount, nullptr));
    TV_ASSERT(modeCount > 0, "surface reports no present modes");
    std::vector<VkPresentModeKHR> modes(modeCount);
    TV_VK_CHECK(vkGetPhysicalDeviceSurfacePresentModesKHR(physicalDevice, surface, &modeCount, modes.data()));

    TV_ASSERT((caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0,
              "swapchain does not support TRANSFER_DST");

    const VkSurfaceFormatKHR surfaceFormat = chooseSurfaceFormat(formats);
    const VkPresentModeKHR presentMode = choosePresentMode(modes, m_vsync);

    VkExtent2D extent{};
    if (caps.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t imageCount = caps.minImageCount + 1;
    if (caps.maxImageCount != 0)
        imageCount = std::min(imageCount, caps.maxImageCount);

    VkSwapchainCreateInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    info.surface = surface;
    info.minImageCount = imageCount;
    info.imageFormat = surfaceFormat.format;
    info.imageColorSpace = surfaceFormat.colorSpace;
    info.imageExtent = extent;
    info.imageArrayLayers = 1;
    info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.queueFamilyIndexCount = 0;
    info.pQueueFamilyIndices = nullptr;
    info.preTransform = caps.currentTransform;
    info.compositeAlpha = chooseCompositeAlpha(caps.supportedCompositeAlpha);
    info.presentMode = presentMode;
    info.clipped = VK_TRUE;
    info.oldSwapchain = oldSwapchain;

    TV_VK_CHECK(vkCreateSwapchainKHR(device, &info, nullptr, &m_swapchain));

    m_format = surfaceFormat.format;
    m_extent = extent;

    uint32_t count = 0;
    TV_VK_CHECK(vkGetSwapchainImagesKHR(device, m_swapchain, &count, nullptr));
    m_images.resize(count);
    TV_VK_CHECK(vkGetSwapchainImagesKHR(device, m_swapchain, &count, m_images.data()));

    m_views.reserve(count);
    for (VkImage image : m_images) {
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = m_format;
        viewInfo.components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;
        VkImageView view = VK_NULL_HANDLE;
        TV_VK_CHECK(vkCreateImageView(device, &viewInfo, nullptr, &view));
        m_views.push_back(view);
    }

    m_renderFinished.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        VkSemaphoreCreateInfo semInfo{};
        semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VkSemaphore sem = VK_NULL_HANDLE;
        TV_VK_CHECK(vkCreateSemaphore(device, &semInfo, nullptr, &sem));
        m_renderFinished.push_back(sem);
    }

    TV_LOG_INFO("swapchain: extent %ux%u, %u images, format %d, present mode %d",
                extent.width, extent.height, count, static_cast<int>(m_format),
                static_cast<int>(presentMode));
}

void Swapchain::destroyPerImage()
{
    VkDevice device = m_context.device();
    if (device != VK_NULL_HANDLE) {
        for (VkImageView view : m_views) {
            if (view != VK_NULL_HANDLE)
                vkDestroyImageView(device, view, nullptr);
        }
        for (VkSemaphore sem : m_renderFinished) {
            if (sem != VK_NULL_HANDLE)
                vkDestroySemaphore(device, sem, nullptr);
        }
    }
    m_views.clear();
    m_renderFinished.clear();
    m_images.clear();
}

VkResult Swapchain::acquire(VkSemaphore imageAvailable, uint32_t& imageIndex)
{
    VkResult result = vkAcquireNextImageKHR(m_context.device(), m_swapchain, UINT64_MAX,
                                            imageAvailable, VK_NULL_HANDLE, &imageIndex);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR)
        TV_FATAL("vkAcquireNextImageKHR failed: %s", vkResultString(result));
    return result;
}

VkResult Swapchain::present(VkQueue queue, uint32_t imageIndex)
{
    TV_ASSERT(imageIndex < m_renderFinished.size(), "present: image index out of range");
    VkSemaphore waitSemaphore = m_renderFinished[imageIndex];

    VkPresentInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    info.waitSemaphoreCount = 1;
    info.pWaitSemaphores = &waitSemaphore;
    info.swapchainCount = 1;
    info.pSwapchains = &m_swapchain;
    info.pImageIndices = &imageIndex;
    info.pResults = nullptr;

    VkResult result = vkQueuePresentKHR(queue, &info);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR && result != VK_ERROR_OUT_OF_DATE_KHR)
        TV_FATAL("vkQueuePresentKHR failed: %s", vkResultString(result));
    return result;
}

} // namespace tv
