#pragma once
#include <cstdint>
#include <vector>

#include "gpu/vk.hpp"

namespace tv {

class Context;

// Format preference: B8G8R8A8_SRGB, then R8G8B8A8_SRGB, with SRGB_NONLINEAR; else first reported.
// Present mode: FIFO when vsync, else MAILBOX, else IMMEDIATE, else FIFO.
// Image usage: COLOR_ATTACHMENT | TRANSFER_DST.
// Owns one "render finished" semaphore per swapchain image (signalled by the frame's
// submit, waited on by present) so semaphores are never reused while presentation holds them.
class Swapchain {
public:
    Swapchain(const Context& context, uint32_t width, uint32_t height, bool vsync);
    ~Swapchain();
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    // Waits for the device to be idle, then rebuilds (passing the old swapchain as oldSwapchain).
    // Extent is clamped to surface capabilities. Caller must not pass 0x0.
    void recreate(uint32_t width, uint32_t height);

    // Returns VK_SUCCESS, VK_SUBOPTIMAL_KHR or VK_ERROR_OUT_OF_DATE_KHR; other errors are fatal.
    VkResult acquire(VkSemaphore imageAvailable, uint32_t& imageIndex);
    // Waits on renderFinished(imageIndex). Same return contract as acquire.
    VkResult present(VkQueue queue, uint32_t imageIndex);

    VkSwapchainKHR handle() const { return m_swapchain; }
    VkFormat format() const { return m_format; }
    VkExtent2D extent() const { return m_extent; }
    uint32_t imageCount() const { return static_cast<uint32_t>(m_images.size()); }
    VkImage image(uint32_t i) const { return m_images[i]; }
    VkImageView view(uint32_t i) const { return m_views[i]; }
    VkSemaphore renderFinished(uint32_t i) const { return m_renderFinished[i]; }

private:
    void create(uint32_t width, uint32_t height, VkSwapchainKHR oldSwapchain);
    void destroyPerImage();

    const Context& m_context;
    bool m_vsync = true;
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_UNDEFINED;
    VkExtent2D m_extent{};
    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_views;
    std::vector<VkSemaphore> m_renderFinished;
};

} // namespace tv
