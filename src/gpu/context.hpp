#pragma once
#include <cstdint>

#include "gpu/vk.hpp"

namespace tv {

class Window;

struct ContextDesc {
    const char* appName = "TruVoxel";
    bool enableValidation = false; // VK_LAYER_KHRONOS_validation + debug messenger if available
};

// Instance, surface, physical device, logical device and the single universal queue.
// Requires Vulkan 1.3 with dynamicRendering, synchronization2, bufferDeviceAddress,
// descriptorIndexing (runtimeDescriptorArray, descriptorBindingPartiallyBound) and timelineSemaphore.
// Device choice: discrete > integrated > virtual > cpu, among devices that meet the
// requirements and have a queue family with graphics+compute+present.
// Env var TV_DEVICE=<index> overrides the choice.
class Context {
public:
    Context(const ContextDesc& desc, const Window& window);
    ~Context(); // waits idle, destroys device, surface, messenger, instance
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;

    VkInstance instance() const { return m_instance; }
    VkSurfaceKHR surface() const { return m_surface; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkDevice device() const { return m_device; }
    VkQueue queue() const { return m_queue; }
    uint32_t queueFamily() const { return m_queueFamily; }
    const VkPhysicalDeviceProperties& properties() const { return m_properties; }

    // True if VK_KHR_acceleration_structure + VK_KHR_ray_query (+ deferred_host_operations)
    // are supported. Detected and logged only; not enabled until milestone M7.
    bool rayTracingSupported() const { return m_rayTracingSupported; }

    void waitIdle() const;

    // True when validation was requested AND both VK_LAYER_KHRONOS_validation and the
    // debug messenger are active, i.e. the counters below are meaningful.
    bool validationActive() const { return m_validationActive; }

    // Process-wide counts of messages of type VALIDATION since start (incremented by the
    // debug messenger callback; atomic). GENERAL/PERFORMANCE messages (loader, driver,
    // third-party layers) are logged but not counted. Messages emitted while the Context
    // is destroyed are counted too, so read these after the Context is gone.
    static uint32_t validationErrorCount();
    static uint32_t validationWarningCount();

private:
    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_messenger = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_queue = VK_NULL_HANDLE;
    uint32_t m_queueFamily = 0;
    VkPhysicalDeviceProperties m_properties{};
    bool m_rayTracingSupported = false;
    bool m_validationActive = false;
};

} // namespace tv
