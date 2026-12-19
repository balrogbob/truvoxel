#pragma once
#include <cstdint>
#include <string>

#include "gpu/vk.hpp"

namespace tv {

class Window;

// Frames the CPU may record ahead of the GPU.
inline constexpr uint32_t kFramesInFlight = 2;

struct ContextDesc {
    const char* appName = "TruVoxel";
    bool enableValidation = false; // VK_LAYER_KHRONOS_validation + debug messenger if available
    // M11: enable VK_KHR_acceleration_structure, VK_KHR_ray_query and
    // VK_KHR_deferred_host_operations (features accelerationStructure and rayQuery) when the
    // chosen device supports them; ignored (logged) otherwise. Never affects the device choice.
    bool enableRayTracing = true;
};

// Instance, surface, physical device, logical device and the single universal queue.
// Required (device rejected otherwise) and enabled features:
//   Vulkan 1.0: shaderInt64, shaderInt16, shaderStorageImageReadWithoutFormat,
//               shaderStorageImageWriteWithoutFormat
//   Vulkan 1.2: bufferDeviceAddress, descriptorIndexing, runtimeDescriptorArray,
//               descriptorBindingPartiallyBound, descriptorBindingSampledImageUpdateAfterBind,
//               descriptorBindingStorageImageUpdateAfterBind,
//               descriptorBindingUpdateUnusedWhilePending,
//               shaderSampledImageArrayNonUniformIndexing,
//               shaderStorageImageArrayNonUniformIndexing, scalarBlockLayout,
//               timelineSemaphore, hostQueryReset, shaderInt8, storageBuffer8BitAccess,
//               shaderBufferInt64Atomics (exact unique-voxel counting)
//   Vulkan 1.3: dynamicRendering, synchronization2, maintenance4
// VK_EXT_debug_utils is enabled whenever available (object names for tools such as
// RenderDoc); the validation layer and messenger only when validation is requested.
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
    // and their features (accelerationStructure, rayQuery) are supported by the device.
    bool rayTracingSupported() const { return m_rayTracingSupported; }
    // M11: supported and requested (ContextDesc::enableRayTracing): the extensions and
    // features are enabled on the device. Env var TV_NO_RT=1 forces false.
    bool rayTracingEnabled() const { return m_rayTracingEnabled; }
    // VkPhysicalDeviceAccelerationStructurePropertiesKHR::minAccelerationStructureScratchOffsetAlignment
    // (0 when not enabled).
    uint32_t accelScratchAlignment() const { return m_accelScratchAlignment; }
    // VkPhysicalDeviceAccelerationStructurePropertiesKHR::maxPrimitiveCount / maxInstanceCount
    // (0 when not enabled). buildBlasAabbs / buildTlas check their counts against these.
    uint64_t accelMaxPrimitiveCount() const { return m_accelMaxPrimitiveCount; }
    uint64_t accelMaxInstanceCount() const { return m_accelMaxInstanceCount; }
    // Why rayTracingEnabled() is false when it was requested or supported ("" otherwise, e.g.
    // while enabled). Also set when vkCreateDevice refused the RT extensions and the context was
    // recreated without them.
    const std::string& rayTracingDisabledReason() const { return m_rayTracingDisabledReason; }
    // Whether `--backend auto` should trace with the hardware backend on this device (the
    // user's measured/expected rule, docs/PLAN.md §1): rayTracingEnabled() and an NVIDIA RTX GPU
    // (vendor 0x10DE and "RTX" in the device name: Vulkan has no query for RT cores). Intel Arc,
    // AMD, GTX and software devices stay on compute until benchmarks say otherwise. `reason`
    // (optional) receives a short explanation for the log.
    bool prefersHardwareRt(std::string* reason = nullptr) const;

    void waitIdle() const;

    // Names a Vulkan object for debuggers; no-op when VK_EXT_debug_utils is unavailable
    // or name is null.
    void setDebugName(VkObjectType type, uint64_t handle, const char* name) const;
    template <typename T>
    void setDebugName(VkObjectType type, T handle, const char* name) const {
        setDebugName(type, reinterpret_cast<uint64_t>(handle), name);
    }

    // Timestamp support for the universal queue family (validBits == 0 means unsupported).
    uint32_t timestampValidBits() const { return m_timestampValidBits; }
    float timestampPeriodNs() const { return m_properties.limits.timestampPeriod; }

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
    bool m_rayTracingEnabled = false;
    std::string m_rayTracingDisabledReason;
    uint32_t m_accelScratchAlignment = 0;
    uint64_t m_accelMaxPrimitiveCount = 0;
    uint64_t m_accelMaxInstanceCount = 0;
    bool m_validationActive = false;
    bool m_debugUtils = false;
    uint32_t m_timestampValidBits = 0;
};

} // namespace tv
