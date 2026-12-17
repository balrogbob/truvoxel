#include "gpu/context.hpp"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/log.hpp"
#include "gpu/vk.hpp"
#include "platform/window.hpp"

namespace tv {
namespace {

std::atomic<uint32_t> g_validationErrors{0};
std::atomic<uint32_t> g_validationWarnings{0};

constexpr const char* kValidationLayerName = "VK_LAYER_KHRONOS_validation";

constexpr int kEnumerateAttempts = 8;

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
                                             VkDebugUtilsMessageTypeFlagsEXT types,
                                             const VkDebugUtilsMessengerCallbackDataEXT* data,
                                             void* /*userData*/) {
    const char* msg = (data != nullptr && data->pMessage != nullptr) ? data->pMessage : "(no message)";
    const bool isValidation = (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT) != 0;
    const char* tag = isValidation ? "validation"
                      : (types & VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT) != 0 ? "performance"
                                                                                       : "general";
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        if (isValidation) g_validationErrors.fetch_add(1, std::memory_order_relaxed);
        TV_LOG_ERROR("[%s] %s", tag, msg);
    } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
        if (isValidation) g_validationWarnings.fetch_add(1, std::memory_order_relaxed);
        TV_LOG_WARN("[%s] %s", tag, msg);
    }
    return VK_FALSE;
}

VkDebugUtilsMessengerCreateInfoEXT makeMessengerInfo() {
    VkDebugUtilsMessengerCreateInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                       VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = debugCallback;
    info.pUserData = nullptr;
    return info;
}

bool hasName(const std::vector<VkExtensionProperties>& props, const char* name) {
    for (const VkExtensionProperties& p : props) {
        if (std::strcmp(p.extensionName, name) == 0) return true;
    }
    return false;
}

bool hasLayer(const std::vector<VkLayerProperties>& props, const char* name) {
    for (const VkLayerProperties& p : props) {
        if (std::strcmp(p.layerName, name) == 0) return true;
    }
    return false;
}

bool containsName(const std::vector<const char*>& names, const char* name) {
    for (const char* n : names) {
        if (std::strcmp(n, name) == 0) return true;
    }
    return false;
}

// Two-call enumeration: query(&count, nullptr) then query(&count, data). If the count changed
// in between the driver returns VK_INCOMPLETE and the whole sequence is retried. Other
// errors are fatal. query has the signature (uint32_t*, T*) -> VkResult.
template <typename T, typename Query>
std::vector<T> enumerateAll(const char* what, Query query) {
    for (int attempt = 0; attempt < kEnumerateAttempts; ++attempt) {
        uint32_t count = 0;
        const VkResult countResult = query(&count, nullptr);
        if (countResult != VK_SUCCESS) TV_FATAL("%s failed: %s", what, vkResultString(countResult));
        std::vector<T> items(count);
        const VkResult result = query(&count, items.data());
        if (result == VK_SUCCESS) {
            items.resize(count);
            return items;
        }
        if (result != VK_INCOMPLETE) TV_FATAL("%s failed: %s", what, vkResultString(result));
    }
    TV_FATAL("%s kept returning VK_INCOMPLETE after %d attempts", what, kEnumerateAttempts);
}

std::vector<VkExtensionProperties> enumerateInstanceExtensions() {
    return enumerateAll<VkExtensionProperties>(
        "vkEnumerateInstanceExtensionProperties", [](uint32_t* count, VkExtensionProperties* data) {
            return vkEnumerateInstanceExtensionProperties(nullptr, count, data);
        });
}

std::vector<VkLayerProperties> enumerateInstanceLayers() {
    return enumerateAll<VkLayerProperties>("vkEnumerateInstanceLayerProperties",
                                           [](uint32_t* count, VkLayerProperties* data) {
                                               return vkEnumerateInstanceLayerProperties(count, data);
                                           });
}

std::vector<VkExtensionProperties> enumerateDeviceExtensions(VkPhysicalDevice device) {
    return enumerateAll<VkExtensionProperties>(
        "vkEnumerateDeviceExtensionProperties", [device](uint32_t* count, VkExtensionProperties* data) {
            return vkEnumerateDeviceExtensionProperties(device, nullptr, count, data);
        });
}

std::vector<VkPhysicalDevice> enumeratePhysicalDevices(VkInstance instance) {
    return enumerateAll<VkPhysicalDevice>("vkEnumeratePhysicalDevices",
                                          [instance](uint32_t* count, VkPhysicalDevice* data) {
                                              return vkEnumeratePhysicalDevices(instance, count, data);
                                          });
}

std::string versionString(uint32_t v) {
    return std::to_string(VK_API_VERSION_MAJOR(v)) + "." + std::to_string(VK_API_VERSION_MINOR(v)) + "." +
           std::to_string(VK_API_VERSION_PATCH(v));
}

const char* deviceTypeName(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "discrete";
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "integrated";
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "virtual";
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return "cpu";
    default: return "other";
    }
}

int deviceTypeScore(VkPhysicalDeviceType type) {
    switch (type) {
    case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return 4;
    case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return 3;
    case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return 2;
    case VK_PHYSICAL_DEVICE_TYPE_CPU: return 1;
    default: return 0;
    }
}

// Finds the first queue family with graphics + compute that can present to the surface.
bool findQueueFamily(VkPhysicalDevice device, VkSurfaceKHR surface, uint32_t& family) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, nullptr);
    std::vector<VkQueueFamilyProperties> props(count);
    vkGetPhysicalDeviceQueueFamilyProperties(device, &count, props.data());
    const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    for (uint32_t i = 0; i < count; ++i) {
        if ((props[i].queueFlags & required) != required) continue;
        VkBool32 presentSupport = VK_FALSE;
        TV_VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface, &presentSupport));
        if (presentSupport == VK_TRUE) {
            family = i;
            return true;
        }
    }
    return false;
}

// Names of the required Vulkan 1.2/1.3 features the device does not support (empty = all present).
std::vector<const char*> missingFeatures(VkPhysicalDevice device) {
    VkPhysicalDeviceVulkan13Features f13{};
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    VkPhysicalDeviceVulkan12Features f12{};
    f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f13.pNext = &f12;
    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &f13;
    vkGetPhysicalDeviceFeatures2(device, &features2);

    std::vector<const char*> missing;
    if (f13.dynamicRendering == VK_FALSE) missing.push_back("dynamicRendering");
    if (f13.synchronization2 == VK_FALSE) missing.push_back("synchronization2");
    if (f12.bufferDeviceAddress == VK_FALSE) missing.push_back("bufferDeviceAddress");
    if (f12.descriptorIndexing == VK_FALSE) missing.push_back("descriptorIndexing");
    if (f12.runtimeDescriptorArray == VK_FALSE) missing.push_back("runtimeDescriptorArray");
    if (f12.descriptorBindingPartiallyBound == VK_FALSE) missing.push_back("descriptorBindingPartiallyBound");
    if (f12.timelineSemaphore == VK_FALSE) missing.push_back("timelineSemaphore");
    return missing;
}

struct DeviceInfo {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    uint32_t queueFamily = 0;
    bool suitable = false;
    int score = 0;
    std::string reason; // why rejected (empty when suitable)
};

DeviceInfo inspectDevice(VkPhysicalDevice device, VkSurfaceKHR surface) {
    DeviceInfo info;
    info.handle = device;
    vkGetPhysicalDeviceProperties(device, &info.props);

    if (info.props.apiVersion < VK_API_VERSION_1_3) {
        info.reason = "Vulkan " + versionString(info.props.apiVersion) + " < 1.3";
        return info;
    }
    if (!hasName(enumerateDeviceExtensions(device), VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        info.reason = std::string("missing ") + VK_KHR_SWAPCHAIN_EXTENSION_NAME;
        return info;
    }
    if (!findQueueFamily(device, surface, info.queueFamily)) {
        info.reason = "no queue family with graphics+compute+present";
        return info;
    }
    const std::vector<const char*> missing = missingFeatures(device);
    if (!missing.empty()) {
        info.reason = "missing features:";
        for (const char* name : missing) {
            info.reason += " ";
            info.reason += name;
        }
        return info;
    }
    info.suitable = true;
    info.score = deviceTypeScore(info.props.deviceType);
    return info;
}

} // namespace

uint32_t Context::validationErrorCount() {
    return g_validationErrors.load(std::memory_order_relaxed);
}

uint32_t Context::validationWarningCount() {
    return g_validationWarnings.load(std::memory_order_relaxed);
}

Context::Context(const ContextDesc& desc, const Window& window) {
    // Loader and API version.
    if (volkInitialize() != VK_SUCCESS) TV_FATAL("Vulkan loader not found");
    if (!vkEnumerateInstanceVersion) TV_FATAL("Vulkan loader too old: vkEnumerateInstanceVersion missing (need 1.3)");
    uint32_t loaderVersion = 0;
    TV_VK_CHECK(vkEnumerateInstanceVersion(&loaderVersion));
    if (loaderVersion < VK_API_VERSION_1_3) {
        TV_FATAL("Vulkan loader supports %s; TruVoxel requires 1.3", versionString(loaderVersion).c_str());
    }

    // Instance extensions and layers.
    const std::vector<VkExtensionProperties> availableExtensions = enumerateInstanceExtensions();
    const std::vector<VkLayerProperties> availableLayers = enumerateInstanceLayers();

    std::vector<const char*> extensions = window.requiredInstanceExtensions();
    std::vector<const char*> layers;
    bool debugUtils = false;
    if (desc.enableValidation) {
        if (hasName(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
            debugUtils = true;
            if (!containsName(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
                extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
            }
        } else {
            TV_LOG_WARN("%s not available; validation messages will not be logged", VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        if (hasLayer(availableLayers, kValidationLayerName)) {
            layers.push_back(kValidationLayerName);
        } else {
            TV_LOG_WARN("%s not installed; continuing without validation layers", kValidationLayerName);
        }
    }

    // Messenger info is chained into instance creation so instance create/destroy are validated too.
    VkDebugUtilsMessengerCreateInfoEXT messengerInfo = makeMessengerInfo();

    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = desc.appName;
    appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.pEngineName = "TruVoxel";
    appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pNext = debugUtils ? &messengerInfo : nullptr;
    instanceInfo.pApplicationInfo = &appInfo;
    instanceInfo.enabledLayerCount = static_cast<uint32_t>(layers.size());
    instanceInfo.ppEnabledLayerNames = layers.empty() ? nullptr : layers.data();
    instanceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    instanceInfo.ppEnabledExtensionNames = extensions.empty() ? nullptr : extensions.data();
    const VkResult instanceResult = vkCreateInstance(&instanceInfo, nullptr, &m_instance);
    if (instanceResult == VK_ERROR_INCOMPATIBLE_DRIVER || instanceResult == VK_ERROR_EXTENSION_NOT_PRESENT) {
        TV_FATAL("vkCreateInstance failed: %s (no Vulkan 1.3 driver installed / surface extension missing; "
                 "install GPU drivers)",
                 vkResultString(instanceResult));
    }
    if (instanceResult != VK_SUCCESS) TV_FATAL("vkCreateInstance failed: %s", vkResultString(instanceResult));
    volkLoadInstance(m_instance);

    if (debugUtils) {
        TV_VK_CHECK(vkCreateDebugUtilsMessengerEXT(m_instance, &messengerInfo, nullptr, &m_messenger));
    }

    // Validation counts are meaningful only if the layer and the messenger both came up.
    const bool layerEnabled = !layers.empty();
    m_validationActive = desc.enableValidation && layerEnabled && m_messenger != VK_NULL_HANDLE;
    if (desc.enableValidation && !m_validationActive) {
        std::string missing;
        if (!layerEnabled) missing = kValidationLayerName;
        if (!debugUtils) {
            if (!missing.empty()) missing += ", ";
            missing += VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        }
        TV_LOG_WARN("validation requested but not active (missing: %s)", missing.c_str());
    }

    m_surface = window.createSurface(m_instance);

    // Physical device selection.
    const std::vector<VkPhysicalDevice> physicalDevices = enumeratePhysicalDevices(m_instance);
    if (physicalDevices.empty()) TV_FATAL("no Vulkan physical devices found");

    std::vector<DeviceInfo> infos;
    infos.reserve(physicalDevices.size());
    for (VkPhysicalDevice device : physicalDevices) infos.push_back(inspectDevice(device, m_surface));

    for (size_t i = 0; i < infos.size(); ++i) {
        const DeviceInfo& info = infos[i];
        const std::string verdict = info.suitable ? "suitable (score " + std::to_string(info.score) + ")"
                                                  : "rejected: " + info.reason;
        TV_LOG_INFO("device %zu: \"%s\" type=%s api=%s driver=%s -- %s", i, info.props.deviceName,
                    deviceTypeName(info.props.deviceType), versionString(info.props.apiVersion).c_str(),
                    versionString(info.props.driverVersion).c_str(), verdict.c_str());
    }

    const size_t none = infos.size();
    size_t chosen = none;
    if (const char* env = std::getenv("TV_DEVICE"); env != nullptr && *env != '\0') {
        errno = 0;
        char* end = nullptr;
        const unsigned long index = std::strtoul(env, &end, 10);
        if (end == env || *end != '\0' || errno == ERANGE || index >= infos.size()) {
            TV_FATAL("TV_DEVICE='%s' is not a valid device index (0..%zu)", env, infos.size() - 1);
        }
        const DeviceInfo& info = infos[static_cast<size_t>(index)];
        if (!info.suitable) {
            TV_FATAL("TV_DEVICE=%lu selects \"%s\", which is not suitable: %s", index, info.props.deviceName,
                     info.reason.c_str());
        }
        chosen = static_cast<size_t>(index);
        TV_LOG_INFO("TV_DEVICE=%lu override", index);
    } else {
        int bestScore = -1;
        for (size_t i = 0; i < infos.size(); ++i) {
            if (infos[i].suitable && infos[i].score > bestScore) {
                bestScore = infos[i].score;
                chosen = i;
            }
        }
    }
    if (chosen == none) {
        TV_FATAL("no suitable Vulkan device: need Vulkan 1.3, VK_KHR_swapchain, a graphics+compute+present queue "
                 "and dynamicRendering, synchronization2, bufferDeviceAddress, descriptorIndexing, "
                 "runtimeDescriptorArray, descriptorBindingPartiallyBound, timelineSemaphore (see device list above)");
    }

    const DeviceInfo& picked = infos[chosen];
    m_physicalDevice = picked.handle;
    m_queueFamily = picked.queueFamily;
    m_properties = picked.props;
    TV_LOG_INFO("selected GPU: \"%s\" (%s), Vulkan %s, driver %s", m_properties.deviceName,
                deviceTypeName(m_properties.deviceType), versionString(m_properties.apiVersion).c_str(),
                versionString(m_properties.driverVersion).c_str());

    // Ray tracing: detect only, not enabled.
    const std::vector<VkExtensionProperties> deviceExtensions = enumerateDeviceExtensions(m_physicalDevice);
    m_rayTracingSupported = hasName(deviceExtensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                            hasName(deviceExtensions, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                            hasName(deviceExtensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    TV_LOG_INFO("ray tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query): %s",
                m_rayTracingSupported ? "supported (not enabled)" : "not supported");

    // Logical device: one universal queue, exactly the required features.
    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = m_queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceVulkan13Features enabled13{};
    enabled13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    enabled13.dynamicRendering = VK_TRUE;
    enabled13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features enabled12{};
    enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabled12.bufferDeviceAddress = VK_TRUE;
    enabled12.descriptorIndexing = VK_TRUE;
    enabled12.runtimeDescriptorArray = VK_TRUE;
    enabled12.descriptorBindingPartiallyBound = VK_TRUE;
    enabled12.timelineSemaphore = VK_TRUE;
    enabled13.pNext = &enabled12;

    VkPhysicalDeviceFeatures2 features2{};
    features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    features2.pNext = &enabled13;

    const char* const requiredDeviceExtensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.pNext = &features2;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = 1;
    deviceInfo.ppEnabledExtensionNames = requiredDeviceExtensions;
    TV_VK_CHECK(vkCreateDevice(m_physicalDevice, &deviceInfo, nullptr, &m_device));
    volkLoadDevice(m_device);
    vkGetDeviceQueue(m_device, m_queueFamily, 0, &m_queue);
}

Context::~Context() {
    if (m_device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(m_device);
        vkDestroyDevice(m_device, nullptr);
    }
    if (m_surface != VK_NULL_HANDLE) vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
    if (m_messenger != VK_NULL_HANDLE) vkDestroyDebugUtilsMessengerEXT(m_instance, m_messenger, nullptr);
    if (m_instance != VK_NULL_HANDLE) vkDestroyInstance(m_instance, nullptr);
}

void Context::waitIdle() const {
    TV_VK_CHECK(vkDeviceWaitIdle(m_device));
}

} // namespace tv
