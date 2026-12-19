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

// Single source of truth for the required (and enabled) device features; keep in step with
// the list in context.hpp. X(object, name) is applied to each feature.
#define TV_FEATURES_10(X, o)                                                                       \
    X(o, shaderInt64)                                                                              \
    X(o, shaderInt16)                                                                              \
    X(o, shaderStorageImageReadWithoutFormat)                                                      \
    X(o, shaderStorageImageWriteWithoutFormat)
#define TV_FEATURES_12(X, o)                                                                       \
    X(o, bufferDeviceAddress)                                                                      \
    X(o, descriptorIndexing)                                                                       \
    X(o, runtimeDescriptorArray)                                                                   \
    X(o, descriptorBindingPartiallyBound)                                                          \
    X(o, descriptorBindingSampledImageUpdateAfterBind)                                             \
    X(o, descriptorBindingStorageImageUpdateAfterBind)                                             \
    X(o, descriptorBindingUpdateUnusedWhilePending)                                                \
    X(o, shaderSampledImageArrayNonUniformIndexing)                                                \
    X(o, shaderStorageImageArrayNonUniformIndexing)                                                \
    X(o, scalarBlockLayout)                                                                        \
    X(o, timelineSemaphore)                                                                        \
    X(o, hostQueryReset)                                                                           \
    X(o, shaderInt8)                                                                               \
    X(o, storageBuffer8BitAccess)                                                                  \
    X(o, shaderBufferInt64Atomics)
#define TV_FEATURES_13(X, o)                                                                       \
    X(o, dynamicRendering)                                                                         \
    X(o, synchronization2)                                                                         \
    X(o, maintenance4)

#define TV_FEATURE_CHECK(o, name)                                                                  \
    if ((o).name == VK_FALSE) missing.push_back(#name);
#define TV_FEATURE_ENABLE(o, name) (o).name = VK_TRUE;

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
// Also reports that family's timestampValidBits (0 = no timestamp support).
bool findQueueFamily(VkPhysicalDevice device, VkSurfaceKHR surface, uint32_t& family, uint32_t& timestampBits) {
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
            timestampBits = props[i].timestampValidBits;
            return true;
        }
    }
    return false;
}

// Names of the required features the device does not support (empty = all present).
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
    TV_FEATURES_10(TV_FEATURE_CHECK, features2.features)
    TV_FEATURES_12(TV_FEATURE_CHECK, f12)
    TV_FEATURES_13(TV_FEATURE_CHECK, f13)
    return missing;
}

// Sets every required feature to VK_TRUE in the structures that will be passed to vkCreateDevice.
void enableRequiredFeatures(VkPhysicalDeviceFeatures2& features2, VkPhysicalDeviceVulkan12Features& f12,
                            VkPhysicalDeviceVulkan13Features& f13) {
    TV_FEATURES_10(TV_FEATURE_ENABLE, features2.features)
    TV_FEATURES_12(TV_FEATURE_ENABLE, f12)
    TV_FEATURES_13(TV_FEATURE_ENABLE, f13)
}

struct DeviceInfo {
    VkPhysicalDevice handle = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    uint32_t queueFamily = 0;
    uint32_t timestampValidBits = 0;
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
    if (!findQueueFamily(device, surface, info.queueFamily, info.timestampValidBits)) {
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

#undef TV_FEATURE_ENABLE
#undef TV_FEATURE_CHECK
#undef TV_FEATURES_13
#undef TV_FEATURES_12
#undef TV_FEATURES_10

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

    // Instance extensions and layers. VK_EXT_debug_utils is always enabled when available;
    // the validation layer and the messenger only when validation is requested.
    const std::vector<VkExtensionProperties> availableExtensions = enumerateInstanceExtensions();
    const std::vector<VkLayerProperties> availableLayers = enumerateInstanceLayers();

    std::vector<const char*> extensions = window.requiredInstanceExtensions();
    std::vector<const char*> layers;
    const bool debugUtilsAvailable = hasName(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debugUtilsAvailable && !containsName(extensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME)) {
        extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }
    m_debugUtils = debugUtilsAvailable;
    if (desc.enableValidation) {
        if (hasLayer(availableLayers, kValidationLayerName)) {
            layers.push_back(kValidationLayerName);
        } else {
            TV_LOG_WARN("%s not installed; continuing without validation layers", kValidationLayerName);
        }
    }
    const bool useMessenger = desc.enableValidation && debugUtilsAvailable;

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
    instanceInfo.pNext = useMessenger ? &messengerInfo : nullptr;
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

    if (useMessenger) {
        TV_VK_CHECK(vkCreateDebugUtilsMessengerEXT(m_instance, &messengerInfo, nullptr, &m_messenger));
    }

    // Validation counts are meaningful only if the layer and the messenger both came up.
    const bool layerEnabled = !layers.empty();
    m_validationActive = desc.enableValidation && layerEnabled && m_messenger != VK_NULL_HANDLE;
    if (desc.enableValidation && !m_validationActive) {
        std::string missing;
        if (!layerEnabled) missing = kValidationLayerName;
        if (!debugUtilsAvailable) {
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
                 "and every feature listed in context.hpp (see device list above)");
    }

    const DeviceInfo& picked = infos[chosen];
    m_physicalDevice = picked.handle;
    m_queueFamily = picked.queueFamily;
    m_timestampValidBits = picked.timestampValidBits;
    m_properties = picked.props;
    TV_LOG_INFO("selected GPU: \"%s\" (%s), Vulkan %s, driver %s", m_properties.deviceName,
                deviceTypeName(m_properties.deviceType), versionString(m_properties.apiVersion).c_str(),
                versionString(m_properties.driverVersion).c_str());
    TV_LOG_INFO("timestamps: queue family %u validBits=%u%s, period %.3f ns", m_queueFamily, m_timestampValidBits,
                m_timestampValidBits == 0 ? " (unsupported)" : "",
                static_cast<double>(m_properties.limits.timestampPeriod));

    // Ray tracing (M11). Supported = the three extensions plus their features are present.
    // Enabled = supported, requested by the ContextDesc and not disabled by TV_NO_RT. The device
    // choice above never looks at any of this.
    const std::vector<VkExtensionProperties> deviceExtensions = enumerateDeviceExtensions(m_physicalDevice);
    const bool rtExtensions = hasName(deviceExtensions, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                              hasName(deviceExtensions, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
                              hasName(deviceExtensions, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
    bool rtFeatures = false;
    if (rtExtensions) {
        VkPhysicalDeviceRayQueryFeaturesKHR rayQueryQuery{};
        rayQueryQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR accelQuery{};
        accelQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        accelQuery.pNext = &rayQueryQuery;
        VkPhysicalDeviceFeatures2 query2{};
        query2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        query2.pNext = &accelQuery;
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &query2);
        rtFeatures = accelQuery.accelerationStructure == VK_TRUE && rayQueryQuery.rayQuery == VK_TRUE;
    }
    m_rayTracingSupported = rtExtensions && rtFeatures;

    const char* noRt = std::getenv("TV_NO_RT");
    const bool disabledByEnv = noRt != nullptr && *noRt != '\0' && std::strcmp(noRt, "0") != 0;
    m_rayTracingEnabled = m_rayTracingSupported && desc.enableRayTracing && !disabledByEnv;
    if (!m_rayTracingEnabled) {
        m_rayTracingDisabledReason = disabledByEnv              ? "disabled by TV_NO_RT"
                                     : !desc.enableRayTracing   ? "not requested"
                                     : !rtExtensions            ? "extensions missing"
                                     : !rtFeatures              ? "features missing"
                                                                : "unknown";
    }
    if (m_rayTracingEnabled) {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR accelProps{};
        accelProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &accelProps;
        vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);
        m_accelScratchAlignment = static_cast<uint32_t>(accelProps.minAccelerationStructureScratchOffsetAlignment);
        m_accelMaxPrimitiveCount = accelProps.maxPrimitiveCount;
        m_accelMaxInstanceCount = accelProps.maxInstanceCount;
    }

    // Creates the logical device: one universal queue, exactly the required features, and with
    // withRayTracing the RT extensions and feature structs. The pNext chain built here is
    // features2 -> 1.3 -> 1.2 -> acceleration -> ray query; every structure is local to this call,
    // so enabled12.pNext is null on entry (asserted below) and the chain is only extended here.
    auto createDevice = [&](bool withRayTracing) -> VkResult {
        const float queuePriority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = m_queueFamily;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &queuePriority;

        VkPhysicalDeviceVulkan13Features enabled13{};
        enabled13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features enabled12{};
        enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        enabled13.pNext = &enabled12;

        VkPhysicalDeviceFeatures2 features2{};
        features2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        features2.pNext = &enabled13;
        enableRequiredFeatures(features2, enabled12, enabled13);

        std::vector<const char*> deviceExtensionNames = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR enabledAccel{};
        enabledAccel.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR enabledRayQuery{};
        enabledRayQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        if (withRayTracing) {
            deviceExtensionNames.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
            deviceExtensionNames.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
            deviceExtensionNames.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
            enabledAccel.accelerationStructure = VK_TRUE;
            enabledAccel.pNext = &enabledRayQuery;
            enabledRayQuery.rayQuery = VK_TRUE;
            TV_ASSERT(enabled12.pNext == nullptr, "enabled12.pNext must be free before the RT chain");
            enabled12.pNext = &enabledAccel;
        }

        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.pNext = &features2;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        deviceInfo.enabledExtensionCount = static_cast<uint32_t>(deviceExtensionNames.size());
        deviceInfo.ppEnabledExtensionNames = deviceExtensionNames.data();
        return vkCreateDevice(m_physicalDevice, &deviceInfo, nullptr, &m_device);
    };

    VkResult result = createDevice(m_rayTracingEnabled);
    if (result != VK_SUCCESS && m_rayTracingEnabled) {
        // Some drivers advertise the RT extensions but refuse them at device creation. Retry once
        // without them; the rest of the context does not depend on RT.
        TV_LOG_WARN("vkCreateDevice with ray tracing failed (%s); retrying without ray tracing",
                    vkResultString(result));
        m_rayTracingEnabled = false;
        m_accelScratchAlignment = 0;
        m_accelMaxPrimitiveCount = 0;
        m_accelMaxInstanceCount = 0;
        m_rayTracingDisabledReason = std::string("vkCreateDevice refused ray tracing (") +
                                     vkResultString(result) + ")";
        m_device = VK_NULL_HANDLE; // a failed create does not define the handle
        result = createDevice(false);
    }
    TV_VK_CHECK(result);
    volkLoadDevice(m_device);
    vkGetDeviceQueue(m_device, m_queueFamily, 0, &m_queue);

    if (m_rayTracingEnabled) {
        TV_LOG_INFO("ray tracing: ENABLED (VK_KHR_acceleration_structure + VK_KHR_ray_query, scratch alignment %u, "
                    "max primitives %llu, max instances %llu)",
                    m_accelScratchAlignment, static_cast<unsigned long long>(m_accelMaxPrimitiveCount),
                    static_cast<unsigned long long>(m_accelMaxInstanceCount));
    } else {
        TV_LOG_INFO("ray tracing: disabled (%s)", m_rayTracingDisabledReason.c_str());
    }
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

void Context::setDebugName(VkObjectType type, uint64_t handle, const char* name) const {
    if (!m_debugUtils || name == nullptr || handle == 0 || m_device == VK_NULL_HANDLE) return;
    VkDebugUtilsObjectNameInfoEXT info{};
    info.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT;
    info.objectType = type;
    info.objectHandle = handle;
    info.pObjectName = name;
    (void)vkSetDebugUtilsObjectNameEXT(m_device, &info);
}

bool Context::prefersHardwareRt(std::string* reason) const {
    auto say = [&](const char* text) {
        if (reason != nullptr)
            *reason = text;
    };
    if (!m_rayTracingEnabled) {
        say("hardware ray tracing is not available");
        return false;
    }
    const bool nvidia = m_properties.vendorID == 0x10DEu;
    const bool rtx = std::strstr(m_properties.deviceName, "RTX") != nullptr;
    if (nvidia && rtx) {
        say("NVIDIA RTX GPU");
        return true;
    }
    say("not an NVIDIA RTX GPU: compute until a benchmark shows hw faster");
    return false;
}

} // namespace tv
