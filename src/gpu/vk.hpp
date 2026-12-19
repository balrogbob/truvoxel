#pragma once
// Single include for Vulkan in the engine. volk provides the function pointers
// (VK_NO_PROTOTYPES is defined by the build), so never include <vulkan/vulkan.h> directly.
#include <volk.h>

#include "core/log.hpp"

namespace tv {
const char* vkResultString(VkResult result);
} // namespace tv

// Aborts with file/line and the VkResult name if expr does not return VK_SUCCESS.
#define TV_VK_CHECK(expr)                                                              \
    do {                                                                               \
        VkResult tv_vk_check_result_ = (expr);                                         \
        if (tv_vk_check_result_ != VK_SUCCESS)                                         \
            ::tv::fatal(__FILE__, __LINE__, "%s failed: %s", #expr,                    \
                        ::tv::vkResultString(tv_vk_check_result_));                    \
    } while (0)
