#include "platform/window.hpp"

#include <GLFW/glfw3.h>

#include <cstdint>

#include "core/log.hpp"

namespace tv {
namespace {

void glfwErrorCallback(int code, const char* description) {
    TV_LOG_ERROR("GLFW error %d: %s", code, description ? description : "(no description)");
}

} // namespace

Window::Window(const WindowDesc& desc) {
    glfwSetErrorCallback(glfwErrorCallback);
    if (glfwInit() != GLFW_TRUE)
        TV_FATAL("glfwInit failed");
    if (glfwVulkanSupported() != GLFW_TRUE)
        TV_FATAL("GLFW reports that Vulkan is not supported on this system");

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);
    m_window = glfwCreateWindow(desc.width, desc.height, desc.title, nullptr, nullptr);
    if (!m_window)
        TV_FATAL("glfwCreateWindow failed (%dx%d)", desc.width, desc.height);

    glfwSetWindowUserPointer(m_window, this);
    // Captureless lambda inside a member function, so it may set the private m_resized flag.
    glfwSetFramebufferSizeCallback(m_window, [](GLFWwindow* window, int, int) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(window));
        if (self)
            self->m_resized = true;
    });

    // Escape requests a clean shutdown, same as closing the window.
    glfwSetKeyCallback(m_window, [](GLFWwindow* window, int key, int, int action, int) {
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS)
            glfwSetWindowShouldClose(window, GLFW_TRUE);
    });
}

Window::~Window() {
    if (m_window)
        glfwDestroyWindow(m_window);
    glfwTerminate();
}

bool Window::shouldClose() const {
    return glfwWindowShouldClose(m_window) != 0;
}

void Window::pollEvents() {
    glfwPollEvents();
}

void Window::waitWhileMinimized() {
    int width = 0;
    int height = 0;
    framebufferSize(width, height);
    while ((width == 0 || height == 0) && !glfwWindowShouldClose(m_window)) {
        glfwWaitEvents();
        framebufferSize(width, height);
    }
}

void Window::framebufferSize(int& width, int& height) const {
    glfwGetFramebufferSize(m_window, &width, &height);
}

bool Window::consumeResized() {
    const bool resized = m_resized;
    m_resized = false;
    return resized;
}

std::vector<const char*> Window::requiredInstanceExtensions() const {
    // Vulkan support was already verified by the constructor.
    uint32_t count = 0;
    const char** extensions = glfwGetRequiredInstanceExtensions(&count);
    if (!extensions)
        TV_FATAL("glfwGetRequiredInstanceExtensions returned no extensions");
    return std::vector<const char*>(extensions, extensions + count);
}

VkSurfaceKHR Window::createSurface(VkInstance instance) const {
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    TV_VK_CHECK(glfwCreateWindowSurface(instance, m_window, nullptr, &surface));
    return surface;
}

} // namespace tv
