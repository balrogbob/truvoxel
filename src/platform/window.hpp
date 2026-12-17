#pragma once
#include <vector>

#include "gpu/vk.hpp"

struct GLFWwindow;

namespace tv {

struct WindowDesc {
    const char* title = "TruVoxel";
    int width = 1280;
    int height = 720;
};

// GLFW window. Owns glfwInit/glfwTerminate (only one Window may exist at a time).
class Window {
public:
    explicit Window(const WindowDesc& desc);
    ~Window();
    Window(const Window&) = delete;
    Window& operator=(const Window&) = delete;

    bool shouldClose() const;
    void pollEvents();
    // Blocks (glfwWaitEvents) while the framebuffer is 0x0, e.g. minimized.
    void waitWhileMinimized();
    void framebufferSize(int& width, int& height) const;
    // Returns true once after each framebuffer resize, then resets.
    bool consumeResized();

    // Instance extensions GLFW needs for surface creation. Fatal if Vulkan is unsupported.
    std::vector<const char*> requiredInstanceExtensions() const;
    VkSurfaceKHR createSurface(VkInstance instance) const;

    GLFWwindow* handle() const { return m_window; }

private:
    GLFWwindow* m_window = nullptr;
    bool m_resized = false;
};

} // namespace tv
