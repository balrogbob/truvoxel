#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpu/vk.hpp"

struct GLFWwindow;

namespace tv {

// Mouse buttons the app reads (Left: erase tool; Right: place tool). Mouse look uses the
// captured cursor (see Window::mouseCaptured), not a button.
enum class MouseButton : uint8_t { Left, Right };

// Keys the app reads. Escape is handled inside Window: it releases the mouse capture, or
// quits when the mouse is not captured.
enum class Key : uint8_t {
    W, A, S, D, Q, E, Shift, Ctrl, Space, Tab,
    Num1, Num2, Num3, Num4, Num5, Num6, Num7, Num8, Num9, Num0,
    F1, F2, F12, F5, F6, F7, F8, F9,
    O, P, B,
    Count
};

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
    // Waits up to `seconds` for events (used to avoid spinning while the swapchain cannot be
    // created).
    void waitEventsTimeout(double seconds);
    // Blocks (glfwWaitEvents) while the framebuffer is 0x0, e.g. minimized.
    void waitWhileMinimized();
    void framebufferSize(int& width, int& height) const;
    // Returns true once after each framebuffer resize, then resets.
    bool consumeResized();

    // Mouse capture (M8): a left or right click in the window while the cursor is free
    // captures it (GLFW_CURSOR_DISABLED, raw motion when supported); that click is consumed
    // (mouseDown reports the button only after it has been released and pressed again while
    // captured). While captured, all cursor movement is mouse look. Escape or losing focus
    // releases the capture (cursor shown and free); Escape while free quits.
    bool mouseCaptured() const;
    // Input. Key presses (GLFW key callback, PRESS events) and cursor movement while the
    // mouse is captured accumulate across
    // pollEvents() calls until beginFrameInput(), which snapshots them for keyPressed() and
    // mouseDelta() and starts a new accumulation. Call it once per rendered frame, before
    // reading input, so presses are never lost on slow or skipped frames. keyDown: held now
    // (either Shift / either Ctrl count). Losing focus releases the mouse capture.
    void beginFrameInput();
    bool keyDown(Key key) const;
    bool keyPressed(Key key) const;
    void mouseDelta(float& dx, float& dy) const;
    // Held now (polled; the state at the last pollEvents), except that the click which captured
    // the mouse reads as up until that button is released.
    bool mouseDown(MouseButton button) const;
    void setTitle(const char* title);

    // Instance extensions GLFW needs for surface creation. Fatal if Vulkan is unsupported.
    std::vector<const char*> requiredInstanceExtensions() const;
    VkSurfaceKHR createSurface(VkInstance instance) const;

    GLFWwindow* handle() const { return m_window; }

private:
    // Captures or releases the cursor; capturing resets the cursor position used for deltas.
    void setCapture(bool capture);

    GLFWwindow* m_window = nullptr;
    bool m_resized = false;
    bool m_keyDown[static_cast<size_t>(Key::Count)] = {};
    bool m_keyPressed[static_cast<size_t>(Key::Count)] = {};
    bool m_pressLatch[static_cast<size_t>(Key::Count)] = {};
    float m_accumDx = 0.0f, m_accumDy = 0.0f;
    double m_lastCursorX = 0.0, m_lastCursorY = 0.0;
    bool m_captured = false;              // cursor captured (GLFW_CURSOR_DISABLED): mouse look
    bool m_consumed[2] = {};              // per MouseButton: the capturing click, until released
    bool m_resyncCursor = false;          // take the look reference at the next pollEvents
    float m_mouseDx = 0.0f, m_mouseDy = 0.0f;
};

} // namespace tv
