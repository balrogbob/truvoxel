#include "platform/window.hpp"

#include <GLFW/glfw3.h>

#include <cstdint>

#include "core/log.hpp"

namespace tv {
namespace {

constexpr size_t kKeyCount = static_cast<size_t>(Key::Count);

void glfwErrorCallback(int code, const char* description) {
    TV_LOG_ERROR("GLFW error %d: %s", code, description ? description : "(no description)");
}

// GLFW key code for each Key (GLFW_KEY_UNKNOWN for none).
int glfwKeyFor(Key key) {
    switch (key) {
    case Key::W: return GLFW_KEY_W;
    case Key::A: return GLFW_KEY_A;
    case Key::S: return GLFW_KEY_S;
    case Key::D: return GLFW_KEY_D;
    case Key::Q: return GLFW_KEY_Q;
    case Key::E: return GLFW_KEY_E;
    case Key::Shift: return GLFW_KEY_LEFT_SHIFT;
    case Key::Ctrl: return GLFW_KEY_LEFT_CONTROL;
    case Key::Space: return GLFW_KEY_SPACE;
    case Key::Tab: return GLFW_KEY_TAB;
    case Key::Num1: return GLFW_KEY_1;
    case Key::Num2: return GLFW_KEY_2;
    case Key::Num3: return GLFW_KEY_3;
    case Key::Num4: return GLFW_KEY_4;
    case Key::Num5: return GLFW_KEY_5;
    case Key::Num6: return GLFW_KEY_6;
    case Key::Num7: return GLFW_KEY_7;
    case Key::Num8: return GLFW_KEY_8;
    case Key::Num9: return GLFW_KEY_9;
    case Key::Num0: return GLFW_KEY_0;
    case Key::F1: return GLFW_KEY_F1;
    case Key::F2: return GLFW_KEY_F2;
    case Key::F12: return GLFW_KEY_F12;
    case Key::F5: return GLFW_KEY_F5;
    case Key::F6: return GLFW_KEY_F6;
    case Key::F7: return GLFW_KEY_F7;
    case Key::F8: return GLFW_KEY_F8;
    case Key::F9: return GLFW_KEY_F9;
    case Key::O: return GLFW_KEY_O;
    case Key::P: return GLFW_KEY_P;
    case Key::B: return GLFW_KEY_B;
    case Key::Count: break;
    }
    return GLFW_KEY_UNKNOWN;
}

// Second GLFW key code that also means the key (the right Shift / Ctrl), else GLFW_KEY_UNKNOWN.
int glfwAltKeyFor(Key key) {
    switch (key) {
    case Key::Shift: return GLFW_KEY_RIGHT_SHIFT;
    case Key::Ctrl: return GLFW_KEY_RIGHT_CONTROL;
    default: break;
    }
    return GLFW_KEY_UNKNOWN;
}

// The Key a GLFW key code belongs to, or Key::Count when the app does not read it.
Key keyFromGlfw(int code) {
    if (code == GLFW_KEY_UNKNOWN) return Key::Count;
    for (size_t i = 0; i < kKeyCount; ++i) {
        const Key key = static_cast<Key>(i);
        if (glfwKeyFor(key) == code || glfwAltKeyFor(key) == code) return key;
    }
    return Key::Count;
}

// Cursor capture for mouse look. Raw motion is only switched on while the cursor is disabled,
// and switched off before the cursor is shown again.
void setCursorCapture(GLFWwindow* window, bool capture) {
    if (capture) {
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
        if (glfwRawMouseMotionSupported() == GLFW_TRUE)
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_TRUE);
    } else {
        if (glfwRawMouseMotionSupported() == GLFW_TRUE)
            glfwSetInputMode(window, GLFW_RAW_MOUSE_MOTION, GLFW_FALSE);
        glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
    }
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

    // Escape releases the mouse capture when captured, else requests a clean shutdown, same as
    // closing the window. Presses of the keys the app reads are latched here, so a press between
    // two frames is not lost.
    glfwSetKeyCallback(m_window, [](GLFWwindow* window, int key, int, int action, int) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(window));
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
            if (self && self->m_captured)
                self->setCapture(false);
            else
                glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
        if (!self || action != GLFW_PRESS)
            return;
        const Key mapped = keyFromGlfw(key);
        if (mapped != Key::Count)
            self->m_pressLatch[static_cast<size_t>(mapped)] = true;
    });

    // A left or right click while the cursor is free captures it. That click is consumed: the
    // button reads as up until it is released (mouseDown). Releasing any button clears that.
    glfwSetMouseButtonCallback(m_window, [](GLFWwindow* window, int button, int action, int) {
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(window));
        if (!self)
            return;
        size_t index = 0;
        if (button == GLFW_MOUSE_BUTTON_LEFT)
            index = static_cast<size_t>(MouseButton::Left);
        else if (button == GLFW_MOUSE_BUTTON_RIGHT)
            index = static_cast<size_t>(MouseButton::Right);
        else
            return;
        if (action == GLFW_RELEASE) {
            self->m_consumed[index] = false;
        } else if (action == GLFW_PRESS && !self->m_captured) {
            self->m_consumed[index] = true;
            self->setCapture(true);
        }
    });

    // Losing focus releases the mouse capture, so the cursor is never stuck hidden.
    glfwSetWindowFocusCallback(m_window, [](GLFWwindow* window, int focused) {
        if (focused == GLFW_TRUE)
            return;
        auto* self = static_cast<Window*>(glfwGetWindowUserPointer(window));
        if (!self)
            return;
        self->setCapture(false);
        self->m_accumDx = 0.0f;
        self->m_accumDy = 0.0f;
        // A release may be missed while unfocused; the next click starts clean.
        self->m_consumed[0] = false;
        self->m_consumed[1] = false;
    });
}

void Window::setCapture(bool capture) {
    if (capture == m_captured)
        return;
    m_captured = capture;
    setCursorCapture(m_window, capture);
    // The reference position is taken at the next pollEvents (some platforms still report
    // the pre-capture position right after the mode switch), so the first delta is no jump.
    m_resyncCursor = capture;
}

bool Window::mouseCaptured() const {
    return m_captured;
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

    // Held state is read now. Presses come from the key callback (m_pressLatch).
    for (size_t i = 0; i < kKeyCount; ++i) {
        const Key key = static_cast<Key>(i);
        const int code = glfwKeyFor(key);
        const int alt = glfwAltKeyFor(key);
        const bool down = (code != GLFW_KEY_UNKNOWN && glfwGetKey(m_window, code) == GLFW_PRESS) ||
                          (alt != GLFW_KEY_UNKNOWN && glfwGetKey(m_window, alt) == GLFW_PRESS);
        m_keyDown[i] = down;
    }

    // While captured, cursor movement is mouse look, accumulated until beginFrameInput().
    if (m_captured) {
        double x = 0.0;
        double y = 0.0;
        glfwGetCursorPos(m_window, &x, &y);
        if (m_resyncCursor) {
            m_resyncCursor = false;
            m_lastCursorX = x;
            m_lastCursorY = y;
        }
        m_accumDx += static_cast<float>(x - m_lastCursorX);
        m_accumDy += static_cast<float>(y - m_lastCursorY);
        m_lastCursorX = x;
        m_lastCursorY = y;
    }
}

void Window::beginFrameInput() {
    for (size_t i = 0; i < kKeyCount; ++i) {
        m_keyPressed[i] = m_pressLatch[i];
        m_pressLatch[i] = false;
    }
    m_mouseDx = m_accumDx;
    m_mouseDy = m_accumDy;
    m_accumDx = 0.0f;
    m_accumDy = 0.0f;
}

bool Window::keyDown(Key key) const {
    return m_keyDown[static_cast<size_t>(key)];
}

bool Window::keyPressed(Key key) const {
    return m_keyPressed[static_cast<size_t>(key)];
}

bool Window::mouseDown(MouseButton button) const {
    if (m_consumed[static_cast<size_t>(button)])
        return false;
    const int code = button == MouseButton::Left ? GLFW_MOUSE_BUTTON_LEFT : GLFW_MOUSE_BUTTON_RIGHT;
    return glfwGetMouseButton(m_window, code) == GLFW_PRESS;
}

void Window::mouseDelta(float& dx, float& dy) const {
    dx = m_mouseDx;
    dy = m_mouseDy;
}

void Window::setTitle(const char* title) {
    glfwSetWindowTitle(m_window, title);
}

void Window::waitEventsTimeout(double seconds) {
    glfwWaitEventsTimeout(seconds);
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
