// Fly camera, primary ray generation and --camera parsing. Ray generation must match
// shaders/common/camera.glsl operation for operation (no reassociation, no FMA).
#include "render/camera.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "core/log.hpp"

namespace tv {

namespace {

constexpr float kMaxPitch = 1.55f;
constexpr float kPi = 3.14159265358979323846f;
constexpr float kMouseSensitivity = 0.003f;
constexpr vec3 kWorldUp{0.0f, 1.0f, 0.0f};

} // namespace

vec3 Camera::forward() const {
    const float cp = std::cos(pitch);
    return vec3(cp * std::sin(yaw), std::sin(pitch), cp * std::cos(yaw));
}

vec3 Camera::right() const { return normalize(cross(forward(), kWorldUp)); }

vec3 Camera::up() const {
    const vec3 r = right();
    return cross(r, forward());
}

void fillCameraUniforms(const Camera& camera, uint32_t width, uint32_t height, FrameUniforms& out) {
    TV_ASSERT(width > 0 && height > 0, "render size %ux%u", width, height);
    out.cameraPosition = camera.position;
    out.cameraForward = camera.forward();
    out.cameraRight = camera.right();
    out.cameraUp = camera.up();
    out.tanHalfFovY = std::tan(0.5f * camera.verticalFov);
    out.aspect = static_cast<float>(width) / static_cast<float>(height);
    out.width = width;
    out.height = height;
    out.invWidth = 1.0f / static_cast<float>(width);
    out.invHeight = 1.0f / static_cast<float>(height);
}

voxel::Ray cameraRay(const FrameUniforms& frame, uint32_t px, uint32_t py) {
    // Jitter (TAA) moves the sample inside the pixel; the pixel centre is at +0.5.
    const float ndcX =
        (((static_cast<float>(px) + 0.5f) + frame.jitterX) * frame.invWidth) * 2.0f - 1.0f;
    const float ndcY =
        1.0f - (((static_cast<float>(py) + 0.5f) + frame.jitterY) * frame.invHeight) * 2.0f;
    const float sx = ndcX * frame.tanHalfFovY * frame.aspect;
    const float sy = ndcY * frame.tanHalfFovY;
    const vec3 d = (frame.cameraForward + frame.cameraRight * sx) + frame.cameraUp * sy;
    return voxel::Ray{frame.cameraPosition, d};
}

void updateFlyCamera(Camera& camera, const FlyInput& input, float dt, float speed) {
    float scale = 1.0f;
    if (input.fast)
        scale = 10.0f;
    else if (input.slow)
        scale = 0.1f;
    const float step = dt * speed * scale;

    // Horizontal input is a vector of length <= 1, so diagonals are not faster.
    float mf = std::clamp(input.moveForward, -1.0f, 1.0f);
    float mr = std::clamp(input.moveRight, -1.0f, 1.0f);
    const float horizontal = std::sqrt(mf * mf + mr * mr);
    if (horizontal > 1.0f) {
        mf /= horizontal;
        mr /= horizontal;
    }
    const float mu = std::clamp(input.moveUp, -1.0f, 1.0f);
    const vec3 f = camera.forward();
    const vec3 r = camera.right();
    const vec3 move = f * mf + r * mr + kWorldUp * mu;
    camera.position = camera.position + move * step;

    camera.yaw -= input.lookDeltaX * kMouseSensitivity;
    camera.pitch -= input.lookDeltaY * kMouseSensitivity;
    camera.pitch = std::clamp(camera.pitch, -kMaxPitch, kMaxPitch);
}

bool parseCamera(const char* text, Camera& out) {
    if (text == nullptr)
        return false;
    float v[5] = {};
    const char* p = text;
    for (int i = 0; i < 5; ++i) {
        while (*p == ' ' || *p == '\t')
            ++p;
        char* end = nullptr;
        const float value = std::strtof(p, &end);
        if (end == p || !std::isfinite(value))
            return false;
        v[i] = value;
        p = end;
        while (*p == ' ' || *p == '\t')
            ++p;
        if (i < 4) {
            if (*p != ',')
                return false;
            ++p;
        }
    }
    if (*p != '\0')
        return false;

    constexpr float kDegToRad = kPi / 180.0f;
    out.position = vec3(v[0], v[1], v[2]);
    out.yaw = v[3] * kDegToRad;
    out.pitch = std::clamp(v[4] * kDegToRad, -kMaxPitch, kMaxPitch);
    return true;
}

} // namespace tv
