#pragma once
// Fly camera in tree space (voxel units, y up). CPU-only (no Vulkan).
#include <cstdint>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "voxel/raycast.hpp"

namespace tv {

struct Camera {
    vec3 position{0.0f, 0.0f, 0.0f};
    float yaw = 0.0f;              // radians; 0 looks towards +z, +pi/2 towards +x
    float pitch = 0.0f;            // radians, clamped to [-1.55, 1.55]; positive looks up
    float verticalFov = 1.0471976f;// radians (60 degrees)

    // forward = (cos(pitch) sin(yaw), sin(pitch), cos(pitch) cos(yaw));
    // right = normalize(cross(forward, (0,1,0))); up = cross(right, forward). All unit length.
    vec3 forward() const;
    vec3 right() const;
    vec3 up() const;
};

// Fills the camera fields of `out` (cameraPosition/Right/Up/Forward, tanHalfFovY, aspect,
// width, height, invWidth, invHeight) for a width x height render. Other fields are left
// unchanged.
void fillCameraUniforms(const Camera& camera, uint32_t width, uint32_t height, FrameUniforms& out);

// The primary ray of pixel (px, py) exactly as shaders/common/camera.glsl computes it (see
// gpu_types.hpp for the formula; same operation order, no fused multiply-add).
voxel::Ray cameraRay(const FrameUniforms& frame, uint32_t px, uint32_t py);

// Input for one frame of fly-camera movement.
struct FlyInput {
    float moveForward = 0.0f; // -1..1 (W/S)
    float moveRight = 0.0f;   // -1..1 (D/A)
    float moveUp = 0.0f;      // -1..1 (E/Q), along world y
    bool fast = false;        // Shift: 10x speed
    bool slow = false;        // Ctrl: 0.1x speed
    float lookDeltaX = 0.0f;  // mouse delta in pixels (right drag)
    float lookDeltaY = 0.0f;
};
// Moves `camera` by speed (voxels/second) * dt along its forward/right vectors and world up;
// mouse look: yaw -= dx * 0.003 (dragging right turns right: right() is -x at yaw 0 and
// increasing yaw turns towards +x), pitch -= dy * 0.003 (pitch clamped). Horizontal movement
// input is clamped to unit length (diagonals are not faster).
void updateFlyCamera(Camera& camera, const FlyInput& input, float dt, float speed);

// Parses "x,y,z,yawDegrees,pitchDegrees" (--camera). Returns false on malformed input.
bool parseCamera(const char* text, Camera& out);

} // namespace tv
