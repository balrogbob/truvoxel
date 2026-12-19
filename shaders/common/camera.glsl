// Primary ray generation. Must match tv::cameraRay in src/render/camera.cpp operation for
// operation; `precise` stops the compiler from fusing multiply-adds and only (correctly
// rounded) multiplications and additions are used, so the GPU rays equal the CPU rays
// bit for bit (render/traversal_check compares them).
#ifndef TV_CAMERA_GLSL
#define TV_CAMERA_GLSL

#include "common/gpu_types.glsl"

void tvCameraRay(TvFrameUniforms f, uvec2 pixel, out vec3 origin, out vec3 dir) {
    precise float ndcX = (((float(pixel.x) + 0.5) + f.jitterX) * f.invWidth) * 2.0 - 1.0;
    precise float ndcY = 1.0 - (((float(pixel.y) + 0.5) + f.jitterY) * f.invHeight) * 2.0;
    precise float sx = ndcX * f.tanHalfFovY * f.aspect;
    precise float sy = ndcY * f.tanHalfFovY;
    precise vec3 d = f.cameraForward + f.cameraRight * sx + f.cameraUp * sy;
    origin = f.cameraPosition;
    dir = d;
}

#endif // TV_CAMERA_GLSL
