#version 460

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

// Must match the C++ struct { float time; float aspect; float pad[2]; } (16 bytes).
layout(push_constant) uniform PushConstants {
    float time;
    float aspect;
    float pad0;
    float pad1;
} pc;

void main() {
    // Dark blue base (the clear colour) with a slightly lighter band toward the top.
    const vec3 bottom = vec3(0.02, 0.03, 0.08);
    const vec3 top    = vec3(0.07, 0.10, 0.20);

    float height = 1.0 - inUV.y;             // 0 at bottom, 1 at top
    float pulse = 0.5 + 0.5 * sin(pc.time * 0.6);
    float t = clamp(height, 0.0, 1.0);
    t = t * (0.85 + 0.15 * pulse);           // slow breathing of the upper light

    // Very subtle horizontal falloff, scaled by aspect ratio so it stays round-ish.
    float x = (inUV.x - 0.5) * pc.aspect * 0.5;
    float vignette = 1.0 - 0.15 * clamp(x * x, 0.0, 1.0);

    // Linear space: the swapchain format is sRGB, so the hardware performs the encoding.
    vec3 color = mix(bottom, top, t) * vignette;
    outColor = vec4(clamp(color, 0.0, 1.0), 1.0);
}
