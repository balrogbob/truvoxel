#version 460

#extension GL_GOOGLE_include_directive : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

// Tone maps the HDR target and composites the debug text overlay. The swapchain is an sRGB format,
// so the output is linear and the hardware performs the encoding.

#extension GL_GOOGLE_include_directive : require
#include "common/bindless.glsl"
#include "common/debug_text.glsl"

layout(location = 0) in vec2 inUV;
layout(location = 0) out vec4 outColor;

// Must match the C++ struct PresentPush in src/app/app.cpp (24 bytes; textCells at offset 8).
layout(push_constant, std430) uniform PushConstants {
    uint hdrTexture;     // index into tvTextures2D[]
    uint samplerIndex;   // index into tvSamplers[] (LinearClamp)
    uint64_t textCells;  // device address of the TvTextCells grid for this frame slot
    float exposure;
    uint showText;       // non-zero: composite the overlay
} pc;

// Narkowicz fit of the ACES filmic curve (input and output linear).
vec3 acesFitted(vec3 x) {
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 hdr = tvSample2D(pc.hdrTexture, pc.samplerIndex, inUV).rgb;
    vec3 colour = acesFitted(hdr * pc.exposure);

    if (pc.showText != 0u) {
        // Premultiplied overlay: result = overlay + (1 - overlay.a) * scene.
        vec4 text = tvDebugText(pc.textCells, uvec2(gl_FragCoord.xy));
        colour = text.rgb + (1.0 - text.a) * colour;
    }
    outColor = vec4(colour, 1.0);
}
