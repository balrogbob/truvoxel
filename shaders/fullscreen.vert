#version 460

// Fullscreen triangle generated from gl_VertexIndex; no vertex buffer needed.
// Clip-space positions (-1,-1), (3,-1), (-1,3) cover the viewport. The uv output is
// (0,0), (2,0), (0,2), so the visible part of the screen maps to uv in [0,1].
// uv (0,0) is the top-left of the screen (Vulkan clip space has +y pointing down).

layout(location = 0) out vec2 outUV;

void main() {
    vec2 uv = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
    outUV = uv;
    gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
