// Bindless descriptor set 0. Must match src/gpu/bindless.hpp.
//   binding 0: storage images   [kMaxStorageImages]  (layout GENERAL)      -> tvImages2D / tvImages3D / tvUImages2D
//   binding 1: sampled images   [kMaxSampledImages]  (layout SHADER_READ_ONLY_OPTIMAL) -> tvTextures2D / tvTextures3D
//   binding 2: immutable samplers [4]: LinearClamp, NearestClamp, LinearRepeat, NearestRepeat -> tvSamplers
// Bindings 0 and 1 are partially bound, so indices into unused slots are legal but must not be read.
// Buffers are not in the set: pass buffer device addresses through the push constants
// (TV_PUSH_CONSTANT_SIZE bytes, stage ALL).
#ifndef TV_BINDLESS_GLSL
#define TV_BINDLESS_GLSL

#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_image_load_formatted : require
#extension GL_EXT_samplerless_texture_functions : require // texelFetch on texture2D/3D

// Image aliases of binding 0 (same descriptors, different GLSL types).
layout(set = 0, binding = 0) uniform image2D tvImages2D[];
layout(set = 0, binding = 0) uniform image3D tvImages3D[];
layout(set = 0, binding = 0) uniform uimage2D tvUImages2D[];

// Texture aliases of binding 1.
layout(set = 0, binding = 1) uniform texture2D tvTextures2D[];
layout(set = 0, binding = 1) uniform texture3D tvTextures3D[];

// Immutable samplers of binding 2.
layout(set = 0, binding = 2) uniform sampler tvSamplers[4];

#define TV_SAMPLER_LINEAR_CLAMP 0
#define TV_SAMPLER_NEAREST_CLAMP 1
#define TV_SAMPLER_LINEAR_REPEAT 2
#define TV_SAMPLER_NEAREST_REPEAT 3
#define TV_PUSH_CONSTANT_SIZE 128

// Samples a 2D texture slot with one of the four engine samplers (TV_SAMPLER_*).
// (Parameter is not named "texture": that would shadow the built-in texture() call.)
vec4 tvSample2D(uint textureIndex, uint samplerIndex, vec2 uv) {
    return texture(sampler2D(tvTextures2D[nonuniformEXT(textureIndex)], tvSamplers[nonuniformEXT(samplerIndex)]), uv);
}

// Unfiltered fetch of mip 0 from a 2D texture slot.
vec4 tvTexelFetch2D(uint textureIndex, ivec2 p) {
    return texelFetch(tvTextures2D[nonuniformEXT(textureIndex)], p, 0);
}

#endif // TV_BINDLESS_GLSL
