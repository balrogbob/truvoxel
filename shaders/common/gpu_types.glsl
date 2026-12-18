// GLSL mirror of src/render/gpu_types.hpp. Must match it exactly (scalar layout).
#ifndef TV_GPU_TYPES_GLSL
#define TV_GPU_TYPES_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define TV_VIEW_SHADED 0u
#define TV_VIEW_NORMAL 1u
#define TV_VIEW_DEPTH 2u
#define TV_VIEW_STEPS 3u
#define TV_VIEW_MATERIAL 4u
#define TV_VIEW_VOXEL_ID 5u
#define TV_VIEW_FACE 6u
#define TV_VIEW_PATH 7u
#define TV_VIEW_HISTORY 8u
#define TV_VIEW_CACHE 9u

#define TV_MAX_MATERIALS 256u

struct TvFrameUniforms {
    vec3 cameraPosition;
    float tanHalfFovY;
    vec3 cameraRight;
    float aspect;
    vec3 cameraUp;
    uint width;
    vec3 cameraForward;
    uint height;
    vec3 sunDirection;
    float time;
    uint debugView;
    uint frameIndex;
    uint countUnique;
    uint extent;
    float invWidth;
    float invHeight;
    uint hashEpoch;
    float exposure;
    vec3 sunRadiance;
    float sunCosAngle;
    vec3 skyZenith;
    uint maxBounces;
    vec3 skyHorizon;
    uint lightCount;
    vec3 skyGround;
    float lightTotalPower;
    uint seed;
    float jitterX;
    float jitterY;
    float lodScale;      // M7: 0 = LOD off (voxel/lod.hpp)
    uint64_t lodNodes;   // TvNodeLod[node count]; 0 = LOD off
    uint64_t lodRecords; // TvLodRecord[]; set whenever lodNodes is
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvFrameRef {
    TvFrameUniforms f;
};

struct TvMaterial {
    vec3 albedo;
    float roughness;
    vec3 emission;
    float reserved;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvMaterialRef {
    TvMaterial m[];
};

// voxel::Node: uvec4(maskLo, maskHi, childBase, reserved).
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvNodeRef {
    uvec4 n[];
};
// voxel::VoxelAttr: material in bits 0..15, stored normal in bits 16..31.
layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer TvAttrRef {
    uint a[];
};
// voxel::NodeLod (M7), 32 bytes, parallel to the nodes: a = (collapsedLo, collapsedHi,
// exposedLo, exposedHi), b = (groups, recordBase, 0, 0).
struct TvNodeLod {
    uvec4 a;
    uvec4 b;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvNodeLodRef {
    TvNodeLod l[];
};
// voxel::LodRecord (M7 appearance), 16 bytes: (albedo R10G10B10, emission RGB9E5,
// normal | material << 16, 0). Decoders: tvUnpackLodAlbedo, tvUnpackRgb9e5 (pt_common.glsl).
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvLodRecordRef {
    uvec4 r[];
};

struct TvFrameStats {
    uint uniqueVoxels;
    uint hitPixels;
    uint64_t totalSteps;
    uint maxSteps;
    uint hashOverflow;
    uint reserved[2];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvStatsRef {
    TvFrameStats s;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer TvHashRef {
    uint64_t slots[];
};

// GpuLight (see gpu_types.hpp).
struct TvLight {
    uint voxelXY;
    uint voxelZMat;
    float aliasProb;
    uint aliasIndex;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvLightRef {
    TvLight l[];
};
// Accumulation: rgb = sum of samples, w = sum of luminance^2.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvAccumRef {
    vec4 v[];
};
// GpuHistory (see gpu_types.hpp).
struct TvHistory {
    vec3 mean;
    float lum2;
    float n;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer TvHistoryRef {
    TvHistory h[];
};
// Persistent copy of a frame's visibility texels.
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvVisBufRef {
    uvec4 v[];
};
// TAA history: packHalf2x16(rg), packHalf2x16(ba) per pixel.
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer TvTaaRef {
    uvec2 c[];
};
#define TV_PT_TRACE_SAMPLE 1u
#define TV_PT_RESET_HISTORY 2u
#define TV_PT_SAME_CAMERA 4u
#define TV_PT_HAVE_PREV 8u
#define TV_PT_LIGHT_CACHE 16u
#define TV_PT_JITTER 32u
#define TV_PT_EDITED 64u        // M8: cap gathered history n to kEditHistoryCap
const float kEditHistoryCap = 16.0;
#define TV_TAA_HAVE_PREV 1u

// Light cache (M6; see gpu_types.hpp and render/light_cache.hpp).
struct TvCacheEntry {
    uint64_t key;
    vec3 mean;
    float var;  // spread of lum(sample) around mean (light_cache.hpp, Commit)
    float n;
    uint lastSeen;
};
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer TvCacheEntryRef {
    TvCacheEntry e[];
};
struct TvCacheResult {
    vec3 sum;
    float sumLum2;
    uint slot;
    uint count;
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer TvCacheResultRef {
    TvCacheResult r[];
};
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer TvUintListRef {
    uint v[];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvCacheCountersRef {
    uint liveCount;
    uint visibleCount;
    uint insertFailed;
    uint resets;
    uint visibleDispatch[3];
    uint backgroundDispatch[3];
    uint backgroundStart;
    uint backgroundCount;
    uint rebuildCount;
    uint carryNext;
    uint carryCount;
    uint carryDispatch[3];
    uint visibleDropped;
    uint carryDropped;
    uint samplesPerEntry;
    uint reservedCounters[3];
};
struct TvCacheParams {
    uint64_t entries;
    uint64_t liveList;
    uint64_t visibleList;
    uint64_t results;
    uint64_t counters;
    uint mask;
    uint flags;
    float cap;
    uint samples;
    uint backgroundMax;
    uint frameLo;
    uint64_t carryIn;
    uint64_t carryOut;
    float budget;
    float showFootprint;
    uint reservedParams[2];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvCacheParamsRef {
    TvCacheParams p;
};
struct TvCacheRebuild {
    uint64_t entries;
    uint64_t liveList;
    uint mask;
    uint maxAge;
    uint reserved0;
    uint reserved1;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvCacheRebuildRef {
    TvCacheRebuild r;
};
#define TV_CACHE_DETECT 1u
// cacheKey (gpu_types.hpp): voxelKey(cellMin) | face << 48 | lodLevel << 51.
uint64_t tvCacheKey(ivec3 v, uint face, uint lodLevel) {
    return uint64_t(uint(v.x) & 0xFFFFu) | (uint64_t(uint(v.y) & 0xFFFFu) << 16) |
           (uint64_t(uint(v.z) & 0xFFFFu) << 32) | (uint64_t(face & 7u) << 48) |
           (uint64_t(lodLevel & 15u) << 51);
}

// Visibility texel packing (see gpu_types.hpp).
uint tvEncodeFace(ivec3 n) {
    if (n.x > 0) return 1u;
    if (n.x < 0) return 2u;
    if (n.y > 0) return 3u;
    if (n.y < 0) return 4u;
    if (n.z > 0) return 5u;
    if (n.z < 0) return 6u;
    return 0u;
}
ivec3 tvDecodeFace(uint face) {
    if (face == 0u || face > 6u) return ivec3(0);
    int s = (face & 1u) == 1u ? 1 : -1;
    uint axis = (face - 1u) >> 1;
    return axis == 0u ? ivec3(s, 0, 0) : (axis == 1u ? ivec3(0, s, 0) : ivec3(0, 0, s));
}
uvec4 tvPackVisibility(bool hit, ivec3 voxel, ivec3 normal, uint lodLevel, uint steps, float t,
                       uint attr) {
    uint s = min(steps, 255u) << 23;
    if (!hit) return uvec4(0u, s, 0x7f800000u, 0u); // t = +inf bits
    return uvec4(uint(voxel.x) | (uint(voxel.y) << 16),
                 uint(voxel.z) | (tvEncodeFace(normal) << 16) | ((lodLevel & 15u) << 19) | s |
                     0x80000000u,
                 floatBitsToUint(t), attr);
}
bool tvVisHit(uvec4 v) { return (v.y & 0x80000000u) != 0u; }
ivec3 tvVisVoxel(uvec4 v) { return ivec3(int(v.x & 0xFFFFu), int(v.x >> 16), int(v.y & 0xFFFFu)); }
ivec3 tvVisNormal(uvec4 v) { return tvDecodeFace((v.y >> 16) & 7u); }
uint tvVisLodLevel(uvec4 v) { return (v.y >> 19) & 15u; }
int tvVisCellSize(uvec4 v) { return 1 << int(tvVisLodLevel(v)); }
uint tvVisSteps(uvec4 v) { return (v.y >> 23) & 0xFFu; }
float tvVisT(uvec4 v) { return uintBitsToFloat(v.z); }

uint64_t tvVoxelKey(ivec3 v) {
    return uint64_t(uint(v.x) & 0xFFFFu) | (uint64_t(uint(v.y) & 0xFFFFu) << 16) |
           (uint64_t(uint(v.z) & 0xFFFFu) << 32);
}
uint64_t tvHashSlotValue(ivec3 v, uint epoch) {
    return tvVoxelKey(v) | (uint64_t(epoch & 0xFFFFu) << 48);
}

// Large finite stand-in for +infinity: the shaders avoid inf arithmetic (no SPIR-V float
// controls are declared, so some compilers may assume finite math).
#define TV_FAR 3.0e38

#endif // TV_GPU_TYPES_GLSL
