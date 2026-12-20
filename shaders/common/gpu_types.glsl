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

#define TV_MAX_MATERIALS 4096u

// M13b specialization constants (PipelineManager, ComputePipelineDesc::specFlags): the scene's
// material table has a non-diffuse-kind material / a glass material. They mirror
// FrameUniforms::hasSpecular / hasGlass; with both false the compiler drops all specular and glass
// code (pipeline creation and per-frame cost of a diffuse scene are those of M13). Default true:
// a pipeline built without specialization is correct for every scene.
// TV_NO_SPEC (-DTV_NO_SPEC=1, the "nospec" shader variants): both are false constants and the
// specular and glass code is left out of the source (#ifndef TV_NO_SPEC), so the SPIR-V is the one of
// a renderer without M13b.
#ifdef TV_NO_SPEC
const bool TV_HAS_SPECULAR = false;
const bool TV_HAS_GLASS = false;
#else
layout(constant_id = 0) const bool TV_HAS_SPECULAR = true;
layout(constant_id = 1) const bool TV_HAS_GLASS = true;
#endif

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
    // M8 moving objects (voxel/object.hpp, scene_traverse.glsl).
    uint64_t instances;    // TvInstance[instanceCount]
    uint64_t bvhNodes;     // TvBvhNode[bvhNodeCount]
    uint64_t bvhLeafSlots; // uint[]
    uint instanceCount;
    uint bvhNodeCount;     // 0 = no active object
    // M10 water (voxel/water_surface.hpp, water_traverse.glsl). waterWidth == 0: no water.
    uint64_t waterCells;   // uint[waterWidth * waterDepth]: bottom (low 16) | top (high 16)
    int waterOriginX;
    int waterOriginZ;
    uint waterWidth;
    uint waterDepth;
    uint waterCellLog2;
    int waterBaseY;
    int waterMinY;
    int waterMaxY;
    uint waterMaterial;    // 0 = none
    uint restirCandidates; // M14c: ReSTIR DI candidates per pixel (0 = off)
    // Hardware ray tracing (M11; render/gpu_types.hpp has the rules). hwCullMask == 0: compute.
    uint64_t hwTlas;       // accelerationStructureEXT(hwTlas)
    uint64_t hwPrims;      // TvHwPrimRef: uvec2 per box (HwBox::pack)
    uint hwCullMask;
    uint lodMinCell;   // M13c detail floor (lod.hpp LodView::minCell); 0 or 1 = none
    uint hasGlass;     // M13b: non-zero when the material table has a glass material
    uint hasSpecular;  // M13b: non-zero when any material is not diffuse-kind (metallic != 0, roughness
                       // < TV_DIFFUSE_ROUGHNESS or transmission >= 0.5); zero skips every material load
                       // of the BSDF kind tests
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvFrameRef {
    TvFrameUniforms f;
};

// GpuInstance (gpu_types.hpp), 224 bytes. Matrix rows: m[0], m[1], m[2] = (a, b, c, d);
// apply with tvXformPoint / tvXformVector (scene_traverse.glsl), never with a mat3x4 multiply
// (the operation order is part of the contract).
#define TV_MAX_OBJECT_SLOTS 4096u
#define TV_INSTANCE_ACTIVE 1u
#define TV_INSTANCE_MOVED 2u
struct TvInstance {
    vec4 worldToObject[3];
    vec4 objectToWorld[3];
    vec4 prevWorldToObject[3];
    vec4 prevObjectToWorld[3];
    uint64_t nodes;
    uint64_t attrs;
    uint rootLevel;
    uint flags;
    uint reserved0;
    uint reserved1;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvInstanceRef {
    TvInstance i[];
};
// voxel::BvhNode, 32 bytes: count > 0: leaf over leafSlots[leftOrFirst .. + count);
// count == 0: children leftOrFirst and leftOrFirst + 1.
struct TvBvhNode {
    vec3 bmin;
    uint leftOrFirst;
    vec3 bmax;
    uint count;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvBvhNodeRef {
    TvBvhNode n[];
};

struct TvMaterial {  // = GpuMaterial (render/gpu_types.hpp), 48 bytes
    vec3 albedo;
    float roughness;
    vec3 emission;
    float metallic;
    float transmission;  // >= 0.5: glass (M13b)
    float ior;
    uint pad0;
    uint pad1;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) readonly buffer TvMaterialRef {
    TvMaterial m[];
};

// voxel::Node: uvec4(maskLo, maskHi, childBase, reserved). reserved bit 0 = truncated (M12,
// format.hpp kNodeTruncated): at level >= 2 the node has no stored children; its groups are the
// LOD cells (voxel_traverse.glsl, lod.hpp "Truncation").
#define TV_NODE_TRUNCATED 1u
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
    uint beamMismatch;
    uint beamOverflow;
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
// M14b beam pre-pass: one start distance per 8x8 tile (shaders/beam.comp).
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer TvBeamRef {
    float t[];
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
#define TV_PT_OBJECTS_MOVED 128u // M8: cap gathered history n to kObjectHistoryCap
const float kObjectHistoryCap = 32.0;
// M14c ReSTIR reservoir (GpuReservoir).
struct TvReservoir {
    uint light;
    uint smp;
    float W;
    float M;
};
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvReservoirRef {
    TvReservoir r[];
};
layout(buffer_reference, scalar, buffer_reference_align = 16) buffer TvRestirDirectRef {
    vec4 v[];
};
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
// Object hits (M8, gpu_types.hpp): face code 7 marks the texel (the local face code moves to
// the lodLevel bits); the instance id (slot + 1) is spread over spare bits. Instance 0 =
// world or miss.
#define TV_VIS_OBJECT_FACE 7u
uvec4 tvPackObjectVisibility(uint instance, ivec3 voxel, ivec3 normal, float t, uint attr) {
    return uvec4(uint(voxel.x) | (((instance >> 8) & 3u) << 14) | (uint(voxel.y) << 16) |
                     (((instance >> 10) & 3u) << 30),
                 uint(voxel.z) | (((instance >> 12) & 3u) << 14) | (TV_VIS_OBJECT_FACE << 16) |
                     (tvEncodeFace(normal) << 19) | ((instance & 255u) << 23) | 0x80000000u,
                 floatBitsToUint(t), attr);
}
bool tvVisHit(uvec4 v) { return (v.y & 0x80000000u) != 0u; }
bool tvVisIsObject(uvec4 v) { return tvVisHit(v) && ((v.y >> 16) & 7u) == TV_VIS_OBJECT_FACE; }
uint tvVisInstance(uvec4 v) {
    if (!tvVisIsObject(v)) return 0u;
    return ((v.y >> 23) & 255u) | (((v.x >> 14) & 3u) << 8) | (((v.x >> 30) & 3u) << 10) |
           (((v.y >> 14) & 3u) << 12);
}
// Voxel and face normal: object-local for object hits (see tvVisWorldNormal).
ivec3 tvVisVoxel(uvec4 v) {
    if (tvVisIsObject(v)) {
        return ivec3(int(v.x & 0x3FFFu), int((v.x >> 16) & 0x3FFFu), int(v.y & 0x3FFFu));
    }
    return ivec3(int(v.x & 0xFFFFu), int(v.x >> 16), int(v.y & 0xFFFFu));
}
// Face code 0..6 of the hit (object hits: the local face); never 7. Use this, not the bits.
uint tvVisFaceCode(uvec4 v) { return tvVisIsObject(v) ? (v.y >> 19) & 7u : (v.y >> 16) & 7u; }
ivec3 tvVisNormal(uvec4 v) { return tvDecodeFace(tvVisFaceCode(v)); }
uint tvVisLodLevel(uvec4 v) { return tvVisIsObject(v) ? 0u : (v.y >> 19) & 15u; }
int tvVisCellSize(uvec4 v) { return 1 << int(tvVisLodLevel(v)); }
uint tvVisSteps(uvec4 v) { return tvVisIsObject(v) ? 0u : (v.y >> 23) & 0xFFu; }
float tvVisT(uvec4 v) { return uintBitsToFloat(v.z); }
// World-space face normal of a hit texel: vec3(tvVisNormal) for the world; for object hits
// the local axis normal rotated by the instance's objectToWorld (vector part, the
// tvXformVector order: (a * n.x + b * n.y) + c * n.z, written out here so this file needs no
// other include). `instances` = frame.instances (only read for object hits).
// 1 / k of an objectToWorld matrix (object.cpp objectInvScale): its 3x3 part is k R with unit
// columns of R, so the first column's length is k up to rounding; k is a power of two, so 1 / k
// is built from the rounded log2 of that length as an exact float (exponent 127 - e).
float tvInvScale(vec4 m[3]) {
    const float len = sqrt(m[0].x * m[0].x + m[1].x * m[1].x + m[2].x * m[2].x);
    if (!(len > 0.0 && len < 1.0e30)) return 1.0; // not a scaled rigid matrix: k = 1
    const int e = int(round(log2(len)));
    return uintBitsToFloat(uint(127 - e) << 23u);
}

vec3 tvVisWorldNormal(uvec4 v, uint64_t instances) {
    const vec3 n = vec3(tvVisNormal(v));
    const uint inst = tvVisInstance(v);
    if (inst == 0u) return n;
    TvInstanceRef ir = TvInstanceRef(instances);
    vec3 r;
    for (int k = 0; k < 3; ++k) {
        const vec4 m = ir.i[inst - 1u].objectToWorld[k];
        precise float x = (m.x * n.x + m.y * n.y) + m.z * n.z;
        r[k] = x;
    }
    // objectToWorld / k (exact): the unit world normal (objectNormalToWorld).
    return r * tvInvScale(ir.i[inst - 1u].objectToWorld);
}

uint64_t tvVoxelKey(ivec3 v) {
    return uint64_t(uint(v.x) & 0xFFFFu) | (uint64_t(uint(v.y) & 0xFFFFu) << 16) |
           (uint64_t(uint(v.z) & 0xFFFFu) << 32);
}
uint64_t tvHashSlotValue(ivec3 v, uint epoch) {
    return tvVoxelKey(v) | (uint64_t(epoch & 0xFFFFu) << 48);
}

// Hardware ray tracing (M11, voxel/hw_boxes.hpp, render/hw_scene.hpp): GpuHwPrim[] = uvec2 per
// box (HwBox::pack: x = min.x | min.y << 16; y = min.z | e << 16 | kind << 24).
layout(buffer_reference, scalar, buffer_reference_align = 8) readonly buffer TvHwPrimRef {
    uvec2 p[];
};
// Box kinds (voxel_traverse.glsl tvTraceRayBox; hw_scene.hpp kHwKind*): the instance SBT record
// offset of a candidate. Walk and cell are the world kinds, object is an instance (slot).
#define TV_HW_BOX_WALK 0u
#define TV_HW_BOX_CELL 1u
#define TV_HW_KIND_OBJECT 2u
// Cull masks (hw_scene.hpp kHwMask*).
#define TV_HW_MASK_FINE 1u
#define TV_HW_MASK_COARSE 2u
#define TV_HW_MASK_OBJECT 4u

// Large finite stand-in for +infinity: the shaders avoid inf arithmetic (no SPIR-V float
// controls are declared, so some compilers may assume finite math).
#define TV_FAR 3.0e38

#endif // TV_GPU_TYPES_GLSL
