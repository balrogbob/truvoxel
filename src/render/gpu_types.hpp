#pragma once
// CPU mirrors of the structures shared with the voxel shaders. Must match
// shaders/common/gpu_types.glsl exactly (scalar block layout: no implicit padding, vec3 = 12 B).
// Pure C++: no Vulkan types, so CPU-only code (camera, traversal check, tests) can use it.
//
// Coordinates: tree space in voxel units (1 voxel = 2.5 mm), y up. The camera position is a
// float in tree space (precision ~0.004 voxels at 65536; camera-relative origins arrive in M8).
#include <cstddef>
#include <cstdint>

#include "core/math.hpp"

namespace tv {

// Debug views of the shade pass (keys 1..7 in the app, --view NAME).
enum class DebugView : uint32_t {
    Shaded = 0,  // albedo * (sun N.L + sky ambient); smooth normal = stored normal or face normal
    Normal = 1,  // shading normal * 0.5 + 0.5
    Depth = 2,   // distance (t * |dir|) on a log scale, near white -> far dark; misses black
    Steps = 3,   // traversal steps heat map (0 blue .. 64+ red); misses use the same scale
    Material = 4,// flat albedo, no lighting
    VoxelId = 5, // hashed colour per voxel (shows the 2.5 mm grid)
    Face = 6,    // face normal (axis colour) * 0.5 + 0.5
    PathTraced = 7, // M4 path tracer (pathtrace.comp), accumulated while the view is still
};
inline constexpr uint32_t kDebugViewCount = 8;
const char* debugViewName(DebugView view); // "shaded", "normal", "depth", "steps", "material", "voxel", "face", "path"
bool parseDebugView(const char* name, DebugView& out);

// Per-frame constants written by the CPU into a host-visible buffer (one per frame slot) and
// read by every voxel pass through its device address. 192 bytes.
struct FrameUniforms {
    vec3 cameraPosition;   // ray origin, tree space
    float tanHalfFovY;     // tan(vertical fov / 2)
    vec3 cameraRight;      // unit
    float aspect;          // width / height
    vec3 cameraUp;         // unit
    uint32_t width;        // render resolution
    vec3 cameraForward;    // unit
    uint32_t height;
    vec3 sunDirection;     // unit, pointing towards the sun
    float time;            // seconds since start
    uint32_t debugView;    // DebugView
    uint32_t frameIndex;
    uint32_t countUnique;  // non-zero: primary inserts hit voxels into the unique-voxel hash set
                           // and accumulates FrameStats; zero: primary does neither
    uint32_t extent;       // tree extent in voxels (4^rootLevel)
    float invWidth;        // 1 / width, computed on the CPU (GPU division is not exact)
    float invHeight;       // 1 / height
    uint32_t hashEpoch;    // 1..65535: tag of this counted frame's hash-set entries
    float exposure;        // applied by present (kept here for the shade pass's reference)
    // Path tracing (M4; see render/pt_common.hpp for how each field is used).
    vec3 sunRadiance;      // radiance of the sun disk (= irradiance / solid angle, set by the CPU)
    float sunCosAngle;     // cos(angular radius of the sun disk), < 1
    vec3 skyZenith;        // sky radiance straight up
    uint32_t maxBounces;   // bounce rays per path (0..8); 2 = M4 default
    vec3 skyHorizon;       // sky radiance at the horizon
    uint32_t lightCount;   // entries in the emissive-voxel light list (0 = none)
    vec3 skyGround;        // radiance of directions below the horizon
    float lightTotalPower; // sum of luminance(emission) over the light list (> 0 if lightCount)
    uint32_t seed;         // RNG stream: 0 for the GPU renderer, other values for references
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
};
static_assert(sizeof(FrameUniforms) == 192);
static_assert(offsetof(FrameUniforms, sunRadiance) == 112);
static_assert(offsetof(FrameUniforms, seed) == 176);
static_assert(offsetof(FrameUniforms, cameraRight) == 16);
static_assert(offsetof(FrameUniforms, sunDirection) == 64);
static_assert(offsetof(FrameUniforms, debugView) == 80);

// Camera ray for pixel (px, py), identical (operation for operation) to tvCameraRay in
// shaders/common/camera.glsl:
//   ndcX = ((px + 0.5) * invWidth) * 2 - 1;   ndcY = 1 - ((py + 0.5) * invHeight) * 2
// (multiplications only: they are correctly rounded on every Vulkan implementation, whereas
// division may be off by 2.5 ulp; invWidth/invHeight are computed once on the CPU)
//   dir  = forward + right * (ndcX * tanHalfFovY * aspect) + up * (ndcY * tanHalfFovY)
//   (not normalized; t is in units of dir), origin = cameraPosition.
// Implemented in render/camera.cpp.

// Material table entry, indexed by VoxelAttr::material (0..255; entry 0 unused). 32 bytes.
struct GpuMaterial {
    vec3 albedo;       // linear
    float roughness;   // unused (M4 materials are Lambertian)
    vec3 emission;     // linear radiance emitted by every face; > 0 puts the voxel in the light list
    float reserved;
};
static_assert(sizeof(GpuMaterial) == 32);
inline constexpr uint32_t kMaxMaterials = 256;

// Statistics the primary pass accumulates on the GPU (device buffer, zeroed each frame,
// copied to a host-visible buffer). 32 bytes.
struct FrameStats {
    uint32_t uniqueVoxels;   // distinct voxels hit by primary rays (exact, via hash set)
    uint32_t hitPixels;      // pixels whose primary ray hit a voxel
    uint64_t totalSteps;     // sum of traversal steps over all pixels
    uint32_t maxSteps;       // maximum steps of any pixel
    uint32_t hashOverflow;   // inserts that found no slot in 64 probes (count is then a lower bound)
    // uniqueVoxels/hashOverflow are accumulated per workgroup in shared memory and added
    // once per workgroup, like hitPixels/totalSteps/maxSteps.
    uint32_t reserved[2];
};
static_assert(sizeof(FrameStats) == 32);

// Push constants of shaders/primary.comp (scalar layout). 56 bytes.
struct PrimaryPush {
    uint64_t frame;        // FrameUniforms*
    uint64_t nodes;        // voxel::Node[] (16 B each)
    uint64_t attrs;        // voxel::VoxelAttr[] (4 B each)
    uint64_t hashTable;    // uint64_t[hashMask + 1]; see hashSlotValue
    uint64_t stats;        // FrameStats*
    uint32_t visibility;   // storage image index (R32G32B32A32_UINT, render size)
    uint32_t rootLevel;
    uint32_t hashMask;     // capacity - 1 (capacity is a power of two)
    uint32_t reserved;
};
static_assert(sizeof(PrimaryPush) == 56);

// Push constants of shaders/shade.comp. 24 bytes.
struct ShadePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint32_t visibility;   // storage image index (read)
    uint32_t output;       // storage image index (R16G16B16A16_SFLOAT, written)
};
static_assert(sizeof(ShadePush) == 24);

// Emissive-voxel light list entry with its alias-table column (render/light_list.hpp). 16 bytes.
// Selecting a light: i = min(uint(u0 * count), count - 1); i = (u1 < aliasProb) ? i : aliasIndex.
// The selection probability of light j is then luminance(emission of j) / lightTotalPower.
struct GpuLight {
    uint32_t voxelXY;    // x | y << 16
    uint32_t voxelZMat;  // z | material << 16
    float aliasProb;     // probability of keeping column i (in [0, 1])
    uint32_t aliasIndex; // light taken otherwise
};
static_assert(sizeof(GpuLight) == 16);

// Push constants of shaders/pathtrace.comp. 80 bytes.
struct PathTracePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t nodes;        // voxel::Node[]
    uint64_t attrs;        // voxel::VoxelAttr[]
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint64_t lights;       // GpuLight[lightCount] (any valid address when lightCount == 0)
    uint64_t accum;        // vec4[width * height]: rgb = sum of samples, w = sum of luminance^2
    uint32_t visibility;   // storage image index (read)
    uint32_t output;       // storage image index (R16G16B16A16_SFLOAT, written: accum.rgb / n)
    uint32_t rootLevel;
    uint32_t flags;        // kPtTraceSample | kPtResetAccum
    uint32_t sampleIndex;  // index of the sample traced this frame (0 after a reset)
    float invSampleCount;  // 1 / samples in the accumulation after this frame
    uint32_t reserved[2];
};
static_assert(sizeof(PathTracePush) == 80);
inline constexpr uint32_t kPtTraceSample = 1u; // trace one sample per pixel and add it
inline constexpr uint32_t kPtResetAccum = 2u;  // overwrite the accumulation instead of adding

// Visibility buffer texel (R32G32B32A32_UINT), one per pixel:
//   x = voxel.x | voxel.y << 16
//   y = voxel.z | face << 16 | min(steps, 4095) << 19 | hit << 31
//   z = floatBitsToUint(t)
//   w = material | storedNormal << 16      (VoxelAttr as stored; material 0 = miss)
// y layout: bits 0..15 voxel.z, bits 16..18 face (0 none/start-inside, 1 +x, 2 -x, 3 +y, 4 -y,
// 5 +z, 6 -z: the face normal), bits 19..30 min(steps, 4095), bit 31 hit.
// A miss is (0, steps << 19, floatBitsToUint(+inf), 0).
struct VisibilityTexel {
    uint32_t x, y, z, w;
};
static_assert(sizeof(VisibilityTexel) == 16);

struct DecodedVisibility {
    bool hit = false;
    ivec3 voxel{};
    ivec3 normal{};       // face normal (0,0,0) when face == 0
    uint32_t steps = 0;   // clamped to 4095
    float t = 0.0f;
    uint16_t material = 0;
    uint16_t storedNormal = 0;
};

uint32_t encodeFace(ivec3 normal); // (0,0,0) -> 0, (+1,0,0) -> 1, (-1,0,0) -> 2, ... (-z) -> 6
ivec3 decodeFace(uint32_t face);
VisibilityTexel packVisibility(const DecodedVisibility& v);
DecodedVisibility unpackVisibility(const VisibilityTexel& texel);

// Voxel key: x | y << 16 | z << 32 (48 bits; coordinates < 65536).
constexpr uint64_t voxelKey(ivec3 v) {
    return uint64_t(uint32_t(v.x) & 0xFFFFu) | (uint64_t(uint32_t(v.y) & 0xFFFFu) << 16) |
           (uint64_t(uint32_t(v.z) & 0xFFFFu) << 32);
}
// Unique-voxel hash set slot: voxelKey | epoch << 48 with epoch in 1..65535. A slot whose
// epoch differs from this frame's FrameUniforms::hashEpoch counts as empty, so the set needs
// no per-frame clear: the renderer advances the epoch every counted frame and clears the set
// (vkCmdFillBuffer 0) only when the epoch wraps back to 1 and when the set is (re)created.
// Insert (primary.comp): probe slots (hash(key) + i) & mask for i < 64; read the slot: equal
// to this frame's value -> already counted, stop; epoch == this frame's and other key ->
// next slot; otherwise (empty or stale) atomicCompSwap(slot, observed, value): success ->
// counted as new, stop; failure -> re-examine the returned value at the same slot.
constexpr uint64_t hashSlotValue(ivec3 v, uint32_t epoch) {
    return voxelKey(v) | (uint64_t(epoch & 0xFFFFu) << 48);
}

} // namespace tv
