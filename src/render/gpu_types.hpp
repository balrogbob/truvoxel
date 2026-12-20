#pragma once
// CPU mirrors of the structures shared with the voxel shaders. Must match
// shaders/common/gpu_types.glsl exactly (scalar block layout: no implicit padding, vec3 = 12 B).
// Pure C++: no Vulkan types, so CPU-only code (camera, traversal check, tests) can use it.
//
// Coordinates: tree space in voxel units (1 voxel = 2.5 mm), y up. The camera position is a
// float in tree space (precision ~0.004 voxels at 65536; camera-relative origins arrive in M9).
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
    PathTraced = 7, // path tracer with temporal reuse, denoiser and TAA (M4/M5)
    History = 8,    // path-traced history length per pixel: n / historyCap as a heat map
                    // (0 blue .. cap red; misses black)
    Cache = 9,      // light cache (M6) per pixel: the hit face's entry n / cacheCap as a heat
                    // map (0 blue .. cap red), at half brightness where the face is gathered
                    // (wider than showFootprint pixels); magenta: no entry; misses black
};
inline constexpr uint32_t kDebugViewCount = 10;
const char* debugViewName(DebugView view); // "shaded", "normal", "depth", "steps", "material", "voxel", "face", "path", "history", "cache"
bool parseDebugView(const char* name, DebugView& out);

// Per-frame constants written by the CPU into a host-visible buffer (one per frame slot) and
// read by every voxel pass through its device address. 320 bytes.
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
    float jitterX;         // sub-pixel offset of every primary ray this frame, in pixels, in
    float jitterY;         // [-0.5, 0.5) (TAA; 0 when TAA is off); see the camera ray formula
    // Level of detail (M7, voxel/lod.hpp). Every traversal of the frame (primary, shadow,
    // bounce, cache refresh) uses the LodView {lodNodes, cameraPosition, lodScale, lodRecords}.
    float lodScale;        // voxel::lodScale(bias, tanHalfFovY, height); 0 = LOD off
    uint64_t lodNodes;     // voxel::NodeLod[node count] (GpuVoxelScene::lod()); 0 = LOD off
    uint64_t lodRecords;   // voxel::LodRecord[] (GpuVoxelScene::lodRecords()); set whenever
                           // lodNodes is (the appearance of LOD hits, voxel/lod.hpp)
    // Moving voxel objects (M8, voxel/object.hpp). Every traversal of the frame traces the
    // scene (tvTraceScene): the world, then the objects found through the instance BVH.
    uint64_t instances;    // GpuInstance[instanceCount] (slot s at index s; inactive slots
                           // have flags 0); any valid address when instanceCount == 0
    uint64_t bvhNodes;     // voxel::BvhNode[bvhNodeCount] (32 B each; node 0 = root)
    uint64_t bvhLeafSlots; // uint32_t[]: voxel::InstanceBvh::leafSlots
    uint32_t instanceCount;// slots (active or not); 0 = no objects
    uint32_t bvhNodeCount; // 0 = no active object (no object is traced)
    // Water (M10, voxel/water_surface.hpp). Every scene trace (tvTraceScene) also intersects the
    // water columns; shadow queries (tvOccludedScene) ignore them. waterWidth == 0: no water.
    uint64_t waterCells;   // uint32_t[waterWidth * waterDepth] (WaterSurface::cells); any valid
                           // address when waterWidth == 0
    int32_t waterOriginX;  // world x, z of cell (0, 0)'s min corner
    int32_t waterOriginZ;
    uint32_t waterWidth;   // cells along x (0 = no water)
    uint32_t waterDepth;   // cells along z
    uint32_t waterCellLog2;// cell size = 1 << waterCellLog2 voxels
    int32_t waterBaseY;    // cell bottom/top are relative to this y
    int32_t waterMinY;     // slab: lowest bottom and highest top of the non-empty cells
    int32_t waterMaxY;     // (absolute; the slab is empty when waterMinY >= waterMaxY)
    uint32_t waterMaterial;// material id whose surfaces are water (WaterSurface::material, also
                           // used for any voxel of that material); 0 = none
    uint32_t restirCandidates; // M14c: ReSTIR DI initial candidates per pixel (0 = off; any mode but
                               // off sets it, the CPU reference then uses its `ris` estimator)
    // Hardware ray tracing (M11, voxel/hw_boxes.hpp, render/hw_scene.hpp). hwCullMask == 0:
    // the compute backend (the BVH walk of the objects, tvTraceRay over the world). Otherwise
    // tvTraceScene / tvOccludedScene run a ray query on hwTlas with this cull mask (the
    // kHwMask* bits of hw_scene.hpp; kHwMaskCoarse only while LOD is on) and the world and
    // object traces run per candidate box (shaders/common/hw_traverse.glsl).
    uint64_t hwTlas;       // VkAccelerationStructureKHR device address (0 when hwCullMask == 0)
    uint64_t hwPrims;      // GpuHwPrim[]: the packed boxes (HwBox::pack) of every world BLAS;
                           // a world instance's custom index is the offset of its BLAS's boxes
    uint32_t hwCullMask;
    uint32_t lodMinCell;   // M13c detail floor (lod.hpp LodView::minCell); 0 or 1 = none
    uint32_t hasGlass;     // M13b: non-zero when the material table has a glass material
                           // (transmission >= 0.5); zero skips the glass shadow walk entirely
    uint32_t hasSpecular;  // M13b: non-zero when any material is not diffuse-kind (metallic != 0,
                           // roughness < kDiffuseRoughness or transmission >= 0.5); zero skips
                           // every material load of the BSDF kind tests (all surfaces diffuse)
};
static_assert(sizeof(FrameUniforms) == 320);
static_assert(offsetof(FrameUniforms, hwTlas) == 288);
static_assert(offsetof(FrameUniforms, hwCullMask) == 304);
static_assert(offsetof(FrameUniforms, waterCells) == 240);
static_assert(offsetof(FrameUniforms, waterMaterial) == 280);
static_assert(offsetof(FrameUniforms, instances) == 208);
static_assert(offsetof(FrameUniforms, instanceCount) == 232);
static_assert(offsetof(FrameUniforms, lodScale) == 188);
static_assert(offsetof(FrameUniforms, lodNodes) == 192);
static_assert(offsetof(FrameUniforms, sunRadiance) == 112);
static_assert(offsetof(FrameUniforms, seed) == 176);
static_assert(offsetof(FrameUniforms, cameraRight) == 16);
static_assert(offsetof(FrameUniforms, sunDirection) == 64);
static_assert(offsetof(FrameUniforms, debugView) == 80);

// Camera ray for pixel (px, py), identical (operation for operation) to tvCameraRay in
// shaders/common/camera.glsl:
//   ndcX = (((px + 0.5) + jitterX) * invWidth) * 2 - 1;
//   ndcY = 1 - (((py + 0.5) + jitterY) * invHeight) * 2
// (multiplications only: they are correctly rounded on every Vulkan implementation, whereas
// division may be off by 2.5 ulp; invWidth/invHeight are computed once on the CPU)
//   dir  = forward + right * (ndcX * tanHalfFovY * aspect) + up * (ndcY * tanHalfFovY)
//   (not normalized; t is in units of dir), origin = cameraPosition.
// Implemented in render/camera.cpp.

// --- Moving voxel objects (M8, voxel/object.hpp) --------------------------------------------

inline constexpr uint32_t kMaxObjectSlots = 4096;  // instance ids 1..4096 fit the visibility
                                                   // texel's 14 instance bits
inline constexpr uint32_t kInstanceActive = 1u;    // GpuInstance::flags
inline constexpr uint32_t kInstanceMoved = 2u;     // ObjectSlot::moved: reproject even with
                                                   // kPtSameCamera (reprojection.hpp)
// One object slot as the shaders see it (written by the CPU into the frame slot's instance
// buffer from voxel::ObjectSlot). 224 bytes, scalar layout. Each matrix is 3 rows of
// (a, b, c, d) = voxel::Mat3x4 (row i at index 4 * i), applied as voxel/object.hpp says.
struct GpuInstance {
    float worldToObject[12];
    float objectToWorld[12];
    float prevWorldToObject[12];
    float prevObjectToWorld[12];
    uint64_t nodes;      // voxel::Node[] of the shape (object-local indices: node 0 = its root)
    uint64_t attrs;      // voxel::VoxelAttr[] of the shape
    uint32_t rootLevel;  // shape root level (<= voxel::kMaxObjectRootLevel)
    uint32_t flags;      // kInstanceActive | kInstanceMoved
    uint32_t reserved[2];
};
static_assert(sizeof(GpuInstance) == 224);

// One box of the hardware backend's world BLASes (M11): voxel::HwBox::pack. 8 bytes.
struct GpuHwPrim {
    uint32_t x; // min.x | min.y << 16
    uint32_t y; // min.z | e << 16 | kind << 24
};
static_assert(sizeof(GpuHwPrim) == 8);

// Material table entry, indexed by VoxelAttr::material (0..4095; entry 0 unused). 48 bytes.
// Shading (M13b, pt_common.hpp "Specular materials"): metallic 0, roughness >= 0.7 and
// transmission < 0.5 is Lambertian (exactly the M4-M13 estimator); otherwise GGX
// metallic-roughness, or glass when transmission >= 0.5.
struct GpuMaterial {
    vec3 albedo;          // linear; a metal's F0, a glass's transmission tint
    float roughness;      // 0..1 (perceptual; alpha = max(roughness^2, kMinAlpha))
    vec3 emission;        // linear radiance emitted by every face; > 0 puts the voxel in the light list
    float metallic;       // 0..1
    float transmission;   // 0..1; >= 0.5: glass (M13b)
    float ior;            // glass index of refraction (1..4; 1.5 default)
    uint32_t pad[2];
};
static_assert(sizeof(GpuMaterial) == 48);
inline constexpr uint32_t kMaxMaterials = 4096;

// Statistics the primary pass accumulates on the GPU (device buffer, zeroed each frame,
// copied to a host-visible buffer). 32 bytes.
struct FrameStats {
    uint32_t uniqueVoxels;   // distinct hit cells' min corners of primary rays (exact, via hash
                             // set; with LOD off: distinct voxels)
    uint32_t hitPixels;      // pixels whose primary ray hit a voxel
    uint64_t totalSteps;     // sum of traversal steps over all pixels
    uint32_t maxSteps;       // maximum steps of any pixel
    uint32_t hashOverflow;   // inserts that found no slot in 64 probes (count is then a lower bound)
    // uniqueVoxels/hashOverflow are accumulated per workgroup in shared memory and added
    // once per workgroup, like hitPixels/totalSteps/maxSteps.
    uint32_t beamMismatch;   // M14b BeamMode::Check: pixels whose beam texel differs from the
                             // no-beam reference (shaders/beam_compare.comp); else 0
    uint32_t beamOverflow;   // M14b: tiles whose beam walk ran out of its stack (shaders/beam.comp,
                             // BEAM_STACK; their start is 0); counted only when counting is on
};
static_assert(sizeof(FrameStats) == 32);

// Push constants of shaders/primary.comp (scalar layout). 72 bytes.
struct PrimaryPush {
    uint64_t frame;        // FrameUniforms*
    uint64_t nodes;        // voxel::Node[] (16 B each)
    uint64_t attrs;        // voxel::VoxelAttr[] (4 B each)
    uint64_t hashTable;    // uint64_t[hashMask + 1]; see hashSlotValue
    uint64_t stats;        // FrameStats*
    uint64_t visibilityCopy; // VisibilityTexel[width * height]: the same texel is also written
                           // here (persistent, read as "previous visibility" next frame);
                           // 0 = do not write
    uint32_t visibility;   // storage image index (R32G32B32A32_UINT, render size)
    uint32_t rootLevel;
    uint32_t hashMask;     // capacity - 1 (capacity is a power of two)
    uint32_t reserved;
    uint64_t beam;         // M14b: float[tilesX * tilesY] beam start per 8x8 tile (BeamPush::tiles);
                           // 0 = every ray starts at 0. stats == 0: no counting (beam check reference)
};
static_assert(sizeof(PrimaryPush) == 72);

// Push constants of shaders/beam.comp (M14b beam pre-pass, one invocation per 8x8 tile). 48 bytes.
struct BeamPush {
    uint64_t frame;        // FrameUniforms*
    uint64_t nodes;        // voxel::Node[]
    uint64_t tiles;        // float[tilesX * tilesY], written
    uint64_t stats;        // FrameStats* (beamOverflow counts); 0 = no counting
    uint32_t rootLevel;
    uint32_t tilesX;       // ceil(width / 8)
    uint32_t tilesY;       // ceil(height / 8)
    uint32_t reserved;
};
static_assert(sizeof(BeamPush) == 48);

// Push constants of shaders/beam_compare.comp (the beam check). 32 bytes.
struct BeamComparePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t reference;    // VisibilityTexel[width * height]: the no-beam pass's texels
    uint64_t stats;        // FrameStats*
    uint32_t visibility;   // storage image index (the beam pass's texels)
    uint32_t reserved;
};
static_assert(sizeof(BeamComparePush) == 32);

// Push constants of shaders/shade.comp. 40 bytes.
struct ShadePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint64_t history;      // GpuHistory[width * height] (History view only; else any address)
    uint64_t cache;        // GpuCacheParams* (Cache view only; else any address)
    uint32_t visibility;   // storage image index (read)
    uint32_t output;       // storage image index (R16G16B16A16_SFLOAT, written)
    float historyCap;      // History view: n / historyCap is the heat-map value
    uint32_t reserved;
};
static_assert(sizeof(ShadePush) == 48);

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

// Per-pixel path-tracing history (M5): running estimate of the pixel's radiance. 20 bytes,
// scalar layout. n is a float because reprojected history is a bilinear blend of up to four
// previous pixels (see render/reprojection.hpp); with a still camera it stays an integer.
struct GpuHistory {
    vec3 mean;   // running mean of the samples (radiance)
    float lum2;  // running mean of luminance(sample)^2
    float n;     // effective sample count (0 = no history), <= historyCap
};
static_assert(sizeof(GpuHistory) == 20);

// Push constants of shaders/pathtrace.comp. 96 bytes.
// Per pixel: gather the previous history (reprojection.hpp: same pixel when kPtSameCamera,
// bilinear reprojection otherwise, nothing when kPtResetHistory or !kPtHavePrev), then if
// kPtTraceSample add one sample x: n' = min(n + 1, historyCap); mean' = mean + (x - mean) / n';
// lum2' = lum2 + (lum(x)^2 - lum2) / n' (without kPtTraceSample: n' = n, unchanged values).
// Write GpuHistory to historyCur and mean' to `output`.
struct PathTracePush {
    uint64_t frame;        // FrameUniforms* (this frame; the previous frame's copy follows it)
    uint64_t prevFrame;    // FrameUniforms* of the previous path-traced frame
    uint64_t nodes;        // voxel::Node[]
    uint64_t attrs;        // voxel::VoxelAttr[]
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint64_t lights;       // GpuLight[lightCount] (any valid address when lightCount == 0)
    uint64_t historyPrev;  // GpuHistory[width * height], previous frame's (read)
    uint64_t historyCur;   // GpuHistory[width * height], this frame's (written)
    uint64_t prevVisibility; // VisibilityTexel[width * height] of the previous frame
    uint32_t visibility;   // storage image index (read)
    uint32_t output;       // storage image index (R16G16B16A16_SFLOAT, written: mean')
    uint32_t rootLevel;
    uint32_t flags;        // kPt* below
    uint32_t sampleIndex;  // traced frames since the last history reset (RNG stream index)
    float historyCap;      // >= 1
    uint64_t cache;        // GpuCacheParams* when kPtLightCache (render/light_cache.hpp)
    uint64_t restir;       // M14c: vec4[width * height] of restir.comp's resolve stage (rgb: the
                           // first surface's direct emissive light, w: 1 = ReSTIR handled the
                           // pixel); 0 (not dereferenced) unless the restir mode is on
};
static_assert(sizeof(PathTracePush) == 112);
inline constexpr uint32_t kPtTraceSample = 1u;  // trace one sample per pixel and add it
inline constexpr uint32_t kPtResetHistory = 2u; // ignore all previous history (n starts at 0)
inline constexpr uint32_t kPtSameCamera = 4u;   // camera unchanged except jitter: no reprojection
inline constexpr uint32_t kPtHavePrev = 8u;     // historyPrev/prevVisibility/prevFrame are valid
inline constexpr uint32_t kPtLightCache = 16u;  // use the light cache (render/light_cache.hpp)
inline constexpr uint32_t kPtJitter = 32u;      // TAA sub-pixel jitter is on this frame (set
                                                // whenever TAA is on, even on a frame whose
                                                // jitter happens to be (0, 0)): shown cache
                                                // pixels accumulate (light_cache.hpp)
// M8: the scene was edited in place since the previous frame: cap every pixel's gathered
// history n to kEditHistoryCap before adding this frame's sample.
inline constexpr uint32_t kPtEdited = 64u;
inline constexpr float kEditHistoryCap = 16.0f;
// M8: an object moved, appeared or disappeared since the previous frame (voxel_renderer.hpp):
// cap every pixel's gathered history n to kObjectHistoryCap (after the kPtEdited cap).
inline constexpr uint32_t kPtObjectsMoved = 128u;
inline constexpr float kObjectHistoryCap = 32.0f;

// --- ReSTIR DI for emissive voxels (M14c; rules in render/pt_common.hpp, "ReSTIR DI (M14c)") ---
enum class RestirMode : uint8_t { Off, Ris, Temporal, Full };
// One reservoir (per pixel, 16 bytes): the selected light sample y = (light, sample) and its
// unbiased contribution weight W (0 = no usable sample) and confidence M (candidates it stands
// for). `sample` = face | uq << 3 | vq << 17: face = 2 * axis + (normal > 0), uq and vq the two
// in-face coordinates in 1/16384 steps taken at the cell centre (pt::kRestirUvSteps).
struct GpuReservoir {
    uint32_t light;   // index into the light list
    uint32_t sample;
    float W;
    float M;
};
static_assert(sizeof(GpuReservoir) == 16);
// Push constants of shaders/restir.comp (112 bytes). One shader, four stages (RestirPush::stage):
//   0 initial  : M candidates, RIS (no shadow ray) -> reservoirs `dst`
//   1 temporal : `src` + reprojected `prev` -> `dst`
//   2 spatial  : neighbours' `src` -> `dst`
//   3 resolve  : reservoir `src`: final shadow test, contribution -> `direct` (vec4: rgb, 1 when
//                the pixel is handled by ReSTIR, else 0; written for every pixel)
struct RestirPush {
    uint64_t frame;
    uint64_t prevFrame;
    uint64_t nodes;
    uint64_t attrs;
    uint64_t materials;
    uint64_t lights;
    uint64_t prevVisibility;
    uint64_t src;
    uint64_t dst;
    uint64_t prev;         // previous frame's final reservoirs (stage 1, kRestirHavePrev)
    uint64_t direct;       // vec4[width * height]
    uint32_t visibility;   // storage image index (read)
    uint32_t rootLevel;
    uint32_t flags;        // kRestir*
    uint32_t sampleIndex;
    uint32_t stage;
    uint32_t candidates;   // M
};
static_assert(sizeof(RestirPush) == 112);
inline constexpr uint32_t kRestirHavePrev = 1u;    // stage 1: `prev` holds the previous frame's final reservoirs
inline constexpr uint32_t kRestirSameCamera = 2u;  // camera unchanged: temporal tap = same pixel
inline constexpr uint32_t kRestirTemporalCap = 20; // prev M is capped at this x candidates
inline constexpr uint32_t kRestirSpatialSamples = 4;
inline constexpr uint32_t kRestirSpatialRadius = 16; // pixels, at most: clamp(height / 16, 2, 16)

// Push constants of the denoiser passes (shaders/denoise_prep.comp, atrous.comp,
// remodulate.comp; see render/denoise.hpp for what each computes). 48 bytes.
struct DenoisePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint64_t history;      // GpuHistory[width * height] of this frame (prep reads it)
    uint32_t visibility;   // storage image index (read)
    uint32_t input;        // storage image index (atrous, remodulate: RGBA32F illum + variance)
    uint32_t output;       // storage image index (prep, atrous: RGBA32F; remodulate: RGBA16F)
    uint32_t step;         // atrous: tap spacing in pixels (1, 2, 4, 8, 16)
    uint32_t reserved[2];
};
static_assert(sizeof(DenoisePush) == 48);

// Push constants of shaders/taa.comp (render/denoise.hpp). 64 bytes.
struct TaaPush {
    uint64_t frame;        // FrameUniforms*
    uint64_t prevFrame;    // FrameUniforms* of the previous frame
    uint64_t historyIn;    // uvec2[width * height]: previous TAA output, packHalf2x16 (rg, ba)
    uint64_t historyOut;   // uvec2[width * height]: this frame's output (written)
    uint32_t visibility;   // storage image index (read)
    uint32_t current;      // storage image index (RGBA16F colour of this frame, read)
    uint32_t output;       // storage image index (RGBA16F hdr, written)
    uint32_t flags;        // kTaaHavePrev
    uint64_t materials;    // GpuMaterial[kMaxMaterials] (surface classes, M13b)
    uint32_t reserved[2];
};
static_assert(sizeof(TaaPush) == 64);
inline constexpr uint32_t kTaaHavePrev = 1u; // historyIn and prevFrame are valid

// --- Light cache (M6, render/light_cache.hpp has the full specification) ---------------------

// One hash-table entry: the reflected radiance leaving one voxel face, averaged over the face.
// 32 bytes, scalar layout. key 0 = empty slot (a cleared table is all zero, so every field of a
// freshly claimed slot starts at 0).
struct GpuCacheEntry {
    uint64_t key;      // cacheKey(cellMin, face code, e): voxelKey | face << 48 | e << 51
    vec3 mean;         // running mean of reflected-radiance samples (emission excluded)
    float var;         // plain-weighted mean square deviation of lum(sample) from mean
    float n;           // effective sample count, <= cacheCap
    uint32_t lastSeen; // low 32 bits of the frame number that last saw (or created) the entry
};
static_assert(sizeof(GpuCacheEntry) == 32);

// Refresh result of one work item (written by cache_refresh.comp, applied by
// cache_commit.comp). 24 bytes.
struct GpuCacheResult {
    vec3 sum;          // sum of the samples
    float sumLum2;     // sum of luminance(sample)^2
    uint32_t slot;     // entry index
    uint32_t count;    // samples taken (0 = skipped: nothing to apply)
};
static_assert(sizeof(GpuCacheResult) == 24);

// GPU-written counters (persistent, GpuOnly, also the indirect dispatch arguments). 96 bytes.
// Indirect argument offsets: visibleDispatch 16, backgroundDispatch 28, carryDispatch 60.
struct GpuCacheCounters {
    uint32_t liveCount;          // entries in the live list (= occupied slots)
    uint32_t visibleCount;       // visible-list appends this frame (may exceed its capacity;
                                 // only the first width*height are stored and refreshed)
    uint32_t insertFailed;       // inserts this frame that found no free slot within the probe
                                 // limit
    uint32_t resets;             // change detections this frame
    uint32_t visibleDispatch[3]; // cache_args: (ceil(min(visibleCount, w*h) / 64), 1, 1)
    uint32_t backgroundDispatch[3]; // cache_args: (ceil(backgroundCount / 64), 1, 1)
    uint32_t backgroundStart;    // live-list index of this frame's background window
    uint32_t backgroundCount;    // its length
    uint32_t rebuildCount;       // live entries appended by the current rebuild
    uint32_t carryNext;          // carry-list appends this frame (refreshed next frame)
    uint32_t carryCount;         // cache_args: min(carryNext of the previous frame, 4*w*h)
    uint32_t carryDispatch[3];   // cache_args: (ceil(carryCount / 64), 1, 1)
    uint32_t visibleDropped;     // visible-list appends dropped this frame (list full)
    uint32_t carryDropped;       // carry-list appends dropped this frame (list full)
    uint32_t samplesPerEntry;    // cache_args: refresh samples per visible / carry entry this
                                 // frame (light_cache.hpp, the refresh budget)
    uint32_t reserved[3];
};
static_assert(sizeof(GpuCacheCounters) == 96);
static_assert(offsetof(GpuCacheCounters, carryDispatch) == 60);

// Per-frame cache parameters, written by the CPU into each slot's uniform buffer right after
// the two FrameUniforms (offset 640). 96 bytes.
struct GpuCacheParams {
    uint64_t entries;      // GpuCacheEntry[capacity] (the current table)
    uint64_t liveList;     // uint32_t[capacity]: slot of every occupied entry, in insert order
    uint64_t visibleList;  // uint32_t[width * height]: slots seen this frame
    uint64_t results;      // GpuCacheResult[5 * width * height + backgroundMax]
    uint64_t counters;     // GpuCacheCounters*
    uint32_t mask;         // capacity - 1 (capacity a power of two)
    uint32_t flags;        // kCache* below
    float cap;             // cacheCap: largest effective sample count (>= 16)
    uint32_t samples;      // refresh samples per entry per frame (1..16)
    uint32_t backgroundMax; // largest background window
    uint32_t frameLo;      // lastSeen tag: uint32_t(frame number + 1), so never the 0 of a
                           // freshly claimed entry (for 2^32 - 1 frames)
    uint64_t carryIn;      // uint32_t[4 * width * height]: slots read by last frame's refresh
                           // (refreshed this frame, mode 2)
    uint64_t carryOut;     // uint32_t[4 * width * height]: slots read by this frame's refresh
    float budget;          // refresh paths per pixel for visible and carry entries (0: off,
                           // every entry takes `samples`)
    float showFootprint;   // a converged face is shown when it spans at most this many pixels
                           // on screen, else gathered per pixel
    uint32_t reserved[2];
};
static_assert(sizeof(GpuCacheParams) == 96);
inline constexpr uint32_t kCacheDetect = 1u; // change detection on (render/light_cache.hpp)

// Push constants of the cache passes (shaders/cache_*.comp). 64 bytes.
struct CachePush {
    uint64_t frame;        // FrameUniforms*
    uint64_t params;       // GpuCacheParams*
    uint64_t nodes;        // voxel::Node[]
    uint64_t attrs;        // voxel::VoxelAttr[]
    uint64_t materials;    // GpuMaterial[kMaxMaterials]
    uint64_t lights;       // GpuLight[lightCount]
    uint32_t rootLevel;
    uint32_t mode;         // refresh/commit: 0 visible list, 1 background window, 2 carry list
    uint64_t rebuild;      // cache_rebuild: GpuCacheRebuild* (else any address)
};
static_assert(sizeof(CachePush) == 64);

// Rebuild (eviction) target, written by the CPU into the slot's uniform buffer at offset 736
// when a rebuild runs (or a buffer of the renderer's choosing). 32 bytes.
struct GpuCacheRebuild {
    uint64_t entries;      // destination GpuCacheEntry[capacity] (cleared)
    uint64_t liveList;     // destination uint32_t[capacity]
    uint32_t mask;         // capacity - 1 (same capacity as the source)
    uint32_t maxAge;       // keep entries with (frameLo - lastSeen) <= maxAge (uint arithmetic)
    uint32_t reserved[2];
};
static_assert(sizeof(GpuCacheRebuild) == 32);

// Visibility buffer texel (R32G32B32A32_UINT), one per pixel:
//   x = voxel.x | voxel.y << 16
//   y = voxel.z | face << 16 | lodLevel << 19 | min(steps, 255) << 23 | hit << 31
//   z = floatBitsToUint(t)
//   w = surface id (pt_common.hpp, Surface): lodLevel 0: material | storedNormal << 16
//       (VoxelAttr as stored; material 0 = miss); lodLevel > 0: the LodRecord index
// y layout: bits 0..15 voxel.z, bits 16..18 face (0 none/start-inside, 1 +x, 2 -x, 3 +y, 4 -y,
// 5 +z, 6 -z: the face normal), bits 19..22 lodLevel (e of the hit cell, 0..15; voxel is
// the cell's min corner, M7), bits 23..30 min(steps, 255), bit 31 hit.
// A miss is (0, min(steps, 255) << 23, floatBitsToUint(+inf), 0).
//
// Object hits (M8): face bits = 7 (kVisObjectFace; world face codes are 0..6, so the field
// marks the texel), the object-local face code moves to bits 19..21 (objects have no LOD
// level), and the object's instance id i = slot + 1 (1..kMaxObjectSlots, 14 bits) is spread
// over bits the world uses for large coordinates and steps:
//   x = vx | (i >> 8 & 3) << 14 | vy << 16 | (i >> 10 & 3) << 30
//   y = vz | (i >> 12 & 3) << 14 | 7 << 16 | face << 19 | (i & 255) << 23 | 1 << 31
//   z = floatBitsToUint(t) (the world-ray t, = object-space t), w = attr (VoxelAttr word)
// with (vx, vy, vz) the object-local voxel (each < 16384 = 4^kMaxObjectRootLevel) and face
// the object-local axis face code (1..6; 0 if the ray started inside the object). Steps are
// not stored for object hits (decoded as 0). Decoded: lodLevel 0, instance i, voxel/normal
// local; the world normal needs the instance (tvVisWorldNormal, gpu_types.glsl).
// World hits and misses: instance 0 and the layout above unchanged.
inline constexpr uint32_t kVisObjectFace = 7;
struct VisibilityTexel {
    uint32_t x, y, z, w;
};
static_assert(sizeof(VisibilityTexel) == 16);

struct DecodedVisibility {
    bool hit = false;
    ivec3 voxel{};
    ivec3 normal{};       // face normal (0,0,0) when face == 0
    uint32_t lodLevel = 0; // e of the hit cell (0..15)
    uint32_t steps = 0;   // clamped to 255
    float t = 0.0f;
    uint16_t material = 0;     // lodLevel 0 only (0 when lodLevel > 0)
    uint16_t storedNormal = 0; // lodLevel 0 only (0 when lodLevel > 0)
    uint32_t lodRecord = 0;    // lodLevel > 0 only: the LodRecord index (w)
    uint32_t instance = 0;     // 0 = world (or miss); s + 1 = object slot s (M8): voxel and
                               // normal are then object-local, lodLevel 0, steps 0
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
// Light cache key of a cell face: voxelKey(cellMin) | face << 48 | lodLevel << 51, face the
// visibility face code 1..6 (never 0, so a key is never 0), lodLevel the cell's e (0..15).
// Cells of different e are different entries even when they share a min corner.
constexpr uint64_t cacheKey(ivec3 v, uint32_t face, uint32_t lodLevel = 0) {
    return voxelKey(v) | (uint64_t(face & 7u) << 48) | (uint64_t(lodLevel & 15u) << 51);
}

} // namespace tv
