#include "render/voxel_renderer.hpp"

#include <string_view>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "core/log.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "render/denoise.hpp"
#include "render/hw_scene.hpp"
#include "render/light_cache.hpp"
#include "render/object_pool.hpp"
#include "render/path_reference.hpp"
#include "render/reprojection.hpp"
#include "render/voxel_scene.hpp"
#include "voxel/lod.hpp"

namespace tv {
namespace {

constexpr uint32_t kGroupSize = 8;           // must match local_size in the voxel shaders
constexpr uint64_t kMinHashCapacity = 1024;  // slots (uint64 each)
constexpr uint32_t kMaxHashEpoch = 65535;    // epochs are 16 bits in a hash slot (see hashSlotValue)
constexpr uint32_t kMaxPathBounces = 8;      // FrameUniforms::maxBounces limit
constexpr double kSunRadiusMin = 0.002;      // radians; sun disk limits of PathTraceSettings
constexpr double kSunRadiusMax = 0.2;
constexpr double kPiDouble = 3.14159265358979323846;

// Persistent buffer names, indexed by ping-pong slot.
constexpr const char* kHistoryNames[2] = {"voxel_history_0", "voxel_history_1"};
constexpr const char* kVisHistoryNames[2] = {"voxel_vis_history_0", "voxel_vis_history_1"};
constexpr const char* kTaaHistoryNames[2] = {"voxel_taa_history_0", "voxel_taa_history_1"};
constexpr const char* kCacheEntryNames[2] = {"voxel_cache_entries_0", "voxel_cache_entries_1"};
constexpr const char* kCacheLiveNames[2] = {"voxel_cache_live_0", "voxel_cache_live_1"};
constexpr const char* kCacheCarryNames[2] = {"voxel_cache_carry_0", "voxel_cache_carry_1"};

// Slot uniform buffer layout (see the top of voxel_renderer.hpp): two FrameUniforms, then the
// cache parameters of the frame and the rebuild target.
constexpr uint64_t kCacheParamsOffset = 2 * sizeof(FrameUniforms);                   // 640
constexpr uint64_t kCacheRebuildOffset = kCacheParamsOffset + sizeof(GpuCacheParams); // 736
constexpr uint64_t kUniformBytes = kCacheRebuildOffset + sizeof(GpuCacheRebuild);     // 768
static_assert(sizeof(FrameUniforms) == 320);
static_assert(kCacheParamsOffset == 640 && kCacheRebuildOffset == 736 && kUniformBytes == 768);

// Slot object buffer layout (M8): GpuInstance[kMaxObjectSlots], then voxel::BvhNode[2 *
// kMaxObjectSlots] (a binary tree over at most kMaxObjectSlots leaves has fewer nodes), then
// uint32_t[kMaxObjectSlots] (the BVH leaf slots).
constexpr VkDeviceSize kObjectNodesOffset = kMaxObjectSlots * sizeof(GpuInstance);
constexpr VkDeviceSize kObjectLeavesOffset =
    kObjectNodesOffset + 2ull * kMaxObjectSlots * sizeof(voxel::BvhNode);
constexpr VkDeviceSize kObjectBufferBytes = kObjectLeavesOffset + kMaxObjectSlots * sizeof(uint32_t);
static_assert(sizeof(GpuInstance) == 224 && sizeof(voxel::BvhNode) == 32);
constexpr uint32_t kCacheGroupSize = 64;        // 1D cache passes (see light_cache.hpp)
constexpr uint64_t kCacheMinBackground = 256;   // backgroundMax = max(this, pixels / 16)
constexpr uint64_t kCacheSmallTableSpacing = 8; // frames between rebuilds of a too-small table
constexpr VkDeviceSize kVisibleDispatchOffset = offsetof(GpuCacheCounters, visibleDispatch);
constexpr VkDeviceSize kBackgroundDispatchOffset = offsetof(GpuCacheCounters, backgroundDispatch);
constexpr VkDeviceSize kCarryDispatchOffset = offsetof(GpuCacheCounters, carryDispatch);
static_assert(kVisibleDispatchOffset == 16 && kBackgroundDispatchOffset == 28 &&
              kCarryDispatchOffset == 60);

// Floats per pixel in a GpuHistory: mean.xyz, lum2, n (checked against the struct size).
constexpr size_t kHistoryFloats = 5;
static_assert(sizeof(GpuHistory) == kHistoryFloats * sizeof(float));

// A cache setting clamped to its range; NaN gives the default (infinities clamp to the range).
float clampCacheSetting(float value, float lo, float hi, float fallback) {
    if (std::isnan(value)) return fallback;
    return std::clamp(value, lo, hi);
}

// Half float (binary16) bits to float, for the packed TAA history readback.
float halfBitsToFloat(uint32_t h) {
    const float sign = (h & 0x8000u) != 0 ? -1.0f : 1.0f;
    const uint32_t exponent = (h >> 10) & 0x1Fu;
    const uint32_t mantissa = h & 0x3FFu;
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    if (exponent == 0x1Fu)
        return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                             : std::numeric_limits<float>::quiet_NaN();
    return sign * std::ldexp(static_cast<float>(1024u + mantissa), static_cast<int>(exponent) - 25);
}

uint32_t dispatchCount(uint32_t size) {
    return (size + kGroupSize - 1) / kGroupSize;
}

// Fatal unless the format can be used as a storage image read and written without a format
// qualifier, which both voxel passes rely on (see voxel_renderer.hpp).
void requireStorageFormat(VkPhysicalDevice physical, VkFormat format, const char* name) {
    VkFormatProperties3 properties3{};
    properties3.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3;
    VkFormatProperties2 properties{};
    properties.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2;
    properties.pNext = &properties3;
    vkGetPhysicalDeviceFormatProperties2(physical, format, &properties);

    constexpr auto kRequired = static_cast<VkFormatFeatureFlags2>(
        VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
        VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT);
    if ((properties3.optimalTilingFeatures & kRequired) != kRequired)
        TV_FATAL("%s is not usable as a storage image with STORAGE_READ_WITHOUT_FORMAT and "
                 "STORAGE_WRITE_WITHOUT_FORMAT on this device (optimal tiling features 0x%llx); "
                 "the voxel passes cannot run",
                 name, static_cast<unsigned long long>(properties3.optimalTilingFeatures));
}

// The camera fields that decide kPtSameCamera (jitter excluded: it may differ per frame).
bool sameCameraFields(const FrameUniforms& a, const FrameUniforms& b) {
    return a.cameraPosition == b.cameraPosition && a.cameraRight == b.cameraRight &&
           a.cameraUp == b.cameraUp && a.cameraForward == b.cameraForward &&
           a.tanHalfFovY == b.tanHalfFovY && a.aspect == b.aspect && a.width == b.width &&
           a.height == b.height;
}

// The fields that, besides the render size and scene generation, reset the history when they
// change: the sun, the sky, the bounce count, the seed (the M4 key minus the camera), the level
// of detail (M7): LOD switched on or off, or its scale changed while on, and the backend (M11):
// hardware ray tracing (hwCullMask != 0) or the compute walk. The hwCullMask is part of the
// uniforms stored as the key (addPasses sets it before m_accumKey = uniforms).
bool sameResetKey(const FrameUniforms& a, const FrameUniforms& b) {
    return a.sunDirection == b.sunDirection && a.sunRadiance == b.sunRadiance &&
           a.sunCosAngle == b.sunCosAngle && a.skyZenith == b.skyZenith &&
           a.skyHorizon == b.skyHorizon && a.skyGround == b.skyGround &&
           a.maxBounces == b.maxBounces && a.seed == b.seed &&
           a.restirCandidates == b.restirCandidates &&
           (a.lodNodes != 0) == (b.lodNodes != 0) &&
           (a.lodNodes == 0 || a.lodScale == b.lodScale) && a.lodMinCell == b.lodMinCell &&
           (a.hwCullMask != 0) == (b.hwCullMask != 0);
}

FrameStats readMapped(const void* mapped) {
    FrameStats raw{};
    std::memcpy(&raw, mapped, sizeof raw);
    return raw;
}

VoxelFrameStats decodeStats(const FrameStats& raw, uint64_t frameNumber, uint32_t width,
                            uint32_t height) {
    VoxelFrameStats out;
    out.valid = true;
    out.frameNumber = frameNumber;
    out.width = width;
    out.height = height;
    out.uniqueVoxels = raw.uniqueVoxels;
    out.hitPixels = raw.hitPixels;
    const double pixels = static_cast<double>(width) * static_cast<double>(height);
    out.averageSteps = pixels > 0.0 ? static_cast<double>(raw.totalSteps) / pixels : 0.0;
    out.maxSteps = raw.maxSteps;
    out.hashOverflow = raw.hashOverflow;
    out.beamOverflow = raw.beamOverflow;
    return out;
}

// A GpuOnly buffer for a persistent path-tracing buffer of `bytes` bytes.
Buffer createPersistent(const Context& context, DeviceAllocator& allocator, uint64_t bytes,
                        VkBufferUsageFlags usage, const char* name) {
    BufferDesc desc;
    desc.size = static_cast<VkDeviceSize>(bytes);
    desc.usage = usage;
    desc.memory = MemoryUsage::GpuOnly;
    desc.name = name;
    return createBuffer(context, allocator, desc);
}

// Arguments of the cache passes that are the same for every pass of a frame.
struct CacheCommon {
    VkDeviceAddress frame;
    VkDeviceAddress nodes;
    VkDeviceAddress attrs;
    VkDeviceAddress materials;
    VkDeviceAddress lights;
    uint32_t rootLevel;
};

CachePush cachePush(const CacheCommon& common, VkDeviceAddress params, uint32_t mode,
                    VkDeviceAddress rebuild) {
    CachePush push{};
    push.frame = common.frame;
    push.params = params;
    push.nodes = common.nodes;
    push.attrs = common.attrs;
    push.materials = common.materials;
    push.lights = common.lights;
    push.rootLevel = common.rootLevel;
    push.mode = mode;
    push.rebuild = rebuild;
    return push;
}

// Binds a cache pipeline and pushes its constants (the passes' execute functions call this).
void recordCache(VkCommandBuffer cmd, BindlessHeap& heap, PipelineManager& pipelines,
                 PipelineHandle pipeline, const CachePush& push) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(pipeline));
    heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
    heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof push));
}

// The counters of a cache frame (host-visible copy), read after its fence.
GpuCacheCounters readCacheCounters(const void* mapped) {
    GpuCacheCounters raw{};
    std::memcpy(&raw, mapped, sizeof raw);
    return raw;
}

LightCacheStats decodeCacheStats(const GpuCacheCounters& counters, uint64_t frameNumber,
                                 uint32_t capacity, uint32_t rebuilds, uint32_t maxAge) {
    LightCacheStats out;
    out.valid = true;
    out.frameNumber = frameNumber;
    out.capacity = capacity;
    out.liveCount = counters.liveCount;
    out.visibleCount = counters.visibleCount;
    out.insertFailed = counters.insertFailed;
    out.resets = counters.resets;
    out.visibleDropped = counters.visibleDropped;
    out.carryDropped = counters.carryDropped;
    out.samplesPerEntry = counters.samplesPerEntry;
    out.rebuilds = rebuilds;
    out.maxAge = maxAge;
    return out;
}

// Copies a counters-sized region into a readback buffer and makes it visible to the host once
// the frame's fence has signalled (as stats_copy does for the stats buffer).
void recordReadbackCopy(VkCommandBuffer cmd, VkBuffer source, VkBuffer readback, VkDeviceSize bytes) {
    VkBufferCopy region{};
    region.size = bytes;
    vkCmdCopyBuffer(cmd, source, readback, 1, &region);

    VkBufferMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = readback;
    barrier.offset = 0;
    barrier.size = bytes;

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.bufferMemoryBarrierCount = 1;
    dependency.pBufferMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

// Hands a persistent buffer to the deletion queue (in-flight frames may still use it).
void retirePersistent(Buffer& buffer, const Context& context, DeviceAllocator& allocator,
                      DeletionQueue& deletions, uint64_t frameNumber) {
    if (!buffer) return;
    Buffer old = buffer;
    deletions.push(frameNumber, [ctx = &context, alloc = &allocator, old]() mutable {
        destroyBuffer(*ctx, *alloc, old);
    });
    buffer = Buffer{};
}

} // namespace

namespace {
BeamMode g_beamMode = BeamMode::On;
constexpr uint32_t kBeamTile = 8;       // pixels per tile side (the primary workgroup)
constexpr uint32_t kBeamGroup = 32;     // beam.comp local_size_x
} // namespace

void setBeamMode(BeamMode mode) { g_beamMode = mode; }
BeamMode beamMode() { return g_beamMode; }
const char* beamModeName(BeamMode mode) {
    switch (mode) {
        case BeamMode::Off: return "off";
        case BeamMode::On: return "on";
        case BeamMode::Check: return "check";
    }
    return "?";
}
namespace {
RestirMode g_restirMode = RestirMode::Off;
uint32_t g_restirCandidates = 16;
constexpr const char* kRestirResNames[3] = {"voxel_restir_0", "voxel_restir_1", "voxel_restir_2"};
} // namespace

void setRestirMode(RestirMode mode) { g_restirMode = mode; }
RestirMode restirMode() { return g_restirMode; }
const char* restirModeName(RestirMode mode) {
    switch (mode) {
        case RestirMode::Off: return "off";
        case RestirMode::Ris: return "ris";
        case RestirMode::Temporal: return "temporal";
        case RestirMode::Full: return "full";
    }
    return "?";
}
bool parseRestirMode(const char* name, RestirMode& out) {
    for (const RestirMode m : {RestirMode::Off, RestirMode::Ris, RestirMode::Temporal, RestirMode::Full}) {
        if (std::string_view(name) == restirModeName(m)) {
            out = m;
            return true;
        }
    }
    return false;
}
void setRestirCandidates(uint32_t candidates) { g_restirCandidates = std::clamp(candidates, 1u, 64u); }
uint32_t restirCandidates() { return g_restirCandidates; }

bool parseBeamMode(const char* name, BeamMode& out) {
    for (const BeamMode m : {BeamMode::Off, BeamMode::On, BeamMode::Check}) {
        if (std::string_view(name) == beamModeName(m)) {
            out = m;
            return true;
        }
    }
    return false;
}

VoxelRenderer::VoxelRenderer(const Context& context, DeviceAllocator& allocator, BindlessHeap& heap,
                             PipelineManager& pipelines, DeletionQueue& deletions,
                             uint32_t framesInFlight)
    : m_context(context), m_allocator(allocator), m_heap(heap), m_pipelines(pipelines),
      m_deletions(deletions) {
    requireStorageFormat(context.physicalDevice(), VK_FORMAT_R32G32B32A32_UINT,
                         "R32G32B32A32_UINT (visibility)");
    requireStorageFormat(context.physicalDevice(), VK_FORMAT_R16G16B16A16_SFLOAT,
                         "R16G16B16A16_SFLOAT (hdr)");
    requireStorageFormat(context.physicalDevice(), VK_FORMAT_R32G32B32A32_SFLOAT,
                         "R32G32B32A32_SFLOAT (denoise illumination and variance)");

    ComputePipelineDesc primaryDesc;
    primaryDesc.shader = "primary.comp";
    m_primary = pipelines.createCompute(primaryDesc);

    ComputePipelineDesc beamDesc;
    beamDesc.shader = "beam.comp";
    m_beam = pipelines.createCompute(beamDesc);
    ComputePipelineDesc beamCompareDesc;
    beamCompareDesc.shader = "beam_compare.comp";
    m_beamCompare = pipelines.createCompute(beamCompareDesc);

    ComputePipelineDesc shadeDesc;
    shadeDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    shadeDesc.shader = "shade.comp";
    m_shade = pipelines.createCompute(shadeDesc);

    ComputePipelineDesc pathTraceDesc;
    pathTraceDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    pathTraceDesc.shader = "pathtrace.comp";
    m_pathTrace = pipelines.createCompute(pathTraceDesc);

    ComputePipelineDesc denoisePrepDesc;
    denoisePrepDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    denoisePrepDesc.shader = "denoise_prep.comp";
    m_denoisePrep = pipelines.createCompute(denoisePrepDesc);

    ComputePipelineDesc atrousDesc;
    atrousDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    atrousDesc.shader = "atrous.comp";
    m_atrous = pipelines.createCompute(atrousDesc);

    ComputePipelineDesc remodulateDesc;
    remodulateDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    remodulateDesc.shader = "remodulate.comp";
    m_remodulate = pipelines.createCompute(remodulateDesc);

    ComputePipelineDesc taaDesc;
    taaDesc.specVariants = true; // M13b: nospec module while the scene has no specular material
    taaDesc.shader = "taa.comp";
    m_taa = pipelines.createCompute(taaDesc);

    const auto cachePipeline = [&pipelines](const char* shader) {
        ComputePipelineDesc desc;
        desc.shader = shader;
        desc.specVariants = std::string_view(shader) == "cache_refresh.comp"; // M13b, as above
        return pipelines.createCompute(desc);
    };
    m_cacheBegin = cachePipeline("cache_begin.comp");
    m_cacheArgs = cachePipeline("cache_args.comp");
    m_cacheRefresh = cachePipeline("cache_refresh.comp");
    m_cacheCommit = cachePipeline("cache_commit.comp");
    m_cacheRebuild = cachePipeline("cache_rebuild.comp");
    m_cacheRebuildFinish = cachePipeline("cache_rebuild_finish.comp");
    if (context.rayTracingEnabled()) {
        // M11: the hardware variants of the four passes that trace, and the scene they trace.
        const auto hwPipeline = [&pipelines](const char* shader) {
            ComputePipelineDesc desc;
            desc.shader = shader;
            desc.specVariants = std::string_view(shader) != "primary.comp"; // M13b, as above
            desc.variant = "hw";
            return pipelines.createCompute(desc);
        };
        m_primaryHw = hwPipeline("primary.comp");
        m_shadeHw = hwPipeline("shade.comp");
        m_pathTraceHw = hwPipeline("pathtrace.comp");
        m_cacheRefreshHw = hwPipeline("cache_refresh.comp");
        m_hwScene = std::make_unique<HwScene>(context, allocator);
    }
    m_cacheMaxAge = kCacheMaxAge;
    {
        // Largest buffer the device allows: one table, the results and the lists are all
        // single buffers (Vulkan 1.1 maxMemoryAllocationSize, Vulkan 1.3 maxBufferSize).
        VkPhysicalDeviceVulkan13Properties props13{};
        props13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        VkPhysicalDeviceVulkan11Properties props11{};
        props11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
        props11.pNext = &props13;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &props11;
        vkGetPhysicalDeviceProperties2(context.physicalDevice(), &props2);
        m_maxBufferBytes = std::min<uint64_t>(props11.maxMemoryAllocationSize, props13.maxBufferSize);
        // Largest power of two entries with entries * sizeof(GpuCacheEntry) <= the limit.
        const uint64_t fit = std::min<uint64_t>(m_maxBufferBytes / sizeof(GpuCacheEntry), kCacheMaxEntries);
        m_maxTableEntries = fit == 0 ? 0u : static_cast<uint32_t>(std::bit_floor(fit));
    }
    m_framesInFlight = framesInFlight;

    m_slots.resize(framesInFlight);
    for (Slot& slot : m_slots) {
        // This frame's uniforms, then a copy of the previous path-traced frame's (at +320),
        // then the cache parameters (kCacheParamsOffset) and rebuild target (kCacheRebuildOffset).
        BufferDesc uniformsDesc;
        uniformsDesc.size = kUniformBytes;
        uniformsDesc.usage = 0; // read through its device address only
        uniformsDesc.memory = MemoryUsage::Upload;
        uniformsDesc.name = "voxel frame uniforms";
        slot.uniforms = createBuffer(context, allocator, uniformsDesc);

        BufferDesc readbackDesc;
        readbackDesc.size = sizeof(FrameStats);
        readbackDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        readbackDesc.memory = MemoryUsage::Readback;
        readbackDesc.name = "voxel stats readback";
        slot.statsReadback = createBuffer(context, allocator, readbackDesc);

        BufferDesc cacheReadbackDesc;
        cacheReadbackDesc.size = sizeof(GpuCacheCounters);
        cacheReadbackDesc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        cacheReadbackDesc.memory = MemoryUsage::Readback;
        cacheReadbackDesc.name = "voxel cache counters readback";
        slot.cacheReadback = createBuffer(context, allocator, cacheReadbackDesc);

        BufferDesc cacheSourceDesc;
        cacheSourceDesc.size = sizeof(GpuCacheParams);
        cacheSourceDesc.usage = 0; // read through its device address only
        cacheSourceDesc.memory = MemoryUsage::Upload;
        cacheSourceDesc.name = "voxel cache rebuild source";
        slot.cacheSource = createBuffer(context, allocator, cacheSourceDesc);

        BufferDesc objectsDesc;
        objectsDesc.size = kObjectBufferBytes;
        objectsDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; // + SHADER_DEVICE_ADDRESS
        objectsDesc.memory = MemoryUsage::Upload;
        objectsDesc.name = "voxel objects";
        slot.objects = createBuffer(context, allocator, objectsDesc);
    }

    BufferDesc statsDesc;
    statsDesc.size = sizeof(FrameStats);
    statsDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    statsDesc.memory = MemoryUsage::GpuOnly;
    statsDesc.name = "voxel stats";
    m_stats = createBuffer(context, allocator, statsDesc);
}

void VoxelRenderer::consumeBeamCheck(Slot& slot) {
    if (!slot.beamChecked) return;
    slot.beamChecked = false;
    const FrameStats raw = readMapped(slot.statsReadback.mapped());
    ++m_beamCheckFrames;
    m_beamCheckPixels += static_cast<uint64_t>(slot.width) * slot.height;
    m_beamCheckMismatch += raw.beamMismatch;
    m_beamCheckOverflow += raw.beamOverflow;
    if (raw.beamMismatch != 0) {
        TV_LOG_ERROR("beam-check: frame %llu: %u of %u pixels differ with the beam on",
                     static_cast<unsigned long long>(slot.frameNumber), raw.beamMismatch,
                     slot.width * slot.height);
    }
}

bool VoxelRenderer::beamCheckFailed() {
    for (Slot& slot : m_slots) consumeBeamCheck(slot);
    return m_beamCheckMismatch != 0;
}

VoxelRenderer::~VoxelRenderer() {
    for (Slot& slot : m_slots) consumeBeamCheck(slot);
    if (m_beamCheckFrames != 0) {
        TV_LOG_INFO("beam-check: %llu frames, %llu pixels compared, %llu differ with the beam on (steps excluded), "
                    "overflow tiles %llu",
                    static_cast<unsigned long long>(m_beamCheckFrames),
                    static_cast<unsigned long long>(m_beamCheckPixels),
                    static_cast<unsigned long long>(m_beamCheckMismatch),
                    static_cast<unsigned long long>(m_beamCheckOverflow));
        TV_LOG_INFO("beam-check: %s", m_beamCheckMismatch == 0 ? "PASSED" : "FAILED");
    }
    destroyBuffer(m_context, m_allocator, m_beamTiles);
    destroyBuffer(m_context, m_allocator, m_beamRef);
    for (Slot& slot : m_slots) {
        destroyBuffer(m_context, m_allocator, slot.uniforms);
        destroyBuffer(m_context, m_allocator, slot.statsReadback);
        destroyBuffer(m_context, m_allocator, slot.cacheReadback);
        destroyBuffer(m_context, m_allocator, slot.cacheSource);
        destroyBuffer(m_context, m_allocator, slot.objects);
        destroyBuffer(m_context, m_allocator, slot.water);
    }
    destroyBuffer(m_context, m_allocator, m_hashSet);
    destroyBuffer(m_context, m_allocator, m_stats);
    for (uint32_t i = 0; i < 2; ++i) {
        destroyBuffer(m_context, m_allocator, m_cacheEntries[i]);
        destroyBuffer(m_context, m_allocator, m_cacheLive[i]);
    }
    destroyBuffer(m_context, m_allocator, m_cacheCounters);
    destroyBuffer(m_context, m_allocator, m_cacheVisible);
    destroyBuffer(m_context, m_allocator, m_cacheResults);
    for (Buffer& b : m_restirRes) destroyBuffer(m_context, m_allocator, b);
    destroyBuffer(m_context, m_allocator, m_restirDirect);
    for (uint32_t i = 0; i < 2; ++i) {
        destroyBuffer(m_context, m_allocator, m_cacheCarry[i]);
        destroyBuffer(m_context, m_allocator, m_history[i]);
        destroyBuffer(m_context, m_allocator, m_visHistory[i]);
        destroyBuffer(m_context, m_allocator, m_taaHistory[i]);
    }
}

void VoxelRenderer::sceneEdited() {
    m_sceneEdited = true;
    // With maxSamples the edited view must converge again: the still count restarts (the history
    // itself is kept, see addPasses).
    m_stillSamples = 0;
}

void VoxelRenderer::beginFrame(uint32_t slot, uint64_t frameNumber) {
    m_slot = slot;
    m_frameNumber = frameNumber;
    Slot& s = m_slots[slot];
    consumeBeamCheck(s);
    if (s.counted) {
        m_lastStats = decodeStats(readMapped(s.statsReadback.mapped()), s.frameNumber, s.width,
                                  s.height);
        // Dev aid for the M14b measurements: TV_LOG_STEPS=1 logs the traversal steps of every
        // counted frame as it is read back (beam on/off compare, docs/PLAN.md "Beam pre-pass").
        static const bool logSteps = std::getenv("TV_LOG_STEPS") != nullptr;
        if (logSteps) {
            TV_LOG_INFO("steps: frame %llu beam %s: avg %.3f max %u hits %u beam overflow tiles %u",
                        static_cast<unsigned long long>(m_lastStats.frameNumber),
                        beamModeName(g_beamMode),
                        m_lastStats.averageSteps, m_lastStats.maxSteps, m_lastStats.hitPixels,
                        m_lastStats.beamOverflow);
        }
    } else {
        m_lastStats = VoxelFrameStats{}; // valid == false: the slot's last frame did not count
    }

    // Light cache counters of this slot's last cache frame (readbacks from before the last reset
    // are stale and ignored). The first readback after a rebuild adapts maxAge: still at least
    // 3/8 of the capacity halves it (down to kCacheMinAge), under 1/8 doubles it (up to
    // kCacheMaxAge); see render/light_cache.hpp.
    if (s.cacheCounted && s.cacheFrame >= m_cacheResetFrame) {
        const GpuCacheCounters counters = readCacheCounters(s.cacheReadback.mapped());
        if (m_rebuildAwaitingRead && s.cacheFrame >= m_lastRebuildFrame) {
            const uint64_t live8 = 8ull * counters.liveCount;
            const uint64_t capacity = m_cacheCapacity;
            if (live8 >= 3ull * capacity) {
                if (m_cacheMaxAge > kCacheMinAge) {
                    m_cacheMaxAge = std::max(kCacheMinAge, m_cacheMaxAge / 2);
                } else {
                    // Still 3/8 full after a rebuild at the minimum age: the table is too small.
                    m_tableTooSmall = true;
                    if (!m_warnedTableSmall) {
                        m_warnedTableSmall = true;
                        TV_LOG_WARN("light cache table too small for this scene: raise --cache-entries "
                                    "(rebuilds at most every %llu frames)",
                                    static_cast<unsigned long long>(kCacheSmallTableSpacing));
                    }
                }
            } else if (live8 < capacity) {
                m_cacheMaxAge = std::min(kCacheMaxAge, m_cacheMaxAge * 2);
            }
            m_rebuildAwaitingRead = false;
        }
        m_cacheStats = decodeCacheStats(counters, s.cacheFrame, m_cacheCapacity, m_cacheRebuilds,
                                        m_cacheMaxAge);
    }
}

bool VoxelRenderer::hardwareRtAvailable() const {
    return m_hwScene != nullptr;
}

void VoxelRenderer::hwSceneUploaded(voxel::TreeView tree, uint32_t rootLevel) {
    if (m_hwScene) m_hwScene->rebuildAll(tree, rootLevel);
}

void VoxelRenderer::hwChunksChanged(voxel::TreeView tree, uint32_t rootLevel,
                                    std::span<const ivec3> chunks) {
    if (m_hwScene && !chunks.empty()) m_hwScene->chunksChanged(tree, rootLevel, chunks);
}

void VoxelRenderer::setHwCompactMinKiB(uint32_t kib) {
    if (m_hwScene) m_hwScene->setCompactMinKiB(kib);
}

HwSceneStats VoxelRenderer::hwStats() const {
    return m_hwScene ? m_hwScene->stats() : HwSceneStats{};
}

ImageHandle VoxelRenderer::addPasses(RenderGraph& graph, const GpuVoxelScene& scene, ImageHandle hdr,
                                     const VoxelFrameParams& params) {
    TV_ASSERT(scene.valid(), "VoxelRenderer::addPasses: scene is not uploaded");
    TV_ASSERT(params.renderExtent.width > 0 && params.renderExtent.height > 0,
              "VoxelRenderer::addPasses: empty render extent");

    Slot& slot = m_slots[m_slot];
    const uint32_t width = params.renderExtent.width;
    const uint32_t height = params.renderExtent.height;
    const bool beamEnabled = g_beamMode != BeamMode::Off;
    const bool beamCheckMode = g_beamMode == BeamMode::Check;
    const bool counting = params.countUnique || beamCheckMode; // the check reads its result from the stats
    const PathTraceSettings& pt = params.pathTrace;
    const bool historyView = params.view == DebugView::History;
    const bool cacheView = params.view == DebugView::Cache;
    // Path traced views keep history; the colour passes (denoise, TAA) belong to PathTraced.
    // The Cache view is path traced too (pathtrace runs for it; shade draws it from the cache).
    const bool pathView = params.view == DebugView::PathTraced || historyView || cacheView;
    // The light cache passes run in the path traced views while the cache is on (M6).
    // Render-size buffers of the cache (results: 5 per pixel + the background window; carry
    // lists: 4 per pixel). If they do not fit the device's buffer limit, the cache is off for
    // this size.
    const uint64_t pixels = static_cast<uint64_t>(width) * height;
    const uint64_t backgroundMax =
        pt.cacheBackground != 0 ? pt.cacheBackground : std::max(kCacheMinBackground, pixels / 16);
    const uint64_t resultCount = 5 * pixels + backgroundMax;
    const uint64_t cacheLargest = std::max<uint64_t>(resultCount * sizeof(GpuCacheResult),
                                                     4 * pixels * sizeof(uint32_t));
    const bool cacheFitsDevice = m_maxTableEntries != 0 && cacheLargest <= m_maxBufferBytes;
    if (pathView && pt.lightCache && !cacheFitsDevice && !m_warnedResultsSize) {
        m_warnedResultsSize = true;
        TV_LOG_WARN("light cache off at %ux%u: its results buffer (%llu bytes) exceeds the device "
                    "buffer limit (%llu bytes)",
                    width, height, static_cast<unsigned long long>(cacheLargest),
                    static_cast<unsigned long long>(m_maxBufferBytes));
    }
    const bool cacheActive = pathView && pt.lightCache && cacheFitsDevice;
    const bool cacheShade = cacheActive && cacheView;
    const bool denoise = params.view == DebugView::PathTraced && pt.denoise;
    const bool taa = params.view == DebugView::PathTraced && pt.taa;

    // Imports. The hash set and stats buffers are only declared in counted frames.
    BufferHandle hashH{};
    BufferHandle statsH{};
    bool clearHash = false; // this frame's stats_clear pass must clear the hash set
    uint32_t hashEpoch = 0; // this frame's epoch (0 when not counting)
    if (counting) {
        // Grow the hash set to the capacity the render size needs (never shrinks). The old
        // buffer may still be used by in-flight frames, so it is destroyed once this frame has
        // completed. A new set is cleared (epoch 0 means "needs a clear").
        const uint64_t need =
            std::max<uint64_t>(kMinHashCapacity, 2ull * static_cast<uint64_t>(width) * height);
        bool hashFresh = false;
        if (!m_hashSet || m_hashCapacity < need) {
            uint64_t capacity = kMinHashCapacity;
            while (capacity < need) capacity <<= 1;
            if (m_hashSet) {
                Buffer old = m_hashSet;
                m_deletions.push(m_frameNumber,
                                 [context = &m_context, allocator = &m_allocator, old]() mutable {
                                     destroyBuffer(*context, *allocator, old);
                                 });
                m_hashSet = Buffer{};
            }
            BufferDesc desc;
            desc.size = capacity * sizeof(uint64_t);
            desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            desc.memory = MemoryUsage::GpuOnly;
            desc.name = "voxel hash set";
            m_hashSet = createBuffer(m_context, m_allocator, desc);
            m_hashCapacity = capacity;
            m_hashEpoch = 0;
            hashFresh = true;
        }

        // Epoch 1..kMaxHashEpoch, one per counted frame. Entries of an older epoch count as
        // empty, so the set is cleared only when it is new or the epoch wraps back to 1.
        if (m_hashEpoch == 0 || m_hashEpoch >= kMaxHashEpoch) {
            m_hashEpoch = 1;
            clearHash = true;
        } else {
            ++m_hashEpoch;
        }
        hashEpoch = m_hashEpoch;

        hashH = graph.importBuffer("voxel_hash", m_hashSet.handle, m_hashSet.size, m_hashSet.address,
                                   hashFresh ? Access::None : Access::ComputeWrite,
                                   Access::ComputeWrite);
        statsH = graph.importBuffer("voxel_stats", m_stats.handle, m_stats.size, m_stats.address,
                                    Access::TransferSrc, Access::TransferSrc);
        m_lastCountedSlot = m_slot;
    }

    // Per-frame constants, written before any pass so the GPU sees them after submit.
    FrameUniforms uniforms{};
    fillCameraUniforms(params.camera, width, height, uniforms);
    uniforms.sunDirection = normalize(params.sunDirection);
    uniforms.time = params.time;
    uniforms.debugView = static_cast<uint32_t>(params.view);
    uniforms.frameIndex = static_cast<uint32_t>(m_frameNumber & 0xffffffffull);
    uniforms.countUnique = counting ? 1u : 0u;
    uniforms.extent = scene.extent();
    uniforms.hashEpoch = hashEpoch;
    uniforms.exposure = params.exposure;
    if (taa) {
        // Sub-pixel jitter exists only for TAA to resolve; other views are not jittered.
        const vec2 jitter = haltonJitter(m_frameNumber);
        uniforms.jitterX = jitter.x;
        uniforms.jitterY = jitter.y;
    }

    // Path tracer inputs. sunCosAngle is stored as float and the cone solid angle is taken
    // from that same float (see pt inputs in voxel_renderer.hpp), so the GPU and CPU agree.
    const double sunRadius = std::clamp(static_cast<double>(pt.sunAngularRadius), kSunRadiusMin,
                                        kSunRadiusMax);
    uniforms.sunCosAngle = static_cast<float>(std::cos(sunRadius));
    const double oneMinusCos = 1.0 - static_cast<double>(uniforms.sunCosAngle);
    uniforms.sunRadiance =
        pt.sunIrradiance / static_cast<float>(2.0 * kPiDouble * oneMinusCos);
    uniforms.skyZenith = pt.skyZenith;
    uniforms.skyHorizon = pt.skyHorizon;
    uniforms.skyGround = pt.skyGround;
    uniforms.maxBounces = std::min(pt.maxBounces, kMaxPathBounces);
    uniforms.seed = pt.seed;
    uniforms.lightCount = scene.lightCount();
    uniforms.lightTotalPower = scene.lightTotalPower();
    // M14c: the candidates are only used by the path traced views, with lights and a ray budget.
    uniforms.restirCandidates = (g_restirMode != RestirMode::Off && pathView && scene.lightCount() > 0 &&
                                 pt.maxBounces > 0)
                                    ? g_restirCandidates : 0u;
    // Level of detail (M7, voxel/lod.hpp): the same LodView for every traversal of the frame.
    // Truncated nodes (M12, lod.hpp "Truncation") need the LOD nodes and records bound even with
    // the distance LOD off; then lodScale stays 0 (no distance leaves).
    // M13c detail floor: the LOD data is bound with it too (LodView::enabled is true with
    // minCell > 1 and nodes present), so the GPU and CPU see the same floor.
    const bool floorOn = params.lod.minCell > 1;
    TV_ASSERT(params.lod.minCell <= 1 ||
                  (std::has_single_bit(static_cast<uint32_t>(params.lod.minCell)) &&
                   params.lod.minCell <= 128),
              "LodSettings::minCell %d: a power of two in 2..128", params.lod.minCell);
    const bool lodBound = params.lod.enabled || params.lod.truncated || floorOn;
    uniforms.lodScale =
        params.lod.enabled ? voxel::lodScale(params.lod.bias, uniforms.tanHalfFovY, height) : 0.0f;
    uniforms.lodMinCell = floorOn ? static_cast<uint32_t>(params.lod.minCell) : 0u;
    uniforms.hasGlass = scene.hasGlass() ? 1u : 0u; // M13b: the glass shadow walk (pt_path.glsl)
    uniforms.hasSpecular = scene.hasSpecular() ? 1u : 0u; // M13b: skips the BSDF kind loads
    uniforms.lodNodes = lodBound ? scene.lod() : 0;
    uniforms.lodRecords = lodBound ? scene.lodRecords() : 0;

    // M11 backend. Hardware with the scene available (and decomposable: rootLevel >= 2): the
    // hw_build pass (below) writes hwTlas and hwPrims once the build is recorded; the cull mask
    // is known now. Otherwise the compute backend (hwCullMask 0).
    if (params.backend == TraceBackend::Hardware && !m_hwScene && !m_warnedHwUnavailable) {
        m_warnedHwUnavailable = true;
        TV_LOG_WARN("hardware ray tracing requested but unavailable: using the compute backend");
    }
    if (params.backend == TraceBackend::Hardware && m_hwScene && !m_hwScene->decomposable() &&
        !m_warnedHwDecompose) {
        m_warnedHwDecompose = true;
        TV_LOG_WARN("hardware ray tracing requested but the scene cannot be decomposed (root level "
                    "below 2): using the compute backend");
    }
    const bool useHw = params.backend == TraceBackend::Hardware && m_hwScene != nullptr &&
                       m_hwScene->decomposable();
    m_lastBackend = useHw ? TraceBackend::Hardware : TraceBackend::Compute;
    // M14b: the beam pre-pass serves the compute walk; the ray query backend skips empty space in
    // the TLAS and takes no beam start.
    const bool beamOn = beamEnabled && !useHw;
    const bool beamCheck = beamCheckMode && beamOn;
    if (useHw) {
        // The coarse boxes are traversed exactly when the shader's LOD view is on (lodNodes),
        // not when the params ask for LOD: lodNodes is 0 without a LOD buffer.
        uniforms.hwCullMask =
            kHwMaskFine | kHwMaskObject |
            ((uniforms.lodNodes != 0 && m_hwScene->hasCoarse()) ? kHwMaskCoarse : 0u);
    }

    // Moving objects (M8). Slot s = params.objects[s]; slots whose shape is not resident are
    // inactive. The instance records, BVH nodes and leaf slots go into this slot's objects
    // buffer (the frame's own, like the uniforms). A change of the slots since the previous call
    // (count, activity, shape, an active slot that moved, or an active slot whose matrices differ
    // from the last frame's, e.g. a teleport with prevTransform = transform) sets
    // m_objectsChanged, which the next path-traced frame reports as kPtObjectsMoved, and restarts
    // the still count.
    const uint32_t objectCount =
        static_cast<uint32_t>(std::min<size_t>(params.objects.size(), kMaxObjectSlots));
    if (params.objects.size() > kMaxObjectSlots && !m_warnedObjectSlots) {
        m_warnedObjectSlots = true;
        TV_LOG_WARN("%zu voxel objects exceed the %u object slots: the rest are ignored",
                    params.objects.size(), kMaxObjectSlots);
    }
    std::vector<voxel::ObjectSlot> objectSlots =
        voxel::makeSlots(params.objects.first(objectCount));
    std::vector<const voxel::VoxelTree*> objectShapes(objectCount);
    for (uint32_t s = 0; s < objectCount; ++s) {
        objectShapes[s] = params.objects[s].shape;
        if (objectSlots[s].active &&
            (!params.objectPool || params.objectPool->address(objectShapes[s]).nodes == 0))
            objectSlots[s].active = false;
    }
    bool objectsChanged = objectSlots.size() != m_lastSlots.size();
    for (uint32_t s = 0; s < objectCount && !objectsChanged; ++s) {
        const voxel::ObjectSlot& now = objectSlots[s];
        const voxel::ObjectSlot& last = m_lastSlots[s];
        objectsChanged = now.active != last.active || objectShapes[s] != m_lastShapes[s] ||
                         (now.active && now.moved) ||
                         (now.active && last.active &&
                          (std::memcmp(&now.objectToWorld, &last.objectToWorld, sizeof(voxel::Mat3x4)) != 0 ||
                           std::memcmp(&now.worldToObject, &last.worldToObject, sizeof(voxel::Mat3x4)) != 0));
    }
    if (objectsChanged || params.waterMoved) { // M10: the water surface moved (same cap)
        m_objectsChanged = true;
        m_stillSamples = 0; // as sceneEdited(): the moved content must converge again
    }

    std::vector<GpuInstance> objectInstances(objectCount);
    if (params.objectPool) {
        for (uint32_t s = 0; s < objectCount; ++s)
            objectInstances[s] = makeGpuInstance(objectSlots[s], objectShapes[s], *params.objectPool);
    }
    const voxel::InstanceBvh bvh = voxel::buildInstanceBvh(objectSlots);
    TV_ASSERT(bvh.nodes.size() <= 2ull * kMaxObjectSlots && bvh.leafSlots.size() <= kMaxObjectSlots,
              "VoxelRenderer::addPasses: instance BVH exceeds the object buffer");
    {
        uint8_t* base = static_cast<uint8_t*>(slot.objects.mapped());
        if (objectCount > 0)
            std::memcpy(base, objectInstances.data(), objectCount * sizeof(GpuInstance));
        if (!bvh.nodes.empty())
            std::memcpy(base + kObjectNodesOffset, bvh.nodes.data(),
                        bvh.nodes.size() * sizeof(voxel::BvhNode));
        if (!bvh.leafSlots.empty())
            std::memcpy(base + kObjectLeavesOffset, bvh.leafSlots.data(),
                        bvh.leafSlots.size() * sizeof(uint32_t));
    }
    uniforms.instances = slot.objects.address;
    uniforms.bvhNodes = slot.objects.address + kObjectNodesOffset;
    uniforms.bvhLeafSlots = slot.objects.address + kObjectLeavesOffset;
    uniforms.instanceCount = objectCount;
    uniforms.bvhNodeCount = static_cast<uint32_t>(bvh.nodes.size());
    m_lastSlots = objectSlots;
    m_lastInstances = objectInstances;
    m_lastShapes = objectShapes;

    // Water (M10, voxel/water_surface.hpp, FrameUniforms::water*): the cells go into this slot's
    // water buffer (Upload, grown as needed; a replaced buffer is retired, since in-flight frames
    // of this slot may still read it). Null or empty water: waterWidth 0 and no cells uploaded.
    const voxel::WaterSurface* water = params.water;
    if (water != nullptr && !water->empty()) {
        const uint64_t cellCount = static_cast<uint64_t>(water->width) * water->depth;
        TV_ASSERT(water->cells.size() == cellCount, "VoxelRenderer::addPasses: water cells %zu for %llu",
                  water->cells.size(), static_cast<unsigned long long>(cellCount));
        const uint64_t bytes = cellCount * sizeof(uint32_t);
        if (!slot.water || slot.waterBytes < bytes) {
            const uint64_t capacity = std::max<uint64_t>(bytes, 2ull * slot.waterBytes);
            retirePersistent(slot.water, m_context, m_allocator, m_deletions, m_frameNumber);
            BufferDesc waterDesc;
            waterDesc.size = capacity;
            waterDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; // + SHADER_DEVICE_ADDRESS
            waterDesc.memory = MemoryUsage::Upload;
            waterDesc.name = "voxel water cells";
            slot.water = createBuffer(m_context, m_allocator, waterDesc);
            slot.waterBytes = capacity;
        }
        std::memcpy(slot.water.mapped(), water->cells.data(), bytes);
        uniforms.waterCells = slot.water.address;
        uniforms.waterOriginX = water->originX;
        uniforms.waterOriginZ = water->originZ;
        uniforms.waterWidth = water->width;
        uniforms.waterDepth = water->depth;
        uniforms.waterCellLog2 = water->cellLog2;
        uniforms.waterBaseY = water->baseY;
        uniforms.waterMinY = water->minY();
        uniforms.waterMaxY = water->maxY();
        uniforms.waterMaterial = water->material;
    } else {
        uniforms.waterCells = slot.objects.address; // any valid address: waterWidth == 0
        uniforms.waterWidth = 0;
        uniforms.waterMaterial = 0;
    }

    // The previous path-traced frame's uniforms. Copied into this slot after this frame's own,
    // so the path tracer and TAA read the previous camera from this slot's buffer.
    const FrameUniforms prevCopy = m_accumKey;

    // History (path traced views). The buffers are (re)created together at the render size; any
    // change to the reset key restarts the history (n = 0) and this frame overwrites it.
    bool reset = false;        // kPtResetHistory
    bool havePrev = false;     // kPtHavePrev
    bool sameCamera = false;   // kPtSameCamera
    bool trace = false;        // kPtTraceSample
    bool taaHavePrev = false;  // kTaaHavePrev
    bool edited = false;       // kPtEdited
    bool objectsMoved = false; // kPtObjectsMoved
    uint32_t sampleIndex = 0;
    uint32_t readIdx = m_cur;  // previous frame's history, visibility and TAA buffers
    uint32_t writeIdx = m_cur; // this frame's; flipped below, so m_cur is always the last written
    if (pathView) {
        bool recreated = false;
        if (!m_history[0] || width != m_accumWidth || height != m_accumHeight) {
            for (uint32_t i = 0; i < 2; ++i) {
                retirePersistent(m_history[i], m_context, m_allocator, m_deletions, m_frameNumber);
                retirePersistent(m_visHistory[i], m_context, m_allocator, m_deletions, m_frameNumber);
                retirePersistent(m_taaHistory[i], m_context, m_allocator, m_deletions, m_frameNumber);
            }
            for (uint32_t i = 0; i < 2; ++i) {
                m_history[i] = createPersistent(m_context, m_allocator, pixels * sizeof(GpuHistory),
                                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                kHistoryNames[i]);
                m_visHistory[i] = createPersistent(m_context, m_allocator,
                                                   pixels * sizeof(VisibilityTexel),
                                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                   kVisHistoryNames[i]);
                m_taaHistory[i] = createPersistent(m_context, m_allocator, pixels * sizeof(uint32_t) * 2,
                                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                   kTaaHistoryNames[i]);
            }
            m_accumWidth = width;
            m_accumHeight = height;
            recreated = true;
        }

        reset = recreated || !m_lastPathTraced || !sameResetKey(uniforms, m_accumKey) ||
                scene.generation() != m_accumGeneration || pt.historyCap != m_lastSettings.historyCap;
        havePrev = m_lastPathTraced && !recreated;
        sameCamera = havePrev && sameCameraFields(uniforms, m_accumKey);
        if (reset) {
            m_accumSamples = 0;
            m_taaValid = false;
        }
        // The still count (for maxSamples) restarts on a reset or a camera change; the history
        // itself does not (a camera change reprojects it).
        if (reset || !sameCamera) m_stillSamples = 0;
        edited = m_sceneEdited;
        m_sceneEdited = false;
        objectsMoved = m_objectsChanged;
        m_objectsChanged = false;
        trace = pt.maxSamples == 0 || m_stillSamples < pt.maxSamples;
        sampleIndex = m_accumSamples;
        if (trace) {
            ++m_accumSamples;
            ++m_stillSamples;
        }
        taaHavePrev = taa && m_taaValid;

        readIdx = m_cur;
        writeIdx = 1u - m_cur;
        m_cur = writeIdx;
        m_prevUniforms = prevCopy;
        m_accumKey = uniforms;
        m_accumGeneration = scene.generation();
        m_lastSettings = pt;
    }

    // ReSTIR DI (M14c): the reservoir buffers at the render size, which of them are this frame's
    // work buffers, and whether the previous frame's final reservoirs may be reused (not after a
    // reset, an edit, a change of the light list, mode or candidate count, or a frame that
    // traced no sample).
    const bool restirOn = pathView && trace && uniforms.restirCandidates != 0;
    const RestirMode restirMd = restirOn ? g_restirMode : RestirMode::Off;
    uint32_t restirA = 0;    // initial reservoirs (and the spatial output)
    uint32_t restirB = 0;    // the temporal output
    uint32_t restirPrev = 0; // the previous final reservoirs
    bool restirHavePrev = false;
    // Memory (16 B per reservoir, 16 B of direct light per pixel): `ris` keeps only this frame's initial
    // reservoirs (one buffer, 32 B per pixel); temporal and full also need the previous final ones and a
    // second work buffer (three, 64 B per pixel: 530 MB at 3840x2160). All are freed when the mode is off.
    const uint32_t restirBuffers = restirMd == RestirMode::Ris ? 1u : 3u;
    if (restirOn) {
        if (!m_restirRes[0] || m_restirPixels != pixels || m_restirBuffers != restirBuffers) {
            for (Buffer& b : m_restirRes) retirePersistent(b, m_context, m_allocator, m_deletions, m_frameNumber);
            retirePersistent(m_restirDirect, m_context, m_allocator, m_deletions, m_frameNumber);
            for (uint32_t i = 0; i < restirBuffers; ++i) {
                m_restirRes[i] = createPersistent(m_context, m_allocator, pixels * sizeof(GpuReservoir),
                                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kRestirResNames[i]);
            }
            m_restirDirect = createPersistent(m_context, m_allocator, pixels * 4 * sizeof(float),
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "voxel_restir_direct");
            m_restirPixels = pixels;
            m_restirBuffers = restirBuffers;
            m_restirFinal = 0;
            m_restirPrevValid = false;
        }
        restirPrev = m_restirFinal;
        restirA = restirBuffers == 1u ? 0u : (restirPrev + 1) % 3;
        restirB = restirBuffers == 1u ? 0u : (restirPrev + 2) % 3;
        restirHavePrev = (restirMd == RestirMode::Temporal || restirMd == RestirMode::Full) &&
                         m_restirPrevValid && !reset && havePrev && !edited &&
                         scene.lightsGeneration() == m_restirLightsGen &&
                         m_restirLastMode == restirMd &&
                         m_restirLastCandidates == uniforms.restirCandidates;
        m_restirFinal = restirMd == RestirMode::Temporal ? restirB : restirA;
        m_restirLastMode = restirMd;
        m_restirLastCandidates = uniforms.restirCandidates;
        m_restirLightsGen = scene.lightsGeneration();
        m_restirPrevValid = true;
        if (m_restir == kInvalidPipeline) {
            ComputePipelineDesc desc;
            desc.shader = "restir.comp";
            desc.specVariants = true;
            m_restir = m_pipelines.createCompute(desc);
            if (m_hwScene) {
                desc.variant = "hw";
                m_restirHw = m_pipelines.createCompute(desc);
            }
        }
    } else {
        m_restirPrevValid = false;
        if (g_restirMode == RestirMode::Off && m_restirRes[0]) {
            for (Buffer& b : m_restirRes) retirePersistent(b, m_context, m_allocator, m_deletions, m_frameNumber);
            retirePersistent(m_restirDirect, m_context, m_allocator, m_deletions, m_frameNumber);
            m_restirPixels = 0;
            m_restirBuffers = 0;
        }
    }

    // Light cache state (M6): buffers at the current sizes, resets, and the eviction decision.
    const uint32_t cacheCap = std::clamp<uint32_t>(pt.cacheCap, 16u, 65535u);
    const uint32_t cacheSamples = std::clamp<uint32_t>(pt.cacheSamples, 1u, 16u);
    const uint32_t srcTable = m_cacheCur;  // the table before any rebuild
    uint32_t cacheDst = m_cacheCur;        // the table this frame uses (after a rebuild)
    const uint32_t carryOut = m_cacheCarryOut; // carry list this frame's refresh appends to
    bool cacheReset = false;               // fill the table and the counters this frame
    bool carryFresh = false;               // carry lists recreated: their last count is stale
    bool rebuild = false;                  // evict: rebuild into the other table this frame
    GpuCacheParams cacheParams{};          // written at kCacheParamsOffset
    GpuCacheRebuild cacheRebuild{};        // written at kCacheRebuildOffset when rebuild
    if (cacheActive) {
        uint32_t capacity = std::bit_ceil(std::clamp(pt.cacheEntries, kCacheMinEntries, kCacheMaxEntries));
        if (capacity > m_maxTableEntries) {
            if (!m_warnedEntriesClamp) {
                m_warnedEntriesClamp = true;
                TV_LOG_WARN("light cache table clamped from %u to %u entries: one table (32 bytes per "
                            "entry) must fit the device buffer limit (%llu bytes)",
                            capacity, m_maxTableEntries, static_cast<unsigned long long>(m_maxBufferBytes));
            }
            capacity = m_maxTableEntries;
        }
        bool created = false;
        if (!m_cacheEntries[0] || capacity != m_cacheCapacity) {
            for (uint32_t i = 0; i < 2; ++i) {
                retirePersistent(m_cacheEntries[i], m_context, m_allocator, m_deletions, m_frameNumber);
                retirePersistent(m_cacheLive[i], m_context, m_allocator, m_deletions, m_frameNumber);
                m_cacheEntries[i] = createPersistent(
                    m_context, m_allocator, static_cast<uint64_t>(capacity) * sizeof(GpuCacheEntry),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    kCacheEntryNames[i]);
                m_cacheLive[i] = createPersistent(m_context, m_allocator,
                                                  static_cast<uint64_t>(capacity) * sizeof(uint32_t),
                                                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kCacheLiveNames[i]);
            }
            m_cacheCapacity = capacity;
            m_cacheCur = 0;
            cacheDst = 0;
            m_cacheMaxAge = kCacheMaxAge;
            m_tableTooSmall = false;
            created = true;
        }
        if (!m_cacheCounters) {
            m_cacheCounters = createPersistent(
                m_context, m_allocator, sizeof(GpuCacheCounters),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                "voxel cache counters");
            created = true;
        }
        if (!m_cacheVisible || pixels != m_cachePixels || resultCount != m_cacheResultCount) {
            retirePersistent(m_cacheVisible, m_context, m_allocator, m_deletions, m_frameNumber);
            retirePersistent(m_cacheResults, m_context, m_allocator, m_deletions, m_frameNumber);
            for (uint32_t i = 0; i < 2; ++i) {
                retirePersistent(m_cacheCarry[i], m_context, m_allocator, m_deletions, m_frameNumber);
                m_cacheCarry[i] = createPersistent(m_context, m_allocator, 4 * pixels * sizeof(uint32_t),
                                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, kCacheCarryNames[i]);
            }
            m_cacheVisible = createPersistent(m_context, m_allocator, pixels * sizeof(uint32_t),
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "voxel cache visible");
            m_cacheResults = createPersistent(m_context, m_allocator, resultCount * sizeof(GpuCacheResult),
                                              VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "voxel cache results");
            m_cachePixels = pixels;
            m_cacheResultCount = resultCount;
            // The new carry lists hold no slots of the last frame: its appends must not be read.
            carryFresh = true;
        }

        // Resets: a new table or counters, the cache switched on (the previous frame did not run
        // the cache passes), or a change of what the light is made of (sameResetKey: sun, sky,
        // bounces, seed; and cacheCap, cacheSamples). Scene generation does not reset.
        const bool keyChanged = !sameResetKey(uniforms, m_cacheKey) || cacheCap != m_cacheLastCap ||
                                cacheSamples != m_cacheLastSamples;
        cacheReset = created || !m_cacheLastActive || keyChanged;
        if (cacheReset) {
            m_cacheResetFrame = m_frameNumber;
            m_cacheStats.valid = false;
            m_rebuildAwaitingRead = false; // a fresh table: no maxAge adaptation from old readbacks
        }

        // Eviction: the table is at least half full (last readback) and no rebuild ran in the
        // last kFramesInFlight + 1 frames. Not in a reset frame (the counts are then stale).
        const bool periodOk =
            m_cacheRebuilds == 0 ||
            (m_tableTooSmall ? m_frameNumber - m_lastRebuildFrame >= kCacheSmallTableSpacing
                             : m_frameNumber - m_lastRebuildFrame > m_framesInFlight + 1ull);
        rebuild = !cacheReset && m_cacheStats.valid && 2ull * m_cacheStats.liveCount >= capacity &&
                  periodOk;
        if (rebuild) {
            cacheDst = 1u - m_cacheCur;
            ++m_cacheRebuilds;
            m_lastRebuildFrame = m_frameNumber;
            m_rebuildAwaitingRead = true;
        }

        // Per-frame parameters of the table this frame uses (after the rebuild).
        cacheParams.entries = m_cacheEntries[cacheDst].address;
        cacheParams.liveList = m_cacheLive[cacheDst].address;
        cacheParams.visibleList = m_cacheVisible.address;
        cacheParams.results = m_cacheResults.address;
        cacheParams.counters = m_cacheCounters.address;
        cacheParams.mask = capacity - 1;
        cacheParams.flags = pt.cacheDetect ? kCacheDetect : 0u;
        cacheParams.cap = static_cast<float>(cacheCap);
        cacheParams.samples = cacheSamples;
        // Not part of the reset key: changing either setting takes effect the next frame.
        cacheParams.budget = clampCacheSetting(pt.cacheBudget, 0.0f, 4.0f, 0.5f);
        cacheParams.showFootprint = clampCacheSetting(pt.cacheShowFootprint, 0.0f, 1e6f, 2.0f);
        cacheParams.backgroundMax = static_cast<uint32_t>(backgroundMax);
        cacheParams.frameLo = static_cast<uint32_t>(m_frameNumber + 1); // never 0 (see gpu_types.hpp)
        cacheParams.carryIn = m_cacheCarry[1u - carryOut].address;
        cacheParams.carryOut = m_cacheCarry[carryOut].address;
        if (rebuild) {
            // The source table is described by its own block (the frame's parameters point at
            // the new table for the passes after the rebuild).
            GpuCacheParams source = cacheParams;
            source.entries = m_cacheEntries[srcTable].address;
            source.liveList = m_cacheLive[srcTable].address;
            std::memcpy(slot.cacheSource.mapped(), &source, sizeof source);

            cacheRebuild.entries = m_cacheEntries[cacheDst].address;
            cacheRebuild.liveList = m_cacheLive[cacheDst].address;
            cacheRebuild.mask = capacity - 1;
            cacheRebuild.maxAge = std::max(m_cacheMaxAge, kCacheMinAge);
        }
    }

    std::memcpy(slot.uniforms.mapped(), &uniforms, sizeof uniforms);
    std::memcpy(static_cast<uint8_t*>(slot.uniforms.mapped()) + sizeof(FrameUniforms), &prevCopy,
                sizeof prevCopy);
    if (cacheActive) {
        std::memcpy(static_cast<uint8_t*>(slot.uniforms.mapped()) + kCacheParamsOffset, &cacheParams,
                    sizeof cacheParams);
    }
    if (rebuild) {
        std::memcpy(static_cast<uint8_t*>(slot.uniforms.mapped()) + kCacheRebuildOffset, &cacheRebuild,
                    sizeof cacheRebuild);
    }
    m_lastUniforms = uniforms;

    slot.counted = counting;
    slot.beamChecked = beamCheck;
    slot.frameNumber = m_frameNumber;
    slot.width = width;
    slot.height = height;
    slot.cacheCounted = cacheActive;
    if (cacheActive) {
        slot.cacheFrame = m_frameNumber;
        m_lastCacheSlot = m_slot;
    }

    const VkDeviceAddress frameAddr = slot.uniforms.address;
    const VkDeviceAddress prevAddr = frameAddr + sizeof(FrameUniforms);
    const VkDeviceAddress nodesAddr = scene.nodes();
    const VkDeviceAddress attrsAddr = scene.attrs();
    const VkDeviceAddress materialsAddr = scene.materials();
    const uint32_t rootLevel = scene.rootLevel();
    const uint32_t hashMask = counting ? static_cast<uint32_t>(m_hashCapacity - 1) : 0u;
    const VkDeviceSize hashBytes = m_hashSet.size;

    GraphImageDesc visDesc;
    visDesc.format = VK_FORMAT_R32G32B32A32_UINT;
    visDesc.width = width;
    visDesc.height = height;
    const ImageHandle visibility = graph.createImage("visibility", visDesc);

    BufferHandle histW{};
    BufferHandle histR{};
    BufferHandle visHistW{};
    BufferHandle visHistR{};
    BufferHandle taaW{};
    BufferHandle taaR{};
    if (pathView) {
        histW = graph.importBuffer(kHistoryNames[writeIdx], m_history[writeIdx].handle,
                                   m_history[writeIdx].size, m_history[writeIdx].address,
                                   Access::ComputeWrite, Access::ComputeWrite);
        histR = graph.importBuffer(kHistoryNames[readIdx], m_history[readIdx].handle,
                                   m_history[readIdx].size, m_history[readIdx].address,
                                   Access::ComputeWrite, Access::ComputeWrite);
        visHistW = graph.importBuffer(kVisHistoryNames[writeIdx], m_visHistory[writeIdx].handle,
                                      m_visHistory[writeIdx].size, m_visHistory[writeIdx].address,
                                      Access::ComputeWrite, Access::ComputeWrite);
        visHistR = graph.importBuffer(kVisHistoryNames[readIdx], m_visHistory[readIdx].handle,
                                      m_visHistory[readIdx].size, m_visHistory[readIdx].address,
                                      Access::ComputeWrite, Access::ComputeWrite);
        if (taa) {
            taaW = graph.importBuffer(kTaaHistoryNames[writeIdx], m_taaHistory[writeIdx].handle,
                                      m_taaHistory[writeIdx].size, m_taaHistory[writeIdx].address,
                                      Access::ComputeWrite, Access::ComputeWrite);
            taaR = graph.importBuffer(kTaaHistoryNames[readIdx], m_taaHistory[readIdx].handle,
                                      m_taaHistory[readIdx].size, m_taaHistory[readIdx].address,
                                      Access::ComputeWrite, Access::ComputeWrite);
        }
    }

    // Light cache buffers (M6). The table of this frame (after a rebuild, the new one) and, in a
    // rebuild frame, the source table. The counters are imported with their last use (the
    // cache_copy transfer), like the stats buffer; the others are written by the cache passes.
    BufferHandle cEntries{};
    BufferHandle cLive{};
    BufferHandle cSrcEntries{};
    BufferHandle cSrcLive{};
    BufferHandle cCounters{};
    BufferHandle cVisible{};
    BufferHandle cResults{};
    BufferHandle cCarryIn{};
    BufferHandle cCarryOut{};
    if (cacheActive) {
        const auto importWrite = [&](const char* name, const Buffer& b) {
            return graph.importBuffer(name, b.handle, b.size, b.address, Access::ComputeWrite,
                                      Access::ComputeWrite);
        };
        cEntries = importWrite("voxel_cache_entries", m_cacheEntries[cacheDst]);
        cLive = importWrite("voxel_cache_live", m_cacheLive[cacheDst]);
        if (rebuild) {
            cSrcEntries = importWrite("voxel_cache_src_entries", m_cacheEntries[srcTable]);
            cSrcLive = importWrite("voxel_cache_src_live", m_cacheLive[srcTable]);
        }
        cCounters = graph.importBuffer("voxel_cache_counters", m_cacheCounters.handle,
                                       m_cacheCounters.size, m_cacheCounters.address,
                                       Access::TransferSrc, Access::TransferSrc);
        cVisible = importWrite("voxel_cache_visible", m_cacheVisible);
        cResults = importWrite("voxel_cache_results", m_cacheResults);
        cCarryIn = importWrite("voxel_cache_carry_in", m_cacheCarry[1u - carryOut]);
        cCarryOut = importWrite("voxel_cache_carry_out", m_cacheCarry[carryOut]);
    }

    // Colour images. Without denoise and TAA the path tracer writes hdr directly; otherwise
    // into pt_raw, which TAA (denoise off) or nothing else (denoise on) reads.
    const bool directHdr = pathView && !denoise && !taa;
    ImageHandle ptRaw{};
    ImageHandle ptDenoised{};
    if (pathView && !directHdr) {
        GraphImageDesc rawDesc;
        rawDesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        rawDesc.width = width;
        rawDesc.height = height;
        ptRaw = graph.createImage("pt_raw", rawDesc);
    }
    if (denoise && taa) {
        GraphImageDesc denoisedDesc;
        denoisedDesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        denoisedDesc.width = width;
        denoisedDesc.height = height;
        ptDenoised = graph.createImage("pt_denoised", denoisedDesc);
    }

    BindlessHeap& heap = m_heap;
    PipelineManager& pipelines = m_pipelines;
    // M13b: the specular and glass code of the shaders is behind specialization constants; a scene
    // whose material table has neither runs pipelines with that code compiled out. The pipelines
    // that are used this frame follow the scene's flags (rebuilt only when they change).
    {
        const uint32_t specFlags = (scene.hasSpecular() ? kSpecSpecular : 0u) |
                                   (scene.hasGlass() ? kSpecGlass : 0u);
        const PipelineHandle specialized[] = {
            useHw ? m_shadeHw : m_shade,
            useHw ? m_pathTraceHw : m_pathTrace,
            useHw ? m_cacheRefreshHw : m_cacheRefresh,
            m_denoisePrep, m_atrous, m_remodulate, m_taa,
            restirOn ? (useHw ? m_restirHw : m_restir) : m_taa};
        for (const PipelineHandle h : specialized)
            pipelines.setComputeSpecFlags(h, specFlags, m_deletions, m_frameNumber);
    }
    const PipelineHandle primary = useHw ? m_primaryHw : m_primary;
    const PipelineHandle shade = useHw ? m_shadeHw : m_shade;
    const PipelineHandle pathTrace = useHw ? m_pathTraceHw : m_pathTrace;
    const PipelineHandle denoisePrep = m_denoisePrep;
    const PipelineHandle atrous = m_atrous;
    const PipelineHandle remodulate = m_remodulate;
    const PipelineHandle taaPipeline = m_taa;
    const VkDeviceAddress lightsAddr = scene.lights();
    const uint32_t flags = (trace ? kPtTraceSample : 0u) | (reset ? kPtResetHistory : 0u) |
                           (sameCamera ? kPtSameCamera : 0u) | (havePrev ? kPtHavePrev : 0u) |
                           (cacheActive ? kPtLightCache : 0u) | (taa ? kPtJitter : 0u) |
                           (edited ? kPtEdited : 0u) | (objectsMoved ? kPtObjectsMoved : 0u);
    const float historyCap = static_cast<float>(std::max<uint32_t>(pt.historyCap, 1u));
    const VkDeviceAddress cacheParamsAddr = frameAddr + kCacheParamsOffset;
    const VkDeviceAddress cacheRebuildAddr = frameAddr + kCacheRebuildOffset;
    const VkDeviceAddress cacheSourceAddr = slot.cacheSource.address;
    const CacheCommon common{frameAddr, nodesAddr, attrsAddr, materialsAddr, lightsAddr, rootLevel};
    const uint32_t cacheGroups = (m_cacheCapacity + kCacheGroupSize - 1) / kCacheGroupSize;
    const VkDeviceSize cacheEntryBytes =
        static_cast<VkDeviceSize>(m_cacheCapacity) * sizeof(GpuCacheEntry);

    if (useHw) {
        // Records the BLAS builds and the slot's TLAS build (with their barriers) before any pass
        // traces, then writes the addresses the CPU could not know before recording. The
        // uniform buffer is host-visible and the frame is submitted after graph.execute.
        // The lambda runs during graph.execute and reads m_lastSlots (the object slots of this
        // frame, set above): it relies on graph.execute running before the next addPasses, which
        // replaces m_lastSlots.
        const uint32_t hwSlot = m_slot;
        const uint64_t frameNumber = m_frameNumber;
        uint8_t* uniformBytes = static_cast<uint8_t*>(slot.uniforms.mapped());
        graph.addPass(
            "hw_build", [](PassBuilder&) {},
            [this, hwSlot, frameNumber, uniformBytes](PassContext& ctx) {
                m_hwScene->buildFrame(ctx.cmd(), hwSlot, m_lastSlots, m_deletions, frameNumber);
                const uint64_t tlas = m_hwScene->tlas(hwSlot);
                const uint64_t prims = m_hwScene->prims();
                std::memcpy(uniformBytes + offsetof(FrameUniforms, hwTlas), &tlas, sizeof tlas);
                std::memcpy(uniformBytes + offsetof(FrameUniforms, hwPrims), &prims, sizeof prims);
                m_lastUniforms.hwTlas = tlas;
                m_lastUniforms.hwPrims = prims;
            });
    }

    if (counting) {
        graph.addPass(
            "stats_clear",
            [&](PassBuilder& pass) {
                if (clearHash) pass.use(hashH, Access::TransferDst);
                pass.use(statsH, Access::TransferDst);
            },
            [hashH, statsH, hashBytes, clearHash](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                if (clearHash) vkCmdFillBuffer(cmd, ctx.buffer(hashH), 0, hashBytes, 0);
                vkCmdFillBuffer(cmd, ctx.buffer(statsH), 0, sizeof(FrameStats), 0);
            });
    }

    // M14b beam pre-pass (and, for the check, the reference pass without it).
    const uint32_t tilesX = (width + kBeamTile - 1) / kBeamTile;
    const uint32_t tilesY = (height + kBeamTile - 1) / kBeamTile;
    BufferHandle beamTilesH{};
    BufferHandle beamRefH{};
    // Grows `buf` (GpuOnly storage) to `bytes`, the old one going through the deletion queue; the
    // import is initial = final = ComputeWrite (None for a new buffer).
    const auto growAndImport = [&](Buffer& buf, uint64_t& have, uint64_t need, uint64_t unit,
                                   const char* name) {
        bool fresh = false;
        if (!buf || have < need) {
            if (buf) {
                Buffer old = buf;
                m_deletions.push(m_frameNumber,
                                 [context = &m_context, allocator = &m_allocator, old]() mutable {
                                     destroyBuffer(*context, *allocator, old);
                                 });
                buf = Buffer{};
            }
            BufferDesc desc;
            desc.size = need * unit;
            desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            desc.memory = MemoryUsage::GpuOnly;
            desc.name = name;
            buf = createBuffer(m_context, m_allocator, desc);
            have = need;
            fresh = true;
        }
        return graph.importBuffer(name, buf.handle, buf.size, buf.address,
                                  fresh ? Access::None : Access::ComputeWrite, Access::ComputeWrite);
    };
    if (beamOn) {
        beamTilesH = growAndImport(m_beamTiles, m_beamTileCount,
                                   static_cast<uint64_t>(tilesX) * tilesY, sizeof(float),
                                   "voxel_beam_tiles");
    }
    if (beamCheck) {
        beamRefH = growAndImport(m_beamRef, m_beamRefTexels, static_cast<uint64_t>(width) * height,
                                 sizeof(VisibilityTexel), "voxel_beam_ref");
        // The same primary pass without the beam (no counting: stats == 0), texels into the
        // reference buffer; "primary" below overwrites the image with the beam's.
        graph.addPass(
            "primary_ref",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeWrite);
                pass.use(beamRefH, Access::ComputeWrite);
            },
            [&heap, &pipelines, primary, visibility, beamRefH, rootLevel, frameAddr, nodesAddr,
             attrsAddr, width, height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(primary));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
                PrimaryPush push{};
                push.frame = frameAddr;
                push.nodes = nodesAddr;
                push.attrs = attrsAddr;
                push.visibilityCopy = ctx.address(beamRefH);
                push.visibility = ctx.storageIndex(visibility);
                push.rootLevel = rootLevel;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));
                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }
    if (beamOn) {
        const PipelineHandle beamPipeline = m_beam;
        graph.addPass(
            "beam",
            [&](PassBuilder& pass) {
                pass.use(beamTilesH, Access::ComputeWrite);
                if (counting) pass.use(statsH, Access::ComputeWrite); // beamOverflow
            },
            [&heap, &pipelines, beamPipeline, beamTilesH, statsH, counting, rootLevel, frameAddr,
             nodesAddr, tilesX, tilesY](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(beamPipeline));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
                BeamPush push{};
                push.frame = frameAddr;
                push.nodes = nodesAddr;
                push.tiles = ctx.address(beamTilesH);
                push.stats = counting ? ctx.address(statsH) : 0;
                push.rootLevel = rootLevel;
                push.tilesX = tilesX;
                push.tilesY = tilesY;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));
                vkCmdDispatch(cmd, (tilesX * tilesY + kBeamGroup - 1) / kBeamGroup, 1, 1);
            });
    }

    graph.addPass(
        "primary",
        [&](PassBuilder& pass) {
            pass.use(visibility, Access::ComputeWrite);
            if (beamOn) pass.use(beamTilesH, Access::ComputeRead);
            if (counting) {
                pass.use(hashH, Access::ComputeWrite);
                pass.use(statsH, Access::ComputeWrite);
            }
            if (pathView) pass.use(visHistW, Access::ComputeWrite);
        },
        [&heap, &pipelines, primary, visibility, hashH, statsH, visHistW, beamTilesH, beamOn, pathView,
         counting, hashMask, rootLevel, frameAddr, nodesAddr, attrsAddr, width, height](PassContext& ctx) {
            VkCommandBuffer cmd = ctx.cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(primary));
            heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

            PrimaryPush push{};
            push.frame = frameAddr;
            push.nodes = nodesAddr;
            push.attrs = attrsAddr;
            push.hashTable = counting ? ctx.address(hashH) : 0;
            push.stats = counting ? ctx.address(statsH) : 0;
            push.visibilityCopy = pathView ? ctx.address(visHistW) : 0;
            push.visibility = ctx.storageIndex(visibility);
            push.rootLevel = rootLevel;
            push.hashMask = hashMask;
            push.beam = beamOn ? ctx.address(beamTilesH) : 0;
            heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

            vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
        });

    if (beamCheck) {
        const PipelineHandle comparePipeline = m_beamCompare;
        graph.addPass(
            "beam_compare",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(beamRefH, Access::ComputeRead);
                pass.use(statsH, Access::ComputeWrite);
            },
            [&heap, &pipelines, comparePipeline, visibility, beamRefH, statsH, frameAddr, width,
             height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(comparePipeline));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
                BeamComparePush push{};
                push.frame = frameAddr;
                push.reference = ctx.address(beamRefH);
                push.stats = ctx.address(statsH);
                push.visibility = ctx.storageIndex(visibility);
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));
                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }

    if (cacheActive && (cacheReset || carryFresh)) {
        // A reset clears the table and every counter. A carry recreation only clears carryNext
        // (so the next frame reads no carry slots); the table and the live count stay.
        graph.addPass(
            "cache_reset",
            [&](PassBuilder& pass) {
                if (cacheReset) pass.use(cEntries, Access::TransferDst);
                pass.use(cCounters, Access::TransferDst);
            },
            [cEntries, cCounters, cacheEntryBytes, cacheReset](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                if (cacheReset) {
                    vkCmdFillBuffer(cmd, ctx.buffer(cEntries), 0, cacheEntryBytes, 0);
                    vkCmdFillBuffer(cmd, ctx.buffer(cCounters), 0, sizeof(GpuCacheCounters), 0);
                } else {
                    vkCmdFillBuffer(cmd, ctx.buffer(cCounters), offsetof(GpuCacheCounters, carryNext),
                                    sizeof(uint32_t), 0);
                }
            });
    }

    if (rebuild) {
        graph.addPass(
            "cache_rebuild_clear",
            [&](PassBuilder& pass) {
                pass.use(cEntries, Access::TransferDst);
                pass.use(cCounters, Access::TransferDst);
            },
            [cEntries, cCounters, cacheEntryBytes](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdFillBuffer(cmd, ctx.buffer(cEntries), 0, cacheEntryBytes, 0);
                vkCmdFillBuffer(cmd, ctx.buffer(cCounters), offsetof(GpuCacheCounters, rebuildCount),
                                sizeof(uint32_t), 0);
                // The carry list holds slots of the source table: nothing is carried into this frame.
                vkCmdFillBuffer(cmd, ctx.buffer(cCounters), offsetof(GpuCacheCounters, carryNext),
                                sizeof(uint32_t), 0);
            });

        const PipelineHandle rebuildPipe = m_cacheRebuild;
        const PipelineHandle finishPipe = m_cacheRebuildFinish;
        graph.addPass(
            "cache_rebuild",
            [&](PassBuilder& pass) {
                pass.use(cSrcEntries, Access::ComputeRead);
                pass.use(cSrcLive, Access::ComputeRead);
                pass.use(cEntries, Access::ComputeWrite);
                pass.use(cLive, Access::ComputeWrite);
                pass.use(cCounters, Access::ComputeWrite);
            },
            [&heap, &pipelines, rebuildPipe, common, cacheSourceAddr, cacheRebuildAddr,
             cacheGroups](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                recordCache(cmd, heap, pipelines, rebuildPipe,
                            cachePush(common, cacheSourceAddr, 0, cacheRebuildAddr));
                vkCmdDispatch(cmd, cacheGroups, 1, 1);
            });

        graph.addPass(
            "cache_rebuild_finish",
            [&](PassBuilder& pass) { pass.use(cCounters, Access::ComputeWrite); },
            [&heap, &pipelines, finishPipe, common, cacheParamsAddr,
             cacheRebuildAddr](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                recordCache(cmd, heap, pipelines, finishPipe,
                            cachePush(common, cacheParamsAddr, 0, cacheRebuildAddr));
                vkCmdDispatch(cmd, 1, 1, 1);
            });
    }

    if (cacheActive) {
        const PipelineHandle beginPipe = m_cacheBegin;
        graph.addPass(
            "cache_begin",
            [&](PassBuilder& pass) { pass.use(cCounters, Access::ComputeWrite); },
            [&heap, &pipelines, beginPipe, common, cacheParamsAddr](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                recordCache(cmd, heap, pipelines, beginPipe,
                            cachePush(common, cacheParamsAddr, 0, 0));
                vkCmdDispatch(cmd, 1, 1, 1);
            });
    }

    // M14c ReSTIR passes (restir.comp stages, RestirPush): reservoirs and the direct light per pixel.
    BufferHandle rsvH[3]{};
    BufferHandle rsvDirect{};
    if (restirOn) {
        for (uint32_t k = 0; k < restirBuffers; ++k) {
            rsvH[k] = graph.importBuffer(kRestirResNames[k], m_restirRes[k].handle, m_restirRes[k].size,
                                         m_restirRes[k].address, Access::ComputeWrite, Access::ComputeWrite);
        }
        rsvDirect = graph.importBuffer("voxel_restir_direct", m_restirDirect.handle, m_restirDirect.size,
                                       m_restirDirect.address, Access::ComputeWrite, Access::ComputeWrite);
        struct Stage { uint32_t stage; uint32_t src; uint32_t dst; };
        std::vector<Stage> stages;
        stages.push_back({0u, 0u, restirA});
        if (restirMd == RestirMode::Temporal) {
            stages.push_back({1u, restirA, restirB});
            stages.push_back({3u, restirB, 0u});
        } else if (restirMd == RestirMode::Full) {
            stages.push_back({1u, restirA, restirB});
            stages.push_back({2u, restirB, restirA});
            stages.push_back({3u, restirA, 0u});
        } else {
            stages.push_back({3u, restirA, 0u});
        }
        const PipelineHandle restirPipe = useHw ? m_restirHw : m_restir;
        const uint32_t restirFlags = (restirHavePrev ? kRestirHavePrev : 0u) |
                                     (sameCamera ? kRestirSameCamera : 0u);
        const uint32_t restirM = uniforms.restirCandidates;
        for (const Stage st : stages) {
            graph.addPass(
                "restir",
                [&](PassBuilder& pass) {
                    pass.use(visibility, Access::ComputeRead);
                    if (st.stage == 1u) {
                        pass.use(visHistR, Access::ComputeRead);
                        pass.use(rsvH[restirPrev], Access::ComputeRead);
                    }
                    if (st.stage != 0u) pass.use(rsvH[st.src], Access::ComputeRead);
                    if (st.stage != 3u) pass.use(rsvH[st.dst], Access::ComputeWrite);
                    else pass.use(rsvDirect, Access::ComputeWrite);
                },
                [&heap, &pipelines, restirPipe, visibility, visHistR, rsvH, rsvDirect, st, frameAddr,
                 prevAddr, nodesAddr, attrsAddr, materialsAddr, lightsAddr, rootLevel, restirFlags,
                 sampleIndex, restirM, restirPrev, width, height](PassContext& ctx) {
                    VkCommandBuffer cmd = ctx.cmd();
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(restirPipe));
                    heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
                    RestirPush push{};
                    push.frame = frameAddr;
                    push.prevFrame = prevAddr;
                    push.nodes = nodesAddr;
                    push.attrs = attrsAddr;
                    push.materials = materialsAddr;
                    push.lights = lightsAddr;
                    push.prevVisibility = ctx.address(visHistR);
                    push.src = st.stage != 0u ? ctx.address(rsvH[st.src]) : 0;
                    push.dst = st.stage != 3u ? ctx.address(rsvH[st.dst]) : 0;
                    push.prev = st.stage == 1u ? ctx.address(rsvH[restirPrev]) : 0;
                    push.direct = st.stage == 3u ? ctx.address(rsvDirect) : 0;
                    push.visibility = ctx.storageIndex(visibility);
                    push.rootLevel = rootLevel;
                    push.flags = restirFlags;
                    push.sampleIndex = sampleIndex;
                    push.stage = st.stage;
                    push.candidates = restirM;
                    heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));
                    vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
                });
        }
    }

    if (pathView) {
        const ImageHandle ptOut = directHdr ? hdr : ptRaw;
        graph.addPass(
            "pathtrace",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(visHistR, Access::ComputeRead);
                pass.use(histR, Access::ComputeRead);
                pass.use(histW, Access::ComputeWrite);
                pass.use(ptOut, Access::ComputeWrite);
                if (restirOn) pass.use(rsvDirect, Access::ComputeRead);
                if (cacheActive) {
                    pass.use(cEntries, Access::ComputeWrite);
                    pass.use(cLive, Access::ComputeWrite);
                    pass.use(cVisible, Access::ComputeWrite);
                    pass.use(cCounters, Access::ComputeWrite);
                }
            },
            [&heap, &pipelines, pathTrace, visibility, visHistR, histR, histW, ptOut, frameAddr,
             prevAddr, nodesAddr, attrsAddr, materialsAddr, lightsAddr, rootLevel, flags,
             sampleIndex, historyCap, width, height, cacheActive, restirOn, rsvDirect,
             cacheParamsAddr](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(pathTrace));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                PathTracePush push{};
                push.frame = frameAddr;
                push.prevFrame = prevAddr;
                push.nodes = nodesAddr;
                push.attrs = attrsAddr;
                push.materials = materialsAddr;
                push.lights = lightsAddr;
                push.historyPrev = ctx.address(histR);
                push.historyCur = ctx.address(histW);
                push.prevVisibility = ctx.address(visHistR);
                push.visibility = ctx.storageIndex(visibility);
                push.output = ctx.storageIndex(ptOut);
                push.rootLevel = rootLevel;
                push.flags = flags;
                push.sampleIndex = sampleIndex;
                push.historyCap = historyCap;
                push.cache = cacheActive ? cacheParamsAddr : 0;
                push.restir = restirOn ? ctx.address(rsvDirect) : 0;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }

    if (cacheActive) {
        const PipelineHandle argsPipe = m_cacheArgs;
        graph.addPass(
            "cache_args",
            [&](PassBuilder& pass) { pass.use(cCounters, Access::ComputeWrite); },
            [&heap, &pipelines, argsPipe, common, cacheParamsAddr](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                recordCache(cmd, heap, pipelines, argsPipe, cachePush(common, cacheParamsAddr, 0, 0));
                vkCmdDispatch(cmd, 1, 1, 1);
            });

        // Refresh (mode 0: visible entries, mode 1: background window), then commit, each with
        // the dispatch the counters give (indirect). Counters are written (inserts, resets) and
        // read as dispatch arguments in the same pass.
        const PipelineHandle refreshPipe = useHw ? m_cacheRefreshHw : m_cacheRefresh;
        const PipelineHandle commitPipe = m_cacheCommit;
        // Dispatch order: visible (mode 0), carry (mode 2), background (mode 1).
        const auto argsOffsetOf = [](uint32_t mode) {
            return mode == 0 ? kVisibleDispatchOffset
                             : (mode == 2 ? kCarryDispatchOffset : kBackgroundDispatchOffset);
        };
        for (uint32_t mode : {0u, 2u, 1u}) {
            const VkDeviceSize argsOffset = argsOffsetOf(mode);
            graph.addPass(
                "cache_refresh",
                [&](PassBuilder& pass) {
                    if (mode == 0) pass.use(cVisible, Access::ComputeRead);
                    if (mode == 2) pass.use(cCarryIn, Access::ComputeRead);
                    pass.use(cCarryOut, Access::ComputeWrite);
                    pass.use(cEntries, Access::ComputeWrite);
                    pass.use(cLive, Access::ComputeWrite);
                    pass.use(cResults, Access::ComputeWrite);
                    pass.use(cCounters, Access::ComputeWrite);
                    pass.use(cCounters, Access::IndirectRead);
                },
                [&heap, &pipelines, refreshPipe, common, cacheParamsAddr, cCounters, mode,
                 argsOffset](PassContext& ctx) {
                    VkCommandBuffer cmd = ctx.cmd();
                    recordCache(cmd, heap, pipelines, refreshPipe,
                                cachePush(common, cacheParamsAddr, mode, 0));
                    vkCmdDispatchIndirect(cmd, ctx.buffer(cCounters), argsOffset);
                });
        }
        for (uint32_t mode : {0u, 2u, 1u}) {
            const VkDeviceSize argsOffset = argsOffsetOf(mode);
            graph.addPass(
                "cache_commit",
                [&](PassBuilder& pass) {
                    pass.use(cEntries, Access::ComputeWrite);
                    pass.use(cResults, Access::ComputeRead);
                    pass.use(cCounters, Access::ComputeWrite);
                    pass.use(cCounters, Access::IndirectRead);
                },
                [&heap, &pipelines, commitPipe, common, cacheParamsAddr, cCounters, mode,
                 argsOffset](PassContext& ctx) {
                    VkCommandBuffer cmd = ctx.cmd();
                    recordCache(cmd, heap, pipelines, commitPipe,
                                cachePush(common, cacheParamsAddr, mode, 0));
                    vkCmdDispatchIndirect(cmd, ctx.buffer(cCounters), argsOffset);
                });
        }
    }

    if (denoise) {
        // Two RGBA32F images ping-pong through the a-trous iterations; src holds the last output.
        GraphImageDesc floatDesc;
        floatDesc.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        floatDesc.width = width;
        floatDesc.height = height;
        const ImageHandle denoiseA = graph.createImage("denoise_a", floatDesc);
        const ImageHandle denoiseB = graph.createImage("denoise_b", floatDesc);

        graph.addPass(
            "denoise_prep",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(histW, Access::ComputeRead);
                pass.use(denoiseA, Access::ComputeWrite);
            },
            [&heap, &pipelines, denoisePrep, visibility, denoiseA, histW, frameAddr,
             materialsAddr, width, height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(denoisePrep));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                DenoisePush push{};
                push.frame = frameAddr;
                push.materials = materialsAddr;
                push.history = ctx.address(histW);
                push.visibility = ctx.storageIndex(visibility);
                push.output = ctx.storageIndex(denoiseA);
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });

        ImageHandle src = denoiseA;
        ImageHandle dst = denoiseB;
        for (uint32_t k = 0; k < kDenoiseIterations; ++k) {
            const uint32_t step = 1u << k;
            graph.addPass(
                "atrous",
                [&](PassBuilder& pass) {
                    pass.use(visibility, Access::ComputeRead);
                    pass.use(src, Access::ComputeRead);
                    pass.use(dst, Access::ComputeWrite);
                },
                [&heap, &pipelines, atrous, visibility, src, dst, frameAddr, materialsAddr, step,
                 width, height](PassContext& ctx) {
                    VkCommandBuffer cmd = ctx.cmd();
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(atrous));
                    heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                    DenoisePush push{};
                    push.frame = frameAddr;
                    push.materials = materialsAddr;
                    push.visibility = ctx.storageIndex(visibility);
                    push.input = ctx.storageIndex(src);
                    push.output = ctx.storageIndex(dst);
                    push.step = step;
                    heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                    vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
                });
            std::swap(src, dst);
        }

        const ImageHandle remodOut = taa ? ptDenoised : hdr;
        graph.addPass(
            "remodulate",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(src, Access::ComputeRead);
                pass.use(remodOut, Access::ComputeWrite);
            },
            [&heap, &pipelines, remodulate, visibility, src, remodOut, frameAddr, materialsAddr,
             width, height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(remodulate));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                DenoisePush push{};
                push.frame = frameAddr;
                push.materials = materialsAddr;
                push.visibility = ctx.storageIndex(visibility);
                push.input = ctx.storageIndex(src);
                push.output = ctx.storageIndex(remodOut);
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }

    if (taa) {
        const ImageHandle colour = denoise ? ptDenoised : ptRaw;
        graph.addPass(
            "taa",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(colour, Access::ComputeRead);
                pass.use(taaR, Access::ComputeRead);
                pass.use(taaW, Access::ComputeWrite);
                pass.use(hdr, Access::ComputeWrite);
            },
            [&heap, &pipelines, taaPipeline, visibility, colour, taaR, taaW, hdr, frameAddr,
             prevAddr, materialsAddr, taaHavePrev, width, height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(taaPipeline));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                TaaPush push{};
                push.frame = frameAddr;
                push.prevFrame = prevAddr;
                push.historyIn = ctx.address(taaR);
                push.historyOut = ctx.address(taaW);
                push.visibility = ctx.storageIndex(visibility);
                push.current = ctx.storageIndex(colour);
                push.output = ctx.storageIndex(hdr);
                push.flags = taaHavePrev ? kTaaHavePrev : 0u;
                push.materials = materialsAddr;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }

    if (params.view != DebugView::PathTraced) { // shade draws the other views (History from history)
        graph.addPass(
            "shade",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(hdr, Access::ComputeWrite);
                if (historyView) pass.use(histW, Access::ComputeRead);
                if (cacheShade) pass.use(cEntries, Access::ComputeRead);
            },
            [&heap, &pipelines, shade, visibility, hdr, histW, historyView, frameAddr,
             materialsAddr, historyCap, width, height, cacheShade,
             cacheParamsAddr](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(shade));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                ShadePush push{};
                push.frame = frameAddr;
                push.materials = materialsAddr;
                push.history = historyView ? ctx.address(histW) : 0;
                push.visibility = ctx.storageIndex(visibility);
                push.output = ctx.storageIndex(hdr);
                push.historyCap = historyCap;
                push.cache = cacheShade ? cacheParamsAddr : 0;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    }

    if (counting) {
        const VkBuffer readback = slot.statsReadback.handle;
        graph.addPass(
            "stats_copy",
            [&](PassBuilder& pass) { pass.use(statsH, Access::TransferSrc); },
            [statsH, readback](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();

                VkBufferCopy region{};
                region.srcOffset = 0;
                region.dstOffset = 0;
                region.size = sizeof(FrameStats);
                vkCmdCopyBuffer(cmd, ctx.buffer(statsH), readback, 1, &region);

                // Make the copy visible to the host once this frame's fence has signalled.
                VkBufferMemoryBarrier2 barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
                barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
                barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                // HOST for the CPU read after the fence; COPY so the next copy into this buffer (a later
                // frame) is ordered after this one (write-after-write).
                barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
                barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = readback;
                barrier.offset = 0;
                barrier.size = sizeof(FrameStats);

                VkDependencyInfo dependency{};
                dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
                dependency.bufferMemoryBarrierCount = 1;
                dependency.pBufferMemoryBarriers = &barrier;
                vkCmdPipelineBarrier2(cmd, &dependency);
            });
    }

    if (cacheActive) {
        const VkBuffer readback = slot.cacheReadback.handle;
        graph.addPass(
            "cache_copy",
            [&](PassBuilder& pass) { pass.use(cCounters, Access::TransferSrc); },
            [cCounters, readback](PassContext& ctx) {
                recordReadbackCopy(ctx.cmd(), ctx.buffer(cCounters), readback,
                                   sizeof(GpuCacheCounters));
            });
    }

    m_lastPathTraced = pathView;
    m_taaValid = taa; // TAA wrote taaHistory[writeIdx] this frame (false when TAA is off)
    m_cacheCur = cacheDst;
    m_cacheLastActive = cacheActive;
    if (cacheActive) {
        m_cacheKey = uniforms;
        m_cacheLastCap = cacheCap;
        m_cacheLastSamples = cacheSamples;
        m_cacheCarryOut = 1u - carryOut; // this frame's carry list is next frame's carryIn
    }
    return visibility;
}

void VoxelRenderer::readHistoryNow(Uploader& uploader, PtImage& out,
                                   std::vector<float>* counts) const {
    TV_ASSERT(m_history[m_cur], "readHistoryNow: no history buffer (no path traced frame yet)");
    const uint64_t count = static_cast<uint64_t>(m_accumWidth) * m_accumHeight;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count * sizeof(GpuHistory));
    std::vector<float> texels(static_cast<size_t>(count) * kHistoryFloats);
    uploader.download(m_history[m_cur], 0, texels.data(), bytes);

    out.width = m_accumWidth;
    out.height = m_accumHeight;
    out.mean.resize(static_cast<size_t>(count));
    out.lumSecondMoment.resize(static_cast<size_t>(count));
    if (counts) counts->resize(static_cast<size_t>(count));
    // Samples per pixel: the smallest n, floored (with a still camera every pixel has n = this).
    float minN = texels.empty() ? 0.0f : texels[kHistoryFloats - 1];
    for (size_t i = 0; i < out.mean.size(); ++i) {
        const float* t = &texels[i * kHistoryFloats];
        out.mean[i] = vec3(t[0], t[1], t[2]);
        out.lumSecondMoment[i] = t[3];
        if (counts) (*counts)[i] = t[4];
        minN = std::min(minN, t[4]);
    }
    out.samples = static_cast<uint32_t>(std::floor(std::max(minN, 0.0f)));
}

bool VoxelRenderer::readTaaHistoryNow(Uploader& uploader, std::vector<float>& out) const {
    out.clear();
    // The TAA pass of the last frame wrote taaHistory[m_cur] (m_cur is the index that frame
    // wrote); m_taaValid is false when that frame was not path traced with TAA on.
    if (!m_lastPathTraced || !m_taaValid || !m_taaHistory[m_cur]) return false;
    const uint64_t count = static_cast<uint64_t>(m_accumWidth) * m_accumHeight;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count * sizeof(uint32_t) * 2);
    std::vector<uint32_t> packed(static_cast<size_t>(count) * 2);
    uploader.download(m_taaHistory[m_cur], 0, packed.data(), bytes);

    // uvec2 per texel: x = packHalf2x16(r, g), y = packHalf2x16(b, a) (low half first).
    out.resize(static_cast<size_t>(count) * 4);
    for (size_t i = 0; i < static_cast<size_t>(count); ++i) {
        const uint32_t x = packed[2 * i];
        const uint32_t y = packed[2 * i + 1];
        out[4 * i + 0] = halfBitsToFloat(x & 0xFFFFu);
        out[4 * i + 1] = halfBitsToFloat(x >> 16);
        out[4 * i + 2] = halfBitsToFloat(y & 0xFFFFu);
        out[4 * i + 3] = halfBitsToFloat(y >> 16);
    }
    return true;
}

LightCacheStats VoxelRenderer::readCacheStatsNow() const {
    if (m_lastCacheSlot >= m_slots.size()) return {};
    const Slot& s = m_slots[m_lastCacheSlot];
    return decodeCacheStats(readCacheCounters(s.cacheReadback.mapped()), s.cacheFrame,
                            m_cacheCapacity, m_cacheRebuilds, m_cacheMaxAge);
}

VoxelFrameStats VoxelRenderer::readStatsNow() const {
    if (m_lastCountedSlot >= m_slots.size()) return {};
    const Slot& s = m_slots[m_lastCountedSlot];
    return decodeStats(readMapped(s.statsReadback.mapped()), s.frameNumber, s.width, s.height);
}

} // namespace tv
