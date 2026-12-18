#include "render/voxel_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "core/log.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "render/denoise.hpp"
#include "render/path_reference.hpp"
#include "render/reprojection.hpp"
#include "render/voxel_scene.hpp"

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

// Floats per pixel in a GpuHistory: mean.xyz, lum2, n (checked against the struct size).
constexpr size_t kHistoryFloats = 5;
static_assert(sizeof(GpuHistory) == kHistoryFloats * sizeof(float));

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
// change: the sun, the sky, the bounce count and the seed (the M4 key minus the camera).
bool sameResetKey(const FrameUniforms& a, const FrameUniforms& b) {
    return a.sunDirection == b.sunDirection && a.sunRadiance == b.sunRadiance &&
           a.sunCosAngle == b.sunCosAngle && a.skyZenith == b.skyZenith &&
           a.skyHorizon == b.skyHorizon && a.skyGround == b.skyGround &&
           a.maxBounces == b.maxBounces && a.seed == b.seed;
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

    ComputePipelineDesc shadeDesc;
    shadeDesc.shader = "shade.comp";
    m_shade = pipelines.createCompute(shadeDesc);

    ComputePipelineDesc pathTraceDesc;
    pathTraceDesc.shader = "pathtrace.comp";
    m_pathTrace = pipelines.createCompute(pathTraceDesc);

    ComputePipelineDesc denoisePrepDesc;
    denoisePrepDesc.shader = "denoise_prep.comp";
    m_denoisePrep = pipelines.createCompute(denoisePrepDesc);

    ComputePipelineDesc atrousDesc;
    atrousDesc.shader = "atrous.comp";
    m_atrous = pipelines.createCompute(atrousDesc);

    ComputePipelineDesc remodulateDesc;
    remodulateDesc.shader = "remodulate.comp";
    m_remodulate = pipelines.createCompute(remodulateDesc);

    ComputePipelineDesc taaDesc;
    taaDesc.shader = "taa.comp";
    m_taa = pipelines.createCompute(taaDesc);

    m_slots.resize(framesInFlight);
    for (Slot& slot : m_slots) {
        // This frame's uniforms, then a copy of the previous path-traced frame's (at +192).
        BufferDesc uniformsDesc;
        uniformsDesc.size = 2 * sizeof(FrameUniforms);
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
    }

    BufferDesc statsDesc;
    statsDesc.size = sizeof(FrameStats);
    statsDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    statsDesc.memory = MemoryUsage::GpuOnly;
    statsDesc.name = "voxel stats";
    m_stats = createBuffer(context, allocator, statsDesc);
}

VoxelRenderer::~VoxelRenderer() {
    for (Slot& slot : m_slots) {
        destroyBuffer(m_context, m_allocator, slot.uniforms);
        destroyBuffer(m_context, m_allocator, slot.statsReadback);
    }
    destroyBuffer(m_context, m_allocator, m_hashSet);
    destroyBuffer(m_context, m_allocator, m_stats);
    for (uint32_t i = 0; i < 2; ++i) {
        destroyBuffer(m_context, m_allocator, m_history[i]);
        destroyBuffer(m_context, m_allocator, m_visHistory[i]);
        destroyBuffer(m_context, m_allocator, m_taaHistory[i]);
    }
}

void VoxelRenderer::beginFrame(uint32_t slot, uint64_t frameNumber) {
    m_slot = slot;
    m_frameNumber = frameNumber;
    const Slot& s = m_slots[slot];
    if (s.counted) {
        m_lastStats = decodeStats(readMapped(s.statsReadback.mapped()), s.frameNumber, s.width,
                                  s.height);
    } else {
        m_lastStats = VoxelFrameStats{}; // valid == false: the slot's last frame did not count
    }
}

ImageHandle VoxelRenderer::addPasses(RenderGraph& graph, const GpuVoxelScene& scene, ImageHandle hdr,
                                     const VoxelFrameParams& params) {
    TV_ASSERT(scene.valid(), "VoxelRenderer::addPasses: scene is not uploaded");
    TV_ASSERT(params.renderExtent.width > 0 && params.renderExtent.height > 0,
              "VoxelRenderer::addPasses: empty render extent");

    Slot& slot = m_slots[m_slot];
    const uint32_t width = params.renderExtent.width;
    const uint32_t height = params.renderExtent.height;
    const bool counting = params.countUnique;
    const PathTraceSettings& pt = params.pathTrace;
    const bool historyView = params.view == DebugView::History;
    // Path traced views keep history; the colour passes (denoise, TAA) belong to PathTraced.
    const bool pathView = params.view == DebugView::PathTraced || historyView;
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
            const uint64_t pixels = static_cast<uint64_t>(width) * height;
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

    std::memcpy(slot.uniforms.mapped(), &uniforms, sizeof uniforms);
    std::memcpy(static_cast<uint8_t*>(slot.uniforms.mapped()) + sizeof(FrameUniforms), &prevCopy,
                sizeof prevCopy);
    m_lastUniforms = uniforms;

    slot.counted = counting;
    slot.frameNumber = m_frameNumber;
    slot.width = width;
    slot.height = height;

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
    const PipelineHandle primary = m_primary;
    const PipelineHandle shade = m_shade;
    const PipelineHandle pathTrace = m_pathTrace;
    const PipelineHandle denoisePrep = m_denoisePrep;
    const PipelineHandle atrous = m_atrous;
    const PipelineHandle remodulate = m_remodulate;
    const PipelineHandle taaPipeline = m_taa;
    const VkDeviceAddress lightsAddr = scene.lights();
    const uint32_t flags = (trace ? kPtTraceSample : 0u) | (reset ? kPtResetHistory : 0u) |
                           (sameCamera ? kPtSameCamera : 0u) | (havePrev ? kPtHavePrev : 0u);
    const float historyCap = static_cast<float>(std::max<uint32_t>(pt.historyCap, 1u));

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

    graph.addPass(
        "primary",
        [&](PassBuilder& pass) {
            pass.use(visibility, Access::ComputeWrite);
            if (counting) {
                pass.use(hashH, Access::ComputeWrite);
                pass.use(statsH, Access::ComputeWrite);
            }
            if (pathView) pass.use(visHistW, Access::ComputeWrite);
        },
        [&heap, &pipelines, primary, visibility, hashH, statsH, visHistW, pathView, counting,
         hashMask, rootLevel, frameAddr, nodesAddr, attrsAddr, width, height](PassContext& ctx) {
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
            heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

            vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
        });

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
            },
            [&heap, &pipelines, pathTrace, visibility, visHistR, histR, histW, ptOut, frameAddr,
             prevAddr, nodesAddr, attrsAddr, materialsAddr, lightsAddr, rootLevel, flags,
             sampleIndex, historyCap, width, height](PassContext& ctx) {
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
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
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
             prevAddr, taaHavePrev, width, height](PassContext& ctx) {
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
            },
            [&heap, &pipelines, shade, visibility, hdr, histW, historyView, frameAddr,
             materialsAddr, historyCap, width, height](PassContext& ctx) {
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

    m_lastPathTraced = pathView;
    m_taaValid = taa; // TAA wrote taaHistory[writeIdx] this frame (false when TAA is off)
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

VoxelFrameStats VoxelRenderer::readStatsNow() const {
    if (m_lastCountedSlot >= m_slots.size()) return {};
    const Slot& s = m_slots[m_lastCountedSlot];
    return decodeStats(readMapped(s.statsReadback.mapped()), s.frameNumber, s.width, s.height);
}

} // namespace tv
