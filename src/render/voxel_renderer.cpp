#include "render/voxel_renderer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#include "core/log.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "render/voxel_scene.hpp"

namespace tv {
namespace {

constexpr uint32_t kGroupSize = 8;           // must match local_size in primary.comp / shade.comp
constexpr uint64_t kMinHashCapacity = 1024;  // slots (uint64 each)
constexpr uint32_t kMaxHashEpoch = 65535;    // epochs are 16 bits in a hash slot (see hashSlotValue)
constexpr uint64_t kAccumTexelBytes = 16;    // vec4 per pixel (rgb sum, w luminance^2 sum)
constexpr uint32_t kMaxPathBounces = 8;      // FrameUniforms::maxBounces limit
constexpr double kSunRadiusMin = 0.002;      // radians; sun disk limits of PathTraceSettings
constexpr double kSunRadiusMax = 0.2;
constexpr double kPiDouble = 3.14159265358979323846;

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

// True when the image the path tracer produces is the same for both frames' uniforms (camera,
// sun, sky, bounces and seed; the per-frame fields such as frameIndex and time are excluded).
bool sameAccumulationKey(const FrameUniforms& a, const FrameUniforms& b) {
    return a.cameraPosition == b.cameraPosition && a.cameraRight == b.cameraRight &&
           a.cameraUp == b.cameraUp && a.cameraForward == b.cameraForward &&
           a.tanHalfFovY == b.tanHalfFovY && a.aspect == b.aspect && a.width == b.width &&
           a.height == b.height && a.sunDirection == b.sunDirection &&
           a.sunRadiance == b.sunRadiance && a.sunCosAngle == b.sunCosAngle &&
           a.skyZenith == b.skyZenith && a.skyHorizon == b.skyHorizon &&
           a.skyGround == b.skyGround && a.maxBounces == b.maxBounces && a.seed == b.seed;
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

    ComputePipelineDesc primaryDesc;
    primaryDesc.shader = "primary.comp";
    m_primary = pipelines.createCompute(primaryDesc);

    ComputePipelineDesc shadeDesc;
    shadeDesc.shader = "shade.comp";
    m_shade = pipelines.createCompute(shadeDesc);

    ComputePipelineDesc pathTraceDesc;
    pathTraceDesc.shader = "pathtrace.comp";
    m_pathTrace = pipelines.createCompute(pathTraceDesc);

    m_slots.resize(framesInFlight);
    for (Slot& slot : m_slots) {
        BufferDesc uniformsDesc;
        uniformsDesc.size = sizeof(FrameUniforms);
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
    destroyBuffer(m_context, m_allocator, m_accum);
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

    // Path tracer inputs. sunCosAngle is stored as float and the cone solid angle is taken
    // from that same float (see pt inputs in voxel_renderer.hpp), so the GPU and CPU agree.
    const PathTraceSettings& pt = params.pathTrace;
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

    // Accumulation (path traced view only). The buffer is recreated at a new render size (old
    // one deferred); any change to the image restarts it, so n = 0 and this frame overwrites.
    const bool pathTraced = params.view == DebugView::PathTraced;
    bool reset = false;   // this frame overwrites the accumulation (kPtResetAccum)
    uint32_t sampleIndex = 0;
    uint32_t samplesAfter = 0;
    float invSampleCount = 1.0f;
    bool trace = false;   // this frame adds one sample per pixel (kPtTraceSample)
    if (pathTraced) {
        bool recreated = false;
        if (!m_accum || width != m_accumWidth || height != m_accumHeight) {
            if (m_accum) {
                Buffer old = m_accum;
                m_deletions.push(m_frameNumber,
                                 [context = &m_context, allocator = &m_allocator, old]() mutable {
                                     destroyBuffer(*context, *allocator, old);
                                 });
                m_accum = Buffer{};
            }
            BufferDesc desc;
            desc.size = static_cast<VkDeviceSize>(static_cast<uint64_t>(width) * height *
                                                  kAccumTexelBytes);
            desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            desc.memory = MemoryUsage::GpuOnly;
            desc.name = "voxel path accumulation";
            m_accum = createBuffer(m_context, m_allocator, desc);
            m_accumWidth = width;
            m_accumHeight = height;
            recreated = true;
        }
        reset = recreated || !m_lastPathTraced || !sameAccumulationKey(uniforms, m_accumKey) ||
                scene.generation() != m_accumGeneration;
        if (reset) m_accumSamples = 0;

        trace = pt.maxSamples == 0 || m_accumSamples < pt.maxSamples;
        sampleIndex = m_accumSamples;
        samplesAfter = trace ? m_accumSamples + 1 : m_accumSamples;
        invSampleCount = 1.0f / static_cast<float>(std::max<uint32_t>(samplesAfter, 1));
        m_accumSamples = samplesAfter;
        m_accumKey = uniforms;
        m_accumGeneration = scene.generation();
    }

    std::memcpy(slot.uniforms.mapped(), &uniforms, sizeof uniforms);
    m_lastUniforms = uniforms;

    slot.counted = counting;
    slot.frameNumber = m_frameNumber;
    slot.width = width;
    slot.height = height;

    const VkDeviceAddress frameAddr = slot.uniforms.address;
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

    BufferHandle accumH{};
    if (pathTraced) {
        accumH = graph.importBuffer("voxel_accum", m_accum.handle, m_accum.size, m_accum.address,
                                    Access::ComputeWrite, Access::ComputeWrite);
    }

    BindlessHeap& heap = m_heap;
    PipelineManager& pipelines = m_pipelines;
    const PipelineHandle primary = m_primary;
    const PipelineHandle shade = m_shade;
    const PipelineHandle pathTrace = m_pathTrace;
    const VkDeviceAddress lightsAddr = scene.lights();
    const uint32_t flags = (trace ? kPtTraceSample : 0u) | (reset ? kPtResetAccum : 0u);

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
        },
        [&heap, &pipelines, primary, visibility, hashH, statsH, counting, hashMask, rootLevel,
         frameAddr, nodesAddr, attrsAddr, width, height](PassContext& ctx) {
            VkCommandBuffer cmd = ctx.cmd();
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(primary));
            heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

            PrimaryPush push{};
            push.frame = frameAddr;
            push.nodes = nodesAddr;
            push.attrs = attrsAddr;
            push.hashTable = counting ? ctx.address(hashH) : 0;
            push.stats = counting ? ctx.address(statsH) : 0;
            push.visibility = ctx.storageIndex(visibility);
            push.rootLevel = rootLevel;
            push.hashMask = hashMask;
            heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

            vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
        });

    if (!pathTraced) {
        graph.addPass(
            "shade",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(hdr, Access::ComputeWrite);
            },
            [&heap, &pipelines, shade, visibility, hdr, frameAddr, materialsAddr, width,
             height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(shade));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                ShadePush push{};
                push.frame = frameAddr;
                push.materials = materialsAddr;
                push.visibility = ctx.storageIndex(visibility);
                push.output = ctx.storageIndex(hdr);
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, dispatchCount(width), dispatchCount(height), 1);
            });
    } else {
        graph.addPass(
            "pathtrace",
            [&](PassBuilder& pass) {
                pass.use(visibility, Access::ComputeRead);
                pass.use(accumH, Access::ComputeWrite);
                pass.use(hdr, Access::ComputeWrite);
            },
            [&heap, &pipelines, pathTrace, visibility, hdr, accumH, frameAddr, nodesAddr,
             attrsAddr, materialsAddr, lightsAddr, rootLevel, flags, sampleIndex, invSampleCount,
             width, height](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(pathTrace));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                PathTracePush push{};
                push.frame = frameAddr;
                push.nodes = nodesAddr;
                push.attrs = attrsAddr;
                push.materials = materialsAddr;
                push.lights = lightsAddr;
                push.accum = ctx.address(accumH);
                push.visibility = ctx.storageIndex(visibility);
                push.output = ctx.storageIndex(hdr);
                push.rootLevel = rootLevel;
                push.flags = flags;
                push.sampleIndex = sampleIndex;
                push.invSampleCount = invSampleCount;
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

    m_lastPathTraced = pathTraced;
    return visibility;
}

void VoxelRenderer::readAccumulationNow(Uploader& uploader, PtImage& out) const {
    TV_ASSERT(m_accum, "readAccumulationNow: no accumulation buffer (no path traced frame yet)");
    const uint32_t n = std::max<uint32_t>(m_accumSamples, 1);
    const uint64_t count = static_cast<uint64_t>(m_accumWidth) * m_accumHeight;
    const VkDeviceSize bytes = static_cast<VkDeviceSize>(count * kAccumTexelBytes);
    std::vector<float> texels(static_cast<size_t>(count) * 4);
    uploader.download(m_accum, 0, texels.data(), bytes);

    const float inv = 1.0f / static_cast<float>(n);
    out.width = m_accumWidth;
    out.height = m_accumHeight;
    out.samples = n;
    out.mean.resize(static_cast<size_t>(count));
    out.lumSecondMoment.resize(static_cast<size_t>(count));
    for (size_t i = 0; i < out.mean.size(); ++i) {
        const float* t = &texels[i * 4];
        out.mean[i] = vec3(t[0], t[1], t[2]) * inv;
        out.lumSecondMoment[i] = t[3] * inv;
    }
}

VoxelFrameStats VoxelRenderer::readStatsNow() const {
    if (m_lastCountedSlot >= m_slots.size()) return {};
    const Slot& s = m_slots[m_lastCountedSlot];
    return decodeStats(readMapped(s.statsReadback.mapped()), s.frameNumber, s.width, s.height);
}

} // namespace tv
