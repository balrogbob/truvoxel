#include "render/voxel_scene.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <initializer_list>
#include <span>
#include <vector>

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "gpu/vk.hpp"
#include "render/pt_common.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "world/generators.hpp"

namespace tv {

namespace {

// M13b: does the material table have a glass material (transmission >= 0.5)? Glass is the only
// thing the shadow walk of the path tracer looks for (pt_common.hpp, "Glass shadow transmittance").
bool anyGlass(std::span<const GpuMaterial, kMaxMaterials> materials) {
    for (const GpuMaterial& m : materials) {
        if (m.transmission >= 0.5f) return true;
    }
    return false;
}

// M13b: is any material of the table not diffuse-kind (pt::bsdfOf: metallic != 0, roughness <
// kDiffuseRoughness or transmission >= 0.5)? When none is, every surface is Lambertian and the
// path tracer and the denoiser skip the material loads of the kind tests (FrameUniforms::
// hasSpecular). An all-zero entry is an unused table slot (never referenced by a voxel) and does
// not count; entry 0 is unused by definition.
bool anySpecular(std::span<const GpuMaterial, kMaxMaterials> materials) {
    static const GpuMaterial kZero{};
    for (uint32_t i = 1; i < kMaxMaterials; ++i) {
        const GpuMaterial& m = materials[i];
        if (std::memcmp(&m, &kZero, sizeof(GpuMaterial)) == 0) continue;
        if (m.metallic != 0.0f || m.roughness < pt::kDiffuseRoughness || m.transmission >= 0.5f)
            return true;
    }
    return false;
}

constexpr VkDeviceSize kMinBufferBytes = 16; // an empty attribute array still gets a valid address

// Creates a device-local storage buffer for the scene (STORAGE_BUFFER | TRANSFER_DST).
Buffer createSceneBuffer(const Context& context, DeviceAllocator& allocator, VkDeviceSize bytes,
                         const char* name) {
    BufferDesc desc{};
    desc.size = std::max(bytes, kMinBufferBytes);
    desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    desc.memory = MemoryUsage::GpuOnly;
    desc.name = name;
    return createBuffer(context, allocator, desc);
}

// Uploads `bytes` of `data` at the start of `buffer` and zeroes the rest of the buffer up to
// `capacityBytes` (free slots of a World's arrays read as zero).
void uploadPadded(Uploader& uploader, const Buffer& buffer, const void* data, VkDeviceSize bytes,
                  VkDeviceSize capacityBytes) {
    if (bytes > 0) uploader.upload(buffer, 0, data, bytes);
    if (capacityBytes <= bytes) return;
    constexpr VkDeviceSize kZeroChunk = 4ull << 20;
    const std::vector<std::byte> zeros(static_cast<size_t>(std::min(kZeroChunk, capacityBytes - bytes)));
    for (VkDeviceSize done = bytes; done < capacityBytes;) {
        const VkDeviceSize n = std::min<VkDeviceSize>(zeros.size(), capacityBytes - done);
        uploader.upload(buffer, done, zeros.data(), n);
        done += n;
    }
}

// Releases the previous generation of a scene (its buffers are captured by value, so the
// deferred callback owns them from here on).
void retireBuffers(const Context& context, DeviceAllocator& allocator, DeletionQueue& deletions,
                   uint64_t lastUseFrame, std::initializer_list<Buffer> old) {
    const Context* ctx = &context;
    DeviceAllocator* alloc = &allocator;
    for (Buffer buffer : old) {
        if (!buffer) continue;
        deletions.push(lastUseFrame, [ctx, alloc, buffer]() mutable {
            destroyBuffer(*ctx, *alloc, buffer);
        });
    }
}

// Writes the elements of `src` named by `ranges` into the staging buffer at `offset` (advanced)
// and appends the copies to `regions` (staging -> the array at element first).
template <class T>
void stageRanges(std::byte* staging, VkDeviceSize& offset, std::span<const T> src,
                 const std::vector<voxel::ElementRange>& ranges, std::vector<VkBufferCopy>& regions) {
    for (const voxel::ElementRange& r : ranges) {
        const VkDeviceSize bytes = static_cast<VkDeviceSize>(r.count) * sizeof(T);
        std::memcpy(staging + offset, src.data() + r.first, bytes);
        VkBufferCopy region{};
        region.srcOffset = offset;
        region.dstOffset = static_cast<VkDeviceSize>(r.first) * sizeof(T);
        region.size = bytes;
        regions.push_back(region);
        offset += bytes;
    }
}

VkDeviceSize rangeBytes(const std::vector<voxel::ElementRange>& ranges, size_t elementSize) {
    VkDeviceSize total = 0;
    for (const voxel::ElementRange& r : ranges) total += static_cast<VkDeviceSize>(r.count) * elementSize;
    return total;
}

} // namespace

void defaultMaterials(std::span<GpuMaterial, kMaxMaterials> out) {
    const GpuMaterial unused{vec3(1.0f, 0.0f, 1.0f), 1.0f, vec3(0.0f), 0.0f, 0.0f, 1.5f, {0u, 0u}};
    std::fill(out.begin(), out.end(), unused);

    auto set = [&out](world::Material id, vec3 albedo, vec3 emission = vec3(0.0f)) {
        GpuMaterial& m = out[static_cast<size_t>(id)];
        m.albedo = albedo;
        m.roughness = 1.0f;
        m.emission = emission;
        m.metallic = 0.0f;
        m.transmission = 0.0f;
        m.ior = 1.5f;
    };
    set(world::kGrass, vec3(0.20f, 0.42f, 0.10f));
    set(world::kDirt, vec3(0.36f, 0.25f, 0.15f));
    set(world::kStone, vec3(0.45f, 0.45f, 0.47f));
    set(world::kSand, vec3(0.76f, 0.70f, 0.50f));
    set(world::kSnow, vec3(0.90f, 0.92f, 0.95f));
    set(world::kWater, vec3(0.10f, 0.25f, 0.45f));
    set(world::kLamp, vec3(0.8f, 0.8f, 0.8f), vec3(8.0f, 7.0f, 5.0f));
    set(world::kRed, vec3(0.63f, 0.065f, 0.05f));
    set(world::kGreen, vec3(0.14f, 0.45f, 0.091f));
    set(world::kWhite, vec3(0.73f, 0.73f, 0.73f));
    set(world::kFurnace, vec3(0.5f, 0.5f, 0.5f), vec3(1.0f, 1.0f, 1.0f));
    set(world::kLampBlue, vec3(0.8f, 0.8f, 0.8f), vec3(1.0f, 2.0f, 6.0f));
    set(world::kLampDim, vec3(0.8f, 0.8f, 0.8f), vec3(0.4f, 0.4f, 0.4f));
}

std::vector<voxel::LodMaterial> lodMaterials(std::span<const GpuMaterial, kMaxMaterials> materials) {
    std::vector<voxel::LodMaterial> out(materials.size());
    for (size_t i = 0; i < materials.size(); ++i) {
        out[i].albedo = materials[i].albedo;
        out[i].emission = materials[i].emission;
    }
    return out;
}

GpuVoxelScene::GpuVoxelScene(const Context& context, DeviceAllocator& allocator)
    : m_context(context), m_allocator(allocator) {}

GpuVoxelScene::~GpuVoxelScene() {
    // Caller has waited for the device; the buffers are not referenced any more.
    for (Buffer& staging : m_updateStaging) destroyBuffer(m_context, m_allocator, staging);
    destroyBuffer(m_context, m_allocator, m_nodes);
    destroyBuffer(m_context, m_allocator, m_attrs);
    destroyBuffer(m_context, m_allocator, m_lod);
    destroyBuffer(m_context, m_allocator, m_lodRecords);
    destroyBuffer(m_context, m_allocator, m_materials);
    destroyBuffer(m_context, m_allocator, m_lights);
}

void GpuVoxelScene::upload(const voxel::VoxelTree& tree,
                           std::span<const GpuMaterial, kMaxMaterials> materials,
                           const LightList& lights, Uploader& uploader, DeletionQueue& deletions,
                           uint64_t lastUseFrame) {
    const std::vector<voxel::Node>& nodes = tree.nodes();
    const std::vector<voxel::VoxelAttr>& attrs = tree.attrs();
    const VkDeviceSize nodeBytes = nodes.size() * sizeof(voxel::Node);
    const VkDeviceSize attrBytes = attrs.size() * sizeof(voxel::VoxelAttr);
    // Level of detail (M7): one NodeLod per node, parallel to the node array, and the LodRecords
    // of the solid cells (their blended appearance, lod.hpp "Appearance").
    const voxel::LodData lod = voxel::buildLod(tree, lodMaterials(materials));
    const VkDeviceSize lodBytes = lod.nodes.size() * sizeof(voxel::NodeLod);
    const VkDeviceSize lodRecordBytes = lod.records.size() * sizeof(voxel::LodRecord);
    const VkDeviceSize materialBytes = materials.size() * sizeof(GpuMaterial);
    const VkDeviceSize lightBytes = lights.lights.size() * sizeof(GpuLight);

    // New buffers first, so the old ones stay valid until the upload has completed.
    Buffer nodeBuffer = createSceneBuffer(m_context, m_allocator, nodeBytes, "voxel nodes");
    Buffer attrBuffer = createSceneBuffer(m_context, m_allocator, attrBytes, "voxel attributes");
    Buffer lodBuffer = createSceneBuffer(m_context, m_allocator, lodBytes, "voxel lod nodes");
    Buffer lodRecordBuffer =
        createSceneBuffer(m_context, m_allocator, lodRecordBytes, "voxel lod records");
    Buffer materialBuffer =
        createSceneBuffer(m_context, m_allocator, materialBytes, "voxel materials");
    Buffer lightBuffer = createSceneBuffer(m_context, m_allocator, lightBytes, "voxel lights");

    uploader.upload(nodeBuffer, 0, nodes.data(), nodeBytes);
    uploader.upload(attrBuffer, 0, attrs.data(), attrBytes);
    uploader.upload(lodBuffer, 0, lod.nodes.data(), lodBytes);
    uploader.upload(lodRecordBuffer, 0, lod.records.data(), lodRecordBytes);
    uploader.upload(materialBuffer, 0, materials.data(), materialBytes);
    uploader.upload(lightBuffer, 0, lights.lights.data(), lightBytes);

    retireBuffers(m_context, m_allocator, deletions, lastUseFrame,
                  {m_nodes, m_attrs, m_lod, m_lodRecords, m_materials, m_lights});

    m_nodes = nodeBuffer;
    m_attrs = attrBuffer;
    m_lod = lodBuffer;
    m_lodRecords = lodRecordBuffer;
    m_materials = materialBuffer;
    m_lights = lightBuffer;
    m_lightCount = static_cast<uint32_t>(lights.lights.size());
    m_lightTotalPower = lights.totalPower;
    m_hasGlass = anyGlass(materials);
    m_hasSpecular = anySpecular(materials);
    ++m_generation;
    ++m_lightsGeneration;
    m_rootLevel = tree.rootLevel();
    const voxel::TreeStats stats = tree.stats();
    m_voxelCount = stats.voxelCount;
    m_nodeCount = stats.nodeCount;
}

void GpuVoxelScene::upload(const voxel::World& world,
                            std::span<const GpuMaterial, kMaxMaterials> materials,
                            const LightList& lights, Uploader& uploader, DeletionQueue& deletions,
                            uint64_t lastUseFrame) {
    // Capacities, not sizes: a commit that stays within them needs no new buffers (M8).
    const VkDeviceSize nodeCap = world.nodeCapacity() * sizeof(voxel::Node);
    const VkDeviceSize attrCap = world.attrCapacity() * sizeof(voxel::VoxelAttr);
    const VkDeviceSize lodCap = world.nodeCapacity() * sizeof(voxel::NodeLod);
    const VkDeviceSize lodRecordCap = world.lodRecordCapacity() * sizeof(voxel::LodRecord);
    const std::span<const voxel::Node> nodes = world.nodes();
    const std::span<const voxel::VoxelAttr> attrs = world.attrs();
    const std::span<const voxel::NodeLod> lod = world.lodNodes();
    const std::span<const voxel::LodRecord> records = world.lodRecords();
    const VkDeviceSize materialBytes = materials.size() * sizeof(GpuMaterial);
    const VkDeviceSize lightBytes = lights.lights.size() * sizeof(GpuLight);

    Buffer nodeBuffer = createSceneBuffer(m_context, m_allocator, nodeCap, "voxel nodes");
    Buffer attrBuffer = createSceneBuffer(m_context, m_allocator, attrCap, "voxel attributes");
    Buffer lodBuffer = createSceneBuffer(m_context, m_allocator, lodCap, "voxel lod nodes");
    Buffer lodRecordBuffer =
        createSceneBuffer(m_context, m_allocator, lodRecordCap, "voxel lod records");
    Buffer materialBuffer =
        createSceneBuffer(m_context, m_allocator, materialBytes, "voxel materials");
    Buffer lightBuffer = createSceneBuffer(m_context, m_allocator, lightBytes, "voxel lights");

    uploadPadded(uploader, nodeBuffer, nodes.data(), nodes.size_bytes(), nodeCap);
    uploadPadded(uploader, attrBuffer, attrs.data(), attrs.size_bytes(), attrCap);
    uploadPadded(uploader, lodBuffer, lod.data(), lod.size_bytes(), lodCap);
    uploadPadded(uploader, lodRecordBuffer, records.data(), records.size_bytes(), lodRecordCap);
    uploader.upload(materialBuffer, 0, materials.data(), materialBytes);
    uploader.upload(lightBuffer, 0, lights.lights.data(), lightBytes);

    retireBuffers(m_context, m_allocator, deletions, lastUseFrame,
                  {m_nodes, m_attrs, m_lod, m_lodRecords, m_materials, m_lights});

    m_nodes = nodeBuffer;
    m_attrs = attrBuffer;
    m_lod = lodBuffer;
    m_lodRecords = lodRecordBuffer;
    m_materials = materialBuffer;
    m_lights = lightBuffer;
    m_lightCount = static_cast<uint32_t>(lights.lights.size());
    m_lightTotalPower = lights.totalPower;
    m_hasGlass = anyGlass(materials);
    m_hasSpecular = anySpecular(materials);
    ++m_generation;
    ++m_lightsGeneration;
    m_rootLevel = world.rootLevel();
    m_voxelCount = world.voxelCount();
    m_nodeCount = nodes.size();
}

bool GpuVoxelScene::recordUpdate(const voxel::World& world, const voxel::CommitResult& result,
                                 VkCommandBuffer cmd, uint32_t slot, const LightList* lights,
                                 DeletionQueue& deletions, uint64_t lastUseFrame) {
    TV_ASSERT(valid(), "GpuVoxelScene::recordUpdate: scene is not uploaded");
    if (result.nodesGrown || result.attrsGrown || result.lodRecordsGrown) return false;
    if (!result.changed() && lights == nullptr) return true;

    // Everything the update writes goes through one staging buffer: the ranges, then the light
    // list. Too large: the caller uploads the world whole instead.
    const VkDeviceSize nodeBytes = rangeBytes(result.nodes, sizeof(voxel::Node));
    const VkDeviceSize attrBytes = rangeBytes(result.attrs, sizeof(voxel::VoxelAttr));
    const VkDeviceSize lodBytes = rangeBytes(result.lodNodes, sizeof(voxel::NodeLod));
    const VkDeviceSize lodRecordBytes = rangeBytes(result.lodRecords, sizeof(voxel::LodRecord));
    const VkDeviceSize lightBytes = lights ? lights->lights.size() * sizeof(GpuLight) : 0;
    const VkDeviceSize total = nodeBytes + attrBytes + lodBytes + lodRecordBytes + lightBytes;
    if (total > kUpdateStagingBytes) return false;

    if (slot >= m_updateStaging.size()) m_updateStaging.resize(slot + 1);
    Buffer& staging = m_updateStaging[slot];
    if (!staging) {
        BufferDesc desc{};
        desc.size = kUpdateStagingBytes;
        desc.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        desc.memory = MemoryUsage::Upload;
        desc.name = "voxel update staging";
        staging = createBuffer(m_context, m_allocator, desc);
    }
    auto* base = static_cast<std::byte*>(staging.mapped());

    // Stage the data and collect the copies per array.
    VkDeviceSize offset = 0;
    std::vector<VkBufferCopy> nodeCopies;
    std::vector<VkBufferCopy> attrCopies;
    std::vector<VkBufferCopy> lodCopies;
    std::vector<VkBufferCopy> lodRecordCopies;
    stageRanges<voxel::Node>(base, offset, world.nodes(), result.nodes, nodeCopies);
    stageRanges<voxel::VoxelAttr>(base, offset, world.attrs(), result.attrs, attrCopies);
    stageRanges<voxel::NodeLod>(base, offset, world.lodNodes(), result.lodNodes, lodCopies);
    stageRanges<voxel::LodRecord>(base, offset, world.lodRecords(), result.lodRecords,
                                  lodRecordCopies);
    Buffer newLights;
    std::vector<VkBufferCopy> lightCopies;
    if (lights) {
        newLights = createSceneBuffer(m_context, m_allocator, lightBytes, "voxel lights");
        if (lightBytes > 0) {
            std::memcpy(base + offset, lights->lights.data(), lightBytes);
            VkBufferCopy region{};
            region.srcOffset = offset;
            region.size = lightBytes;
            lightCopies.push_back(region);
        }
    }

    // Barrier: earlier frames may still read the four arrays in compute; transfer writes follow.
    const Buffer* arrays[] = {&m_nodes, &m_attrs, &m_lod, &m_lodRecords};
    auto barrierFor = [](VkBuffer handle, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
        VkBufferMemoryBarrier2 b{};
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
        b.srcStageMask = srcStage;
        b.srcAccessMask = srcAccess;
        b.dstStageMask = dstStage;
        b.dstAccessMask = dstAccess;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.buffer = handle;
        b.offset = 0;
        b.size = VK_WHOLE_SIZE;
        return b;
    };
    std::vector<VkBufferMemoryBarrier2> barriers;
    for (const Buffer* array : arrays) {
        barriers.push_back(barrierFor(array->handle, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                      VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT));
    }
    auto recordBarriers = [&](const std::vector<VkBufferMemoryBarrier2>& list) {
        VkDependencyInfo dependency{};
        dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependency.bufferMemoryBarrierCount = static_cast<uint32_t>(list.size());
        dependency.pBufferMemoryBarriers = list.data();
        vkCmdPipelineBarrier2(cmd, &dependency);
    };
    recordBarriers(barriers);

    auto copy = [&](VkBuffer dst, const std::vector<VkBufferCopy>& regions) {
        if (regions.empty()) return;
        vkCmdCopyBuffer(cmd, staging.handle, dst, static_cast<uint32_t>(regions.size()),
                        regions.data());
    };
    copy(m_nodes.handle, nodeCopies);
    copy(m_attrs.handle, attrCopies);
    copy(m_lod.handle, lodCopies);
    copy(m_lodRecords.handle, lodRecordCopies);
    if (newLights) copy(newLights.handle, lightCopies);

    // Barrier back: the copies are visible to the compute passes of this frame.
    barriers.clear();
    for (const Buffer* array : arrays) {
        barriers.push_back(barrierFor(array->handle, VK_PIPELINE_STAGE_2_COPY_BIT,
                                      VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT));
    }
    if (newLights) {
        barriers.push_back(barrierFor(newLights.handle, VK_PIPELINE_STAGE_2_COPY_BIT,
                                      VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_2_SHADER_STORAGE_READ_BIT));
    }
    recordBarriers(barriers);

    if (newLights) {
        // The previous light list may still be read by frames in flight.
        retireBuffers(m_context, m_allocator, deletions, lastUseFrame, {m_lights});
        m_lights = newLights;
        ++m_lightsGeneration;
        m_lightCount = static_cast<uint32_t>(lights->lights.size());
        m_lightTotalPower = lights->totalPower;
    }
    m_voxelCount = world.voxelCount();
    m_nodeCount = world.nodes().size(); // node slots, as upload(World) reports
    return true;
}

uint32_t GpuVoxelScene::extent() const {
    return static_cast<uint32_t>(voxel::levelSize(m_rootLevel));
}

uint64_t GpuVoxelScene::bytes() const {
    return m_nodes.size + m_attrs.size + m_lod.size + m_lodRecords.size + m_materials.size +
           m_lights.size;
}

} // namespace tv
