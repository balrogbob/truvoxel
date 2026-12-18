#include "render/voxel_scene.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "gpu/vk.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace tv {

namespace {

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

} // namespace

void defaultMaterials(std::span<GpuMaterial, kMaxMaterials> out) {
    const GpuMaterial unused{vec3(1.0f, 0.0f, 1.0f), 1.0f, vec3(0.0f), 0.0f};
    std::fill(out.begin(), out.end(), unused);

    auto set = [&out](world::Material id, vec3 albedo, vec3 emission = vec3(0.0f)) {
        GpuMaterial& m = out[static_cast<size_t>(id)];
        m.albedo = albedo;
        m.roughness = 1.0f;
        m.emission = emission;
        m.reserved = 0.0f;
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

    // Release the previous generation once frame lastUseFrame is complete. Each Buffer is
    // captured by value (plain handles), so the deferred callback owns it from here on.
    const Context* context = &m_context;
    DeviceAllocator* allocator = &m_allocator;
    for (Buffer old : {m_nodes, m_attrs, m_lod, m_lodRecords, m_materials, m_lights}) {
        if (!old) continue;
        deletions.push(lastUseFrame, [context, allocator, old]() mutable {
            destroyBuffer(*context, *allocator, old);
        });
    }

    m_nodes = nodeBuffer;
    m_attrs = attrBuffer;
    m_lod = lodBuffer;
    m_lodRecords = lodRecordBuffer;
    m_materials = materialBuffer;
    m_lights = lightBuffer;
    m_lightCount = static_cast<uint32_t>(lights.lights.size());
    m_lightTotalPower = lights.totalPower;
    ++m_generation;
    m_rootLevel = tree.rootLevel();
    const voxel::TreeStats stats = tree.stats();
    m_voxelCount = stats.voxelCount;
    m_nodeCount = stats.nodeCount;
}

uint32_t GpuVoxelScene::extent() const {
    return static_cast<uint32_t>(voxel::levelSize(m_rootLevel));
}

uint64_t GpuVoxelScene::bytes() const {
    return m_nodes.size + m_attrs.size + m_lod.size + m_lodRecords.size + m_materials.size +
           m_lights.size;
}

} // namespace tv
