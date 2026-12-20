#pragma once
// GPU copy of a VoxelTree or a voxel::World: node buffer, attribute buffer, LOD buffers,
// material table and light list, reached by device address (STORAGE_BUFFER | TRANSFER_DST,
// GpuOnly). Full upload (upload) or, for a World, incremental per-frame updates of only the
// ranges a commit wrote (recordUpdate, M8).
#include <cstdint>
#include <span>
#include <vector>

#include "gpu/resources.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "voxel/lod.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class DeletionQueue;
class Uploader;

namespace voxel {
class VoxelTree;
class World;
struct CommitResult;
}

// Linear albedos for the world::Material ids (grass, dirt, stone, sand, snow, water, lamp,
// red, green, white, furnace); unused ids are magenta (1, 0, 1) so missing materials are
// obvious. roughness 1, emission 0 except lamp (albedo (0.8, 0.8, 0.8), emission (8, 7, 5))
// and furnace (albedo (0.5, 0.5, 0.5), emission (1, 1, 1)). red (0.63, 0.065, 0.05),
// green (0.14, 0.45, 0.091), white (0.73, 0.73, 0.73); lamp blue (albedo 0.8, emission
// (1, 2, 6)), lamp dim (albedo 0.8, emission (0.4, 0.4, 0.4)).
void defaultMaterials(std::span<GpuMaterial, kMaxMaterials> out);
// {albedo, emission} of every material, for voxel::buildLod.
std::vector<voxel::LodMaterial> lodMaterials(std::span<const GpuMaterial, kMaxMaterials> materials);

class GpuVoxelScene {
public:
    GpuVoxelScene(const Context& context, DeviceAllocator& allocator);
    ~GpuVoxelScene(); // destroys the buffers immediately (caller has waited for the device)
    GpuVoxelScene(const GpuVoxelScene&) = delete;
    GpuVoxelScene& operator=(const GpuVoxelScene&) = delete;

    // Uploads tree.nodes(), tree.attrs() (whole arrays, free slots included, so indices stay
    // valid), voxel::buildLod(tree, lodMaterials(materials)) (M7; nodes the same length as the
    // node array, and the records), the material table
    // and the light list (at least 16 bytes even when empty).
    // Increments generation(). Previous buffers are released through `deletions` at
    // `lastUseFrame` (the last frame number that may still read them). Buffers are at least
    // 16 bytes (an empty attribute array still gets a valid address).
    void upload(const voxel::VoxelTree& tree, std::span<const GpuMaterial, kMaxMaterials> materials,
                const LightList& lights, Uploader& uploader, DeletionQueue& deletions,
                uint64_t lastUseFrame);

    // Full upload of a World: buffers sized to the world's capacities (nodeCapacity() nodes
    // and NodeLods, attrCapacity() attributes, lodRecordCapacity() records), filled with the
    // committed arrays (the rest zero), so later commits fit until a *Grown flag. LOD comes
    // from world.lodNodes()/lodRecords() (not rebuilt here). Increments generation().
    void upload(const voxel::World& world, std::span<const GpuMaterial, kMaxMaterials> materials,
                const LightList& lights, Uploader& uploader, DeletionQueue& deletions,
                uint64_t lastUseFrame);
    // Incremental update after world.commit() returned `result` (M8). Records into `cmd`
    // (the frame's command buffer, before any pass of the frame reads the scene):
    //   barrier COMPUTE_SHADER read -> TRANSFER write on the four buffers (earlier frames on
    //   the queue may still read them), copies of every range of `result` from this frame
    //   slot's staging buffer (host-visible, kUpdateStagingBytes, one per slot, owned here;
    //   the slot's previous use has completed when the caller reuses the slot), then barrier
    //   TRANSFER write -> COMPUTE_SHADER read.
    // If `lights` is non-null (result.lightsChanged), the light list goes into a new buffer
    // (the old one released through `deletions` at lastUseFrame) and lightCount /
    // lightTotalPower change. Does not change generation() (an edit is not a new scene).
    // Returns false and records nothing when an array grew or the ranges exceed the staging
    // buffer: the caller then calls upload(world, ...) (full upload, new buffers).
    static constexpr VkDeviceSize kUpdateStagingBytes = 16ull << 20;
    bool recordUpdate(const voxel::World& world, const voxel::CommitResult& result,
                      VkCommandBuffer cmd, uint32_t slot, const LightList* lights,
                      DeletionQueue& deletions, uint64_t lastUseFrame);

    bool valid() const { return static_cast<bool>(m_nodes); }
    VkDeviceAddress nodes() const { return m_nodes.address; }
    VkDeviceAddress attrs() const { return m_attrs.address; }
    VkDeviceAddress lod() const { return m_lod.address; }   // voxel::NodeLod[node array size]
    VkDeviceAddress lodRecords() const { return m_lodRecords.address; } // voxel::LodRecord[]
    VkDeviceAddress materials() const { return m_materials.address; }
    VkDeviceAddress lights() const { return m_lights.address; }
    uint32_t lightCount() const { return m_lightCount; }
    // M13b: the material table of the last upload has a glass material (transmission >= 0.5).
    bool hasGlass() const { return m_hasGlass; }
    // M13b: any material is not diffuse-kind (FrameUniforms::hasSpecular).
    bool hasSpecular() const { return m_hasSpecular; }
    float lightTotalPower() const { return m_lightTotalPower; }
    uint64_t generation() const { return m_generation; } // 0 before the first upload
    // M14c: changes whenever the light list is replaced (an upload, or an edit that changed it):
    // ReSTIR reservoirs name lights by index, so they are dropped when it changes.
    uint64_t lightsGeneration() const { return m_lightsGeneration; }
    uint32_t rootLevel() const { return m_rootLevel; }
    uint32_t extent() const;        // 4^rootLevel
    uint64_t bytes() const;         // total size of the six buffers
    uint64_t voxelCount() const { return m_voxelCount; }
    uint64_t nodeCount() const { return m_nodeCount; } // live nodes at upload time

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    Buffer m_nodes;
    Buffer m_attrs;
    Buffer m_lod;
    Buffer m_lodRecords;
    Buffer m_materials;
    Buffer m_lights;
    bool m_hasGlass = false;
    bool m_hasSpecular = false;
    uint32_t m_lightCount = 0;
    float m_lightTotalPower = 0.0f;
    uint64_t m_generation = 0;
    uint64_t m_lightsGeneration = 0;
    uint32_t m_rootLevel = 0;
    uint64_t m_voxelCount = 0;
    uint64_t m_nodeCount = 0;
    // recordUpdate's staging buffers, one per frame slot (created on first use, see recordUpdate).
    std::vector<Buffer> m_updateStaging;
};

} // namespace tv
