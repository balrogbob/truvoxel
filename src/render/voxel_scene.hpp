#pragma once
// GPU copy of a VoxelTree: node buffer, attribute buffer and material table, reached by
// device address (STORAGE_BUFFER | TRANSFER_DST, GpuOnly). Full re-upload on change (M3);
// incremental deltas arrive with M8.
#include <cstdint>
#include <span>

#include "gpu/resources.hpp"
#include "render/gpu_types.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class DeletionQueue;
class Uploader;

namespace voxel {
class VoxelTree;
}

// Linear albedos for the world::Material ids (grass, dirt, stone, sand, snow, water, lamp);
// unused ids are magenta (1, 0, 1) so missing materials are obvious. roughness 1, emission 0
// except lamp (emission (8, 7, 5)).
void defaultMaterials(std::span<GpuMaterial, kMaxMaterials> out);

class GpuVoxelScene {
public:
    GpuVoxelScene(const Context& context, DeviceAllocator& allocator);
    ~GpuVoxelScene(); // destroys the buffers immediately (caller has waited for the device)
    GpuVoxelScene(const GpuVoxelScene&) = delete;
    GpuVoxelScene& operator=(const GpuVoxelScene&) = delete;

    // Uploads tree.nodes(), tree.attrs() (whole arrays, free slots included, so indices stay
    // valid) and the material table. Previous buffers are released through `deletions` at
    // `lastUseFrame` (the last frame number that may still read them). Buffers are at least
    // 16 bytes (an empty attribute array still gets a valid address).
    void upload(const voxel::VoxelTree& tree, std::span<const GpuMaterial, kMaxMaterials> materials,
                Uploader& uploader, DeletionQueue& deletions, uint64_t lastUseFrame);

    bool valid() const { return static_cast<bool>(m_nodes); }
    VkDeviceAddress nodes() const { return m_nodes.address; }
    VkDeviceAddress attrs() const { return m_attrs.address; }
    VkDeviceAddress materials() const { return m_materials.address; }
    uint32_t rootLevel() const { return m_rootLevel; }
    uint32_t extent() const;        // 4^rootLevel
    uint64_t bytes() const;         // total size of the three buffers
    uint64_t voxelCount() const { return m_voxelCount; }
    uint64_t nodeCount() const { return m_nodeCount; } // live nodes at upload time

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    Buffer m_nodes;
    Buffer m_attrs;
    Buffer m_materials;
    uint32_t m_rootLevel = 0;
    uint64_t m_voxelCount = 0;
    uint64_t m_nodeCount = 0;
};

} // namespace tv
