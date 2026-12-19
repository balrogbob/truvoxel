#pragma once
// GPU copies of the shapes of moving voxel objects (M8, voxel/object.hpp). Each shape
// (identified by its VoxelTree pointer) gets its own pair of GpuOnly buffers (STORAGE |
// SHADER_DEVICE_ADDRESS | TRANSFER_DST): its nodes (voxel::Node, 16 B) and attrs (VoxelAttr,
// 4 B, at least one element), uploaded with the blocking Uploader (load-time path, like
// GpuVoxelScene::upload). The instance records (GpuInstance::nodes / attrs) point at them.
//
// Shapes are immutable while resident: after changing a shape's tree, call invalidate(shape)
// (its old buffers go through the DeletionQueue, so frames in flight keep reading them) and
// the next sync() uploads it again. forget() drops a shape the caller is about to destroy.
#include <cstdint>
#include <span>
#include <unordered_map>

#include "gpu/resources.hpp"
#include "render/gpu_types.hpp"
#include "voxel/object.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class DeletionQueue;
class Uploader;

class GpuObjectPool {
public:
    // `context` is needed for createBuffer/destroyBuffer (added to the contract in M8 part 2:
    // the pool could not create its buffers without it).
    GpuObjectPool(const Context& context, DeviceAllocator& allocator, Uploader& uploader,
                  DeletionQueue& deletions);
    ~GpuObjectPool(); // destroys its buffers immediately (caller has waited for the device)
    GpuObjectPool(const GpuObjectPool&) = delete;
    GpuObjectPool& operator=(const GpuObjectPool&) = delete;

    // Uploads every non-null shape of `objects` that is not resident (blocking). Returns the
    // number of shapes uploaded. Call between frames (before addPasses).
    uint32_t sync(std::span<const voxel::SceneObject> objects);
    // lastUseFrame: the last frame number recorded that may read the shape's buffers (the
    // DeletionQueue frees them once that frame has completed).
    void invalidate(const voxel::VoxelTree* shape, uint64_t lastUseFrame);
    void forget(const voxel::VoxelTree* shape, uint64_t lastUseFrame);

    struct ShapeAddress {
        uint64_t nodes = 0;
        uint64_t attrs = 0;
    };
    // Device addresses of a resident shape ({0, 0} if not resident).
    ShapeAddress address(const voxel::VoxelTree* shape) const;
    uint32_t residentShapes() const { return static_cast<uint32_t>(m_shapes.size()); }
    uint64_t residentBytes() const;

private:
    struct Shape {
        Buffer nodes;
        Buffer attrs;
    };
    const Context& m_context;
    DeviceAllocator& m_allocator;
    Uploader& m_uploader;
    DeletionQueue& m_deletions;
    std::unordered_map<const voxel::VoxelTree*, Shape> m_shapes;
};

// The instance record of slot `slot` (gpu_types.hpp): the 4 matrices copied row by row from
// the voxel::ObjectSlot, nodes/attrs from the pool, rootLevel, flags = (active ?
// kInstanceActive : 0) | (moved ? kInstanceMoved : 0). An inactive slot, or one whose shape
// is not resident, gets flags 0 (and zero addresses).
GpuInstance makeGpuInstance(const voxel::ObjectSlot& slot, const voxel::VoxelTree* shape,
                            const GpuObjectPool& pool);

} // namespace tv
