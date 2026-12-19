// GPU copies of object shapes (render/object_pool.hpp).
#include "render/object_pool.hpp"

#include <algorithm>
#include <cstring>
#include <utility>

#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/upload.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace tv {
namespace {

constexpr VkDeviceSize kMinBufferBytes = 16; // an empty attribute array still gets a valid address

Buffer createShapeBuffer(const Context& context, DeviceAllocator& allocator, VkDeviceSize bytes,
                         const char* name) {
    BufferDesc desc{};
    desc.size = std::max(bytes, kMinBufferBytes);
    desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    desc.memory = MemoryUsage::GpuOnly;
    desc.name = name;
    return createBuffer(context, allocator, desc);
}

} // namespace

GpuObjectPool::GpuObjectPool(const Context& context, DeviceAllocator& allocator, Uploader& uploader,
                             DeletionQueue& deletions)
    : m_context(context), m_allocator(allocator), m_uploader(uploader), m_deletions(deletions) {}

GpuObjectPool::~GpuObjectPool() {
    // Caller has waited for the device; nothing references the buffers any more.
    for (auto& [shape, buffers] : m_shapes) {
        destroyBuffer(m_context, m_allocator, buffers.nodes);
        destroyBuffer(m_context, m_allocator, buffers.attrs);
    }
    m_shapes.clear();
}

uint32_t GpuObjectPool::sync(std::span<const voxel::SceneObject> objects) {
    uint32_t uploaded = 0;
    for (const voxel::SceneObject& object : objects) {
        const voxel::VoxelTree* shape = object.shape;
        if (!shape || m_shapes.contains(shape)) continue;

        const std::vector<voxel::Node>& nodes = shape->nodes();
        const std::vector<voxel::VoxelAttr>& attrs = shape->attrs();
        const VkDeviceSize nodeBytes = nodes.size() * sizeof(voxel::Node);
        const VkDeviceSize attrBytes = attrs.size() * sizeof(voxel::VoxelAttr);

        Shape buffers;
        buffers.nodes = createShapeBuffer(m_context, m_allocator, nodeBytes, "object nodes");
        buffers.attrs = createShapeBuffer(m_context, m_allocator, attrBytes, "object attributes");
        if (nodeBytes > 0) m_uploader.upload(buffers.nodes, 0, nodes.data(), nodeBytes);
        if (attrBytes > 0) m_uploader.upload(buffers.attrs, 0, attrs.data(), attrBytes);
        m_shapes.emplace(shape, buffers);
        ++uploaded;
    }
    return uploaded;
}

void GpuObjectPool::invalidate(const voxel::VoxelTree* shape, uint64_t lastUseFrame) {
    const auto it = m_shapes.find(shape);
    if (it == m_shapes.end()) return;
    const Context* ctx = &m_context;
    DeviceAllocator* alloc = &m_allocator;
    Buffer nodes = it->second.nodes;
    Buffer attrs = it->second.attrs;
    m_shapes.erase(it);
    // Frames in flight may still read the old buffers: the queue frees them once lastUseFrame
    // has completed.
    m_deletions.push(lastUseFrame, [ctx, alloc, nodes, attrs]() mutable {
        destroyBuffer(*ctx, *alloc, nodes);
        destroyBuffer(*ctx, *alloc, attrs);
    });
}

void GpuObjectPool::forget(const voxel::VoxelTree* shape, uint64_t lastUseFrame) {
    // Same release as invalidate: the caller destroys the tree, frames in flight may still read
    // the buffers.
    invalidate(shape, lastUseFrame);
}

GpuObjectPool::ShapeAddress GpuObjectPool::address(const voxel::VoxelTree* shape) const {
    const auto it = m_shapes.find(shape);
    if (it == m_shapes.end()) return {};
    return ShapeAddress{it->second.nodes.address, it->second.attrs.address};
}

uint64_t GpuObjectPool::residentBytes() const {
    uint64_t total = 0;
    for (const auto& [shape, buffers] : m_shapes) total += buffers.nodes.size + buffers.attrs.size;
    return total;
}

GpuInstance makeGpuInstance(const voxel::ObjectSlot& slot, const voxel::VoxelTree* shape,
                            const GpuObjectPool& pool) {
    GpuInstance out{};
    if (!slot.active) return out;
    const GpuObjectPool::ShapeAddress addr = pool.address(shape);
    if (addr.nodes == 0) return out;

    // Row r of each Mat3x4 (a, b, c, d) goes to indices 4 * r .. 4 * r + 3.
    auto copy = [](float (&dst)[12], const voxel::Mat3x4& src) {
        for (uint32_t r = 0; r < 3; ++r)
            for (uint32_t c = 0; c < 4; ++c) dst[4 * r + c] = src.m[r][c];
    };
    copy(out.worldToObject, slot.worldToObject);
    copy(out.objectToWorld, slot.objectToWorld);
    copy(out.prevWorldToObject, slot.prevWorldToObject);
    copy(out.prevObjectToWorld, slot.prevObjectToWorld);
    out.nodes = addr.nodes;
    out.attrs = addr.attrs;
    out.rootLevel = slot.rootLevel;
    out.flags = kInstanceActive | (slot.moved ? kInstanceMoved : 0u);
    return out;
}

} // namespace tv
