#include "render/hw_scene.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <map>
#include <set>
#include <tuple>
#include <utility>

#include "core/log.hpp"
#include "gpu/accel.hpp"
#include "gpu/context.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"
#include "render/gpu_types.hpp"
#include "voxel/world.hpp"

namespace tv {
namespace {

constexpr uint32_t kIndexLimit = 1u << 24; // custom index / SBT offset bits of a TLAS instance

// Chunks are keyed by (z, y, x) so that iteration (and so the prims layout) is deterministic.
using ChunkKey = std::tuple<int32_t, int32_t, int32_t>;

ChunkKey keyOf(ivec3 min) { return ChunkKey{min.z, min.y, min.x}; }

// One chunk's boxes: the fine boxes and their AABB input and BLAS, and the chunk's coarse boxes
// (cached: they are concatenated into the coarse BLAS input, which is rebuilt only when that
// concatenation changes).
struct ChunkBlas {
    std::vector<voxel::HwBox> boxes;  // fine boxes
    std::vector<voxel::HwBox> coarse; // coarse boxes inside the chunk (hwChunkCoarseBoxes)
    Buffer aabbs;          // VkAabbPositionsKHR[boxes.size()], Upload
    AccelStructure blas;   // empty until the next buildFrame built it
    bool dirty = true;     // the BLAS must be (re)built by the next buildFrame
    uint32_t offset = 0;   // first box in the prims buffer (set when prims are written)
};

// One frame slot's TLAS. Its storage, build scratch and instance buffer are sized for
// `capacity` instances and kept for as long as the instance count fits; a slot that grows
// retires all three.
struct SlotTlas {
    AccelStructure tlas;
    Buffer instances;                   // VkAccelerationStructureInstanceKHR[capacity], Upload
    Buffer scratch;                     // build scratch sized for `capacity` instances
    VkDeviceAddress scratchAddress = 0; // scratch.address aligned up
    uint32_t capacity = 0;              // instances the buffers hold (at least 1 once created)
};

VkDeviceAddress alignUpAddress(VkDeviceAddress value, VkDeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

Buffer createUpload(const Context& context, DeviceAllocator& allocator, VkDeviceSize bytes,
                    VkBufferUsageFlags usage, const char* name) {
    BufferDesc desc;
    desc.size = std::max<VkDeviceSize>(bytes, 16);
    desc.usage = usage;
    desc.memory = MemoryUsage::Upload;
    desc.name = name;
    return createBuffer(context, allocator, desc);
}

void writeAabbs(const std::vector<voxel::HwBox>& boxes, Buffer& buffer) {
    auto* out = static_cast<VkAabbPositionsKHR*>(buffer.mapped());
    for (size_t i = 0; i < boxes.size(); ++i) {
        const voxel::HwBox& b = boxes[i];
        const float size = static_cast<float>(b.size());
        const float x = static_cast<float>(b.min.x), y = static_cast<float>(b.min.y),
                    z = static_cast<float>(b.min.z);
        out[i].minX = x - kHwBoxInflate;
        out[i].minY = y - kHwBoxInflate;
        out[i].minZ = z - kHwBoxInflate;
        out[i].maxX = x + size + kHwBoxInflate;
        out[i].maxY = y + size + kHwBoxInflate;
        out[i].maxZ = z + size + kHwBoxInflate;
    }
}

// Chunk min corners of the tree, sorted by (z, y, x). A tree with rootLevel <= kChunkLevel is
// one chunk at the origin; otherwise the level-kChunkLevel nodes of the top region (non-empty
// by the format rules: no empty masks below the root).
void collectChunks(voxel::TreeView tree, uint32_t rootLevel, std::vector<ivec3>& out) {
    out.clear();
    if (tree.nodes.empty()) return;
    if (rootLevel <= voxel::kChunkLevel) {
        out.push_back(ivec3{0, 0, 0});
        return;
    }
    struct Item {
        uint32_t node;
        uint32_t level;
        ivec3 origin;
    };
    std::vector<Item> stack{Item{0, rootLevel, ivec3{0, 0, 0}}};
    while (!stack.empty()) {
        const Item item = stack.back();
        stack.pop_back();
        const voxel::Node& n = tree.nodes[item.node];
        // A truncated node's children are not stored (its groups are coarse boxes): no chunks
        // below it, and its childBase is not a child position.
        if (voxel::isTruncated(n)) continue;
        const uint64_t mask = n.mask();
        const uint32_t childLevel = item.level - 1;
        const int32_t childSize = voxel::levelSize(childLevel);
        for (uint32_t i = 0; i < 64; ++i) {
            if (((mask >> i) & 1u) == 0) continue;
            const ivec3 c = voxel::childCoord(i);
            const ivec3 origin{item.origin.x + c.x * childSize, item.origin.y + c.y * childSize,
                               item.origin.z + c.z * childSize};
            if (childLevel == voxel::kChunkLevel) {
                out.push_back(origin);
            } else {
                stack.push_back(Item{n.childBase + voxel::rankBelow(mask, i), childLevel, origin});
            }
        }
    }
    std::sort(out.begin(), out.end(), [](ivec3 a, ivec3 b) {
        return std::tie(a.z, a.y, a.x) < std::tie(b.z, b.y, b.x);
    });
}

void retireAccel(DeletionQueue& deletions, uint64_t frame, const Context& context,
                 DeviceAllocator& allocator, AccelStructure& accel) {
    if (!accel) return;
    deletions.push(frame, [ctx = &context, alloc = &allocator, old = accel]() mutable {
        destroyAccel(*ctx, *alloc, old);
    });
    accel = AccelStructure{};
}

void retireBuffer(DeletionQueue& deletions, uint64_t frame, const Context& context,
                  DeviceAllocator& allocator, Buffer& buffer) {
    if (!buffer) return;
    deletions.push(frame, [ctx = &context, alloc = &allocator, old = buffer]() mutable {
        destroyBuffer(*ctx, *alloc, old);
    });
    buffer = Buffer{};
}

VkAccelerationStructureInstanceKHR identityInstance() {
    VkAccelerationStructureInstanceKHR inst{};
    inst.transform.matrix[0][0] = 1.0f;
    inst.transform.matrix[1][1] = 1.0f;
    inst.transform.matrix[2][2] = 1.0f;
    return inst;
}

uint64_t bytesOf(const AccelStructure& accel) { return accel ? accel.buffer.size : 0; }
uint64_t bytesOf(const Buffer& buffer) { return buffer ? buffer.size : 0; }

// TLAS geometry and build info (BUILD mode, PREFER_FAST_TRACE, as accel.cpp's buildTlas). The
// slot's TLAS is built with these directly: accel.cpp allocates a new structure per call, and
// a slot keeps one for its whole life.
VkAccelerationStructureGeometryKHR tlasGeometry(VkDeviceAddress instances) {
    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.flags = 0;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress = instances;
    return geometry;
}

VkAccelerationStructureBuildGeometryInfoKHR tlasInfo(const VkAccelerationStructureGeometryKHR* geometry) {
    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = geometry;
    return info;
}

// Creates the storage and scratch of a slot's TLAS for slot.capacity instances (slot.instances
// must already hold that capacity). Called when the slot grows; the TLAS is then built by
// recordTlasBuild every frame.
void createSlotTlas(const Context& context, DeviceAllocator& allocator, SlotTlas& slot) {
    const VkDevice device = context.device();
    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(slot.instances.address);
    const VkAccelerationStructureBuildGeometryInfoKHR info = tlasInfo(&geometry);
    const uint32_t maxCount = slot.capacity;
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                            &maxCount, &sizes);

    BufferDesc storageDesc{};
    storageDesc.size = sizes.accelerationStructureSize;
    storageDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.name = "hw tlas";
    slot.tlas = AccelStructure{};
    slot.tlas.buffer = createBuffer(context, allocator, storageDesc);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = slot.tlas.buffer.handle;
    createInfo.offset = 0;
    createInfo.size = sizes.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    TV_VK_CHECK(vkCreateAccelerationStructureKHR(device, &createInfo, nullptr, &slot.tlas.handle));
    context.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, slot.tlas.handle, "hw tlas");

    // Scratch: slack of one alignment unit so the aligned start still has buildScratchSize bytes.
    const VkDeviceSize alignment = context.accelScratchAlignment() > 0 ? context.accelScratchAlignment() : 1;
    BufferDesc scratchDesc{};
    scratchDesc.size = sizes.buildScratchSize + alignment;
    scratchDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.name = "hw tlas scratch";
    slot.scratch = createBuffer(context, allocator, scratchDesc);
    slot.scratchAddress = alignUpAddress(slot.scratch.address, alignment);
}

// Records a BUILD of `count` instances (count <= slot.capacity) into the slot's existing TLAS.
// Re-building into the same structure is valid in BUILD mode; the slot's previous build has
// completed (see HwScene::buildFrame).
void recordTlasBuild(VkCommandBuffer cmd, const Context& context, SlotTlas& slot, uint32_t count) {
    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(slot.instances.address);
    VkAccelerationStructureBuildGeometryInfoKHR info = tlasInfo(&geometry);
    info.dstAccelerationStructure = slot.tlas.handle;
    info.scratchData.deviceAddress = slot.scratchAddress;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    range.primitiveOffset = 0;
    range.firstVertex = 0;
    range.transformOffset = 0;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = slot.tlas.handle;
    slot.tlas.address = vkGetAccelerationStructureDeviceAddressKHR(context.device(), &addressInfo);
}

// Sets one chunk's boxes now. A chunk with neither fine nor coarse boxes is removed (its
// structures are retired by the next buildFrame). Otherwise a changed fine set marks the
// chunk's BLAS dirty (a chunk with no fine boxes has no BLAS: a truncated L3/L4 chunk is
// coarse boxes only), and the coarse boxes are cached (refreshCoarse concatenates them).
void setChunk(std::map<ChunkKey, ChunkBlas>& chunks, std::vector<AccelStructure>& retiredAccels,
              std::vector<Buffer>& retiredBuffers, bool& primsDirty, ChunkKey key,
              std::vector<voxel::HwBox>&& fine, std::vector<voxel::HwBox>&& coarse) {
    auto it = chunks.find(key);
    if (fine.empty() && coarse.empty()) {
        if (it == chunks.end()) return;
        // The structures may still be read by frames in flight: retired by buildFrame.
        if (it->second.blas) retiredAccels.push_back(it->second.blas);
        if (it->second.aabbs) retiredBuffers.push_back(it->second.aabbs);
        chunks.erase(it);
        primsDirty = true;
        return;
    }
    if (it == chunks.end()) {
        ChunkBlas& chunk = chunks[key];
        chunk.boxes = std::move(fine);
        chunk.coarse = std::move(coarse);
        chunk.dirty = !chunk.boxes.empty();
        primsDirty = true;
        return;
    }
    ChunkBlas& chunk = it->second;
    if (chunk.boxes != fine) {
        if (fine.empty() && chunk.blas) {
            // Went coarse-only: the fine BLAS goes (frames in flight may still read it).
            retiredAccels.push_back(chunk.blas);
            retiredBuffers.push_back(chunk.aabbs);
            chunk.blas = AccelStructure{};
            chunk.aabbs = Buffer{};
        }
        chunk.boxes = std::move(fine);
        chunk.dirty = !chunk.boxes.empty();
        primsDirty = true;
    }
    chunk.coarse = std::move(coarse);
}

} // namespace

struct HwScene::Impl {
    bool decomposable = false; // the tree last given has rootLevel >= 2 (fine boxes exist)
    std::map<ChunkKey, ChunkBlas> chunks;
    // The coarse BLAS input: every chunk's coarse boxes (key order), then the top coarse boxes
    // (hwTopCoarseBoxes). Rebuilt by refreshCoarse; the BLAS is rebuilt only when it changed.
    std::vector<voxel::HwBox> coarse;
    AccelStructure coarseBlas;
    Buffer coarseAabbs;
    uint32_t coarseOffset = 0;
    bool coarseDirty = false;

    AccelStructure unitBlas;   // one AABB [0, 1]^3, shared by the object instances
    Buffer unitAabbs;

    Buffer prims;              // GpuHwPrim[]: every world BLAS's boxes, back to back
    bool primsDirty = true;

    std::vector<SlotTlas> slots;

    // Replaced by rebuildAll / chunksChanged (which have no frame number): the next buildFrame
    // hands them to the DeletionQueue.
    std::vector<AccelStructure> retiredAccels;
    std::vector<Buffer> retiredBuffers;
};

HwScene::HwScene(const Context& context, DeviceAllocator& allocator)
    : m_context(context), m_allocator(allocator), m_impl(std::make_unique<Impl>()) {
    TV_ASSERT(context.rayTracingEnabled(), "HwScene requires ray tracing to be enabled");
}

HwScene::~HwScene() {
    // Everything now: the caller has waited for the device.
    Impl& im = *m_impl;
    for (auto& [key, chunk] : im.chunks) {
        destroyAccel(m_context, m_allocator, chunk.blas);
        destroyBuffer(m_context, m_allocator, chunk.aabbs);
    }
    destroyAccel(m_context, m_allocator, im.coarseBlas);
    destroyBuffer(m_context, m_allocator, im.coarseAabbs);
    destroyAccel(m_context, m_allocator, im.unitBlas);
    destroyBuffer(m_context, m_allocator, im.unitAabbs);
    destroyBuffer(m_context, m_allocator, im.prims);
    for (SlotTlas& slot : im.slots) {
        destroyAccel(m_context, m_allocator, slot.tlas);
        destroyBuffer(m_context, m_allocator, slot.instances);
        destroyBuffer(m_context, m_allocator, slot.scratch);
    }
    for (AccelStructure& accel : im.retiredAccels) destroyAccel(m_context, m_allocator, accel);
    for (Buffer& buffer : im.retiredBuffers) destroyBuffer(m_context, m_allocator, buffer);
}

namespace {
// Recomputes the coarse BLAS input from the chunks' cached coarse boxes and, for a decomposable
// tree, the top coarse boxes (recomputed from the tree now). The coarse BLAS and the prims are
// marked stale only when the input differs from the last one.
void refreshCoarse(const std::map<ChunkKey, ChunkBlas>& chunks, bool decomposable, voxel::TreeView tree,
                   std::vector<voxel::HwBox>& coarse, bool& coarseDirty, bool& primsDirty) {
    std::vector<voxel::HwBox> next;
    for (const auto& entry : chunks)
        next.insert(next.end(), entry.second.coarse.begin(), entry.second.coarse.end());
    if (decomposable) {
        std::vector<voxel::HwBox> top;
        voxel::hwTopCoarseBoxes(tree, top);
        next.insert(next.end(), top.begin(), top.end());
    }
    if (next != coarse) {
        coarse = std::move(next);
        coarseDirty = true;
        primsDirty = true;
    }
}
} // namespace

void HwScene::rebuildAll(voxel::TreeView tree, uint32_t rootLevel) {
    const auto start = std::chrono::steady_clock::now();
    Impl& im = *m_impl;
    im.decomposable = rootLevel >= 2;
    std::vector<ivec3> mins;
    if (im.decomposable) collectChunks(tree, rootLevel, mins);

    std::set<ChunkKey> present;
    for (ivec3 min : mins) {
        std::vector<voxel::HwBox> fine;
        std::vector<voxel::HwBox> coarse;
        voxel::hwFineBoxes(tree, min, fine);
        voxel::hwChunkCoarseBoxes(tree, min, coarse);
        present.insert(keyOf(min));
        setChunk(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, keyOf(min),
                 std::move(fine), std::move(coarse));
    }
    // Chunks that are no longer present (only when a scene is rebuilt over another one, or the
    // tree cannot be decomposed: then there are none at all).
    std::vector<ChunkKey> gone;
    for (const auto& [key, chunk] : im.chunks)
        if (!present.contains(key)) gone.push_back(key);
    for (ChunkKey key : gone)
        setChunk(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, key, {}, {});

    refreshCoarse(im.chunks, im.decomposable, tree, im.coarse, im.coarseDirty, im.primsDirty);

    m_stats.cpuBoxMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void HwScene::chunksChanged(voxel::TreeView tree, uint32_t rootLevel, std::span<const ivec3> chunks) {
    const auto start = std::chrono::steady_clock::now();
    Impl& im = *m_impl;
    im.decomposable = rootLevel >= 2;
    for (ivec3 min : chunks) {
        std::vector<voxel::HwBox> fine;
        std::vector<voxel::HwBox> coarse;
        if (im.decomposable) {
            voxel::hwFineBoxes(tree, min, fine);
            voxel::hwChunkCoarseBoxes(tree, min, coarse);
        }
        setChunk(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, keyOf(min),
                 std::move(fine), std::move(coarse));
    }
    refreshCoarse(im.chunks, im.decomposable, tree, im.coarse, im.coarseDirty, im.primsDirty);
    m_stats.cpuBoxMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void HwScene::buildFrame(VkCommandBuffer cmd, uint32_t slot, std::span<const voxel::ObjectSlot> objects,
                         DeletionQueue& deletions, uint64_t frame) {
    Impl& im = *m_impl;
    const Context& context = m_context;
    DeviceAllocator& allocator = m_allocator;
    uint32_t built = 0;

    // Structures replaced since the last frame: released when this frame has completed.
    for (AccelStructure& accel : im.retiredAccels) retireAccel(deletions, frame, context, allocator, accel);
    for (Buffer& buffer : im.retiredBuffers) retireBuffer(deletions, frame, context, allocator, buffer);
    im.retiredAccels.clear();
    im.retiredBuffers.clear();

    // The unit BLAS (object instances), built once.
    if (!im.unitBlas) {
        im.unitAabbs = createUpload(context, allocator, sizeof(VkAabbPositionsKHR),
                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                    "hw unit aabb");
        auto* unit = static_cast<VkAabbPositionsKHR*>(im.unitAabbs.mapped());
        *unit = VkAabbPositionsKHR{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
        Buffer scratch;
        im.unitBlas = buildBlasAabbs(context, allocator, cmd, im.unitAabbs.address, 1, scratch,
                                     "hw unit blas");
        retireBuffer(deletions, frame, context, allocator, scratch);
        ++built;
    }

    // Chunk BLASes whose boxes changed.
    for (auto& [key, chunk] : im.chunks) {
        if (!chunk.dirty) continue;
        retireAccel(deletions, frame, context, allocator, chunk.blas);
        retireBuffer(deletions, frame, context, allocator, chunk.aabbs);
        chunk.dirty = false;
        if (chunk.boxes.empty()) continue; // coarse-only chunk (truncated): no fine BLAS
        const uint32_t count = static_cast<uint32_t>(chunk.boxes.size());
        chunk.aabbs = createUpload(context, allocator, count * sizeof(VkAabbPositionsKHR),
                                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                   "hw chunk aabbs");
        writeAabbs(chunk.boxes, chunk.aabbs);
        Buffer scratch;
        chunk.blas = buildBlasAabbs(context, allocator, cmd, chunk.aabbs.address, count, scratch,
                                    "hw chunk blas");
        retireBuffer(deletions, frame, context, allocator, scratch);
        ++built;
    }

    // Coarse BLAS: over the concatenated coarse input (refreshCoarse), rebuilt only when it changed.
    if (im.coarseDirty) {
        retireAccel(deletions, frame, context, allocator, im.coarseBlas);
        retireBuffer(deletions, frame, context, allocator, im.coarseAabbs);
        if (!im.coarse.empty()) {
            const uint32_t count = static_cast<uint32_t>(im.coarse.size());
            im.coarseAabbs = createUpload(context, allocator, count * sizeof(VkAabbPositionsKHR),
                                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                          "hw coarse aabbs");
            writeAabbs(im.coarse, im.coarseAabbs);
            Buffer scratch;
            im.coarseBlas = buildBlasAabbs(context, allocator, cmd, im.coarseAabbs.address, count,
                                           scratch, "hw coarse blas");
            retireBuffer(deletions, frame, context, allocator, scratch);
            ++built;
        }
        im.coarseDirty = false;
    }

    // Prims: offsets of every world BLAS, then the boxes in the same order (the coarse boxes
    // last, in the coarse BLAS's order).
    if (im.primsDirty || !im.prims) {
        uint64_t total = 0;
        for (auto& [key, chunk] : im.chunks) {
            chunk.offset = static_cast<uint32_t>(total);
            total += chunk.boxes.size();
            TV_ASSERT(total < kIndexLimit, "HwScene: more than 2^24 boxes (instance custom index)");
        }
        im.coarseOffset = static_cast<uint32_t>(total);
        total += im.coarse.size();
        TV_ASSERT(total < kIndexLimit, "HwScene: more than 2^24 boxes (instance custom index)");

        Buffer prims = createUpload(context, allocator, total * sizeof(GpuHwPrim),
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, "hw prims");
        auto* out = static_cast<uint32_t*>(prims.mapped());
        const auto pack = [&out](const std::vector<voxel::HwBox>& boxes) {
            for (const voxel::HwBox& box : boxes) {
                box.pack(out);
                out += 2;
            }
        };
        for (auto& [key, chunk] : im.chunks) pack(chunk.boxes);
        pack(im.coarse);
        retireBuffer(deletions, frame, context, allocator, im.prims);
        im.prims = prims;
        im.primsDirty = false;
    }

    // Instances: world chunks, the coarse BLAS, then the active objects.
    std::vector<VkAccelerationStructureInstanceKHR> instances;
    instances.reserve(im.chunks.size() + 1 + objects.size());
    uint32_t fineBoxes = 0;
    uint32_t chunkBlases = 0;
    for (auto& [key, chunk] : im.chunks) {
        if (chunk.boxes.empty()) continue; // coarse-only chunk: its boxes are in the coarse BLAS
        VkAccelerationStructureInstanceKHR inst = identityInstance();
        inst.instanceCustomIndex = chunk.offset & 0xFFFFFFu; // < 2^24 (asserted when offsets are assigned)
        inst.mask = kHwMaskFine;
        inst.instanceShaderBindingTableRecordOffset = kHwKindWalk;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = chunk.blas.address;
        instances.push_back(inst);
        fineBoxes += static_cast<uint32_t>(chunk.boxes.size());
        ++chunkBlases;
    }
    if (!im.coarse.empty()) {
        VkAccelerationStructureInstanceKHR inst = identityInstance();
        inst.instanceCustomIndex = im.coarseOffset & 0xFFFFFFu;
        inst.mask = kHwMaskCoarse;
        inst.instanceShaderBindingTableRecordOffset = kHwKindCell;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = im.coarseBlas.address;
        instances.push_back(inst);
    }
    for (size_t s = 0; s < objects.size(); ++s) {
        const voxel::ObjectSlot& object = objects[s];
        if (!object.active) continue;
        TV_ASSERT(s < kIndexLimit, "HwScene: object slot %zu exceeds the instance index bits", s);
        // [0, 1]^3 maps onto worldBounds inflated by kHwBoxInflate: scale on the diagonal,
        // translation = the lower corner, in double and stored as float.
        const voxel::Aabb& b = object.worldBounds;
        const double lo[3] = {double(b.min.x) - kHwBoxInflate, double(b.min.y) - kHwBoxInflate,
                              double(b.min.z) - kHwBoxInflate};
        const double hi[3] = {double(b.max.x) + kHwBoxInflate, double(b.max.y) + kHwBoxInflate,
                              double(b.max.z) + kHwBoxInflate};
        VkAccelerationStructureInstanceKHR inst{};
        for (int axis = 0; axis < 3; ++axis) {
            inst.transform.matrix[axis][axis] = static_cast<float>(hi[axis] - lo[axis]);
            inst.transform.matrix[axis][3] = static_cast<float>(lo[axis]);
        }
        inst.instanceCustomIndex = static_cast<uint32_t>(s) & 0xFFFFFFu;
        inst.mask = kHwMaskObject;
        inst.instanceShaderBindingTableRecordOffset = kHwKindObject;
        inst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        inst.accelerationStructureReference = im.unitBlas.address;
        instances.push_back(inst);
    }

    // This slot's TLAS. It is kept across frames: the slot's previous frame has completed when
    // the slot comes round again (the frame loop waits on that frame's fence before beginFrame,
    // and a slot is used once every kFramesInFlight frames), so its structure, scratch and
    // instance buffer may be rebuilt in place. Only growth (more instances than capacity)
    // allocates, with 1.5x headroom; the replaced ones go to the DeletionQueue.
    if (im.slots.size() <= slot) im.slots.resize(slot + 1);
    SlotTlas& tlasSlot = im.slots[slot];
    const uint32_t count = static_cast<uint32_t>(instances.size());
    if (tlasSlot.capacity < std::max<uint32_t>(count, 1)) {
        retireAccel(deletions, frame, context, allocator, tlasSlot.tlas);
        retireBuffer(deletions, frame, context, allocator, tlasSlot.instances);
        retireBuffer(deletions, frame, context, allocator, tlasSlot.scratch);
        tlasSlot.capacity = std::max<uint32_t>({count, 1u, tlasSlot.capacity + tlasSlot.capacity / 2});
        tlasSlot.instances = createUpload(context, allocator,
                                          tlasSlot.capacity * sizeof(VkAccelerationStructureInstanceKHR),
                                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                          "hw tlas instances");
        createSlotTlas(context, allocator, tlasSlot);
    }
    if (count > 0)
        std::memcpy(tlasSlot.instances.mapped(), instances.data(),
                    count * sizeof(VkAccelerationStructureInstanceKHR));

    // Recorded: the BLAS builds, a barrier, the TLAS build, a barrier.
    recordAccelBuildBarrier(cmd);
    recordTlasBuild(cmd, context, tlasSlot, count);
    recordAccelBuildBarrier(cmd);

    uint64_t bytes = bytesOf(im.coarseBlas) + bytesOf(im.coarseAabbs) + bytesOf(im.unitBlas) +
                     bytesOf(im.unitAabbs) + bytesOf(im.prims);
    for (const auto& [key, chunk] : im.chunks) bytes += bytesOf(chunk.blas) + bytesOf(chunk.aabbs);
    for (const SlotTlas& s : im.slots)
        bytes += bytesOf(s.tlas) + bytesOf(s.instances) + bytesOf(s.scratch);

    m_stats.chunkBlases = chunkBlases;
    m_stats.fineBoxes = fineBoxes;
    m_stats.coarseBoxes = static_cast<uint32_t>(im.coarse.size());
    m_stats.instances = count;
    m_stats.blasBuiltLastFrame = built;
    m_stats.bytes = bytes;
}

VkDeviceAddress HwScene::tlas(uint32_t slot) const {
    const Impl& im = *m_impl;
    return slot < im.slots.size() ? im.slots[slot].tlas.address : 0;
}

VkDeviceAddress HwScene::prims() const {
    return m_impl->prims.address;
}

bool HwScene::hasCoarse() const {
    return !m_impl->coarse.empty();
}

bool HwScene::decomposable() const {
    return m_impl->decomposable;
}

} // namespace tv
