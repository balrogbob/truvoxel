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
#include "render/gpu_types.hpp"
#include "voxel/world.hpp"

namespace tv {
namespace {

constexpr uint32_t kIndexLimit = 1u << 24; // custom index / SBT offset bits of a TLAS instance

// Chunks are keyed by (z, y, x) so that iteration (and so the prims layout) is deterministic.
using ChunkKey = std::tuple<int32_t, int32_t, int32_t>;

ChunkKey keyOf(ivec3 min) { return ChunkKey{min.z, min.y, min.x}; }

// One chunk's fine boxes, their AABB input and the BLAS over them.
struct ChunkBlas {
    std::vector<voxel::HwBox> boxes;
    Buffer aabbs;          // VkAabbPositionsKHR[boxes.size()], Upload
    AccelStructure blas;   // empty until the next buildFrame built it
    bool dirty = true;     // the BLAS must be (re)built by the next buildFrame
    uint32_t offset = 0;   // first box in the prims buffer (set when prims are written)
};

struct SlotTlas {
    AccelStructure tlas;
    Buffer instances;      // VkAccelerationStructureInstanceKHR[capacity], Upload
    uint32_t capacity = 0; // instances the buffer holds (at least 1)
};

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

} // namespace

struct HwScene::Impl {
    std::map<ChunkKey, ChunkBlas> chunks;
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
    }
    for (AccelStructure& accel : im.retiredAccels) destroyAccel(m_context, m_allocator, accel);
    for (Buffer& buffer : im.retiredBuffers) destroyBuffer(m_context, m_allocator, buffer);
}

// Sets the boxes of one chunk now: an empty set removes the chunk (its structures are retired at
// the next buildFrame); an unchanged set does nothing; a changed one marks the chunk dirty.
namespace {
void setChunkBoxes(std::map<ChunkKey, ChunkBlas>& chunks, std::vector<AccelStructure>& retiredAccels,
                   std::vector<Buffer>& retiredBuffers, bool& primsDirty, ChunkKey key,
                   std::vector<voxel::HwBox>&& boxes) {
    auto it = chunks.find(key);
    if (boxes.empty()) {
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
        chunk.boxes = std::move(boxes);
        chunk.dirty = true;
        primsDirty = true;
        return;
    }
    if (it->second.boxes == boxes) return;
    it->second.boxes = std::move(boxes);
    it->second.dirty = true;
    primsDirty = true;
}
} // namespace

void HwScene::rebuildAll(voxel::TreeView tree, uint32_t rootLevel) {
    const auto start = std::chrono::steady_clock::now();
    Impl& im = *m_impl;
    std::vector<ivec3> mins;
    collectChunks(tree, rootLevel, mins);

    std::set<ChunkKey> present;
    for (ivec3 min : mins) {
        std::vector<voxel::HwBox> boxes;
        voxel::hwFineBoxes(tree, min, boxes);
        present.insert(keyOf(min));
        setChunkBoxes(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, keyOf(min),
                      std::move(boxes));
    }
    // Chunks that are no longer present (only when a scene is rebuilt over another one).
    std::vector<ChunkKey> gone;
    for (const auto& [key, chunk] : im.chunks)
        if (!present.contains(key)) gone.push_back(key);
    for (ChunkKey key : gone)
        setChunkBoxes(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, key, {});

    std::vector<voxel::HwBox> coarse;
    voxel::hwCoarseBoxes(tree, coarse);
    if (coarse != im.coarse) {
        im.coarse = std::move(coarse);
        im.coarseDirty = true;
        im.primsDirty = true;
    }

    m_stats.cpuBoxMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void HwScene::chunksChanged(voxel::TreeView tree, uint32_t rootLevel, std::span<const ivec3> chunks) {
    (void)rootLevel; // the chunk list says which chunks to look at
    const auto start = std::chrono::steady_clock::now();
    Impl& im = *m_impl;
    for (ivec3 min : chunks) {
        std::vector<voxel::HwBox> boxes;
        voxel::hwFineBoxes(tree, min, boxes);
        setChunkBoxes(im.chunks, im.retiredAccels, im.retiredBuffers, im.primsDirty, keyOf(min),
                      std::move(boxes));
    }
    std::vector<voxel::HwBox> coarse;
    voxel::hwCoarseBoxes(tree, coarse);
    if (coarse != im.coarse) {
        im.coarse = std::move(coarse);
        im.coarseDirty = true;
        im.primsDirty = true;
    }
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
        const uint32_t count = static_cast<uint32_t>(chunk.boxes.size());
        TV_ASSERT(count >= 1, "HwScene: chunk without boxes is in the scene");
        chunk.aabbs = createUpload(context, allocator, count * sizeof(VkAabbPositionsKHR),
                                   VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                   "hw chunk aabbs");
        writeAabbs(chunk.boxes, chunk.aabbs);
        Buffer scratch;
        chunk.blas = buildBlasAabbs(context, allocator, cmd, chunk.aabbs.address, count, scratch,
                                    "hw chunk blas");
        retireBuffer(deletions, frame, context, allocator, scratch);
        chunk.dirty = false;
        ++built;
    }

    // Coarse BLAS.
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

    // Prims: offsets of every world BLAS, then the boxes in the same order.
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

    // This slot's TLAS: the instance buffer grows as needed (the slot's previous frame has
    // completed, its fence was waited on, but its buffers may still be referenced: retire them).
    if (im.slots.size() <= slot) im.slots.resize(slot + 1);
    SlotTlas& tlasSlot = im.slots[slot];
    const uint32_t count = static_cast<uint32_t>(instances.size());
    if (tlasSlot.capacity < std::max<uint32_t>(count, 1)) {
        retireBuffer(deletions, frame, context, allocator, tlasSlot.instances);
        tlasSlot.capacity = std::max<uint32_t>(std::max<uint32_t>(count, 1), 2 * tlasSlot.capacity);
        tlasSlot.instances = createUpload(context, allocator,
                                          tlasSlot.capacity * sizeof(VkAccelerationStructureInstanceKHR),
                                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                          "hw tlas instances");
    }
    if (count > 0)
        std::memcpy(tlasSlot.instances.mapped(), instances.data(),
                    count * sizeof(VkAccelerationStructureInstanceKHR));

    // Recorded: the BLAS builds, a barrier, the TLAS build, a barrier.
    recordAccelBuildBarrier(cmd);
    retireAccel(deletions, frame, context, allocator, tlasSlot.tlas);
    Buffer scratch;
    tlasSlot.tlas = buildTlas(context, allocator, cmd, tlasSlot.instances.address, count, scratch,
                              "hw tlas");
    retireBuffer(deletions, frame, context, allocator, scratch);
    recordAccelBuildBarrier(cmd);

    uint64_t bytes = im.coarseBlas ? im.coarseBlas.buffer.size : 0;
    bytes += im.unitBlas ? im.unitBlas.buffer.size : 0;
    for (const auto& [key, chunk] : im.chunks)
        bytes += chunk.blas ? chunk.blas.buffer.size : 0;
    for (const SlotTlas& s : im.slots)
        bytes += s.tlas ? s.tlas.buffer.size : 0;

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

} // namespace tv
