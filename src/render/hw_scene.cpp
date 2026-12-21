#include "render/hw_scene.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <deque>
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
#include "render/hw_ranges.hpp"
#include "voxel/world.hpp"

namespace tv {
namespace {

constexpr uint32_t kIndexLimit = 1u << 24; // custom index / SBT offset bits of a TLAS instance
constexpr uint32_t kCompactionBudget = 64;  // BLAS compactions recorded per frame
constexpr uint64_t kCompactMinSavingBytes = 4096; // default floor of the saving that justifies a compaction
constexpr uint32_t kMaxTlasUpdates = 64;    // TLAS refits in a row before a full BUILD
constexpr uint64_t kMinPrimsCapacity = 1024; // boxes

// Chunks are keyed by (z, y, x) so that iteration (and so the instance order) is deterministic.
using ChunkKey = std::tuple<int32_t, int32_t, int32_t>;

ChunkKey keyOf(ivec3 min) { return ChunkKey{min.z, min.y, min.x}; }

// A range of the prims buffer, in boxes: `capacity` boxes from `offset` belong to its owner
// (its boxes use the first n <= capacity). capacity 0 = none.
struct PrimRange {
    uint32_t offset = 0;
    uint32_t capacity = 0;
};

// One chunk's boxes: the fine boxes and their BLAS and prims range, and the chunk's coarse boxes
// (cached: they are concatenated into the coarse BLAS input, which is rebuilt only when that
// concatenation changes).
struct ChunkBlas {
    std::vector<voxel::HwBox> boxes;  // fine boxes
    std::vector<voxel::HwBox> coarse; // coarse boxes inside the chunk (hwChunkCoarseBoxes)
    AccelStructure blas;   // empty until the next buildFrame built it; replaced by a compacted one
    uint64_t blasSerial = 0; // identifies the structure a compaction query was written for (0: none)
    bool dirty = true;     // the BLAS must be (re)built by the next buildFrame
    PrimRange range;       // prims of `boxes`; (re)assigned and written when rangeDirty
    bool rangeDirty = true;
};

// A chunk BLAS build of this frame whose compacted size was queried, or such a result waiting for its
// compaction. (The coarse BLAS is never compacted: see HwScene's header.)
struct CompactionTarget {
    ChunkKey key{};
    uint64_t serial = 0;
};
struct CompactionReady {
    CompactionTarget target;
    VkDeviceSize size = 0;
};

// One frame slot: its TLAS, the BLAS build scratch it keeps, and the compaction queries written by
// its last frame.
struct SlotState {
    Tlas tlas;
    AccelScratch scratch;
    CompactionPool pool;
    std::vector<CompactionTarget> pending; // query i of `pool` belongs to pending[i]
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

void writeAabbs(const std::vector<voxel::HwBox>& boxes, VkAabbPositionsKHR* out) {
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

// Memory barrier recorded around the prims copies (synchronization2).
void recordMemoryBarrier(VkCommandBuffer cmd, VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                         VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

} // namespace

struct HwScene::Impl {
    bool decomposable = false; // the tree last given has rootLevel >= 2 (fine boxes exist)
    std::map<ChunkKey, ChunkBlas> chunks;
    // The coarse BLAS input: every chunk's coarse boxes (key order), then the top coarse boxes
    // (hwTopCoarseBoxes). Rebuilt by refreshCoarse; the BLAS and its prims range are rebuilt /
    // rewritten only when it changed.
    std::vector<voxel::HwBox> coarse;
    AccelStructure coarseBlas;
    PrimRange coarseRange;
    bool coarseDirty = false;

    AccelStructure unitBlas;   // one AABB [0, 1]^3, shared by the object instances

    // Prims: one GpuOnly buffer of GpuHwPrim, ranges handed out by `ranges` (units: boxes).
    Buffer prims;
    RangeAllocator ranges;

    std::vector<SlotState> slots;
    std::vector<VkAccelerationStructureInstanceKHR> instances; // buildFrame's list, kept for its capacity
    std::deque<CompactionReady> compactionReady; // sizes read, waiting for the per-frame budget
    uint64_t serialCounter = 0;
    // Bumped by every buildFrame that built or compacted a BLAS: a slot's TLAS is skipped only when its
    // last record saw the current epoch (gpu/accel.hpp, TlasMode::Skipped).
    uint64_t blasEpoch = 1;
    bool compactMinGiven = false; // setCompactMinKiB called: the threshold is compactMinBytes
    uint64_t compactMinBytes = 0;

    // Replaced by rebuildAll / chunksChanged (which have no frame number): the next buildFrame
    // hands them to the DeletionQueue / the range allocator.
    std::vector<AccelStructure> retiredAccels;
    std::vector<PrimRange> retiredRanges;
};

namespace {

// Sets one chunk's boxes now. A chunk with neither fine nor coarse boxes is removed (its
// structures are retired by the next buildFrame). Otherwise a changed fine set marks the
// chunk's BLAS dirty and its prims range stale (a chunk with no fine boxes has no BLAS and no
// range: a truncated L3/L4 chunk is coarse boxes only), and the coarse boxes are cached
// (refreshCoarse concatenates them).
void setChunk(HwScene::Impl& im, ChunkKey key, std::vector<voxel::HwBox>&& fine,
              std::vector<voxel::HwBox>&& coarse) {
    auto it = im.chunks.find(key);
    if (fine.empty() && coarse.empty()) {
        if (it == im.chunks.end()) return;
        // The structures may still be read by frames in flight: retired by buildFrame.
        if (it->second.blas) im.retiredAccels.push_back(it->second.blas);
        if (it->second.range.capacity > 0) im.retiredRanges.push_back(it->second.range);
        im.chunks.erase(it);
        return;
    }
    if (it == im.chunks.end()) {
        ChunkBlas& chunk = im.chunks[key];
        chunk.boxes = std::move(fine);
        chunk.coarse = std::move(coarse);
        chunk.dirty = !chunk.boxes.empty();
        chunk.rangeDirty = chunk.dirty;
        return;
    }
    ChunkBlas& chunk = it->second;
    if (chunk.boxes != fine) {
        if (fine.empty()) {
            // Went coarse-only: the fine BLAS and range go (frames in flight may still read them).
            if (chunk.blas) im.retiredAccels.push_back(chunk.blas);
            if (chunk.range.capacity > 0) im.retiredRanges.push_back(chunk.range);
            chunk.blas = AccelStructure{};
            chunk.range = PrimRange{};
        }
        chunk.boxes = std::move(fine);
        chunk.dirty = !chunk.boxes.empty();
        chunk.rangeDirty = chunk.dirty;
    }
    chunk.coarse = std::move(coarse);
}

// Recomputes the coarse BLAS input from the chunks' cached coarse boxes and, for a decomposable
// tree, the top coarse boxes (recomputed from the tree now). The coarse BLAS and its prims range
// are marked stale only when the input differs from the last one.
void refreshCoarse(HwScene::Impl& im, voxel::TreeView tree) {
    std::vector<voxel::HwBox> next;
    for (const auto& entry : im.chunks)
        next.insert(next.end(), entry.second.coarse.begin(), entry.second.coarse.end());
    if (im.decomposable) {
        std::vector<voxel::HwBox> top;
        voxel::hwTopCoarseBoxes(tree, top);
        next.insert(next.end(), top.begin(), top.end());
    }
    if (next != im.coarse) {
        im.coarse = std::move(next);
        im.coarseDirty = true;
    }
}

// A range of `boxes` boxes that is kept as is when the boxes change: it fits and wastes at
// most 2x + 64.
bool rangeFits(const PrimRange& range, size_t boxes) {
    return range.capacity >= boxes && range.capacity <= 2 * boxes + 64;
}

uint32_t wantedCapacity(size_t boxes) { return static_cast<uint32_t>(boxes + boxes / 8 + 4); }

} // namespace

HwScene::HwScene(const Context& context, DeviceAllocator& allocator)
    : m_context(context), m_allocator(allocator), m_impl(std::make_unique<Impl>()) {
    TV_ASSERT(context.rayTracingEnabled(), "HwScene requires ray tracing to be enabled");
}

HwScene::~HwScene() {
    // Everything now: the caller has waited for the device.
    Impl& im = *m_impl;
    for (auto& [key, chunk] : im.chunks) destroyAccel(m_context, m_allocator, chunk.blas);
    destroyAccel(m_context, m_allocator, im.coarseBlas);
    destroyAccel(m_context, m_allocator, im.unitBlas);
    destroyBuffer(m_context, m_allocator, im.prims);
    for (SlotState& slot : im.slots) {
        destroyTlas(m_context, m_allocator, slot.tlas);
        destroyBuffer(m_context, m_allocator, slot.scratch.buffer);
        destroyCompactionPool(m_context, slot.pool);
    }
    for (AccelStructure& accel : im.retiredAccels) destroyAccel(m_context, m_allocator, accel);
}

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
        setChunk(im, keyOf(min), std::move(fine), std::move(coarse));
    }
    // Chunks that are no longer present (only when a scene is rebuilt over another one, or the
    // tree cannot be decomposed: then there are none at all).
    std::vector<ChunkKey> gone;
    for (const auto& [key, chunk] : im.chunks)
        if (!present.contains(key)) gone.push_back(key);
    for (ChunkKey key : gone) setChunk(im, key, {}, {});

    refreshCoarse(im, tree);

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
        setChunk(im, keyOf(min), std::move(fine), std::move(coarse));
    }
    refreshCoarse(im, tree);
    m_stats.cpuBoxMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

void HwScene::buildFrame(VkCommandBuffer cmd, uint32_t slot, std::span<const voxel::ObjectSlot> objects,
                         DeletionQueue& deletions, uint64_t frame) {
    Impl& im = *m_impl;
    const Context& context = m_context;
    DeviceAllocator& allocator = m_allocator;
    uint32_t built = 0;
    uint64_t stagingBytes = 0;

    // Structures replaced since the last frame: released when this frame has completed. Their
    // prims ranges return to the allocator (a later write into one is ordered after every
    // earlier frame's reads by the barrier below).
    for (AccelStructure& accel : im.retiredAccels) retireAccel(deletions, frame, context, allocator, accel);
    im.retiredAccels.clear();
    for (const PrimRange& range : im.retiredRanges) im.ranges.free(range.offset, range.capacity);
    im.retiredRanges.clear();

    if (im.slots.size() <= slot) im.slots.resize(slot + 1);
    SlotState& slotState = im.slots[slot];

    // Compaction sizes written by this slot's previous frame (completed: the frame loop waited on
    // its fence before this slot came round again). Unavailable results are dropped: that BLAS
    // just stays uncompacted.
    if (!slotState.pending.empty()) {
        std::vector<VkDeviceSize> sizes;
        readCompactionSizes(context, slotState.pool, static_cast<uint32_t>(slotState.pending.size()), sizes);
        for (size_t i = 0; i < sizes.size(); ++i)
            if (sizes[i] > 0) im.compactionReady.push_back(CompactionReady{slotState.pending[i], sizes[i]});
        slotState.pending.clear();
    }

    // ---- Prims ranges: reuse a chunk's range when the new boxes fit, else a new one. ----
    struct PrimWrite {
        const std::vector<voxel::HwBox>* boxes;
        PrimRange* range;
        uint64_t stagingOffset; // bytes
    };
    std::vector<PrimWrite> primWrites;
    {
        std::vector<std::pair<const std::vector<voxel::HwBox>*, PrimRange*>> stale;
        for (auto& [key, chunk] : im.chunks) {
            if (!chunk.rangeDirty) continue;
            chunk.rangeDirty = false;
            stale.emplace_back(&chunk.boxes, &chunk.range);
        }
        if (im.coarseDirty) stale.emplace_back(&im.coarse, &im.coarseRange);

        std::vector<std::pair<const std::vector<voxel::HwBox>*, PrimRange*>> needAlloc;
        for (auto& [boxes, range] : stale) {
            if (boxes->empty()) { // nothing to hold: release the range
                if (range->capacity > 0) im.ranges.free(range->offset, range->capacity);
                *range = PrimRange{};
                continue;
            }
            if (!rangeFits(*range, boxes->size())) {
                if (range->capacity > 0) im.ranges.free(range->offset, range->capacity);
                *range = PrimRange{};
                needAlloc.emplace_back(boxes, range);
            } else {
                primWrites.push_back(PrimWrite{boxes, range, 0});
            }
        }

        const auto assign = [&](const std::vector<voxel::HwBox>* boxes, PrimRange* range) {
            const uint32_t capacity = wantedCapacity(boxes->size());
            const uint64_t offset = im.ranges.allocate(capacity);
            if (offset == RangeAllocator::kInvalid) return false;
            TV_ASSERT(offset + boxes->size() < kIndexLimit,
                      "HwScene: more than 2^24 boxes (instance custom index)");
            *range = PrimRange{static_cast<uint32_t>(offset), capacity};
            primWrites.push_back(PrimWrite{boxes, range, 0});
            return true;
        };
        std::vector<std::pair<const std::vector<voxel::HwBox>*, PrimRange*>> failed;
        uint64_t failedUnits = 0;
        for (auto& [boxes, range] : needAlloc) {
            if (!assign(boxes, range)) {
                failed.emplace_back(boxes, range);
                failedUnits += wantedCapacity(boxes->size());
            }
        }
        // Not enough room (or no buffer yet): one grow for everything that failed, 1.5x or more.
        // The tail block then holds all of it.
        if (!failed.empty() || !im.prims) {
            const uint64_t oldCapacity = im.ranges.capacity();
            uint64_t newCapacity = std::max<uint64_t>({kMinPrimsCapacity, oldCapacity + oldCapacity / 2,
                                                       oldCapacity + failedUnits});
            newCapacity = (newCapacity + 255) / 256 * 256;
            im.ranges.grow(newCapacity);
            BufferDesc desc;
            desc.size = newCapacity * sizeof(GpuHwPrim);
            desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
            desc.memory = MemoryUsage::GpuOnly;
            desc.name = "hw prims";
            Buffer grown = createBuffer(context, allocator, desc);
            if (im.prims) {
                // Everything written so far moves GPU-side (offsets stay valid).
                recordMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferCopy copy{0, 0, im.prims.size};
                vkCmdCopyBuffer(cmd, im.prims.handle, grown.handle, 1, &copy);
                recordMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                    VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                    VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
                retireBuffer(deletions, frame, context, allocator, im.prims);
            }
            im.prims = grown;
            for (auto& [boxes, range] : failed) {
                const bool ok = assign(boxes, range);
                TV_ASSERT(ok, "HwScene: prims allocation failed after growing");
            }
        }
    }

    // Stage and copy the changed ranges (only their boxes, not their spare capacity).
    if (!primWrites.empty()) {
        uint64_t total = 0;
        for (PrimWrite& w : primWrites) {
            w.stagingOffset = total * sizeof(GpuHwPrim);
            total += w.boxes->size();
        }
        Buffer staging = createUpload(context, allocator, total * sizeof(GpuHwPrim),
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT, "hw prims staging");
        auto* mapped = static_cast<uint8_t*>(staging.mapped());
        std::vector<VkBufferCopy> regions;
        regions.reserve(primWrites.size());
        for (const PrimWrite& w : primWrites) {
            auto* out = reinterpret_cast<uint32_t*>(mapped + w.stagingOffset);
            for (const voxel::HwBox& box : *w.boxes) {
                box.pack(out);
                out += 2;
            }
            regions.push_back(VkBufferCopy{w.stagingOffset,
                                           static_cast<VkDeviceSize>(w.range->offset) * sizeof(GpuHwPrim),
                                           w.boxes->size() * sizeof(GpuHwPrim)});
        }
        // WAR: earlier frames may still be reading these ranges (the queue orders this barrier
        // after their compute passes); then the copies; then the shaders of this frame read them.
        recordMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        vkCmdCopyBuffer(cmd, staging.handle, im.prims.handle, static_cast<uint32_t>(regions.size()),
                        regions.data());
        recordMemoryBarrier(cmd, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT);
        stagingBytes += staging.size;
        retireBuffer(deletions, frame, context, allocator, staging);
    }

    // ---- BLAS builds: one transient AABB staging buffer for all of this frame's inputs, built in
    // batches that share the slot's kept scratch (gpu/accel.hpp buildBlasBatch). ----
    struct BlasBuild {
        const std::vector<voxel::HwBox>* boxes; // null: the unit AABB
        AccelStructure* blas;
        uint64_t* serial;                       // non-null: built compactable, queried (chunk BLASes)
        CompactionTarget target;
        const char* name;
        uint64_t aabbOffset; // bytes
    };
    std::vector<BlasBuild> builds;
    uint64_t aabbBoxes = 0;
    if (!im.unitBlas) builds.push_back(BlasBuild{nullptr, &im.unitBlas, nullptr, {}, "hw unit blas", 0});
    for (auto& [key, chunk] : im.chunks) {
        if (!chunk.dirty) continue;
        retireAccel(deletions, frame, context, allocator, chunk.blas);
        chunk.blasSerial = 0;
        chunk.dirty = false;
        if (chunk.boxes.empty()) continue; // coarse-only chunk (truncated): no fine BLAS
        builds.push_back(BlasBuild{&chunk.boxes, &chunk.blas, &chunk.blasSerial,
                                   CompactionTarget{key, 0}, "hw chunk blas", 0});
    }
    if (im.coarseDirty) {
        // Not compactable: it is rebuilt whenever any chunk's coarse boxes change (often while
        // streaming), so a compaction would be thrown away; it is never compacted (see the header).
        retireAccel(deletions, frame, context, allocator, im.coarseBlas);
        if (!im.coarse.empty())
            builds.push_back(BlasBuild{&im.coarse, &im.coarseBlas, nullptr, {}, "hw coarse blas", 0});
        im.coarseDirty = false;
    }
    uint32_t compactable = 0;
    for (BlasBuild& b : builds) {
        b.aabbOffset = aabbBoxes * sizeof(VkAabbPositionsKHR);
        aabbBoxes += b.boxes ? b.boxes->size() : 1;
        if (b.serial) ++compactable;
    }

    // Compaction queries: this frame's builds, read back by the slot's next frame.
    ensureCompactionPool(context, slotState.pool, compactable, deletions, frame);
    recordCompactionReset(cmd, slotState.pool, compactable);

    if (builds.empty()) idleAccelScratch(slotState.scratch, deletions, frame, context, allocator);
    if (!builds.empty()) {
        Buffer aabbStaging = createUpload(context, allocator, aabbBoxes * sizeof(VkAabbPositionsKHR),
                                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                          "hw aabb staging");
        auto* mapped = static_cast<uint8_t*>(aabbStaging.mapped());
        std::vector<BlasBuildInput> inputs;
        std::vector<AccelStructure> outputs(builds.size());
        inputs.reserve(builds.size());
        for (BlasBuild& b : builds) {
            auto* out = reinterpret_cast<VkAabbPositionsKHR*>(mapped + b.aabbOffset);
            if (b.boxes) {
                writeAabbs(*b.boxes, out);
            } else {
                *out = VkAabbPositionsKHR{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
            }
            const uint32_t count = b.boxes ? static_cast<uint32_t>(b.boxes->size()) : 1u;
            inputs.push_back(BlasBuildInput{aabbStaging.address + b.aabbOffset, count, b.name, b.serial != nullptr});
        }
        buildBlasBatch(context, allocator, cmd, inputs, outputs, slotState.scratch, deletions, frame);
        for (size_t i = 0; i < builds.size(); ++i) {
            BlasBuild& b = builds[i];
            *b.blas = outputs[i];
            if (b.serial) {
                *b.serial = ++im.serialCounter;
                b.target.serial = *b.serial;
            }
            ++built;
        }
        stagingBytes += aabbStaging.size;
        retireBuffer(deletions, frame, context, allocator, aabbStaging);
    }

    // The builds are done before anything reads them: the compacted-size queries and the
    // compaction copies (and the TLAS build below).
    recordAccelBuildBarrier(cmd);
    for (const BlasBuild& b : builds) {
        if (!b.serial) continue;
        recordCompactionQuery(cmd, slotState.pool, static_cast<uint32_t>(slotState.pending.size()), b.blas->handle);
        slotState.pending.push_back(b.target);
    }

    // Compactions whose sizes arrived (this slot's and the other slots' earlier frames), within
    // the budget. A target rebuilt or removed since the query (serial mismatch) is dropped. A BLAS
    // whose saving is below the threshold (the larger of 10 % of its size and 4 KiB, or
    // setCompactMinKiB) stays as it is: copying it costs an allocation, a copy, a new address and a
    // TLAS rebuild for next to nothing. The compacted structure replaces the original, which goes to
    // the DeletionQueue.
    uint32_t budget = kCompactionBudget;
    uint32_t compactedNow = 0;
    while (!im.compactionReady.empty() && budget > 0) {
        const CompactionReady ready = im.compactionReady.front();
        im.compactionReady.pop_front();
        auto it = im.chunks.find(ready.target.key);
        if (it == im.chunks.end()) continue;
        AccelStructure* blas = &it->second.blas;
        uint64_t* serial = &it->second.blasSerial;
        if (!*blas || *serial != ready.target.serial) continue; // rebuilt or removed since the query
        *serial = 0; // decided now, whichever way
        if (ready.size > blas->buffer.size) continue; // cannot happen on a conforming driver
        const uint64_t saving = blas->buffer.size - ready.size;
        const uint64_t minSaving = im.compactMinGiven
                                       ? im.compactMinBytes
                                       : std::max<uint64_t>(blas->buffer.size / 10, kCompactMinSavingBytes);
        if (saving < minSaving) continue;
        AccelStructure compacted = createCompactedBlas(context, allocator, ready.size, "hw blas compacted");
        recordCompactCopy(cmd, *blas, compacted);
        m_stats.compactionBytesSaved += saving;
        ++m_stats.blasCompactedTotal;
        retireAccel(deletions, frame, context, allocator, *blas);
        *blas = compacted;
        ++compactedNow;
        --budget;
    }
    if (built > 0 || compactedNow > 0) ++im.blasEpoch;

    // Instances: world chunks, the coarse BLAS, then the active objects.
    std::vector<VkAccelerationStructureInstanceKHR>& instances = im.instances;
    instances.clear();
    instances.reserve(im.chunks.size() + 1 + objects.size());
    uint32_t fineBoxes = 0;
    uint32_t chunkBlases = 0;
    for (auto& [key, chunk] : im.chunks) {
        if (chunk.boxes.empty()) continue; // coarse-only chunk: its boxes are in the coarse BLAS
        VkAccelerationStructureInstanceKHR inst = identityInstance();
        inst.instanceCustomIndex = chunk.range.offset & 0xFFFFFFu; // < 2^24 (asserted when assigned)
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
        inst.instanceCustomIndex = im.coarseRange.offset & 0xFFFFFFu;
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

    // The compaction copies are visible to the TLAS build; then this slot's TLAS (an UPDATE
    // when the instance list is the one it was built from, see gpu/accel.hpp), then the
    // build is visible to the passes that trace. The slot's previous frame has completed when the
    // slot comes round again (the frame loop waits on that frame's fence before beginFrame, and a
    // slot is used once every kFramesInFlight frames).
    recordAccelBuildBarrier(cmd);
    const TlasMode mode = recordTlas(context, allocator, cmd, slotState.tlas, instances, deletions, frame,
                                     im.blasEpoch, kMaxTlasUpdates, "hw tlas");
    if (mode != TlasMode::Skipped) recordAccelBuildBarrier(cmd);

    // Memory split: device-local = structures, scratch and prims; host-visible = the slots'
    // instance buffers (staging is transient and reported separately).
    uint64_t deviceBytes = bytesOf(im.coarseBlas) + bytesOf(im.unitBlas) + bytesOf(im.prims);
    uint64_t hostBytes = 0;
    for (const auto& [key, chunk] : im.chunks) deviceBytes += bytesOf(chunk.blas);
    for (const SlotState& s : im.slots) {
        deviceBytes += bytesOf(s.tlas.accel) + bytesOf(s.tlas.scratch) + bytesOf(s.scratch.buffer);
        hostBytes += bytesOf(s.tlas.instances);
    }

    const uint32_t count = static_cast<uint32_t>(instances.size());
    m_stats.chunkBlases = chunkBlases;
    m_stats.fineBoxes = fineBoxes;
    m_stats.coarseBoxes = static_cast<uint32_t>(im.coarse.size());
    m_stats.instances = count;
    m_stats.blasBuiltLastFrame = built;
    m_stats.blasBuiltTotal += built;
    m_stats.tlasUpdatesLastFrame = mode == TlasMode::Update ? 1u : 0u;
    m_stats.tlasUpdatesTotal += m_stats.tlasUpdatesLastFrame;
    m_stats.tlasStaticLastFrame = mode == TlasMode::Skipped ? 1u : 0u;
    m_stats.tlasStaticFramesTotal += m_stats.tlasStaticLastFrame;
    m_stats.tlasBuildsTotal += (mode == TlasMode::Build || mode == TlasMode::BuildPeriodic) ? 1u : 0u;
    m_stats.tlasPeriodicRebuildsTotal += mode == TlasMode::BuildPeriodic ? 1u : 0u;
    m_stats.deviceLocalBytes = deviceBytes;
    m_stats.hostVisibleBytes = hostBytes;
    m_stats.stagingBytes = stagingBytes;
    m_stats.bytes = deviceBytes + hostBytes;
    m_stats.primsCapacityBoxes = im.ranges.capacity();
    m_stats.primsUsedBoxes = im.ranges.usedUnits();
}

void HwScene::setCompactMinKiB(uint32_t kib) {
    m_impl->compactMinGiven = true;
    m_impl->compactMinBytes = static_cast<uint64_t>(kib) * 1024u;
}

VkDeviceAddress HwScene::tlas(uint32_t slot) const {
    const Impl& im = *m_impl;
    return slot < im.slots.size() ? im.slots[slot].tlas.accel.address : 0;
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
