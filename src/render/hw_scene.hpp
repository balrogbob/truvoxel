#pragma once
// Hardware ray tracing scene (M11, docs/PLAN.md §3.1): the acceleration structures the "hw"
// shader variants trace with ray queries (shaders/common/hw_traverse.glsl). Owned by the
// VoxelRenderer; exists only when the Context has ray tracing enabled.
//
// Contents (voxel/hw_boxes.hpp has the box rules):
//   One BLAS per chunk with fine boxes: its fine boxes (hwFineBoxes), AABB = the box inflated by
//     kHwBoxInflate on every side (the HW box test only culls; the shader computes exact hits).
//     A truncated chunk (L3/L4) has coarse boxes only: no fine BLAS, no instance for it.
//   One coarse BLAS over the coarse input: every chunk's coarse boxes (hwChunkCoarseBoxes, in
//     chunk order), then the top coarse boxes (hwTopCoarseBoxes), each inflated the same way.
//     None when there are no coarse boxes.
//   One unit BLAS: a single AABB [0, 1]^3, shared by the object instances.
//   AABB inputs are transient: every buildFrame stages the AABBs of all the BLASes it builds (chunk,
//     coarse, unit) in one Upload buffer, which goes to the DeletionQueue at that frame (a BLAS
//     does not need its input after the build). Nothing keeps an AABB buffer per chunk.
//   Prims: one GpuOnly buffer (STORAGE | TRANSFER_DST | TRANSFER_SRC | device address) of GpuHwPrim
//     (uvec2, HwBox::pack). Each chunk with fine boxes owns a range of it, and the coarse input
//     owns one, from a best-fit range allocator (render/hw_ranges.hpp, units of boxes): the boxes of
//     a BLAS come in the same order as its AABBs (primitive index p of a BLAS whose range starts at
//     offset o is prims[o + p]). A range has spare capacity (n + n/8 + 4 boxes); when a chunk's boxes
//     change the range is reused if the new count fits it (and it is at most 2x + 64 boxes large),
//     else it is freed and a new one allocated. A removed chunk's range (and one that goes
//     coarse-only or empty) returns to the allocator at the next buildFrame. A change writes only
//     the changed ranges: their boxes are staged in an Upload buffer (retired through the
//     DeletionQueue at that frame) and copied by vkCmdCopyBuffer in buildFrame, between a barrier
//     {COMPUTE_SHADER read, TRANSFER write} -> TRANSFER write (earlier frames may still read a
//     reused range; the queue orders the copy after their passes) and a barrier TRANSFER write ->
//     COMPUTE_SHADER read, so every pass recorded after buildFrame sees them. When no free block
//     fits, the buffer grows once per frame to max(1.5x, +the failed requests, 1024 boxes) rounded to
//     256 boxes: the old contents are copied GPU-side to the new buffer (offsets stay valid, so no
//     chunk's instance changes) and the old buffer goes to the DeletionQueue at that frame. The
//     buffer is never compacted or shrunk (best fit and the 1.5x growth keep it within about 1.5x of
//     the live ranges on average over a random churn, tests/hw_ranges_test.cpp); its ranges do not leak (stats().primsUsedBoxes is the
//     sum of the live ranges' capacities). prims() is its address, a valid buffer once buildFrame
//     has run (at least 1024 boxes).
//   BLAS build scratch: one GpuOnly buffer per frame slot (gpu/accel.hpp AccelScratch), kept and grown
//     as needed (1.25x headroom, the old one through the DeletionQueue), counted in stats().bytes. A
//     frame's builds go into one vkCmdBuildAccelerationStructuresKHR call with disjoint aligned
//     sub-ranges of it; a burst whose scratch would pass 8 MiB is split into several calls with a
//     barrier between them, so the scratch is sized by the largest call, not by the burst. It does not stay:
//     a slot releases it (DeletionQueue) after 120 of its buildFrame calls in a row with no BLAS build, and
//     replaces it by one that fits when a frame's need has stayed under a quarter of its size for 120 calls
//     (kAccelScratchTrimFrames; the count is per slot, so about 240 frames with two slots). (There is no
//     per-frame cap on BLAS builds: the compute walk fallback for not-yet-built chunks does not exist for
//     the hardware backend; docs/PLAN.md deferred list.)
//   TLAS (one per frame slot, a gpu/accel.hpp Tlas built with ALLOW_UPDATE): the slot keeps its TLAS
//     storage, build/update scratch and instance buffer (Upload), sized by an instance capacity;
//     they are reallocated (old ones through the DeletionQueue) only when the instance count exceeds
//     it. Instances:
//       Each chunk BLAS: identity transform, mask kHwMaskFine, instanceCustomIndex = its prims
//         range offset, instanceShaderBindingTableRecordOffset = kHwKindWalk;
//       the coarse BLAS: identity, mask kHwMaskCoarse, custom index = its range offset, SBT offset
//         kHwKindCell;
//       each active object slot s (objects[s].active): the unit BLAS with the transform mapping
//         [0, 1]^3 onto objects[s].worldBounds inflated by kHwBoxInflate (scale + translation,
//         computed in double, stored as float), mask kHwMaskObject, custom index s, SBT offset
//         kHwKindObject.
//       Instance flags: TRIANGLE_FACING_CULL_DISABLE (irrelevant for AABBs; no FORCE_OPAQUE).
//     Refit: a slot records an UPDATE (src = dst = its TLAS) instead of a BUILD when the instance
//     list has the same signature (count and, in order, BLAS address, custom index, mask, SBT
//     offset, flags) as the list it was last built or updated from; transforms (moving objects)
//     are not in the signature. Every 64th consecutive update is a BUILD instead, and a changed
//     signature (a chunk BLAS rebuilt (usually at a new address) or compacted, a chunk added or
//     removed, an object slot activated or deactivated) is a BUILD. A rebuilt BLAS that happens to get
//     an old BLAS's address (ABA) compares equal and is refitted: that is correct, an UPDATE rereads the
//     BLASes' bounds from their addresses.
//     Static scene: a slot records nothing for its TLAS (TlasMode::Skipped, stats().tlasStaticFramesTotal)
//     when its instance list is byte-identical (transforms included) to the one it was last built or
//     updated from and no BLAS was built or compacted since (a scene-wide epoch: a rebuild in another
//     slot's frame counts too, since this slot's TLAS bounds would be stale even at an equal address).
// Offsets and slots must be < 2^24 (custom index bits); more is fatal.
// A tree with rootLevel < 2 cannot be decomposed (no level-2 node, so no fine boxes):
// decomposable() is false and the renderer uses the compute backend.
//
// Compaction: chunk BLASes are built with ALLOW_COMPACTION and their compacted size is
// written to a per-slot query pool (VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR) after
// the build. The slot's next buildFrame (its previous frame has completed, the same guarantee
// the slot's TLAS storage relies on) reads the sizes; the target BLAS is compacted in that
// buildFrame (vkCmdCopyAccelerationStructureKHR, MODE_COMPACT into a new structure of that
// size, before the TLAS build) at most 64 per frame, the rest in the following frames, in the order
// their sizes arrived. The original goes to the DeletionQueue at that frame. A result whose BLAS
// was rebuilt or removed since is dropped (serial mismatch: the query was written for a structure that
// no longer exists, so its size must not be applied to the replacement; the replacement has its own query
// from its own build). A BLAS is compacted only when the saving is at least max(10 % of its size, 4 KiB):
// below that the allocation, copy, new address and TLAS rebuilds cost more than they return; it stays
// as built and is not asked again. setCompactMinKiB replaces that threshold (0: compact whenever the
// compacted size is not larger, so lavapipe, which reports the original size, still exercises the path:
// tests use --hw-compact-min 0). The compacted BLAS has a new address, so the slots' TLASes rebuild once
// (BUILD).
// The coarse BLAS is never compacted: it is rebuilt whenever any chunk's coarse boxes change (often while
// streaming) and is built without ALLOW_COMPACTION; a compaction would be discarded by the next change.
// Aborted frames: every command buffer buildFrame records into is ended and submitted (app.cpp: the
// frame loop's only exits between acquiring the image and vkQueueSubmit2 are fatal errors; a swapchain
// recreation happens before the fence reset and recording), so a slot's `pending` queries are always
// written and its pool reset before they are read. A caller that can record without submitting must
// not call buildFrame for it, or compaction results of that slot would be read from unreset queries.
//
// Updates:
//   rebuildAll(tree): the scene was uploaded whole (GpuVoxelScene::upload): every chunk's
//     fine and coarse boxes and the top coarse boxes are recomputed on the CPU now; the BLAS
//     builds and prims writes are recorded by the next buildFrame.
//   chunksChanged(tree, chunks): after World::commit (CommitResult::chunksChanged, non-empty):
//     those chunks' fine and coarse boxes and the top coarse boxes are recomputed now; a chunk
//     that became empty loses its BLAS; the builds and prims writes are recorded by the next
//     buildFrame.
//   buildFrame(cmd, slot, objects, deletions, frame): records, into the frame's command buffer
//     before any pass that traces, in this order: the prims copies (grow copy, changed ranges) and
//     their barriers; the compaction query reset for the slot's pool; the pending BLAS builds;
//     recordAccelBuildBarrier; the compacted-size queries of those builds and the compaction
//     copies; recordAccelBuildBarrier; the slot's TLAS build or update; recordAccelBuildBarrier.
//     `frame` is the frame number of this frame: replaced structures and buffers (old BLASes,
//     originals of compacted BLASes, staging buffers, a grown prims buffer, a grown slot's TLAS,
//     scratch and instance buffers, a replaced query pool) go to the DeletionQueue at `frame` (the
//     last frame that may read them).
//   All BLAS work is done in the frame it is requested (no per-frame budget yet: PLAN.md
//   deferred list); only compaction is budgeted. CPU box generation runs on the calling thread.
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

#include "core/math.hpp"
#include "gpu/accel.hpp"
#include "gpu/resources.hpp"
#include "voxel/hw_boxes.hpp"
#include "voxel/object.hpp"
#include "voxel/tree_view.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class DeletionQueue;

inline constexpr uint32_t kHwMaskFine = 0x01u;
inline constexpr uint32_t kHwMaskCoarse = 0x02u;
inline constexpr uint32_t kHwMaskObject = 0x04u;
inline constexpr uint32_t kHwKindWalk = 0u;   // == voxel::kHwBoxWalk
inline constexpr uint32_t kHwKindCell = 1u;   // == voxel::kHwBoxCell
inline constexpr uint32_t kHwKindObject = 2u;
inline constexpr float kHwBoxInflate = 0.125f; // voxels

struct HwSceneStats {
    uint32_t chunkBlases = 0;      // chunk BLASes alive
    uint32_t fineBoxes = 0;        // over all chunks
    uint32_t coarseBoxes = 0;
    uint32_t instances = 0;        // in the last TLAS
    uint32_t blasBuiltLastFrame = 0;
    uint32_t tlasStaticLastFrame = 0;   // 1 when the last buildFrame recorded no TLAS work (static scene)
    uint64_t tlasStaticFramesTotal = 0; // buildFrame calls whose slot TLAS was skipped (nothing changed)
    double cpuBoxMs = 0.0;         // CPU box generation time of the last rebuildAll/chunksChanged
    // Memory the scene holds after the last buildFrame (the capacity kept per slot counts, not just
    // the live instances):
    //   deviceLocalBytes: BLAS and TLAS storage, TLAS scratch, the slots' kept BLAS build scratch, the
    //   prims buffer (GpuOnly).
    //   hostVisibleBytes: the slots' TLAS instance buffers (Upload), persistent.
    //   bytes = both. stagingBytes: the transient Upload buffers (AABB inputs, prims writes) of the
    //   last buildFrame, alive until the DeletionQueue releases them; not in bytes.
    uint64_t bytes = 0;
    uint64_t deviceLocalBytes = 0;
    uint64_t hostVisibleBytes = 0;
    uint64_t stagingBytes = 0;
    uint64_t primsCapacityBoxes = 0; // prims buffer size in boxes
    uint64_t primsUsedBoxes = 0;     // boxes held by live ranges (capacity of each range)
    // Refit and compaction.
    uint32_t tlasUpdatesLastFrame = 0;  // 1 when the last buildFrame recorded an UPDATE, else 0
    uint64_t tlasUpdatesTotal = 0;      // TLAS UPDATEs recorded over all buildFrame calls
    uint64_t tlasBuildsTotal = 0;       // TLAS BUILDs recorded (including the periodic ones)
    uint64_t tlasPeriodicRebuildsTotal = 0; // BUILDs forced by the 64-update limit alone
    uint64_t blasBuiltTotal = 0;
    uint64_t blasCompactedTotal = 0;    // BLASes replaced by a compacted copy
    uint64_t compactionBytesSaved = 0;  // sum of (original - compacted) storage sizes
};

class HwScene {
public:
    HwScene(const Context& context, DeviceAllocator& allocator); // requires rayTracingEnabled()
    ~HwScene(); // destroys everything now (caller has waited for the device)
    HwScene(const HwScene&) = delete;
    HwScene& operator=(const HwScene&) = delete;

    void rebuildAll(voxel::TreeView tree, uint32_t rootLevel);
    void chunksChanged(voxel::TreeView tree, uint32_t rootLevel, std::span<const ivec3> chunks);
    // Minimum saving (KiB) for a compaction, replacing the default max(10 %, 4 KiB); 0 = compact whenever
    // the compacted size is not larger (tests). See "Compaction" above.
    void setCompactMinKiB(uint32_t kib);
    void buildFrame(VkCommandBuffer cmd, uint32_t slot, std::span<const voxel::ObjectSlot> objects,
                    DeletionQueue& deletions, uint64_t frame);

    // Valid after buildFrame for that slot (0 before).
    VkDeviceAddress tlas(uint32_t slot) const;
    VkDeviceAddress prims() const; // GpuHwPrim[]; a valid 16-byte buffer even when empty
    bool hasCoarse() const;
    // False until a tree with rootLevel >= 2 was given (rebuildAll / chunksChanged): the
    // hardware backend needs the fine boxes this scene is built from.
    bool decomposable() const;
    const HwSceneStats& stats() const { return m_stats; }

    struct Impl; // implementation state (hw_scene.cpp)

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    HwSceneStats m_stats;
    std::unique_ptr<Impl> m_impl;
};

} // namespace tv
