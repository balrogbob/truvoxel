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
//   Prims: one Upload-memory buffer of GpuHwPrim (uvec2, HwBox::pack) holding the boxes of every
//     world BLAS back to back, then the coarse input, in the same order as that BLAS's AABBs
//     (primitive index p of a BLAS whose boxes start at offset o is prims[o + p]). Rewritten
//     whole (a new buffer; the old one released through the DeletionQueue) whenever a world
//     BLAS or the coarse input changes.
//   TLAS (one per frame slot, rebuilt every frame by buildFrame): the slot keeps its TLAS
//     storage, build scratch and instance buffer, sized by an instance capacity; they are
//     reallocated (old ones through the DeletionQueue) only when the instance count exceeds it.
//     Each chunk BLAS: identity transform, mask kHwMaskFine, instanceCustomIndex = its prims
//       offset, instanceShaderBindingTableRecordOffset = kHwKindWalk;
//     the coarse BLAS: identity, mask kHwMaskCoarse, custom index = its offset, SBT offset
//       kHwKindCell;
//     each active object slot s (objects[s].active): the unit BLAS with the transform mapping
//       [0, 1]^3 onto objects[s].worldBounds inflated by kHwBoxInflate (scale + translation,
//       computed in double, stored as float), mask kHwMaskObject, custom index s, SBT offset
//       kHwKindObject.
//     Instance flags: TRIANGLE_FACING_CULL_DISABLE (irrelevant for AABBs; no FORCE_OPAQUE).
// Offsets and slots must be < 2^24 (custom index bits); more is fatal.
// A tree with rootLevel < 2 cannot be decomposed (no level-2 node, so no fine boxes):
// decomposable() is false and the renderer uses the compute backend.
//
// Updates:
//   rebuildAll(tree): the scene was uploaded whole (GpuVoxelScene::upload): every chunk's
//     fine and coarse boxes and the top coarse boxes are recomputed on the CPU now; the BLAS
//     builds are recorded by the next buildFrame.
//   chunksChanged(tree, chunks): after World::commit (CommitResult::chunksChanged, non-empty):
//     those chunks' fine and coarse boxes and the top coarse boxes are recomputed now; a chunk
//     that became empty loses its BLAS; the builds are recorded by the next buildFrame.
//   buildFrame(cmd, slot, objects, frame): records, into the frame's command buffer before any
//     pass that traces: the pending BLAS builds, recordAccelBuildBarrier, the slot's TLAS build
//     (into the slot's kept TLAS), recordAccelBuildBarrier.
//     Replaced structures and buffers (old BLASes, a grown slot's TLAS, scratch and instance
//     buffers) go to the DeletionQueue at `frame` (the last frame that may read them).
//   All BLAS work is done in the frame it is requested (no per-frame budget yet: PLAN.md
//   deferred list). CPU box generation runs on the calling thread.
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
    double cpuBoxMs = 0.0;         // CPU box generation time of the last rebuildAll/chunksChanged
    // Device memory the scene holds: BLASes and TLASes with their AABB, instance, prims and
    // TLAS scratch buffers (the capacity kept per slot counts, not just the live instances).
    uint64_t bytes = 0;
};

class HwScene {
public:
    HwScene(const Context& context, DeviceAllocator& allocator); // requires rayTracingEnabled()
    ~HwScene(); // destroys everything now (caller has waited for the device)
    HwScene(const HwScene&) = delete;
    HwScene& operator=(const HwScene&) = delete;

    void rebuildAll(voxel::TreeView tree, uint32_t rootLevel);
    void chunksChanged(voxel::TreeView tree, uint32_t rootLevel, std::span<const ivec3> chunks);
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

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    HwSceneStats m_stats;
    // Implementation-defined members (the builder adds what it needs here).
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace tv
