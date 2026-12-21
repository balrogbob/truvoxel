#pragma once
// Acceleration structures (M11, VK_KHR_acceleration_structure; traced with VK_KHR_ray_query
// from compute shaders). Thin helpers over the Vulkan calls; render/hw_scene.hpp decides what
// goes into them.
//
// All builds are recorded into a caller's command buffer (device builds, never host builds),
// flags PREFER_FAST_TRACE. Every structure owns one GpuOnly buffer (ACCELERATION_STRUCTURE_STORAGE |
// SHADER_DEVICE_ADDRESS, the latter added by createBuffer) of exactly the size
// vkGetAccelerationStructureBuildSizesKHR asks for. BLAS builds share an AccelScratch (below): one
// kept GpuOnly buffer per owner (HwScene: per frame slot), grown when a batch needs more (the old one
// goes to the DeletionQueue). The single TLAS build (buildTlas) still returns its own scratch buffer in
// `scratch` (STORAGE_BUFFER; createBuffer adds SHADER_DEVICE_ADDRESS; aligned to
// minAccelerationStructureScratchOffsetAlignment with that much slack), which the caller destroys
// through the DeletionQueue (as for every buffer a build reads: the AABB / instance input buffers).
//
// Inputs:
//   BLAS of AABBs: `aabbs` is the device address of `count` VkAabbPositionsKHR (24 bytes each,
//     stride 24, 8-aligned) in a buffer with ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY usage;
//     one geometry, VK_GEOMETRY_TYPE_AABBS_KHR, flag OPAQUE is NOT set (candidates are reported
//     to the ray query loop as AABB candidates; the shader generates the hits). count >= 1. The
//     input is only read by the build: the caller may release it as soon as the build has
//     executed (HwScene stages it transiently per frame).
//   TLAS: `instances` is the device address of `count` VkAccelerationStructureInstanceKHR
//     (64 bytes each, 16-aligned) in such a buffer. It must be a valid (nonzero) address even when
//     count == 0: the empty TLAS is valid (every ray misses), but its input address is still read.
//     buildTlas fatals on a zero address. count may be 0.
// Limits: count must not exceed maxPrimitiveCount (BLAS) or maxInstanceCount (TLAS) of
// VkPhysicalDeviceAccelerationStructurePropertiesKHR, exposed by Context; the builds fatal otherwise.
//
// Compaction (BLAS): BlasBuildInput::compactable adds ALLOW_COMPACTION. The caller then
// writes the structure's compacted size into a CompactionPool (recordCompactionQuery, after a
// build barrier: the write reads the finished build), and reads the sizes back on the host
// once the command buffer has completed (readCompactionSizes). To compact, it creates storage of
// that size (createCompactedBlas) and records recordCompactCopy (MODE_COMPACT) from the original
// into it, with a build barrier before the copy's readers; the compacted structure has a new
// address, and the original goes to the DeletionQueue. A pool is reset by recordCompactionReset
// at the start of each command buffer that writes it (query results of the pool's previous use
// must have been read before that command buffer is submitted).
//
// Refit (TLAS): a `Tlas` is built with ALLOW_UPDATE | PREFER_FAST_TRACE and keeps its storage,
// build scratch (sized for the larger of build and update) and Upload instance buffer, all
// sized by an instance capacity, across frames (the caller guarantees the previous use of the
// Tlas has completed, as for a frame slot's resources). recordTlas writes the instances and
// records an UPDATE (mode UPDATE, src = dst = the Tlas), a BUILD, or nothing:
//   Skipped: the instances are byte-identical (transforms included) to the list this Tlas was last
//   built or updated from, and `contentEpoch` equals the one it was recorded with: the storage
//   already holds the result, nothing is written or recorded (a static scene). The caller bumps its
//   epoch whenever any BLAS the instances point to was built, replaced or compacted since, for ANY
//   Tlas: an UPDATE (or a BUILD) rereads the BLASes, a skip does not.
//   UPDATE only when the instance list has the signature of the list the Tlas was last built
//   or updated from (count, then per instance in order: BLAS address, instance custom index,
//   mask, SBT record offset, flags), count > 0, and fewer than `maxUpdates` updates have run since
//   the last BUILD. Otherwise BUILD (also after the Tlas grew). Transforms are not part of the
//   signature: they are what an update refits. A signature that compares equal is a valid UPDATE even
//   when a BLAS was rebuilt in between: a new BLAS may reuse an old one's address (ABA), and that is
//   fine, because an UPDATE rereads every BLAS's bounds from the address, as a BUILD does. A compacted
//   BLAS has a new address, so its Tlas rebuilds.
//   A Tlas whose capacity is below the count is reallocated with 1.5x headroom; the old
//   structure, scratch and instance buffer go to the DeletionQueue at `frame`.
// Barriers: recordAccelBuildBarrier(cmd) records one memory barrier from
// ACCELERATION_STRUCTURE_BUILD (write) to ACCELERATION_STRUCTURE_BUILD (read | write) |
// COMPUTE_SHADER (read) (synchronization2), so BLAS builds are visible to a TLAS build later in
// the same command buffer and TLAS builds to the compute passes after it, and scratch written by one
// build is free for the next. Callers put one between the BLAS builds (and compaction copies) and the
// TLAS build, and one after the TLAS build. The host writes of the input buffers (Upload memory) are
// made visible by the queue submission.
// If VK_KHR_ray_tracing_maintenance1 is ever enabled (it adds the ACCELERATION_STRUCTURE_COPY stage and
// lets queries and copies be ordered by it), the barrier must also name VK_PIPELINE_STAGE_2_COPY_BIT
// (VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_COPY_BIT_KHR) in both stage masks, because the
// compaction copy is then a copy-stage operation rather than a build-stage one.
#include <cstdint>
#include <span>
#include <vector>

#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;
class DeviceAllocator;
class DeletionQueue;

struct AccelStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer buffer;                 // backing storage
    VkDeviceAddress address = 0;   // vkGetAccelerationStructureDeviceAddressKHR
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

// Scratch shared by BLAS builds: one GpuOnly buffer kept by its owner and grown on demand (usage
// STORAGE_BUFFER; `address` is the buffer's base aligned up to minAccelerationStructureScratchOffsetAlignment
// and `size` the bytes usable from it). The owner guarantees its previous use has completed before it is
// used again (HwScene: one per frame slot). It counts as device memory: report `buffer.size`.
struct AccelScratch {
    Buffer buffer;
    VkDeviceAddress address = 0;
    VkDeviceSize size = 0;
    uint32_t lowFrames = 0;  // consecutive ensureAccelScratch calls that needed < 1/4 of `size`
    uint32_t idleFrames = 0; // consecutive idleAccelScratch calls (frames of the owner with no build)
};
// The kept scratch is trimmed: after kAccelScratchTrimFrames consecutive calls of its owner that needed
// under a quarter of its size it is replaced by one that fits the need, and after that many frames with
// no BLAS build at all it is released.
inline constexpr uint32_t kAccelScratchTrimFrames = 120;
// Makes sure the scratch holds at least `bytes` usable bytes (1.25x headroom when it grows); the old
// buffer goes to the DeletionQueue at `frame`. Also shrinks it (same replacement) once `bytes` has stayed
// below a quarter of its size for kAccelScratchTrimFrames calls.
void ensureAccelScratch(const Context& context, DeviceAllocator& allocator, AccelScratch& scratch, VkDeviceSize bytes,
                        DeletionQueue& deletions, uint64_t frame);

// Call once per owner frame with no BLAS build: releases the scratch (through the DeletionQueue at
// `frame`) after kAccelScratchTrimFrames such frames in a row.
void idleAccelScratch(AccelScratch& scratch, DeletionQueue& deletions, uint64_t frame,
                      const Context& context, DeviceAllocator& allocator);

// One BLAS of AABBs to build: `aabbs` is the device address of `count` VkAabbPositionsKHR in a buffer
// with ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY usage; count >= 1. `compactable` adds ALLOW_COMPACTION.
struct BlasBuildInput {
    VkDeviceAddress aabbs = 0;
    uint32_t count = 0;
    const char* name = nullptr;
    bool compactable = false;
};
// Creates one BLAS per input (out[i], storage and handle, address valid) and records their builds
// into `cmd`: consecutive builds share one vkCmdBuildAccelerationStructuresKHR call, each with its own
// aligned sub-range of `scratch` (disjoint, so they may run concurrently); a batch whose scratch would
// exceed `maxGroupScratch` bytes is split into several calls with a recordAccelBuildBarrier between
// them (they reuse the scratch). `scratch` is grown to the largest group. No barrier is recorded after
// the last call: the caller records one before anything reads the structures or reuses the scratch.
// Requires context.rayTracingEnabled().
inline constexpr VkDeviceSize kBlasBatchScratchBytes = 8ull << 20;
void buildBlasBatch(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                    std::span<const BlasBuildInput> inputs, std::span<AccelStructure> out, AccelScratch& scratch,
                    DeletionQueue& deletions, uint64_t frame, VkDeviceSize maxGroupScratch = kBlasBatchScratchBytes);
// Requires context.rayTracingEnabled(). `name` names the structure and its buffers (may be null).
AccelStructure buildTlas(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                         VkDeviceAddress instances, uint32_t count, Buffer& scratch,
                         const char* name = nullptr);
// Destroys the structure and its buffer now (null-safe; resets). Use the DeletionQueue for
// structures a frame in flight may still read.
void destroyAccel(const Context& context, DeviceAllocator& allocator, AccelStructure& accel);
void recordAccelBuildBarrier(VkCommandBuffer cmd);

// ---- BLAS compaction -------------------------------------------------------------------
// A query pool of VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR queries.
struct CompactionPool {
    VkQueryPool pool = VK_NULL_HANDLE;
    uint32_t capacity = 0;
};
// Makes sure the pool holds at least `count` queries. A pool that is too small is replaced
// (capacity at least doubles, at least 64); the old one goes to the DeletionQueue at `frame`
// (read its results first).
void ensureCompactionPool(const Context& context, CompactionPool& pool, uint32_t count,
                          DeletionQueue& deletions, uint64_t frame);
void destroyCompactionPool(const Context& context, CompactionPool& pool); // now; null-safe
// Resets queries [0, count) (outside a render pass; before the first write of the command buffer).
void recordCompactionReset(VkCommandBuffer cmd, const CompactionPool& pool, uint32_t count);
// Writes the compacted size of `blas` (built with compactable = true, build finished and made
// visible by a build barrier) into query `index`.
void recordCompactionQuery(VkCommandBuffer cmd, const CompactionPool& pool, uint32_t index,
                           VkAccelerationStructureKHR blas);
// Reads queries [0, count) without waiting: sizes[i] is the compacted size in bytes, or 0 when the
// query has no result (not yet available). Call after the writing command buffer has completed.
void readCompactionSizes(const Context& context, const CompactionPool& pool, uint32_t count,
                         std::vector<VkDeviceSize>& sizes);
// Storage and handle for a compacted BLAS of `size` bytes (no build; filled by recordCompactCopy).
AccelStructure createCompactedBlas(const Context& context, DeviceAllocator& allocator, VkDeviceSize size,
                                   const char* name = nullptr);
void recordCompactCopy(VkCommandBuffer cmd, const AccelStructure& src, const AccelStructure& dst);

// ---- TLAS with refit ---------------------------------------------------------------------
// One instance's identity for the refit decision (see the header comment).
struct TlasInstanceSignature {
    uint64_t blas = 0;
    uint32_t customIndex = 0;
    uint32_t mask = 0;
    uint32_t sbtOffset = 0;
    uint32_t flags = 0;
    bool operator==(const TlasInstanceSignature&) const = default;
};

struct Tlas {
    AccelStructure accel;
    Buffer instances;                   // VkAccelerationStructureInstanceKHR[capacity], Upload
    Buffer scratch;                     // sized for capacity instances: max(build, update) scratch
    VkDeviceAddress scratchAddress = 0; // scratch.address aligned up
    uint32_t capacity = 0;              // instances the buffers hold (>= 1 once created)
    std::vector<TlasInstanceSignature> signature; // of the list last built or updated from
    std::vector<TlasInstanceSignature> signatureScratch; // reused every call (swapped with `signature`)
    std::vector<VkAccelerationStructureInstanceKHR> lastInstances; // the list last built or updated from
    uint64_t contentEpoch = 0;          // the caller's epoch at the last BUILD or UPDATE
    uint32_t updatesSinceBuild = 0;
    bool built = false;                 // a BUILD has been recorded into `accel`
};

// Build: a full BUILD (first, grown, or the instance signature changed). Update: a refit.
// BuildPeriodic: a full BUILD only because `maxUpdates` updates ran in a row (the signature matched).
// Skipped: nothing recorded, the Tlas is already what the instances describe (static scene).
enum class TlasMode : uint8_t { Build, Update, BuildPeriodic, Skipped };

// Writes `instances` into the Tlas's instance buffer (growing it if needed) and records a BUILD or
// an UPDATE, or nothing (Skipped), see the header comment; does not record barriers (none is needed
// after Skipped). Updates are forced back to a BUILD
// after `maxUpdates` in a row. Returns the mode recorded. Requires the previous use of the Tlas to
// have completed. `tlas.accel.address` is valid afterwards.
TlasMode recordTlas(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd, Tlas& tlas,
                    std::span<const VkAccelerationStructureInstanceKHR> instances, DeletionQueue& deletions,
                    uint64_t frame, uint64_t contentEpoch, uint32_t maxUpdates = 64,
                    const char* name = "tlas");
void destroyTlas(const Context& context, DeviceAllocator& allocator, Tlas& tlas); // now; null-safe

} // namespace tv
