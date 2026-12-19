#pragma once
// Acceleration structures (M11, VK_KHR_acceleration_structure; traced with VK_KHR_ray_query
// from compute shaders). Thin helpers over the Vulkan calls; render/hw_scene.hpp decides what
// goes into them.
//
// All builds are recorded into a caller's command buffer (device builds, never host builds),
// flags PREFER_FAST_TRACE, mode BUILD (no updates, no compaction). Every structure owns one
// GpuOnly buffer (ACCELERATION_STRUCTURE_STORAGE | SHADER_DEVICE_ADDRESS, the latter added by
// createBuffer) of exactly the size vkGetAccelerationStructureBuildSizesKHR asks for. A build also
// needs a scratch buffer (STORAGE_BUFFER usage; createBuffer adds SHADER_DEVICE_ADDRESS, which the
// scratch address needs; GpuOnly, base address aligned to
// minAccelerationStructureScratchOffsetAlignment: allocate with that much slack and align the
// address up) that must live until the build has executed: the helpers return it in
// `scratch`, and the caller destroys it through the DeletionQueue (as for every buffer the
// build reads: the AABB / instance input buffers).
//
// Inputs:
//   BLAS of AABBs: `aabbs` is the device address of `count` VkAabbPositionsKHR (24 bytes each,
//     stride 24) in a buffer with ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY usage; one
//     geometry, VK_GEOMETRY_TYPE_AABBS_KHR, flag OPAQUE is NOT set (candidates are reported
//     to the ray query loop as AABB candidates; the shader generates the hits). count >= 1.
//   TLAS: `instances` is the device address of `count` VkAccelerationStructureInstanceKHR
//     (64 bytes each, 16-aligned) in such a buffer. It must be a valid (nonzero) address even when
//     count == 0: the empty TLAS is valid (every ray misses), but its input address is still read.
//     buildTlas fatals on a zero address. count may be 0.
// Limits: count must not exceed maxPrimitiveCount (BLAS) or maxInstanceCount (TLAS) of
// VkPhysicalDeviceAccelerationStructurePropertiesKHR, exposed by Context; the builds fatal otherwise.
// Barriers: recordAccelBuildBarrier(cmd) records one memory barrier from
// ACCELERATION_STRUCTURE_BUILD (write) to ACCELERATION_STRUCTURE_BUILD (read) |
// COMPUTE_SHADER (read) (synchronization2), so BLAS builds are visible to a TLAS build later in
// the same command buffer and TLAS builds to the compute passes after it. Callers put one
// between the BLAS builds and the TLAS build, and one after the TLAS build. The host writes of
// the input buffers (Upload memory) are made visible by the queue submission.
#include <cstdint>

#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;
class DeviceAllocator;

struct AccelStructure {
    VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
    Buffer buffer;                 // backing storage
    VkDeviceAddress address = 0;   // vkGetAccelerationStructureDeviceAddressKHR
    explicit operator bool() const { return handle != VK_NULL_HANDLE; }
};

// Requires context.rayTracingEnabled(). `name` names the structure and its buffers (may be null).
AccelStructure buildBlasAabbs(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                              VkDeviceAddress aabbs, uint32_t count, Buffer& scratch,
                              const char* name = nullptr);
AccelStructure buildTlas(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                         VkDeviceAddress instances, uint32_t count, Buffer& scratch,
                         const char* name = nullptr);
// Destroys the structure and its buffer now (null-safe; resets). Use the DeletionQueue for
// structures a frame in flight may still read.
void destroyAccel(const Context& context, DeviceAllocator& allocator, AccelStructure& accel);
void recordAccelBuildBarrier(VkCommandBuffer cmd);

} // namespace tv
