#include "gpu/accel.hpp"

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {
namespace {

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

// Records one device build of `geometry` (one geometry, BUILD mode, PREFER_FAST_TRACE) into
// `cmd`. Creates the structure's storage buffer and the scratch buffer (`scratch` must be
// empty on entry; the caller owns it afterwards).
AccelStructure buildStructure(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                              VkAccelerationStructureTypeKHR type,
                              const VkAccelerationStructureGeometryKHR& geometry, uint32_t primitiveCount,
                              Buffer& scratch, const char* name) {
    if (!context.rayTracingEnabled()) TV_FATAL("accel: ray tracing is not enabled on this context");
    if (scratch) TV_FATAL("accel: scratch buffer passed in is not empty");

    const VkDevice device = context.device();

    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = type;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = &geometry;

    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                            &primitiveCount, &sizes);

    // Storage for the structure itself.
    AccelStructure accel;
    BufferDesc storageDesc{};
    storageDesc.size = sizes.accelerationStructureSize;
    storageDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.name = name;
    accel.buffer = createBuffer(context, allocator, storageDesc);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = accel.buffer.handle;
    createInfo.offset = 0;
    createInfo.size = sizes.accelerationStructureSize;
    createInfo.type = type;
    TV_VK_CHECK(vkCreateAccelerationStructureKHR(device, &createInfo, nullptr, &accel.handle));
    context.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, accel.handle, name);

    // Scratch: slack of one alignment unit so the aligned start still has buildScratchSize bytes.
    const VkDeviceSize alignment = context.accelScratchAlignment() > 0 ? context.accelScratchAlignment() : 1;
    BufferDesc scratchDesc{};
    scratchDesc.size = sizes.buildScratchSize + alignment;
    scratchDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.name = name;
    scratch = createBuffer(context, allocator, scratchDesc);
    const VkDeviceAddress scratchAddress = static_cast<VkDeviceAddress>(
        alignUp(scratch.address, alignment));

    info.dstAccelerationStructure = accel.handle;
    info.scratchData.deviceAddress = scratchAddress;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = primitiveCount;
    range.primitiveOffset = 0;
    range.firstVertex = 0;
    range.transformOffset = 0;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = accel.handle;
    accel.address = vkGetAccelerationStructureDeviceAddressKHR(device, &addressInfo);
    return accel;
}

} // namespace

AccelStructure buildBlasAabbs(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                              VkDeviceAddress aabbs, uint32_t count, Buffer& scratch, const char* name) {
    if (!context.rayTracingEnabled()) {
        TV_FATAL("buildBlasAabbs(%s): ray tracing is not enabled", name ? name : "unnamed");
    }
    if (count == 0) TV_FATAL("buildBlasAabbs(%s): count is zero", name ? name : "unnamed");
    if (static_cast<uint64_t>(count) > context.accelMaxPrimitiveCount()) {
        TV_FATAL("buildBlasAabbs(%s): %u AABBs exceed maxPrimitiveCount %llu", name ? name : "unnamed", count,
                 static_cast<unsigned long long>(context.accelMaxPrimitiveCount()));
    }

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geometry.flags = 0; // not OPAQUE: the ray query loop reports candidates
    geometry.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    geometry.geometry.aabbs.data.deviceAddress = aabbs;
    geometry.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);

    return buildStructure(context, allocator, cmd, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, geometry,
                          count, scratch, name);
}

AccelStructure buildTlas(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                         VkDeviceAddress instances, uint32_t count, Buffer& scratch, const char* name) {
    if (!context.rayTracingEnabled()) TV_FATAL("buildTlas(%s): ray tracing is not enabled", name ? name : "unnamed");
    // The instance array address is read even for count == 0 (the empty TLAS), so it must be valid.
    if (instances == 0) TV_FATAL("buildTlas(%s): instances device address is 0", name ? name : "unnamed");
    if (static_cast<uint64_t>(count) > context.accelMaxInstanceCount()) {
        TV_FATAL("buildTlas(%s): %u instances exceed maxInstanceCount %llu", name ? name : "unnamed", count,
                 static_cast<unsigned long long>(context.accelMaxInstanceCount()));
    }

    VkAccelerationStructureGeometryKHR geometry{};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.flags = 0;
    geometry.geometry.instances.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    geometry.geometry.instances.arrayOfPointers = VK_FALSE;
    geometry.geometry.instances.data.deviceAddress = instances;

    return buildStructure(context, allocator, cmd, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, geometry, count,
                          scratch, name);
}

void destroyAccel(const Context& context, DeviceAllocator& allocator, AccelStructure& accel) {
    if (accel.handle != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(context.device(), accel.handle, nullptr);
    }
    destroyBuffer(context, allocator, accel.buffer);
    accel = AccelStructure{};
}

void recordAccelBuildBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    // WRITE as well as READ: builds write their scratch buffer, so a following build must not
    // overlap it.
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
                            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_2_SHADER_READ_BIT;

    VkDependencyInfo dependency{};
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dependency);
}

} // namespace tv
