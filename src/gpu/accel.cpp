#include "gpu/accel.hpp"

#include <algorithm>
#include <cstring>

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
                              Buffer& scratch, const char* name, bool compactable) {
    if (!context.rayTracingEnabled()) TV_FATAL("accel: ray tracing is not enabled on this context");
    if (scratch) TV_FATAL("accel: scratch buffer passed in is not empty");

    const VkDevice device = context.device();

    VkAccelerationStructureBuildGeometryInfoKHR info{};
    info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    info.type = type;
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    if (compactable) info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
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

void ensureAccelScratch(const Context& context, DeviceAllocator& allocator, AccelScratch& scratch,
                       VkDeviceSize bytes, DeletionQueue& deletions, uint64_t frame) {
    if (bytes == 0) return;
    scratch.idleFrames = 0;
    scratch.lowFrames = scratch.size > 0 && bytes * 4 < scratch.size ? scratch.lowFrames + 1 : 0;
    if (scratch.size >= bytes && scratch.lowFrames < kAccelScratchTrimFrames) return;
    const VkDeviceSize alignment = context.accelScratchAlignment() > 0 ? context.accelScratchAlignment() : 1;
    if (scratch.buffer) {
        deletions.push(frame, [ctx = &context, alloc = &allocator, old = scratch.buffer]() mutable {
            destroyBuffer(*ctx, *alloc, old);
        });
    }
    scratch = AccelScratch{};
    // Grow with headroom (1.25x) so a slowly growing demand does not reallocate every frame.
    const VkDeviceSize size = std::max(bytes, bytes + bytes / 4);
    BufferDesc desc{};
    desc.size = size + alignment; // slack of one alignment unit so the aligned start still has `size`
    desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    desc.memory = MemoryUsage::GpuOnly;
    desc.name = "accel scratch";
    scratch.buffer = createBuffer(context, allocator, desc);
    scratch.address = static_cast<VkDeviceAddress>(alignUp(scratch.buffer.address, alignment));
    scratch.size = size;
}

void idleAccelScratch(AccelScratch& scratch, DeletionQueue& deletions, uint64_t frame, const Context& context,
                      DeviceAllocator& allocator) {
    if (!scratch.buffer) return;
    if (++scratch.idleFrames < kAccelScratchTrimFrames) return;
    deletions.push(frame, [ctx = &context, alloc = &allocator, old = scratch.buffer]() mutable {
        destroyBuffer(*ctx, *alloc, old);
    });
    scratch = AccelScratch{};
}

void buildBlasBatch(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd,
                    std::span<const BlasBuildInput> inputs, std::span<AccelStructure> out, AccelScratch& scratch,
                    DeletionQueue& deletions, uint64_t frame, VkDeviceSize maxGroupScratch) {
    if (!context.rayTracingEnabled()) TV_FATAL("buildBlasBatch: ray tracing is not enabled");
    TV_ASSERT(out.size() == inputs.size(), "buildBlasBatch: %zu outputs for %zu inputs", out.size(), inputs.size());
    if (inputs.empty()) return;
    const VkDevice device = context.device();
    const VkDeviceSize alignment = context.accelScratchAlignment() > 0 ? context.accelScratchAlignment() : 1;

    // Per input: geometry, sizes, storage and handle (the structures exist before any build is recorded).
    struct Item {
        VkAccelerationStructureGeometryKHR geometry{};
        VkAccelerationStructureBuildGeometryInfoKHR info{};
        VkAccelerationStructureBuildRangeInfoKHR range{};
        VkDeviceSize scratchBytes = 0; // aligned
    };
    std::vector<Item> items(inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const BlasBuildInput& in = inputs[i];
        const char* name = in.name ? in.name : "unnamed";
        if (in.count == 0) TV_FATAL("buildBlasBatch(%s): count is zero", name);
        if (static_cast<uint64_t>(in.count) > context.accelMaxPrimitiveCount()) {
            TV_FATAL("buildBlasBatch(%s): %u AABBs exceed maxPrimitiveCount %llu", name, in.count,
                     static_cast<unsigned long long>(context.accelMaxPrimitiveCount()));
        }
        Item& item = items[i];
        item.geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        item.geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
        item.geometry.flags = 0; // not OPAQUE: the ray query loop reports candidates
        item.geometry.geometry.aabbs.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
        item.geometry.geometry.aabbs.data.deviceAddress = in.aabbs;
        item.geometry.geometry.aabbs.stride = sizeof(VkAabbPositionsKHR);
        item.info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        item.info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        item.info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        if (in.compactable) item.info.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
        item.info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        item.info.geometryCount = 1;
        item.range.primitiveCount = in.count;

        VkAccelerationStructureBuildSizesInfoKHR sizes{};
        sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        item.info.pGeometries = &item.geometry; // fixed up below (the vector does not move after this loop)
        vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &item.info,
                                                &in.count, &sizes);
        item.scratchBytes = alignUp(sizes.buildScratchSize, alignment);

        AccelStructure accel;
        BufferDesc storageDesc{};
        storageDesc.size = sizes.accelerationStructureSize;
        storageDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
        storageDesc.memory = MemoryUsage::GpuOnly;
        storageDesc.name = in.name;
        accel.buffer = createBuffer(context, allocator, storageDesc);
        VkAccelerationStructureCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        createInfo.buffer = accel.buffer.handle;
        createInfo.size = sizes.accelerationStructureSize;
        createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        TV_VK_CHECK(vkCreateAccelerationStructureKHR(device, &createInfo, nullptr, &accel.handle));
        context.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, accel.handle, in.name);
        VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
        addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addressInfo.accelerationStructure = accel.handle;
        accel.address = vkGetAccelerationStructureDeviceAddressKHR(device, &addressInfo);
        out[i] = accel;
        item.info.dstAccelerationStructure = accel.handle;
    }

    // Groups of consecutive builds whose scratch sub-ranges (disjoint, each aligned) fit maxGroupScratch
    // (a single larger build is a group of its own). The scratch holds the largest group.
    std::vector<size_t> groupEnd; // exclusive item index of each group
    VkDeviceSize groupBytes = 0, scratchNeeded = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (groupBytes > 0 && groupBytes + items[i].scratchBytes > maxGroupScratch) {
            groupEnd.push_back(i);
            groupBytes = 0;
        }
        groupBytes += items[i].scratchBytes;
        scratchNeeded = std::max(scratchNeeded, groupBytes);
    }
    groupEnd.push_back(items.size());
    ensureAccelScratch(context, allocator, scratch, scratchNeeded, deletions, frame);

    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> infos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> ranges;
    size_t begin = 0;
    for (size_t g = 0; g < groupEnd.size(); ++g) {
        if (g > 0) recordAccelBuildBarrier(cmd); // the next group reuses the scratch the previous one wrote
        infos.clear();
        ranges.clear();
        VkDeviceSize offset = 0;
        for (size_t i = begin; i < groupEnd[g]; ++i) {
            items[i].info.pGeometries = &items[i].geometry;
            items[i].info.scratchData.deviceAddress = scratch.address + offset;
            offset += items[i].scratchBytes;
            infos.push_back(items[i].info);
            ranges.push_back(&items[i].range);
        }
        vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<uint32_t>(infos.size()), infos.data(), ranges.data());
        begin = groupEnd[g];
    }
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
                          scratch, name, false);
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

// ---- BLAS compaction -------------------------------------------------------------------

void destroyCompactionPool(const Context& context, CompactionPool& pool) {
    if (pool.pool != VK_NULL_HANDLE) vkDestroyQueryPool(context.device(), pool.pool, nullptr);
    pool = CompactionPool{};
}

void ensureCompactionPool(const Context& context, CompactionPool& pool, uint32_t count, DeletionQueue& deletions,
                          uint64_t frame) {
    if (pool.pool != VK_NULL_HANDLE && pool.capacity >= count) return;
    if (count == 0) return;
    const uint32_t oldCapacity = pool.capacity;
    if (pool.pool != VK_NULL_HANDLE) {
        deletions.push(frame, [ctx = &context, old = pool.pool]() {
            vkDestroyQueryPool(ctx->device(), old, nullptr);
        });
        pool = CompactionPool{};
    }
    const uint32_t capacity = std::max<uint32_t>({count, oldCapacity * 2u, 64u});
    VkQueryPoolCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    info.queryCount = capacity;
    TV_VK_CHECK(vkCreateQueryPool(context.device(), &info, nullptr, &pool.pool));
    pool.capacity = capacity;
}

void recordCompactionReset(VkCommandBuffer cmd, const CompactionPool& pool, uint32_t count) {
    if (count == 0 || pool.pool == VK_NULL_HANDLE) return;
    vkCmdResetQueryPool(cmd, pool.pool, 0, count);
}

void recordCompactionQuery(VkCommandBuffer cmd, const CompactionPool& pool, uint32_t index,
                           VkAccelerationStructureKHR blas) {
    TV_ASSERT(index < pool.capacity, "accel: compaction query %u out of range", index);
    vkCmdWriteAccelerationStructuresPropertiesKHR(cmd, 1, &blas,
                                                  VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR,
                                                  pool.pool, index);
}

void readCompactionSizes(const Context& context, const CompactionPool& pool, uint32_t count,
                         std::vector<VkDeviceSize>& sizes) {
    sizes.assign(count, 0);
    if (count == 0 || pool.pool == VK_NULL_HANDLE) return;
    // {value, availability} per query. NOT_READY is expected for unavailable queries; the
    // available ones are still written.
    std::vector<uint64_t> data(static_cast<size_t>(count) * 2, 0);
    const VkResult result = vkGetQueryPoolResults(
        context.device(), pool.pool, 0, count, data.size() * sizeof(uint64_t), data.data(), 2 * sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS && result != VK_NOT_READY) TV_VK_CHECK(result);
    for (uint32_t i = 0; i < count; ++i)
        if (data[2 * i + 1] != 0) sizes[i] = data[2 * i];
}

AccelStructure createCompactedBlas(const Context& context, DeviceAllocator& allocator, VkDeviceSize size,
                                   const char* name) {
    AccelStructure accel;
    BufferDesc storageDesc{};
    storageDesc.size = size;
    storageDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.name = name;
    accel.buffer = createBuffer(context, allocator, storageDesc);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = accel.buffer.handle;
    createInfo.offset = 0;
    createInfo.size = size;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    TV_VK_CHECK(vkCreateAccelerationStructureKHR(context.device(), &createInfo, nullptr, &accel.handle));
    context.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, accel.handle, name);

    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = accel.handle;
    accel.address = vkGetAccelerationStructureDeviceAddressKHR(context.device(), &addressInfo);
    return accel;
}

void recordCompactCopy(VkCommandBuffer cmd, const AccelStructure& src, const AccelStructure& dst) {
    VkCopyAccelerationStructureInfoKHR copy{};
    copy.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
    copy.src = src.handle;
    copy.dst = dst.handle;
    copy.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
    vkCmdCopyAccelerationStructureKHR(cmd, &copy);
}

// ---- TLAS with refit ---------------------------------------------------------------------
namespace {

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
    info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.geometryCount = 1;
    info.pGeometries = geometry;
    return info;
}

TlasInstanceSignature signatureOf(const VkAccelerationStructureInstanceKHR& inst) {
    return TlasInstanceSignature{inst.accelerationStructureReference, inst.instanceCustomIndex, inst.mask,
                                 inst.instanceShaderBindingTableRecordOffset, inst.flags};
}

void retireTlasBuffers(const Context& context, DeviceAllocator& allocator, DeletionQueue& deletions, uint64_t frame,
                       Tlas& tlas) {
    if (tlas.accel) {
        deletions.push(frame, [ctx = &context, alloc = &allocator, old = tlas.accel]() mutable {
            destroyAccel(*ctx, *alloc, old);
        });
    }
    for (Buffer* buffer : {&tlas.instances, &tlas.scratch}) {
        if (!*buffer) continue;
        deletions.push(frame, [ctx = &context, alloc = &allocator, old = *buffer]() mutable {
            destroyBuffer(*ctx, *alloc, old);
        });
    }
    tlas.accel = AccelStructure{};
    tlas.instances = Buffer{};
    tlas.scratch = Buffer{};
    tlas.scratchAddress = 0;
    tlas.built = false;
    tlas.signature.clear();
    tlas.lastInstances.clear();
    tlas.updatesSinceBuild = 0;
}

// Storage, instance buffer and scratch for tlas.capacity instances.
void createTlasStorage(const Context& context, DeviceAllocator& allocator, Tlas& tlas, const char* name) {
    const VkDevice device = context.device();
    BufferDesc instanceDesc{};
    instanceDesc.size = static_cast<VkDeviceSize>(tlas.capacity) * sizeof(VkAccelerationStructureInstanceKHR);
    instanceDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    instanceDesc.memory = MemoryUsage::Upload;
    instanceDesc.name = name;
    tlas.instances = createBuffer(context, allocator, instanceDesc);

    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(tlas.instances.address);
    const VkAccelerationStructureBuildGeometryInfoKHR info = tlasInfo(&geometry);
    const uint32_t maxCount = tlas.capacity;
    VkAccelerationStructureBuildSizesInfoKHR sizes{};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(device, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &info,
                                            &maxCount, &sizes);

    BufferDesc storageDesc{};
    storageDesc.size = sizes.accelerationStructureSize;
    storageDesc.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    storageDesc.memory = MemoryUsage::GpuOnly;
    storageDesc.name = name;
    tlas.accel = AccelStructure{};
    tlas.accel.buffer = createBuffer(context, allocator, storageDesc);

    VkAccelerationStructureCreateInfoKHR createInfo{};
    createInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    createInfo.buffer = tlas.accel.buffer.handle;
    createInfo.offset = 0;
    createInfo.size = sizes.accelerationStructureSize;
    createInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    TV_VK_CHECK(vkCreateAccelerationStructureKHR(device, &createInfo, nullptr, &tlas.accel.handle));
    context.setDebugName(VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR, tlas.accel.handle, name);
    VkAccelerationStructureDeviceAddressInfoKHR addressInfo{};
    addressInfo.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addressInfo.accelerationStructure = tlas.accel.handle;
    tlas.accel.address = vkGetAccelerationStructureDeviceAddressKHR(device, &addressInfo);

    // Scratch: the larger of build and update, plus slack of one alignment unit so the aligned
    // start still has the full size.
    const VkDeviceSize alignment = context.accelScratchAlignment() > 0 ? context.accelScratchAlignment() : 1;
    BufferDesc scratchDesc{};
    scratchDesc.size = std::max(sizes.buildScratchSize, sizes.updateScratchSize) + alignment;
    scratchDesc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    scratchDesc.memory = MemoryUsage::GpuOnly;
    scratchDesc.name = name;
    tlas.scratch = createBuffer(context, allocator, scratchDesc);
    tlas.scratchAddress = static_cast<VkDeviceAddress>(alignUp(tlas.scratch.address, alignment));
}

} // namespace

TlasMode recordTlas(const Context& context, DeviceAllocator& allocator, VkCommandBuffer cmd, Tlas& tlas,
                    std::span<const VkAccelerationStructureInstanceKHR> instances, DeletionQueue& deletions,
                    uint64_t frame, uint64_t contentEpoch, uint32_t maxUpdates, const char* name) {
    if (!context.rayTracingEnabled()) TV_FATAL("recordTlas(%s): ray tracing is not enabled", name);
    const uint32_t count = static_cast<uint32_t>(instances.size());
    if (static_cast<uint64_t>(count) > context.accelMaxInstanceCount()) {
        TV_FATAL("recordTlas(%s): %u instances exceed maxInstanceCount %llu", name, count,
                 static_cast<unsigned long long>(context.accelMaxInstanceCount()));
    }

    if (tlas.capacity < std::max<uint32_t>(count, 1)) {
        retireTlasBuffers(context, allocator, deletions, frame, tlas);
        tlas.capacity = std::max<uint32_t>({count, 1u, tlas.capacity + tlas.capacity / 2});
        createTlasStorage(context, allocator, tlas, name);
    }

    // Static: the very same instances (transforms included) over the same BLAS contents as this
    // Tlas's last BUILD or UPDATE; its storage already holds exactly that. Nothing is recorded.
    const bool sameBytes =
        tlas.built && tlas.lastInstances.size() == count &&
        (count == 0 || std::memcmp(tlas.lastInstances.data(), instances.data(),
                                   count * sizeof(VkAccelerationStructureInstanceKHR)) == 0);
    if (sameBytes && tlas.contentEpoch == contentEpoch) return TlasMode::Skipped;

    if (count > 0)
        std::memcpy(tlas.instances.mapped(), instances.data(),
                    count * sizeof(VkAccelerationStructureInstanceKHR));

    tlas.signatureScratch.resize(count);
    for (uint32_t i = 0; i < count; ++i) tlas.signatureScratch[i] = signatureOf(instances[i]);
    const bool sameList = tlas.built && count > 0 && tlas.signatureScratch == tlas.signature;
    const bool update = sameList && tlas.updatesSinceBuild < maxUpdates;

    const VkAccelerationStructureGeometryKHR geometry = tlasGeometry(tlas.instances.address);
    VkAccelerationStructureBuildGeometryInfoKHR info = tlasInfo(&geometry);
    info.mode = update ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                       : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    info.srcAccelerationStructure = update ? tlas.accel.handle : VK_NULL_HANDLE;
    info.dstAccelerationStructure = tlas.accel.handle;
    info.scratchData.deviceAddress = tlas.scratchAddress;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* ranges = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &info, &ranges);

    tlas.signature.swap(tlas.signatureScratch); // both keep their capacity: no allocation per frame
    tlas.lastInstances.assign(instances.begin(), instances.end());
    tlas.contentEpoch = contentEpoch;
    tlas.built = true;
    tlas.updatesSinceBuild = update ? tlas.updatesSinceBuild + 1 : 0;
    return update ? TlasMode::Update : (sameList ? TlasMode::BuildPeriodic : TlasMode::Build);
}

void destroyTlas(const Context& context, DeviceAllocator& allocator, Tlas& tlas) {
    destroyAccel(context, allocator, tlas.accel);
    destroyBuffer(context, allocator, tlas.instances);
    destroyBuffer(context, allocator, tlas.scratch);
    tlas = Tlas{};
}

} // namespace tv
