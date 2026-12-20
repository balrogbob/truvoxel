#include "gpu/memory.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <initializer_list>
#include <utility>

#include "core/log.hpp"
#include "gpu/context.hpp"

namespace tv {

struct DeviceAllocator::Block {
    VkDeviceMemory memory;
    VkDeviceSize size;
    void* mapped; // whole-block persistent mapping for host-visible types, else nullptr
    Tlsf tlsf;
};

struct DeviceAllocator::Pool {
    uint32_t memoryType = 0;
    ResourceKind kind = ResourceKind::Linear;
    std::vector<std::unique_ptr<Block>> blocks;
};

namespace {

constexpr uint32_t kNoType = ~0u;
constexpr uint32_t kNoPool = ~0u;
constexpr VkDeviceSize kBlockGranularity = VkDeviceSize(64) << 10;
constexpr VkDeviceSize kMinBlockSize = VkDeviceSize(1) << 20;

const char* kindName(ResourceKind kind) {
    return kind == ResourceKind::Linear ? "linear" : "optimal";
}

// A preference tier: a type matches when it has all `required` flags and none of `forbidden`.
struct Tier {
    VkMemoryPropertyFlags required;
    VkMemoryPropertyFlags forbidden;
};

// Lowest allowed type index in the first tier (best first) that has a matching type.
// Returns kNoType when no tier matches.
uint32_t selectTier(const VkPhysicalDeviceMemoryProperties& props, uint32_t typeBits,
                    std::initializer_list<Tier> tiers) {
    for (const Tier& tier : tiers) {
        for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) == 0) continue;
            const VkMemoryPropertyFlags flags = props.memoryTypes[i].propertyFlags;
            if ((flags & tier.required) == tier.required && (flags & tier.forbidden) == 0)
                return i;
        }
    }
    return kNoType;
}

// Tiers are documented in memory.hpp.
uint32_t selectMemoryType(const VkPhysicalDeviceMemoryProperties& props, uint32_t typeBits,
                          MemoryUsage usage) {
    constexpr VkMemoryPropertyFlags kHostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    constexpr VkMemoryPropertyFlags kHostPair =
        static_cast<VkMemoryPropertyFlags>(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    constexpr VkMemoryPropertyFlags kDeviceLocal = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    constexpr VkMemoryPropertyFlags kCached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    constexpr VkMemoryPropertyFlags kNone = 0;

    uint32_t type = kNoType;
    switch (usage) {
    case MemoryUsage::GpuOnly:
        type = selectTier(props, typeBits,
                          {{kDeviceLocal, kHostVisible},
                           {kDeviceLocal, kNone},
                           {kNone, kNone}});
        break;
    case MemoryUsage::Upload:
        type = selectTier(props, typeBits,
                          {{kHostPair, kDeviceLocal | kCached},
                           {kHostPair, kDeviceLocal},
                           {kHostPair, 0}});
        break;
    case MemoryUsage::Readback:
        type = selectTier(props, typeBits,
                          {{kHostPair | kCached, kDeviceLocal},
                           {kHostPair | kCached, 0},
                           {kHostPair, 0}});
        break;
    }
    if (type == kNoType)
        TV_FATAL("no memory type for usage %u among typeBits 0x%08x", static_cast<unsigned>(usage),
                 typeBits);
    return type;
}

// min(configured, heapSize / 8), rounded down to 64 KiB, but at least 1 MiB.
VkDeviceSize blockSizeFor(VkDeviceSize heapSize, VkDeviceSize configured) {
    VkDeviceSize size = std::min(configured, heapSize / 8);
    size = size / kBlockGranularity * kBlockGranularity;
    return std::max(size, kMinBlockSize);
}

VkDeviceMemory allocateDeviceMemory(const Context& context, uint32_t memoryType, VkDeviceSize size,
                                    const MemoryStats& stats) {
    VkMemoryAllocateFlagsInfo flagsInfo{};
    flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

    VkMemoryAllocateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.pNext = &flagsInfo;
    info.allocationSize = size;
    info.memoryTypeIndex = memoryType;

    VkDeviceMemory memory = VK_NULL_HANDLE;
    const VkResult result = vkAllocateMemory(context.device(), &info, nullptr, &memory);
    if (result != VK_SUCCESS)
        TV_FATAL("vkAllocateMemory(%" PRIu64 " bytes, type %u) failed: %s. Allocator: reserved "
                 "%" PRIu64 " bytes in %u blocks, used %" PRIu64 " bytes, %u allocations (%u "
                 "dedicated)",
                 size, memoryType, vkResultString(result), stats.reservedBytes, stats.blockCount,
                 stats.usedBytes, stats.allocationCount, stats.dedicatedCount);
    return memory;
}

} // namespace

DeviceAllocator::DeviceAllocator(const Context& context, VkDeviceSize blockSize)
    : m_context(context), m_blockSize(blockSize) {
    TV_ASSERT(blockSize > 0, "block size must be positive");
    vkGetPhysicalDeviceMemoryProperties(m_context.physicalDevice(), &m_memoryProperties);
}

DeviceAllocator::~DeviceAllocator() {
    if (m_stats.allocationCount != 0)
        TV_LOG_ERROR("DeviceAllocator: %u allocation(s) leaked, %" PRIu64 " bytes still in use",
                     m_stats.allocationCount, m_stats.usedBytes);

    // Frees all memory, including dedicated allocations that were never freed. vkFreeMemory
    // implicitly unmaps, so dedicated memory needs no vkUnmapMemory.
    const VkDevice device = m_context.device();
    for (const auto& pool : m_pools) {
        for (const auto& block : pool->blocks) {
            if (block->mapped != nullptr) vkUnmapMemory(device, block->memory);
            vkFreeMemory(device, block->memory, nullptr);
        }
    }
    m_pools.clear();
    for (const VkDeviceMemory memory : m_dedicated) {
        if (memory != VK_NULL_HANDLE)
            vkFreeMemory(device, memory, nullptr);
    }
    m_dedicated.clear();
    m_freeDedicatedSlots.clear();
}

MemoryAllocation DeviceAllocator::allocate(const VkMemoryRequirements& requirements,
                                           MemoryUsage usage, ResourceKind kind, bool dedicated) {
    TV_ASSERT(requirements.size > 0, "zero-sized allocation");
    const VkDevice device = m_context.device();

    const VkPhysicalDeviceMemoryProperties& props = m_memoryProperties;
    const uint32_t type = selectMemoryType(props, requirements.memoryTypeBits, usage);
    const VkMemoryType& memType = props.memoryTypes[type];
    const bool hostVisible = (memType.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
    const bool exposePointer = usage != MemoryUsage::GpuOnly; // header: mapped only for Upload/Readback
    const VkDeviceSize blockSize = blockSizeFor(props.memoryHeaps[memType.heapIndex].size, m_blockSize);
    const VkDeviceSize size = requirements.size;
    const VkDeviceSize alignment = std::max<VkDeviceSize>(requirements.alignment, 1);
    const char* kname = kindName(kind);

    if (dedicated || size > blockSize / 2) {
        const VkDeviceMemory memory = allocateDeviceMemory(m_context, type, size, m_stats);
        char name[96];
        std::snprintf(name, sizeof name, "tv dedicated %u/%s/%u", type, kname, m_dedicatedSerial++);
        m_context.setDebugName(VK_OBJECT_TYPE_DEVICE_MEMORY, memory, name);

        void* mapped = nullptr;
        if (hostVisible) TV_VK_CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));

        uint32_t slot = 0;
        if (!m_freeDedicatedSlots.empty()) {
            slot = m_freeDedicatedSlots.back();
            m_freeDedicatedSlots.pop_back();
            m_dedicated[slot] = memory;
        } else {
            slot = static_cast<uint32_t>(m_dedicated.size());
            m_dedicated.push_back(memory);
        }

        const bool deviceLocal = (props.memoryHeaps[memType.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        m_stats.reservedBytes += size;
        if (deviceLocal)
            m_stats.deviceLocalReservedBytes += size;
        m_stats.usedBytes += size;
        m_stats.allocationCount += 1;
        m_stats.dedicatedCount += 1;

        MemoryAllocation result;
        result.memory = memory;
        result.offset = 0;
        result.size = size;
        result.mapped = exposePointer ? mapped : nullptr;
        result.block = slot;
        result.dedicated = true;
        result.deviceLocal = deviceLocal;
        return result;
    }

    uint32_t poolIndex = kNoPool;
    for (uint32_t i = 0; i < m_pools.size(); ++i) {
        if (m_pools[i]->memoryType == type && m_pools[i]->kind == kind) {
            poolIndex = i;
            break;
        }
    }
    if (poolIndex == kNoPool) {
        auto pool = std::make_unique<Pool>();
        pool->memoryType = type;
        pool->kind = kind;
        m_pools.push_back(std::move(pool));
        poolIndex = static_cast<uint32_t>(m_pools.size() - 1);
    }
    Pool& pool = *m_pools[poolIndex];

    const auto commit = [&](uint32_t blockIndex, Block& block, const Tlsf::Allocation& sub) {
        MemoryAllocation result;
        result.memory = block.memory;
        result.offset = sub.offset;
        result.size = size;
        result.mapped = (exposePointer && block.mapped != nullptr)
                            ? static_cast<uint8_t*>(block.mapped) + sub.offset
                            : nullptr;
        result.pool = poolIndex;
        result.block = blockIndex;
        result.sub = sub;
        result.dedicated = false;
        result.deviceLocal = (props.memoryHeaps[memType.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        m_stats.usedBytes += size;
        m_stats.allocationCount += 1;
        return result;
    };

    for (uint32_t b = 0; b < pool.blocks.size(); ++b) {
        Block& block = *pool.blocks[b];
        const Tlsf::Allocation sub = block.tlsf.allocate(size, alignment);
        if (sub) return commit(b, block, sub);
    }

    // No existing block fits: open a new one.
    const uint32_t blockIndex = static_cast<uint32_t>(pool.blocks.size());
    const VkDeviceMemory memory = allocateDeviceMemory(m_context, type, blockSize, m_stats);
    char name[96];
    std::snprintf(name, sizeof name, "tv block %u/%s/%u", type, kname, blockIndex);
    m_context.setDebugName(VK_OBJECT_TYPE_DEVICE_MEMORY, memory, name);

    void* mapped = nullptr;
    if (hostVisible) TV_VK_CHECK(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));

    pool.blocks.push_back(std::make_unique<Block>(Block{memory, blockSize, mapped, Tlsf(blockSize)}));
    m_stats.reservedBytes += blockSize;
    if ((props.memoryHeaps[memType.heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
        m_stats.deviceLocalReservedBytes += blockSize;
    m_stats.blockCount += 1;

    Block& block = *pool.blocks.back();
    const Tlsf::Allocation sub = block.tlsf.allocate(size, alignment);
    if (!sub)
        TV_FATAL("allocation of %" PRIu64 " bytes (alignment %" PRIu64 ") does not fit a fresh "
                 "%" PRIu64 " byte block",
                 size, alignment, blockSize);
    return commit(blockIndex, block, sub);
}

void DeviceAllocator::free(MemoryAllocation& allocation) {
    if (!allocation) {
        allocation = {};
        return;
    }

    if (allocation.dedicated) {
        // vkFreeMemory implicitly unmaps, so no vkUnmapMemory is needed here.
        TV_ASSERT(allocation.block < m_dedicated.size() &&
                      m_dedicated[allocation.block] == allocation.memory,
                  "stale dedicated allocation slot %u", allocation.block);
        vkFreeMemory(m_context.device(), allocation.memory, nullptr);
        m_dedicated[allocation.block] = VK_NULL_HANDLE;
        m_freeDedicatedSlots.push_back(allocation.block);
        m_stats.reservedBytes -= allocation.size;
        if (allocation.deviceLocal)
            m_stats.deviceLocalReservedBytes -= allocation.size;
        m_stats.dedicatedCount -= 1;
    } else {
        TV_ASSERT(allocation.pool < m_pools.size(), "stale pool index %u", allocation.pool);
        Pool& pool = *m_pools[allocation.pool];
        TV_ASSERT(allocation.block < pool.blocks.size(), "stale block index %u", allocation.block);
        pool.blocks[allocation.block]->tlsf.free(allocation.sub);
    }

    m_stats.usedBytes -= allocation.size;
    m_stats.allocationCount -= 1;
    allocation = {};
}

MemoryStats DeviceAllocator::stats() const {
    return m_stats;
}

VkDeviceSize DeviceAllocator::deviceLocalHeapBytes() const {
    VkDeviceSize best = 0;
    for (uint32_t i = 0; i < m_memoryProperties.memoryHeapCount; ++i)
        if ((m_memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
            best = std::max(best, m_memoryProperties.memoryHeaps[i].size);
    return best;
}

VkDeviceSize DeviceAllocator::largestHeapBytes() const {
    VkDeviceSize best = 0;
    for (uint32_t i = 0; i < m_memoryProperties.memoryHeapCount; ++i)
        best = std::max(best, m_memoryProperties.memoryHeaps[i].size);
    return best;
}

} // namespace tv
