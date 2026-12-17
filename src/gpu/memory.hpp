#pragma once
// Device memory suballocator: one TLSF per 256 MiB (default) VkDeviceMemory block.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/tlsf.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;

enum class MemoryUsage : uint8_t {
    GpuOnly,  // DEVICE_LOCAL (falls back to any type the resource allows)
    Upload,   // HOST_VISIBLE | HOST_COHERENT, persistently mapped; CPU writes, GPU reads
    Readback, // HOST_VISIBLE | HOST_COHERENT, prefer HOST_CACHED; GPU writes, CPU reads
};

// Linear resources (buffers, linear images) and optimal-tiling images never share a
// block, which removes every bufferImageGranularity concern.
enum class ResourceKind : uint8_t { Linear, Optimal };

struct MemoryAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0; // bind offset within memory
    VkDeviceSize size = 0;
    void* mapped = nullptr; // host pointer to offset, for Upload/Readback; else nullptr

    // Internal bookkeeping for free().
    uint32_t pool = ~0u;
    uint32_t block = ~0u;
    Tlsf::Allocation sub{};
    bool dedicated = false;

    explicit operator bool() const { return memory != VK_NULL_HANDLE; }
};

struct MemoryStats {
    VkDeviceSize reservedBytes = 0; // total VkDeviceMemory allocated (blocks + dedicated)
    VkDeviceSize usedBytes = 0;     // bytes handed out
    uint32_t blockCount = 0;
    uint32_t allocationCount = 0;   // live allocations including dedicated
    uint32_t dedicatedCount = 0;
};

// Every VkDeviceMemory is allocated with VkMemoryAllocateFlagsInfo DEVICE_ADDRESS_BIT so
// any buffer may use a device address. Host-visible blocks are mapped once at creation.
// A request goes to a dedicated VkDeviceMemory when `dedicated` is true or its size is
// larger than blockSize / 2. The block size is clamped to heapSize / 8 for small heaps.
// Empty blocks are kept (no shrinking in M1). Out of device memory is fatal.
class DeviceAllocator {
public:
    explicit DeviceAllocator(const Context& context, VkDeviceSize blockSize = VkDeviceSize(256) << 20);
    ~DeviceAllocator(); // logs TV_LOG_ERROR with the count if allocations leak, then frees all memory
    DeviceAllocator(const DeviceAllocator&) = delete;
    DeviceAllocator& operator=(const DeviceAllocator&) = delete;

    MemoryAllocation allocate(const VkMemoryRequirements& requirements, MemoryUsage usage,
                              ResourceKind kind, bool dedicated = false);
    // Frees and resets `allocation` to default. No-op on an empty allocation.
    void free(MemoryAllocation& allocation);

    MemoryStats stats() const;

private:
    struct Block;
    struct Pool;
    const Context& m_context;
    VkDeviceSize m_blockSize;
    std::vector<std::unique_ptr<Pool>> m_pools; // one per (memory type index, ResourceKind)
    MemoryStats m_stats{};
};

} // namespace tv
