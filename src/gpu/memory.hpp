#pragma once
// Device memory suballocator: one TLSF per 256 MiB (default) VkDeviceMemory block.
#include <cstdint>
#include <memory>
#include <vector>

#include "core/tlsf.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;

// Memory type choice (lowest index within the best preference tier wins):
//   GpuOnly:  DEVICE_LOCAL without HOST_VISIBLE > DEVICE_LOCAL > any allowed type
//   Upload:   HOST_VISIBLE|HOST_COHERENT, not DEVICE_LOCAL, not HOST_CACHED > not DEVICE_LOCAL
//             > any HOST_VISIBLE|HOST_COHERENT  (keeps the small BAR heap free)
//   Readback: HOST_VISIBLE|HOST_COHERENT|HOST_CACHED, not DEVICE_LOCAL
//             > HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (any DEVICE_LOCAL)
//             > any HOST_VISIBLE|HOST_COHERENT (HOST_COHERENT is required by every tier)
enum class MemoryUsage : uint8_t {
    GpuOnly,  // device-local, not CPU-visible
    Upload,   // persistently mapped; CPU writes, GPU reads
    Readback, // persistently mapped; GPU writes, CPU reads
};

// Linear resources (buffers, linear images) and optimal-tiling images never share a
// block, which removes every bufferImageGranularity concern.
enum class ResourceKind : uint8_t { Linear, Optimal };

struct MemoryAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0; // bind offset within memory
    VkDeviceSize size = 0;
    void* mapped = nullptr; // host pointer to offset, for Upload/Readback; else nullptr

    // Internal bookkeeping for free(). For dedicated allocations `block` is the slot in the
    // allocator's dedicated list.
    uint32_t pool = ~0u;
    uint32_t block = ~0u;
    Tlsf::Allocation sub{};
    bool dedicated = false;
    bool deviceLocal = false; // the memory type's heap is DEVICE_LOCAL (for MemoryStats::deviceLocalReservedBytes)

    explicit operator bool() const { return memory != VK_NULL_HANDLE; }
};

struct MemoryStats {
    VkDeviceSize reservedBytes = 0; // total VkDeviceMemory allocated (blocks + dedicated)
    VkDeviceSize usedBytes = 0;     // requested bytes handed out (excludes TLSF rounding/padding)
    uint32_t blockCount = 0;
    uint32_t allocationCount = 0;   // live allocations including dedicated
    uint32_t dedicatedCount = 0;
    VkDeviceSize deviceLocalReservedBytes = 0; // the part of reservedBytes in DEVICE_LOCAL heaps (M14d)
};

// Every VkDeviceMemory is allocated with VkMemoryAllocateFlagsInfo DEVICE_ADDRESS_BIT so
// any buffer may use a device address. Host-visible blocks are mapped once at creation.
// A request goes to a dedicated VkDeviceMemory when `dedicated` is true or its size is
// larger than blockSize / 2. The block size is clamped to heapSize / 8 for small heaps.
// Empty blocks are kept (no shrinking in M1). Out of device memory is fatal.
class DeviceAllocator {
public:
    explicit DeviceAllocator(const Context& context, VkDeviceSize blockSize = VkDeviceSize(256) << 20);
    // Logs TV_LOG_ERROR with the count if allocations leak, then frees all memory, including
    // leaked dedicated allocations.
    ~DeviceAllocator();
    DeviceAllocator(const DeviceAllocator&) = delete;
    DeviceAllocator& operator=(const DeviceAllocator&) = delete;

    MemoryAllocation allocate(const VkMemoryRequirements& requirements, MemoryUsage usage,
                              ResourceKind kind, bool dedicated = false);
    // Frees and resets `allocation` to default. No-op on an empty allocation.
    void free(MemoryAllocation& allocation);

    MemoryStats stats() const;
    // Size of the largest DEVICE_LOCAL memory heap (M14d: the stream budget's default is a fraction of it).
    VkDeviceSize deviceLocalHeapBytes() const;
    // Size of the largest memory heap of any kind (the budget's basis on integrated GPUs).
    VkDeviceSize largestHeapBytes() const;

private:
    struct Block;
    struct Pool;
    const Context& m_context;
    VkDeviceSize m_blockSize;
    VkPhysicalDeviceMemoryProperties m_memoryProperties{}; // queried once in the constructor
    std::vector<std::unique_ptr<Pool>> m_pools; // one per (memory type index, ResourceKind)
    std::vector<VkDeviceMemory> m_dedicated;    // live dedicated memory; VK_NULL_HANDLE = free slot
    std::vector<uint32_t> m_freeDedicatedSlots;
    uint32_t m_dedicatedSerial = 0;             // monotonic, for debug names
    MemoryStats m_stats{};
};

} // namespace tv
