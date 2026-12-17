#pragma once
// Two-Level Segregated Fit allocator over an abstract range [0, capacity).
// It hands out offsets only; the bytes it manages live elsewhere (GPU memory), so all
// metadata is kept in CPU-side node arrays. O(1) allocate and free. Not thread-safe.
#include <cstdint>
#include <vector>

namespace tv {

class Tlsf {
public:
    static constexpr uint64_t kInvalidOffset = ~uint64_t(0);
    static constexpr uint32_t kInvalidNode = ~uint32_t(0);
    // Smallest block managed; requests are rounded up to a multiple of this.
    static constexpr uint64_t kMinBlockSize = 256;

    struct Allocation {
        uint64_t offset = kInvalidOffset; // aligned offset of the allocation
        uint64_t size = 0;                // requested size
        uint32_t node = kInvalidNode;     // internal; pass the whole Allocation back to free()
        explicit operator bool() const { return node != kInvalidNode; }
    };

    // capacity > 0 and a multiple of kMinBlockSize (asserted). Capacities up to 2^48 must work.
    // Because every block offset is then a multiple of kMinBlockSize, an allocation with
    // alignment <= kMinBlockSize needs no padding, and larger alignments need at most
    // alignment - kMinBlockSize bytes of padding: the good-fit search adds exactly that.
    explicit Tlsf(uint64_t capacity);
    Tlsf(const Tlsf&) = delete;
    Tlsf& operator=(const Tlsf&) = delete;
    Tlsf(Tlsf&&) noexcept = default;
    Tlsf& operator=(Tlsf&&) noexcept = default;

    // size > 0; alignment is a power of two (1 is allowed). Returns an invalid Allocation
    // (operator bool false) when no free block can satisfy the request. Alignment padding
    // in front of the allocation is returned to the free lists when it is at least
    // kMinBlockSize, otherwise it is absorbed into the allocated block.
    Allocation allocate(uint64_t size, uint64_t alignment);
    // Frees and coalesces with free physical neighbours. Freeing an invalid Allocation is a no-op.
    void free(const Allocation& allocation);

    uint64_t capacity() const { return m_capacity; }
    uint64_t usedBytes() const { return m_usedBytes; } // sum of allocated block sizes
    uint32_t allocationCount() const { return m_allocationCount; }
    uint64_t largestFreeBlock() const;
    bool empty() const { return m_allocationCount == 0; }

    // Walks every block and checks the invariants: physical blocks tile [0, capacity)
    // exactly, no two adjacent free blocks, every free block is in the right list and the
    // bitmaps match the lists, usedBytes/allocationCount agree. Logs the first problem
    // via TV_LOG_ERROR and returns false; true when consistent.
    bool validate() const;

private:
    struct Node {
        uint64_t offset = 0;
        uint64_t size = 0;
        uint32_t prevPhys = kInvalidNode, nextPhys = kInvalidNode; // physical neighbours
        uint32_t prevFree = kInvalidNode, nextFree = kInvalidNode; // free-list links (free blocks)
        bool free = false;
    };
    // Implementation-defined helpers and level/bitmap storage go in the .cpp or below.
    static constexpr uint32_t kSecondLevelBits = 5; // 32 sub-lists per first level
    static constexpr uint32_t kFirstLevelCount = 64;

    uint64_t m_capacity = 0;
    uint64_t m_usedBytes = 0;
    uint32_t m_allocationCount = 0;
    std::vector<Node> m_nodes;
    std::vector<uint32_t> m_unusedNodes; // recycled node indices
    uint64_t m_firstLevelBitmap = 0;
    uint32_t m_secondLevelBitmap[kFirstLevelCount] = {};
    uint32_t m_freeHeads[kFirstLevelCount][1u << kSecondLevelBits];
};

} // namespace tv
