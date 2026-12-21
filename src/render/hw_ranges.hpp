#pragma once
// Best-fit range sub-allocator over an abstract, growable range [0, capacity) of units (the
// hardware scene's prims buffer: one unit = one GpuHwPrim). It hands out offsets only; free
// blocks are kept in an offset-ordered map and coalesced with their neighbours on free.
// Growing appends [capacity, newCapacity) as free space (offsets already handed out stay
// valid, so a grown buffer needs no relocation). Not thread-safe.
// Best fit (the smallest free block that holds the request, the lowest offset among equals) keeps the
// large blocks for the large requests; first fit fragmented a churning workload noticeably more
// (tests/hw_ranges_test.cpp measures capacity against the peak used).
#include <cstdint>
#include <iterator>
#include <map>

#include "core/log.hpp"

namespace tv {

class RangeAllocator {
public:
    static constexpr uint64_t kInvalid = ~uint64_t(0);

    uint64_t capacity() const { return m_capacity; }
    uint64_t usedUnits() const { return m_used; }
    uint64_t freeBlockCount() const { return m_free.size(); }
    uint64_t largestFreeBlock() const {
        uint64_t best = 0;
        for (const auto& [offset, size] : m_free) best = size > best ? size : best;
        return best;
    }

    // Extends the range to newCapacity (> capacity; ignored otherwise). The new tail merges with a
    // free block that ends at the old capacity.
    void grow(uint64_t newCapacity) {
        if (newCapacity <= m_capacity) return;
        insertFree(m_capacity, newCapacity - m_capacity);
        m_capacity = newCapacity;
    }

    // The smallest free block of at least `size` units (size > 0); kInvalid when none is large enough.
    uint64_t allocate(uint64_t size) {
        if (size == 0) return kInvalid;
        auto best = m_free.end();
        for (auto it = m_free.begin(); it != m_free.end(); ++it) {
            if (it->second < size) continue;
            if (best == m_free.end() || it->second < best->second) best = it;
            if (it->second == size) break; // exact fit
        }
        if (best == m_free.end()) return kInvalid;
        const uint64_t offset = best->first;
        const uint64_t rest = best->second - size;
        m_free.erase(best);
        if (rest > 0) m_free.emplace(offset + size, rest);
        m_used += size;
        return offset;
    }

    // Returns [offset, offset + size) (an allocation made by allocate) to the free space.
    void free(uint64_t offset, uint64_t size) {
        if (size == 0) return;
        // Cheap double-free / overlap check: inside the range and clear of both neighbouring free blocks.
        TV_ASSERT(offset + size <= m_capacity && size <= m_used, "RangeAllocator::free: [%llu, +%llu) outside the range",
                  static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size));
        const auto next = m_free.lower_bound(offset);
        TV_ASSERT(next == m_free.end() || offset + size <= next->first,
                  "RangeAllocator::free: [%llu, +%llu) overlaps a free block (double free)",
                  static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size));
        TV_ASSERT(next == m_free.begin() || std::prev(next)->first + std::prev(next)->second <= offset,
                  "RangeAllocator::free: [%llu, +%llu) overlaps a free block (double free)",
                  static_cast<unsigned long long>(offset), static_cast<unsigned long long>(size));
        m_used -= size;
        insertFree(offset, size);
    }

private:
    void insertFree(uint64_t offset, uint64_t size) {
        auto next = m_free.lower_bound(offset);
        if (next != m_free.end() && offset + size == next->first) { // merge with the following block
            size += next->second;
            next = m_free.erase(next);
        }
        if (next != m_free.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) { // merge with the preceding block
                prev->second += size;
                return;
            }
        }
        m_free.emplace(offset, size);
    }

    uint64_t m_capacity = 0;
    uint64_t m_used = 0;
    std::map<uint64_t, uint64_t> m_free; // offset -> size, disjoint and never adjacent
};

} // namespace tv
