#pragma once
// Allocates contiguous runs of 1..64 elements in an index space that only grows (the owner
// keeps a std::vector sized to highWater()). Freed runs go to an exact-size free list and are
// reused for requests of the same size (newest first); otherwise new runs are appended at the
// high-water mark. No coalescing: the tree compacts by rebuilding.
#include <cstdint>
#include <vector>

namespace tv::voxel {

class RunAllocator {
public:
    static constexpr uint32_t kMaxRun = 64;

    // Index 0 may be reserved by the owner by calling reserve(n) once before any allocation.
    void reserve(uint32_t count); // advances highWater by count (never reused)
    uint32_t allocate(uint32_t count); // 1 <= count <= kMaxRun; returns first index
    void free(uint32_t first, uint32_t count);
    void clear(); // forget everything; highWater back to 0

    // For validation: for every free run, checks it lies in [0, highWater) and that marks[i]
    // is 0 for each of its slots, then sets marks[i] = 1. Returns false (with TV_LOG_ERROR) on
    // the first slot that is out of range or already marked (live, or free twice).
    // marks.size() must be >= highWater().
    bool markFree(std::vector<uint8_t>& marks) const;

    uint32_t highWater() const { return m_highWater; }
    uint64_t freeElements() const { return m_freeElements; }

private:
    uint32_t m_highWater = 0;
    uint64_t m_freeElements = 0;
    std::vector<uint32_t> m_free[kMaxRun + 1]; // m_free[n]: first indices of free runs of length n
};

} // namespace tv::voxel
