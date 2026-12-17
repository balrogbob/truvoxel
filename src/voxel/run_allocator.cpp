#include "voxel/run_allocator.hpp"

#include <cstdint>

#include "core/log.hpp"

namespace tv::voxel {

void RunAllocator::reserve(uint32_t count) {
    TV_ASSERT(uint64_t{m_highWater} + count <= UINT32_MAX, "highWater=%u count=%u", m_highWater,
              count);
    m_highWater += count;
}

uint32_t RunAllocator::allocate(uint32_t count) {
    TV_ASSERT(count >= 1 && count <= kMaxRun, "count=%u", count);

    std::vector<uint32_t>& list = m_free[count];
    if (!list.empty()) {
        const uint32_t first = list.back();
        list.pop_back();
        m_freeElements -= count;
        return first;
    }

    TV_ASSERT(uint64_t{m_highWater} + count <= UINT32_MAX, "highWater=%u count=%u", m_highWater,
              count);
    const uint32_t first = m_highWater;
    m_highWater += count;
    return first;
}

void RunAllocator::free(uint32_t first, uint32_t count) {
    TV_ASSERT(count >= 1 && count <= kMaxRun, "count=%u", count);
    TV_ASSERT(uint64_t{first} + count <= m_highWater, "first=%u count=%u highWater=%u", first,
              count, m_highWater);

    m_free[count].push_back(first);
    m_freeElements += count;
}

bool RunAllocator::markFree(std::vector<uint8_t>& marks) const {
    TV_ASSERT(marks.size() >= m_highWater, "marks=%llu highWater=%u",
              static_cast<unsigned long long>(marks.size()), m_highWater);
    for (uint32_t count = 1; count <= kMaxRun; ++count) {
        for (const uint32_t first : m_free[count]) {
            if (uint64_t{first} + count > m_highWater) {
                TV_LOG_ERROR("RunAllocator::markFree: free run [%u,+%u) outside highWater %u",
                             first, count, m_highWater);
                return false;
            }
            for (uint32_t i = first; i < first + count; ++i) {
                if (marks[i] != 0) {
                    TV_LOG_ERROR("RunAllocator::markFree: slot %u is free but already marked "
                                 "(live, or freed twice)",
                                 i);
                    return false;
                }
                marks[i] = uint8_t{1};
            }
        }
    }
    return true;
}

void RunAllocator::clear() {
    m_highWater = 0;
    m_freeElements = 0;
    for (std::vector<uint32_t>& list : m_free)
        list.clear();
}

} // namespace tv::voxel
