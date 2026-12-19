#include "core/tlsf.hpp"

#include <algorithm>
#include <bit>

#include "core/log.hpp"

// Size classes
// ------------
// Sizes below kSmallLimit (= kMinBlockSize * 2^kSlBits = 8 KiB) map linearly into first
// level 0: second level index = size / kMinBlockSize (0..31), so each sub-list is one
// 256-byte step wide. Larger sizes use the classic TLSF mapping: first level = floor(log2),
// second level = the kSlBits bits right below the leading one (32 sub-lists per level).
//
// Searching uses the rounded-up mapping (mapSearch): the requested size is increased by the
// granularity of its own sub-list before mapping, so every block in the returned list and
// above is at least the requested size (good fit, O(1) with two bit scans).
//
// The Node container type is private to Tlsf, so the list operations are templates that take
// the members as parameters; they can then be called from member functions only.

namespace tv {
namespace {

// Mirror of Tlsf's private constants; checked against them in the constructor.
constexpr uint32_t kSlBits = 5;
constexpr uint32_t kSlCount = 1u << kSlBits;
constexpr uint32_t kFlCount = 64;
constexpr uint64_t kMinBlock = Tlsf::kMinBlockSize;
constexpr uint64_t kSmallLimit = kMinBlock << kSlBits;
constexpr uint32_t kNone = Tlsf::kInvalidNode;

using Heads = uint32_t[kFlCount][kSlCount];
using SlBits = uint32_t[kFlCount];

struct ListIndex {
    uint32_t fl;
    uint32_t sl;
};

// List that a block of exactly `size` belongs to (floor mapping).
ListIndex mapInsert(uint64_t size) {
    if (size < kSmallLimit)
        return {0u, static_cast<uint32_t>(size / kMinBlock)};
    const uint32_t fl = static_cast<uint32_t>(std::bit_width(size)) - 1u;
    const uint32_t sl = static_cast<uint32_t>(size >> (fl - kSlBits)) & (kSlCount - 1u);
    return {fl, sl};
}

// First list whose every block is at least `size` bytes (round-up mapping).
ListIndex mapSearch(uint64_t size) {
    if (size < kSmallLimit)
        return mapInsert(size + kMinBlock - 1);
    const uint32_t fl = static_cast<uint32_t>(std::bit_width(size)) - 1u;
    return mapInsert(size + ((uint64_t{1} << (fl - kSlBits)) - 1));
}

uint64_t alignUp(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}
// Lowest non-empty list at or above `start`; kNone when there is none.
uint32_t findSuitable(const Heads& heads, uint64_t flBits, const SlBits& slBits, ListIndex start) {
    uint32_t fl = start.fl;
    uint32_t slMask = slBits[fl] & (~uint32_t{0} << start.sl);
    if (slMask == 0) {
        if (fl + 1 >= kFlCount)
            return kNone;
        const uint64_t higher = flBits & (~uint64_t{0} << (fl + 1));
        if (higher == 0)
            return kNone;
        fl = static_cast<uint32_t>(std::countr_zero(higher));
        slMask = slBits[fl];
    }
    const auto sl = static_cast<uint32_t>(std::countr_zero(slMask));
    return heads[fl][sl];
}

// First block in one list that still fits `blockSize` bytes once its start is aligned. Used as
// a second chance when the good-fit search found nothing: the list may hold blocks smaller
// than the good-fit bound that do fit after alignment padding.
template <typename Nodes>
uint32_t findFitInList(const Nodes& nodes, const Heads& heads, ListIndex l, uint64_t blockSize,
                       uint64_t alignment) {
    for (uint32_t n = heads[l.fl][l.sl]; n != kNone; n = nodes[n].nextFree) {
        const uint64_t blockEnd = nodes[n].offset + nodes[n].size;
        if (alignUp(nodes[n].offset, alignment) + blockSize <= blockEnd)
            return n;
    }
    return kNone;
}

template <typename Nodes>
void insertFree(Nodes& nodes, Heads& heads, uint64_t& flBits, SlBits& slBits, uint32_t idx) {
    const ListIndex l = mapInsert(nodes[idx].size);
    const uint32_t head = heads[l.fl][l.sl];
    nodes[idx].free = true;
    nodes[idx].prevFree = kNone;
    nodes[idx].nextFree = head;
    if (head != kNone)
        nodes[head].prevFree = idx;
    heads[l.fl][l.sl] = idx;
    flBits |= uint64_t{1} << l.fl;
    slBits[l.fl] |= uint32_t{1} << l.sl;
}

// Unlinks a free block from its list. Must be called while its size is still the one it was
// inserted with.
template <typename Nodes>
void removeFree(Nodes& nodes, Heads& heads, uint64_t& flBits, SlBits& slBits, uint32_t idx) {
    const ListIndex l = mapInsert(nodes[idx].size);
    const uint32_t prev = nodes[idx].prevFree;
    const uint32_t next = nodes[idx].nextFree;
    if (prev != kNone)
        nodes[prev].nextFree = next;
    else
        heads[l.fl][l.sl] = next;
    if (next != kNone)
        nodes[next].prevFree = prev;
    if (heads[l.fl][l.sl] == kNone) {
        slBits[l.fl] &= ~(uint32_t{1} << l.sl);
        if (slBits[l.fl] == 0)
            flBits &= ~(uint64_t{1} << l.fl);
    }
    nodes[idx].free = false;
    nodes[idx].prevFree = kNone;
    nodes[idx].nextFree = kNone;
}

template <typename Nodes>
uint32_t allocateNode(Nodes& nodes, std::vector<uint32_t>& unused) {
    if (!unused.empty()) {
        const uint32_t idx = unused.back();
        unused.pop_back();
        return idx;
    }
    TV_ASSERT(nodes.size() < kNone, "tlsf node index space exhausted");
    nodes.emplace_back();
    return static_cast<uint32_t>(nodes.size() - 1);
}

template <typename Nodes>
void releaseNode(Nodes& nodes, std::vector<uint32_t>& unused, uint32_t idx) {
    nodes[idx] = {}; // size 0 marks the slot as unused for validate()
    unused.push_back(idx);
}

// Splits physical block `idx` after its first `firstSize` bytes. The new block (returned,
// not in any free list, marked allocated) takes the rest. Neighbours' links are updated.
template <typename Nodes>
uint32_t splitAt(Nodes& nodes, std::vector<uint32_t>& unused, uint32_t idx, uint64_t firstSize) {
    const uint32_t rest = allocateNode(nodes, unused);
    nodes[rest].offset = nodes[idx].offset + firstSize;
    nodes[rest].size = nodes[idx].size - firstSize;
    nodes[rest].prevPhys = idx;
    nodes[rest].nextPhys = nodes[idx].nextPhys;
    nodes[rest].free = false;
    if (nodes[idx].nextPhys != kNone)
        nodes[nodes[idx].nextPhys].prevPhys = rest;
    nodes[idx].nextPhys = rest;
    nodes[idx].size = firstSize;
    return rest;
}

} // namespace

Tlsf::Tlsf(uint64_t capacity) : m_capacity(capacity) {
    static_assert(kSlBits == kSecondLevelBits && kFlCount == kFirstLevelCount,
                  "tlsf.cpp constants must match tlsf.hpp");
    TV_ASSERT(capacity > 0 && capacity % kMinBlockSize == 0,
              "tlsf capacity must be a positive multiple of %llu",
              static_cast<unsigned long long>(kMinBlockSize));
    for (auto& row : m_freeHeads)
        for (uint32_t& head : row)
            head = kInvalidNode;
    const uint32_t idx = allocateNode(m_nodes, m_unusedNodes);
    m_nodes[idx].offset = 0;
    m_nodes[idx].size = capacity;
    insertFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, idx);
}

Tlsf::Allocation Tlsf::allocate(uint64_t size, uint64_t alignment) {
    TV_ASSERT(size > 0, "tlsf allocation size must be > 0");
    TV_ASSERT(alignment > 0 && (alignment & (alignment - 1)) == 0,
              "tlsf alignment must be a power of two");

    Allocation result;
    if (size > m_capacity)
        return result;
    const uint64_t blockSize = alignUp(size, kMinBlockSize);
    // Every free block starts at a multiple of kMinBlockSize, so its front padding for `alignment`
    // is at most alignment - kMinBlockSize (none when alignment <= kMinBlockSize). A block of
    // blockSize + that many bytes therefore always holds the aligned request.
    const uint64_t padMax = alignment > kMinBlockSize ? alignment - kMinBlockSize : 0;
    const uint64_t searchSize = blockSize + padMax;
    if (searchSize > m_capacity)
        return result;
    uint32_t node = findSuitable(m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap,
                                 mapSearch(searchSize));
    if (node == kInvalidNode && alignment > kMinBlockSize) {
        // Second chance: blocks in the list that contains blockSize may be smaller than
        // searchSize but still fit once their start is aligned.
        node = findFitInList(m_nodes, m_freeHeads, mapInsert(blockSize), blockSize, alignment);
    }
    if (node == kInvalidNode)
        return result;
    removeFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, node);

    uint32_t cur = node;
    const uint64_t blockOffset = m_nodes[cur].offset;
    const uint64_t alignedOffset = alignUp(blockOffset, alignment);
    const uint64_t padding = alignedOffset - blockOffset; // 0 or >= kMinBlockSize
    if (padding >= kMinBlockSize) {
        // Front padding becomes its own free block; the allocation starts at alignedOffset.
        const uint32_t rest = splitAt(m_nodes, m_unusedNodes, cur, padding);
        insertFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, cur);
        cur = rest;
    }
    // Otherwise (padding < kMinBlockSize) the padding stays inside the allocated block.

    const uint64_t allocEnd = alignedOffset + blockSize;
    const uint64_t blockEnd = m_nodes[cur].offset + m_nodes[cur].size;
    TV_ASSERT(allocEnd <= blockEnd, "tlsf search returned a block that is too small");
    if (blockEnd - allocEnd >= kMinBlockSize) {
        const uint32_t tail = splitAt(m_nodes, m_unusedNodes, cur, allocEnd - m_nodes[cur].offset);
        insertFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, tail);
    }

    m_usedBytes += m_nodes[cur].size;
    ++m_allocationCount;
    result.offset = alignedOffset;
    result.size = size;
    result.node = cur;
    return result;
}

void Tlsf::free(const Allocation& allocation) {
    if (!allocation)
        return;
    TV_ASSERT(allocation.node < m_nodes.size(), "tlsf free: node out of range");
    uint32_t cur = allocation.node;
    TV_ASSERT(!m_nodes[cur].free && m_nodes[cur].size > 0, "tlsf free: double free or stale allocation");

    m_usedBytes -= m_nodes[cur].size;
    --m_allocationCount;

    const uint32_t prev = m_nodes[cur].prevPhys;
    if (prev != kInvalidNode && m_nodes[prev].free) {
        removeFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, prev);
        const uint32_t afterCur = m_nodes[cur].nextPhys;
        m_nodes[prev].size += m_nodes[cur].size;
        m_nodes[prev].nextPhys = afterCur;
        if (afterCur != kInvalidNode)
            m_nodes[afterCur].prevPhys = prev;
        releaseNode(m_nodes, m_unusedNodes, cur);
        cur = prev;
    }

    const uint32_t next = m_nodes[cur].nextPhys;
    if (next != kInvalidNode && m_nodes[next].free) {
        removeFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, next);
        const uint32_t afterNext = m_nodes[next].nextPhys;
        m_nodes[cur].size += m_nodes[next].size;
        m_nodes[cur].nextPhys = afterNext;
        if (afterNext != kInvalidNode)
            m_nodes[afterNext].prevPhys = cur;
        releaseNode(m_nodes, m_unusedNodes, next);
    }

    insertFree(m_nodes, m_freeHeads, m_firstLevelBitmap, m_secondLevelBitmap, cur);
}

uint64_t Tlsf::largestFreeBlock() const {
    if (m_firstLevelBitmap == 0)
        return 0;
    // Every block in a higher list is larger than every block in a lower one, so the largest
    // free block is in the highest non-empty list.
    const auto fl = static_cast<uint32_t>(std::bit_width(m_firstLevelBitmap)) - 1u;
    const auto sl = static_cast<uint32_t>(std::bit_width(m_secondLevelBitmap[fl])) - 1u;
    uint64_t best = 0;
    for (uint32_t n = m_freeHeads[fl][sl]; n != kInvalidNode; n = m_nodes[n].nextFree)
        best = std::max(best, m_nodes[n].size);
    return best;
}

bool Tlsf::validate() const {
#define TLSF_EXPECT(cond, ...)                                                             \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            TV_LOG_ERROR("tlsf validate: " __VA_ARGS__);                                   \
            return false;                                                                  \
        }                                                                                  \
    } while (0)

    const auto nodeCount = static_cast<uint32_t>(m_nodes.size());

    // Free lists: bitmaps agree with heads, links are consistent, each block is in its list.
    uint64_t listedFree = 0;
    for (uint32_t fl = 0; fl < kFlCount; ++fl) {
        const bool flBit = ((m_firstLevelBitmap >> fl) & 1u) != 0;
        TLSF_EXPECT(flBit == (m_secondLevelBitmap[fl] != 0),
                    "first-level bit %u disagrees with its second-level bitmap", fl);
        for (uint32_t sl = 0; sl < kSlCount; ++sl) {
            const uint32_t head = m_freeHeads[fl][sl];
            const bool slBit = ((m_secondLevelBitmap[fl] >> sl) & 1u) != 0;
            TLSF_EXPECT(slBit == (head != kInvalidNode),
                        "second-level bit [%u][%u] disagrees with list head", fl, sl);
            uint32_t prev = kInvalidNode;
            uint32_t steps = 0;
            for (uint32_t n = head; n != kInvalidNode; n = m_nodes[n].nextFree) {
                TLSF_EXPECT(n < nodeCount && ++steps <= nodeCount, "free list [%u][%u] is corrupt",
                            fl, sl);
                const Node& node = m_nodes[n];
                TLSF_EXPECT(node.free, "block %u is in free list [%u][%u] but not marked free", n,
                            fl, sl);
                TLSF_EXPECT(node.prevFree == prev, "free list [%u][%u] has a broken back link", fl,
                            sl);
                const ListIndex l = mapInsert(node.size);
                TLSF_EXPECT(l.fl == fl && l.sl == sl,
                            "free block %u of size %llu is in the wrong list [%u][%u]", n,
                            static_cast<unsigned long long>(node.size), fl, sl);
                prev = n;
                ++listedFree;
            }
        }
    }

    // Physical chain: blocks tile [0, capacity) in order, no two adjacent free blocks.
    uint32_t start = kInvalidNode;
    for (uint32_t i = 0; i < nodeCount; ++i) {
        if (m_nodes[i].size > 0 && m_nodes[i].offset == 0) {
            start = i;
            break;
        }
    }
    TLSF_EXPECT(start != kInvalidNode, "no live block starts at offset 0");

    uint64_t expected = 0;
    uint64_t used = 0;
    uint32_t allocs = 0;
    uint64_t freePhysical = 0;
    uint32_t visited = 0;
    uint32_t lastPhys = kInvalidNode;
    bool lastWasFree = false;
    for (uint32_t n = start; n != kInvalidNode; n = m_nodes[n].nextPhys) {
        TLSF_EXPECT(n < nodeCount && ++visited <= nodeCount, "physical block chain is corrupt");
        const Node& node = m_nodes[n];
        TLSF_EXPECT(node.size > 0 && node.offset == expected,
                    "block %u starts at %llu, expected %llu", n,
                    static_cast<unsigned long long>(node.offset),
                    static_cast<unsigned long long>(expected));
        TLSF_EXPECT(node.prevPhys == lastPhys, "block %u has a broken prev link", n);
        TLSF_EXPECT(!(node.free && lastWasFree), "adjacent free blocks ending at %llu",
                    static_cast<unsigned long long>(node.offset));
        if (node.free) {
            ++freePhysical;
        } else {
            ++allocs;
            used += node.size;
        }
        lastWasFree = node.free;
        lastPhys = n;
        expected += node.size;
    }
    TLSF_EXPECT(expected == m_capacity, "blocks cover %llu bytes, capacity is %llu",
                static_cast<unsigned long long>(expected),
                static_cast<unsigned long long>(m_capacity));
    TLSF_EXPECT(visited == nodeCount - static_cast<uint32_t>(m_unusedNodes.size()),
                "%u blocks reachable, %u live nodes", visited,
                nodeCount - static_cast<uint32_t>(m_unusedNodes.size()));
    TLSF_EXPECT(freePhysical == listedFree, "%llu free blocks physically, %llu in lists",
                static_cast<unsigned long long>(freePhysical),
                static_cast<unsigned long long>(listedFree));
    TLSF_EXPECT(used == m_usedBytes, "usedBytes is %llu, blocks sum to %llu",
                static_cast<unsigned long long>(m_usedBytes),
                static_cast<unsigned long long>(used));
    TLSF_EXPECT(allocs == m_allocationCount, "allocationCount is %u, found %u", m_allocationCount,
                allocs);
    for (uint32_t idx : m_unusedNodes)
        TLSF_EXPECT(idx < nodeCount && m_nodes[idx].size == 0, "unused node %u is still in use", idx);

#undef TLSF_EXPECT
    return true;
}

} // namespace tv
