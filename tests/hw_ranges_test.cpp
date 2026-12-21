#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "render/hw_ranges.hpp"
#include "test.hpp"

namespace {
using tv::RangeAllocator;
}

TV_TEST(HwRangesAllocFreeCoalesce) {
    RangeAllocator a;
    TV_CHECK_EQ(a.allocate(1), RangeAllocator::kInvalid); // no capacity yet
    a.grow(100);
    TV_CHECK_EQ(a.capacity(), uint64_t{100});
    const uint64_t x = a.allocate(30), y = a.allocate(30), z = a.allocate(30);
    TV_CHECK_EQ(x, uint64_t{0});
    TV_CHECK_EQ(y, uint64_t{30});
    TV_CHECK_EQ(z, uint64_t{60});
    TV_CHECK_EQ(a.allocate(11), RangeAllocator::kInvalid); // 10 left
    TV_CHECK_EQ(a.usedUnits(), uint64_t{90});
    a.free(y, 30);
    TV_CHECK_EQ(a.allocate(31), RangeAllocator::kInvalid); // holes: 30 and 10
    a.free(x, 30);                                         // merges with y's hole: [0, 60)
    TV_CHECK_EQ(a.largestFreeBlock(), uint64_t{60});
    a.free(z, 30); // merges everything, including the tail: [0, 100)
    TV_CHECK_EQ(a.freeBlockCount(), uint64_t{1});
    TV_CHECK_EQ(a.largestFreeBlock(), uint64_t{100});
    TV_CHECK_EQ(a.usedUnits(), uint64_t{0});
}

TV_TEST(HwRangesGrowKeepsOffsets) {
    RangeAllocator a;
    a.grow(64);
    const uint64_t x = a.allocate(40);
    TV_CHECK_EQ(a.allocate(40), RangeAllocator::kInvalid);
    a.grow(128); // the tail [64, 128) joins the free block [40, 64)
    TV_CHECK_EQ(a.largestFreeBlock(), uint64_t{88});
    const uint64_t y = a.allocate(40);
    TV_CHECK_EQ(x, uint64_t{0});
    TV_CHECK_EQ(y, uint64_t{40});
    a.grow(10); // shrinking is ignored
    TV_CHECK_EQ(a.capacity(), uint64_t{128});
}

TV_TEST(HwRangesRandomNoOverlapNoLeak) {
    RangeAllocator a;
    a.grow(1000);
    std::mt19937 rng(7);
    struct Live {
        uint64_t offset, size;
    };
    std::vector<Live> live;
    for (int step = 0; step < 4000; ++step) {
        if (!live.empty() && rng() % 3 == 0) {
            const size_t i = rng() % live.size();
            a.free(live[i].offset, live[i].size);
            live[i] = live.back();
            live.pop_back();
        } else {
            const uint64_t size = 1 + rng() % 40;
            uint64_t offset = a.allocate(size);
            if (offset == RangeAllocator::kInvalid) {
                a.grow(a.capacity() + a.capacity() / 2);
                offset = a.allocate(size);
                TV_REQUIRE(offset != RangeAllocator::kInvalid);
            }
            for (const Live& l : live) TV_CHECK(offset + size <= l.offset || l.offset + l.size <= offset);
            TV_CHECK(offset + size <= a.capacity());
            live.push_back({offset, size});
        }
    }
    uint64_t total = 0;
    for (const Live& l : live) total += l.size;
    TV_CHECK_EQ(a.usedUnits(), total);
    for (const Live& l : live) a.free(l.offset, l.size);
    TV_CHECK_EQ(a.usedUnits(), uint64_t{0});
    TV_CHECK_EQ(a.freeBlockCount(), uint64_t{1}); // fully coalesced
    TV_CHECK_EQ(a.largestFreeBlock(), a.capacity());
}

namespace {
// A churn like HwScene's: `owners` ranges that are freed and reallocated with new sizes (a chunk's
// boxes change), owners come and go, and the buffer grows 1.5x when nothing fits. Returns
// capacity / peak used over the run.
double churnRatio(uint32_t seed, uint64_t maxSize, int steps) {
    RangeAllocator a;
    std::mt19937 rng(seed);
    struct Owner {
        uint64_t offset, size;
    };
    std::vector<Owner> owners;
    uint64_t peakUsed = 0;
    for (int step = 0; step < steps; ++step) {
        const uint32_t r = static_cast<uint32_t>(rng() % 10);
        if (!owners.empty() && r < 4) { // an owner goes away
            const size_t i = rng() % owners.size();
            a.free(owners[i].offset, owners[i].size);
            owners[i] = owners.back();
            owners.pop_back();
        } else if (!owners.empty() && r < 7) { // an owner's boxes change: a new range of a new size
            const size_t i = rng() % owners.size();
            a.free(owners[i].offset, owners[i].size);
            owners[i].size = 1 + rng() % maxSize;
            uint64_t offset = a.allocate(owners[i].size);
            if (offset == RangeAllocator::kInvalid) {
                a.grow((a.capacity() + a.capacity() / 2 + owners[i].size + 255) / 256 * 256);
                offset = a.allocate(owners[i].size);
            }
            owners[i].offset = offset;
        } else { // a new owner
            const uint64_t size = 1 + rng() % maxSize;
            uint64_t offset = a.allocate(size);
            if (offset == RangeAllocator::kInvalid) {
                a.grow((std::max(a.capacity() + a.capacity() / 2, a.capacity() + size) + 255) / 256 * 256);
                offset = a.allocate(size);
            }
            owners.push_back({offset, size});
        }
        peakUsed = std::max(peakUsed, a.usedUnits());
    }
    return peakUsed == 0 ? 1.0 : static_cast<double>(a.capacity()) / static_cast<double>(peakUsed);
}
} // namespace

// Fragmentation: under random churn the buffer (which never shrinks) stays within a bounded factor of
// the peak of what was live. Measured over 60 seeds x 3 size classes (6000 steps): best fit averages
// 1.42-1.47 and its worst run is 2.34 (first fit: 1.46-1.49 average, worst 2.34); the worst runs are the
// 1.5x growth step itself landing just after a new peak, not fragmentation. The bounds hold with margin.
TV_TEST(HwRangesChurnFragmentation) {
    double worst = 0.0;
    double sum = 0.0;
    int runs = 0;
    for (uint32_t seed = 1; seed <= 24; ++seed) {
        for (uint64_t maxSize : {uint64_t{40}, uint64_t{400}, uint64_t{4000}}) {
            const double ratio = churnRatio(seed, maxSize, 6000);
            worst = std::max(worst, ratio);
            sum += ratio;
            ++runs;
        }
    }
    std::printf("hw ranges churn: capacity/peak worst %.3f, average %.3f\n", worst, sum / runs);
    TV_CHECK(worst <= 2.75);
    TV_CHECK(sum / runs <= 1.65);
}

TV_TEST(HwRangesBestFitPicksSmallestBlock) {
    RangeAllocator a;
    a.grow(100);
    const uint64_t p0 = a.allocate(30), p1 = a.allocate(10), p2 = a.allocate(20), p3 = a.allocate(10);
    (void)p1;
    (void)p3;
    a.free(p0, 30); // hole [0, 30)
    a.free(p2, 20); // hole [40, 60)
    TV_CHECK_EQ(a.allocate(15), uint64_t{40}); // the 20-unit hole, not the first (30-unit) one
    TV_CHECK_EQ(a.allocate(30), uint64_t{0});
}
