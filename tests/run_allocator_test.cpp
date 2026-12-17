#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/run_allocator.hpp"

namespace {

using tv::vec3;
using tv::voxel::RunAllocator;

struct Run {
    uint32_t first;
    uint32_t count;
};

} // namespace

// ---------------------------------------------------------------------------
// RunAllocator
// ---------------------------------------------------------------------------

TV_TEST(RunAllocatorSequentialAllocation) {
    RunAllocator a;
    TV_CHECK_EQ(a.highWater(), uint32_t{0});
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});

    const uint32_t r0 = a.allocate(4);
    const uint32_t r1 = a.allocate(3);
    const uint32_t r2 = a.allocate(64);
    TV_CHECK_EQ(r0, uint32_t{0});
    TV_CHECK_EQ(r1, uint32_t{4});
    TV_CHECK_EQ(r2, uint32_t{7});
    TV_CHECK_EQ(a.highWater(), uint32_t{71});
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
}

TV_TEST(RunAllocatorReserve) {
    RunAllocator a;
    a.reserve(1);
    TV_CHECK_EQ(a.highWater(), uint32_t{1});
    TV_CHECK_EQ(a.allocate(2), uint32_t{1});
    TV_CHECK_EQ(a.highWater(), uint32_t{3});

    a.reserve(5);
    TV_CHECK_EQ(a.highWater(), uint32_t{8});
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
    // Reserved space is never handed out from the free lists.
    TV_CHECK_EQ(a.allocate(1), uint32_t{8});
}

TV_TEST(RunAllocatorFreeAndReuseExactSize) {
    RunAllocator a;
    const uint32_t r0 = a.allocate(4);
    const uint32_t r1 = a.allocate(4);
    TV_CHECK_EQ(a.highWater(), uint32_t{8});

    a.free(r0, 4);
    TV_CHECK_EQ(a.freeElements(), uint64_t{4});
    TV_CHECK_EQ(a.highWater(), uint32_t{8});

    // Same size: reuses the freed run.
    TV_CHECK_EQ(a.allocate(4), r0);
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
    TV_CHECK_EQ(a.highWater(), uint32_t{8});

    // Different size: never reuses a run of another length; appends instead.
    a.free(r1, 4);
    TV_CHECK_EQ(a.allocate(3), uint32_t{8});
    TV_CHECK_EQ(a.freeElements(), uint64_t{4});
    TV_CHECK_EQ(a.highWater(), uint32_t{11});
    TV_CHECK_EQ(a.allocate(4), r1);
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
}

TV_TEST(RunAllocatorNewestFreedReusedFirst) {
    RunAllocator a;
    const uint32_t x = a.allocate(2);
    const uint32_t y = a.allocate(2);
    const uint32_t z = a.allocate(2);
    a.free(x, 2);
    a.free(y, 2);
    a.free(z, 2);
    TV_CHECK_EQ(a.freeElements(), uint64_t{6});
    TV_CHECK_EQ(a.allocate(2), z);
    TV_CHECK_EQ(a.allocate(2), y);
    TV_CHECK_EQ(a.allocate(2), x);
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
    TV_CHECK_EQ(a.highWater(), uint32_t{6});
}

TV_TEST(RunAllocatorFreeElementsAccounting) {
    RunAllocator a;
    const uint32_t r0 = a.allocate(1);
    const uint32_t r1 = a.allocate(64);
    const uint32_t r2 = a.allocate(10);
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});

    a.free(r1, 64);
    TV_CHECK_EQ(a.freeElements(), uint64_t{64});
    a.free(r2, 10);
    TV_CHECK_EQ(a.freeElements(), uint64_t{74});
    a.free(r0, 1);
    TV_CHECK_EQ(a.freeElements(), uint64_t{75});

    TV_CHECK_EQ(a.allocate(10), r2);
    TV_CHECK_EQ(a.freeElements(), uint64_t{65});
    TV_CHECK_EQ(a.allocate(64), r1);
    TV_CHECK_EQ(a.freeElements(), uint64_t{1});
    TV_CHECK_EQ(a.highWater(), uint32_t{75});
}

TV_TEST(RunAllocatorClear) {
    RunAllocator a;
    a.reserve(3);
    const uint32_t r = a.allocate(5);
    a.free(r, 5);
    TV_CHECK_EQ(a.freeElements(), uint64_t{5});

    a.clear();
    TV_CHECK_EQ(a.highWater(), uint32_t{0});
    TV_CHECK_EQ(a.freeElements(), uint64_t{0});
    // Free lists are gone too: the next allocation starts at 0, not at the old run.
    TV_CHECK_EQ(a.allocate(5), uint32_t{0});
    TV_CHECK_EQ(a.highWater(), uint32_t{5});
}

TV_TEST(RunAllocatorRandomizedNoOverlap) {
    RunAllocator a;
    std::mt19937 rng(0xC0FFEEu);
    std::vector<bool> occupied; // occupied[i]: index i belongs to a live run
    std::vector<Run> live;
    uint64_t liveElements = 0;
    bool ok = true;

    for (int op = 0; op < 20000 && ok; ++op) {
        const bool doAlloc = live.empty() || (rng() % 100u) < 55u;
        if (doAlloc) {
            const uint32_t count = std::uniform_int_distribution<uint32_t>(1, 64)(rng);
            const uint32_t first = a.allocate(count);
            if (uint64_t{first} + count > a.highWater()) {
                TV_CHECK(false);
                ok = false;
                break;
            }
            if (occupied.size() < a.highWater())
                occupied.resize(a.highWater(), false);
            for (uint32_t i = first; i < first + count; ++i) {
                if (occupied[i]) { // overlapping a live run
                    TV_CHECK(!occupied[i]);
                    ok = false;
                    break;
                }
                occupied[i] = true;
            }
            live.push_back(Run{first, count});
            liveElements += count;
        } else {
            const size_t pick = static_cast<size_t>(rng() % live.size());
            const Run run = live[pick];
            live[pick] = live.back();
            live.pop_back();
            for (uint32_t i = run.first; i < run.first + run.count; ++i)
                occupied[i] = false;
            a.free(run.first, run.count);
            liveElements -= run.count;
        }

        // Every index below highWater is either live or on a free list (no coalescing,
        // no reserve in this test), so the free count must match exactly.
        TV_CHECK_EQ(a.freeElements(), uint64_t{a.highWater()} - liveElements);
    }
    TV_CHECK(ok);
    TV_CHECK(!live.empty());
}

TV_TEST(RunAllocatorMarkFreeAcceptsConsistentFreeList) {
    RunAllocator a;
    a.reserve(1); // slot 0 is reserved, as the tree does for its root
    const uint32_t r1 = a.allocate(3);
    const uint32_t r2 = a.allocate(5);
    const uint32_t r3 = a.allocate(2);
    a.free(r1, 3);
    a.free(r3, 2);

    std::vector<uint8_t> marks(a.highWater(), uint8_t{0});
    marks[0] = uint8_t{1};
    for (uint32_t i = r2; i < r2 + 5; ++i)
        marks[i] = uint8_t{1}; // the live run
    TV_CHECK(a.markFree(marks));
    // Every slot is now accounted for exactly once.
    for (const uint8_t m : marks)
        TV_CHECK_EQ(m, uint8_t{1});
}

TV_TEST(RunAllocatorMarkFreeDetectsDoubleFree) {
    RunAllocator a;
    a.reserve(1);
    const uint32_t r = a.allocate(4);
    a.free(r, 4);
    a.free(r, 4); // the same run freed twice
    std::vector<uint8_t> marks(a.highWater(), uint8_t{0});
    TV_CHECK(!a.markFree(marks));
}

TV_TEST(RunAllocatorMarkFreeDetectsLiveOverlap) {
    RunAllocator a;
    const uint32_t r = a.allocate(4);
    a.free(r, 4);
    // A live run that claims a slot of the free run is an overlap.
    std::vector<uint8_t> marks(a.highWater(), uint8_t{0});
    marks[r + 2] = uint8_t{1};
    TV_CHECK(!a.markFree(marks));
}
