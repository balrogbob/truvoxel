#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include "core/tlsf.hpp"
#include "test.hpp"

namespace {

using tv::Tlsf;

constexpr uint64_t kMiB = uint64_t{1} << 20;
constexpr uint64_t kGiB = uint64_t{1} << 30;

uint64_t roundUp256(uint64_t value) {
    return (value + 255) & ~uint64_t{255};
}

bool isAligned(uint64_t value, uint64_t alignment) {
    return value % alignment == 0;
}

} // namespace

TV_TEST(TlsfSingleAllocFree) {
    Tlsf t(kMiB);
    TV_CHECK(t.validate());
    TV_CHECK(t.empty());
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);

    Tlsf::Allocation a = t.allocate(1000, 1);
    TV_REQUIRE(a);
    TV_CHECK_EQ(a.offset, uint64_t{0});
    TV_CHECK_EQ(a.size, uint64_t{1000});
    TV_CHECK_EQ(t.usedBytes(), uint64_t{1024});
    TV_CHECK_EQ(t.allocationCount(), uint32_t{1});
    TV_CHECK(!t.empty());
    TV_CHECK(t.validate());

    t.free(a);
    TV_CHECK(t.empty());
    TV_CHECK_EQ(t.usedBytes(), uint64_t{0});
    TV_CHECK_EQ(t.allocationCount(), uint32_t{0});
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);
    TV_CHECK(t.validate());

    Tlsf::Allocation invalid;
    TV_CHECK(!invalid);
    t.free(invalid); // no-op
    TV_CHECK(t.validate());
}

TV_TEST(TlsfAlignedOffsets) {
    const uint64_t alignments[] = {1, 256, 4096, 65536};
    for (const uint64_t alignment : alignments) {
        Tlsf t(16 * kMiB);
        std::vector<Tlsf::Allocation> live;
        for (uint64_t i = 0; i < 64; ++i) {
            const uint64_t size = 1 + i * 1000;
            Tlsf::Allocation a = t.allocate(size, alignment);
            TV_REQUIRE(a);
            TV_CHECK(isAligned(a.offset, alignment));
            TV_CHECK_EQ(a.size, size);
            live.push_back(a);
        }
        TV_CHECK(t.validate());
        for (const Tlsf::Allocation& a : live)
            t.free(a);
        TV_CHECK(t.empty());
        TV_CHECK_EQ(t.largestFreeBlock(), 16 * kMiB);
        TV_CHECK(t.validate());
    }
}

TV_TEST(TlsfAlignedFrontPadingIsReused) {
    Tlsf t(kMiB);
    Tlsf::Allocation a = t.allocate(256, 1);
    TV_REQUIRE(a);
    TV_CHECK_EQ(a.offset, uint64_t{0});
    // Next free offset is 256; aligning to 4096 leaves 3840 bytes of front padding, which must
    // return to the free lists and be reused by the next small allocation.
    Tlsf::Allocation b = t.allocate(256, 4096);
    TV_REQUIRE(b);
    TV_CHECK_EQ(b.offset, uint64_t{4096});
    TV_CHECK(t.validate());
    Tlsf::Allocation c = t.allocate(256, 1);
    TV_REQUIRE(c);
    TV_CHECK_EQ(c.offset, uint64_t{256});
    TV_CHECK(t.validate());
    t.free(a);
    t.free(b);
    t.free(c);
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfExhaustion) {
    Tlsf t(4096);
    Tlsf::Allocation a = t.allocate(4096, 1);
    TV_REQUIRE(a);
    TV_CHECK_EQ(a.offset, uint64_t{0});

    Tlsf::Allocation b = t.allocate(1, 1);
    TV_CHECK(!b);
    TV_CHECK_EQ(b.offset, Tlsf::kInvalidOffset);
    TV_CHECK_EQ(t.allocationCount(), uint32_t{1});
    TV_CHECK(t.validate());

    t.free(a);
    Tlsf::Allocation tooBig = t.allocate(8192, 1);
    TV_CHECK(!tooBig);
    TV_CHECK(t.validate());

    // Aligning past the remaining space must fail even though some bytes are free.
    Tlsf small(4096);
    Tlsf::Allocation first = small.allocate(1, 1);
    TV_REQUIRE(first);
    Tlsf::Allocation aligned = small.allocate(4096, 4096);
    TV_CHECK(!aligned);
    TV_CHECK(small.validate());
}

TV_TEST(TlsfFreeAndReuse) {
    Tlsf t(kMiB);
    Tlsf::Allocation a = t.allocate(4096, 1);
    Tlsf::Allocation b = t.allocate(4096, 1);
    TV_REQUIRE(a);
    TV_REQUIRE(b);
    t.free(a);
    Tlsf::Allocation c = t.allocate(4096, 1);
    TV_REQUIRE(c);
    TV_CHECK_EQ(c.offset, a.offset);
    TV_CHECK(t.validate());
    t.free(b);
    t.free(c);
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfCoalesceNeighbours) {
    // Adjacent blocks freed in the order A, C, B must merge with both neighbours.
    Tlsf t(kMiB);
    Tlsf::Allocation a = t.allocate(4096, 1);
    Tlsf::Allocation b = t.allocate(4096, 1);
    Tlsf::Allocation c = t.allocate(4096, 1);
    TV_REQUIRE(a && b && c);
    t.free(a);
    t.free(c);
    TV_CHECK(t.validate());
    // Free blocks: [0,4096) and [8192, 1 MiB) (C merged with the tail).
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB - 8192);
    t.free(b);
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfCoalesceAfterRandomOrderFree) {
    std::mt19937_64 rng(42);
    Tlsf t(64 * kMiB);
    const uint64_t alignments[] = {1, 16, 256, 4096};
    std::vector<Tlsf::Allocation> live;
    for (int i = 0; i < 500; ++i) {
        std::uniform_int_distribution<uint64_t> sizeDist(1, 64 * 1024);
        std::uniform_int_distribution<std::size_t> alignDist(0, 3);
        Tlsf::Allocation a = t.allocate(sizeDist(rng), alignments[alignDist(rng)]);
        TV_REQUIRE(a);
        live.push_back(a);
    }
    TV_CHECK(t.validate());
    std::shuffle(live.begin(), live.end(), rng);
    for (std::size_t i = 0; i < live.size(); ++i) {
        t.free(live[i]);
        if (i % 100 == 0)
            TV_CHECK(t.validate());
    }
    TV_CHECK(t.empty());
    TV_CHECK_EQ(t.usedBytes(), uint64_t{0});
    TV_CHECK_EQ(t.largestFreeBlock(), 64 * kMiB);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfBookkeeping) {
    Tlsf t(kMiB);
    Tlsf::Allocation a = t.allocate(10, 1);   // block 256
    Tlsf::Allocation b = t.allocate(300, 1);  // block 512
    Tlsf::Allocation c = t.allocate(4096, 1); // block 4096
    TV_REQUIRE(a && b && c);
    TV_CHECK_EQ(t.usedBytes(), uint64_t{256 + 512 + 4096});
    TV_CHECK_EQ(t.allocationCount(), uint32_t{3});
    t.free(b);
    TV_CHECK_EQ(t.usedBytes(), uint64_t{256 + 4096});
    TV_CHECK_EQ(t.allocationCount(), uint32_t{2});
    TV_CHECK(t.validate());
    t.free(a);
    t.free(c);
    TV_CHECK_EQ(t.usedBytes(), uint64_t{0});
    TV_CHECK_EQ(t.allocationCount(), uint32_t{0});
    TV_CHECK(t.validate());
}

TV_TEST(TlsfNonPowerOfTwoCapacity) {
    Tlsf t(1000);
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{1000});
    Tlsf::Allocation a = t.allocate(256, 1);
    TV_REQUIRE(a);
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{744});
    // 744 free bytes: a 768-byte block does not fit, a 512-byte one does.
    TV_CHECK(!t.allocate(744, 1));
    Tlsf::Allocation b = t.allocate(512, 1);
    TV_REQUIRE(b);
    TV_CHECK_EQ(b.offset, uint64_t{256});
    TV_CHECK(t.validate());
    // The 232-byte remainder is below kMinBlockSize, so it is absorbed into b.
    TV_CHECK_EQ(t.usedBytes(), uint64_t{256 + 744});
    t.free(a);
    t.free(b);
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{1000});
    TV_CHECK(t.validate());
}

TV_TEST(TlsfAllocationExactlyCapacity) {
    Tlsf t(kMiB);
    Tlsf::Allocation a = t.allocate(kMiB, 1);
    TV_REQUIRE(a);
    TV_CHECK_EQ(a.offset, uint64_t{0});
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{0});
    TV_CHECK(!t.allocate(1, 1));
    t.free(a);
    TV_CHECK_EQ(t.largestFreeBlock(), kMiB);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfLargeCapacity) {
    Tlsf t(uint64_t{1} << 40);
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{1} << 40);
    TV_CHECK(t.validate());

    Tlsf::Allocation a = t.allocate(kGiB, 1);
    Tlsf::Allocation b = t.allocate(kGiB, uint64_t{1} << 20);
    Tlsf::Allocation c = t.allocate(3 * kGiB + 12345, uint64_t{1} << 16);
    TV_REQUIRE(a && b && c);
    TV_CHECK(isAligned(b.offset, uint64_t{1} << 20));
    TV_CHECK(isAligned(c.offset, uint64_t{1} << 16));
    TV_CHECK(a.offset + a.size <= b.offset || b.offset + b.size <= a.offset);
    TV_CHECK(b.offset + b.size <= c.offset || c.offset + c.size <= b.offset);
    TV_CHECK(t.usedBytes() >= 5 * kGiB + 12345);
    TV_CHECK(t.validate());

    t.free(b);
    t.free(a);
    t.free(c);
    TV_CHECK(t.empty());
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{1} << 40);
    TV_CHECK(t.validate());
}

TV_TEST(TlsfMaxCapacity) {
    Tlsf t(uint64_t{1} << 48);
    TV_CHECK_EQ(t.largestFreeBlock(), uint64_t{1} << 48);
    Tlsf::Allocation a = t.allocate(uint64_t{1} << 47, 1);
    Tlsf::Allocation b = t.allocate(uint64_t{1} << 47, 1);
    TV_REQUIRE(a && b);
    TV_CHECK_EQ(a.offset, uint64_t{0});
    TV_CHECK_EQ(b.offset, uint64_t{1} << 47);
    TV_CHECK(!t.allocate(1, 1));
    TV_CHECK(t.validate());
}

TV_TEST(TlsfRandomStress) {
    constexpr uint64_t kCapacity = 256 * kMiB;
    constexpr int kOps = 20000;
    Tlsf t(kCapacity);
    std::mt19937_64 rng(0x7e57ab1eULL);
    std::uniform_int_distribution<uint64_t> sizeDist(1, kMiB);
    std::uniform_int_distribution<uint32_t> alignExpDist(0, 16); // alignments 1 .. 64 KiB
    std::uniform_int_distribution<uint32_t> percentDist(0, 99);

    struct Live {
        Tlsf::Allocation alloc;
        uint64_t size;
        uint64_t alignment;
    };
    std::vector<Live> live;
    uint64_t successes = 0;
    uint64_t failures = 0;

    for (int op = 0; op < kOps; ++op) {
        const bool doAlloc = live.empty() || percentDist(rng) < 55;
        if (doAlloc) {
            const uint64_t size = sizeDist(rng);
            const uint64_t alignment = uint64_t{1} << alignExpDist(rng);
            Tlsf::Allocation a = t.allocate(size, alignment);
            if (a) {
                ++successes;
                TV_CHECK(isAligned(a.offset, alignment));
                TV_CHECK(a.offset + size <= kCapacity);
                live.push_back(Live{a, size, alignment});
            } else {
                ++failures;
            }
        } else {
            std::uniform_int_distribution<std::size_t> pick(0, live.size() - 1);
            const std::size_t index = pick(rng);
            t.free(live[index].alloc);
            live[index] = live.back();
            live.pop_back();
        }

        if ((op + 1) % 500 == 0) {
            TV_CHECK(t.validate());
            TV_CHECK_EQ(t.allocationCount(), static_cast<uint32_t>(live.size()));
            std::vector<Live> sorted = live;
            std::sort(sorted.begin(), sorted.end(),
                      [](const Live& x, const Live& y) { return x.alloc.offset < y.alloc.offset; });
            uint64_t requiredBytes = 0;
            for (std::size_t i = 0; i < sorted.size(); ++i) {
                requiredBytes += roundUp256(sorted[i].size);
                if (i + 1 < sorted.size()) {
                    const uint64_t end = sorted[i].alloc.offset + sorted[i].size;
                    TV_CHECK(end <= sorted[i + 1].alloc.offset);
                }
            }
            TV_CHECK(t.usedBytes() >= requiredBytes);
            TV_CHECK(t.usedBytes() <= kCapacity);
        }
    }
    TV_CHECK(successes > 1000);

    for (const Live& entry : live)
        t.free(entry.alloc);
    TV_CHECK(t.empty());
    TV_CHECK_EQ(t.usedBytes(), uint64_t{0});
    TV_CHECK_EQ(t.largestFreeBlock(), kCapacity);
    TV_CHECK(t.validate());
    (void)failures;
}
