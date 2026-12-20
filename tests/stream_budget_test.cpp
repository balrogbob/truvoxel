// Tests for the stream policy's GPU memory budget (M14d, voxel/stream.hpp StreamBudget,
// StreamPolicy::applyBudget and update): synthetic chunk sizes, no World.
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::ChunkSource;
using tv::voxel::ChunkTier;
using tv::voxel::StreamBudget;
using tv::voxel::StreamBudgetItem;
using tv::voxel::StreamPolicy;
using tv::voxel::StreamRequest;
using tv::voxel::StreamSettings;
using tv::voxel::VoxelTree;

constexpr uint64_t kKiB = 1024;

// Synthetic means: Full 1000 KiB, L2 100, L3 10, L4 1 (a chunk is its tier's mean, exactly).
StreamBudget makeBudget(uint64_t bytes) {
    StreamBudget b;
    b.bytes = bytes;
    const uint64_t mean[5] = {0, 1000 * kKiB, 100 * kKiB, 10 * kKiB, 1 * kKiB};
    for (int t = 1; t <= 4; ++t) {
        b.tierChunks[t] = 100;
        b.tierBytes[t] = 100 * mean[t];
    }
    return b;
}

// A row of chunks at distances 1, 2, ..., n (nothing committed), all wanted at tier `want`.
std::vector<StreamBudgetItem> row(int n, ChunkTier want) {
    std::vector<StreamBudgetItem> items(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        items[static_cast<size_t>(i)].chunkMin = ivec3(256 * i, 0, 0);
        items[static_cast<size_t>(i)].distance = static_cast<float>(i + 1);
        items[static_cast<size_t>(i)].target = want;
    }
    return items;
}

uint64_t tierBytesOf(const StreamBudget& b, ChunkTier t) { return static_cast<uint64_t>(b.meanBytes(t)); }

uint64_t total(const std::vector<StreamBudgetItem>& items, const StreamBudget& b) {
    uint64_t sum = 0;
    for (const StreamBudgetItem& it : items)
        sum += it.target == ChunkTier::Absent ? 0 : tierBytesOf(b, it.target);
    return sum;
}

// Under the budget nothing changes and the limit does not start.
TV_TEST(StreamBudgetUnderBudgetChangesNothing) {
    StreamBudget b = makeBudget(100 * 1000 * kKiB);
    auto items = row(10, ChunkTier::Full); // 10 x 1000 KiB
    StreamPolicy::applyBudget(items, b);
    for (const auto& it : items) TV_CHECK(it.target == ChunkTier::Full);
    TV_CHECK(!b.limited);
    TV_CHECK_EQ(b.coarsened, 0u);
    TV_CHECK_EQ(b.wanted, 10 * 1000 * kKiB);
}

// Over the budget the farthest chunks are coarsened first, tier by tier, until the projection is at
// most kStreamBudgetLow * budget; no chunk is dropped while coarsening is enough.
TV_TEST(StreamBudgetCoarsensFarthestFirst) {
    StreamBudget b = makeBudget(6000 * kKiB);
    auto items = row(10, ChunkTier::Full); // 10000 KiB wanted
    StreamPolicy::applyBudget(items, b);
    TV_CHECK(b.limited);
    TV_CHECK(!b.exceeded);
    TV_CHECK_EQ(b.dropped, 0u);
    TV_CHECK(total(items, b) <= static_cast<uint64_t>(0.9 * 6000 * kKiB));
    TV_CHECK_EQ(b.projected, total(items, b));
    // Monotone in distance: a nearer chunk is never coarser than a farther one.
    for (size_t i = 1; i < items.size(); ++i)
        TV_CHECK(static_cast<int>(items[i - 1].target) <= static_cast<int>(items[i].target));
    // The nearest stays Full, the farthest is coarsest.
    TV_CHECK(items.front().target == ChunkTier::Full);
    TV_CHECK(static_cast<int>(items.back().target) > static_cast<int>(ChunkTier::Full));
    // Stage order: L3 only appears once every Full chunk beyond the L2 cut-off went to L2 first, so
    // with 10000 -> 5400 KiB the L2 stage (900 KiB saved per chunk) is enough: no L3/L4 here.
    for (const auto& it : items)
        TV_CHECK(it.target == ChunkTier::Full || it.target == ChunkTier::L2);
    TV_CHECK_EQ(b.coarsened, 6u); // 10000 - 6 * 900 = 4600 <= 5400 (5 gives 5500 > 5400)
}

// With a budget that even all-L2 cannot meet, the stages continue to L3 and L4, then the farthest
// chunks are dropped.
TV_TEST(StreamBudgetStagesThenDrops) {
    StreamBudget b = makeBudget(300 * kKiB);
    auto items = row(10, ChunkTier::Full);
    StreamPolicy::applyBudget(items, b);
    TV_CHECK(b.limited);
    TV_CHECK(total(items, b) <= static_cast<uint64_t>(0.9 * 300 * kKiB));
    for (size_t i = 1; i < items.size(); ++i)
        TV_CHECK(static_cast<int>(items[i - 1].target) <= static_cast<int>(items[i].target) ||
                 items[i].target == ChunkTier::Absent);
    // Everything coarsenable went to L4 (10 KiB ... : 10 x 1 KiB fits) so nothing was dropped here.
    TV_CHECK_EQ(b.dropped, 0u);
    // An impossible budget drops the farthest first.
    StreamBudget tiny = makeBudget(5 * kKiB);
    auto more = row(10, ChunkTier::Full);
    StreamPolicy::applyBudget(more, tiny);
    TV_CHECK(tiny.dropped > 0u);
    TV_CHECK(more.back().target == ChunkTier::Absent);
    TV_CHECK(more.front().target != ChunkTier::Absent || tiny.dropped == 10u);
    for (size_t i = 1; i < more.size(); ++i)
        if (more[i - 1].target == ChunkTier::Absent)
            TV_CHECK(more[i].target == ChunkTier::Absent); // drops form a far suffix
    TV_CHECK(total(more, tiny) <= static_cast<uint64_t>(0.9 * 5 * kKiB));
}

// Protected (near) chunks are never touched; when they alone fill the budget nothing else is dropped
// and the budget reports exceeded.
TV_TEST(StreamBudgetProtectsNearChunks) {
    StreamBudget b = makeBudget(2500 * kKiB);
    auto items = row(10, ChunkTier::Full);
    items[0].protectedNear = items[1].protectedNear = items[2].protectedNear = true; // 3000 KiB
    StreamPolicy::applyBudget(items, b);
    for (size_t i = 0; i < 3; ++i) TV_CHECK(items[i].target == ChunkTier::Full);
    TV_CHECK(b.exceeded);
    TV_CHECK_EQ(b.dropped, 0u);
    for (size_t i = 3; i < items.size(); ++i) TV_CHECK(items[i].target == ChunkTier::L4);
}

// Hysteresis: once limiting, the limit stays for kStreamBudgetDwell updates and until the wanted projection is
// under 0.9 * budget; repeated runs on the same input give the same targets.
TV_TEST(StreamBudgetHysteresis) {
    StreamBudget b = makeBudget(6000 * kKiB);
    auto items = row(10, ChunkTier::Full); // 10000 KiB
    StreamPolicy::applyBudget(items, b);
    TV_CHECK(b.limited);
    // Wanting 5500 KiB (under the budget, over 0.9 of it): still limited, the targets are re-derived.
    auto mid = row(10, ChunkTier::L2);     // 1000 KiB
    for (size_t i = 0; i < 5; ++i) mid[i].target = ChunkTier::Full; // 5 x 1000 + 5 x 100 = 5500 KiB
    auto again = mid;
    StreamBudget b2 = b;
    StreamPolicy::applyBudget(mid, b);
    TV_CHECK(b.limited); // 5500 > 0.9 * 6000 = 5400
    StreamPolicy::applyBudget(again, b2);
    for (size_t i = 0; i < mid.size(); ++i) TV_CHECK(mid[i].target == again[i].target);
    TV_CHECK(total(mid, b) <= static_cast<uint64_t>(0.9 * 6000 * kKiB));
    // Wanting 4600 KiB is under the low mark, but the limit lasts kStreamBudgetDwell updates in all (the
    // first of the limit gave 0, the 5500 one 1), then ends and everything is as wanted.
    uint32_t updates = 1;
    while (b.limited && updates < 100) {
        auto low = row(10, ChunkTier::L2);
        for (size_t i = 0; i < 4; ++i) low[i].target = ChunkTier::Full; // 4000 + 600 = 4600
        StreamPolicy::applyBudget(low, b);
        ++updates;
        if (b.limited) {
            for (size_t i = 0; i < low.size(); ++i) TV_CHECK(static_cast<int>(low[i].target) >= static_cast<int>(i < 4 ? ChunkTier::Full : ChunkTier::L2));
        } else {
            for (size_t i = 0; i < low.size(); ++i) TV_CHECK(low[i].target == (i < 4 ? ChunkTier::Full : ChunkTier::L2));
        }
    }
    TV_CHECK(!b.limited);
    TV_CHECK_EQ(updates, tv::voxel::kStreamBudgetDwell);
}

// Chunks whose real sizes differ from the tier means (the far ones are the big ones, so the Full mean of the
// resident near chunks under-estimates the far chunks that come back) must not make the limit start, release
// and start again: a simulated world (chunks commit what the policy asks, sizes learned from the commits) with
// a stationary camera settles and stays settled.
struct FlapResult {
    int toggles = 0;
    int changesLate = 0;
    uint64_t realTotal = 0;
    bool limited = false;
};

// A simulated world: kChunks chunks wanted Full by a stationary camera, the chunk i costing base[tier] *
// growth(i) bytes (the far ones are the big ones: the Full mean of the resident near chunks under-estimates
// the far chunks that would come back). The policy runs on the sizes committed so far; what it asks commits at
// once. `defaultFull` is the Full mean assumed before four Full chunks are resident.
FlapResult simulateFlap(double growth, uint64_t budgetKiB, uint64_t defaultFullKiB) {
    constexpr int kChunks = 24;
    const uint64_t base[5] = {0, 1000 * kKiB, 100 * kKiB, 10 * kKiB, 1 * kKiB};
    const auto real = [&](int i, ChunkTier t) -> uint64_t {
        if (t == ChunkTier::Absent) return 0;
        const double f = 1.0 + growth * (double(i) / kChunks) * (double(i) / kChunks);
        return static_cast<uint64_t>(double(base[static_cast<size_t>(t)]) * f);
    };
    StreamBudget b;
    b.bytes = budgetKiB * kKiB;
    for (int t = 1; t <= 4; ++t) b.defaultTierBytes[t] = base[t];
    b.defaultTierBytes[1] = defaultFullKiB * kKiB;
    std::vector<ChunkTier> committed(kChunks, ChunkTier::Absent);
    std::vector<std::array<uint64_t, 5>> known(kChunks);
    FlapResult r;
    for (int iter = 0; iter < 80; ++iter) {
        // The committed totals per tier, as World::streamStats gives them.
        for (int t = 0; t < 5; ++t) b.tierBytes[t] = 0, b.tierChunks[t] = 0;
        for (int i = 0; i < kChunks; ++i) {
            const size_t t = static_cast<size_t>(committed[static_cast<size_t>(i)]);
            b.tierBytes[t] += real(i, committed[static_cast<size_t>(i)]);
            b.tierChunks[t] += 1;
        }
        std::vector<StreamBudgetItem> items = row(kChunks, ChunkTier::Full);
        for (int i = 0; i < kChunks; ++i) {
            StreamBudgetItem& it = items[static_cast<size_t>(i)];
            it.committed = committed[static_cast<size_t>(i)];
            it.committedBytes = real(i, it.committed);
            // What StreamPolicy::update remembers: the size at every tier the chunk has been committed at.
            if (it.committed != ChunkTier::Absent) known[static_cast<size_t>(i)][static_cast<size_t>(it.committed)] = it.committedBytes;
            for (size_t t = 0; t < 5; ++t) it.known[t] = known[static_cast<size_t>(i)][t];
        }
        const bool was = b.limited;
        StreamPolicy::applyBudget(items, b);
        if (b.limited != was) ++r.toggles;
        r.realTotal = 0;
        for (int i = 0; i < kChunks; ++i) {
            const ChunkTier t = items[static_cast<size_t>(i)].target;
            if (iter >= 40 && t != committed[static_cast<size_t>(i)]) ++r.changesLate;
            committed[static_cast<size_t>(i)] = t;
            r.realTotal += real(i, t);
        }
    }
    r.limited = b.limited;
    return r;
}

// Chunks heavier than the tier means (the far ones: 1x near to 1 + growth x far) under a stationary camera: the
// limit starts once, never releases while the wants do not fit, and the tiers settle (no chunk flips between two
// tiers every run, as it did when a demoted chunk was re-estimated by the mean of the resident near ones).
TV_TEST(StreamBudgetDoesNotFlapWhenFullChunksCostMoreThanTheMean) {
    struct Case { double growth; uint64_t budgetKiB; uint64_t defaultFullKiB; };
    const Case cases[] = {{2.0, 30000, 1000}, {4.0, 25000, 600}, {8.0, 15000, 300}, {16.0, 15000, 300},
                          {16.0, 20000, 600}, {16.0, 40000, 1000}};
    for (const Case& c : cases) {
        const FlapResult r = simulateFlap(c.growth, c.budgetKiB, c.defaultFullKiB);
        TV_CHECK(r.limited);
        TV_CHECK_EQ(r.toggles, 1);     // started once, never released
        TV_CHECK_EQ(r.changesLate, 0); // the tiers are stable
        TV_CHECK(r.realTotal <= c.budgetKiB * kKiB);
    }
    // A budget that all the wants fit in never limits.
    const FlapResult easy = simulateFlap(4.0, 60000, 1000);
    TV_CHECK(!easy.limited);
    TV_CHECK_EQ(easy.toggles, 0);
}

// A resident chunk costs its committed bytes at its tier and the tier's mean at another.
TV_TEST(StreamBudgetUsesCommittedBytes) {
    StreamBudget b = makeBudget(1500 * kKiB);
    // Two Full chunks: one committed Full at 400 KiB (cheap), one Absent (1000 KiB by the mean).
    std::vector<StreamBudgetItem> items = row(2, ChunkTier::Full);
    items[0].committed = ChunkTier::Full;
    items[0].committedBytes = 400 * kKiB;
    StreamPolicy::applyBudget(items, b);
    TV_CHECK_EQ(b.wanted, 1400 * kKiB);
    TV_CHECK(!b.limited); // 1400 <= 1500
    // The same chunk wanted at L2 is estimated by the L2 mean, 100 KiB.
    items[0].target = ChunkTier::L2;
    StreamPolicy::applyBudget(items, b);
    TV_CHECK_EQ(b.wanted, 100 * kKiB + 1000 * kKiB);
}

// update() end to end on a synthetic source: the requests respect the budget and floorNear.
class BoxSource final : public ChunkSource {
public:
    ivec3 boundsMin() const override { return ivec3(0, 0, 0); }
    ivec3 boundsMax() const override { return ivec3(256 * 16, 256, 256 * 16); }
    bool mayHaveContent(ivec3) const override { return true; }
    void generate(ivec3, ivec3, ivec3, VoxelTree&) const override {}
};

TV_TEST(StreamBudgetUpdateRequests) {
    BoxSource src;
    StreamSettings s;
    s.streamBias = 0.25f; // small cells: the distance policy wants Full far out
    s.floorNear = 512.0f;
    const vec3 camera(2048.0f, 128.0f, 2048.0f);
    const float scale = 0.004f; // pixels per voxel at distance 1: Full out to d = 2000 voxels
    const auto none = [](ivec3) { return ChunkTier::Absent; };
    const std::vector<StreamRequest> free = StreamPolicy::update(src, camera, scale, s, none);
    TV_CHECK(!free.empty());
    uint32_t fullFree = 0;
    for (const auto& r : free) fullFree += r.tier == ChunkTier::Full ? 1 : 0;

    StreamBudget b = makeBudget(40 * 1000 * kKiB); // 40 Full chunks
    b.committedTier = [](ivec3) { return ChunkTier::Absent; };
    b.committedBytes = [](ivec3) { return uint64_t(0); };
    const std::vector<StreamRequest> capped = StreamPolicy::update(src, camera, scale, s, none, &b);
    TV_CHECK(b.limited || fullFree * 1000 * kKiB <= b.bytes);
    uint64_t bytes = 0;
    uint32_t fullCapped = 0;
    for (const auto& r : capped) {
        bytes += r.tier == ChunkTier::Absent ? 0 : tierBytesOf(b, r.tier);
        fullCapped += r.tier == ChunkTier::Full ? 1 : 0;
        // A chunk nearer than floorNear keeps what the distance policy gave it.
        if (r.distance < s.floorNear) {
            for (const auto& f : free)
                if (f.chunkMin.x == r.chunkMin.x && f.chunkMin.z == r.chunkMin.z && f.chunkMin.y == r.chunkMin.y)
                    TV_CHECK(f.tier == r.tier);
        }
    }
    TV_CHECK(bytes <= b.bytes || b.exceeded);
    TV_CHECK(fullFree > 40); // the test is not vacuous: the distance policy wanted more than the budget holds
    TV_CHECK(fullCapped < fullFree);
    TV_CHECK(b.limited);
    TV_CHECK_EQ(b.projected, bytes);
    // Same input, same output (a pure function of the inputs and the state).
    StreamBudget b2 = makeBudget(40 * 1000 * kKiB);
    b2.committedTier = b.committedTier;
    b2.committedBytes = b.committedBytes;
    const std::vector<StreamRequest> again = StreamPolicy::update(src, camera, scale, s, none, &b2);
    TV_CHECK_EQ(again.size(), capped.size());
}

} // namespace
