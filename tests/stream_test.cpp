// Tests for the streaming policy and hysteresis (voxel/stream.hpp) and for the terrain chunk
// source (world/scenes.hpp terrainSource, world/generators.hpp origin and watertight).
#include "voxel/stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <set>
#include <span>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/truncate.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "world/generators.hpp"
#include "world/scenes.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::ChunkSource;
using tv::voxel::ChunkTier;
using tv::voxel::kChunkLevel;
using tv::voxel::LodView;
using tv::voxel::NodeLod;
using tv::voxel::StreamPolicy;
using tv::voxel::StreamRequest;
using tv::voxel::StreamSettings;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

constexpr int32_t kChunk = 256;

// A box of content; chunks whose min corner was passed to setEmpty have none.
class FakeSource final : public ChunkSource {
public:
    FakeSource(ivec3 lo, ivec3 hi) : m_lo(lo), m_hi(hi) {}
    ivec3 boundsMin() const override { return m_lo; }
    ivec3 boundsMax() const override { return m_hi; }
    bool mayHaveContent(ivec3 chunkMin) const override { return m_empty.count(key(chunkMin)) == 0; }
    void generate(ivec3, ivec3, ivec3, VoxelTree&) const override {}
    void setEmpty(ivec3 chunkMin) { m_empty.insert(key(chunkMin)); }

private:
    static uint64_t key(ivec3 c) {
        return (uint64_t(uint32_t(c.x)) << 42) ^ (uint64_t(uint32_t(c.y)) << 21) ^ uint64_t(uint32_t(c.z));
    }
    ivec3 m_lo;
    ivec3 m_hi;
    std::set<uint64_t> m_empty;
};

// Tier of each chunk for StreamPolicy::update's `current` callback; absent chunks default.
struct TierMap {
    std::vector<std::pair<ivec3, ChunkTier>> entries;
    ChunkTier operator()(ivec3 c) const {
        for (const auto& [k, t] : entries) {
            if (k == c)
                return t;
        }
        return ChunkTier::Absent;
    }
    void set(ivec3 c, ChunkTier t) { entries.push_back({c, t}); }
};

// Floor of v to a multiple of the chunk size.
int32_t chunkFloor(float v) {
    return static_cast<int32_t>(std::floor(v / float(kChunk))) * kChunk;
}

// True when the bricks of `a` in [lo, hi) equal those of `b` in [lo + shift, hi + shift) (brick
// aligned): same mask and attributes brick by brick.
bool sameBricks(const VoxelTree& a, const VoxelTree& b, ivec3 lo, ivec3 hi, ivec3 shift = ivec3(0)) {
    std::vector<VoxelAttr> attrsA;
    std::vector<VoxelAttr> attrsB;
    for (int32_t z = lo.z; z < hi.z; z += 4) {
        for (int32_t y = lo.y; y < hi.y; y += 4) {
            for (int32_t x = lo.x; x < hi.x; x += 4) {
                attrsA.clear();
                attrsB.clear();
                const uint64_t ma = a.readBrick(ivec3(x, y, z), &attrsA);
                const uint64_t mb = b.readBrick(ivec3(x, y, z) + shift, &attrsB);
                if (ma != mb || attrsA != attrsB)
                    return false;
            }
        }
    }
    return true;
}

// Number of solid voxels of t inside [lo, hi) (brick aligned).
uint64_t solidIn(const VoxelTree& t, ivec3 lo, ivec3 hi) {
    std::vector<VoxelAttr> attrs;
    uint64_t n = 0;
    for (int32_t z = lo.z; z < hi.z; z += 4) {
        for (int32_t y = lo.y; y < hi.y; y += 4) {
            for (int32_t x = lo.x; x < hi.x; x += 4) {
                attrs.clear();
                n += static_cast<uint64_t>(std::popcount(t.readBrick(ivec3(x, y, z), &attrs)));
            }
        }
    }
    return n;
}

// Compares the node and attribute arrays of two trees byte for byte (both compacted).
bool sameArrays(const VoxelTree& a, const VoxelTree& b) {
    const auto& na = a.nodes();
    const auto& nb = b.nodes();
    const auto& aa = a.attrs();
    const auto& ab = b.attrs();
    return na.size() == nb.size() && aa.size() == ab.size() &&
           std::memcmp(na.data(), nb.data(), na.size() * sizeof(na[0])) == 0 &&
           std::memcmp(aa.data(), ab.data(), aa.size() * sizeof(aa[0])) == 0;
}

} // namespace

// ---- Policy: desiredTier ---------------------------------------------------------------------

TV_TEST(StreamDesiredTierThresholds) {
    // Chunk box [1024, 1280) in x (y, z in [0, 256)); the camera is d voxels left of its -x face.
    const ivec3 chunk(1024, 0, 0);
    const StreamSettings s;
    const float scale = 1.0f;
    const auto tierAt = [&](float d, const StreamSettings& set = StreamSettings{}) {
        return StreamPolicy::desiredTier(chunk, vec3(1024.0f - d, 100.0f, 100.0f), scale, set, true);
    };
    // With scale 1: L4 needs d >= 128 * (1 + 1/64) = 130, L3 d >= 32.5, L2 d >= 8.125.
    TV_CHECK(tierAt(0.0f, s) == ChunkTier::Full);
    TV_CHECK(tierAt(8.0f, s) == ChunkTier::Full);
    TV_CHECK(tierAt(8.125f, s) == ChunkTier::L2);
    TV_CHECK(tierAt(8.2f, s) == ChunkTier::L2);
    TV_CHECK(tierAt(32.4f, s) == ChunkTier::L2);
    TV_CHECK(tierAt(32.5f, s) == ChunkTier::L3);
    TV_CHECK(tierAt(129.9f, s) == ChunkTier::L3);
    TV_CHECK(tierAt(130.0f, s) == ChunkTier::L4);
    TV_CHECK(tierAt(5000.0f, s) == ChunkTier::L4);

    // Inside the chunk box: Full whatever the scale; scale 0 (LOD off) never coarsens.
    TV_CHECK(StreamPolicy::desiredTier(chunk, vec3(1100.0f, 10.0f, 200.0f), 1000.0f, s, true) == ChunkTier::Full);
    TV_CHECK(StreamPolicy::desiredTier(chunk, vec3(1024.0f - 5000.0f, 100.0f, 100.0f), 0.0f, s, true) ==
             ChunkTier::Full);

    // Prefetch subtracts from d: 140 - 10 = 130 is L4; 135 - 10 = 125 is L3.
    StreamSettings pre;
    pre.prefetch = 10.0f;
    TV_CHECK(tierAt(140.0f, pre) == ChunkTier::L4);
    TV_CHECK(tierAt(135.0f, pre) == ChunkTier::L3);
    TV_CHECK(tierAt(18.0f, pre) == ChunkTier::Full); // 8 < 8.125

    // View distance: Absent beyond it, resident at it.
    StreamSettings vd;
    vd.viewDistance = 100.0f;
    TV_CHECK(tierAt(101.0f, vd) == ChunkTier::Absent);
    TV_CHECK(tierAt(100.0f, vd) == ChunkTier::L3);

    // No content: Absent whatever the distance.
    TV_CHECK(StreamPolicy::desiredTier(chunk, vec3(1100.0f, 10.0f, 200.0f), scale, s, false) == ChunkTier::Absent);
    TV_CHECK(StreamPolicy::desiredTier(chunk, vec3(1024.0f - 500.0f, 100.0f, 100.0f), scale, s, false) ==
             ChunkTier::Absent);
}

TV_TEST(StreamDesiredTierMonotonic) {
    // Moving away from a chunk along a ray, the tier never gets finer (Full < L2 < L3 < L4).
    const StreamSettings s;
    for (float scale : {0.25f, 1.0f, 3.0f}) {
        ChunkTier last = ChunkTier::Full;
        for (float d = 0.0f; d <= 1000.0f; d += 0.5f) {
            const ChunkTier t = StreamPolicy::desiredTier(ivec3(0, 0, 0), vec3(-d, 100.0f, 100.0f), scale, s, true);
            TV_CHECK(static_cast<int>(t) >= static_cast<int>(last));
            last = t;
        }
        TV_CHECK(last == ChunkTier::L4);
    }
}

// Every group of a truncated node is a LOD leaf: for random cameras, every aligned cell of size
// truncatedCellSize(tier) inside a non-Full chunk satisfies lodIsLeaf at the stream bias.
TV_TEST(StreamTruncatedGroupsAreLeaves) {
    StreamSettings s;
    s.streamBias = 2.0f;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    const std::vector<float> scales = {tv::voxel::lodScale(s.streamBias, 0.57735027f, 1440),
                                       tv::voxel::lodScale(s.streamBias, 0.57735027f, 1080), 1.0f,
                                       0.25f, 4.0f};
    NodeLod dummy{};
    int checkedChunks = 0;
    int checkedCells = 0;
    for (float scale : scales) {
        LodView view;
        view.nodes = std::span<const NodeLod>(&dummy, 1);
        view.scale = scale;
        const float reach = std::min(200000.0f, 300.0f / scale);
        for (int trial = 0; trial < 40; ++trial) {
            const vec3 camera(unit(rng) * reach, unit(rng) * reach, unit(rng) * reach);
            view.camera = camera;
            const ivec3 home(chunkFloor(camera.x), chunkFloor(camera.y), chunkFloor(camera.z));
            for (int pick = 0; pick < 4; ++pick) {
                const int32_t dx = static_cast<int32_t>(rng() % 9) - 4;
                const int32_t dy = static_cast<int32_t>(rng() % 9) - 4;
                const int32_t dz = static_cast<int32_t>(rng() % 9) - 4;
                const ivec3 chunk = home + ivec3(dx * kChunk, dy * kChunk, dz * kChunk);
                const ChunkTier t = StreamPolicy::desiredTier(chunk, camera, scale, s, true);
                if (t == ChunkTier::Full || t == ChunkTier::Absent)
                    continue;
                const int32_t size = tv::voxel::truncatedCellSize(static_cast<uint32_t>(t));
                ++checkedChunks;
                for (int32_t cz = chunk.z; cz < chunk.z + kChunk; cz += size) {
                    for (int32_t cy = chunk.y; cy < chunk.y + kChunk; cy += size) {
                        for (int32_t cx = chunk.x; cx < chunk.x + kChunk; cx += size) {
                            ++checkedCells;
                            if (!tv::voxel::lodIsLeaf(view, ivec3(cx, cy, cz), size)) {
                                TV_CHECK(false);
                                return;
                            }
                        }
                    }
                }
            }
        }
    }
    TV_CHECK(checkedChunks > 50);
    TV_CHECK(checkedCells > 1000);
}

// ---- Policy: update and hysteresis -----------------------------------------------------------

TV_TEST(StreamUpdateHysteresisCoarsening) {
    // One chunk [1024, 1280) x [0, 256)^2 with content; the camera d voxels left of it, scale 1.
    const ivec3 chunk(1024, 0, 0);
    FakeSource source(chunk, chunk + ivec3(kChunk));
    const StreamSettings s;
    const auto requestsFor = [&](float d, ChunkTier cur) {
        TierMap tiers;
        tiers.set(chunk, cur);
        return StreamPolicy::update(source, vec3(1024.0f - d, 100.0f, 100.0f), 1.0f, s, tiers);
    };

    // Full, L2 wanted (d = 9 >= 8.125) but 9 / 1.25 = 7.2 does not qualify: stays Full.
    TV_CHECK(requestsFor(9.0f, ChunkTier::Full).empty());
    // d = 10.5: 10.5 / 1.25 = 8.4 qualifies for L2: coarsened to L2.
    {
        const auto r = requestsFor(10.5f, ChunkTier::Full);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1) {
            TV_CHECK(r[0].tier == ChunkTier::L2);
            TV_CHECK(r[0].chunkMin == chunk);
        }
    }
    // Already L2 at d = 34 (L3 wanted, but 34 / 1.25 = 27.2 is still L2): no change.
    TV_CHECK(requestsFor(34.0f, ChunkTier::L2).empty());
    // d = 41: 41 / 1.25 = 32.8 qualifies for L3: coarsened to L3.
    {
        const auto r = requestsFor(41.0f, ChunkTier::L2);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::L3);
    }
    // L4 needs d / 1.25 >= 130: held at L3 for d = 160, released to L4 at d = 170.
    TV_CHECK(requestsFor(160.0f, ChunkTier::L3).empty());
    {
        const auto r = requestsFor(170.0f, ChunkTier::L3);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::L4);
    }
}

TV_TEST(StreamUpdateFinerImmediately) {
    const ivec3 chunk(1024, 0, 0);
    FakeSource source(chunk, chunk + ivec3(kChunk));
    const StreamSettings s;
    // Camera inside the chunk: Full at once from L4, L3 and L2.
    for (ChunkTier cur : {ChunkTier::L4, ChunkTier::L3, ChunkTier::L2}) {
        TierMap tiers;
        tiers.set(chunk, cur);
        const auto r = StreamPolicy::update(source, vec3(1100.0f, 50.0f, 50.0f), 1.0f, s, tiers);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::Full);
    }
    // L4 -> L3 as soon as d drops below the L4 threshold (d = 129 is L3): no margin.
    TierMap tiers;
    tiers.set(chunk, ChunkTier::L4);
    const auto r = StreamPolicy::update(source, vec3(1024.0f - 129.0f, 100.0f, 100.0f), 1.0f, s, tiers);
    TV_CHECK_EQ(r.size(), size_t(1));
    if (r.size() == 1)
        TV_CHECK(r[0].tier == ChunkTier::L3);
}

TV_TEST(StreamUpdateViewDistanceAndContent) {
    const ivec3 chunk(1024, 0, 0);
    FakeSource source(chunk, chunk + ivec3(kChunk));
    StreamSettings s;
    s.viewDistance = 100.0f;
    // Resident L4 at d = 120: past the view distance, but 120 / 1.25 = 96 is still inside it.
    {
        TierMap tiers;
        tiers.set(chunk, ChunkTier::L4);
        TV_CHECK(StreamPolicy::update(source, vec3(1024.0f - 120.0f, 100.0f, 100.0f), 1.0f, s, tiers).empty());
    }
    // Past 1.25 * viewDistance: released.
    {
        TierMap tiers;
        tiers.set(chunk, ChunkTier::L4);
        const auto r = StreamPolicy::update(source, vec3(1024.0f - 130.0f, 100.0f, 100.0f), 1.0f, s, tiers);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::Absent);
    }
    // A chunk without content is never requested, resident or not: a resident one is an
    // edited chunk (no source content) that the World keeps, so it is not made Absent.
    {
        FakeSource empty(chunk, chunk + ivec3(kChunk));
        empty.setEmpty(chunk);
        TierMap none;
        TV_CHECK(StreamPolicy::update(empty, vec3(1100.0f, 50.0f, 50.0f), 1.0f, StreamSettings{}, none).empty());
        TierMap resident;
        resident.set(chunk, ChunkTier::Full);
        TV_CHECK(StreamPolicy::update(empty, vec3(1100.0f, 50.0f, 50.0f), 1.0f, StreamSettings{}, resident).empty());
        TV_CHECK(StreamPolicy::update(empty, vec3(1100.0f + 5000.0f, 50.0f, 50.0f), 1.0f, s, resident).empty());
    }
}

// Only the rows of a column inside its content range are visited (mayHaveContent is called for
// them and no others), so an edited chunk above the terrain is left alone however far away.
namespace {
class RangeSource final : public ChunkSource {
public:
    RangeSource(ivec3 lo, ivec3 hi, int32_t yLo, int32_t yHi) : m_lo(lo), m_hi(hi), m_yLo(yLo), m_yHi(yHi) {}
    ivec3 boundsMin() const override { return m_lo; }
    ivec3 boundsMax() const override { return m_hi; }
    bool contentRange(int32_t, int32_t, int32_t& yMin, int32_t& yMax) const override {
        yMin = m_yLo;
        yMax = m_yHi;
        return m_yLo < m_yHi;
    }
    bool mayHaveContent(ivec3 chunkMin) const override {
        ++calls;
        return chunkMin.y < m_yHi && chunkMin.y + kChunk > m_yLo;
    }
    void generate(ivec3, ivec3, ivec3, VoxelTree&) const override {}
    mutable int calls = 0;

private:
    ivec3 m_lo;
    ivec3 m_hi;
    int32_t m_yLo;
    int32_t m_yHi;
};
} // namespace

TV_TEST(StreamUpdateVisitsContentRowsOnly) {
    // Eight-chunk-high bounds; content in the bottom chunk row only.
    RangeSource source(ivec3(0, 0, 0), ivec3(kChunk, 8 * kChunk, kChunk), 0, kChunk);
    TierMap tiers;
    tiers.set(ivec3(0, 5 * kChunk, 0), ChunkTier::Full); // edited, above the content
    const auto r = StreamPolicy::update(source, vec3(10.0f, 10.0f, 10.0f), 1.0f, StreamSettings{}, tiers);
    // Only the row y = 0 is visited, and it is wanted Full: one request, none for the edit.
    TV_CHECK_EQ(source.calls, 1);
    TV_CHECK_EQ(r.size(), size_t(1));
    if (r.size() == 1) {
        TV_CHECK(r[0].chunkMin == ivec3(0, 0, 0));
        TV_CHECK(r[0].tier == ChunkTier::Full);
    }
}

// The content-range bounds: a column whose content lies inside [yLo, yHi) gets requests only there.
TV_TEST(StreamUpdateRangeSkipsEmptyColumns) {
    RangeSource source(ivec3(0, 0, 0), ivec3(2 * kChunk, 4 * kChunk, 2 * kChunk), 0, 0);
    TierMap none;
    const auto r = StreamPolicy::update(source, vec3(10.0f, 10.0f, 10.0f), 1.0f, StreamSettings{}, none);
    TV_CHECK(r.empty());
    TV_CHECK_EQ(source.calls, 0);
}

TV_TEST(StreamUpdateSortedByDistance) {
    // Every chunk of a slab is absent and has content: requests come nearest first, ties by z, y, x.
    FakeSource source(ivec3(0, 0, 0), ivec3(2048, 256, 2048));
    const TierMap none;
    const auto requests = StreamPolicy::update(source, vec3(900.0f, 100.0f, 900.0f), 1.0f, StreamSettings{}, none);
    TV_CHECK(requests.size() > 4);
    for (size_t i = 0; i + 1 < requests.size(); ++i) {
        const StreamRequest& a = requests[i];
        const StreamRequest& b = requests[i + 1];
        TV_CHECK(a.distance <= b.distance);
        if (a.distance == b.distance) {
            const bool ordered = a.chunkMin.z < b.chunkMin.z ||
                                 (a.chunkMin.z == b.chunkMin.z &&
                                  (a.chunkMin.y < b.chunkMin.y ||
                                   (a.chunkMin.y == b.chunkMin.y && a.chunkMin.x <= b.chunkMin.x)));
            TV_CHECK(ordered);
        }
    }
    // The camera's own chunk is first, at distance 0, and Full.
    if (!requests.empty()) {
        TV_CHECK(requests[0].chunkMin == ivec3(768, 0, 768));
        TV_CHECK(requests[0].tier == ChunkTier::Full);
        TV_CHECK(requests[0].distance == 0.0f);
    }
}

// ---- Terrain source and watertight terrain ---------------------------------------------------

// Chunk-by-chunk generation through terrainSource equals the whole-region build, for both
// watertight settings; mayHaveContent is never false for a chunk that has voxels. Bricks are
// compared inside each chunk's part of the terrain region (chunk voxels outside it are counted),
// which keeps Debug builds fast; NDEBUG builds also check the 512 and 1024 terrains.
#ifdef NDEBUG
constexpr uint32_t kSourceSizes[] = {256, 512, 1024};
#else
constexpr uint32_t kSourceSizes[] = {256};
#endif

TV_TEST(TerrainSourceMatchesWholeRegion) {
    for (uint32_t size : kSourceSizes) {
        for (bool watertight : {false, true}) {
            VoxelTree whole(8);
            tv::world::buildTerrain(whole, size, watertight);
            const auto source = tv::world::terrainSource(size, watertight);
            const ivec3 lo = source->boundsMin();
            const ivec3 hi = source->boundsMax();
            uint64_t total = 0;
            int chunksWithVoxels = 0;
            for (int32_t z = lo.z - lo.z % kChunk; z < hi.z; z += kChunk) {
                for (int32_t y = lo.y - lo.y % kChunk; y < hi.y; y += kChunk) {
                    for (int32_t x = lo.x - lo.x % kChunk; x < hi.x; x += kChunk) {
                        const ivec3 chunkMin(x, y, z);
                        VoxelTree chunk(kChunkLevel);
                        source->generate(chunkMin, ivec3(0), ivec3(kChunk), chunk);
                        const uint64_t count = chunk.stats().voxelCount;
                        total += count;
                        if (count > 0) {
                            ++chunksWithVoxels;
                            TV_CHECK(source->mayHaveContent(chunkMin));
                        }
                        // The terrain region inside this chunk, in chunk-local coordinates.
                        ivec3 cLo;
                        ivec3 cHi;
                        for (int a = 0; a < 3; ++a) {
                            cLo[a] = std::clamp(lo[a] - chunkMin[a], 0, kChunk);
                            cHi[a] = std::clamp(hi[a] - chunkMin[a], 0, kChunk);
                        }
                        const bool inRegion = cLo.x < cHi.x && cLo.y < cHi.y && cLo.z < cHi.z;
                        // Nothing outside the terrain region ...
                        TV_CHECK(count == (inRegion ? solidIn(chunk, cLo, cHi) : 0));
                        // ... and the region part equals the whole build.
                        if (inRegion)
                            TV_CHECK(sameBricks(chunk, whole, cLo, cHi, chunkMin));
                    }
                }
            }
            TV_CHECK(total == whole.stats().voxelCount);
            TV_CHECK(chunksWithVoxels > 0);
        }
    }
}

// A sub-box generates exactly the voxels of the full chunk inside it; the sub-boxes that
// together cover the chunk rebuild it.
TV_TEST(TerrainSourceWindows) {
    const auto source = tv::world::terrainSource(512, false);
    const ivec3 lo = source->boundsMin();
    const ivec3 hi = source->boundsMax();
    // Chunks outside the bounds have no content.
    TV_CHECK(!source->mayHaveContent(ivec3(0, 0, 0)));
    TV_CHECK(!source->mayHaveContent(ivec3(hi.x + kChunk, lo.y, lo.z)));
    TV_CHECK(!source->mayHaveContent(ivec3(lo.x, 0, lo.z)));

    const ivec3 chunkMin(lo.x - lo.x % kChunk, lo.y - lo.y % kChunk, lo.z - lo.z % kChunk);
    VoxelTree full(kChunkLevel);
    source->generate(chunkMin, ivec3(0), ivec3(kChunk), full);

    // Sub-box [64, 192) x [0, 256) x [0, 128).
    const ivec3 subLo(64, 0, 0);
    const ivec3 subHi(192, 256, 128);
    VoxelTree part(kChunkLevel);
    source->generate(chunkMin, subLo, subHi, part);
    TV_CHECK(solidIn(part, subLo, subHi) > 0);
    TV_CHECK(sameBricks(part, full, subLo, subHi, ivec3(0)));
    // Nothing outside the sub-box: the total equals the solid count inside it.
    TV_CHECK(part.stats().voxelCount == solidIn(full, subLo, subHi));

    // Three x slabs cover the chunk and rebuild it.
    VoxelTree rest(kChunkLevel);
    source->generate(chunkMin, ivec3(0), ivec3(64, 256, 256), rest);
    source->generate(chunkMin, ivec3(64, 0, 0), ivec3(192, 256, 256), rest);
    source->generate(chunkMin, ivec3(192, 0, 0), ivec3(256, 256, 256), rest);
    TV_CHECK(sameBricks(rest, full, ivec3(0), ivec3(kChunk)));
    TV_CHECK(rest.stats().voxelCount == full.stats().voxelCount);
}

TV_TEST(TerrainBuildTerrainEqualsScene) {
    // buildScene's terrain is buildTerrain(watertight = false): the same arrays, byte for byte.
    VoxelTree scene(8);
    tv::world::buildScene(scene, tv::world::SceneKind::Terrain, 256);
    VoxelTree terrain(8);
    tv::world::buildTerrain(terrain, 256, false);
    TV_CHECK(sameArrays(scene, terrain));
    TV_CHECK(scene.validate());
    TV_CHECK(terrain.stats().voxelCount > 0);
}

// Holes below the surface: solid voxels missing between a column's top and its lowest 4-neighbour's
// top (neighbours outside the region count as the column's own top), over the box [lo, hi).
int32_t countHoles(const VoxelTree& tree, ivec3 lo, ivec3 hi) {
    const int32_t w = hi.x - lo.x;
    const int32_t d = hi.z - lo.z;
    std::vector<int32_t> top(static_cast<size_t>(w) * static_cast<size_t>(d), -1);
    const auto at = [&](int32_t x, int32_t z) -> int32_t& {
        return top[static_cast<size_t>(x) + static_cast<size_t>(z) * static_cast<size_t>(w)];
    };
    for (int32_t z = 0; z < d; ++z) {
        for (int32_t x = 0; x < w; ++x) {
            for (int32_t y = hi.y - 1; y >= lo.y; --y) {
                if (tree.isSolid(ivec3(lo.x + x, y, lo.z + z))) {
                    at(x, z) = y;
                    break;
                }
            }
        }
    }
    int32_t holes = 0;
    for (int32_t z = 0; z < d; ++z) {
        for (int32_t x = 0; x < w; ++x) {
            const int32_t h = at(x, z);
            if (h < 0)
                continue;
            int32_t lowest = h;
            const int32_t nx[4] = {x - 1, x + 1, x, x};
            const int32_t nz[4] = {z, z, z - 1, z + 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] >= 0 && nx[k] < w && nz[k] >= 0 && nz[k] < d)
                    lowest = std::min(lowest, at(nx[k], nz[k]));
            }
            // A neighbour below the region floor (or empty) reaches the floor only.
            lowest = std::max(lowest, lo.y);
            for (int32_t y = lowest; y <= h; ++y) {
                if (!tree.isSolid(ivec3(lo.x + x, y, lo.z + z)))
                    ++holes;
            }
        }
    }
    return holes;
}

// A steep terrain (heights vary by more than the shell over one column) so that the watertight
// rule adds voxels.
tv::world::TerrainDesc steepDesc(bool watertight) {
    tv::world::TerrainDesc d;
    d.minCorner = ivec3(192, 0, 192); // straddles the chunk edge at x = z = 256
    d.maxExclusive = ivec3(320, 160, 320);
    d.baseHeight = 60.0f;
    d.amplitude = 120.0f;
    d.wavelength = 48.0f;
    d.octaves = 6;
    d.seed = 7;
    d.shell = 3;
    d.watertight = watertight;
    return d;
}

// Watertight: each column's solid run reaches down to its lowest 4-neighbour's top. The plain
// (shell only) terrain has holes on the same steep ground.
TV_TEST(TerrainWatertightFillsToLowestNeighbour) {
    VoxelTree watertight(8);
    tv::world::generateTerrain(watertight, steepDesc(true));
    VoxelTree plain(8);
    tv::world::generateTerrain(plain, steepDesc(false));
    TV_CHECK(watertight.stats().voxelCount > plain.stats().voxelCount);
    const ivec3 lo = steepDesc(true).minCorner;
    const ivec3 hi = steepDesc(true).maxExclusive;
    TV_CHECK_EQ(countHoles(watertight, lo, hi), 0);
    TV_CHECK(countHoles(plain, lo, hi) > 0);

    // The scene-size terrains are watertight too (no holes), and buildTerrain's watertight output
    // is what terrainSource streams (checked voxel by voxel in TerrainSourceMatchesWholeRegion).
    VoxelTree sized(8);
    tv::world::buildTerrain(sized, 64, true);
    const auto source = tv::world::terrainSource(64, true);
    TV_CHECK_EQ(countHoles(sized, source->boundsMin(), source->boundsMax()), 0);
}

// Chunk by chunk, a steep watertight terrain with origin = chunkMin equals the whole region: the
// neighbour rule reads heights across chunk edges from the full region.
TV_TEST(TerrainOriginChunkByChunkWatertight) {
    const tv::world::TerrainDesc desc = steepDesc(true);
    VoxelTree whole(8);
    tv::world::generateTerrain(whole, desc);
    uint64_t total = 0;
    for (int32_t z = 0; z < 512; z += kChunk) {
        for (int32_t x = 0; x < 512; x += kChunk) {
            tv::world::TerrainDesc part = desc;
            part.origin = ivec3(x, 0, z);
            VoxelTree chunk(kChunkLevel);
            tv::world::generateTerrain(chunk, part);
            total += chunk.stats().voxelCount;
            // Region part of this chunk, chunk-local.
            ivec3 cLo;
            ivec3 cHi;
            for (int a = 0; a < 3; ++a) {
                cLo[a] = std::clamp(desc.minCorner[a] - ivec3(x, 0, z)[a], 0, kChunk);
                cHi[a] = std::clamp(desc.maxExclusive[a] - ivec3(x, 0, z)[a], 0, kChunk);
            }
            if (cLo.x < cHi.x && cLo.y < cHi.y && cLo.z < cHi.z)
                TV_CHECK(sameBricks(chunk, whole, cLo, cHi, ivec3(x, 0, z)));
        }
    }
    TV_CHECK(total == whole.stats().voxelCount);
    TV_CHECK(total > 0);
}

// Origin: generating a region at origin o writes the voxels of the same world region generated
// at origin 0 (a big tree), shifted by -o.
TV_TEST(TerrainDescOriginShiftsTree) {
    tv::world::TerrainDesc desc;
    desc.minCorner = ivec3(256, 0, 256);
    desc.maxExclusive = ivec3(512, 128, 512);
    desc.baseHeight = 48.0f;
    desc.amplitude = 40.0f;
    desc.wavelength = 256.0f;
    desc.octaves = 5;
    desc.seed = 3;
    desc.shell = 4;
    desc.watertight = true;

    VoxelTree big(8);
    tv::world::generateTerrain(big, desc);

    tv::world::TerrainDesc chunked = desc;
    chunked.origin = ivec3(256, 0, 256);
    VoxelTree moved(kChunkLevel);
    tv::world::generateTerrain(moved, chunked);
    TV_CHECK(moved.stats().voxelCount > 0);
    TV_CHECK(sameBricks(moved, big, ivec3(0), ivec3(kChunk), ivec3(256, 0, 256)));
    TV_CHECK(moved.stats().voxelCount == solidIn(big, ivec3(256, 0, 256), ivec3(512, 256, 512)));
}

// ---- Terrain content bounds (cheap, conservative) and the height cache ------------------------

namespace {

// A terrain like buildScene's (size columns per side), watertight as given.
tv::world::TerrainDesc sceneLikeDesc(uint32_t size, bool watertight) {
    const int32_t half = static_cast<int32_t>(size / 2);
    const int32_t s = static_cast<int32_t>(size);
    const float fs = static_cast<float>(size);
    const ivec3 minCorner(32768 - half, 30000, 32768 - half);
    tv::world::TerrainDesc d;
    d.minCorner = minCorner;
    d.maxExclusive = minCorner + ivec3(s, s / 2, s);
    d.baseHeight = fs / 8.0f;
    d.amplitude = fs / 6.0f;
    d.wavelength = fs / 2.0f;
    d.octaves = 6;
    d.seed = 1;
    d.shell = 3;
    d.sandLine = d.baseHeight - d.amplitude * 0.25f;
    d.snowLine = d.baseHeight + d.amplitude * 0.25f;
    d.watertight = watertight;
    return d;
}

// Checks the bound of every chunk column the description's region touches (and of the 64-wide
// boxes shifted off the chunk grid): it contains the exact range; returns the largest slack
// (voxels) of the bound beyond the exact range over the exact-positive columns.
int32_t checkBoundContainsExact(const tv::world::TerrainDesc& d, int32_t maxSlack) {
    int32_t worst = 0;
    const ivec3 lo = d.minCorner;
    const ivec3 hi = d.maxExclusive;
    for (int32_t z = lo.z - lo.z % kChunk; z < hi.z; z += kChunk) {
        for (int32_t x = lo.x - lo.x % kChunk; x < hi.x; x += kChunk) {
            for (int32_t shift : {0, 64}) {
                const int32_t bx = x + shift;
                const int32_t bz = z + shift;
                int32_t eLo = 0, eHi = 0, cLo = 0, cHi = 0;
                const bool exact = tv::world::terrainStoredRange(d, bx, bz, bx + kChunk, bz + kChunk, eLo, eHi);
                const bool cheap = tv::world::terrainContentBound(d, bx, bz, bx + kChunk, bz + kChunk, cLo, cHi);
                if (!exact)
                    continue;
                TV_CHECK(cheap);
                TV_CHECK(cLo <= eLo);
                TV_CHECK(cHi >= eHi);
                if (cLo > eLo || cHi < eHi)
                    std::printf("    bound misses at (%d,%d) shift %d: exact [%d,%d] cheap [%d,%d]\n", bx, bz, shift, eLo, eHi, cLo, cHi);
                worst = std::max({worst, eLo - cLo, cHi - eHi});
            }
        }
    }
    TV_CHECK(worst <= maxSlack);
    return worst;
}

} // namespace

// The cheap bound never misses the exact stored range, for several sizes, seeds, octaves, shells
// and watertight settings (steep terrains included), and it is tight: within a few chunks.
TV_TEST(TerrainContentBoundContainsExactRange) {
    // Sizes whose exact range is cheap enough for Debug builds; NDEBUG adds the larger ones.
    std::vector<tv::world::TerrainDesc> descs;
    for (bool watertight : {false, true})
        descs.push_back(sceneLikeDesc(256, watertight));
#ifdef NDEBUG
    for (bool watertight : {false, true})
        descs.push_back(sceneLikeDesc(512, watertight));
#endif
    for (uint32_t seed : {1u, 2u, 7u}) {
        for (uint32_t octaves : {1u, 3u, 6u}) {
            tv::world::TerrainDesc d = steepDesc(seed % 2 == 0);
            d.seed = seed;
            d.octaves = octaves;
            d.shell = octaves == 1 ? 1 : 3;
            descs.push_back(d);
        }
    }
    {
        tv::world::TerrainDesc d = steepDesc(true);
        d.shell = 0; // no shell: the stored range is the whole column down to 0
        descs.push_back(d);
    }
    {
        // Heights far outside the region (region at the bottom of the height range).
        tv::world::TerrainDesc d = sceneLikeDesc(256, true);
        d.baseHeight = -300.0f;
        d.amplitude = 900.0f;
        descs.push_back(d);
    }
    int32_t worst = 0;
    for (const auto& d : descs)
        worst = std::max(worst, checkBoundContainsExact(d, 4 * kChunk));
    std::printf("    largest bound slack %d voxels over %zu descriptors\n", worst, descs.size());

#ifdef NDEBUG
    worst = std::max(worst, checkBoundContainsExact(sceneLikeDesc(2048, true), 4 * kChunk));
    std::printf("    largest bound slack with 2048 terrain %d voxels\n", worst);
#endif
}

// The per-column heights make a chunk's voxels bit-identical to the uncached generation, and a
// column's cache entry serves every y-chunk of it.
TV_TEST(TerrainHeightsCacheIdentical) {
    const tv::world::TerrainDesc d = steepDesc(true);
    for (int32_t y : {0, 256}) {
        for (int32_t z : {0, 256}) {
            for (int32_t x : {0, 256}) {
                tv::world::TerrainDesc chunked = d;
                chunked.origin = ivec3(x, y, z);
                VoxelTree plain(kChunkLevel);
                tv::world::generateTerrainWindow(plain, chunked, ivec3(x, y, z), ivec3(x + kChunk, y + kChunk, z + kChunk));
                // One field for the whole column (border included), shared by its chunks.
                const tv::world::TerrainHeights field(d, x, z, x + kChunk, z + kChunk);
                TV_CHECK(field.covers(x, z, x + kChunk, z + kChunk));
                VoxelTree cached(kChunkLevel);
                tv::world::generateTerrainWindow(cached, chunked, ivec3(x, y, z), ivec3(x + kChunk, y + kChunk, z + kChunk), &field);
                TV_CHECK(sameArrays(plain, cached));
            }
        }
    }
}

// ---- Detail floor (M13c, StreamSettings::minCell) ---------------------------------------------

// With scale 0 (no distance leaves) the floor alone picks the tier: the coarsest of L2 (8),
// L3 (32), L4 (128) with truncatedCellSize <= minCell, at any distance. Full when minCell <= 4.
TV_TEST(StreamDetailFloorDesiredTier) {
    const ivec3 chunk(0, 0, 0);
    const vec3 inside(128.0f, 128.0f, 128.0f);  // d = 0
    const vec3 far(-5000.0f, 128.0f, 128.0f);   // d = 5000
    struct Row {
        int32_t minCell;
        ChunkTier tier;
    };
    const Row rows[] = {
        {0, ChunkTier::Full}, {1, ChunkTier::Full},  {2, ChunkTier::Full},   {4, ChunkTier::Full},
        {8, ChunkTier::L2},   {16, ChunkTier::L2},   {31, ChunkTier::L2},    {32, ChunkTier::L3},
        {64, ChunkTier::L3},  {127, ChunkTier::L3},  {128, ChunkTier::L4},   {256, ChunkTier::L4},
    };
    for (const vec3& cam : {inside, far})
        for (const Row& row : rows) {
            StreamSettings s;
            s.minCell = row.minCell;
            TV_CHECK(StreamPolicy::desiredTier(chunk, cam, 0.0f, s, true) == row.tier);
        }

    // Floor and distance: the coarser of the two. At d = 5000 with scale 1 the distance gives L4,
    // above any floor up to 128; with a floor of 8 the distance tier is the coarser one.
    StreamSettings s8;
    s8.minCell = 8;
    TV_CHECK(StreamPolicy::desiredTier(chunk, far, 1.0f, s8, true) == ChunkTier::L4);
    // Inside the chunk (d = 0) the distance gives Full, so the floor decides.
    TV_CHECK(StreamPolicy::desiredTier(chunk, inside, 1.0f, s8, true) == ChunkTier::L2);
    StreamSettings s128;
    s128.minCell = 128;
    TV_CHECK(StreamPolicy::desiredTier(chunk, inside, 1.0f, s128, true) == ChunkTier::L4);

    // Content and view distance still decide Absent first.
    StreamSettings s32;
    s32.minCell = 32;
    TV_CHECK(StreamPolicy::desiredTier(chunk, far, 0.0f, s32, false) == ChunkTier::Absent);
    s32.viewDistance = 1000.0f;
    TV_CHECK(StreamPolicy::desiredTier(chunk, far, 0.0f, s32, true) == ChunkTier::Absent);
    TV_CHECK(StreamPolicy::desiredTier(chunk, inside, 0.0f, s32, true) == ChunkTier::L3);
}

// update() with the floor: a chunk is coarsened at once to the floor tier (the floor part does
// not depend on the distance, so no hysteresis applies to it) and refined at once when the floor
// drops; the distance part keeps its own hysteresis.
TV_TEST(StreamDetailFloorUpdate) {
    const ivec3 chunk(1024, 0, 0);
    FakeSource source(chunk, chunk + ivec3(kChunk));
    StreamSettings s;
    s.minCell = 32;
    const auto requestsFor = [&](float d, ChunkTier cur) {
        TierMap tiers;
        tiers.set(chunk, cur);
        return StreamPolicy::update(source, vec3(1024.0f - d, 100.0f, 100.0f), 1.0f, s, tiers);
    };
    // Full, camera 10 voxels away: the floor wants L3 (32), coarsened at once.
    {
        const auto r = requestsFor(10.0f, ChunkTier::Full);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1) {
            TV_CHECK(r[0].tier == ChunkTier::L3);
            TV_CHECK(r[0].chunkMin == chunk);
        }
    }
    // Already L3 and the camera at the chunk (d = 0): nothing to do.
    TV_CHECK(requestsFor(0.0f, ChunkTier::L3).empty());
    // L4 (too coarse for a floor of 32): refined at once to L3.
    {
        const auto r = requestsFor(0.0f, ChunkTier::L4);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::L3);
    }
    // Floor 8 and the camera far (distance tier L4 at scale 1): L4 is the coarser, so no change
    // from L4 and the floor cannot coarsen beyond the distance tier.
    StreamSettings s8;
    s8.minCell = 8;
    TierMap tiers;
    tiers.set(chunk, ChunkTier::L4);
    TV_CHECK(StreamPolicy::update(source, vec3(1024.0f - 5000.0f, 100.0f, 100.0f), 1.0f, s8, tiers).empty());
}

// The floor applies only at d >= StreamSettings::floorNear (M13c): nearer chunks keep the distance rule, so
// they can stay Full and editable; a floor of 0 applies it at every distance (the check runs).
TV_TEST(StreamDetailFloorNear) {
    const ivec3 chunk(0, 0, 0);
    // The camera at distance d in +x from the chunk's face (the chunk spans x in [0, 256)).
    const auto camAt = [](float d) { return vec3(256.0f + d, 128.0f, 128.0f); };
    StreamSettings s;
    s.minCell = 32;
    s.floorNear = 512.0f;
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(0.0f), 0.0f, s, true) == ChunkTier::Full);
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(511.0f), 0.0f, s, true) == ChunkTier::Full);
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(512.0f), 0.0f, s, true) == ChunkTier::L3);
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(5000.0f), 0.0f, s, true) == ChunkTier::L3);

    // The distance rule still decides above the floor (L4 at d = 5000 with scale 1 is coarser than L3).
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(5000.0f), 1.0f, s, true) == ChunkTier::L4);
    // Inside the floor's reach the distance rule alone: at scale 0.01, d = 100 gives Full (100 * 0.01 < 8).
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(100.0f), 0.01f, s, true) == ChunkTier::Full);

    StreamSettings all = s;
    all.floorNear = 0.0f;
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(0.0f), 0.0f, all, true) == ChunkTier::L3);
    TV_CHECK(StreamPolicy::desiredTier(chunk, camAt(511.0f), 0.0f, all, true) == ChunkTier::L3);

    // update(): a near chunk that is Full stays Full; a near chunk coarsened by an earlier far camera is
    // refined at once; a far Full chunk is coarsened to the floor tier.
    FakeSource source(chunk, chunk + ivec3(kChunk));
    const auto requestsFor = [&](float d, ChunkTier cur) {
        TierMap tiers;
        tiers.set(chunk, cur);
        return StreamPolicy::update(source, camAt(d), 0.0f, s, tiers);
    };
    TV_CHECK(requestsFor(100.0f, ChunkTier::Full).empty());
    {
        const auto r = requestsFor(100.0f, ChunkTier::L3);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1) TV_CHECK(r[0].tier == ChunkTier::Full);
    }
    // Coarsening past the floor's reach needs the policy to still ask with d / hysteresis >= floorNear (800 / 1.25).
    {
        const auto r = requestsFor(800.0f, ChunkTier::Full);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1) TV_CHECK(r[0].tier == ChunkTier::L3);
    }
}
