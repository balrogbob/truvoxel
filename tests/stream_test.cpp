// Tests for the streaming policy and hysteresis (voxel/stream.hpp) and for the terrain chunk
// source (world/scenes.hpp terrainSource, world/generators.hpp origin and watertight).
#include "voxel/stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <bit>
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
    // A chunk without content is never requested while absent ...
    {
        FakeSource empty(chunk, chunk + ivec3(kChunk));
        empty.setEmpty(chunk);
        TierMap none;
        TV_CHECK(StreamPolicy::update(empty, vec3(1100.0f, 50.0f, 50.0f), 1.0f, StreamSettings{}, none).empty());
        // ... and a resident one that lost its content becomes Absent.
        TierMap resident;
        resident.set(chunk, ChunkTier::Full);
        const auto r = StreamPolicy::update(empty, vec3(1100.0f, 50.0f, 50.0f), 1.0f, StreamSettings{}, resident);
        TV_CHECK_EQ(r.size(), size_t(1));
        if (r.size() == 1)
            TV_CHECK(r[0].tier == ChunkTier::Absent);
    }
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
