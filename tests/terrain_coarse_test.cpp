// Tests for the heightfield terrain's coarse generation (M14d, world/generators.hpp
// generateTerrainCoarse, docs/PLAN.md §6.5 "Coarse generation"): a coarse voxel is the exact LOD
// collapse (recursive half-up majority over 2x2x2) of the voxels generateTerrainWindow stores.
#include <cstdint>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/stream.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "world/generators.hpp"
#include "world/scenes.hpp"

namespace {

using tv::ivec3;
using tv::voxel::VoxelTree;
using tv::world::TerrainDesc;

constexpr int32_t kEdge = 128; // the oracle's dense extent per axis (a chunk is 256)

// Dense occupancy of [0, kEdge)^3 of an exact chunk.
std::vector<uint8_t> denseOf(const VoxelTree& chunk) {
    std::vector<uint8_t> occ(size_t(kEdge) * kEdge * kEdge, 0);
    for (int32_t z = 0; z < kEdge; z += 4)
        for (int32_t y = 0; y < kEdge; y += 4)
            for (int32_t x = 0; x < kEdge; x += 4) {
                const uint64_t mask = chunk.readBrick(ivec3(x, y, z), nullptr);
                if (mask == 0)
                    continue;
                for (uint32_t i = 0; i < 64; ++i)
                    if ((mask >> i) & 1u)
                        occ[size_t(x + int32_t(i & 3)) + size_t(kEdge) * (size_t(y + int32_t((i >> 2) & 3)) +
                            size_t(kEdge) * size_t(z + int32_t(i >> 4)))] = 1;
            }
    return occ;
}

// One halving: a cell is solid iff at least 4 of its 8 children are.
std::vector<uint8_t> halve(const std::vector<uint8_t>& in, int32_t n) {
    const int32_t m = n / 2;
    std::vector<uint8_t> out(size_t(m) * m * m, 0);
    for (int32_t z = 0; z < m; ++z)
        for (int32_t y = 0; y < m; ++y)
            for (int32_t x = 0; x < m; ++x) {
                int sum = 0;
                for (int32_t k = 0; k < 8; ++k)
                    sum += in[size_t(2 * x + (k & 1)) + size_t(n) * (size_t(2 * y + ((k >> 1) & 1)) +
                              size_t(n) * size_t(2 * z + (k >> 2)))];
                out[size_t(x) + size_t(m) * (size_t(y) + size_t(m) * size_t(z))] = sum >= 4 ? 1 : 0;
            }
    return out;
}

TerrainDesc randomDesc(uint32_t seed) {
    TerrainDesc d;
    d.minCorner = ivec3(int32_t(seed % 7), int32_t(seed % 5), int32_t(3 + seed % 11));
    d.maxExclusive = d.minCorner + ivec3(100 + int32_t(seed % 21), 100, 96 + int32_t(seed % 17));
    d.baseHeight = 30.0f + float(seed % 40);
    d.amplitude = 10.0f + float((seed * 7) % 50);
    d.wavelength = 24.0f + float((seed * 13) % 80);
    d.octaves = 3 + seed % 3;
    d.seed = seed;
    d.shell = (seed % 4 == 3) ? 0u : 1u + seed % 6;
    d.sandLine = d.baseHeight - d.amplitude * 0.25f;
    d.snowLine = d.baseHeight + d.amplitude * 0.25f;
    d.watertight = (seed % 2) == 0;
    return d;
}

// coarse occupancy == the exact chunk's recursive majority, for every f, over the whole coarse extent.
void checkSeed(uint32_t seed) {
    const TerrainDesc desc = randomDesc(seed);
    VoxelTree exact(4);
    tv::world::generateTerrainWindow(exact, desc, ivec3(0, 0, 0), ivec3(256, 256, 256));
    std::vector<uint8_t> level = denseOf(exact);
    int32_t n = kEdge;
    for (uint32_t f = 1; f <= 3; ++f) {
        level = halve(halve(level, n), n / 2);
        n /= 4;
        VoxelTree coarse(4 - f);
        tv::world::generateTerrainCoarse(coarse, desc, ivec3(0, 0, 0), f, ivec3(0, 0, 0), ivec3(256 >> (2 * f), 256 >> (2 * f), 256 >> (2 * f)));
        const int32_t e = 256 >> (2 * f);
        int32_t bad = 0;
        int32_t solid = 0;
        for (int32_t z = 0; z < e; ++z)
            for (int32_t y = 0; y < e; ++y)
                for (int32_t x = 0; x < e; ++x) {
                    const bool inside = x < n && y < n && z < n;
                    const bool want = inside && level[size_t(x) + size_t(n) * (size_t(y) + size_t(n) * size_t(z))] != 0;
                    const auto got = coarse.get(ivec3(x, y, z));
                    solid += got.has_value() ? 1 : 0;
                    if (want != got.has_value())
                        ++bad;
                    else if (got && got->material == 0)
                        ++bad;
                }
        TV_CHECK_EQ(bad, 0);
        if (f == 1) TV_CHECK(solid > 0);
        if (bad != 0)
            return;
    }
}

// ---- Brute force over whole chunks ----

constexpr int32_t kChunkEdge = 256;

// Dense occupancy of a whole exact chunk (chunk-local coordinates).
std::vector<uint8_t> denseChunk(const VoxelTree& chunk) {
    std::vector<uint8_t> occ(size_t(kChunkEdge) * kChunkEdge * kChunkEdge, 0);
    for (int32_t z = 0; z < kChunkEdge; z += 4)
        for (int32_t y = 0; y < kChunkEdge; y += 4)
            for (int32_t x = 0; x < kChunkEdge; x += 4) {
                const uint64_t mask = chunk.readBrick(ivec3(x, y, z), nullptr);
                if (mask == 0)
                    continue;
                for (uint32_t i = 0; i < 64; ++i)
                    if ((mask >> i) & 1u)
                        occ[size_t(x + int32_t(i & 3)) + size_t(kChunkEdge) * (size_t(y + int32_t((i >> 2) & 3)) +
                            size_t(kChunkEdge) * size_t(z + int32_t(i >> 4)))] = 1;
            }
    return occ;
}

int32_t chunkBase(int32_t v) { return v - (((v % kChunkEdge) + kChunkEdge) % kChunkEdge); }

// For every chunk of the region: the exact tree (desc.origin = the chunk's min corner, the window the chunk),
// 2f halvings of the "at least 4 of 8" rule (lod.hpp), against generateTerrainCoarse for f = 1..3, cell by
// cell. Returns the number of chunks compared; `solid` receives the number of solid coarse cells seen (the
// check is not vacuous), `bad` the number of differing cells.
int32_t bruteForceRegion(const TerrainDesc& region, int64_t& solid, int64_t& bad) {
    int32_t chunks = 0;
    for (int32_t cz = chunkBase(region.minCorner.z); cz < region.maxExclusive.z; cz += kChunkEdge)
        for (int32_t cx = chunkBase(region.minCorner.x); cx < region.maxExclusive.x; cx += kChunkEdge)
            for (int32_t cy = chunkBase(region.minCorner.y); cy < region.maxExclusive.y; cy += kChunkEdge) {
                const ivec3 chunkMin(cx, cy, cz);
                TerrainDesc d = region;
                d.origin = chunkMin;
                VoxelTree exact(4);
                tv::world::generateTerrainWindow(exact, d, chunkMin, chunkMin + ivec3(kChunkEdge));
                std::vector<uint8_t> level = denseChunk(exact);
                int32_t n = kChunkEdge;
                ++chunks;
                for (uint32_t f = 1; f <= 3; ++f) {
                    level = halve(halve(level, n), n / 2);
                    n /= 4;
                    VoxelTree coarse(4 - f);
                    tv::world::generateTerrainCoarse(coarse, region, chunkMin, f, ivec3(0), ivec3(n));
                    for (int32_t z = 0; z < n; ++z)
                        for (int32_t y = 0; y < n; ++y)
                            for (int32_t x = 0; x < n; ++x) {
                                const bool want = level[size_t(x) + size_t(n) * (size_t(y) + size_t(n) * size_t(z))] != 0;
                                const bool got = coarse.get(ivec3(x, y, z)).has_value();
                                solid += got ? 1 : 0;
                                if (want != got)
                                    ++bad;
                            }
                }
            }
    return chunks;
}

TerrainDesc regionDesc(ivec3 lo, ivec3 size, float base, float amp, float wave, uint32_t octaves, uint32_t seed,
                       uint32_t shell, bool watertight) {
    TerrainDesc d;
    d.minCorner = lo;
    d.maxExclusive = lo + size;
    d.baseHeight = base;
    d.amplitude = amp;
    d.wavelength = wave;
    d.octaves = octaves;
    d.seed = seed;
    d.shell = shell;
    d.sandLine = base - amp * 0.25f;
    d.snowLine = base + amp * 0.25f;
    d.watertight = watertight;
    return d;
}

// Multi-column regions (the chunk columns share a region), large y offsets (30000: the scene's, 30037: not a
// multiple of any cell size) and negative corners: the coarse voxels equal the exact chunk's recursive majority.
TV_TEST(TerrainCoarseBruteForceMultiColumn) {
    int64_t solid = 0;
    int64_t bad = 0;
    int32_t chunks = 0;
    // 2 x 2 chunk columns around the scene's centre, y offset 30000.
    chunks += bruteForceRegion(regionDesc(ivec3(32768 - 200, 30000, 32768 - 150), ivec3(400, 130, 300), 50.0f, 40.0f,
                                          110.0f, 5, 1, 3, false), solid, bad);
    // The same with the watertight rule and a y offset that is no multiple of the cell sizes, two y chunks.
    chunks += bruteForceRegion(regionDesc(ivec3(100, 30037, 100), ivec3(200, 200, 150), 120.0f, 90.0f, 70.0f, 4, 3, 5,
                                          true), solid, bad);
    // Negative corner (chunk columns at -256 and 0), no shell.
    chunks += bruteForceRegion(regionDesc(ivec3(-200, -100, -60), ivec3(230, 90, 130), 50.0f, 35.0f, 90.0f, 4, 7, 0,
                                          true), solid, bad);
    TV_CHECK(chunks >= 8);
    TV_CHECK(solid > 0);
    TV_CHECK_EQ(bad, 0);
}

TV_TEST(TerrainCoarseEqualsRecursiveMajority) {
    for (uint32_t seed = 1; seed <= 8; ++seed)
        checkSeed(seed);
}

// A window of coarse cells (a border slab) holds the same voxels as the whole chunk's there.
TV_TEST(TerrainCoarseWindowEqualsWhole) {
    const TerrainDesc desc = randomDesc(9);
    for (uint32_t f = 1; f <= 3; ++f) {
        const int32_t e = 256 >> (2 * f);
        VoxelTree whole(4 - f);
        tv::world::generateTerrainCoarse(whole, desc, ivec3(0, 0, 0), f, ivec3(0, 0, 0), ivec3(e, e, e));
        const ivec3 lo(e > 4 ? 4 : 0, 0, 0);
        const ivec3 hi(e > 4 ? 8 : e, e, e);
        VoxelTree part(4 - f);
        tv::world::generateTerrainCoarse(part, desc, ivec3(0, 0, 0), f, lo, hi);
        int32_t bad = 0;
        for (int32_t z = 0; z < e; ++z)
            for (int32_t y = 0; y < e; ++y)
                for (int32_t x = 0; x < e; ++x) {
                    const bool in = x >= lo.x && x < hi.x;
                    const auto a = whole.get(ivec3(x, y, z));
                    const auto b = part.get(ivec3(x, y, z));
                    if (in ? (a.has_value() != b.has_value() || (a && a->material != b->material)) : b.has_value())
                        ++bad;
                }
        TV_CHECK_EQ(bad, 0);
    }
}

// The streamed terrain source reports the coarse tiers.
TV_TEST(TerrainSourceCoarseLevels) {
    const auto src = tv::world::terrainSource(1024, false);
    TV_CHECK_EQ(src->coarseLevels(1), 0u);
    TV_CHECK_EQ(src->coarseLevels(2), 1u);
    TV_CHECK_EQ(src->coarseLevels(3), 2u);
    TV_CHECK_EQ(src->coarseLevels(4), 3u);
}

// Which cells of 4^level voxels over the source's footprint (and the y band of the terrain) the world's view
// holds a node in, as flags in loop order.
std::vector<uint8_t> nodeFlags(const tv::voxel::World& w, const tv::voxel::ChunkSource& src, uint32_t level) {
    std::vector<uint8_t> flags;
    const tv::voxel::TreeView view = w.view();
    const int32_t step = 1 << (2 * level);
    for (int32_t z = src.boundsMin().z - 256; z < src.boundsMax().z + 256; z += step)
        for (int32_t x = src.boundsMin().x - 256; x < src.boundsMax().x + 256; x += step)
            for (int32_t y = chunkBase(src.boundsMin().y); y < src.boundsMax().y + 256; y += step)
                flags.push_back(view.nodeAt(ivec3(x, y, z), level).has_value() ? 1 : 0);
    return flags;
}

// The terrain source streamed at the coarse tiers with coarse generation (World builds the LOD of the coarse
// tree): World::validate() (each chunk rebuilt with its own f) passes, and the coarse world agrees with the exact
// one (same source, coarse generation off) cell by cell: with keepLevel = 2, 3, 4 for L2..L4, every cell of
// keepLevel the coarse world holds a node in is one the exact world holds a node in (the exact world also keeps
// nodes whose groups the majority collapses to empty, which the coarse world never builds), and the cells one level
// up are the same set (L2, L3; at L4 the whole 512 m terrain collapses to nothing, the coarse world holds no chunk).
TV_TEST(TerrainCoarseStreamsThroughWorld) {
    const auto src = tv::world::terrainSource(512, false);
    std::vector<tv::voxel::LodMaterial> materials(16);
    for (size_t i = 0; i < materials.size(); ++i)
        materials[i].albedo = tv::vec3(0.1f + 0.05f * float(i), 0.4f, 0.8f - 0.05f * float(i));
    const tv::voxel::ChunkTier tiers[] = {tv::voxel::ChunkTier::L2, tv::voxel::ChunkTier::L3, tv::voxel::ChunkTier::L4};
    for (tv::voxel::ChunkTier tier : tiers) {
        const uint32_t keep = static_cast<uint32_t>(tier); // ChunkTier::L2 = 2: keepLevel
        uint64_t solid[2] = {0, 0};
        std::vector<uint8_t> at[2], above[2];
        for (int exact = 0; exact < 2; ++exact) {
            tv::voxel::World w(8, materials, 2);
            w.setSource(src);
            w.setCoarseGeneration(exact == 0);
            for (int32_t z = src->boundsMin().z; z < src->boundsMax().z; z += 256)
                for (int32_t x = src->boundsMin().x; x < src->boundsMax().x; x += 256)
                    for (int32_t y = src->boundsMin().y - src->boundsMin().y % 256; y < src->boundsMax().y; y += 256)
                        if (src->mayHaveContent(ivec3(x - ((x % 256) + 256) % 256, y, z - ((z % 256) + 256) % 256)))
                            w.requestTier(ivec3(x - ((x % 256) + 256) % 256, y, z - ((z % 256) + 256) % 256), tier, 0.0f);
            for (int round = 0; round < 8 && w.dirty(); ++round) {
                tv::voxel::CommitOptions opt;
                opt.wait = true;
                opt.waitBatch = 3; // a wait commit in batches of 3 jobs completes everything
                w.commit(opt);
                TV_CHECK(!w.dirty());
            }
            TV_CHECK(w.validate());
            solid[exact] = w.streamStats().contentVoxels;
            at[exact] = nodeFlags(w, *src, keep);
            above[exact] = nodeFlags(w, *src, keep + 1);
        }
        // At L2 the 3-voxel shell survives the collapse over much of the terrain, so the coarse world holds
        // content.
        if (tier == tv::voxel::ChunkTier::L2) TV_CHECK(solid[0] != 0 && solid[1] != 0);
        TV_CHECK_EQ(at[0].size(), at[1].size());
        size_t coarseCells = 0, extra = 0, differ = 0;
        for (size_t i = 0; i < at[0].size() && i < at[1].size(); ++i) {
            coarseCells += at[0][i];
            extra += (at[0][i] != 0 && at[1][i] == 0) ? 1 : 0; // a coarse cell the exact world lacks
        }
        TV_CHECK_EQ(above[0].size(), above[1].size());
        for (size_t i = 0; i < above[0].size() && i < above[1].size(); ++i)
            differ += above[0][i] != above[1][i] ? 1 : 0;
        TV_CHECK_EQ(extra, size_t(0));
        if (tier != tv::voxel::ChunkTier::L4) {
            TV_CHECK(coarseCells > 0);
            TV_CHECK_EQ(differ, size_t(0));
        }
    }
}

} // namespace
