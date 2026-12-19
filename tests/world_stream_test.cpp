// Tests for the streamed World (M12, voxel/world.hpp "Streaming"): chunk tiers requested from a
// ChunkSource, retained content, edits to Full chunks only, LOD across tier borders, budgets and
// priorities, and the truncated view against the fully resident world.
#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <iterator>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <thread>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::ChunkSource;
using tv::voxel::ChunkTier;
using tv::voxel::CommitOptions;
using tv::voxel::CommitResult;
using tv::voxel::kChunkLevel;
using tv::voxel::LodMaterial;
using tv::voxel::LodView;
using tv::voxel::Node;
using tv::voxel::NodeLod;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::StreamPolicy;
using tv::voxel::StreamSettings;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

constexpr uint32_t kRoot = 5;                     // 1024 voxels per axis: 4 x 4 x 4 chunks
constexpr int32_t kExtent = 1024;
constexpr int32_t kCh = 256;                      // chunk size
constexpr int32_t kTerrainTop = 24;               // no solid voxel at or above this height (ball top 22)

std::vector<LodMaterial> testMaterials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.1f + 0.1f * float(i), 0.5f, 0.9f - 0.1f * float(i)};
    m[6].emission = vec3{2.0f, 1.5f, 1.0f}; // the ball glows
    return m;
}

uint32_t columnHash(int32_t x, int32_t z) {
    uint32_t h = uint32_t(x) * 0x9E3779B1u ^ uint32_t(z) * 0x85EBCA77u;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return h;
}
// Terrain: 8 x 8 pillars on a 32-voxel grid (one column in 16 is solid, 4..7 voxels tall), so a
// chunk holds ~20 k voxels and the test worlds stay small. Returns the top (exclusive) of the
// column at (x, z), 0 where there is no pillar.
int32_t terrainTop(int32_t x, int32_t z) {
    if (((x + 4) & 31) >= 8 || ((z + 4) & 31) >= 8)
        return 0;
    return 4 + int32_t(columnHash((x + 4) >> 5, (z + 4) >> 5) % 4u);
}
// A small ball of radius 10 around (512, 12, 512) sticks out of the pillars (material 6, emissive).
bool inBall(ivec3 p) {
    const int32_t dx = p.x - 512, dy = p.y - 12, dz = p.z - 512;
    return dx * dx + dy * dy + dz * dz <= 100;
}
VoxelAttr attrAt(ivec3 p) {
    VoxelAttr a;
    a.material = inBall(p) ? 6 : uint16_t(1 + ((p.x >> 4) + (p.z >> 4) + (p.y >> 3)) % 4);
    return a;
}

// Deterministic terrain: solid below the terrain top plus the ball. Content only in the
// chunk layer y = 0; generate() writes whole bricks (boxes are multiples of 4).
class TestTerrain final : public ChunkSource {
public:
    ivec3 boundsMin() const override { return {0, 0, 0}; }
    ivec3 boundsMax() const override { return {kExtent, kExtent, kExtent}; }
    bool mayHaveContent(ivec3 chunkMin) const override { return chunkMin.y == 0; }
    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, VoxelTree& chunk) const override {
        for (int32_t bz = localMin.z; bz < localMax.z; bz += 4)
            for (int32_t by = localMin.y; by < localMax.y; by += 4) {
                if (by >= kTerrainTop)
                    continue;
                for (int32_t bx = localMin.x; bx < localMax.x; bx += 4) {
                    // One terrain top per column of the brick (its 16 columns), then the voxels.
                    int32_t top[16];
                    for (int32_t lz = 0; lz < 4; ++lz)
                        for (int32_t lx = 0; lx < 4; ++lx)
                            top[lz * 4 + lx] = terrainTop(chunkMin.x + bx + lx, chunkMin.z + bz + lz);
                    uint64_t mask = 0;
                    VoxelAttr attrs[64];
                    uint32_t n = 0;
                    for (int32_t lz = 0; lz < 4; ++lz)
                        for (int32_t ly = 0; ly < 4; ++ly)
                            for (int32_t lx = 0; lx < 4; ++lx) {
                                const ivec3 p{chunkMin.x + bx + lx, chunkMin.y + by + ly, chunkMin.z + bz + lz};
                                if (!(p.y < top[lz * 4 + lx] || inBall(p)))
                                    continue;
                                mask |= uint64_t(1) << (lx + 4 * ly + 16 * lz);
                                attrs[n++] = attrAt(p);
                            }
                    chunk.writeBrick(ivec3{bx, by, bz}, mask, mask != 0 ? attrs : nullptr);
                }
            }
    }
};

ivec3 chunkOriginOf(int32_t cx, int32_t cy, int32_t cz) { return {cx * kCh, cy * kCh, cz * kCh}; }

// Copies a chunk tree into the whole-world tree at origin.
void walkChunk(const VoxelTree& t, uint32_t idx, uint32_t level, ivec3 pos, ivec3 origin, VoxelTree& full) {
    const Node n = t.nodes()[idx];
    if (level == 1) {
        if (n.mask() != 0)
            full.writeBrick(origin + pos, n.mask(), &t.attrs()[n.childBase]);
        return;
    }
    uint32_t k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((n.mask() >> i) & 1u) == 0)
            continue;
        walkChunk(t, n.childBase + k++, level - 1, pos + tv::voxel::childCoord(i) * tv::voxel::levelSize(level - 1),
                  origin, full);
    }
}

// The whole terrain as one tree (edits of a test are applied to it before fromTree).
VoxelTree fullTerrain(const TestTerrain& src) {
    VoxelTree full(kRoot);
    const int32_t n = kExtent / kCh;
    for (int32_t cz = 0; cz < n; ++cz)
        for (int32_t cx = 0; cx < n; ++cx) {
            const ivec3 origin = chunkOriginOf(cx, 0, cz);
            VoxelTree chunk(kChunkLevel);
            src.generate(origin, ivec3{0, 0, 0}, ivec3{kCh, kCh, kCh}, chunk);
            walkChunk(chunk, 0, kChunkLevel, ivec3{0, 0, 0}, origin, full);
        }
    return full;
}

// Requests `tier` for every chunk column of the world (layer 0 holds the content).
void requestAll(World& w, ChunkTier tier) {
    const int32_t n = kExtent / kCh;
    for (int32_t cz = 0; cz < n; ++cz)
        for (int32_t cx = 0; cx < n; ++cx)
            w.requestTier(chunkOriginOf(cx, 0, cz), tier, 0.0f);
}

// Structure and LOD of two worlds equal by content (flat arrays may be laid out differently).
bool sameLodAt(const World& a, uint32_t ia, const World& b, uint32_t ib) {
    const NodeLod& x = a.lodNodes()[ia];
    const NodeLod& y = b.lodNodes()[ib];
    if (x.collapsed() != y.collapsed() || x.exposed() != y.exposed() || x.groups != y.groups)
        return false;
    const uint32_t count = 1 + uint32_t(std::popcount(x.groups));
    for (uint32_t k = 0; k < count; ++k) {
        const auto& p = a.lodRecords()[x.recordBase + k];
        const auto& q = b.lodRecords()[y.recordBase + k];
        if (p.albedo != q.albedo || p.emission != q.emission || p.normalMaterial != q.normalMaterial)
            return false;
    }
    return true;
}

bool sameSubtree(const World& a, uint32_t ia, const World& b, uint32_t ib, uint32_t level) {
    const TreeView va = a.view();
    const TreeView vb = b.view();
    const Node na = va.nodes[ia];
    const Node nb = vb.nodes[ib];
    if (na.mask() != nb.mask() || na.reserved != nb.reserved)
        return false;
    if (!sameLodAt(a, ia, b, ib))
        return false;
    const uint32_t pc = uint32_t(std::popcount(na.mask()));
    if (level == 1) {
        for (uint32_t k = 0; k < pc; ++k)
            if (!(va.attrs[na.childBase + k] == vb.attrs[nb.childBase + k]))
                return false;
        return true;
    }
    for (uint32_t k = 0; k < pc; ++k)
        if (!sameSubtree(a, na.childBase + k, b, nb.childBase + k, level - 1))
            return false;
    return true;
}

bool sameWorld(const World& a, const World& b) {
    return a.rootLevel() == b.rootLevel() && sameSubtree(a, 0, b, 0, a.rootLevel());
}

std::vector<ivec3> probes(std::mt19937& rng, int count) {
    std::vector<ivec3> out;
    for (int i = 0; i < count; ++i)
        out.push_back(ivec3{int32_t(rng() % kExtent), int32_t(rng() % 40), int32_t(rng() % kExtent)});
    // Points near chunk faces of the content layer.
    for (int i = 0; i < count; ++i) {
        const int32_t face = int32_t(rng() % 4) * kCh;
        out.push_back(ivec3{face + int32_t(rng() % 3) - 1, int32_t(rng() % 40), int32_t(rng() % kExtent)});
        out.push_back(ivec3{int32_t(rng() % kExtent), int32_t(rng() % 40), face + int32_t(rng() % 3) - 1});
    }
    return out;
}

bool sameHit(const RayHit& a, const RayHit& b) {
    return a.hit == b.hit && a.t == b.t && a.voxel == b.voxel && a.normal == b.normal && a.attr == b.attr &&
           a.lodLevel == b.lodLevel;
}

ChunkTier tierForCell(int32_t cx, int32_t cz) {
    static constexpr ChunkTier kCycle[4] = {ChunkTier::Full, ChunkTier::L2, ChunkTier::L3, ChunkTier::L4};
    return kCycle[(cx + 2 * cz) % 4];
}

// ---- M12 review fixes: crust, record helper ----

// A two-layer crust over the 2 x 2 chunk columns at the origin (top at y 8..11, lamp columns of
// material 6 in blocks of 32 x 32 columns): dense surface content for the ray test.
int32_t crustTop(int32_t x, int32_t z) { return 8 + int32_t(columnHash(x >> 3, z >> 3) % 4u); }
bool crustLamp(int32_t x, int32_t z) { return columnHash(x >> 5, z >> 5) % 13u == 0u; }
bool crustAt(ivec3 p) {
    const int32_t top = crustTop(p.x, p.z);
    return p.y >= top - 2 && p.y < top;
}
VoxelAttr crustAttrAt(ivec3 p) {
    VoxelAttr a;
    a.material = crustLamp(p.x, p.z) ? 6 : uint16_t(1 + ((p.x >> 4) + (p.z >> 4)) % 4);
    return a;
}

class TestCrust final : public ChunkSource {
public:
    ivec3 boundsMin() const override { return {0, 0, 0}; }
    ivec3 boundsMax() const override { return {kExtent, kExtent, kExtent}; }
    bool mayHaveContent(ivec3 chunkMin) const override {
        return chunkMin.y == 0 && chunkMin.x < 2 * kCh && chunkMin.z < 2 * kCh;
    }
    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, VoxelTree& chunk) const override {
        for (int32_t bz = localMin.z; bz < localMax.z; bz += 4)
            for (int32_t by = localMin.y; by < localMax.y; by += 4) {
                if (by >= 12) // the crust lies below y = 12
                    continue;
                for (int32_t bx = localMin.x; bx < localMax.x; bx += 4) {
                    uint64_t mask = 0;
                    VoxelAttr attrs[64];
                    uint32_t n = 0;
                    for (int32_t lz = 0; lz < 4; ++lz)
                        for (int32_t ly = 0; ly < 4; ++ly)
                            for (int32_t lx = 0; lx < 4; ++lx) {
                                const ivec3 p{chunkMin.x + bx + lx, chunkMin.y + by + ly, chunkMin.z + bz + lz};
                                if (!crustAt(p))
                                    continue;
                                mask |= uint64_t(1) << (lx + 4 * ly + 16 * lz);
                                attrs[n++] = crustAttrAt(p);
                            }
                    chunk.writeBrick(ivec3{bx, by, bz}, mask, mask != 0 ? attrs : nullptr);
                }
            }
    }
};

VoxelTree crustTree(const TestCrust& src) {
    VoxelTree full(kRoot);
    for (int32_t cz = 0; cz < 2; ++cz)
        for (int32_t cx = 0; cx < 2; ++cx) {
            const ivec3 origin = chunkOriginOf(cx, 0, cz);
            VoxelTree chunk(kChunkLevel);
            src.generate(origin, ivec3{0, 0, 0}, ivec3{kCh, kCh, kCh}, chunk);
            walkChunk(chunk, 0, kChunkLevel, ivec3{0, 0, 0}, origin, full);
        }
    return full;
}

// The record of a LOD hit has the same appearance in both worlds (indices may differ).
bool sameRecord(const RayHit& a, const World& wa, const RayHit& b, const World& wb) {
    if (a.lodLevel == 0)
        return true;
    const auto& p = wa.lodRecords()[a.lodRecord];
    const auto& q = wb.lodRecords()[b.lodRecord];
    return p.albedo == q.albedo && p.emission == q.emission && p.normalMaterial == q.normalMaterial;
}

} // namespace

// A world built from every chunk column Full (from the source) equals the world fromTree builds
// from the same content: structure, LOD, get() and the statistics.
TV_TEST(WorldStreamAllFullMatchesFromTree) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    const CommitResult r = w.commit(opt);
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());
    TV_CHECK(!w.hasTruncation());
    TV_CHECK(r.chunksStreamed > 0);
    const VoxelTree full = fullTerrain(*src);
    const World ref = World::fromTree(full, mats, 2);
    TV_CHECK(ref.validate());
    TV_CHECK(sameWorld(w, ref));
    TV_CHECK_EQ(w.chunkCount(), ref.chunkCount());
    TV_CHECK_EQ(w.voxelCount(), full.stats().voxelCount);
    const World::StreamStats st = w.streamStats();
    TV_CHECK_EQ(st.contentVoxels, full.stats().voxelCount);
    TV_CHECK_EQ(st.chunks[uint32_t(ChunkTier::Full)], ref.chunkCount());
    TV_CHECK(st.generated > 0);
    std::mt19937 rng(0x5712);
    for (ivec3 p : probes(rng, 400))
        TV_CHECK(w.get(p) == full.get(p));
}

// Tiers chosen by the stream policy (the camera outside the world, so every tier occurs): the
// truncated view validates, and its ray casts (LOD on, with the same LOD scale) equal those of
// the fully resident world.
TV_TEST(WorldStreamPolicyTiersRaysMatchFull) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    // 30 rows: a chunk is L2 from ~120 voxels away, L3 from ~480 and L4 from ~1920 (the
    // 1024-voxel world then has Full, L2 and L3 chunks).
    const float scale = tv::voxel::lodScale(2.0f, 0.5f, 30);
    StreamSettings settings;
    settings.streamBias = 2.0f;
    const vec3 camera{300.0f, 120.0f, 512.0f};
    World w(kRoot, mats, 2);
    w.setSource(src);
    int coarse = 0;
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cx = 0; cx < 4; ++cx) {
            const ivec3 origin = chunkOriginOf(cx, 0, cz);
            const ChunkTier t = StreamPolicy::desiredTier(origin, camera, scale, settings, src->mayHaveContent(origin));
            coarse += (t != ChunkTier::Full && t != ChunkTier::Absent) ? 1 : 0;
            w.requestTier(origin, t, 0.0f);
        }
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    TV_CHECK(w.validate());
    TV_CHECK(coarse > 0);
    TV_CHECK(w.hasTruncation());
    TV_CHECK(w.streamStats().chunks[uint32_t(ChunkTier::Full)] > 0);
    const VoxelTree full = fullTerrain(*src);
    const World ref = World::fromTree(full, mats, 2);
    const LodView lodStream{w.lodNodes(), camera, scale, 0, w.lodRecords()};
    const LodView lodFull{ref.lodNodes(), camera, scale, 0, ref.lodRecords()};
    std::mt19937 rng(0x7A11);
    int mismatches = 0;
    int hits = 0;
    for (int i = 0; i < 4000; ++i) {
        // Aim at a random pillar column (see terrainTop: (x + 4) & 31 < 8), low down.
        const vec3 target{float(32 * int32_t(rng() % 32) + int32_t(rng() % 8) - 4), float(rng() % 3),
                          float(32 * int32_t(rng() % 32) + int32_t(rng() % 8) - 4)};
        const Ray ray{camera, tv::normalize(target - camera)};
        const RayHit a = tv::voxel::raycast(w.view(), ray, 4000.0f, &lodStream);
        const RayHit b = tv::voxel::raycast(ref.view(), ray, 4000.0f, &lodFull);
        hits += b.hit ? 1 : 0;
        if (!sameHit(a, b))
            ++mismatches;
    }
    TV_CHECK(hits > 10);   // the LOD view drops most far pillars; a few still hit
    TV_CHECK_EQ(mismatches, 0);
}

// Every tier, changed back and forth on one chunk, validates; the content returns exactly.
TV_TEST(WorldStreamTierChangesRestoreContent) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    const ivec3 x = chunkOriginOf(1, 0, 1);
    // Every tier, promoted and demoted (validate() costs ~0.1 s per call here, so six steps).
    const ChunkTier sequence[] = {ChunkTier::L2, ChunkTier::L4, ChunkTier::L2,
                                  ChunkTier::Full, ChunkTier::L3, ChunkTier::Full};
    for (ChunkTier t : sequence) {
        w.requestTier(x, t, 0.0f);
        const CommitResult r = w.commit(opt);
        TV_CHECK(r.chunksStreamed == 1);
        TV_CHECK(w.chunkTier(x) == t);
        TV_CHECK(w.requestedTier(x) == t);
        TV_CHECK(w.validate());
        TV_CHECK(w.hasTruncation() == (t != ChunkTier::Full));
        // Generated and never edited: the source regenerates it, nothing is retained.
        TV_CHECK_EQ(w.streamStats().retained, 0u);
    }
    const World ref = World::fromTree(fullTerrain(*src), mats, 2);
    TV_CHECK(sameWorld(w, ref));
}

// A Full chunk edited, demoted and promoted again keeps its edits (the edited tree is retained);
// the demoted tier is valid meanwhile and the edits are back when Full.
TV_TEST(WorldStreamEditsSurviveDemotion) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    VoxelTree expect = fullTerrain(*src);
    const ivec3 x = chunkOriginOf(1, 0, 1);
    const ivec3 pErase = x + ivec3{92, 2, 92};     // on a pillar
    const ivec3 pSet = x + ivec3{50, 12, 60};
    const VoxelAttr added{6, 0};
    TV_CHECK(expect.get(pErase).has_value());
    TV_CHECK(w.erase(pErase));
    TV_CHECK(w.set(pSet, added));
    expect.erase(pErase);
    expect.set(pSet, added);
    w.commit(opt);
    TV_CHECK(w.validate());

    w.requestTier(x, ChunkTier::L3, 0.0f);
    w.commit(opt);
    TV_CHECK(w.chunkTier(x) == ChunkTier::L3);
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.streamStats().retained, 1u);     // edited: the tree is kept
    TV_CHECK(!w.get(pSet).has_value());            // coarse chunks read as empty

    w.requestTier(x, ChunkTier::Full, 0.0f);
    w.commit(opt);
    TV_CHECK(w.chunkTier(x) == ChunkTier::Full);
    TV_CHECK(w.validate());
    TV_CHECK(w.get(pSet) == std::optional<VoxelAttr>(added));
    TV_CHECK(!w.get(pErase).has_value());
    TV_CHECK_EQ(w.streamStats().retained, 0u);
    TV_CHECK(sameWorld(w, World::fromTree(expect, mats, 2)));
}

// Edits that land in coarse or absent chunks of a World with a source are dropped and counted;
// Full chunks still take edits.
TV_TEST(WorldStreamEditsIntoCoarseDropped) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    const ivec3 x = chunkOriginOf(1, 0, 1);
    w.requestTier(x, ChunkTier::L2, 0.0f);
    w.commit(opt);
    TV_CHECK(w.validate());
    const uint64_t before = w.streamStats().editsDropped;
    const VoxelAttr attr{3, 0};
    TV_CHECK(!w.set(x + ivec3{10, 10, 10}, attr));
    TV_CHECK(!w.erase(x + ivec3{100, 30, 100}));
    w.fillBox(x, x + ivec3{kCh, kCh, kCh}, attr);
    w.eraseBox(x, x + ivec3{kCh, kCh, kCh});
    w.writeBrick(x, 0xFull, std::vector<VoxelAttr>(4, attr).data());
    TV_CHECK(w.streamStats().editsDropped >= before + 4);
    TV_CHECK(!w.get(x + ivec3{100, 30, 100}).has_value());
    TV_CHECK_EQ(w.readBrick(x), 0ull);
    // An edit into a chunk the source has no content for (layer 1) creates it Full (see
    // WorldStreamEditCreatesEmptyFullChunk); it is not counted as dropped.
    const uint64_t droppedBeforeAir = w.streamStats().editsDropped;
    TV_CHECK(w.set(chunkOriginOf(1, 1, 1) + ivec3{5, 5, 5}, attr));
    TV_CHECK_EQ(w.streamStats().editsDropped, droppedBeforeAir);
    w.erase(chunkOriginOf(1, 1, 1) + ivec3{5, 5, 5});
    // A Full chunk takes its edit.
    TV_CHECK(w.set(chunkOriginOf(0, 0, 1) + ivec3{10, 200, 10}, attr));
    w.commit(opt);
    TV_CHECK(w.validate());
    TV_CHECK(w.chunkTier(x) == ChunkTier::L2);
}

// A Full chunk edited at its +x face changes the LOD of its coarse neighbour's border: the
// neighbour is rebuilt, and the world still validates.
TV_TEST(WorldStreamBorderEditRebuildsCoarseNeighbour) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    const ivec3 a = chunkOriginOf(1, 0, 1);
    const ivec3 b = chunkOriginOf(2, 0, 1);
    w.requestTier(b, ChunkTier::L2, 0.0f);
    w.commit(opt);
    TV_CHECK(w.validate());
    w.eraseBox(a + ivec3{kCh - 4, 0, 0}, a + ivec3{kCh, 90, kCh});
    const CommitResult r = w.commit(opt);
    TV_CHECK(r.chunksRebuilt >= 1);   // the edited chunk
    TV_CHECK(r.chunksLodRebuilt >= 1); // its coarse neighbour's border LOD
    TV_CHECK(w.chunkTier(b) == ChunkTier::L2);
    TV_CHECK(w.validate());
}

// Requests are submitted at most maxChunks per commit, nearest first (one worker, so results
// are integrated in submission order: the chunks committed form a prefix of the priority order).
TV_TEST(WorldStreamBudgetAndPriorityOrder) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 1);
    w.setSource(src);
    const vec3 camera{-300.0f, 120.0f, 512.0f};
    std::vector<std::pair<float, ivec3>> order;
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cx = 0; cx < 4; ++cx) {
            const ivec3 o = chunkOriginOf(cx, 0, cz);
            const vec3 center = vec3{float(o.x + 128), 0.0f, float(o.z + 128)};
            const float d = tv::length(center - vec3{camera.x, 0.0f, camera.z});
            order.push_back({d, o});
        }
    std::sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (const auto& [d, o] : order)
        w.requestTier(o, ChunkTier::Full, d);
    uint32_t pending = w.streamStats().requestsPending;
    TV_CHECK_EQ(pending, 16u);
    CommitOptions opt;
    opt.maxChunks = 2;
    int commits = 0;
    while ((pending > 0 || w.dirty()) && commits < 5000) {
        ++commits;
        w.commit(opt);
        const uint32_t now = w.streamStats().requestsPending;
        TV_CHECK(pending - now <= 2u);
        pending = now;
        bool missing = false;
        for (const auto& [d, o] : order) {
            const bool committed = w.chunkTier(o) != ChunkTier::Absent;
            TV_CHECK(!(committed && missing));
            missing = missing || !committed;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TV_CHECK(!w.dirty());
    TV_CHECK(commits > 8); // at least 8 commits of 2
    TV_CHECK(w.validate());
    TV_CHECK(w.streamStats().chunks[uint32_t(ChunkTier::Full)] == 16u);
}

// wait drains every request whatever the budget; every requested tier is then committed.
TV_TEST(WorldStreamWaitDrainsRequests) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cx = 0; cx < 4; ++cx)
            w.requestTier(chunkOriginOf(cx, 0, cz), tierForCell(cx, cz), float(cx + cz));
    w.requestTier(chunkOriginOf(0, 0, 0), ChunkTier::Absent, 0.0f); // a request to drop
    CommitOptions opt;
    opt.maxChunks = 1;
    opt.wait = true;
    w.commit(opt);
    TV_CHECK(!w.dirty());
    TV_CHECK_EQ(w.streamStats().requestsPending, 0u);
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cx = 0; cx < 4; ++cx) {
            const ivec3 o = chunkOriginOf(cx, 0, cz);
            const ChunkTier want = (cx == 0 && cz == 0) ? ChunkTier::Absent : tierForCell(cx, cz);
            TV_CHECK(w.chunkTier(o) == want);
            TV_CHECK(w.requestedTier(o) == want);
        }
    TV_CHECK(w.validate());
}

// chunksChanged lists the chunks whose tier changed (and only them, with no edits).
TV_TEST(WorldStreamChunksChangedListsTierChanges) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    const ivec3 a = chunkOriginOf(1, 0, 1);
    const ivec3 b = chunkOriginOf(2, 0, 2);
    const ivec3 c = chunkOriginOf(0, 0, 3);
    w.requestTier(a, ChunkTier::L2, 0.0f);
    w.requestTier(b, ChunkTier::L3, 0.0f);
    w.requestTier(c, ChunkTier::Absent, 0.0f);
    const CommitResult r = w.commit(opt);
    std::vector<ivec3> want{a, b, c};
    std::sort(want.begin(), want.end(), [](ivec3 p, ivec3 q) {
        if (p.z != q.z)
            return p.z < q.z;
        if (p.y != q.y)
            return p.y < q.y;
        return p.x < q.x;
    });
    TV_CHECK_EQ(r.chunksChanged.size(), 3u);
    TV_CHECK(r.chunksChanged.size() == want.size());
    for (size_t i = 0; i < want.size() && i < r.chunksChanged.size(); ++i)
        TV_CHECK(r.chunksChanged[i] == want[i]);
    TV_CHECK_EQ(r.chunksStreamed, 3u);
    TV_CHECK_EQ(r.chunksRebuilt, 0u);
    TV_CHECK(w.chunkTier(c) == ChunkTier::Absent);
    TV_CHECK(w.validate());
}

// Without a source, a coarse chunk keeps its full tree (retained), so promoting it restores
// exactly the content fromTree built.
TV_TEST(WorldStreamNoSourceCoarseRetainsAndRestores) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    const VoxelTree full = fullTerrain(*src);
    World w = World::fromTree(full, mats, 2);
    const World ref = World::fromTree(full, mats, 2);
    const ivec3 x = chunkOriginOf(1, 0, 1);
    CommitOptions opt;
    opt.wait = true;
    w.requestTier(x, ChunkTier::L3, 0.0f);
    w.commit(opt);
    TV_CHECK(w.chunkTier(x) == ChunkTier::L3);
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.streamStats().retained, 1u);
    w.requestTier(x, ChunkTier::Full, 0.0f);
    w.commit(opt);
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.streamStats().retained, 0u);
    TV_CHECK(sameWorld(w, ref));
}

// Dense surface, the truncated view against the resident one: the crust (2 x 2 chunk columns,
// about 0.5 M voxels) is streamed at each coarse tier alone (the camera at that tier's distance
// band) and in mixes (cameras whose chunks take Full/L2/L3, so rays cross chunk faces between
// tiers). The policy's distances make every truncated group a leaf at this LOD scale (streamBias
// 2 <= lodBias 2), so the views agree exactly: cell, t, normal, lodLevel and record content.
// "Hits in coarse chunks" counts the LOD hits whose chunk is coarse (not the truncated groups
// themselves).
TV_TEST(WorldStreamCrustTiersRaysMatchFull) {
    auto src = std::make_shared<TestCrust>();
    const std::vector<LodMaterial> mats = testMaterials();
    const float scale = tv::voxel::lodScale(2.0f, 0.5f, 30);
    StreamSettings settings;
    settings.streamBias = 2.0f;
    const World ref = World::fromTree(crustTree(*src), mats, 2);
    World w(kRoot, mats, 2);
    w.setSource(src);
    // L2 uniform (200 voxels from both columns), L3 uniform (800), L4 uniform (2200), and two
    // mixes: Full + L2 + L3 chunks.
    const vec3 cameras[] = {{-200.0f, 60.0f, 300.0f}, {-800.0f, 60.0f, 300.0f}, {-2200.0f, 60.0f, 300.0f},
                            {60.0f, 60.0f, 40.0f}, {-100.0f, 60.0f, -150.0f}};
    CommitOptions opt;
    opt.wait = true;
    std::mt19937 rng(0xC2057);
    uint64_t hits = 0, mismatches = 0;
    uint64_t hitsInTier[5] = {};
    for (size_t ci = 0; ci < std::size(cameras); ++ci) {
        const vec3& camera = cameras[ci];
        for (int32_t cz = 0; cz < 2; ++cz)
            for (int32_t cx = 0; cx < 2; ++cx) {
                const ivec3 origin = chunkOriginOf(cx, 0, cz);
                w.requestTier(origin,
                              StreamPolicy::desiredTier(origin, camera, scale, settings, src->mayHaveContent(origin)),
                              0.0f);
            }
        w.commit(opt);
        if (ci == 0 || ci + 1 == std::size(cameras)) // validate() rebuilds the LOD: twice is enough
            TV_CHECK(w.validate());
        const LodView lodStream{w.lodNodes(), camera, scale, 0, w.lodRecords()};
        const LodView lodFull{ref.lodNodes(), camera, scale, 0, ref.lodRecords()};
        for (int i = 0; i < 1500; ++i) {
            const vec3 target{float(rng() % 512), 8.0f, float(rng() % 512)};
            const Ray ray{camera, tv::normalize(target - camera)};
            const RayHit a = tv::voxel::raycast(w.view(), ray, 4000.0f, &lodStream);
            const RayHit b = tv::voxel::raycast(ref.view(), ray, 4000.0f, &lodFull);
            if (!sameHit(a, b) || !sameRecord(a, w, b, ref))
                ++mismatches;
            hits += b.hit ? 1 : 0;
            if (a.hit && a.lodLevel > 0) {
                const ivec3 cmin{a.voxel.x & ~(kCh - 1), a.voxel.y & ~(kCh - 1), a.voxel.z & ~(kCh - 1)};
                ++hitsInTier[static_cast<uint32_t>(w.chunkTier(cmin))];
            }
        }
    }
    TV_CHECK_EQ(mismatches, 0u);
    TV_CHECK(hits > 3000u);
    // Each coarse tier is hit by LOD cells of its own chunks (the uniform cameras, and the mixes).
    TV_CHECK(hitsInTier[static_cast<uint32_t>(ChunkTier::L2)] > 0u);
    TV_CHECK(hitsInTier[static_cast<uint32_t>(ChunkTier::L3)] > 0u);
    TV_CHECK(hitsInTier[static_cast<uint32_t>(ChunkTier::L4)] > 0u);
}

// Erasing a whole Full chunk leaves it empty; demoting it (L3, then Absent) and promoting it
// again must not bring back the source's content, and must not regenerate the chunk.
TV_TEST(WorldStreamErasedChunkStaysEmpty) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
    VoxelTree expect = fullTerrain(*src);
    const ivec3 x = chunkOriginOf(1, 0, 1);
    const ivec3 inside{92, 2, 92};   // a pillar voxel of chunk x (solid in the source)
    const ivec3 west{28, 2, 284};    // a pillar voxel of the neighbour chunk (0, 0, 1)
    TV_CHECK(expect.get(x + inside).has_value());
    w.eraseBox(x, x + ivec3{kCh, kCh, kCh});
    expect.eraseBox(x, x + ivec3{kCh, kCh, kCh});
    w.commit(opt);
    TV_CHECK(w.chunkTier(x) == ChunkTier::Full); // emptied: no committed blocks, still Full (editable)
    TV_CHECK(w.validate());
    TV_CHECK(!w.get(x + inside).has_value());
    const uint64_t generated = w.streamStats().generated;
    const ChunkTier steps[] = {ChunkTier::L3, ChunkTier::Absent, ChunkTier::Full, ChunkTier::L2, ChunkTier::Full};
    for (ChunkTier t : steps) {
        w.requestTier(x, t, 0.0f);
        w.commit(opt);
        TV_CHECK(w.chunkTier(x) == t); // still empty at every tier (the empty chunk keeps its tier)
        TV_CHECK(w.validate());
        TV_CHECK(!w.get(x + inside).has_value());
        TV_CHECK_EQ(w.streamStats().generated, generated); // the source was not asked again
        if (t == ChunkTier::L3)
            TV_CHECK_EQ(w.streamStats().retained, 1u); // coarse: the emptied tree is kept
    }
    // The neighbour's border and content are intact.
    TV_CHECK(w.get(west) == expect.get(west));
    TV_CHECK(w.get(west).has_value());
    TV_CHECK(w.get(west) == std::optional<VoxelAttr>(attrAt(west)));
    TV_CHECK_EQ(w.streamStats().retained, 0u); // promoted: Full, nothing retained
}

// Streaming a chunk that holds an emissive voxel (the glowing ball) to Full, demoting it and
// streaming it back sets CommitResult::lightsChanged; a chunk with no lamp does not.
TV_TEST(WorldStreamLightsChangedOnTierChanges) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    CommitOptions opt;
    opt.wait = true;
    w.requestTier(chunkOriginOf(0, 0, 0), ChunkTier::Full, 0.0f); // no lamp in this chunk
    TV_CHECK(!w.commit(opt).lightsChanged);
    const ivec3 lamp = chunkOriginOf(1, 0, 1); // holds part of the ball (material 6)
    w.requestTier(lamp, ChunkTier::Full, 0.0f);
    TV_CHECK(w.commit(opt).lightsChanged);     // generated Full with a lamp
    w.requestTier(lamp, ChunkTier::L3, 0.0f);
    TV_CHECK(w.commit(opt).lightsChanged);     // demoted: its lamps leave the list
    w.requestTier(lamp, ChunkTier::Full, 0.0f);
    TV_CHECK(w.commit(opt).lightsChanged);     // promoted again
    w.requestTier(lamp, ChunkTier::Absent, 0.0f);
    TV_CHECK(w.commit(opt).lightsChanged);     // Full to Absent
    TV_CHECK(w.validate());
}

// An edit into a chunk the source has no content for creates it as an empty Full chunk (an
// edit to a chunk that is pending a request is dropped and counted until the request is met).
TV_TEST(WorldStreamEditCreatesEmptyFullChunk) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    CommitOptions opt;
    opt.wait = true;
    const VoxelAttr attr{3, 0};
    const ivec3 air = chunkOriginOf(1, 1, 1); // layer 1: no content
    const uint64_t dropped = w.streamStats().editsDropped;
    TV_CHECK(w.set(air + ivec3{5, 5, 5}, attr));
    TV_CHECK(w.get(air + ivec3{5, 5, 5}) == std::optional<VoxelAttr>(attr)); // seen before commit
    TV_CHECK_EQ(w.streamStats().editsDropped, dropped);
    w.commit(opt);
    TV_CHECK(w.chunkTier(air) == ChunkTier::Full);
    TV_CHECK(w.validate());
    TV_CHECK(w.erase(air + ivec3{5, 5, 5}));  // empty again: still Full and editable
    w.commit(opt);
    TV_CHECK(w.set(air + ivec3{6, 6, 6}, attr));
    w.commit(opt);
    TV_CHECK(w.get(air + ivec3{6, 6, 6}) == std::optional<VoxelAttr>(attr));
    TV_CHECK(w.validate());
    // A pending request (even one for Absent) blocks the creation: the edit is dropped.
    const ivec3 other = chunkOriginOf(2, 1, 2);
    w.requestTier(other, ChunkTier::L2, 0.0f);
    const uint64_t dropped2 = w.streamStats().editsDropped;
    TV_CHECK(!w.set(other + ivec3{5, 5, 5}, attr));
    TV_CHECK_EQ(w.streamStats().editsDropped, dropped2 + 1);
    w.commit(opt);
    TV_CHECK(w.chunkTier(other) == ChunkTier::L2); // empty: keeps the requested tier, no data
    TV_CHECK(w.set(other + ivec3{5, 5, 5}, attr)); // now free: created
    w.commit(opt);
    TV_CHECK(w.chunkTier(other) == ChunkTier::Full);
    TV_CHECK(w.validate());
}

// needsUpload: false for a commit that changed nothing, true for one that streamed a chunk.
TV_TEST(WorldStreamNeedsUploadFollowsChanges) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    CommitOptions opt;
    opt.wait = true;
    TV_CHECK(!w.commit(opt).needsUpload());
    w.requestTier(chunkOriginOf(1, 0, 1), ChunkTier::Full, 0.0f);
    const CommitResult r = w.commit(opt);
    TV_CHECK(r.needsUpload());
    TV_CHECK(r.changed() || r.nodesGrown || r.attrsGrown || r.lodRecordsGrown);
    TV_CHECK(!w.commit(opt).needsUpload());
}

// Randomised: tier requests and edits at chunk faces (edits also reach the empty chunks around
// the crust, which take them as Full), non-waiting commits (budget 2 per commit), two seeds. Edits that the World takes (set/erase return true) are applied to a model; at the
// end every chunk is promoted to Full and the World equals the model, with every edit present.
TV_TEST(WorldStreamRandomEditsAndTiersMatchModel) {
    const std::vector<LodMaterial> mats = testMaterials();
    for (uint32_t seed : {0x51u, 0x9Bu}) {
        auto src = std::make_shared<TestCrust>();
        std::mt19937 rng(seed);
        World w(kRoot, mats, 2);
        w.setSource(src);
        VoxelTree expect = crustTree(*src);
        std::vector<ivec3> applied;
        CommitOptions budget;
        budget.maxChunks = 2;
        CommitOptions drain;
        drain.wait = true;
        const ChunkTier tiers[] = {ChunkTier::Absent, ChunkTier::Full, ChunkTier::L2, ChunkTier::L3, ChunkTier::L4};
        // A point near the face of chunk origin base (on a chunk face, or anywhere in it).
        auto pick = [&rng](int32_t base) {
            const int32_t v = (rng() % 2u) ? base + int32_t(rng() % 3u) - 1 : base + int32_t(rng() % 256u);
            return std::clamp(v, 0, kExtent - 1);
        };
        for (int step = 0; step < 120; ++step) {
            const int32_t cx = int32_t(rng() % 4u), cz = int32_t(rng() % 4u);
            const ivec3 origin = chunkOriginOf(cx, 0, cz);
            switch (rng() % 8u) {
            case 0:
                w.requestTier(origin, tiers[rng() % 5u], float(rng() % 100u));
                break;
            case 1:
            case 2:
            case 3:
            case 4:
            case 5:
            case 6: {
                // Erases aim at the crust (y 4..11), sets at it and the air above (y 2..17).
                const bool erase = rng() % 3u == 0u;
                const int32_t y = erase ? 4 + int32_t(rng() % 8u) : 2 + int32_t(rng() % 16u);
                const ivec3 p{pick(origin.x), y, pick(origin.z)};
                if (erase) {
                    if (w.erase(p)) {
                        expect.erase(p);
                        applied.push_back(p);
                    }
                } else {
                    const VoxelAttr attr{uint16_t(1 + rng() % 6u), 0};
                    if (w.set(p, attr)) {
                        expect.set(p, attr);
                        applied.push_back(p);
                    }
                }
                break;
            }
            default:
                break;
            }
            if (step % 10 == 9) {
                w.commit(drain); // drain: the budget applies to the other commits
            } else {
                w.commit(budget);
            }
        }
        w.commit(drain);
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                w.requestTier(chunkOriginOf(cx, 0, cz), ChunkTier::Full, 0.0f);
        w.commit(drain);
        TV_CHECK(!w.dirty());
        TV_CHECK(w.validate()); // the streamed history, drained: the one validate of the seed
        TV_CHECK(!w.hasTruncation());
        TV_CHECK_EQ(w.voxelCount(), expect.stats().voxelCount);
        TV_CHECK(applied.size() > 20u); // the stress run really edited (about half are dropped by design)
        for (const ivec3& p : applied)
            TV_CHECK(w.get(p) == expect.get(p));
        // validate() already compares the LOD with a fresh build of the view (no second fromTree).
    }
}

// M13d: a source that says every chunk may have content and generates nothing. Each job then
// generates only its own (empty) chunk: the border faces of an empty chunk are not generated
// (before M13d the 16 jobs also asked the source for the 64 neighbour faces: 80 calls).
namespace {
class EmptyHeavySource final : public ChunkSource {
public:
    ivec3 boundsMin() const override { return {0, 0, 0}; }
    ivec3 boundsMax() const override { return {kExtent, kExtent, kExtent}; }
    bool mayHaveContent(ivec3) const override { return true; }
    void generate(ivec3, ivec3, ivec3, VoxelTree&) const override { calls.fetch_add(1); }
    mutable std::atomic<uint64_t> calls{0};
};
} // namespace

TV_TEST(WorldStreamEmptySourcedChunksSkipFaces) {
    auto src = std::make_shared<EmptyHeavySource>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    requestAll(w, ChunkTier::Full);
    CommitOptions opt;
    opt.wait = true;
    const CommitResult r = w.commit(opt);
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.voxelCount(), 0u);
    TV_CHECK_EQ(w.chunkCount(), 0u);
    TV_CHECK_EQ(r.chunksStreamed, 16u); // the 4 x 4 chunks of layer 0 (requestAll)
    TV_CHECK_EQ(w.streamStats().generated, 16u);
    TV_CHECK_EQ(src->calls.load(), 16u); // one call per chunk: no face generated for an empty chunk
}

// Settled streamed worlds equal the resident build whatever the number of workers (the wait
// commit's calling thread runs jobs too): committed nodes, LOD and records are the same.
TV_TEST(WorldStreamWaitWorkerCountsMatchFromTree) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    const World ref = World::fromTree(fullTerrain(*src), mats, 2);
    for (uint32_t threads : {1u, 4u}) {
        World w(kRoot, mats, threads);
        w.setSource(src);
        requestAll(w, ChunkTier::Full);
        CommitOptions opt;
        opt.wait = true;
        w.commit(opt);
        TV_CHECK(!w.dirty());
        TV_CHECK(w.validate());
        TV_CHECK(sameWorld(w, ref));
    }
}

// M13e: a source without coarse support (coarseLevels 0) streams the same whether coarse
// generation is on (the default) or off.
TV_TEST(WorldStreamNoCoarseSupportUnaffectedByCoarseGeneration) {
    auto src = std::make_shared<TestTerrain>();
    const std::vector<LodMaterial> mats = testMaterials();
    World a(kRoot, mats, 2);
    World b(kRoot, mats, 2);
    b.setCoarseGeneration(false);
    a.setSource(src);
    b.setSource(src);
    for (World* w : {&a, &b}) {
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                w->requestTier(chunkOriginOf(cx, 0, cz), tierForCell(cx, cz), 0.0f);
        CommitOptions opt;
        opt.wait = true;
        w->commit(opt);
        TV_CHECK(w->validate());
    }
    TV_CHECK(sameWorld(a, b));
}
