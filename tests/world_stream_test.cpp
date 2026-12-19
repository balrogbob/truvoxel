// Tests for the streamed World (M12, voxel/world.hpp "Streaming"): chunk tiers requested from a
// ChunkSource, retained content, edits to Full chunks only, LOD across tier borders, budgets and
// priorities, and the truncated view against the fully resident world.
#include <algorithm>
#include <bit>
#include <chrono>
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
    const LodView lodStream{w.lodNodes(), camera, scale, w.lodRecords()};
    const LodView lodFull{ref.lodNodes(), camera, scale, ref.lodRecords()};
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
    // An absent chunk (layer 1 holds no content) drops edits too.
    TV_CHECK(!w.set(chunkOriginOf(1, 1, 1) + ivec3{5, 5, 5}, attr));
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
