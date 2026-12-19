// Tests for the chunked editable world (voxel/world.hpp): fromTree, edits against a reference
// VoxelTree, commit results (ranges, budgets, settle window, background workers), compact and
// lightsChanged.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <optional>
#include <random>
#include <thread>
#include <vector>

#include "core/log.hpp"
#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/world.hpp"
#include "world/generators.hpp"
#include "world/scenes.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::CommitOptions;
using tv::voxel::CommitResult;
using tv::voxel::ElementRange;
using tv::voxel::kChunkLevel;
using tv::voxel::LodMaterial;
using tv::voxel::LodRecord;
using tv::voxel::Node;
using tv::voxel::NodeLod;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

std::vector<LodMaterial> testMaterials(bool emissiveSecond = false) {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i) {
        m[i].albedo = vec3{0.1f + 0.1f * float(i), 0.5f, 0.9f - 0.1f * float(i)};
    }
    if (emissiveSecond)
        m[2].emission = vec3{2.0f, 1.5f, 1.0f};
    return m;
}

VoxelAttr randomAttr(std::mt19937& rng) {
    VoxelAttr a;
    a.material = uint16_t(1 + rng() % 6);
    if (rng() % 2 == 0)
        a.normal = tv::voxel::encodeNormal(
            tv::normalize(vec3{float(int(rng() % 200) - 100), float(int(rng() % 200) - 100), 50.0f}));
    return a;
}

bool sameNode(const Node& a, const Node& b) {
    return a.maskLo == b.maskLo && a.maskHi == b.maskHi && a.childBase == b.childBase && a.reserved == b.reserved;
}
bool sameLod(const NodeLod& a, const NodeLod& b) {
    return a.collapsed() == b.collapsed() && a.exposed() == b.exposed() && a.groups == b.groups &&
           a.recordBase == b.recordBase;
}
bool sameRecord(const LodRecord& a, const LodRecord& b) {
    return a.albedo == b.albedo && a.emission == b.emission && a.normalMaterial == b.normalMaterial;
}

// Live nodes reachable from the root of a view.
void markLive(TreeView v, uint32_t idx, uint32_t level, std::vector<uint8_t>& live) {
    live[idx] = 1;
    if (level == 1)
        return;
    const Node& n = v.nodes[idx];
    const uint32_t pc = uint32_t(std::popcount(n.mask()));
    for (uint32_t k = 0; k < pc; ++k)
        markLive(v, n.childBase + k, level - 1, live);
}

uint32_t countChunksOf(const VoxelTree& t, uint32_t idx, uint32_t level) {
    const Node& n = t.nodes()[idx];
    if (level == kChunkLevel)
        return n.mask() != 0 ? 1u : 0u;
    uint32_t total = 0;
    uint32_t k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((n.mask() >> i) & 1u) == 0)
            continue;
        total += countChunksOf(t, n.childBase + k++, level - 1);
    }
    return total;
}

// Random probe points: uniform, and near chunk faces.
std::vector<ivec3> probePoints(std::mt19937& rng, int32_t extent, int count) {
    std::vector<ivec3> pts;
    for (int i = 0; i < count; ++i) {
        ivec3 p{int32_t(rng() % uint32_t(extent)), int32_t(rng() % uint32_t(extent)),
                int32_t(rng() % uint32_t(extent))};
        pts.push_back(p);
        const int32_t face = int32_t(rng() % uint32_t(extent / 256)) * 256;
        const int32_t d = int32_t(rng() % 3) - 1;
        ivec3 q = p;
        q.x = std::clamp(face + d, 0, extent - 1);
        pts.push_back(q);
    }
    return pts;
}

bool sameAt(const World& w, const VoxelTree& ref, std::mt19937& rng, int32_t extent, int count) {
    for (ivec3 p : probePoints(rng, extent, count)) {
        const auto a = w.get(p);
        const auto b = ref.get(p);
        if (a != b) {
            TV_LOG_ERROR("get(%d,%d,%d) differs", p.x, p.y, p.z);
            return false;
        }
    }
    return true;
}

// Sphere centre fractions and radii are not multiples of 1/64: non-dyadic values (0.3, 1/7,
// ...) so that float rounding matters.
float randomFraction(std::mt19937& rng) {
    static constexpr float kFractions[] = {0.3f, 0.7f, 1.0f / 7.0f, 0.1f, 0.9f, 0.5f, 0.123f};
    if (rng() % 2 == 0)
        return kFractions[rng() % 7];
    return float(rng() % 100000) / 100003.0f;
}
float randomRadius(std::mt19937& rng, float maxRadius) {
    return float(rng() % 1000003) / 1000003.0f * maxRadius;
}

// One random edit applied to both the world and the reference tree.
void randomEdit(std::mt19937& rng, World& w, VoxelTree& ref, int32_t extent) {
    auto coord = [&] { return int32_t(rng() % uint32_t(extent)); };
    auto near = [&] {
        // A coordinate within a few voxels of a chunk face (to exercise border neighbours).
        const int32_t face = int32_t(rng() % uint32_t(extent / 256)) * 256;
        return std::clamp(face + int32_t(rng() % 7) - 3, 0, extent - 1);
    };
    const uint32_t op = uint32_t(rng()) % 10;
    if (op < 3) {
        const ivec3 p{near(), coord(), coord()};
        const VoxelAttr a = randomAttr(rng);
        w.set(p, a);
        ref.set(p, a);
    } else if (op < 4) {
        const ivec3 p{coord(), near(), coord()};
        w.erase(p);
        ref.erase(p);
    } else if (op < 5) {
        ivec3 lo{near(), coord(), near()};
        ivec3 hi{std::min(extent, lo.x + 1 + int32_t(rng() % 96)), std::min(extent, lo.y + 1 + int32_t(rng() % 96)),
                 std::min(extent, lo.z + 1 + int32_t(rng() % 96))};
        const VoxelAttr a = randomAttr(rng);
        w.fillBox(lo, hi, a);
        ref.fillBox(lo, hi, a);
    } else if (op < 6) {
        ivec3 lo{near(), coord(), coord()};
        ivec3 hi{std::min(extent, lo.x + int32_t(rng() % 128)), std::min(extent, lo.y + int32_t(rng() % 128)),
                 std::min(extent, lo.z + int32_t(rng() % 128))};
        w.eraseBox(lo, hi);
        ref.eraseBox(lo, hi);
    } else if (op < 8) {
        const vec3 c{float(coord()) + randomFraction(rng), float(coord()) + randomFraction(rng),
                     float(near()) + randomFraction(rng)};
        const float r = randomRadius(rng, 30.0f);
        const VoxelAttr a = randomAttr(rng);
        w.fillSphere(c, r, a);
        ref.fillSphere(c, r, a);
    } else {
        const vec3 c{float(coord()) + randomFraction(rng), float(near()) + randomFraction(rng),
                     float(coord()) + randomFraction(rng)};
        const float r = randomRadius(rng, 40.0f);
        w.eraseSphere(c, r);
        ref.eraseSphere(c, r);
    }
}

// Drains the world with background jobs (no wait), returns the number of commits used.
int drainWithoutWaiting(World& w, double& now) {
    int commits = 0;
    while (w.dirty() && commits < 20000) {
        CommitOptions o;
        o.now = now;
        now += 0.001;
        w.commit(o);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        ++commits;
    }
    return commits;
}

} // namespace

TV_TEST(WorldFromTreeMatchesTree) {
    for (uint32_t level : {5u, 6u}) {
        std::mt19937 rng(7 + level);
        VoxelTree tree(level);
        const int32_t e = tv::voxel::levelSize(level);
        // A few chunks of noise blobs and random voxels (generation is per voxel: keep it small).
        tv::world::generateBlobs(tree, ivec3{0, 0, 0}, ivec3{264, 24, 264}, 40.0f, 0.2f, 11 + level);
        tv::world::generateRandom(tree, ivec3{264, 0, 0}, ivec3{330, 48, 48}, 0.3f, 5 + level);
        const auto mats = testMaterials();
        World w = World::fromTree(tree, mats, 2);
        TV_CHECK(w.validate());
        TV_CHECK(!w.dirty());
        TV_CHECK_EQ(w.voxelCount(), tree.stats().voxelCount);
        TV_CHECK_EQ(w.chunkCount(), countChunksOf(tree, 0, level));
        TV_CHECK(sameAt(w, tree, rng, e, 3000));
        for (int i = 0; i < 300; ++i) {
            tv::voxel::Ray ray;
            ray.origin = vec3{float(rng() % uint32_t(e)), float(rng() % uint32_t(e)), -5.0f};
            ray.direction = tv::normalize(vec3{float(int(rng() % 200) - 100) / 100.0f,
                                               float(int(rng() % 200) - 100) / 100.0f, 1.0f});
            const auto a = tv::voxel::raycast(w.view(), ray, 4.0f * float(e));
            const auto b = tv::voxel::raycast(tree, ray, 4.0f * float(e));
            TV_CHECK_EQ(a.hit, b.hit);
            if (a.hit && b.hit) {
                TV_CHECK(a.voxel == b.voxel);
                TV_CHECK(a.attr == b.attr);
            }
        }
    }
}

TV_TEST(WorldEditsMatchReference) {
    for (uint32_t level : {5u, 6u}) {
        std::mt19937 rng(100 + level);
        const int32_t e = tv::voxel::levelSize(level);
        World w(level, testMaterials(), 2);
        VoxelTree ref(level);
        for (int step = 0; step < 14; ++step) {
            const int edits = 1 + int(rng() % 6);
            for (int i = 0; i < edits; ++i)
                randomEdit(rng, w, ref, e);
            const CommitResult r = w.commit(CommitOptions{.wait = true});
            TV_CHECK(!w.dirty());
            TV_CHECK(r.chunksInFlight == 0);
            TV_CHECK(w.validate());
            TV_CHECK_EQ(w.voxelCount(), ref.stats().voxelCount);
            TV_CHECK_EQ(w.chunkCount(), countChunksOf(ref, 0, level));
            TV_CHECK(sameAt(w, ref, rng, e, 1500));
        }
    }
}

TV_TEST(WorldRebuildsOnlyTouchedChunks) {
    World w(6, testMaterials(), 2);
    VoxelTree ref(6);
    w.set(ivec3{100, 100, 100}, VoxelAttr{1, 0});
    CommitResult r = w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(r.chunksRebuilt, 1u);
    TV_CHECK_EQ(r.chunksLodRebuilt, 0u);
    // A voxel on the +x face of chunk (0,0,0): chunk (1,0,0) gets LOD-only work if it exists.
    w.set(ivec3{255, 100, 100}, VoxelAttr{1, 0});
    w.set(ivec3{256, 100, 100}, VoxelAttr{1, 0});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(r.chunksRebuilt, 2u);
    // An edit at the -x border of chunk (1,0,0) (x = 256) makes chunk (0,0,0) LOD-only dirty
    // only if it changes a border voxel; an interior edit of chunk (1,0,0) must not touch (0,0,0).
    w.set(ivec3{300, 100, 100}, VoxelAttr{2, 0});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(r.chunksRebuilt, 1u);
    TV_CHECK_EQ(r.chunksLodRebuilt, 0u);
    TV_CHECK(w.validate());
    // Erasing the only voxel of a border layer frees the neighbour's LOD: LOD-only job.
    TV_CHECK(w.erase(ivec3{256, 100, 100}));
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(r.chunksRebuilt, 1u);
    TV_CHECK_EQ(r.chunksLodRebuilt, 1u);
    TV_CHECK(w.validate());
}

TV_TEST(WorldCommitRangesReplayExactly) {
    std::mt19937 rng(9);
    const int32_t e = 1024;
    World w(5, testMaterials(), 2);
    VoxelTree ref(5);
    std::vector<Node> pn;
    std::vector<VoxelAttr> pa;
    std::vector<NodeLod> pl;
    std::vector<LodRecord> pr;
    auto snapshotAll = [&] {
        pn.assign(w.nodeCapacity(), Node{});
        pa.assign(w.attrCapacity(), VoxelAttr{});
        pl.assign(w.nodeCapacity(), NodeLod{});
        pr.assign(w.lodRecordCapacity(), LodRecord{});
        std::copy(w.nodes().begin(), w.nodes().end(), pn.begin());
        std::copy(w.attrs().begin(), w.attrs().end(), pa.begin());
        std::copy(w.lodNodes().begin(), w.lodNodes().end(), pl.begin());
        std::copy(w.lodRecords().begin(), w.lodRecords().end(), pr.begin());
    };
    snapshotAll();
    int checked = 0;
    for (int step = 0; step < 25; ++step) {
        randomEdit(rng, w, ref, e);
        if (step % 3 == 0)
            randomEdit(rng, w, ref, e);
        const CommitResult r = w.commit(CommitOptions{.wait = true});
        TV_CHECK(w.validate());
        auto sorted = [](const std::vector<ElementRange>& v) {
            for (size_t i = 1; i < v.size(); ++i)
                if (uint64_t(v[i - 1].first) + v[i - 1].count >= v[i].first)
                    return false;
            return true;
        };
        TV_CHECK(sorted(r.nodes) && sorted(r.attrs) && sorted(r.lodNodes) && sorted(r.lodRecords));
        const bool grown = r.nodesGrown || r.attrsGrown || r.lodRecordsGrown;
        if (grown) {
            snapshotAll();
            continue;
        }
        // Replay the listed ranges on the previous copy (what the GPU does).
        for (const auto& g : r.nodes)
            std::copy_n(w.nodes().begin() + g.first, g.count, pn.begin() + g.first);
        for (const auto& g : r.attrs)
            std::copy_n(w.attrs().begin() + g.first, g.count, pa.begin() + g.first);
        for (const auto& g : r.lodNodes)
            std::copy_n(w.lodNodes().begin() + g.first, g.count, pl.begin() + g.first);
        for (const auto& g : r.lodRecords)
            std::copy_n(w.lodRecords().begin() + g.first, g.count, pr.begin() + g.first);
        const TreeView v = w.view();
        std::vector<uint8_t> live(v.nodes.size(), 0);
        markLive(v, 0, v.rootLevel, live);
        for (uint32_t i = 0; i < live.size(); ++i) {
            if (!live[i])
                continue;
            TV_CHECK(sameNode(pn[i], w.nodes()[i]));
            TV_CHECK(sameLod(pl[i], w.lodNodes()[i]));
            const uint32_t count = 1 + uint32_t(std::popcount(w.lodNodes()[i].groups));
            for (uint32_t k = 0; k < count; ++k) {
                const LodRecord& a = pr[pl[i].recordBase + k];
                const LodRecord& b = w.lodRecords()[w.lodNodes()[i].recordBase + k];
                TV_CHECK(a.albedo == b.albedo && a.emission == b.emission &&
                         a.normalMaterial == b.normalMaterial);
            }
        }
        ++checked;
    }
    TV_CHECK(checked > 5);
}

TV_TEST(WorldBudgetAndBackgroundDrain) {
    std::mt19937 rng(21);
    World w(6, testMaterials(), 3);
    VoxelTree ref(6);
    // A small box straddling the corner of 2 x 2 x 2 chunks: eight dirty chunks (kept small:
    // a box filling all eight would be 134M voxels, minutes in a Debug build).
    w.fillBox(ivec3{240, 240, 240}, ivec3{272, 272, 272}, VoxelAttr{3, 0});
    ref.fillBox(ivec3{240, 240, 240}, ivec3{272, 272, 272}, VoxelAttr{3, 0});
    CommitOptions o;
    o.maxChunks = 2;
    o.now = 0.0;
    CommitResult r = w.commit(o);
    TV_CHECK_EQ(r.chunksPending, 6u);
    TV_CHECK(w.dirty());
    double now = 1.0;
    drainWithoutWaiting(w, now);
    TV_CHECK(!w.dirty());
    // Random edits without waiting, then a final wait commit.
    for (int step = 0; step < 40; ++step) {
        randomEdit(rng, w, ref, 4096 / 4);
        CommitOptions oo;
        oo.now = now;
        now += 0.01;
        oo.maxChunks = 3;
        w.commit(oo);
        if (step % 4 == 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    drainWithoutWaiting(w, now);
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.voxelCount(), ref.stats().voxelCount);
    TV_CHECK(sameAt(w, ref, rng, 1024, 1500));
}

TV_TEST(WorldSettleWindow) {
    CommitOptions o;
    o.settleSeconds = 0.3;
    o.settleMaxExtraEdits = 2;

    // Two edits within the window (the first plus one extra): not ready, however often it is
    // committed inside the window.
    World w(5, testMaterials(), 1);
    w.set(ivec3{10, 10, 10}, VoxelAttr{1, 0});
    o.now = 0.0;
    w.commit(o);
    w.set(ivec3{11, 10, 10}, VoxelAttr{1, 0});
    o.now = 0.1;
    w.commit(o);
    o.now = 0.2;
    CommitResult r = w.commit(o);
    TV_CHECK_EQ(r.chunksPending, 1u);
    TV_CHECK_EQ(r.chunksInFlight, 0u);

    // The third edit (the first plus two extra): ready at the next commit, inside the window.
    w.set(ivec3{12, 10, 10}, VoxelAttr{1, 0});
    o.now = 0.2;
    r = w.commit(o);
    TV_CHECK_EQ(r.chunksPending, 0u);
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());

    // The time rule: ready once now - lastEdit >= settleSeconds (two edits, no more).
    World w2(5, testMaterials(), 1);
    o.now = 0.0;
    w2.set(ivec3{10, 10, 10}, VoxelAttr{1, 0});
    w2.commit(o);
    w2.set(ivec3{11, 10, 10}, VoxelAttr{1, 0});
    o.now = 0.1;
    w2.commit(o);
    o.now = 0.39; // 0.29 s after the last edit
    r = w2.commit(o);
    TV_CHECK_EQ(r.chunksPending, 1u);
    o.now = 0.5; // 0.4 s after the last edit
    r = w2.commit(o);
    TV_CHECK_EQ(r.chunksPending, 0u);
    r = w2.commit(CommitOptions{.wait = true});
    TV_CHECK(!w2.dirty());
    TV_CHECK(w2.validate());
}

TV_TEST(WorldEmptyAndNewChunks) {
    World w(5, testMaterials(), 2);
    VoxelTree ref(5);
    TV_CHECK_EQ(w.chunkCount(), 0u);
    w.set(ivec3{300, 10, 10}, VoxelAttr{1, 0});
    ref.set(ivec3{300, 10, 10}, VoxelAttr{1, 0});
    w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(w.chunkCount(), 1u);
    TV_CHECK(w.validate());
    // Empty the chunk: it leaves the top region.
    TV_CHECK(w.erase(ivec3{300, 10, 10}));
    ref.erase(ivec3{300, 10, 10});
    w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(w.chunkCount(), 0u);
    TV_CHECK(w.validate());
    TV_CHECK(!w.get(ivec3{300, 10, 10}).has_value());
    // New chunks in several places, then compact.
    std::mt19937 rng(3);
    for (int i = 0; i < 10; ++i) {
        randomEdit(rng, w, ref, 1024);
        w.commit(CommitOptions{.wait = true});
        TV_CHECK(w.validate());
    }
    const uint64_t voxels = ref.stats().voxelCount;
    w.compact();
    TV_CHECK(w.validate());
    TV_CHECK_EQ(w.voxelCount(), voxels);
    TV_CHECK(sameAt(w, ref, rng, 1024, 1000));
}

// The albedo of the root's own LOD record (the root covers the whole uniform material 1).
static tv::vec3 rootAlbedo(const World& w) {
    const LodRecord& rec = w.lodRecords()[w.lodNodes()[0].recordBase];
    return tv::voxel::unpackLodAlbedo(rec.albedo);
}

static bool nearVec(tv::vec3 a, tv::vec3 b) {
    return std::abs(a.x - b.x) < 0.02f && std::abs(a.y - b.y) < 0.02f && std::abs(a.z - b.z) < 0.02f;
}

TV_TEST(WorldSetMaterialsWhileJobsInFlight) {
    // Never-committed chunks whose first jobs are in flight when the materials change.
    World w(5, testMaterials(), 1);
    for (int i = 0; i < 4; ++i)
        w.fillBox(ivec3{256 * i + 10, 10, 10}, ivec3{256 * i + 120, 120, 120}, VoxelAttr{1, 0});
    CommitResult r = w.commit(); // non-wait: the first jobs are submitted, not drained
    TV_CHECK(r.chunksInFlight > 0u);
    // Edits creating new chunks while the jobs run.
    w.fillBox(ivec3{1000, 10, 10}, ivec3{1100, 120, 120}, VoxelAttr{1, 0});
    w.commit();

    std::vector<LodMaterial> mats = testMaterials();
    mats[1].albedo = tv::vec3{0.9f, 0.1f, 0.2f};
    w.setMaterials(mats);
    w.commit();
    w.commit();
    w.commit(CommitOptions{.wait = true});
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());
    TV_CHECK(nearVec(rootAlbedo(w), tv::vec3{0.9f, 0.1f, 0.2f}));
}

TV_TEST(WorldSetMaterialsAfterLoad) {
    VoxelTree t(5);
    t.fillBox(ivec3{200, 20, 20}, ivec3{300, 60, 60}, VoxelAttr{1, 0});
    t.fillBox(ivec3{520, 20, 20}, ivec3{600, 60, 60}, VoxelAttr{1, 0});
    World w = World::fromTree(t, testMaterials(), 2);
    TV_CHECK(w.validate());

    std::vector<LodMaterial> mats = testMaterials();
    mats[1].albedo = tv::vec3{0.2f, 0.7f, 0.1f};
    w.setMaterials(mats);
    w.commit(CommitOptions{.wait = true});
    TV_CHECK(!w.dirty());
    TV_CHECK(w.validate());
    TV_CHECK(nearVec(rootAlbedo(w), tv::vec3{0.2f, 0.7f, 0.1f}));
}

TV_TEST(WorldLightsChangedOnlyForEmissive) {
    // Material 2 is emissive.
    World w(5, testMaterials(true), 1);
    CommitResult r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(!r.lightsChanged);
    w.set(ivec3{5, 5, 5}, VoxelAttr{1, 0});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(!r.lightsChanged);
    w.set(ivec3{6, 5, 5}, VoxelAttr{2, 0});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(r.lightsChanged);
    TV_CHECK(w.validate());
    w.erase(ivec3{5, 5, 5});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(!r.lightsChanged);
    w.erase(ivec3{6, 5, 5});
    r = w.commit(CommitOptions{.wait = true});
    TV_CHECK(r.lightsChanged);
    TV_CHECK(w.validate());
}

TV_TEST(WorldDeterministicAcrossWorkerCounts) {
    // Same edits, wait commits: one worker and four workers give identical flat arrays.
    auto run = [](uint32_t threads) {
        std::mt19937 rng(77);
        World w(5, testMaterials(), threads);
        VoxelTree ref(5);
        for (int step = 0; step < 12; ++step) {
            for (int i = 0; i < 3; ++i)
                randomEdit(rng, w, ref, 1024);
            w.commit(CommitOptions{.wait = true});
        }
        return w;
    };
    World a = run(1);
    World b = run(4);
    TV_CHECK(a.validate());
    TV_CHECK(b.validate());
    TV_CHECK_EQ(a.nodes().size(), b.nodes().size());
    TV_CHECK_EQ(a.attrs().size(), b.attrs().size());
    TV_CHECK_EQ(a.lodRecords().size(), b.lodRecords().size());
    for (size_t i = 0; i < a.nodes().size(); ++i)
        TV_CHECK(sameNode(a.nodes()[i], b.nodes()[i]) && sameLod(a.lodNodes()[i], b.lodNodes()[i]));
    for (size_t i = 0; i < a.attrs().size(); ++i)
        TV_CHECK(a.attrs()[i] == b.attrs()[i]);
    for (size_t i = 0; i < a.lodRecords().size(); ++i)
        TV_CHECK(sameRecord(a.lodRecords()[i], b.lodRecords()[i]));
}

TV_TEST(WorldCompactIsTight) {
    World w(5, testMaterials(), 2);
    w.fillBox(ivec3{0, 0, 0}, ivec3{300, 40, 40}, VoxelAttr{1, 0});
    w.fillBox(ivec3{600, 0, 0}, ivec3{640, 40, 40}, VoxelAttr{1, 0});
    w.commit(CommitOptions{.wait = true});
    w.eraseBox(ivec3{0, 0, 0}, ivec3{200, 20, 20});
    w.commit(CommitOptions{.wait = true});
    w.compact();
    TV_CHECK(w.validate());
    // Spare capacity after a tight layout: at least 1.25 times the live size, a power of two.
    TV_CHECK(w.nodeCapacity() >= w.nodes().size() + w.nodes().size() / 4);
    TV_CHECK(w.attrCapacity() >= w.attrs().size() + w.attrs().size() / 4);
    TV_CHECK(std::has_single_bit(w.nodeCapacity()));
    TV_CHECK(std::has_single_bit(w.attrCapacity()));
    TV_CHECK(w.lodRecordCapacity() >= w.lodRecords().size());
}

// Edits with centres and radii that are not multiples of 1/64, against a reference VoxelTree of
// the same world. Level 8 puts centres near 60000 (float spacing 1/256 there), level 6 keeps
// the test cheap. After a wait commit every voxel of every sphere's bounding box must match.
TV_TEST(WorldSphereMatchesVoxelTree) {
    for (uint32_t level : {6u, 8u}) {
        std::mt19937 rng(4242 + level);
        const int32_t e = tv::voxel::levelSize(level);
        World w(level, testMaterials(), 2);
        VoxelTree ref(level);
        // Integer bases inside the world (level 6 has extent 4096, level 8 has 65536).
        std::vector<float> bases = {0.0f, 130.0f, 1000.0f, 2047.0f, 4000.0f};
        if (level == 8)
            bases.insert(bases.end(), {30000.0f, 59999.0f, 60000.0f});
        auto centre = [&]() {
            const float b = bases[rng() % bases.size()];
            return std::min(b + randomFraction(rng), float(e) - 0.25f);
        };
        for (int step = 0; step < 6; ++step) {
            std::vector<std::array<ivec3, 2>> boxes;
            for (int i = 0; i < 4; ++i) {
                const vec3 c{centre(), centre(), centre()};
                const float r = randomRadius(rng, 20.0f);
                const bool erase = rng() % 3 == 0;
                const VoxelAttr a = randomAttr(rng);
                if (erase) {
                    w.eraseSphere(c, r);
                    ref.eraseSphere(c, r);
                } else {
                    w.fillSphere(c, r, a);
                    ref.fillSphere(c, r, a);
                }
                // Bounding box of the sphere in world voxels (a superset of the inside voxels).
                ivec3 lo{}, hi{};
                for (int ax = 0; ax < 3; ++ax) {
                    lo[ax] = int32_t(std::max(0.0, std::floor(double(c[ax]) - double(r)) - 1.0));
                    hi[ax] = int32_t(std::min(double(e), std::floor(double(c[ax]) + double(r)) + 2.0));
                }
                boxes.push_back({lo, hi});
            }
            // A sphere whose centre is exactly on a voxel corner and an integer radius: boundary
            // voxels sit exactly at distance r.
            const vec3 corner{float(rng() % uint32_t(e - 40)) + 20.0f, 20.5f, 20.5f};
            w.fillSphere(corner, 3.0f, VoxelAttr{2, 0});
            ref.fillSphere(corner, 3.0f, VoxelAttr{2, 0});
            boxes.push_back({ivec3{int32_t(corner.x) - 5, 10, 10}, ivec3{int32_t(corner.x) + 6, 27, 27}});

            w.commit(CommitOptions{.wait = true});
            TV_CHECK(!w.dirty());
            TV_CHECK(w.validate());
            TV_CHECK_EQ(w.voxelCount(), ref.stats().voxelCount);
            for (const auto& bx : boxes) {
                for (int32_t z = bx[0].z; z < bx[1].z; ++z)
                    for (int32_t y = bx[0].y; y < bx[1].y; ++y)
                        for (int32_t x = bx[0].x; x < bx[1].x; ++x) {
                            const ivec3 p{x, y, z};
                            if (w.get(p) != ref.get(p)) {
                                TV_LOG_ERROR("sphere voxel (%d,%d,%d) differs (level %u, step %d)", x, y, z,
                                             level, step);
                                TV_CHECK(false);
                            }
                        }
            }
        }
    }
}

// Spare capacity after fromTree: an ordinary single-voxel edit commit grows no flat array.
TV_TEST(WorldEditAfterLoadDoesNotGrow) {
    VoxelTree tree(8);
    tv::world::buildScene(tree, tv::world::SceneKind::Terrain, 512);
    World w = World::fromTree(tree, testMaterials(), 2);
    TV_CHECK(w.validate());
    // A solid voxel of the terrain, edited to another material (the chunk stays non-empty).
    // The terrain is centred at x = z = 32768 (rootLevel 8), base y = 30000: cast rays down onto it.
    ivec3 p{};
    bool found = false;
    for (int32_t z = 32400; z < 33100 && !found; z += 8)
        for (int32_t x = 32400; x < 33100 && !found; x += 8) {
            tv::voxel::Ray ray;
            ray.origin = vec3{float(x) + 0.5f, 40000.0f, float(z) + 0.5f};
            ray.direction = vec3{0.0f, -1.0f, 0.0f};
            const auto hit = tv::voxel::raycast(w.view(), ray, 20000.0f);
            if (hit.hit) {
                p = hit.voxel;
                found = true;
            }
        }
    TV_CHECK(found);
    const VoxelAttr old = *w.get(p);
    w.set(p, VoxelAttr{uint16_t(old.material % 6 + 1), 0});
    const CommitResult r = w.commit(CommitOptions{.wait = true});
    TV_CHECK_EQ(r.chunksRebuilt, 1u);
    TV_CHECK(!r.nodesGrown);
    TV_CHECK(!r.attrsGrown);
    TV_CHECK(!r.lodRecordsGrown);
    TV_CHECK(w.validate());
}

// Destroying (or move-assigning over) a World with background jobs in flight must join the
// workers cleanly; a moved World keeps its jobs and commits them.
TV_TEST(WorldDestroyAndMoveWithJobsInFlight) {
    // A slab across the x = 256 chunk face (264 x 40 x 40 voxels); the sphere overlaps it.
    constexpr uint64_t kSlabVoxels = uint64_t(264) * 40 * 40;
    const auto mats = testMaterials();
    for (int round = 0; round < 3; ++round) {
        World w(6, mats, 2);
        w.fillBox(ivec3{0, 0, 0}, ivec3{264, 40, 40}, VoxelAttr{1, 0});
        CommitOptions o;
        o.now = 0.0;
        w.commit(o); // non-wait: chunks are submitted to the workers
        w.fillSphere(vec3{128.3f, 30.7f, 20.1f}, 40.0f, VoxelAttr{3, 0});
        w.commit(o);
        // w is destroyed here with jobs in flight.
    }
    World a(6, mats, 2);
    a.fillBox(ivec3{0, 0, 0}, ivec3{264, 40, 40}, VoxelAttr{1, 0});
    a.commit(CommitOptions{});
    World b(6, mats, 2);
    b.fillBox(ivec3{400, 0, 0}, ivec3{450, 40, 40}, VoxelAttr{2, 0});
    b.commit(CommitOptions{});
    b = std::move(a); // b's own jobs are destroyed with its old state; a is now empty
    b.commit(CommitOptions{.wait = true});
    TV_CHECK(!b.dirty());
    TV_CHECK(b.validate());
    TV_CHECK_EQ(b.voxelCount(), kSlabVoxels);
    World c(std::move(b)); // move construction with nothing in flight
    c.commit(CommitOptions{.wait = true});
    TV_CHECK(c.validate());
    TV_CHECK_EQ(c.voxelCount(), kSlabVoxels);
}

// Benchmark (not a check): TV_WORLD_BENCH=1 runs it, for Release builds. Terrain 2048 scene
// (rootLevel 8): fromTree with one worker and with the default pool, then a single-voxel edit.
TV_TEST(WorldBenchTerrain2048) {
    if (std::getenv("TV_WORLD_BENCH") == nullptr)
        return;
    using Clock = std::chrono::steady_clock;
    auto secs = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); };
    VoxelTree tree(8);
    tv::world::buildScene(tree, tv::world::SceneKind::Terrain, 2048);
    const auto mats = testMaterials();
    auto t0 = Clock::now();
    World one = World::fromTree(tree, mats, 1);
    auto t1 = Clock::now();
    World many = World::fromTree(tree, mats, 0);
    auto t2 = Clock::now();
    std::printf("[bench] fromTree 2048 terrain: 1 worker %.3f s, default pool %.3f s, %u chunks, %u nodes\n",
                secs(t0, t1), secs(t1, t2), many.chunkCount(), uint32_t(many.nodes().size()));
    // Single-voxel edits on the default pool. The first one may grow the (tight) arrays; the
    // second is measured: main-thread integrate time and wall time until its result is placed.
    World& w = many;
    for (int round = 0; round < 2; ++round) {
        const ivec3 p{1024 + round, 40, 1024};
        const auto before = w.get(p);
        w.set(p, VoxelAttr{before ? uint16_t(before->material % 6 + 1) : uint16_t(3), 0});
        auto e0 = Clock::now();
        double integrate = 0.0;
        uint32_t placed = 0;
        for (int i = 0; i < 4000 && placed == 0; ++i) {
            CommitOptions o;
            o.now = double(i);
            CommitResult r = w.commit(o);
            if (r.chunksRebuilt > 0) {
                integrate = r.integrateSeconds;
                placed = r.chunksRebuilt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        auto e1 = Clock::now();
        std::printf("[bench] single-voxel edit %d: placed %u chunk, integrate %.6f s on the main thread, %.4f s until placed\n",
                    round, placed, integrate, secs(e0, e1));
    }
    TV_CHECK(many.validate());
    TV_CHECK(one.validate());
}
