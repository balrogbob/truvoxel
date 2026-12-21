// Tests for the pool compaction of the chunked World (M14d, voxel/world.hpp "Allocation" and
// "Compaction"): the finer size classes, incremental compaction in commit() under streaming churn,
// shrinking of the flat arrays, and the in-place updates (CommitResult ranges) that carry it to the GPU.
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "world/scenes.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::ChunkSource;
using tv::voxel::ChunkTier;
using tv::voxel::CommitOptions;
using tv::voxel::CommitResult;
using tv::voxel::ElementRange;
using tv::voxel::LodMaterial;
using tv::voxel::LodRecord;
using tv::voxel::Node;
using tv::voxel::NodeLod;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

constexpr uint32_t kRoot = 5; // 1024 voxels per axis: 4 x 4 x 4 chunks
constexpr int32_t kExtent = 1024;
constexpr int32_t kCh = 256;

std::vector<LodMaterial> testMaterials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.1f + 0.1f * float(i), 0.5f, 0.9f - 0.1f * float(i)};
    return m;
}

uint32_t hash3(int32_t a, int32_t b, int32_t c) {
    uint32_t h = uint32_t(a) * 0x9E3779B1u ^ uint32_t(b) * 0x85EBCA77u ^ uint32_t(c) * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    return h;
}

// Synthetic source: two layers of 4 x 4 chunks, each a slab of bricks (one brick thick) whose
// density, and so whose block sizes, differ per chunk.
class ChurnSource final : public ChunkSource {
public:
    ivec3 boundsMin() const override { return {0, 0, 0}; }
    ivec3 boundsMax() const override { return {kExtent, kExtent, kExtent}; }
    bool mayHaveContent(ivec3 chunkMin) const override { return chunkMin.y < 2 * kCh; }
    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, VoxelTree& chunk) const override {
        const uint32_t density = 2 + 2 * (hash3(chunkMin.x, chunkMin.y, chunkMin.z) % 3u); // of 8 bricks
        for (int32_t bz = localMin.z; bz < localMax.z; bz += 4)
            for (int32_t bx = localMin.x; bx < localMax.x; bx += 4) {
                for (int32_t by = localMin.y; by < std::min(localMax.y, 4); by += 4) {
                    const uint32_t h = hash3(chunkMin.x + bx, chunkMin.z + bz, chunkMin.y + by);
                    if (h % 8 >= density)
                        continue;
                    uint64_t mask = ~uint64_t(0);
                    if ((h >> 8) % 4 == 0)
                        mask = 0x00FF00FF00FF00FFull << ((h >> 12) % 8);
                    VoxelAttr attrs[64];
                    uint32_t n = 0;
                    for (uint32_t i = 0; i < 64; ++i)
                        if ((mask >> i) & 1u) {
                            attrs[n].material = uint16_t(1 + ((h >> 4) + i) % 5);
                            attrs[n].normal = 0;
                            ++n;
                        }
                    chunk.writeBrick(ivec3{bx, by, bz}, mask, attrs);
                }
            }
    }
};

// ---- index-independent content hash of a flat world (what a traversal can reach) ----

struct Arrays {
    const Node* nodes = nullptr;
    const VoxelAttr* attrs = nullptr;
    const NodeLod* lod = nullptr;
    const LodRecord* rec = nullptr;
};

uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h;
}

uint64_t hashNode(const Arrays& a, uint32_t idx, uint32_t level, uint64_t h) {
    const Node n = a.nodes[idx];
    h = mix(h, n.mask());
    h = mix(h, n.reserved);
    const NodeLod& l = a.lod[idx];
    h = mix(h, l.collapsed());
    h = mix(h, l.exposed());
    h = mix(h, l.groups);
    const uint32_t count = 1 + uint32_t(std::popcount(l.groups));
    for (uint32_t k = 0; k < count; ++k) {
        const LodRecord& r = a.rec[l.recordBase + k];
        h = mix(h, r.albedo);
        h = mix(h, r.emission);
        h = mix(h, r.normalMaterial);
    }
    if (tv::voxel::isTruncated(n))
        return h;
    const uint32_t pc = uint32_t(std::popcount(n.mask()));
    if (level == 1) {
        for (uint32_t k = 0; k < pc; ++k)
            h = mix(h, uint64_t(a.attrs[n.childBase + k].material) | (uint64_t(a.attrs[n.childBase + k].normal) << 16));
        return h;
    }
    for (uint32_t k = 0; k < pc; ++k)
        h = hashNode(a, n.childBase + k, level - 1, h);
    return h;
}

uint64_t hashWorld(const World& w) {
    const Arrays a{w.nodes().data(), w.attrs().data(), w.lodNodes().data(), w.lodRecords().data()};
    return hashNode(a, 0, w.rootLevel(), 0);
}

// What the renderer's GPU buffers hold: sized to the capacities, replaced whole when a *Grown flag is set,
// otherwise updated by the commit's ranges.
struct Mirror {
    std::vector<Node> nodes;
    std::vector<NodeLod> lod;
    std::vector<VoxelAttr> attrs;
    std::vector<LodRecord> rec;
    template <class T>
    static void copyRanges(std::vector<T>& dst, std::span<const T> src, const std::vector<ElementRange>& ranges) {
        for (const ElementRange& r : ranges) {
            TV_REQUIRE(uint64_t(r.first) + r.count <= dst.size());
            TV_REQUIRE(uint64_t(r.first) + r.count <= src.size());
            std::copy_n(src.begin() + r.first, r.count, dst.begin() + r.first);
        }
    }
    template <class T>
    static void whole(std::vector<T>& dst, std::span<const T> src, uint32_t capacity) {
        dst.assign(capacity, T{});
        std::copy(src.begin(), src.end(), dst.begin());
    }
    void apply(const World& w, const CommitResult& r, bool first) {
        if (first || r.nodesGrown) {
            whole(nodes, w.nodes(), w.nodeCapacity());
            whole(lod, w.lodNodes(), w.nodeCapacity());
        } else {
            copyRanges(nodes, w.nodes(), r.nodes);
            copyRanges(lod, w.lodNodes(), r.lodNodes);
        }
        if (first || r.attrsGrown)
            whole(attrs, w.attrs(), w.attrCapacity());
        else
            copyRanges(attrs, w.attrs(), r.attrs);
        if (first || r.lodRecordsGrown)
            whole(rec, w.lodRecords(), w.lodRecordCapacity());
        else
            copyRanges(rec, w.lodRecords(), r.lodRecords);
    }
    uint64_t hash(uint32_t rootLevel) const {
        return hashNode(Arrays{nodes.data(), attrs.data(), lod.data(), rec.data()}, 0, rootLevel, 0);
    }
};

// An array within the compaction's contract: its free bytes are at most 25 % of its extent, or under its
// threshold (the compaction starts above both).
bool arenaTight(const World::StreamStats::ArenaStats& a) {
    return a.freeBytes * 4 <= a.extentBytes || a.freeBytes <= a.thresholdBytes;
}
bool arenasTight(const World::StreamStats& s) {
    for (const auto& a : s.arenas)
        if (!arenaTight(a))
            return false;
    return true;
}

constexpr double kMiB = 1048576.0;
constexpr int kResizeCooldownCommits = 400; // World's cooldown after a resize of an array (world.hpp "Shrinking")
const char* const kArrayNames[3] = {"nodes", "attrs", "records"};

void printArenas(const char* label, const World::StreamStats& s) {
    std::printf("    %s:", label);
    for (int a = 0; a < 3; ++a)
        std::printf(" %s free %.2f / extent %.2f MiB (threshold %.2f, moved %.2f)%s", kArrayNames[a],
                    double(s.arenas[a].freeBytes) / kMiB, double(s.arenas[a].extentBytes) / kMiB,
                    double(s.arenas[a].thresholdBytes) / kMiB, double(s.arenas[a].movedBytes) / kMiB,
                    a < 2 ? "," : "\n");
}

} // namespace

// ---- size classes ----

TV_TEST(WorldPoolClassesMath) {
    using tv::voxel::poolBlockSize;
    TV_CHECK_EQ(poolBlockSize(0), 0u);
    // Exact (powers of two) up to 8, then four per octave.
    const uint32_t expect[] = {1, 2, 4, 4, 8, 8, 8, 8, 10, 10, 12, 12, 14, 14, 16, 16, 20, 20, 20, 20, 24};
    for (uint32_t n = 1; n <= 21; ++n)
        TV_CHECK_EQ(poolBlockSize(n), expect[n - 1]);
    const uint32_t classes[] = {1, 2, 4, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128};
    for (uint32_t c : classes)
        TV_CHECK_EQ(poolBlockSize(c), c); // a class size is its own class
    // Padding: at most 25 % above 8; never smaller than the request; monotone; idempotent.
    uint32_t prev = 0;
    double padSum = 0.0, padOld = 0.0;
    uint32_t count = 0;
    for (uint32_t n = 1; n <= 200000; ++n) {
        const uint32_t b = poolBlockSize(n);
        TV_REQUIRE(b >= n);
        TV_REQUIRE(b >= prev);
        TV_REQUIRE(poolBlockSize(b) == b);
        if (n > 8)
            TV_REQUIRE(uint64_t(b) * 4 <= uint64_t(n) * 5);
        prev = b;
        if (n > 64) {
            padSum += double(b) / double(n) - 1.0;
            padOld += double(std::bit_ceil(n)) / double(n) - 1.0;
            ++count;
        }
    }
    padSum /= count;
    padOld /= count;
    std::printf("    padding over n in (64, 200000]: classes %.1f %%, powers of two %.1f %%\n", 100.0 * padSum,
                100.0 * padOld);
    TV_CHECK(padSum < 0.15);
    TV_CHECK(padSum < 0.6 * padOld);
    // The largest supported block.
    TV_CHECK_EQ(poolBlockSize(uint32_t(1) << 20), uint32_t(1) << 20);
    TV_CHECK_EQ(poolBlockSize((uint32_t(1) << 20) + 1), (uint32_t(1) << 20) + (uint32_t(1) << 18));
}

// A terrain world: the stored bytes (class sizes) are below those of power-of-two classes, and the padding is
// within the classes' bound.
TV_TEST(WorldPoolFinerClassesSaveBytesOnTerrain) {
    const auto src = tv::world::terrainSource(1024, false);
    std::vector<LodMaterial> materials(16);
    for (size_t i = 0; i < materials.size(); ++i)
        materials[i].albedo = vec3(0.1f + 0.05f * float(i), 0.4f, 0.8f - 0.05f * float(i));
    World w(8, materials, 2);
    w.setSource(src);
    const ChunkTier tiers[] = {ChunkTier::Full, ChunkTier::L2, ChunkTier::L3};
    uint32_t requested = 0;
    for (int32_t z = src->boundsMin().z - src->boundsMin().z % kCh; z < src->boundsMax().z; z += kCh)
        for (int32_t x = src->boundsMin().x - src->boundsMin().x % kCh; x < src->boundsMax().x; x += kCh)
            for (int32_t y = src->boundsMin().y - src->boundsMin().y % kCh; y < src->boundsMax().y; y += kCh)
                if (src->mayHaveContent(ivec3(x, y, z))) {
                    w.requestTier(ivec3(x, y, z), tiers[requested % 3], 0.0f);
                    ++requested;
                }
    TV_REQUIRE(requested > 0);
    CommitOptions opt;
    opt.wait = true;
    opt.waitBatch = 4;
    w.commit(opt);
    TV_CHECK(!w.dirty());
    const World::StreamStats s = w.streamStats();
    TV_CHECK(w.validate());
    TV_CHECK(s.usedBytes > 0);
    TV_CHECK(s.gpuBytes >= s.usedBytes);
    TV_CHECK(s.gpuBytes < s.pow2Bytes);
    // Blocks above 8 elements are padded by at most 25 % (terrain blocks are far larger).
    TV_CHECK(s.gpuBytes * 4 <= s.usedBytes * 5 + 64 * 1024);
    std::printf("    terrain 1024: used %.2f MiB, classes %.2f MiB (+%.1f %%), power-of-two classes %.2f MiB (+%.1f %%)\n",
                double(s.usedBytes) / 1048576.0, double(s.gpuBytes) / 1048576.0,
                100.0 * (double(s.gpuBytes) / double(s.usedBytes) - 1.0), double(s.pow2Bytes) / 1048576.0,
                100.0 * (double(s.pow2Bytes) / double(s.usedBytes) - 1.0));
}

// ---- compaction under churn ----

namespace {
// One window of random tier requests and edits in Full chunks. Every rng() draw is a named local (the order of
// evaluation of function arguments differs between gcc and clang, and the sequence must not).
void churnWindow(World& w, std::mt19937& rng, uint32_t requestPercent, uint32_t tierCount, const ChunkTier* tiers,
                 uint32_t edits) {
    for (int32_t cy = 0; cy < 2; ++cy)
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx) {
                const uint32_t roll = uint32_t(rng());
                const uint32_t tierIndex = uint32_t(rng());
                const uint32_t priority = uint32_t(rng());
                if (roll % 100 < requestPercent)
                    w.requestTier(ivec3(cx * kCh, cy * kCh, cz * kCh), tiers[tierIndex % tierCount],
                                  float(priority % 100));
            }
    for (uint32_t e = 0; e < edits; ++e) {
        const int32_t ex = int32_t(rng() % 4);
        const int32_t ey = int32_t(rng() % 2);
        const int32_t ez = int32_t(rng() % 4);
        const int32_t dx = int32_t(rng() % 256);
        const int32_t dy = int32_t(rng() % 40);
        const int32_t dz = int32_t(rng() % 256);
        const ivec3 cc(ex * kCh, ey * kCh, ez * kCh);
        if (w.chunkTier(cc) != ChunkTier::Full)
            continue;
        VoxelAttr a;
        a.material = 3;
        w.set(cc + ivec3(dx, dy, dz), a);
    }
}
} // namespace

// Churn without compaction piles up free extents above the contract in every array; compaction then moves
// blocks in each of the three arrays until each is within its contract, the GPU mirror kept from the
// commit ranges alone equals the world throughout, and shedding the world shrinks the arrays.
TV_TEST(WorldCompactChurnSettlesAndShrinks) {
    const auto src = std::make_shared<ChurnSource>();
    const std::vector<LodMaterial> mats = testMaterials();
    World w(kRoot, mats, 2);
    w.setSource(src);
    w.setCoarseGeneration(false);
    Mirror mirror;
    bool first = true;
    uint64_t compactBytes = 0; // phase A: compaction off
    uint32_t maxAttrCap = 0;
    uint64_t compactUpload = 0;
    auto commit = [&](bool wait) {
        CommitOptions o;
        o.wait = wait;
        o.waitBatch = 6;
        o.compactBytes = compactBytes;
        o.shrinkMinBytes = uint64_t(1) << 20; // the test world is small
        const CommitResult r = w.commit(o);
        mirror.apply(w, r, first);
        first = false;
        compactUpload += r.compactUploadBytes;
        if (r.needsUpload())
            TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w)); // the in-place ranges carry every change
        maxAttrCap = std::max(maxAttrCap, w.attrCapacity());
        return r;
    };
    std::mt19937 rng(0xC0FFEE);
    const ChunkTier tiers[] = {ChunkTier::Absent, ChunkTier::Full, ChunkTier::Full, ChunkTier::L2,
                               ChunkTier::L2,     ChunkTier::L3,   ChunkTier::L3,   ChunkTier::L4};
    // Fill: everything Full.
    for (int32_t cy = 0; cy < 2; ++cy)
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                w.requestTier(ivec3(cx * kCh, cy * kCh, cz * kCh), ChunkTier::Full, 0.0f);
    commit(true);
    TV_REQUIRE(!w.dirty());
    TV_CHECK(w.validate());

    // Phase A: churn with compaction off.
    constexpr int kWindowsA = 4;
    for (int win = 0; win < kWindowsA; ++win) {
        churnWindow(w, rng, 40, 8, tiers, 6);
        commit(true);
        for (int i = 0; i < 3; ++i)
            commit(false);
        TV_REQUIRE(!w.dirty());
        TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));
    }
    const World::StreamStats holey = w.streamStats();
    printArenas("churn, compaction off", holey);
    TV_CHECK_EQ(holey.compactMovedBytes, uint64_t(0));
    TV_CHECK_EQ(compactUpload, uint64_t(0));
    for (int a = 0; a < 3; ++a)
        TV_CHECK(!arenaTight(holey.arenas[a])); // compaction is needed in every array
    TV_CHECK(w.validate());

    // Phase B: compaction on (the default budget): each array gets compacted until it is within its contract.
    compactBytes = CommitOptions{}.compactBytes;
    int commits = 0;
    while (!arenasTight(w.streamStats()) && commits < 400) {
        commit(false);
        ++commits;
    }
    const World::StreamStats tight = w.streamStats();
    printArenas("compacted", tight);
    std::printf("    %d compaction commits, moved %.1f MiB (uploads charged %.1f MiB)\n", commits,
                double(tight.compactMovedBytes) / kMiB, double(compactUpload) / kMiB);
    TV_CHECK(arenasTight(tight));
    TV_CHECK(commits > 0);
    for (int a = 0; a < 3; ++a)
        TV_CHECK(tight.arenas[a].movedBytes > 0); // blocks moved in each of the three arrays
    TV_CHECK(compactUpload >= tight.compactMovedBytes);
    TV_CHECK(w.validate());
    TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));

    // Phase C: churn with compaction on; the mirror follows every commit.
    constexpr int kWindowsC = 2;
    for (int win = 0; win < kWindowsC; ++win) {
        churnWindow(w, rng, 40, 8, tiers, 6);
        commit(true);
        for (int i = 0; i < 3; ++i)
            commit(false);
        TV_REQUIRE(!w.dirty());
        TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));
    }
    commits = 0;
    while (!arenasTight(w.streamStats()) && commits < 400) {
        commit(false);
        ++commits;
    }
    const World::StreamStats settled = w.streamStats();
    printArenas("settled", settled);
    std::printf("    %d settle commits\n", commits);
    TV_CHECK(arenasTight(settled));
    TV_CHECK(w.validate());
    TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));
    // The compacted pool holds what a fresh tight layout (compact()) holds.
    const uint64_t before = hashWorld(w);
    w.compact();
    TV_CHECK(w.validate());
    TV_CHECK_EQ(hashWorld(w), before);
    mirror.apply(w, CommitResult{}, true);
    TV_CHECK_EQ(mirror.hash(kRoot), before);

    // Shed nearly everything: the arrays compact to the few remaining chunks, and once the cooldown after the
    // last resize has passed, they shrink.
    const uint32_t capBefore[3] = {w.nodeCapacity(), w.attrCapacity(), w.lodRecordCapacity()};
    TV_CHECK(maxAttrCap >= capBefore[1]);
    for (int32_t cy = 0; cy < 2; ++cy)
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                if (cx + cz + cy > 0) {
                    const bool keepCoarse = cx == 1 && cz + cy == 0;
                    w.requestTier(ivec3(cx * kCh, cy * kCh, cz * kCh), keepCoarse ? ChunkTier::L3 : ChunkTier::Absent,
                                  0.0f);
                }
    w.requestTier(ivec3(0, 0, 0), ChunkTier::Full, 0.0f);
    commit(true);
    bool resized = false;
    bool resizedEarly = false;
    for (int i = 0; i < kResizeCooldownCommits + 40; ++i) {
        const CommitResult r = commit(false);
        const bool any = r.attrsGrown || r.nodesGrown || r.lodRecordsGrown;
        resized = resized || any;
        resizedEarly = resizedEarly || (any && i < kResizeCooldownCommits - 10);
    }
    const World::StreamStats small = w.streamStats();
    printArenas("shed", small);
    std::printf("    shed: attr capacity %u -> %u elements (largest seen %u), nodes %u -> %u, records %u -> %u, "
                "capacity %.1f -> %.1f MiB, reserved %.2f MiB\n",
                capBefore[1], w.attrCapacity(), maxAttrCap, capBefore[0], w.nodeCapacity(), capBefore[2],
                w.lodRecordCapacity(), double(settled.capacityBytes) / kMiB, double(small.capacityBytes) / kMiB,
                double(small.reservedBytes) / kMiB);
    TV_CHECK(resized);
    TV_CHECK(!resizedEarly); // the cooldown after the grow of compact() holds for kResizeCooldownCommits
    TV_CHECK(w.attrCapacity() <= capBefore[1] / 2);
    TV_CHECK(small.capacityBytes < settled.capacityBytes / 2);
    TV_CHECK(w.attrs().size() <= w.attrCapacity());
    TV_CHECK(w.nodes().size() <= w.nodeCapacity());
    TV_CHECK(w.lodRecords().size() <= w.lodRecordCapacity());
    TV_CHECK(arenasTight(small));
    TV_CHECK(w.validate());
    TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));
}

// With compaction off (compactBytes 0) nothing moves and the high water only falls when the top block is
// freed; the same churn with compaction on ends with a smaller reserved extent.
TV_TEST(WorldCompactOffKeepsHighWater) {
    const auto src = std::make_shared<ChurnSource>();
    const std::vector<LodMaterial> mats = testMaterials();
    uint64_t reserved[2] = {};
    uint64_t moved[2] = {};
    uint64_t hashes[2] = {};
    for (int on = 0; on < 2; ++on) {
        World w(kRoot, mats, 2);
        w.setSource(src);
        w.setCoarseGeneration(false);
        std::mt19937 rng(77);
        const ChunkTier tiers[] = {ChunkTier::Absent, ChunkTier::Full, ChunkTier::L2, ChunkTier::L3};
        auto commit = [&](bool wait) {
            CommitOptions o;
            o.wait = wait;
            o.waitBatch = 6;
            o.compactBytes = on ? CommitOptions{}.compactBytes : 0;
            w.commit(o);
        };
        for (int win = 0; win < 6; ++win) {
            for (int32_t cz = 0; cz < 4; ++cz)
                for (int32_t cx = 0; cx < 4; ++cx) {
                    const uint32_t tierIndex = uint32_t(rng());
                    w.requestTier(ivec3(cx * kCh, 0, cz * kCh), tiers[tierIndex % 4], 0.0f);
                }
            commit(true);
            for (int i = 0; i < 4; ++i)
                commit(false);
        }
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                w.requestTier(ivec3(cx * kCh, 0, cz * kCh), (cx + cz) % 2 ? ChunkTier::L3 : ChunkTier::Absent, 0.0f);
        commit(true);
        for (int i = 0; i < 100; ++i)
            commit(false);
        TV_CHECK(w.validate());
        const World::StreamStats s = w.streamStats();
        reserved[on] = s.reservedBytes;
        moved[on] = s.compactMovedBytes;
        hashes[on] = hashWorld(w);
    }
    TV_CHECK_EQ(moved[0], uint64_t(0));
    TV_CHECK_EQ(hashes[0], hashes[1]); // same content either way
    TV_CHECK(reserved[1] < reserved[0]);
    std::printf("    reserved after churn: off %.2f MiB, on %.2f MiB (moved %.2f MiB)\n", double(reserved[0]) / kMiB,
                double(reserved[1]) / kMiB, double(moved[1]) / kMiB);
}

// The compaction threshold (free bytes above which, and above 25 % of the extent, an array is compacted) is the
// larger of 1 MiB and 8 typical blocks.
TV_TEST(WorldCompactThresholdChoice) {
    constexpr uint64_t eb[3] = {sizeof(Node) + sizeof(NodeLod), sizeof(VoxelAttr), sizeof(LodRecord)};
    constexpr uint64_t kMinBytes = uint64_t(1) << 20;
    const std::vector<LodMaterial> mats = testMaterials();
    {
        // One small chunk: 8 typical blocks are far below 1 MiB, so the minimum is the threshold (a whole
        // number of elements: within one element of 1 MiB).
        const auto src = std::make_shared<ChurnSource>();
        World w(kRoot, mats, 2);
        w.setSource(src);
        w.setCoarseGeneration(false);
        w.requestTier(ivec3(0, 0, 0), ChunkTier::L4, 0.0f);
        CommitOptions o;
        o.wait = true;
        w.commit(o);
        const World::StreamStats s = w.streamStats();
        for (int a = 0; a < 3; ++a) {
            TV_CHECK(s.arenas[a].thresholdBytes <= kMinBytes);
            TV_CHECK(s.arenas[a].thresholdBytes + eb[a] > kMinBytes);
        }
    }
    {
        // 32 Full chunks: the attribute blocks are large; the threshold is 8 times their mean class size.
        const auto src = std::make_shared<ChurnSource>();
        World w(kRoot, mats, 2);
        w.setSource(src);
        w.setCoarseGeneration(false);
        for (int32_t cy = 0; cy < 2; ++cy)
            for (int32_t cz = 0; cz < 4; ++cz)
                for (int32_t cx = 0; cx < 4; ++cx)
                    w.requestTier(ivec3(cx * kCh, cy * kCh, cz * kCh), ChunkTier::Full, 0.0f);
        CommitOptions o;
        o.wait = true;
        o.waitBatch = 8;
        o.compactBytes = 0;
        w.commit(o);
        const World::StreamStats s = w.streamStats();
        const auto& at = s.arenas[1];
        const uint64_t blocks = s.chunks[uint32_t(ChunkTier::Full)];
        TV_REQUIRE(blocks == 32);
        const uint64_t typicalBytes = (at.extentBytes - at.freeBytes) / blocks;
        TV_CHECK(8 * typicalBytes > kMinBytes);
        TV_CHECK(at.thresholdBytes + eb[1] > 8 * typicalBytes - 8 * eb[1]);
        TV_CHECK(at.thresholdBytes <= 8 * typicalBytes);
        TV_CHECK(at.thresholdBytes > kMinBytes);
    }
}

// The in-place uploads carry the compaction: a mirror of the GPU buffers kept only from each commit's ranges (and
// the whole arrays on a resize) equals the world after every commit, over several seeds and compaction budgets
// (tiny budgets that make blocks wait, a large one), with the arenas validated along the way.
TV_TEST(WorldCompactMirrorStress) {
    const auto src = std::make_shared<ChurnSource>();
    const std::vector<LodMaterial> mats = testMaterials();
    const uint64_t budgets[] = {uint64_t(1) << 16, uint64_t(1) << 18, uint64_t(1) << 22};
    constexpr uint32_t kSeeds = 3;
    constexpr int kWindows = 5;
    uint64_t totalMoved = 0;
    for (uint32_t seed = 1; seed <= kSeeds; ++seed) {
        World w(kRoot, mats, 3);
        w.setSource(src);
        w.setCoarseGeneration(seed % 2 == 0);
        Mirror mirror;
        bool first = true;
        std::mt19937 rng(seed);
        auto commit = [&](bool wait, uint64_t budget) {
            CommitOptions o;
            o.wait = wait;
            o.waitBatch = 5;
            o.compactBytes = budget;
            o.shrinkMinBytes = uint64_t(1) << 18;
            const CommitResult r = w.commit(o);
            mirror.apply(w, r, first);
            if (first || r.needsUpload()) // an idle commit changes nothing
                TV_CHECK_EQ(mirror.hash(kRoot), hashWorld(w));
            first = false;
            return r;
        };
        const ChunkTier tiers[] = {ChunkTier::Absent, ChunkTier::Full, ChunkTier::Full,
                                   ChunkTier::L2,     ChunkTier::L3,   ChunkTier::L4};
        for (int win = 0; win < kWindows; ++win) {
            churnWindow(w, rng, 34, 6, tiers, 5);
            const uint32_t waitRoll = uint32_t(rng());
            const uint32_t budgetRoll = uint32_t(rng());
            commit(waitRoll % 2 == 0, budgets[budgetRoll % 3]);
            for (int i = 0; i < 4; ++i) {
                const CommitResult r = commit(false, uint64_t(1) << 18);
                // The budget counts upload bytes: one step past it at most, the first step up to twice.
                TV_CHECK(r.compactUploadBytes <= (uint64_t(1) << 18) * 2 + (uint64_t(1) << 22));
            }
            if (win % 3 == 2 && !w.dirty())
                TV_REQUIRE(w.validate()); // (slow: rebuilds every chunk)
        }
        commit(true, uint64_t(1) << 22);
        for (int i = 0; i < 20; ++i)
            commit(false, uint64_t(1) << 22);
        TV_CHECK(w.validate());
        totalMoved += w.streamStats().compactMovedBytes;
    }
    std::printf("    stress: %u seeds, moved %.1f MiB\n", kSeeds, double(totalMoved) / kMiB);
    TV_CHECK(totalMoved > 0);
}
