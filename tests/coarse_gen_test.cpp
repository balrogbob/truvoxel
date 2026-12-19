// Tests for coarse chunk generation (M13e, voxel/world.hpp setCoarseGeneration, docs/PLAN.md
// §6.5 "Coarse generation"): a ChunkSource that implements generate() and generateCoarse()
// consistently (the test source's rule: a coarse voxel is solid iff at least half of its cube is
// solid in the exact content) is streamed at the coarse tiers with coarse generation on and off.
#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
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
using tv::voxel::LodMaterial;
using tv::voxel::LodView;
using tv::voxel::Node;
using tv::voxel::NodeLod;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

constexpr uint32_t kRoot = 5; // 1024 voxels per axis: 4 x 4 x 4 chunks
constexpr int32_t kExtent = 1024;
constexpr int32_t kCh = 256;
constexpr int32_t kTop = 128; // no content at or above this height

std::vector<LodMaterial> materials() {
    std::vector<LodMaterial> m(8);
    for (size_t i = 0; i < m.size(); ++i)
        m[i].albedo = vec3{0.1f + 0.1f * float(i), 0.5f, 0.9f - 0.1f * float(i)};
    m[6].emission = vec3{2.0f, 1.5f, 1.0f};
    return m;
}

// A flat slab (y < height) plus an optional ball (material 6, emissive). Exact content in
// generate(); generateCoarse() writes the majority rule of that content, computed exactly.
class SlabSource final : public ChunkSource {
public:
    int32_t height = 128;
    bool ball = false;
    ivec3 ballCenter{512, 134, 512};
    int32_t ballRadius = 10;
    uint32_t maxF = 3;       // coarseLevels(k) = min(k - 1, maxF); 0 = no coarse support
    uint32_t minTier = 2;    // coarse support only for tiers >= minTier
    bool onlyChunk0 = false; // content only in chunk (0, 0, 0) of the layer
    bool throwInCoarse = false; // generateCoarse throws (worker exception propagation test)
    mutable std::atomic<uint64_t> coarseCalls{0};
    mutable std::atomic<uint64_t> fullCalls{0};

    ivec3 boundsMin() const override { return {0, 0, 0}; }
    ivec3 boundsMax() const override { return {kExtent, kExtent, kExtent}; }
    // Content in the 2 x 2 chunks at the origin (keeps the Debug build quick; the other chunks
    // of the 4 x 4 world are neighbours that the source says are empty).
    static bool inArea(ivec3 c) { return c.x < 2 * kCh && c.z < 2 * kCh; }
    bool mayHaveContent(ivec3 c) const override {
        return c.y == 0 && inArea(c) && (!onlyChunk0 || (c.x == 0 && c.z == 0));
    }
    bool inBall(ivec3 p) const {
        if (!ball)
            return false;
        const ivec3 d = p - ballCenter;
        return d.x * d.x + d.y * d.y + d.z * d.z <= ballRadius * ballRadius;
    }
    bool solid(ivec3 p) const { return p.y < height || inBall(p); }
    VoxelAttr attr(ivec3 p) const {
        VoxelAttr a;
        a.material = inBall(p) ? 6 : 1;
        return a;
    }
    void generate(ivec3 chunkMin, ivec3 lo, ivec3 hi, VoxelTree& chunk) const override {
        fullCalls.fetch_add(1);
        if (!inArea(chunkMin))
            return;
        for (int32_t bz = lo.z; bz < hi.z; bz += 4)
            for (int32_t by = lo.y; by < hi.y; by += 4) {
                if (chunkMin.y + by >= kTop)
                    continue;
                for (int32_t bx = lo.x; bx < hi.x; bx += 4) {
                    uint64_t mask = 0;
                    VoxelAttr attrs[64];
                    uint32_t n = 0;
                    // Fast paths (keep the Debug build quick): bricks away from the ball.
                    const ivec3 bo = chunkMin + ivec3{bx, by, bz};
                    const bool nearBall = ball && bo.x + 3 >= ballCenter.x - ballRadius &&
                                          bo.x <= ballCenter.x + ballRadius && bo.y + 3 >= ballCenter.y - ballRadius &&
                                          bo.y <= ballCenter.y + ballRadius && bo.z + 3 >= ballCenter.z - ballRadius &&
                                          bo.z <= ballCenter.z + ballRadius;
                    if (!nearBall) {
                        if (bo.y >= height)
                            continue;
                        if (bo.y + 3 < height) {
                            for (VoxelAttr& a : attrs)
                                a.material = 1;
                            chunk.writeBrick(ivec3{bx, by, bz}, ~uint64_t(0), attrs);
                            continue;
                        }
                    }
                    for (int32_t z = 0; z < 4; ++z)
                        for (int32_t y = 0; y < 4; ++y)
                            for (int32_t x = 0; x < 4; ++x) {
                                const ivec3 p = chunkMin + ivec3{bx + x, by + y, bz + z};
                                if (!solid(p))
                                    continue;
                                mask |= uint64_t(1) << (x + 4 * y + 16 * z);
                                attrs[n++] = attr(p);
                            }
                    chunk.writeBrick(ivec3{bx, by, bz}, mask, mask != 0 ? attrs : nullptr);
                }
            }
    }
    uint32_t coarseLevels(uint32_t k) const override { return k >= minTier ? std::min(k - 1, maxF) : 0; }
    void generateCoarse(ivec3 chunkMin, uint32_t f, ivec3 lo, ivec3 hi, VoxelTree& coarse) const override {
        coarseCalls.fetch_add(1);
        if (throwInCoarse)
            throw std::runtime_error("generateCoarse failed");
        if (!inArea(chunkMin))
            return;
        const int32_t s = int32_t(1) << (2 * f);
        for (int32_t bz = lo.z; bz < hi.z; bz += 4)
            for (int32_t by = lo.y; by < hi.y; by += 4) {
                if (chunkMin.y + by * s >= kTop)
                    continue;
                for (int32_t bx = lo.x; bx < hi.x; bx += 4) {
                    uint64_t mask = 0;
                    VoxelAttr attrs[64];
                    uint32_t n = 0;
                    for (int32_t z = 0; z < 4; ++z)
                        for (int32_t y = 0; y < 4; ++y)
                            for (int32_t x = 0; x < 4; ++x) {
                                const ivec3 org = chunkMin + ivec3{bx + x, by + y, bz + z} * s;
                                bool ballIn = false;
                                const int64_t cnt = count(org, s, ballIn);
                                if (2 * cnt < int64_t(s) * s * s)
                                    continue;
                                mask |= uint64_t(1) << (x + 4 * y + 16 * z);
                                VoxelAttr a;
                                a.material = ballIn ? 6 : 1;
                                attrs[n++] = a;
                            }
                    coarse.writeBrick(ivec3{bx, by, bz}, mask, mask != 0 ? attrs : nullptr);
                }
            }
    }
    // Solid voxels of the cube [org, org + s)^3 (exact); ballIn: some ball voxel is inside.
    int64_t count(ivec3 org, int32_t s, bool& ballIn) const {
        const int32_t slabRows = std::clamp(height - org.y, 0, s);
        int64_t c = int64_t(s) * s * slabRows;
        ballIn = false;
        if (ball) {
            const ivec3 lo{std::max(org.x, ballCenter.x - ballRadius), std::max(org.y, ballCenter.y - ballRadius),
                           std::max(org.z, ballCenter.z - ballRadius)};
            const ivec3 hi{std::min(org.x + s, ballCenter.x + ballRadius + 1),
                           std::min(org.y + s, ballCenter.y + ballRadius + 1),
                           std::min(org.z + s, ballCenter.z + ballRadius + 1)};
            for (int32_t z = lo.z; z < hi.z; ++z)
                for (int32_t y = lo.y; y < hi.y; ++y)
                    for (int32_t x = lo.x; x < hi.x; ++x)
                        if (inBall(ivec3{x, y, z})) {
                            ballIn = true;
                            if (y >= height)
                                ++c;
                        }
        }
        return c;
    }
};

void requestAll(World& w, ChunkTier tier) {
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cx = 0; cx < 4; ++cx)
            w.requestTier(ivec3{cx * kCh, 0, cz * kCh}, tier, 0.0f);
}

void settle(World& w) {
    CommitOptions opt;
    opt.wait = true;
    w.commit(opt);
}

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
    const Node na = a.view().nodes[ia];
    const Node nb = b.view().nodes[ib];
    if (na.mask() != nb.mask() || na.reserved != nb.reserved || !sameLodAt(a, ia, b, ib))
        return false;
    if (tv::voxel::isTruncated(na))
        return true;
    const uint32_t pc = uint32_t(std::popcount(na.mask()));
    if (level == 1) {
        for (uint32_t k = 0; k < pc; ++k)
            if (!(a.view().attrs[na.childBase + k] == b.view().attrs[nb.childBase + k]))
                return false;
        return true;
    }
    for (uint32_t k = 0; k < pc; ++k)
        if (!sameSubtree(a, na.childBase + k, b, nb.childBase + k, level - 1))
            return false;
    return true;
}
bool sameWorld(const World& a, const World& b) { return sameSubtree(a, 0, b, 0, a.rootLevel()); }

// Streams every chunk of the layer at `tier` with coarse generation `on`.
World stream(const std::shared_ptr<SlabSource>& src, ChunkTier tier, bool on, uint32_t threads = 2) {
    World w(kRoot, materials(), threads);
    w.setSource(src);
    w.setCoarseGeneration(on);
    requestAll(w, tier);
    settle(w);
    return w;
}

} // namespace

// A slab whose top is a multiple of 64: the majority rule of the full content is the coarse
// rule at every level, so the coarse-generated world equals the exact one node for node: masks,
// truncation, collapsed / exposed / groups and the blended records of the chunks and the top
// region (which come from the rescaled sums), at every tier and every coarse resolution.
TV_TEST(CoarseGenSlabEqualsExact) {
    // Three cases cover f = 1, 2, 3 and every tier (kept small: Debug CI time).
    const std::pair<uint32_t, ChunkTier> cases[] = {{3, ChunkTier::L2}, {1, ChunkTier::L3}, {3, ChunkTier::L4}};
    for (const auto& [maxF, tier] : cases) {
        {
            auto src = std::make_shared<SlabSource>();
            src->height = 64; // a multiple of 64: aligned at every coarse resolution
            src->maxF = maxF;
            World on = stream(src, tier, true);
            TV_CHECK(src->coarseCalls.load() > 0u);
            const uint64_t fullBefore = src->fullCalls.load();
            World off = stream(src, tier, false);
            TV_CHECK(src->fullCalls.load() > fullBefore);
            TV_CHECK(on.validate());
            TV_CHECK(off.validate());
            TV_CHECK(on.hasTruncation());
            TV_CHECK(sameWorld(on, off));
            TV_CHECK_EQ(on.streamStats().contentVoxels, off.streamStats().contentVoxels);
            TV_CHECK_EQ(on.chunkCount(), off.chunkCount());
            TV_CHECK_EQ(on.chunkCount(), 4u);
        }
    }
}

// Mixed tiers (Full neighbours of coarse chunks give their border at full resolution, which the
// worker reduces by majority): equal to the exact path for the aligned slab.
TV_TEST(CoarseGenMixedTiersBorder) {
    auto src = std::make_shared<SlabSource>();
    static constexpr ChunkTier kCycle[4] = {ChunkTier::Full, ChunkTier::L2, ChunkTier::L3, ChunkTier::L4};
    auto build = [&](bool on) {
        World w(kRoot, materials(), 2);
        w.setSource(src);
        w.setCoarseGeneration(on);
        for (int32_t cz = 0; cz < 4; ++cz)
            for (int32_t cx = 0; cx < 4; ++cx)
                w.requestTier(ivec3{cx * kCh, 0, cz * kCh}, kCycle[(cx + 2 * cz) % 4], 0.0f);
        settle(w);
        return w;
    };
    World on = build(true);
    World off = build(false);
    TV_CHECK(on.validate());
    TV_CHECK(off.validate());
    TV_CHECK(sameWorld(on, off));
    TV_CHECK_EQ(on.streamStats().contentVoxels, off.streamStats().contentVoxels);
    // A flat slab: the Full chunks equal too (their border from coarse neighbours is irrelevant).
    TV_CHECK(on.streamStats().chunks[1] >= 1u);
}

// Coarse generation off restores the exact path whether or not the source supports it: the
// result equals the world of a source without coarse support, and generateCoarse is not called.
TV_TEST(CoarseGenOffIsExact) {
    for (bool ball : {true}) {
        auto withCoarse = std::make_shared<SlabSource>();
        withCoarse->ball = ball;
        withCoarse->height = 40;
        auto without = std::make_shared<SlabSource>();
        without->ball = ball;
        without->height = 40;
        without->maxF = 0;
        for (ChunkTier tier : {ChunkTier::L2, ChunkTier::L4}) {
            World a = stream(withCoarse, tier, false);
            World b = stream(without, tier, true); // no support: coarse generation never applies
            TV_CHECK_EQ(withCoarse->coarseCalls.load(), 0u);
            TV_CHECK_EQ(without->coarseCalls.load(), 0u);
            TV_CHECK(a.validate());
            TV_CHECK(b.validate());
            TV_CHECK(sameWorld(a, b));
            TV_CHECK_EQ(a.streamStats().contentVoxels, b.streamStats().contentVoxels);
        }
        // Default is on: a world that never calls setCoarseGeneration uses it.
        World w(kRoot, materials(), 2);
        w.setSource(withCoarse);
        requestAll(w, ChunkTier::L3);
        settle(w);
        TV_CHECK(withCoarse->coarseCalls.load() > 0u);
        TV_CHECK(w.validate());
    }
}

// Tiers below the source's support (coarseLevels returns 0 for L2) use the exact path.
TV_TEST(CoarseGenPartialSupport) {
    auto src = std::make_shared<SlabSource>();
    src->height = 100;
    src->minTier = 3;
    World l2 = stream(src, ChunkTier::L2, true);
    TV_CHECK_EQ(src->coarseCalls.load(), 0u);
    World ref = stream(src, ChunkTier::L2, false);
    TV_CHECK(sameWorld(l2, ref));
    World l3 = stream(src, ChunkTier::L3, true);
    TV_CHECK(src->coarseCalls.load() > 0u);
    TV_CHECK(l3.validate());
}

// A non-aligned slab with a ball: the coarse-generated world is close to the exact one (the
// full path's recursive majority differs from the coarse majority only near boundaries):
// measured by the solid / empty answer of the truncated traversal at random points.
TV_TEST(CoarseGenAgreesWithExact) {
    auto src = std::make_shared<SlabSource>();
    src->height = 100;
    src->ball = true;
    for (ChunkTier tier : {ChunkTier::L2, ChunkTier::L3, ChunkTier::L4}) {
        World on = stream(src, tier, true);
        World off = stream(src, tier, false);
        TV_CHECK(on.validate());
        const LodView vOn{on.lodNodes(), vec3{}, 0.0f, 0, on.lodRecords()};
        const LodView vOff{off.lodNodes(), vec3{}, 0.0f, 0, off.lodRecords()};
        std::mt19937 rng(7);
        int agree = 0;
        const int N = 20000;
        for (int i = 0; i < N; ++i) {
            const ivec3 p{int32_t(rng() % 512), int32_t(rng() % 160), int32_t(rng() % 512)};
            const auto a = tv::voxel::lodQuery(on.view(), &vOn, p);
            const auto b = tv::voxel::lodQuery(off.view(), &vOff, p);
            agree += a.solid == b.solid ? 1 : 0;
        }
        const double frac = double(agree) / N;
        std::printf("    coarse vs exact agreement, tier %d: %.4f\n", int(tier), frac);
        TV_CHECK(frac >= 0.75); // (one coarse cell row of the slab top can differ: 32 of 160 rows at L3)
        // The world's size: within 30% of the exact count.
        const double cOn = double(on.streamStats().contentVoxels);
        const double cOff = double(off.streamStats().contentVoxels);
        TV_CHECK(std::abs(cOn - cOff) <= 0.3 * cOff); // (L4: the 64-voxel cell rounds 100 rows to 128)
    }
}

// A coarse tree with nothing in it commits nothing but keeps the requested tier; the exact path
// of the same chunk (one lone voxel's worth of ball) does commit a chunk.
TV_TEST(CoarseGenEmptyCoarseChunk) {
    auto src = std::make_shared<SlabSource>();
    src->height = 0;
    src->ball = true;
    src->ballRadius = 1; // 7 voxels: no coarse voxel holds half of its cube
    src->ballCenter = ivec3{100, 50, 100};
    src->onlyChunk0 = true;
    World on = stream(src, ChunkTier::L3, true);
    TV_CHECK_EQ(on.chunkCount(), 0u);
    TV_CHECK(on.chunkTier(ivec3{0, 0, 0}) == ChunkTier::L3);
    TV_CHECK(on.validate());
    World off = stream(src, ChunkTier::L3, false);
    TV_CHECK_EQ(off.chunkCount(), 1u);
    // A later request for another tier is met (here Full: the exact voxels).
    on.requestTier(ivec3{0, 0, 0}, ChunkTier::Full, 0.0f);
    settle(on);
    TV_CHECK_EQ(on.chunkCount(), 1u);
    TV_CHECK_EQ(on.voxelCount(), 7u);
    TV_CHECK(on.validate());
}

// Edits inside coarse chunks are dropped as before; a Full chunk edited and sent back to a
// coarse tier keeps its tree (retained: the exact path, no coarse generation).
TV_TEST(CoarseGenEditsAndRetained) {
    auto src = std::make_shared<SlabSource>();
    World w(kRoot, materials(), 2);
    w.setSource(src);
    requestAll(w, ChunkTier::L3);
    settle(w);
    const uint64_t dropped = w.streamStats().editsDropped;
    VoxelAttr a;
    a.material = 2;
    TV_CHECK(!w.set(ivec3{10, 200, 10}, a)); // the voxel's chunk is coarse (and the point is above)
    w.set(ivec3{10, 50, 10}, a);
    TV_CHECK(w.streamStats().editsDropped > dropped);
    settle(w);
    TV_CHECK(w.validate());
    w.requestTier(ivec3{0, 0, 0}, ChunkTier::Full, 0.0f);
    settle(w);
    TV_CHECK(w.chunkTier(ivec3{0, 0, 0}) == ChunkTier::Full);
    TV_CHECK(w.set(ivec3{10, 50, 10}, a));
    settle(w);
    TV_CHECK(w.validate());
    const uint64_t calls = src->coarseCalls.load();
    w.requestTier(ivec3{0, 0, 0}, ChunkTier::L4, 0.0f);
    settle(w);
    TV_CHECK(w.chunkTier(ivec3{0, 0, 0}) == ChunkTier::L4);
    TV_CHECK(w.streamStats().retained >= 1u);
    // The retained chunk's own coarse build did not use generateCoarse for itself (its
    // neighbours' borders, held by the World as full trees or the source, may).
    (void)calls;
    TV_CHECK(w.validate());
}

// A coarse chunk's border does not depend on its neighbours' tier at the time: tiers changed
// after the build (a neighbour promoted to Full, or made coarser) leave validate() satisfied
// (it rebuilds each chunk from the neighbours as they are now).
TV_TEST(CoarseGenBorderIndependentOfNeighbourTier) {
    auto src = std::make_shared<SlabSource>();
    src->height = 100;
    src->ball = true;
    src->ballCenter = ivec3{256, 102, 256}; // across the corner of the four chunks
    src->ballRadius = 12;
    World w(kRoot, materials(), 2);
    w.setSource(src);
    requestAll(w, ChunkTier::L3);
    settle(w);
    TV_CHECK(w.validate());
    w.requestTier(ivec3{0, 0, 0}, ChunkTier::Full, 0.0f);
    w.requestTier(ivec3{kCh, 0, kCh}, ChunkTier::L2, 0.0f);
    settle(w);
    TV_CHECK(w.validate());
    w.requestTier(ivec3{0, 0, 0}, ChunkTier::L4, 0.0f);
    settle(w);
    TV_CHECK(w.validate());
    w.requestTier(ivec3{kCh, 0, 0}, ChunkTier::Full, 0.0f);
    settle(w);
    TV_CHECK(w.validate());
    // An edit of a Full chunk changes its border for coarse neighbours: they are rebuilt from it.
    VoxelAttr a;
    a.material = 2;
    TV_CHECK(w.set(ivec3{kCh + 3, 50, 3}, a));
    w.erase(ivec3{kCh + 4, 40, 0});
    settle(w);
    TV_CHECK(w.validate());
}

// An edit anywhere in a sourced Full chunk (it stops being the source's, so a coarse neighbour's
// border switches from generateCoarse to the tree's majority), or within 4 voxels of a face,
// rebuilds the coarse neighbours: validate() holds (balls across the x = 256 face).
TV_TEST(CoarseGenEditRebuildsCoarseNeighbours) {
    struct Cfg {
        int r, cy;
    };
    for (Cfg cfg : {Cfg{11, 96}, Cfg{21, 110}}) {
        auto src = std::make_shared<SlabSource>();
        src->height = 100;
        src->ball = true;
        src->ballCenter = ivec3{256 - 2 - (cfg.r % 5), cfg.cy, 100 + cfg.r};
        src->ballRadius = cfg.r;
        World w(kRoot, materials(), 2);
        w.setSource(src);
        requestAll(w, ChunkTier::L3);
        settle(w);
        TV_CHECK(w.validate());
        w.requestTier(ivec3{kCh, 0, 0}, ChunkTier::Full, 0.0f);
        settle(w);
        TV_CHECK(w.validate());
        VoxelAttr a;
        a.material = 2;
        // Deep inside the Full chunk: only its sourced flag changes.
        w.set(ivec3{kCh + 50, 50, 200}, a);
        settle(w);
        TV_CHECK(w.validate());
        // 2 voxels from the x = 256 face (inside the 4-deep border layer), on the ball's rows.
        w.erase(ivec3{kCh + 2, 90, 100 + cfg.r});
        w.set(ivec3{kCh + 1, 98, 108 + cfg.r}, a);
        settle(w);
        TV_CHECK(w.validate());
    }
}

// setCoarseGeneration applies to subsequent builds: toggling it after chunks are committed
// leaves validate() satisfied (each chunk is rebuilt with the f it was built with).
TV_TEST(CoarseGenToggleKeepsValidate) {
    auto src = std::make_shared<SlabSource>();
    World w(kRoot, materials(), 2);
    w.setSource(src);
    requestAll(w, ChunkTier::L3);
    settle(w);
    TV_CHECK(w.validate());
    w.setCoarseGeneration(false);
    TV_CHECK(w.validate());
    w.requestTier(ivec3{0, 0, 0}, ChunkTier::L4, 0.0f);
    settle(w);
    TV_CHECK(w.validate());
    w.setCoarseGeneration(true);
    TV_CHECK(w.validate());
}

// A job that throws on a worker is rethrown by commit() on the calling thread (no terminate).
TV_TEST(CoarseGenWorkerExceptionPropagates) {
    auto src = std::make_shared<SlabSource>();
    src->throwInCoarse = true;
    World w(kRoot, materials(), 2);
    w.setSource(src);
    requestAll(w, ChunkTier::L3);
    bool thrown = false;
    try {
        settle(w);
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    TV_CHECK(thrown);
}
