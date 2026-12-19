// Tests of physics/islands.hpp (M9): detachIslands on small worlds (cut pillars, floating
// blobs, size limits, seed order, erasure) and against a brute-force component labelling.
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "physics/islands.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::physics::DetachSettings;
using tv::physics::DetachStats;
using tv::physics::Island;
using tv::physics::detachIslands;
using tv::voxel::LodMaterial;
using tv::voxel::VoxelAttr;
using tv::voxel::World;

std::vector<LodMaterial> materials() { return std::vector<LodMaterial>(8); }

VoxelAttr attr(uint16_t material) {
    VoxelAttr a;
    a.material = material;
    return a;
}

// A 1024-voxel world (rootLevel 5) with a small ground slab (y in [0, 4)) around x, z in [80, 130).
World groundWorld() {
    World w(5, materials(), 1);
    w.fillBox(ivec3{80, 0, 80}, ivec3{130, 4, 130}, attr(1));
    return w;
}

} // namespace

TV_TEST(PhysicsIslandsCutPillarBecomesIsland) {
    // (a) A pillar on the slab, cut horizontally: the top part (y in [31, 60)) is an island.
    World w = groundWorld();
    w.fillBox(ivec3{100, 4, 100}, ivec3{104, 60, 104}, attr(2));
    w.eraseBox(ivec3{100, 30, 100}, ivec3{104, 31, 104});
    const uint64_t before = w.voxelCount();

    DetachStats stats;
    std::vector<Island> islands =
        detachIslands(w, ivec3{100, 30, 100}, ivec3{104, 31, 104}, DetachSettings{}, &stats);
    TV_REQUIRE(islands.size() == 1);
    const Island& top = islands[0];
    TV_CHECK_EQ(top.voxels, uint64_t(4 * 4 * 29));
    TV_CHECK(top.origin == (ivec3{100, 31, 100}));
    TV_REQUIRE(top.shape != nullptr);
    TV_CHECK_EQ(top.shape->stats().voxelCount, uint64_t(4 * 4 * 29));
    const auto a0 = top.shape->get(ivec3{0, 0, 0});
    TV_CHECK(a0.has_value() && a0->material == 2);
    TV_CHECK(top.shape->get(ivec3{3, 28, 3}).has_value());   // world y = 59
    TV_CHECK(!top.shape->get(ivec3{0, 29, 0}).has_value());  // world y = 60 is outside the pillar

    // Erased from the world; the lower pillar (touching the slab) stays.
    TV_CHECK(!w.get(ivec3{100, 31, 100}).has_value());
    TV_CHECK(!w.get(ivec3{103, 59, 103}).has_value());
    TV_CHECK(w.get(ivec3{100, 29, 100}).has_value());
    TV_CHECK(!w.get(ivec3{100, 30, 100}).has_value());
    // (f) Voxel count: before = after + island voxels.
    TV_CHECK_EQ(before, w.voxelCount() + top.voxels);
    TV_CHECK(stats.componentsGrounded >= 1);
}

TV_TEST(PhysicsIslandsUncutPillarStays) {
    // (b) An uncut pillar on the slab: nothing detaches and the world is unchanged.
    World w = groundWorld();
    w.fillBox(ivec3{100, 4, 100}, ivec3{104, 60, 104}, attr(2));
    const uint64_t before = w.voxelCount();
    DetachStats stats;
    std::vector<Island> islands =
        detachIslands(w, ivec3{100, 20, 100}, ivec3{104, 21, 104}, DetachSettings{}, &stats);
    TV_CHECK(islands.empty());
    TV_CHECK_EQ(w.voxelCount(), before);
    TV_CHECK(stats.componentsGrounded >= 1);
}

TV_TEST(PhysicsIslandsFloatingBlob) {
    // (c) A 3 x 3 x 3 blob hanging in the air, crossing 4-voxel brick faces: one island.
    World w = groundWorld();
    w.fillBox(ivec3{10, 20, 10}, ivec3{13, 23, 13}, attr(3));
    const uint64_t before = w.voxelCount();
    std::vector<Island> islands =
        detachIslands(w, ivec3{10, 20, 10}, ivec3{13, 23, 13}, DetachSettings{});
    TV_REQUIRE(islands.size() == 1);
    TV_CHECK_EQ(islands[0].voxels, uint64_t(27));
    TV_CHECK(islands[0].origin == (ivec3{10, 20, 10}));
    TV_CHECK(!w.get(ivec3{11, 21, 11}).has_value());
    TV_CHECK_EQ(before, w.voxelCount() + 27);
}

TV_TEST(PhysicsIslandsSizeLimitAndBoundary) {
    // (d) More voxels than maxIslandVoxels: grounded (stays). A blob on the world's x = 0
    // boundary is grounded too.
    World w = groundWorld();
    w.fillBox(ivec3{10, 20, 10}, ivec3{13, 23, 13}, attr(3));
    w.fillBox(ivec3{0, 40, 40}, ivec3{3, 43, 43}, attr(3));
    const uint64_t before = w.voxelCount();
    DetachSettings tight;
    tight.maxIslandVoxels = 26;
    DetachStats stats;
    std::vector<Island> none =
        detachIslands(w, ivec3{10, 20, 10}, ivec3{13, 23, 13}, tight, &stats);
    TV_CHECK(none.empty());
    TV_CHECK(stats.componentsGrounded >= 1);
    std::vector<Island> boundary =
        detachIslands(w, ivec3{0, 40, 40}, ivec3{3, 43, 43}, DetachSettings{});
    TV_CHECK(boundary.empty());
    TV_CHECK_EQ(w.voxelCount(), before);
}

TV_TEST(PhysicsIslandsSeedOrder) {
    // (e) Two separate blobs: islands come in seed order (z, y, x of the first seed), so the
    // blob with the lower z comes first even though it is added second.
    World w = groundWorld();
    w.fillBox(ivec3{10, 20, 10}, ivec3{12, 22, 12}, attr(3)); // 8 voxels, z from 10
    w.fillBox(ivec3{40, 20, 5}, ivec3{42, 22, 7}, attr(4));   // 8 voxels, z from 5
    const uint64_t before = w.voxelCount();
    std::vector<Island> islands =
        detachIslands(w, ivec3{10, 20, 5}, ivec3{42, 22, 12}, DetachSettings{});
    TV_REQUIRE(islands.size() == 2);
    TV_CHECK(islands[0].origin == (ivec3{40, 20, 5}));
    TV_CHECK(islands[1].origin == (ivec3{10, 20, 10}));
    TV_CHECK_EQ(islands[0].voxels, uint64_t(8));
    TV_CHECK_EQ(islands[1].voxels, uint64_t(8));
    const auto m0 = islands[0].shape->get(ivec3{0, 0, 0});
    TV_CHECK(m0.has_value() && m0->material == 4);
    TV_CHECK_EQ(before, w.voxelCount() + 16);
}

TV_TEST(PhysicsIslandsRandomMatchesBruteForce) {
    // Random voxels in [100, 164)^2 x [0, 64) of a 1024 world (some touch the ground at y = 0).
    // The islands must be exactly the non-grounded components of the brute-force labelling.
    std::mt19937 rng(1234);
    World w(5, materials(), 1);
    std::unordered_set<uint64_t> solid;
    auto key = [](ivec3 p) { return uint64_t(p.x) | (uint64_t(p.y) << 10) | (uint64_t(p.z) << 20); };
    for (int32_t bz = 100; bz < 164; bz += 4)
        for (int32_t by = 0; by < 64; by += 4)
            for (int32_t bx = 100; bx < 164; bx += 4) {
                uint64_t mask = 0;
                std::vector<VoxelAttr> attrs;
                for (uint32_t i = 0; i < 64; ++i)
                    if (rng() % 10 < 3) {
                        mask |= uint64_t(1) << i;
                        attrs.push_back(attr(uint16_t(1 + rng() % 5)));
                    }
                w.writeBrick(ivec3{bx, by, bz}, mask, attrs.data());
                for (uint32_t i = 0; i < 64; ++i)
                    if ((mask >> i) & 1u)
                        solid.insert(key(ivec3{bx, by, bz} + tv::voxel::childCoord(i)));
            }
    const uint64_t total = w.voxelCount();
    TV_CHECK_EQ(total, uint64_t(solid.size()));

    // Brute force: components of solid voxels (6-connected); grounded if any voxel has y <= 0.
    std::unordered_set<uint64_t> seen;
    std::vector<uint64_t> islandSizes;
    uint64_t groundedVoxels = 0;
    for (uint64_t start : solid) {
        if (seen.count(start))
            continue;
        std::vector<uint64_t> stack{start};
        seen.insert(start);
        uint64_t size = 0;
        bool grounded = false;
        while (!stack.empty()) {
            const uint64_t k = stack.back();
            stack.pop_back();
            ++size;
            const ivec3 p{int32_t(k & 1023), int32_t((k >> 10) & 1023), int32_t((k >> 20) & 1023)};
            if (p.y <= 0 || p.x == 0 || p.x == 1023 || p.y == 1023 || p.z == 0 || p.z == 1023)
                grounded = true;
            const ivec3 nb[6] = {p + ivec3{1, 0, 0}, p + ivec3{-1, 0, 0}, p + ivec3{0, 1, 0},
                                 p + ivec3{0, -1, 0}, p + ivec3{0, 0, 1}, p + ivec3{0, 0, -1}};
            for (const ivec3& q : nb) {
                if (q.x < 0 || q.y < 0 || q.z < 0 || q.x > 1023 || q.y > 1023 || q.z > 1023)
                    continue;
                const uint64_t qk = key(q);
                if (solid.count(qk) && !seen.count(qk)) {
                    seen.insert(qk);
                    stack.push_back(qk);
                }
            }
        }
        if (grounded)
            groundedVoxels += size;
        else
            islandSizes.push_back(size);
    }
    std::sort(islandSizes.begin(), islandSizes.end());

    std::vector<Island> islands = detachIslands(w, ivec3{100, 0, 100}, ivec3{164, 64, 164}, DetachSettings{});
    std::vector<uint64_t> got;
    uint64_t islandVoxels = 0;
    for (const Island& isl : islands) {
        got.push_back(isl.voxels);
        islandVoxels += isl.voxels;
        TV_CHECK(isl.shape != nullptr && isl.shape->stats().voxelCount == isl.voxels);
    }
    std::sort(got.begin(), got.end());
    TV_CHECK(got == islandSizes);
    TV_CHECK_EQ(w.voxelCount(), groundedVoxels);
    TV_CHECK_EQ(w.voxelCount() + islandVoxels, total);
}

TV_TEST(PhysicsIslandsAnchorBox) {
    // A floating shell (like the surface-only terrain) with a post on it: the shell never
    // reaches groundY. Without an anchor box a cut through it detaches the whole shell; with
    // the shell's footprint as the anchor box (the shell reaches its sides) only the cut-off
    // top of the post detaches.
    const auto build = []() {
        World w(5, materials(), 1);
        w.fillBox(ivec3{200, 100, 200}, ivec3{264, 103, 264}, attr(1)); // the shell
        w.fillBox(ivec3{230, 103, 230}, ivec3{234, 140, 234}, attr(2)); // the post
        w.eraseBox(ivec3{230, 120, 230}, ivec3{234, 121, 234});         // the cut
        return w;
    };
    const ivec3 lo{230, 120, 230}, hi{234, 121, 234};
    {
        World w = build();
        std::vector<Island> islands = detachIslands(w, lo, hi, DetachSettings{});
        TV_CHECK_EQ(islands.size(), size_t(2)); // shell with the post's foot, and the post's top
    }
    {
        World w = build();
        DetachSettings s;
        s.anchorLo = ivec3{200, 0, 200};
        s.anchorHi = ivec3{264, INT32_MAX, 264};
        std::vector<Island> islands = detachIslands(w, lo, hi, s);
        TV_REQUIRE(islands.size() == 1);
        TV_CHECK_EQ(islands[0].voxels, uint64_t(4 * 4 * 19));
        TV_CHECK(islands[0].origin == (ivec3{230, 121, 230}));
        TV_CHECK(w.get(ivec3{231, 110, 231}).has_value()); // the foot stays
    }
}

TV_TEST(PhysicsIslandsExtremeBoxesNoOverflow) {
    // Box corners near the int range: the seed box is clipped to the world, so an empty box
    // gives nothing, and boxes open to either end of the range (clipped to small boxes at the
    // world's corners; one meets the grounded slab) detach nothing.
    World w = groundWorld();
    const int32_t lo0 = std::numeric_limits<int32_t>::min();
    const int32_t hi0 = std::numeric_limits<int32_t>::max();
    const DetachSettings settings{};
    TV_CHECK(detachIslands(w, ivec3{lo0, lo0, lo0}, ivec3{lo0 + 5, lo0 + 5, lo0 + 5}, settings).empty());
    TV_CHECK(detachIslands(w, ivec3{lo0, lo0, lo0}, ivec3{120, 8, 120}, settings).empty());
    TV_CHECK(detachIslands(w, ivec3{1000, 1000, 1000}, ivec3{hi0, hi0, hi0}, settings).empty());
}
