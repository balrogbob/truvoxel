// Tests for the water surface (M10, voxel/water_surface.hpp): packing, slab extents, cell and
// level lookups, the ray cast (raycastWater) against hand-worked cases and a brute-force march,
// the scene cast with water (raycastScene), and the transmittance.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/water_surface.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::kWaterAbsorptionB;
using tv::voxel::kWaterAbsorptionG;
using tv::voxel::kWaterAbsorptionR;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::raycastWater;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::WaterSurface;

constexpr uint16_t kWaterMaterial = 7;
constexpr uint16_t kWorldMaterial = 3;

bool near(double a, double b, double eps) {
    return std::fabs(a - b) <= eps;
}

// 2 x 2 cells of 4 voxels at origin (0, 0), baseY 0. Column (0, 0): y [0, 4). Column (1, 0):
// y [0, 8). Columns (0, 1) and (1, 1): dry. World x in [0, 8), z in [0, 8).
WaterSurface grid2x2(int32_t originX = 0, int32_t originZ = 0) {
    WaterSurface w;
    w.originX = originX;
    w.originZ = originZ;
    w.width = 2;
    w.depth = 2;
    w.cellLog2 = 2;
    w.baseY = 0;
    w.material = kWaterMaterial;
    w.cells = {WaterSurface::pack(0, 4), WaterSurface::pack(0, 8), WaterSurface::pack(0, 0),
               WaterSurface::pack(0, 0)};
    return w;
}

Ray ray(vec3 o, vec3 d) {
    return Ray{o, d};
}

} // namespace

TV_TEST(WaterPacking) {
    const uint32_t p = WaterSurface::pack(3, 7);
    TV_CHECK(p == (3u | (7u << 16)));
    WaterSurface w = grid2x2();
    TV_CHECK(w.bottom(0, 0) == 0 && w.top(0, 0) == 4);
    TV_CHECK(w.bottom(1, 0) == 0 && w.top(1, 0) == 8);
    TV_CHECK(WaterSurface::pack(0xFFFFu, 0xFFFFu) == 0xFFFFFFFFu);
    // top <= bottom: no water in the cell.
    w.cells[2] = WaterSurface::pack(5, 5);
    TV_CHECK(w.bottom(0, 1) == 5 && w.top(0, 1) == 5);
    TV_CHECK(!w.empty());
}

TV_TEST(WaterEmptyAndExtents) {
    WaterSurface none;
    TV_CHECK(none.empty());
    TV_CHECK(none.minY() == 0 && none.maxY() == 0);

    WaterSurface dry = grid2x2();
    dry.baseY = 10;
    dry.cells = {WaterSurface::pack(2, 2), WaterSurface::pack(0, 0), WaterSurface::pack(9, 1),
                 WaterSurface::pack(4, 4)};
    TV_CHECK(dry.empty());
    TV_CHECK(dry.minY() == 10 && dry.maxY() == 10);

    WaterSurface w = grid2x2();
    w.baseY = 10;
    w.cells = {WaterSurface::pack(2, 5), WaterSurface::pack(0, 0), WaterSurface::pack(1, 9),
               WaterSurface::pack(0, 0)};
    TV_CHECK(!w.empty());
    TV_CHECK(w.minY() == 11); // lowest absolute bottom of a wet cell: 10 + 1
    TV_CHECK(w.maxY() == 19); // highest absolute top: 10 + 9
}

TV_TEST(WaterCellAndLevel) {
    WaterSurface w = grid2x2(-8, 4); // x in [-8, 8), z in [4, 12)
    uint32_t i = 99;
    uint32_t k = 99;
    TV_CHECK(w.cellAt(-8.0f, 4.0f, i, k) && i == 0 && k == 0);
    TV_CHECK(w.cellAt(-4.0f, 4.0f, i, k) && i == 1 && k == 0);
    TV_CHECK(w.cellAt(-0.5f, 11.5f, i, k) && i == 1 && k == 1);
    TV_CHECK(w.cellAt(-4.5f, 7.9f, i, k) && i == 0 && k == 0);
    // Half-open: the far edge is outside.
    TV_CHECK(!w.cellAt(8.0f, 5.0f, i, k));
    TV_CHECK(!w.cellAt(0.0f, 12.0f, i, k));
    TV_CHECK(!w.cellAt(-8.5f, 5.0f, i, k));
    TV_CHECK(!w.cellAt(0.0f, 3.0f, i, k));

    float level = -1.0f;
    TV_CHECK(w.levelAt(-7.0f, 5.0f, level) && level == 4.0f); // cell (0, 0): top 4
    TV_CHECK(w.levelAt(-2.0f, 5.0f, level) && level == 8.0f); // cell (1, 0): top 8
    TV_CHECK(!w.levelAt(-7.0f, 9.0f, level));                 // cell (0, 1): dry
    TV_CHECK(!w.levelAt(20.0f, 5.0f, level));                 // outside
    WaterSurface none;
    TV_CHECK(!none.levelAt(0.0f, 0.0f, level));
}

TV_TEST(WaterRayDownOntoTop) {
    const WaterSurface w = grid2x2();
    // Onto column (0, 0), top 4, from y 10: t = 6, voxel (2, 3, 2), normal +y.
    RayHit h = raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 100.0f);
    TV_CHECK(h.hit);
    TV_CHECK(near(h.t, 6.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{2, 3, 2}));
    TV_CHECK(h.normal == (ivec3{0, 1, 0}));
    TV_CHECK(h.attr == (VoxelAttr{kWaterMaterial, 0}));
    TV_CHECK(h.lodLevel == 0);
    TV_CHECK(h.steps >= 1);
    // Onto the taller column (1, 0), top 8: t = 2, voxel y 7.
    h = raycastWater(w, ray(vec3{6, 10, 2}, vec3{0, -1, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 2.0, 1e-6) && h.voxel == (ivec3{6, 7, 2}));
}

TV_TEST(WaterRaySideFaces) {
    const WaterSurface w = grid2x2();
    // +x into column (0, 0) through its low x face at x = 0 (t = 5), y 2 in [0, 4).
    RayHit h = raycastWater(w, ray(vec3{-5, 2, 2}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 5.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{0, 2, 2}));
    TV_CHECK(h.normal == (ivec3{-1, 0, 0}));
    // -x into column (1, 0) through its high x face at x = 8 (t = 5): last voxel x = 7.
    h = raycastWater(w, ray(vec3{13, 2, 2}, vec3{-1, 0, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 5.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{7, 2, 2}));
    TV_CHECK(h.normal == (ivec3{1, 0, 0}));
    // +z into column (0, 0) through its low z face (t = 5): voxel z 0.
    h = raycastWater(w, ray(vec3{2, 2, -5}, vec3{0, 0, 1}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 5.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{2, 2, 0}));
    TV_CHECK(h.normal == (ivec3{0, 0, -1}));
    // -z: from z = 13 past the dry cell (0, 1) into column (0, 0) through its high z face at
    // z = 4 (t = 9): last voxel z = 3.
    h = raycastWater(w, ray(vec3{2, 2, 13}, vec3{0, 0, -1}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 9.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{2, 2, 3}));
    TV_CHECK(h.normal == (ivec3{0, 0, 1}));
}

TV_TEST(WaterRayFromInsideAndOver) {
    const WaterSurface w = grid2x2();
    // From inside column (0, 0) (y 2 < its top 4) moving +x: leaves into column (1, 0), but
    // the cell it leaves still holds water at y 2, so no face is hit.
    RayHit h = raycastWater(w, ray(vec3{2, 2, 2}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(!h.hit);
    // From the same column, moving up: no hit inside, and the ray is above the water.
    h = raycastWater(w, ray(vec3{2, 2, 2}, vec3{0, 1, 0}), 100.0f);
    TV_CHECK(!h.hit);
    // Over the lower column (0, 0) at y 6 (above its top 4), then into the taller column
    // (1, 0)'s high side at x = 4: the lower column's top does not hold water at y 6, so the
    // side of (1, 0) is hit at t = 3.5, voxel (4, 6, 2), normal -x.
    h = raycastWater(w, ray(vec3{0.5f, 6, 2}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 3.5, 1e-6));
    TV_CHECK(h.voxel == (ivec3{4, 6, 2}));
    TV_CHECK(h.normal == (ivec3{-1, 0, 0}));
    // Diagonal down-slope onto the top of (0, 0): enters the slab at x = 0 (t = 4, y = 6,
    // above the column) and hits the top at t = 6 (x = 1).
    h = raycastWater(w, ray(vec3{-2, 10, 2}, vec3{0.5f, -1, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 6.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{1, 3, 2}));
    TV_CHECK(h.normal == (ivec3{0, 1, 0}));
}

TV_TEST(WaterRayBoundaryAndTMax) {
    const WaterSurface w = grid2x2();
    // Inclusive top edge: y = 4 exactly on column (0, 0)'s top, moving +x: hit at t = 5.
    RayHit h = raycastWater(w, ray(vec3{-5, 4, 2}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 5.0, 1e-6));
    // tMax is inclusive: the top hit at t = 6 counts at tMax = 6, not below it.
    TV_CHECK(raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 6.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 5.9f).hit);
    // Miss above the slab (going up), and a ray missing the grid sideways.
    TV_CHECK(!raycastWater(w, ray(vec3{2, 20, 2}, vec3{0, 1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{-5, 20, 2}, vec3{1, 0, 0}), 100.0f).hit);
    // Zero direction and an empty surface never hit.
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, 0, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(WaterSurface{}, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
}

TV_TEST(WaterRayGrazingBoundary) {
    const WaterSurface w = grid2x2();
    // Along the plane x = 4 (the boundary of columns (0, 0) and (1, 0)): the ray belongs to
    // column (1, 0) (half-open cells), so it enters that column's low z face at t = 5.
    RayHit h = raycastWater(w, ray(vec3{4, 6, -5}, vec3{0, 0, 1}), 100.0f);
    TV_CHECK(h.hit && near(h.t, 5.0, 1e-6));
    TV_CHECK(h.voxel == (ivec3{4, 6, 0}));
    // Down exactly along the boundary between wet (1, 0) and dry (1, 1)-side: no spurious hit.
    h = raycastWater(w, ray(vec3{4, 20, 4}, vec3{0, -1, 0}), 100.0f);
    TV_CHECK(!h.hit);
}

TV_TEST(WaterRayBruteForce) {
    // Random surfaces; rays from above the slab aimed into the grid volume. The DDA's first hit
    // must agree with a march in tiny steps (first sample that is wet with a dry predecessor
    // from another column, or from above the column's top).
    std::mt19937 rng(20260418u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    int agreed = 0;
    int hits = 0;
    for (int trial = 0; trial < 6; ++trial) {
        WaterSurface w;
        w.originX = 0;
        w.originZ = 0;
        w.width = 4;
        w.depth = 4;
        w.cellLog2 = 2;
        w.baseY = 0;
        w.material = kWaterMaterial;
        w.cells.resize(16);
        for (auto& c : w.cells) {
            const uint32_t bottom = static_cast<uint32_t>(unit(rng) * 6.0f);
            const uint32_t height = unit(rng) < 0.25f ? 0u : 1u + static_cast<uint32_t>(unit(rng) * 9.0f);
            c = WaterSurface::pack(bottom, bottom + height);
        }
        for (int r = 0; r < 60; ++r) {
            const vec3 target{unit(rng) * 16.0f, unit(rng) * 10.0f - 2.0f, unit(rng) * 16.0f};
            // Above every top (<= 14) and above the target: the rays only come down, entering
            // the slab through its top plane or through the sides.
            const vec3 origin{unit(rng) * 40.0f - 12.0f, 15.0f + unit(rng) * 11.0f,
                              unit(rng) * 40.0f - 12.0f};
            vec3 d{target.x - origin.x, target.y - origin.y, target.z - origin.z};
            const float len = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            d = vec3{d.x / len, d.y / len, d.z / len};
            const Ray rr = ray(origin, d);
            const float tMax = 60.0f;
            const RayHit dda = raycastWater(w, rr, tMax);

            // Brute force.
            const double h = 2.0e-3;
            std::optional<double> brute;
            bool prevWet = false;
            uint32_t prevI = 0xFFFFFFFFu;
            uint32_t prevK = 0xFFFFFFFFu;
            float prevY = 0.0f;
            for (long s = 1; static_cast<double>(s) * h <= tMax && !brute; ++s) {
                const double t = static_cast<double>(s) * h;
                const vec3 p{rr.origin.x + rr.direction.x * static_cast<float>(t),
                             rr.origin.y + rr.direction.y * static_cast<float>(t),
                             rr.origin.z + rr.direction.z * static_cast<float>(t)};
                uint32_t ci = 0xFFFFFFFFu; // outside the grid: no cell
                uint32_t ck = 0xFFFFFFFFu;
                bool wet = false;
                float top = 0.0f;
                if (!w.cellAt(p.x, p.z, ci, ck)) {
                    ci = 0xFFFFFFFFu;
                    ck = 0xFFFFFFFFu;
                } else {
                    if (w.top(ci, ck) > w.bottom(ci, ck)) {
                        const float bot = static_cast<float>(w.baseY + static_cast<int32_t>(w.bottom(ci, ck)));
                        top = static_cast<float>(w.baseY + static_cast<int32_t>(w.top(ci, ck)));
                        wet = bot <= p.y && p.y < top;
                    }
                }
                if (wet && !prevWet && (ci != prevI || ck != prevK || prevY >= top))
                    brute = t;
                prevWet = wet;
                prevI = ci;
                prevK = ck;
                prevY = p.y;
            }

            if (dda.hit)
                ++hits;
            const bool same = dda.hit == brute.has_value() &&
                              (!dda.hit || std::fabs(dda.t - *brute) <= 2.0 * h + 1e-4);
            if (same)
                ++agreed;
            else
                std::printf("    brute mismatch: trial %d ray %d dda=%d t=%g brute=%d t=%g o=(%g %g %g) d=(%g %g %g) vox=(%d %d %d) n=(%d %d %d)\n",
                            trial, r, dda.hit ? 1 : 0, dda.t, brute.has_value() ? 1 : 0,
                            brute.value_or(-1.0), rr.origin.x, rr.origin.y, rr.origin.z,
                            rr.direction.x, rr.direction.y, rr.direction.z, dda.voxel.x,
                            dda.voxel.y, dda.voxel.z, dda.normal.x, dda.normal.y, dda.normal.z);
            TV_CHECK(same);
            if (dda.hit) {
                // The reported hit must be a water voxel's face within its column.
                TV_CHECK(dda.attr.material == kWaterMaterial);
            }
        }
    }
    TV_CHECK(hits > 60); // the test rays do reach the water
    TV_CHECK(agreed == 6 * 60);
}

TV_TEST(WaterSceneWorldWins) {
    // Water columns at x in [8, 16), voxels with x in [8, 16) and y [0, 4).
    const WaterSurface w = grid2x2(8, 0);
    VoxelTree world(3);
    world.set(ivec3{3, 2, 2}, VoxelAttr{kWorldMaterial, 0});
    // The world voxel at x = 3 is in front of the water at x = 8: the world wins.
    const tv::voxel::SceneHit s = tv::voxel::raycastScene(
        TreeView(world), nullptr, std::span<const tv::voxel::ObjectSlot>(), &w,
        ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(s.hit.hit && s.instance == 0);
    TV_CHECK(s.hit.voxel == (ivec3{3, 2, 2}));
    TV_CHECK(s.hit.attr.material == kWorldMaterial);
    TV_CHECK(near(s.hit.t, 2.5, 1e-6));
}

TV_TEST(WaterSceneWaterWins) {
    const WaterSurface w = grid2x2(8, 0);
    VoxelTree world(3);
    world.set(ivec3{30, 2, 2}, VoxelAttr{kWorldMaterial, 0}); // behind the water
    const tv::voxel::SceneHit s = tv::voxel::raycastScene(
        TreeView(world), nullptr, std::span<const tv::voxel::ObjectSlot>(), &w,
        ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(s.hit.hit && s.instance == 0);
    TV_CHECK(s.hit.attr.material == kWaterMaterial);
    TV_CHECK(s.hit.voxel == (ivec3{8, 2, 2}));
    TV_CHECK(s.worldNormal == (vec3{-1, 0, 0}));
    TV_CHECK(near(s.hit.t, 7.5, 1e-6));
    // With tMax short of the water face: nothing.
    const tv::voxel::SceneHit none = tv::voxel::raycastScene(
        TreeView(world), nullptr, std::span<const tv::voxel::ObjectSlot>(), &w,
        ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 7.0f);
    TV_CHECK(!none.hit.hit);
    // A null or empty water: the world only.
    const tv::voxel::SceneHit dry = tv::voxel::raycastScene(
        TreeView(world), nullptr, std::span<const tv::voxel::ObjectSlot>(), nullptr,
        ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(dry.hit.hit && dry.hit.voxel == (ivec3{30, 2, 2}));
}

TV_TEST(WaterSceneTieGoesToWorld) {
    // A world voxel whose face lies on the water's face at x = 8 (t = 7.5 for both): the world
    // wins the tie.
    const WaterSurface w = grid2x2(8, 0);
    VoxelTree world(3);
    world.set(ivec3{8, 2, 2}, VoxelAttr{kWorldMaterial, 0});
    const tv::voxel::SceneHit s = tv::voxel::raycastScene(
        TreeView(world), nullptr, std::span<const tv::voxel::ObjectSlot>(), &w,
        ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 100.0f);
    TV_CHECK(s.hit.hit && s.instance == 0);
    TV_CHECK(s.hit.attr.material == kWorldMaterial);
    TV_CHECK(s.hit.voxel == (ivec3{8, 2, 2}));
    TV_CHECK(near(s.hit.t, 7.5, 1e-6));
    // Occlusion ignores water: a shadow ray through the water sees nothing.
    VoxelTree empty(3);
    TV_CHECK(!tv::voxel::occludedScene(TreeView(empty), nullptr,
                                       std::span<const tv::voxel::ObjectSlot>(),
                                       ray(vec3{0.5f, 2.5f, 2.5f}, vec3{1, 0, 0}), 100.0f));
}

TV_TEST(WaterTransmittance) {
    const WaterSurface w = grid2x2();
    const float kR = kWaterAbsorptionR;
    const float kG = kWaterAbsorptionG;
    const float kB = kWaterAbsorptionB;
    // Above the water: 1.
    vec3 tr = tv::voxel::waterTransmittance(w, vec3{2, 10, 2}, vec3{0, -1, 0}, 3.0f);
    TV_CHECK(tr.x == 1.0f && tr.y == 1.0f && tr.z == 1.0f);
    // Under the water, looking down: L = t.
    tr = tv::voxel::waterTransmittance(w, vec3{2, 3, 2}, vec3{0, -1, 0}, 2.0f);
    TV_CHECK(near(tr.x, std::exp(-kR * 2.0), 1e-6));
    TV_CHECK(near(tr.y, std::exp(-kG * 2.0), 1e-6));
    TV_CHECK(near(tr.z, std::exp(-kB * 2.0), 1e-6));
    // Under the water, looking up: the segment leaves at the surface, L = (4 - 1) / 1 = 3.
    tr = tv::voxel::waterTransmittance(w, vec3{2, 1, 2}, vec3{0, 1, 0}, 10.0f);
    TV_CHECK(near(tr.x, std::exp(-kR * 3.0), 1e-6));
    TV_CHECK(near(tr.z, std::exp(-kB * 3.0), 1e-6));
    // Infinite t looking down: fully absorbed; looking up: limited by the surface.
    const float inf = std::numeric_limits<float>::infinity();
    tr = tv::voxel::waterTransmittance(w, vec3{2, 1, 2}, vec3{0, -1, 0}, inf);
    TV_CHECK(tr.x == 0.0f && tr.y == 0.0f && tr.z == 0.0f);
    tr = tv::voxel::waterTransmittance(w, vec3{2, 1, 2}, vec3{0, 1, 0}, inf);
    TV_CHECK(near(tr.y, std::exp(-kG * 3.0), 1e-6));
    // Outside the grid: 1.
    tr = tv::voxel::waterTransmittance(w, vec3{-5, 1, 2}, vec3{0, -1, 0}, 2.0f);
    TV_CHECK(tr.x == 1.0f && tr.y == 1.0f && tr.z == 1.0f);
}

TV_TEST(WaterSummaryCache) {
    WaterSurface w = grid2x2();
    w.baseY = 10;
    w.cells = {WaterSurface::pack(2, 5), WaterSurface::pack(0, 0), WaterSurface::pack(1, 9),
               WaterSurface::pack(0, 0)};
    TV_CHECK(!w.summaryValid);
    // The scan (no cache): these are the values the accessors must keep giving.
    const bool scanEmpty = w.empty();
    const int32_t scanMin = w.minY();
    const int32_t scanMax = w.maxY();
    TV_CHECK(!scanEmpty && scanMin == 11 && scanMax == 19);

    w.updateSummary();
    TV_CHECK(w.summaryValid);
    TV_CHECK(w.summaryEmpty == scanEmpty && w.summaryMinY == scanMin && w.summaryMaxY == scanMax);
    TV_CHECK(w.empty() == scanEmpty && w.minY() == scanMin && w.maxY() == scanMax);

    // While the cache is valid the accessors read it (a deliberately wrong value shows).
    w.summaryMinY = 99;
    TV_CHECK(w.minY() == 99);
    // Invalidated: the accessors scan again.
    w.summaryValid = false;
    TV_CHECK(w.minY() == scanMin && w.maxY() == scanMax && w.empty() == scanEmpty);

    // Dry and default surfaces.
    WaterSurface dry = grid2x2();
    dry.baseY = 10;
    dry.cells = {WaterSurface::pack(2, 2), WaterSurface::pack(0, 0), WaterSurface::pack(9, 1),
                 WaterSurface::pack(4, 4)};
    dry.updateSummary();
    TV_CHECK(dry.summaryValid && dry.summaryEmpty && dry.summaryMinY == 10 && dry.summaryMaxY == 10);
    WaterSurface none;
    none.updateSummary();
    TV_CHECK(none.summaryValid && none.summaryEmpty && none.minY() == 0 && none.maxY() == 0);

    // updateSummary matches the scan on random grids, and a raycast with the cache valid gives
    // the same hit as without it.
    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (int trial = 0; trial < 40; ++trial) {
        WaterSurface r;
        r.originX = -4;
        r.originZ = 0;
        r.width = 3;
        r.depth = 5;
        r.cellLog2 = 2;
        r.baseY = static_cast<int32_t>(unit(rng) * 20.0f) - 10;
        r.material = kWaterMaterial;
        r.cells.resize(15);
        for (auto& c : r.cells) {
            const uint32_t bottom = static_cast<uint32_t>(unit(rng) * 6.0f);
            const uint32_t height = unit(rng) < 0.4f ? 0u : 1u + static_cast<uint32_t>(unit(rng) * 9.0f);
            c = WaterSurface::pack(bottom, bottom + height);
        }
        const bool e = r.empty();
        const int32_t mn = r.minY();
        const int32_t mx = r.maxY();
        WaterSurface cached = r;
        cached.updateSummary();
        TV_CHECK(cached.summaryEmpty == e && cached.summaryMinY == mn && cached.summaryMaxY == mx);
        for (int q = 0; q < 8; ++q) {
            const vec3 o{unit(rng) * 30.0f - 12.0f, 20.0f + unit(rng) * 5.0f, unit(rng) * 30.0f - 6.0f};
            const vec3 d{unit(rng) - 0.5f, -0.2f - unit(rng), unit(rng) - 0.5f};
            const RayHit a = raycastWater(r, ray(o, d), 80.0f);
            const RayHit b = raycastWater(cached, ray(o, d), 80.0f);
            TV_CHECK(a.hit == b.hit && a.t == b.t && a.voxel == b.voxel && a.normal == b.normal);
        }
    }
}

TV_TEST(WaterRayNonFiniteAndShortCells) {
    const WaterSurface w = grid2x2();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    // The valid ray hits (sanity), then each non-finite component misses.
    TV_CHECK(raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{nan, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, nan, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, nan}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{nan, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, nan, 2}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, nan}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{inf, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, -inf, 2}, vec3{0, 1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{inf, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -inf, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(w, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), nan).hit);
    // A cells vector shorter than width * depth: miss, and no read past its end.
    WaterSurface shortW = grid2x2();
    shortW.cells.resize(3);
    TV_CHECK(!raycastWater(shortW, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
    TV_CHECK(!raycastWater(shortW, ray(vec3{-5, 2, 2}, vec3{1, 0, 0}), 100.0f).hit);
    shortW.cells.clear();
    TV_CHECK(!raycastWater(shortW, ray(vec3{2, 10, 2}, vec3{0, -1, 0}), 100.0f).hit);
    shortW.updateSummary(); // must not read past the end either
    TV_CHECK(shortW.summaryValid);
}

TV_TEST(WaterRayCellBorderTopFace) {
    // Rays over column (0, 0) (top 4) that cross the top plane y = 8 of column (1, 0) within a
    // few float ulps of its low x border (x = 4). Each enters the water of column (1, 0): through
    // its side (y at the border <= 8) or its top, so each must hit. Rounding used to drop some:
    // the side test rejected the border point (y0 > top) and the top test rejected the top
    // crossing computed just before the border.
    const WaterSurface w = grid2x2();
    const float ulp = std::nextafter(4.0f, 5.0f) - 4.0f;
    std::mt19937 rng(77u);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    int topHits = 0;
    int total = 0;
    for (int r = 0; r < 20000; ++r) {
        const float ox = 2.0f + unit(rng);
        const float slope = 0.5f + 1.5f * unit(rng);
        const int k = static_cast<int>(unit(rng) * 13.0f) - 6; // crossing at x = 4 + k * ulp
        const float xc = 4.0f + static_cast<float>(k) * ulp;
        const vec3 o{ox, 8.0f + slope * (xc - ox), 2.0f};
        vec3 d{1.0f, -slope, 0.0f};
        const float len = std::sqrt(d.x * d.x + d.y * d.y);
        d = vec3{d.x / len, d.y / len, 0.0f};
        const RayHit h = raycastWater(w, Ray{o, d}, 100.0f);
        ++total;
        TV_CHECK(h.hit);
        if (!h.hit)
            continue;
        TV_CHECK(h.voxel.x >= 4 && h.voxel.x <= 7 && h.voxel.z == 2);
        TV_CHECK(h.voxel.y >= 0 && h.voxel.y <= 7);
        TV_CHECK((h.normal == ivec3{-1, 0, 0}) || (h.normal == ivec3{0, 1, 0}));
        if (h.normal == ivec3{0, 1, 0})
            ++topHits;
    }
    TV_CHECK(total == 20000);
    TV_CHECK(topHits > 0); // the top-face branch is exercised
}
