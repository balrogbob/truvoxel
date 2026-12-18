// Tests for the M6 light cache (render/light_cache): keys and hashing, facePoint, the CPU table,
// the commit rule with change detection, the display history, and the CPU checks (analytic and
// image reference, revisit, shadow, relative RMSE) on synthetic images.
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "render/light_cache.hpp"
#include "render/pt_common.hpp"
#include "test.hpp"

namespace {

// The test images are square.
uint32_t sideOf(size_t n) {
    return static_cast<uint32_t>(std::lround(std::sqrt(static_cast<double>(n))));
}

using tv::CpuLightCache;
using tv::DecodedVisibility;
using tv::GpuCacheEntry;
using tv::GpuCacheResult;
using tv::GpuHistory;
using tv::ivec3;
using tv::VisibilityTexel;
using tv::vec3;

constexpr float kNaNf = std::numeric_limits<float>::quiet_NaN();
constexpr uint32_t kSide = 16; // 256 pixels: two tile rows and columns of 8x8

VisibilityTexel hitTexel(uint32_t face) {
    DecodedVisibility d;
    d.hit = true;
    d.normal = tv::decodeFace(face);
    d.t = 1.0f;
    d.material = 1;
    return tv::packVisibility(d);
}

VisibilityTexel missTexel() { return tv::packVisibility(DecodedVisibility{}); }

GpuHistory hist(vec3 mean, float lum2, float n) {
    GpuHistory h;
    h.mean = mean;
    h.lum2 = lum2;
    h.n = n;
    return h;
}

GpuCacheResult result(vec3 value, uint32_t count) {
    GpuCacheResult r;
    r.sum = value * static_cast<float>(count);
    const float lum = tv::pt::luminance(value);
    r.sumLum2 = lum * lum * static_cast<float>(count);
    r.count = count;
    return r;
}

// Keys of voxels (i, 0, 0) face 1 whose home slot (hash & mask) is `home`, the first `count`.
std::vector<uint64_t> keysWithHome(uint64_t home, uint64_t mask, size_t count) {
    std::vector<uint64_t> keys;
    for (uint32_t i = 1; i < 65536 && keys.size() < count; ++i) {
        const uint64_t k = tv::cacheKey(ivec3{static_cast<int32_t>(i), 0, 0}, 1);
        if ((tv::cacheHash(k) & mask) == home)
            keys.push_back(k);
    }
    return keys;
}

void checkPoint(vec3 p, float x, float y, float z) {
    TV_CHECK_EQ(p.x, x);
    TV_CHECK_EQ(p.y, y);
    TV_CHECK_EQ(p.z, z);
}

// --- Keys and hash ----------------------------------------------------------------------------

TV_TEST(light_cache_key_round_trip) {
    const ivec3 voxels[] = {{0, 0, 0}, {1, 2, 3}, {65535, 0, 0}, {0, 65535, 0}, {0, 0, 65535},
                            {65535, 65535, 65535}, {12345, 54321, 7}};
    for (const ivec3& v : voxels) {
        for (uint32_t face = 1; face <= 6; ++face) {
            const uint64_t k = tv::cacheKey(v, face);
            TV_CHECK(k != 0);
            TV_CHECK(tv::cacheKeyVoxel(k) == v);
            TV_CHECK_EQ(tv::cacheKeyFace(k), face);
        }
    }
    // Face 6 of voxel 65535 sets bits 48..50 and keeps the 48 voxel bits.
    TV_CHECK_EQ(tv::cacheKey(ivec3{65535, 65535, 65535}, 6), 0x0006FFFFFFFFFFFFull);
    TV_CHECK_EQ(tv::cacheKey(ivec3{0, 0, 0}, 1), 0x0001000000000000ull);
}

TV_TEST(light_cache_hash_known_value) {
    // splitmix64 finalizer by hand for k = 1 (z0 = 1 ^ 0 = 1):
    //   z1 = 0xbf58476d1ce4e5b9, z2 = (z1 ^ (z1 >> 27)) * 0x94d049bb133111eb,
    //   result = z2 ^ (z2 >> 31) = 0x5692161d100b05e5 (checked with an independent script).
    TV_CHECK_EQ(tv::cacheHash(0), 0ull);
    TV_CHECK_EQ(tv::cacheHash(1), 0x5692161d100b05e5ull);
    // Key with voxel (1, 2, 3) face 5: 0x5000300020001.
    TV_CHECK_EQ(tv::cacheHash(tv::cacheKey(ivec3{1, 2, 3}, 5)), 0x1a4e7988218bc191ull);
}

// --- facePoint ----------------------------------------------------------------------------------

TV_TEST(light_cache_face_point_all_faces) {
    const ivec3 v{2, 3, 4};
    // u = 0.25 goes to the lower-numbered free axis, v = 0.75 to the higher one.
    checkPoint(tv::facePoint(v, 1, 0.25f, 0.75f), 3.0f, 3.25f, 4.75f); // +x plane x = 3
    checkPoint(tv::facePoint(v, 2, 0.25f, 0.75f), 2.0f, 3.25f, 4.75f); // -x plane x = 2
    checkPoint(tv::facePoint(v, 3, 0.25f, 0.75f), 2.25f, 4.0f, 4.75f); // +y plane y = 4
    checkPoint(tv::facePoint(v, 4, 0.25f, 0.75f), 2.25f, 3.0f, 4.75f); // -y plane y = 3
    checkPoint(tv::facePoint(v, 5, 0.25f, 0.75f), 2.25f, 3.75f, 5.0f); // +z plane z = 5
    checkPoint(tv::facePoint(v, 6, 0.25f, 0.75f), 2.25f, 3.75f, 4.0f); // -z plane z = 4
}

TV_TEST(light_cache_face_point_size_one_is_m6_bitwise) {
    // The M6 formula, written out: size 1 must reproduce it bit for bit.
    const auto oldFacePoint = [](ivec3 voxel, uint32_t face, float u, float v) {
        const ivec3 normal = tv::decodeFace(face);
        int a = normal.x != 0 ? 0 : (normal.y != 0 ? 1 : 2);
        const int b = a == 0 ? 1 : 0;
        const int c = a == 2 ? 1 : 2;
        vec3 p{};
        p[a] = static_cast<float>(voxel[a]) + (normal[a] > 0 ? 1.0f : 0.0f);
        p[b] = static_cast<float>(voxel[b]) + u;
        p[c] = static_cast<float>(voxel[c]) + v;
        return p;
    };
    uint32_t state = 77u;
    const auto unit = [&state]() {
        state = state * 1664525u + 1013904223u;
        return static_cast<float>(state >> 8) * (1.0f / 16777216.0f);
    };
    int mismatches = 0;
    for (int i = 0; i < 1000; ++i) {
        const ivec3 v{static_cast<int32_t>(unit() * 500.0f), static_cast<int32_t>(unit() * 500.0f),
                      static_cast<int32_t>(unit() * 500.0f)};
        const float u = unit();
        const float w = unit();
        for (uint32_t face = 1; face <= 6; ++face) {
            const vec3 want = oldFacePoint(v, face, u, w);
            const vec3 got = tv::facePoint(v, face, u, w, 1);
            for (int a = 0; a < 3; ++a)
                if (std::bit_cast<uint32_t>(want[a]) != std::bit_cast<uint32_t>(got[a]))
                    ++mismatches;
        }
    }
    TV_CHECK_EQ(mismatches, 0);
}

TV_TEST(light_cache_face_point_size_eight_spans_face) {
    const ivec3 v{2, 3, 4};
    // Planes move to the far side of the cell (+) or stay on the near side (-); the free axes
    // span [lo, lo + 8).
    checkPoint(tv::facePoint(v, 1, 0.25f, 0.75f, 8), 10.0f, 5.0f, 10.0f); // +x plane x = 10
    checkPoint(tv::facePoint(v, 2, 0.25f, 0.75f, 8), 2.0f, 5.0f, 10.0f);  // -x plane x = 2
    checkPoint(tv::facePoint(v, 3, 0.25f, 0.75f, 8), 4.0f, 11.0f, 10.0f); // +y plane y = 11
    checkPoint(tv::facePoint(v, 4, 0.25f, 0.75f, 8), 4.0f, 3.0f, 10.0f);  // -y plane y = 3
    checkPoint(tv::facePoint(v, 5, 0.25f, 0.75f, 8), 4.0f, 9.0f, 12.0f); // +z plane z = 12
    checkPoint(tv::facePoint(v, 6, 0.25f, 0.75f, 8), 4.0f, 9.0f, 4.0f);  // -z plane z = 4
    // The corners (u, v) = (0, 0) and (1, 1) of the face land on the cell's edges.
    checkPoint(tv::facePoint(v, 1, 0.0f, 0.0f, 8), 10.0f, 3.0f, 4.0f);
    checkPoint(tv::facePoint(v, 1, 1.0f, 1.0f, 8), 10.0f, 11.0f, 12.0f);
}

TV_TEST(light_cache_key_level_roundtrip) {
    const ivec3 voxels[] = {ivec3{0, 0, 0}, ivec3{5, 64, 128}, ivec3{65535, 1, 4096}};
    for (const ivec3& v : voxels) {
        for (uint32_t face = 1; face <= 6; ++face) {
            for (uint32_t e = 0; e < 16; ++e) {
                const uint64_t k = tv::cacheKey(v, face, e);
                TV_CHECK_EQ(tv::cacheKeyLevel(k), e);
                TV_CHECK(tv::cacheKeyVoxel(k) == v);
                TV_CHECK_EQ(tv::cacheKeyFace(k), face);
                TV_CHECK(k != 0);
            }
        }
    }
    // The default level is 0, and the level never disturbs the voxel or face fields.
    TV_CHECK_EQ(tv::cacheKey(ivec3{3, 4, 5}, 2), tv::cacheKey(ivec3{3, 4, 5}, 2, 0));
    TV_CHECK(tv::cacheKey(ivec3{3, 4, 5}, 2, 1) != tv::cacheKey(ivec3{3, 4, 5}, 2, 0));
    TV_CHECK(tv::cacheKey(ivec3{3, 4, 5}, 2, 2) != tv::cacheKey(ivec3{3, 4, 5}, 2, 1));
    TV_CHECK(tv::cacheKey(ivec3{3, 4, 5}, 2, 4) != tv::cacheKey(ivec3{3, 4, 5}, 3, 4));
}

// --- CpuLightCache ------------------------------------------------------------------------------

TV_TEST(light_cache_table_starts_empty) {
    CpuLightCache cache(64);
    TV_CHECK_EQ(cache.entries.size(), 64u);
    bool allZero = true;
    for (const GpuCacheEntry& e : cache.entries)
        allZero = allZero && e.key == 0 && e.n == 0.0f && e.lastSeen == 0;
    TV_CHECK(allZero);
    TV_CHECK(cache.liveList.empty());
    TV_CHECK_EQ(cache.insertFailed, 0u);
}

TV_TEST(light_cache_insert_then_lookup) {
    CpuLightCache cache(64);
    const uint64_t key = tv::cacheKey(ivec3{5, 6, 7}, 2);
    bool created = false;
    const int64_t slot = cache.lookupOrInsert(key, 42, created);
    TV_REQUIRE(slot >= 0);
    TV_CHECK(created);
    TV_CHECK(cache.entries[static_cast<size_t>(slot)].key == key);
    TV_CHECK_EQ(cache.entries[static_cast<size_t>(slot)].lastSeen, 42u);
    TV_REQUIRE(cache.liveList.size() == 1);
    TV_CHECK_EQ(static_cast<int64_t>(cache.liveList[0]), slot);
    TV_CHECK_EQ(cache.lookup(key), slot);
    TV_CHECK_EQ(cache.lookup(tv::cacheKey(ivec3{5, 6, 7}, 3)), int64_t{-1});
    TV_CHECK_EQ(cache.lookup(0), int64_t{-1});
    TV_CHECK_EQ(cache.lookupOrInsert(0, 1, created), int64_t{-1});
    TV_CHECK(!created);
    TV_CHECK_EQ(cache.liveList.size(), 1u);
}

TV_TEST(light_cache_duplicate_returns_same_slot) {
    CpuLightCache cache(64);
    const uint64_t key = tv::cacheKey(ivec3{9, 9, 9}, 5);
    bool created = false;
    const int64_t first = cache.lookupOrInsert(key, 10, created);
    TV_CHECK(created);
    const int64_t second = cache.lookupOrInsert(key, 11, created);
    TV_CHECK_EQ(second, first);
    TV_CHECK(!created);
    TV_CHECK_EQ(cache.liveList.size(), 1u);
    // An existing entry keeps its lastSeen: only a claim sets it.
    TV_CHECK_EQ(cache.entries[static_cast<size_t>(first)].lastSeen, 10u);
}

TV_TEST(light_cache_collisions_probe_forward) {
    CpuLightCache cache(64);
    const uint64_t mask = 63;
    const std::vector<uint64_t> keys = keysWithHome(7, mask, 3);
    TV_REQUIRE(keys.size() == 3);
    bool created = false;
    const int64_t s0 = cache.lookupOrInsert(keys[0], 1, created);
    TV_CHECK_EQ(s0, int64_t{7});
    const int64_t s1 = cache.lookupOrInsert(keys[1], 1, created);
    TV_CHECK(created);
    TV_CHECK_EQ(s1, int64_t{8});
    const int64_t s2 = cache.lookupOrInsert(keys[2], 1, created);
    TV_CHECK_EQ(s2, int64_t{9});
    TV_CHECK_EQ(cache.lookup(keys[1]), s1);
    TV_CHECK_EQ(cache.lookup(keys[2]), s2);
    // Live list in insertion order.
    TV_REQUIRE(cache.liveList.size() == 3);
    TV_CHECK_EQ(static_cast<int64_t>(cache.liveList[0]), s0);
    TV_CHECK_EQ(static_cast<int64_t>(cache.liveList[1]), s1);
    TV_CHECK_EQ(static_cast<int64_t>(cache.liveList[2]), s2);
}

TV_TEST(light_cache_full_probe_window_fails) {
    CpuLightCache cache(64);
    // 33 keys with home slot 0: the first kCacheMaxProbe (32) fill slots 0..31.
    const std::vector<uint64_t> keys = keysWithHome(0, 63, tv::kCacheMaxProbe + 1);
    TV_REQUIRE(keys.size() == tv::kCacheMaxProbe + 1);
    bool created = false;
    for (uint32_t i = 0; i < tv::kCacheMaxProbe; ++i) {
        const int64_t slot = cache.lookupOrInsert(keys[i], 1, created);
        TV_CHECK_EQ(slot, static_cast<int64_t>(i));
    }
    TV_CHECK_EQ(cache.insertFailed, 0u);
    const int64_t overflow = cache.lookupOrInsert(keys[tv::kCacheMaxProbe], 1, created);
    TV_CHECK_EQ(overflow, int64_t{-1});
    TV_CHECK(!created);
    TV_CHECK_EQ(cache.insertFailed, 1u);
    TV_CHECK_EQ(cache.lookup(keys[tv::kCacheMaxProbe]), int64_t{-1});
    TV_CHECK_EQ(cache.liveList.size(), tv::kCacheMaxProbe);
}

// --- commitCacheResult --------------------------------------------------------------------------

// An entry of n = 1000 with mean 5 and var 0. A batch of one sample at 10 (above) or 0 (below)
// disagrees with it; the mean moves by about 4 / 1000 per batch, so the batches keep disagreeing.
GpuCacheEntry steadyEntry() {
    GpuCacheEntry e{};
    e.n = 1000.0f;
    e.mean = vec3(5.0f);
    return e;
}

constexpr float kCommitCap = 2000.0f;

TV_TEST(light_cache_commit_first_batch_sets_mean) {
    GpuCacheEntry e{};
    const bool cut = tv::commitCacheResult(e, result(vec3(0.5f), 4), 64.0f, true);
    TV_CHECK(!cut);
    TV_CHECK_EQ(e.n, 4.0f);
    TV_CHECK_EQ(e.mean.x, 0.5f);
    TV_CHECK(std::fabs(e.var) < 1e-6f); // a uniform batch has no spread
}

TV_TEST(light_cache_commit_constant_input_converges_exactly) {
    // The first batch sets the mean (w = 1), and later batches of the same value leave it
    // unchanged bit for bit, also below the cap.
    GpuCacheEntry e{};
    tv::commitCacheResult(e, result(vec3(0.7f), 4), 64.0f, false);
    TV_CHECK_EQ(e.mean.x, 0.7f);
    TV_CHECK_EQ(e.mean.y, 0.7f);
    TV_CHECK_EQ(e.mean.z, 0.7f);
    for (int i = 0; i < 100; ++i)
        tv::commitCacheResult(e, result(vec3(0.7f), 4), 64.0f, false);
    TV_CHECK_EQ(e.mean.x, 0.7f);
    TV_CHECK_EQ(e.mean.y, 0.7f);
    TV_CHECK_EQ(e.mean.z, 0.7f);
    TV_CHECK_EQ(e.n, 64.0f);
}

TV_TEST(light_cache_commit_weight_is_one_while_four_s_covers_count) {
    // w = min(1, 4 * S / n'): while 4 * S >= n' the batch replaces the mean.
    GpuCacheEntry e{};
    e.n = 8.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    tv::commitCacheResult(e, result(vec3(3.0f), 4), 1000.0f, false); // n' = 12, 16 >= 12
    TV_CHECK_EQ(e.n, 12.0f);
    TV_CHECK_EQ(e.mean.x, 3.0f);
    // var uses the plain weight S / n' = 4 / 12 = 1/3: d = 9 - 6 + 1 = 4, var = 1 + 3 / 3 = 2.
    TV_CHECK(std::fabs(e.var - 2.0f) < 1e-5f);

    GpuCacheEntry f{};
    f.n = 12.0f;
    f.mean = vec3(1.0f);
    f.var = 1.0f;
    tv::commitCacheResult(f, result(vec3(3.0f), 4), 1000.0f, false); // n' = 16, 16 >= 16
    TV_CHECK_EQ(f.n, 16.0f);
    TV_CHECK_EQ(f.mean.x, 3.0f);
}

TV_TEST(light_cache_commit_weight_is_four_s_over_new_count) {
    // n = 20, mean 1, var 1; batch of S = 2 samples with value 3 (lum^2 9): n' = 22.
    // The mean takes the growth weight w = 8 / 22 (4 * S < n'). var takes the plain weight
    // S / n' = 2 / 22: d = 9 - 2 * 1 * 3 + 1 = 4, var = 1 + (4 - 1) / 11 = 14 / 11.
    GpuCacheEntry e{};
    e.n = 20.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    tv::commitCacheResult(e, result(vec3(3.0f), 2), 1000.0f, false);
    TV_CHECK_EQ(e.n, 22.0f);
    TV_CHECK(std::fabs(e.mean.x - (1.0f + 2.0f * 8.0f / 22.0f)) < 1e-5f);
    TV_CHECK(std::fabs(e.var - 14.0f / 11.0f) < 1e-5f);
}

TV_TEST(light_cache_commit_var_new_entry) {
    // Two samples of lum 1 and 3: sum 4, sum of lum^2 10, so m = 2 and m2 = 5. A new entry has
    // n = 0 and mean 0: d = m2 - m^2 = 1 (the batch's own spread), wv = S / n' = 2 / 2 = 1.
    GpuCacheEntry e{};
    GpuCacheResult two;
    two.sum = vec3(4.0f);
    two.sumLum2 = 10.0f;
    two.count = 2;
    TV_CHECK(!tv::commitCacheResult(e, two, 100.0f, true));
    TV_CHECK_EQ(e.n, 2.0f);
    TV_CHECK_EQ(e.mean.x, 2.0f);
    TV_CHECK(std::fabs(e.var - 1.0f) < 1e-5f);
}

TV_TEST(light_cache_commit_var_old_entry) {
    // n = 20, mean 1, var 0.5; one sample of lum 3 (sum 3, lum^2 9): n' = 21. d = m2 - 2 m_old
    // m + m_old^2 = 9 - 6 + 1 = 4. The mean takes the growth weight 4 / 21, var the plain
    // weight 1 / 21: var' = 0.5 + (4 - 0.5) / 21 = 2 / 3. Detection off (n is above 16 here).
    GpuCacheEntry e{};
    e.n = 20.0f;
    e.mean = vec3(1.0f);
    e.var = 0.5f;
    GpuCacheResult one;
    one.sum = vec3(3.0f);
    one.sumLum2 = 9.0f;
    one.count = 1;
    tv::commitCacheResult(e, one, 1000.0f, false);
    TV_CHECK_EQ(e.n, 21.0f);
    TV_CHECK(std::fabs(e.mean.x - (1.0f + 8.0f / 21.0f)) < 1e-5f);
    TV_CHECK(std::fabs(e.var - 2.0f / 3.0f) < 1e-5f);
}

TV_TEST(light_cache_commit_at_cap_is_exponential_average) {
    // At the cap n' = cap, so w = 4 * S / cap = 8 / 16 = 0.5: the error to the batch value
    // halves every batch.
    GpuCacheEntry e{};
    e.n = 16.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    tv::commitCacheResult(e, result(vec3(3.0f), 2), 16.0f, false);
    TV_CHECK_EQ(e.n, 16.0f);
    TV_CHECK(std::fabs(e.mean.x - 2.0f) < 1e-6f);
    tv::commitCacheResult(e, result(vec3(3.0f), 2), 16.0f, false);
    TV_CHECK(std::fabs(e.mean.x - 2.5f) < 1e-6f);
    tv::commitCacheResult(e, result(vec3(3.0f), 2), 16.0f, false);
    TV_CHECK(std::fabs(e.mean.x - 2.75f) < 1e-6f);
}

TV_TEST(light_cache_commit_cap_holds_count) {
    GpuCacheEntry e{};
    for (int i = 0; i < 10; ++i) {
        tv::commitCacheResult(e, result(vec3(1.0f), 4), 16.0f, false);
        TV_CHECK(e.n <= 16.0f);
    }
    TV_CHECK_EQ(e.n, 16.0f);
}

TV_TEST(light_cache_commit_run_state_encodes_direction_and_length) {
    // n = floor(n) + state / 8: 1 and 2 are runs of one and two batches above the mean, 5 and 6
    // runs of one and two below it.
    GpuCacheEntry above = steadyEntry();
    TV_CHECK(!tv::commitCacheResult(above, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(above.n, 1001.125f);
    TV_CHECK(!tv::commitCacheResult(above, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(above.n, 1002.25f);

    GpuCacheEntry below = steadyEntry();
    TV_CHECK(!tv::commitCacheResult(below, result(vec3(0.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(below.n, 1001.625f);
    TV_CHECK(!tv::commitCacheResult(below, result(vec3(0.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(below.n, 1002.75f);
}

TV_TEST(light_cache_commit_three_in_a_row_cut) {
    // Three batches above the mean in a row cut: mean = the third batch, n' = 1, var kept.
    GpuCacheEntry e = steadyEntry();
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    const float varBefore = e.var;
    TV_CHECK(varBefore > 0.0f);
    TV_CHECK(tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1.0f);
    TV_CHECK_EQ(e.mean.x, 10.0f);
    TV_CHECK_EQ(e.var, varBefore);
}

TV_TEST(light_cache_commit_agreeing_batch_resets_run) {
    // Two batches above, then one that agrees with the mean (about 5.04): the run is gone.
    GpuCacheEntry e = steadyEntry();
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(5.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1003.0f);
    // Two more batches above start a run of 2 (state 2), so they do not cut.
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1004.125f);
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1005.25f);
}

TV_TEST(light_cache_commit_alternating_directions_restart_run) {
    // Above, below, above, below: each batch starts a run of one on its side, none cuts.
    GpuCacheEntry e = steadyEntry();
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1001.125f);
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(0.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1002.625f);
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1003.125f);
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(0.0f), 1), kCommitCap, true));
    TV_CHECK_EQ(e.n, 1004.625f);
}

TV_TEST(light_cache_commit_detection_only_from_sixteen) {
    // The same disagreeing batch: at floor(n) = 15 detection is off, so no run starts; at
    // floor(n) = 16 it is on and starts a run of one above the mean.
    GpuCacheEntry e{};
    e.n = 15.0f;
    e.mean = vec3(5.0f);
    TV_CHECK(!tv::commitCacheResult(e, result(vec3(10.0f), 1), 2000.0f, true));
    TV_CHECK_EQ(e.n, 16.0f);
    GpuCacheEntry f{};
    f.n = 16.0f;
    f.mean = vec3(5.0f);
    TV_CHECK(!tv::commitCacheResult(f, result(vec3(10.0f), 1), 2000.0f, true));
    TV_CHECK_EQ(f.n, 17.125f);
}

TV_TEST(light_cache_commit_small_change_keeps_history) {
    GpuCacheEntry e{};
    e.n = 16.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    // Threshold about 0.105 at luminance 1.05; the change is 0.05.
    const bool cut = tv::commitCacheResult(e, result(vec3(1.05f), 4), 1000.0f, true);
    TV_CHECK(!cut);
    TV_CHECK_EQ(e.n, 20.0f);
}

TV_TEST(light_cache_commit_detection_needs_min_samples) {
    GpuCacheEntry e{};
    e.n = 4.0f; // below kCacheDetectMinSamples (16)
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    const bool cut = tv::commitCacheResult(e, result(vec3(10.0f), 4), 1000.0f, true);
    TV_CHECK(!cut);
    TV_CHECK_EQ(e.n, 8.0f);
}

TV_TEST(light_cache_commit_detect_false_never_cuts) {
    GpuCacheEntry e{};
    e.n = 16.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    const bool cut = tv::commitCacheResult(e, result(vec3(10.0f), 4), 1000.0f, false);
    TV_CHECK(!cut);
    TV_CHECK_EQ(e.n, 20.0f);
}

TV_TEST(light_cache_commit_zero_count_skipped) {
    GpuCacheEntry e{};
    e.n = 16.0f;
    e.mean = vec3(1.0f);
    e.var = 1.0f;
    const bool cut = tv::commitCacheResult(e, result(vec3(10.0f), 0), 1000.0f, true);
    TV_CHECK(!cut);
    TV_CHECK_EQ(e.n, 16.0f);
    TV_CHECK_EQ(e.mean.x, 1.0f);
}

// --- cacheDisplayHistory ------------------------------------------------------------------------

TV_TEST(light_cache_display_second_moment_matches_brute_force) {
    // Six samples of the reflected light X. The entry holds their mean and the plain variance of
    // lum(X). lum is linear, so E[lum(Le + X)^2] = (lum(Le) + lum(mean))^2 + var exactly.
    const vec3 samples[6] = {vec3(0.1f, 0.2f, 0.3f), vec3(0.5f, 0.1f, 0.0f),
                             vec3(0.0f, 0.9f, 0.4f), vec3(0.3f, 0.3f, 0.3f),
                             vec3(1.0f, 0.0f, 0.2f), vec3(0.2f, 0.6f, 0.1f)};
    GpuCacheEntry e{};
    vec3 sum(0.0f);
    double lumMean = 0.0;
    for (const vec3& x : samples) {
        sum = sum + x;
        lumMean += static_cast<double>(tv::pt::luminance(x)) / 6.0;
    }
    double var = 0.0;
    for (const vec3& x : samples) {
        const double d = static_cast<double>(tv::pt::luminance(x)) - lumMean;
        var += d * d / 6.0;
    }
    e.mean = sum * (1.0f / 6.0f);
    e.var = static_cast<float>(var);
    e.n = 20.0f;

    const vec3 emission(0.2f, 0.4f, 0.1f);
    const GpuHistory h = tv::cacheDisplayHistory(emission, e, 50.0f);

    // Brute force: second moment of luminance(Le + x) over the samples.
    double brute = 0.0;
    for (const vec3& x : samples) {
        const double lum = static_cast<double>(tv::pt::luminance(emission + x));
        brute += lum * lum;
    }
    brute /= 6.0;
    TV_CHECK(std::fabs(static_cast<double>(h.lum2) - brute) <= 1e-5 * std::fmax(1.0, brute));
    TV_CHECK(std::fabs(h.mean.x - (0.2f + e.mean.x)) < 1e-6f);
    TV_CHECK(std::fabs(h.mean.z - (0.1f + e.mean.z)) < 1e-6f);
    TV_CHECK_EQ(h.n, 20.0f);
}

TV_TEST(light_cache_display_history_count_capped) {
    GpuCacheEntry e{};
    e.n = 20.0f;
    const GpuHistory h = tv::cacheDisplayHistory(vec3(0.0f), e, 10.0f);
    TV_CHECK_EQ(h.n, 10.0f);
}

// --- Checks: analytic reference -----------------------------------------------------------------

TV_TEST(light_cache_reference_analytic_passes) {
    std::vector<VisibilityTexel> texels;
    std::vector<GpuHistory> history;
    for (int i = 0; i < 16; ++i) {
        texels.push_back(hitTexel(1));
        history.push_back(hist(vec3(2.0f), 4.0f, 16.0f));
    }
    for (int i = 0; i < 4; ++i) {
        texels.push_back(missTexel());
        history.push_back(hist(vec3(0.0f), 0.0f, 0.0f));
    }
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(r.passed());
    TV_CHECK_EQ(r.hitPixels, 16u);
    TV_CHECK_EQ(r.showing, 16u);
    TV_CHECK_EQ(r.failedZ, 0u);
}

TV_TEST(light_cache_reference_analytic_fails_when_not_showing) {
    std::vector<VisibilityTexel> texels(4, hitTexel(3));
    std::vector<GpuHistory> history(4, hist(vec3(2.0f), 4.0f, 16.0f));
    history[1].n = 4.0f; // below kCacheShowSamples
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.showing, 3u);
    TV_CHECK(r.failure.find("show the cache") != std::string::npos);
}

TV_TEST(light_cache_reference_analytic_fails_on_z_test) {
    std::vector<VisibilityTexel> texels(4, hitTexel(1));
    std::vector<GpuHistory> history(4, hist(vec3(2.0f), 4.0f, 16.0f));
    history[2].mean = vec3(2.5f, 2.0f, 2.0f); // 0.5 off, far outside the z-test
    history[2].lum2 = tv::pt::luminance(history[2].mean) * tv::pt::luminance(history[2].mean);
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.failedZ, 1u);
    TV_CHECK(r.failure.find("z-test") != std::string::npos);
}

TV_TEST(light_cache_reference_analytic_nan_fails) {
    std::vector<VisibilityTexel> texels(4, hitTexel(1));
    std::vector<GpuHistory> history(4, hist(vec3(2.0f), 4.0f, 16.0f));
    history[0].mean = vec3(kNaNf, 2.0f, 2.0f);
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.failedZ, 1u);

    history[0] = hist(vec3(2.0f), 4.0f, kNaNf); // NaN count: the pixel does not show
    const tv::CacheReferenceResult r2 =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r2.passed());
    TV_CHECK_EQ(r2.showing, 3u);
}

// --- Checks: image reference --------------------------------------------------------------------

TV_TEST(light_cache_reference_half_flag_counts_as_shown) {
    // n = 16.5 carries the 0.5 flag: it shows the cache (floor(n) = 16); n = 15.5 does not.
    std::vector<VisibilityTexel> texels(4, hitTexel(1));
    std::vector<GpuHistory> history(4, hist(vec3(2.0f), 4.0f, 16.5f));
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(r.passed());
    TV_CHECK_EQ(r.showing, 4u);
    history[0].n = 15.5f;
    const tv::CacheReferenceResult r2 =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r2.passed());
    TV_CHECK_EQ(r2.showing, 3u);
}

TV_TEST(light_cache_reference_analytic_bias_bound_is_per_pixel) {
    // Every pixel 0.1 (5%) high. Variance 1 makes the z-test pass (sigma about 1.9 at n = 16),
    // but the per-pixel 2% bias bound fails, and so does the image mean.
    std::vector<VisibilityTexel> texels(4, hitTexel(1));
    std::vector<GpuHistory> history(4, hist(vec3(2.1f), 4.41f + 1.0f, 16.0f));
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.failedZ, 0u);
    TV_CHECK(r.failure.find("bias bound") != std::string::npos);
    TV_CHECK(r.failure.find("image mean") != std::string::npos);
}

TV_TEST(light_cache_reference_analytic_image_mean_within_half_percent) {
    // 1.5% high everywhere: each pixel passes the 2% bias bound and the z-test, but the image
    // mean is 1.5% off (limit 0.5%).
    std::vector<VisibilityTexel> texels(16, hitTexel(1));
    std::vector<GpuHistory> history(16, hist(vec3(2.03f), 2.03f * 2.03f + 1.0f, 16.0f));
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.failedZ, 0u);
    TV_CHECK(std::fabs(r.bias[0] - 0.015) < 1e-4);
    TV_CHECK(r.failure.find("image mean") != std::string::npos);
    TV_CHECK(r.failure.find("bias bound") == std::string::npos);
}

TV_TEST(light_cache_reference_analytic_z_failures_at_most_a_tenth_percent) {
    // 1000 pixels of exactly 2 (no variance). Pixel 5 is 0.01 high: its z-test fails (sigma 0),
    // its bias (0.5%) is within the bound. One failure in 1000 (0.1%) passes; two fail.
    std::vector<VisibilityTexel> texels(1000, hitTexel(1));
    std::vector<GpuHistory> history(1000, hist(vec3(2.0f), 4.0f, 16.0f));
    history[5] = hist(vec3(2.01f), 2.01f * 2.01f, 16.0f);
    const tv::CacheReferenceResult one =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK_EQ(one.failedZ, 1u);
    TV_CHECK(one.passed());
    history[6] = history[5];
    const tv::CacheReferenceResult two =
        tv::checkCacheReference(sideOf(texels.size()), texels, history, nullptr, vec3(2.0f));
    TV_CHECK_EQ(two.failedZ, 2u);
    TV_CHECK(!two.passed());
    TV_CHECK(two.failure.find("z-test") != std::string::npos);
}

// 16 x 16 hit pixels, flat grey 0.5 history and reference.
struct FlatScene {
    std::vector<VisibilityTexel> texels;
    std::vector<GpuHistory> history;
    std::vector<vec3> reference;
    FlatScene() {
        for (uint32_t i = 0; i < kSide * kSide; ++i) {
            texels.push_back(hitTexel(1));
            history.push_back(hist(vec3(0.5f), 0.25f, 16.0f));
            reference.push_back(vec3(0.5f));
        }
    }
};

TV_TEST(light_cache_reference_image_passes) {
    const FlatScene s;
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(r.passed());
    TV_CHECK_EQ(r.hitPixels, 256u);
    TV_CHECK(std::fabs(r.bias[0]) < 1e-6);
    TV_CHECK(std::fabs(r.tileRmse) < 1e-6);
}

TV_TEST(light_cache_reference_image_fails_on_bias) {
    FlatScene s;
    for (GpuHistory& h : s.history)
        h.mean = vec3(0.6f);
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(!r.passed());
    TV_CHECK(std::fabs(r.bias[0] - 0.2) < 1e-4);
    TV_CHECK(r.failure.find("bias") != std::string::npos);
}

TV_TEST(light_cache_reference_image_fails_on_showing) {
    FlatScene s;
    for (size_t i = 0; i < 100; ++i) // 100 of 256 = 39% not showing
        s.history[i].n = 4.0f;
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.showing, 156u);
    TV_CHECK(r.failure.find("show the cache") != std::string::npos);
}

TV_TEST(light_cache_reference_image_fails_on_tile_rmse) {
    // Tiles alternate 0.55 and 0.45: the mean bias is zero, but each 8x8 tile is 10% off.
    FlatScene s;
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            const bool even = ((x / 8) + (y / 8)) % 2 == 0;
            s.history[y * kSide + x].mean = vec3(even ? 0.55f : 0.45f);
        }
    }
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(!r.passed());
    TV_CHECK(r.tileRmse > 0.05);
    TV_CHECK(r.failure.find("tile RMSE") != std::string::npos);
    TV_CHECK(r.failure.find("bias") == std::string::npos);
}

// Tile size of the image comparison: a 2x2 checker of 0.55 / 0.45 has zero mean bias and 10%
// error per 2x2 tile, and averages out in 8x8 tiles.
TV_TEST(light_cache_reference_image_tile_size_two_and_four) {
    for (uint32_t block : {2u, 4u}) {
        FlatScene s;
        for (uint32_t y = 0; y < kSide; ++y) {
            for (uint32_t x = 0; x < kSide; ++x) {
                const bool even = ((x / block) + (y / block)) % 2 == 0;
                s.history[y * kSide + x].mean = vec3(even ? 0.55f : 0.45f);
            }
        }
        const tv::CacheReferenceResult fine = tv::checkCacheReference(
            sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f), block);
        TV_CHECK(!fine.passed());
        TV_CHECK(fine.tileRmse > 0.05);
        TV_CHECK(fine.failure.find("tile RMSE") != std::string::npos);
        const tv::CacheReferenceResult coarse =
            tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
        TV_CHECK(coarse.passed());
        TV_CHECK(std::fabs(coarse.tileRmse) < 1e-6);
    }
}

// A tile counts when at least half its pixels are hits: tiles of 32 hits are compared, tiles of
// 31 are skipped. The bias is zero in both cases (+0.2 and -0.2 tiles).
TV_TEST(light_cache_reference_tile_counts_from_half_its_pixels) {
    for (int extraMisses = 0; extraMisses <= 1; ++extraMisses) {
        FlatScene s;
        for (uint32_t y = 4; y < 8; ++y) {
            for (uint32_t x = 0; x < kSide; ++x)
                s.texels[y * kSide + x] = missTexel();
        }
        for (uint32_t y = 0; y < 4; ++y) {
            for (uint32_t x = 0; x < 8; ++x)
                s.history[y * kSide + x].mean = vec3(0.7f);
            for (uint32_t x = 8; x < kSide; ++x)
                s.history[y * kSide + x].mean = vec3(0.3f);
        }
        if (extraMisses != 0) {
            s.texels[3 * kSide + 7] = missTexel();
            s.texels[3 * kSide + 15] = missTexel();
        }
        const tv::CacheReferenceResult r =
            tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
        if (extraMisses == 0) {
            TV_CHECK(!r.passed());
            TV_CHECK(r.tileRmse > 0.05);
            TV_CHECK(r.failure.find("bias") == std::string::npos);
        } else {
            TV_CHECK(r.passed());
        }
    }
}

TV_TEST(light_cache_reference_image_nan_fails) {
    FlatScene s;
    s.history[37].mean = vec3(kNaNf, 0.5f, 0.5f);
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(!r.passed());
}

TV_TEST(light_cache_reference_size_mismatch_fails) {
    FlatScene s;
    s.reference.pop_back();
    const tv::CacheReferenceResult r =
        tv::checkCacheReference(sideOf(s.texels.size()), s.texels, s.history, &s.reference, vec3(0.0f));
    TV_CHECK(!r.passed());
    TV_CHECK(r.failure.find("size mismatch") != std::string::npos);
}

// --- Checks: revisit ----------------------------------------------------------------------------

TV_TEST(light_cache_revisit_passes_on_same_image) {
    const FlatScene s;
    const tv::CacheRevisitResult r = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, s.history);
    TV_CHECK(r.passed());
    TV_CHECK_EQ(r.showing, 256u);
    TV_CHECK(std::fabs(r.tileRmse) < 1e-6);
}

TV_TEST(light_cache_revisit_fails_when_not_showing) {
    FlatScene s;
    std::vector<GpuHistory> after = s.history;
    for (size_t i = 0; i < 80; ++i) // 80 of 256 = 31% not showing
        after[i].n = 0.0f;
    const tv::CacheRevisitResult r = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.showing, 176u);
}

TV_TEST(light_cache_revisit_fails_on_tile_rmse) {
    FlatScene s;
    std::vector<GpuHistory> after = s.history;
    for (uint32_t y = 0; y < kSide; ++y) {
        for (uint32_t x = 0; x < kSide; ++x) {
            const bool even = ((x / 8) + (y / 8)) % 2 == 0;
            after[y * kSide + x].mean = vec3(even ? 0.55f : 0.45f);
        }
    }
    const tv::CacheRevisitResult r = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(!r.passed());
    TV_CHECK(r.tileRmse > 0.05);
}

// The revisit counts cache-backed pixels from kCacheSeedSamples on (a gather pixel seeded from its
// entry), not only from kCacheShowSamples.
TV_TEST(light_cache_revisit_counts_seeded_pixels) {
    const FlatScene s;
    std::vector<GpuHistory> after = s.history;
    for (GpuHistory& h : after)
        h.n = tv::kCacheSeedSamples;
    const tv::CacheRevisitResult seeded = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(seeded.passed());
    TV_CHECK_EQ(seeded.showing, 256u);

    for (GpuHistory& h : after)
        h.n = tv::kCacheShowSamples - 1.0f; // seeded, but below the show threshold
    const tv::CacheRevisitResult below = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(below.passed());
    TV_CHECK_EQ(below.showing, 256u);

    for (GpuHistory& h : after)
        h.n = tv::kCacheSeedSamples - 1.0f; // not cache-backed
    const tv::CacheRevisitResult unseeded = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(!unseeded.passed());
    TV_CHECK_EQ(unseeded.showing, 0u);
}

TV_TEST(light_cache_revisit_nan_fails) {
    const FlatScene s;
    std::vector<GpuHistory> after = s.history;
    after[100].mean = vec3(kNaNf);
    const tv::CacheRevisitResult r = tv::checkCacheRevisit(sideOf(s.texels.size()), s.texels, s.history, after);
    TV_CHECK(!r.passed());
}

// --- Checks: shadow -----------------------------------------------------------------------------

// 256 floor pixels: 128 nowLit, 64 nowShadowed, 32 lit, 32 shadowed (counts configurable).
struct ShadowScene {
    std::vector<GpuHistory> history;
    std::vector<vec3> reference;
    std::vector<uint8_t> floor;
    std::vector<uint8_t> before;
    std::vector<uint8_t> after;
    ShadowScene(size_t nowLit, size_t nowShadowed) {
        const size_t litSteady = 32;
        const size_t shadowSteady = 32;
        auto add = [&](size_t count, uint8_t b, uint8_t a) {
            for (size_t k = 0; k < count; ++k) {
                history.push_back(hist(vec3(0.5f), 0.25f, 16.0f));
                reference.push_back(vec3(0.5f));
                floor.push_back(1);
                before.push_back(b);
                after.push_back(a);
            }
        };
        add(nowLit, 1, 0);
        add(nowShadowed, 0, 1);
        add(litSteady, 0, 0);
        add(shadowSteady, 1, 1);
    }
};

TV_TEST(light_cache_shadow_passes) {
    const ShadowScene s(128, 64);
    const tv::CacheShadowResult r =
        tv::checkCacheShadow(s.history, s.reference, s.floor, s.before, s.after);
    TV_CHECK(r.passed());
    TV_CHECK_EQ(r.regionPixels[0], 128u);
    TV_CHECK_EQ(r.regionPixels[1], 64u);
    TV_CHECK_EQ(r.regionPixels[2], 32u);
    TV_CHECK_EQ(r.regionPixels[3], 32u);
}

TV_TEST(light_cache_shadow_fails_on_region_error) {
    ShadowScene s(128, 64);
    for (size_t i = 0; i < 128; ++i) // nowLit shows 0.8 where the reference is 0.5
        s.history[i].mean = vec3(0.8f);
    const tv::CacheShadowResult r =
        tv::checkCacheShadow(s.history, s.reference, s.floor, s.before, s.after);
    TV_CHECK(!r.passed());
    TV_CHECK(std::fabs(r.relError[0] - 0.6) < 1e-4);
    TV_CHECK(r.failure.find("nowLit") != std::string::npos);
}

TV_TEST(light_cache_shadow_fails_on_too_few_pixels) {
    const ShadowScene s(128, 10); // only 10 nowShadowed pixels: needs 64
    const tv::CacheShadowResult r =
        tv::checkCacheShadow(s.history, s.reference, s.floor, s.before, s.after);
    TV_CHECK(!r.passed());
    TV_CHECK(r.failure.find("became shadowed") != std::string::npos);
}

TV_TEST(light_cache_shadow_nan_fails_and_non_floor_ignored) {
    ShadowScene s(128, 64);
    // A NaN on a non-floor pixel is ignored.
    s.floor[0] = 0;
    s.history[0].mean = vec3(kNaNf);
    const tv::CacheShadowResult ok =
        tv::checkCacheShadow(s.history, s.reference, s.floor, s.before, s.after);
    TV_CHECK(ok.passed());
    // A NaN on a floor pixel of the nowShadowed region (64 pixels, so it is checked) fails.
    // Regions with fewer than 64 pixels are not compared, so the 32-pixel shadowed region
    // would not catch it.
    s.history[130].mean = vec3(kNaNf);
    const tv::CacheShadowResult bad =
        tv::checkCacheShadow(s.history, s.reference, s.floor, s.before, s.after);
    TV_CHECK(!bad.passed());
}

// --- relativeRmse -------------------------------------------------------------------------------

TV_TEST(light_cache_relative_noise_identical_is_zero) {
    std::vector<VisibilityTexel> texels(4, hitTexel(2));
    std::vector<vec3> image(4, vec3(0.3f, 0.5f, 0.7f));
    TV_CHECK_EQ(tv::relativeNoise(texels, image, image), 0.0);
    // Miss texels are ignored, whatever their values.
    texels.push_back(missTexel());
    image.push_back(vec3(1.0f));
    std::vector<vec3> other = image;
    other.back() = vec3(9.0f);
    TV_CHECK_EQ(tv::relativeNoise(texels, image, other), 0.0);
}

TV_TEST(light_cache_relative_noise_known_difference) {
    // a = 0.5 grey, b = 0.7 grey: mean (a - b)^2 / 2 = 0.02, sqrt = sqrt(0.02); the average is
    // 0.6 grey with luminance 0.6, so the value is sqrt(0.02) / 0.6 = 0.2357.
    std::vector<VisibilityTexel> texels(4, hitTexel(1));
    const std::vector<vec3> a(4, vec3(0.5f));
    const std::vector<vec3> b(4, vec3(0.7f));
    TV_CHECK(std::fabs(tv::relativeNoise(texels, a, b) - std::sqrt(0.02) / 0.6) < 1e-5);
    TV_CHECK(std::fabs(tv::relativeNoise(texels, b, a) - tv::relativeNoise(texels, a, b)) < 1e-12);
}

TV_TEST(light_cache_relative_noise_size_nan_and_empty) {
    std::vector<VisibilityTexel> texels(2, hitTexel(1));
    const std::vector<vec3> a(2, vec3(0.5f));
    std::vector<vec3> b(2, vec3(0.5f));
    b[1].y = kNaNf;
    TV_CHECK(std::isnan(tv::relativeNoise(texels, a, b)));
    const std::vector<vec3> shortB(1, vec3(0.5f));
    TV_CHECK(std::isnan(tv::relativeNoise(texels, a, shortB)));
    const std::vector<VisibilityTexel> misses(2, missTexel());
    TV_CHECK(std::isnan(tv::relativeNoise(misses, a, a)));
}

TV_TEST(light_cache_relative_rmse_identical_is_zero) {
    std::vector<VisibilityTexel> texels(4, hitTexel(2));
    std::vector<vec3> image(4, vec3(0.3f, 0.5f, 0.7f));
    TV_CHECK_EQ(tv::relativeRmse(texels, image, image), 0.0);
}

TV_TEST(light_cache_relative_rmse_value) {
    // Every channel off by 0.1 on grey 0.5: rmse 0.1, luminance 0.5, relative 0.2.
    std::vector<VisibilityTexel> texels(4, hitTexel(4));
    std::vector<vec3> reference(4, vec3(0.5f));
    std::vector<vec3> image(4, vec3(0.6f));
    const double rmse = tv::relativeRmse(texels, image, reference);
    TV_CHECK(std::fabs(rmse - 0.2) < 1e-6);
    // Miss texels are ignored, whatever their values.
    texels.push_back(missTexel());
    image.push_back(vec3(100.0f));
    reference.push_back(vec3(0.0f));
    TV_CHECK(std::fabs(tv::relativeRmse(texels, image, reference) - 0.2) < 1e-6);
}

TV_TEST(light_cache_relative_rmse_nan_and_empty) {
    std::vector<VisibilityTexel> texels(2, hitTexel(1));
    std::vector<vec3> reference(2, vec3(0.5f));
    std::vector<vec3> image(2, vec3(0.5f));
    image[1].y = kNaNf;
    TV_CHECK(std::isnan(tv::relativeRmse(texels, image, reference)));
    std::vector<VisibilityTexel> misses(2, missTexel());
    TV_CHECK(std::isnan(tv::relativeRmse(misses, reference, reference)));
}

} // namespace
