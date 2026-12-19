// M13: materials tests (src/content/materials.cpp): sRGB transfer, median cut, nearest colour,
// MaterialTable interning.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <tuple>
#include <vector>

#include "content/materials.hpp"
#include "test.hpp"

namespace {

namespace tc = tv::content;
using tc::Rgb8;
using tv::GpuMaterial;
using tv::vec3;

bool near(float a, float b, float eps = 1e-6f) { return std::fabs(a - b) <= eps; }

GpuMaterial makeMaterial(vec3 albedo, vec3 emission = vec3(0.0f)) {
    GpuMaterial m{};
    m.albedo = albedo;
    m.emission = emission;
    m.roughness = 1.0f;
    m.metallic = 0.0f;
    return m;
}

// ---------------------------------------------------------------- sRGB

TV_TEST(materials_srgb_round_trip_all_256_values) {
    for (int v = 0; v < 256; ++v) {
        const float lin = tc::srgbToLinear(static_cast<uint8_t>(v));
        TV_CHECK(lin >= 0.0f && lin <= 1.0f);
        TV_CHECK_EQ(+tc::linearToSrgb8(lin), v);
    }
}

TV_TEST(materials_srgb_to_linear_known_values) {
    TV_CHECK(tc::srgbToLinear(0) == 0.0f);
    TV_CHECK(near(tc::srgbToLinear(255), 1.0f));
    TV_CHECK(near(tc::srgbToLinear(128), 0.2158605f, 1e-6f));   // ((128/255 + .055)/1.055)^2.4
    TV_CHECK(near(tc::srgbToLinear(10), 10.0f / 255.0f / 12.92f, 1e-7f)); // linear toe (<= 0.04045)
    for (int v = 1; v < 256; ++v)
        TV_CHECK(tc::srgbToLinear(static_cast<uint8_t>(v)) > tc::srgbToLinear(static_cast<uint8_t>(v - 1)));
}

TV_TEST(materials_linear_to_srgb_clamps_and_handles_nan) {
    TV_CHECK_EQ(+tc::linearToSrgb8(-1.0f), 0);
    TV_CHECK_EQ(+tc::linearToSrgb8(0.0f), 0);
    TV_CHECK_EQ(+tc::linearToSrgb8(1.0f), 255);
    TV_CHECK_EQ(+tc::linearToSrgb8(7.0f), 255);
    TV_CHECK_EQ(+tc::linearToSrgb8(std::numeric_limits<float>::quiet_NaN()), 0);
    TV_CHECK_EQ(+tc::linearToSrgb8(0.001f), 3);   // linear toe: 255 * 12.92 * 0.001 = 3.79 -> 3
}

// ---------------------------------------------------------------- medianCut

TV_TEST(materials_median_cut_empty_and_single_colour) {
    TV_CHECK(tc::medianCut({}, 4).empty());
    const std::vector<Rgb8> one{{7, 8, 9}};
    const auto r = tc::medianCut(one, 3);
    TV_REQUIRE(r.size() == 1);
    TV_CHECK(r[0] == (Rgb8{7, 8, 9}));
}

TV_TEST(materials_median_cut_max_colours_one_is_the_mean) {
    // Mean per channel, rounded half up: (0 + 255 + 255) / 3 = 170.
    const std::vector<Rgb8> a{{0, 0, 0}, {255, 255, 255}, {255, 255, 255}};
    auto r = tc::medianCut(a, 1);
    TV_REQUIRE(r.size() == 1);
    TV_CHECK(r[0] == (Rgb8{170, 170, 170}));
    // Blue 1, 1, 0: mean 2/3 -> 1. Blue 2, 0, 2: mean 4/3 -> 1. Red 0 and 255: mean 127.5 -> 128.
    const std::vector<Rgb8> b{{0, 0, 1}, {0, 0, 1}, {0, 0, 0}};
    r = tc::medianCut(b, 1);
    TV_REQUIRE(r.size() == 1);
    TV_CHECK(r[0] == (Rgb8{0, 0, 1}));
    const std::vector<Rgb8> c{{0, 0, 2}, {0, 0, 0}, {0, 0, 2}};
    r = tc::medianCut(c, 1);
    TV_REQUIRE(r.size() == 1);
    TV_CHECK(r[0] == (Rgb8{0, 0, 1}));
    const std::vector<Rgb8> d{{0, 0, 0}, {255, 0, 0}};
    r = tc::medianCut(d, 1);
    TV_REQUIRE(r.size() == 1);
    TV_CHECK(r[0] == (Rgb8{128, 0, 0}));
}

TV_TEST(materials_median_cut_duplicates_count_as_weight_and_dedup_output) {
    // Five copies of (10,10,10) and one (200,0,0): split along red at the run boundary; the
    // five-colour box has one distinct colour and cannot split further.
    std::vector<Rgb8> in(5, Rgb8{10, 10, 10});
    in.push_back({200, 0, 0});
    const auto r = tc::medianCut(in, 4);
    TV_REQUIRE(r.size() == 2);
    TV_CHECK(r[0] == (Rgb8{10, 10, 10}));
    TV_CHECK(r[1] == (Rgb8{200, 0, 0}));
    // All copies of one colour: one output colour regardless of maxColours.
    const std::vector<Rgb8> same(9, Rgb8{1, 2, 3});
    const auto s = tc::medianCut(same, 8);
    TV_REQUIRE(s.size() == 1);
    TV_CHECK(s[0] == (Rgb8{1, 2, 3}));
}

TV_TEST(materials_median_cut_run_boundary_cut) {
    // Four of A (red 10), two of B (red 200): n = 6, cut at 3 falls inside the A run, so it
    // moves to the run boundary at 4 (the only one on that side).
    const Rgb8 A{10, 0, 0}, B{200, 0, 0};
    const std::vector<Rgb8> in{A, A, A, A, B, B};
    const auto r = tc::medianCut(in, 2);
    TV_REQUIRE(r.size() == 2);
    TV_CHECK(r[0] == A);
    TV_CHECK(r[1] == B);
}

TV_TEST(materials_median_cut_run_boundary_tie_prefers_lower) {
    // Red values 0,0,1,1,2,2: the cut at 3 is inside the run of 1s; boundaries at 2 and 4 are
    // equally near, so the lower one (2) wins: lower box {0,0} (mean 0), upper {1,1,2,2}
    // (mean 1.5 -> 2). With the upper boundary the output would be (1,0,0), (2,0,0).
    std::vector<Rgb8> in{{0, 0, 0}, {0, 0, 0}, {1, 0, 0}, {1, 0, 0}, {2, 0, 0}, {2, 0, 0}};
    const auto r = tc::medianCut(in, 2);
    TV_REQUIRE(r.size() == 2);
    TV_CHECK(r[0] == (Rgb8{0, 0, 0}));
    TV_CHECK(r[1] == (Rgb8{2, 0, 0}));
}

TV_TEST(materials_median_cut_output_sorted_unique_and_bounded) {
    std::vector<Rgb8> in;
    uint32_t seed = 12345;
    for (int i = 0; i < 300; ++i) {
        seed = seed * 1664525u + 1013904223u;
        in.push_back({uint8_t(seed >> 24), uint8_t(seed >> 16), uint8_t(seed >> 8)});
    }
    for (uint32_t maxColours : {1u, 2u, 7u, 16u, 255u}) {
        const auto r = tc::medianCut(in, maxColours);
        TV_CHECK(!r.empty());
        TV_CHECK(r.size() <= maxColours);
        for (size_t i = 1; i < r.size(); ++i) {
            const Rgb8 p = r[i - 1], q = r[i];
            const bool lessThan = p.r < q.r || (p.r == q.r && (p.g < q.g || (p.g == q.g && p.b < q.b)));
            TV_CHECK(lessThan); // sorted and no duplicates
        }
    }
}

TV_TEST(materials_median_cut_deterministic_and_order_independent) {
    std::vector<Rgb8> in;
    for (int i = 0; i < 64; ++i)
        in.push_back({uint8_t(i * 37), uint8_t(i * 91), uint8_t(i * 13)});
    const auto a = tc::medianCut(in, 8);
    const auto b = tc::medianCut(in, 8);
    TV_CHECK(a == b);
    std::vector<Rgb8> shuffled(in.rbegin(), in.rend());
    TV_CHECK(tc::medianCut(shuffled, 8) == a);
}

TV_TEST(materials_median_cut_exact_when_enough_colours) {
    // Ten distinct colours and a budget of 64: every box ends with one colour, so the output
    // is the input itself.
    std::vector<Rgb8> in;
    for (int i = 0; i < 10; ++i) in.push_back({uint8_t(i * 25), uint8_t(255 - i * 20), uint8_t(i)});
    in.push_back(in[3]); // a duplicate, too
    auto expect = in;
    std::sort(expect.begin(), expect.end(), [](Rgb8 a, Rgb8 b) {
        return a.r != b.r ? a.r < b.r : (a.g != b.g ? a.g < b.g : a.b < b.b);
    });
    expect.erase(std::unique(expect.begin(), expect.end()), expect.end());
    TV_CHECK(tc::medianCut(in, 64) == expect);
}

// ---------------------------------------------------------------- nearestColour

TV_TEST(materials_nearest_colour_ties_pick_lowest_index) {
    const std::vector<Rgb8> pal{{0, 0, 0}, {10, 0, 0}, {10, 0, 0}};
    TV_CHECK_EQ(tc::nearestColour(pal, Rgb8{10, 0, 0}), 1u); // exact match, first of the pair
    TV_CHECK_EQ(tc::nearestColour(pal, Rgb8{6, 0, 0}), 1u);
    const std::vector<Rgb8> pal2{{0, 0, 0}, {10, 0, 0}};
    TV_CHECK_EQ(tc::nearestColour(pal2, Rgb8{5, 0, 0}), 0u); // 25 vs 25: lower index
    TV_CHECK_EQ(tc::nearestColour(pal2, Rgb8{6, 0, 0}), 1u);
    TV_CHECK_EQ(tc::nearestColour(pal2, Rgb8{255, 255, 255}), 1u);
    const std::vector<Rgb8> one{{9, 9, 9}};
    TV_CHECK_EQ(tc::nearestColour(one, Rgb8{0, 0, 0}), 0u);
}

// ---------------------------------------------------------------- MaterialTable

TV_TEST(materials_table_set_and_intern_dedup_by_bits) {
    tc::MaterialTable t(tc::kFirstImportedMaterial);
    TV_CHECK_EQ(t.reserved(), tc::kFirstImportedMaterial);
    TV_CHECK_EQ(t.size(), tc::kFirstImportedMaterial);
    GpuMaterial builtin = makeMaterial(vec3(0.5f, 0.25f, 0.125f));
    t.set(3, builtin);
    TV_CHECK(t.entries()[3].albedo == builtin.albedo);

    const GpuMaterial m = makeMaterial(vec3(0.1f, 0.2f, 0.3f));
    const uint16_t a = t.intern(m);
    TV_CHECK_EQ(a, uint16_t(tc::kFirstImportedMaterial));
    TV_CHECK_EQ(t.intern(m), a);                 // same bits: same id
    TV_CHECK_EQ(t.size(), tc::kFirstImportedMaterial + 1);
    // The built-in entry 3 is not searched: an equal import gets an imported id.
    TV_CHECK(t.intern(builtin) != 3);
    TV_CHECK(t.intern(builtin) >= tc::kFirstImportedMaterial);

    // Bitwise, not numeric: -0.0 differs from +0.0.
    const uint16_t pos = t.intern(makeMaterial(vec3(0.0f, 0.0f, 0.0f)));
    const uint16_t neg = t.intern(makeMaterial(vec3(-0.0f, 0.0f, 0.0f)));
    TV_CHECK(pos != neg);

    // MaterialInfo is part of the key.
    tc::MaterialInfo glass;
    glass.transmission = 1.0f;
    glass.ior = 1.5f;
    const uint16_t g1 = t.intern(m, glass);
    tc::MaterialInfo glass2 = glass;
    glass2.ior = 1.5000001f;
    const uint16_t g2 = t.intern(m, glass2);
    TV_CHECK(g1 != a);
    TV_CHECK(g2 != g1);
    TV_CHECK_EQ(t.intern(m, glass), g1);
    TV_CHECK(near(t.info(g1).ior, 1.5f));
    TV_CHECK(near(t.info(g1).transmission, 1.0f));
    TV_CHECK_EQ(t.fullHits(), uint64_t(0));
}

TV_TEST(materials_table_full_returns_nearest_and_counts_full_hits) {
    tc::MaterialTable t(tc::kFirstImportedMaterial);
    const uint32_t capacity = tv::kMaxMaterials - tc::kFirstImportedMaterial;
    for (uint32_t i = 0; i < capacity; ++i) {
        const uint16_t id = t.intern(makeMaterial(vec3(float(i), 0.0f, 0.0f)));
        TV_CHECK_EQ(id, uint16_t(tc::kFirstImportedMaterial + i));
    }
    TV_CHECK_EQ(t.size(), tv::kMaxMaterials);
    TV_CHECK_EQ(t.fullHits(), uint64_t(0));
    // Exact hits still resolve without counting as full hits.
    TV_CHECK_EQ(t.intern(makeMaterial(vec3(1000.0f, 0.0f, 0.0f))), uint16_t(tc::kFirstImportedMaterial + 1000));
    TV_CHECK_EQ(t.fullHits(), uint64_t(0));
    // A new colour is mapped to the closest interned one: albedo x 1000.25 -> 1000.
    TV_CHECK_EQ(t.intern(makeMaterial(vec3(1000.25f, 0.0f, 0.0f))), uint16_t(tc::kFirstImportedMaterial + 1000));
    TV_CHECK_EQ(t.fullHits(), uint64_t(1));
    TV_CHECK_EQ(t.size(), tv::kMaxMaterials);
    // Ties go to the lowest id: 1000.5 is 0.5 from 1000 and 1001.
    TV_CHECK_EQ(t.intern(makeMaterial(vec3(1000.5f, 0.0f, 0.0f))), uint16_t(tc::kFirstImportedMaterial + 1000));
    TV_CHECK_EQ(t.fullHits(), uint64_t(2));
}

TV_TEST(materials_table_fully_reserved_returns_one) {
    tc::MaterialTable t(tv::kMaxMaterials);
    TV_CHECK_EQ(t.intern(makeMaterial(vec3(0.3f))), uint16_t(1));
    TV_CHECK_EQ(t.fullHits(), uint64_t(1));
}

// ---------------------------------------------------------------- median cut vs reference

// The header's median cut, literally, on the full colour list (duplicates kept as entries), with
// exact integer arithmetic for the box choice. N * SSE over the box's colours is exact as
// N * sum |x|^2 - |sum x|^2; two candidate boxes compare by cross-multiplying their scaled SSEs.
// `tie` is set when two eligible boxes hold exactly the largest SSE (the header's choice then
// depends on float rounding, so the case is skipped by the caller).
struct Reference {
    bool tie = false;
    std::vector<Rgb8> out;
};

int64_t scaledSse(const std::vector<Rgb8>& c) {
    const int64_t n = static_cast<int64_t>(c.size());
    int64_t sq = 0;
    int64_t sum[3] = {0, 0, 0};
    for (const Rgb8& x : c) {
        const int64_t v[3] = {x.r, x.g, x.b};
        for (int k = 0; k < 3; ++k) {
            sq += v[k] * v[k];
            sum[k] += v[k];
        }
    }
    return n * sq - (sum[0] * sum[0] + sum[1] * sum[1] + sum[2] * sum[2]);
}

size_t distinctCount(const std::vector<Rgb8>& c) {
    std::vector<uint32_t> keys;
    for (const Rgb8& x : c) keys.push_back((uint32_t(x.r) << 16) | (uint32_t(x.g) << 8) | x.b);
    std::sort(keys.begin(), keys.end());
    return static_cast<size_t>(std::unique(keys.begin(), keys.end()) - keys.begin());
}

Reference referenceMedianCut(const std::vector<Rgb8>& colours, uint32_t maxColours) {
    Reference ref;
    if (colours.empty()) return ref;
    std::vector<std::vector<Rgb8>> boxes{colours};
    while (boxes.size() < maxColours) {
        int64_t bestS = 0;
        int64_t bestN = 1;
        int pick = -1;
        bool tie = false;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (distinctCount(boxes[i]) < 2) continue;
            const int64_t s = scaledSse(boxes[i]);
            const int64_t n = static_cast<int64_t>(boxes[i].size());
            if (pick < 0 || s * bestN > bestS * n) {
                pick = static_cast<int>(i);
                bestS = s;
                bestN = n;
                tie = false;
            } else if (s * bestN == bestS * n) {
                tie = true;
            }
        }
        if (pick < 0) break;
        if (tie) {
            ref.tie = true;
            return ref;
        }
        std::vector<Rgb8>& box = boxes[static_cast<size_t>(pick)];
        int axis = 0, bestRange = -1;
        for (int k = 0; k < 3; ++k) {
            int lo = 255, hi = 0;
            for (const Rgb8& x : box) {
                const int v = k == 0 ? x.r : (k == 1 ? x.g : x.b);
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            if (hi - lo > bestRange) {
                bestRange = hi - lo;
                axis = k;
            }
        }
        auto key = [axis](const Rgb8& x) {
            const int v = axis == 0 ? x.r : (axis == 1 ? x.g : x.b);
            return std::make_tuple(v, x.r, x.g, x.b);
        };
        std::sort(box.begin(), box.end(), [&](const Rgb8& a, const Rgb8& b) { return key(a) < key(b); });
        const size_t n = box.size();
        size_t cut = std::max<size_t>(1, n / 2);
        if (box[cut - 1] == box[cut]) {
            // Inside a run of equal colours: the nearest run boundary, the lower one on ties.
            size_t s = cut;
            while (s > 0 && box[s - 1] == box[cut]) --s;
            size_t e = cut;
            while (e < n && box[e] == box[cut]) ++e;
            const bool canDown = s >= 1, canUp = e < n;
            if (canDown && canUp) cut = (cut - s <= e - cut) ? s : e;
            else if (canDown) cut = s;
            else cut = e;
        }
        std::vector<Rgb8> upper(box.begin() + static_cast<std::ptrdiff_t>(cut), box.end());
        box.resize(cut);
        boxes.push_back(std::move(upper));
    }
    for (const auto& b : boxes) {
        int64_t sum[3] = {0, 0, 0};
        for (const Rgb8& x : b) {
            sum[0] += x.r;
            sum[1] += x.g;
            sum[2] += x.b;
        }
        const int64_t n = static_cast<int64_t>(b.size());
        // round half up of sum / n, exactly: floor((2 sum + n) / (2 n)).
        auto mean = [&](int64_t s) { return static_cast<uint8_t>((2 * s + n) / (2 * n)); };
        ref.out.push_back({mean(sum[0]), mean(sum[1]), mean(sum[2])});
    }
    std::sort(ref.out.begin(), ref.out.end(), [](Rgb8 a, Rgb8 b) {
        return std::make_tuple(a.r, a.g, a.b) < std::make_tuple(b.r, b.g, b.b);
    });
    ref.out.erase(std::unique(ref.out.begin(), ref.out.end()), ref.out.end());
    return ref;
}

TV_TEST(materials_median_cut_randomized_matches_reference) {
    std::mt19937 rng(20260619u);
    int compared = 0, skipped = 0;
    for (int iter = 0; iter < 3000; ++iter) {
        // Small cases; every other one uses a 0..7 colour range so duplicates and runs are common.
        const bool small = (iter & 1) != 0;
        const auto n = static_cast<uint32_t>(1 + rng() % 40);
        const auto maxColours = static_cast<uint32_t>(1 + rng() % 8);
        std::vector<Rgb8> colours;
        for (uint32_t i = 0; i < n; ++i) {
            auto ch = [&]() { return static_cast<uint8_t>(small ? rng() % 8 : rng() % 256); };
            colours.push_back({ch(), ch(), ch()});
        }
        const Reference ref = referenceMedianCut(colours, maxColours);
        if (ref.tie) {
            ++skipped;
            continue;
        }
        const std::vector<Rgb8> got = tc::medianCut(colours, maxColours);
        TV_CHECK(got == ref.out);
        if (got != ref.out) break; // one failing case is enough to report
        ++compared;
    }
    TV_CHECK(compared >= 2000);
    TV_CHECK(skipped < 1000);
}

TV_TEST(materials_table_negative_zero_is_a_distinct_id) {
    // Dedup compares bits: +0.0 and -0.0 are different materials (documented in materials.hpp).
    tc::MaterialTable t(tc::kFirstImportedMaterial);
    const GpuMaterial pos = makeMaterial(vec3(0.0f, 0.5f, 0.5f));
    const GpuMaterial neg = makeMaterial(vec3(-0.0f, 0.5f, 0.5f));
    const uint16_t a = t.intern(pos);
    const uint16_t b = t.intern(neg);
    TV_CHECK(a != b);
    TV_CHECK_EQ(t.intern(pos), a);
    TV_CHECK_EQ(t.intern(neg), b);
    TV_CHECK_EQ(t.size(), tc::kFirstImportedMaterial + 2);
}

} // namespace
