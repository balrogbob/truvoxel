// Tests for the format.hpp helpers: child indexing, popcount ranks, node masks and the
// normal encoding.
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"

namespace {

using tv::vec3;

// Uniform random unit vector (rejection sampling from the cube).
vec3 randomUnit(std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (;;) {
        const float x = dist(rng);
        const float y = dist(rng);
        const float z = dist(rng);
        const vec3 p(x, y, z);
        const float len2 = tv::dot(p, p);
        if (len2 > 1e-4f && len2 <= 1.0f)
            return p / std::sqrt(len2);
    }
}

} // namespace

// ---------------------------------------------------------------------------
// format.hpp helpers
// ---------------------------------------------------------------------------

TV_TEST(FormatChildIndexRoundTrip) {
    for (uint32_t i = 0; i < 64; ++i) {
        const tv::ivec3 c = tv::voxel::childCoord(i);
        TV_CHECK(c.x >= 0 && c.x < 4);
        TV_CHECK(c.y >= 0 && c.y < 4);
        TV_CHECK(c.z >= 0 && c.z < 4);
        TV_CHECK_EQ(tv::voxel::childIndex(c), i);
    }
    for (int32_t z = 0; z < 4; ++z)
        for (int32_t y = 0; y < 4; ++y)
            for (int32_t x = 0; x < 4; ++x) {
                const tv::ivec3 local(x, y, z);
                TV_CHECK(tv::voxel::childCoord(tv::voxel::childIndex(local)) == local);
            }
    TV_CHECK_EQ(tv::voxel::childIndex(tv::ivec3(1, 0, 0)), uint32_t{1});
    TV_CHECK_EQ(tv::voxel::childIndex(tv::ivec3(0, 1, 0)), uint32_t{4});
    TV_CHECK_EQ(tv::voxel::childIndex(tv::ivec3(0, 0, 1)), uint32_t{16});
}

TV_TEST(FormatRankBelow) {
    const uint64_t mask = (uint64_t{1} << 0) | (uint64_t{1} << 1) | (uint64_t{1} << 3);
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 0), uint32_t{0});
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 1), uint32_t{1});
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 2), uint32_t{2});
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 3), uint32_t{2});
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 4), uint32_t{3});
    TV_CHECK_EQ(tv::voxel::rankBelow(mask, 63), uint32_t{3});

    const uint64_t full = ~uint64_t{0};
    for (uint32_t i = 0; i < 64; ++i)
        TV_CHECK_EQ(tv::voxel::rankBelow(full, i), i);

    TV_CHECK_EQ(tv::voxel::rankBelow(0, 17), uint32_t{0});
}

TV_TEST(FormatLevelSize) {
    TV_CHECK_EQ(tv::voxel::levelSize(0), int32_t{1});
    TV_CHECK_EQ(tv::voxel::levelSize(1), int32_t{4});
    TV_CHECK_EQ(tv::voxel::levelSize(2), int32_t{16});
    TV_CHECK_EQ(tv::voxel::levelSize(3), int32_t{64});
    TV_CHECK_EQ(tv::voxel::levelSize(tv::voxel::kMaxRootLevel), int32_t{65536});
}

TV_TEST(FormatNodeMask) {
    static_assert(sizeof(tv::voxel::Node) == 16);
    tv::voxel::Node node;
    TV_CHECK_EQ(node.mask(), uint64_t{0});

    for (uint32_t i = 0; i < 64; ++i) {
        const uint64_t bit = uint64_t{1} << i;
        node.setMask(bit);
        TV_CHECK_EQ(node.mask(), bit);
        TV_CHECK_EQ(node.maskLo, static_cast<uint32_t>(i < 32 ? bit : 0));
        TV_CHECK_EQ(node.maskHi, static_cast<uint32_t>(i >= 32 ? (bit >> 32) : 0));
    }

    node.setMask(0x8000000000000001ull);
    TV_CHECK_EQ(node.maskLo, uint32_t{1});
    TV_CHECK_EQ(node.maskHi, uint32_t{0x80000000u});
    TV_CHECK_EQ(node.mask(), uint64_t{0x8000000000000001ull});

    node.setMask(~uint64_t{0});
    TV_CHECK_EQ(node.maskLo, uint32_t{0xFFFFFFFFu});
    TV_CHECK_EQ(node.maskHi, uint32_t{0xFFFFFFFFu});

    node.setMask(0);
    TV_CHECK_EQ(node.mask(), uint64_t{0});
    TV_CHECK_EQ(node.childBase, uint32_t{0});
    TV_CHECK_EQ(node.reserved, uint32_t{0});
}

TV_TEST(FormatDecodeZeroIsZero) {
    TV_CHECK(tv::voxel::decodeNormal(0) == vec3(0.0f, 0.0f, 0.0f));
}

TV_TEST(FormatEncodeNeverZero) {
    // Axes, poles and the origin-adjacent corners are all valid unit vectors.
    const vec3 specials[] = {
        {1, 0, 0},   {-1, 0, 0},  {0, 1, 0},  {0, -1, 0}, {0, 0, 1},
        {0, 0, -1},  {0.57735f, 0.57735f, 0.57735f},
        {-0.57735f, -0.57735f, -0.57735f}, {0.0f, 0.0f, -1.0f},
    };
    for (const vec3& n : specials)
        TV_CHECK(tv::voxel::encodeNormal(n) != 0);

    std::mt19937 rng(2024u);
    for (int i = 0; i < 20000; ++i) {
        const vec3 n = randomUnit(rng);
        TV_CHECK(tv::voxel::encodeNormal(n) != 0);
    }
}

TV_TEST(FormatNormalRoundTripError) {
    constexpr float kMaxError = 0.02f;
    auto check = [](vec3 n) {
        const vec3 d = tv::voxel::decodeNormal(tv::voxel::encodeNormal(n));
        const float err = tv::length(d - n);
        if (!(err < kMaxError))
            tvtest::reportFailure(__FILE__, __LINE__,
                                  "normal round trip error " + tvtest::formatValue(err) +
                                      " too large");
        TV_CHECK(std::fabs(tv::length(d) - 1.0f) < 1e-4f);
    };

    // Axes, poles and their negatives.
    const vec3 axes[] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},  {0, -1, 0},
                         {0, 0, 1},  {0, 0, -1}, {0.0f, 0.0f, -1.0f}};
    for (const vec3& n : axes)
        check(n);

    // Diagonals and edge midpoints, including the negative-z hemisphere.
    const float s = 0.70710678f;
    const vec3 edges[] = {{s, s, 0},   {s, -s, 0},  {-s, s, 0},  {-s, -s, 0},
                          {0, s, s},   {0, s, -s},  {s, 0, -s},  {-s, 0, -s}};
    for (const vec3& n : edges)
        check(n);
    const float c = 0.57735027f;
    for (float sx : {-1.0f, 1.0f})
        for (float sy : {-1.0f, 1.0f})
            for (float sz : {-1.0f, 1.0f})
                check(vec3(sx * c, sy * c, sz * c));

    // Many random unit vectors, biased to include the lower hemisphere.
    std::mt19937 rng(77u);
    for (int i = 0; i < 20000; ++i)
        check(randomUnit(rng));
    std::mt19937 rngLower(78u);
    for (int i = 0; i < 5000; ++i) {
        vec3 n = randomUnit(rngLower);
        n.z = -std::fabs(n.z);
        check(tv::normalize(n));
    }
}

TV_TEST(FormatEncodeNonUnitAndDegenerate) {
    // Non-unit input is normalized by the encoding.
    const vec3 d = tv::voxel::decodeNormal(tv::voxel::encodeNormal(vec3(0.0f, 0.0f, 5.0f)));
    TV_CHECK(tv::length(d - vec3(0.0f, 0.0f, 1.0f)) < 0.02f);
    const vec3 d2 = tv::voxel::decodeNormal(tv::voxel::encodeNormal(vec3(3.0f, -4.0f, 0.0f)));
    TV_CHECK(tv::length(d2 - vec3(0.6f, -0.8f, 0.0f)) < 0.02f);

    // Zero and non-finite input fall back to +Z.
    const uint16_t plusZ = tv::voxel::encodeNormal(vec3(0.0f, 0.0f, 1.0f));
    TV_CHECK_EQ(tv::voxel::encodeNormal(vec3(0.0f, 0.0f, 0.0f)), plusZ);
    TV_CHECK_EQ(tv::voxel::encodeNormal(vec3(std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.0f)), plusZ);
    TV_CHECK_EQ(tv::voxel::encodeNormal(vec3(std::numeric_limits<float>::infinity(), 0.0f, 0.0f)), plusZ);
}
