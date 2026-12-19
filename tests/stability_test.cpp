// Tests for the M7 image metrics (render/stability): frame-to-frame differences over row ranges
// and the tile-averaged difference, on tiny synthetic images with hand-computed values.
#include <cmath>
#include <limits>
#include <vector>

#include "core/math.hpp"
#include "render/pt_common.hpp"
#include "render/stability.hpp"
#include "test.hpp"

namespace {

using tv::vec3;

constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();

std::vector<vec3> flatImage(size_t count, vec3 value) {
    return std::vector<vec3>(count, value);
}

bool near(double got, double want, double tol) {
    return std::fabs(got - want) <= tol;
}

} // namespace

TV_TEST(stability_frame_identical_is_zero) {
    std::vector<vec3> a;
    for (int i = 0; i < 4 * 3; ++i)
        a.push_back(vec3(0.1f * float(i), 0.2f, 0.7f - 0.01f * float(i)));
    const tv::FrameDiff d = tv::frameDifference(a, a, 4, 3, 0, 3);
    TV_CHECK_EQ(d.pixels, 12u);
    TV_CHECK_EQ(d.nonFinite, 0u);
    TV_CHECK_EQ(d.meanAbs, 0.0);
    TV_CHECK_EQ(d.relative, 0.0);
    // meanLum is the mean luminance of a: finite and positive for this image.
    TV_CHECK(std::isfinite(d.meanLum) && d.meanLum > 0.0);
}

TV_TEST(stability_frame_single_pixel_change) {
    // 4x3 grey image of luminance 0.5; one pixel moves to luminance 1.5.
    std::vector<vec3> a = flatImage(12, vec3(0.5f));
    std::vector<vec3> b = a;
    b[1 * 4 + 1] = vec3(1.5f);
    const tv::FrameDiff full = tv::frameDifference(a, b, 4, 3, 0, 3);
    TV_CHECK_EQ(full.pixels, 12u);
    TV_CHECK_EQ(full.nonFinite, 0u);
    // sumAbs = 1 (one pixel, |1.5 - 0.5|), sumLum(a) = 12 * 0.5 = 6.
    TV_CHECK(near(full.meanAbs, 1.0 / 12.0, 1e-5));
    TV_CHECK(near(full.relative, 1.0 / 6.0, 1e-5));
    // meanLum = sumLum(a) / 12 = 6 / 12 = 0.5 (grey 0.5 has luminance 0.5).
    TV_CHECK(near(full.meanLum, 0.5, 1e-5));
}

TV_TEST(stability_frame_row_range_respected) {
    std::vector<vec3> a = flatImage(12, vec3(0.5f));
    std::vector<vec3> b = a;
    b[1 * 4 + 1] = vec3(1.5f); // row 1
    // Rows [0, 1) do not see the change.
    const tv::FrameDiff top = tv::frameDifference(a, b, 4, 3, 0, 1);
    TV_CHECK_EQ(top.pixels, 4u);
    TV_CHECK(top.meanAbs == 0.0);
    TV_CHECK(top.relative == 0.0);
    TV_CHECK(near(top.meanLum, 0.5, 1e-5)); // the luminance is of a, unaffected by b
    // Rows [1, 2) contain it: 1 / 4 pixels, sumLum = 4 * 0.5 = 2.
    const tv::FrameDiff middle = tv::frameDifference(a, b, 4, 3, 1, 2);
    TV_CHECK_EQ(middle.pixels, 4u);
    TV_CHECK(near(middle.meanAbs, 0.25, 1e-5));
    TV_CHECK(near(middle.relative, 0.5, 1e-5));
    TV_CHECK(near(middle.meanLum, 0.5, 1e-5)); // sumLum 2 over 4 pixels
}

TV_TEST(stability_frame_nonfinite_excluded) {
    std::vector<vec3> a = flatImage(12, vec3(0.5f));
    std::vector<vec3> b = a;
    b[0] = vec3(kNaN, 0.5f, 0.5f); // NaN in b
    tv::FrameDiff d = tv::frameDifference(a, b, 4, 3, 0, 3);
    TV_CHECK_EQ(d.nonFinite, 1u);
    TV_CHECK_EQ(d.pixels, 12u);
    TV_CHECK(d.meanAbs == 0.0); // the other pixels are identical
    TV_CHECK(d.relative == 0.0);

    // NaN in a is counted the same way, and its pixel adds nothing to the sums.
    a[5] = vec3(0.5f, kNaN, 0.5f);
    b[7] = vec3(2.5f);
    d = tv::frameDifference(a, b, 4, 3, 0, 3);
    TV_CHECK_EQ(d.nonFinite, 2u);
    TV_CHECK(near(d.meanAbs, 2.0 / 12.0, 1e-5)); // only pixel 7: |2.5 - 0.5| over 12 pixels
    TV_CHECK(std::isfinite(d.meanAbs));
    TV_CHECK(std::isfinite(d.relative));
}

TV_TEST(stability_tile_identical_and_zero) {
    const std::vector<vec3> a = flatImage(16 * 16, vec3(0.3f, 0.6f, 0.9f));
    TV_CHECK(tv::tileDifference(a, a, 16, 16, 4) == 0.0);
    const std::vector<vec3> zero = flatImage(16 * 16, vec3(0.0f));
    TV_CHECK(tv::tileDifference(zero, zero, 16, 16, 4) == 0.0);
    // A zero reference returns 0 even though the other image differs.
    const std::vector<vec3> bright = flatImage(16 * 16, vec3(1.0f));
    TV_CHECK(tv::tileDifference(zero, bright, 16, 16, 4) == 0.0);
}

TV_TEST(stability_tile_shift_smaller_than_brightness) {
    // 64x64 image: left half luminance 0, right half 1. The edge moves by one pixel (a 1-pixel
    // shift of a sharp edge), against a brightness change of the same pixel count (64 pixels,
    // one 8x8 tile changed by 1).
    constexpr uint32_t kSize = 64;
    constexpr uint32_t kTile = 8;
    std::vector<vec3> ref(kSize * kSize);
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            ref[y * kSize + x] = vec3(x >= 32 ? 1.0f : 0.0f);

    std::vector<vec3> shifted(kSize * kSize);
    for (uint32_t y = 0; y < kSize; ++y)
        for (uint32_t x = 0; x < kSize; ++x)
            shifted[y * kSize + x] = vec3(x >= 33 ? 1.0f : 0.0f);

    std::vector<vec3> brighter = ref;
    for (uint32_t y = 8; y < 16; ++y)
        for (uint32_t x = 8; x < 16; ++x)
            brighter[y * kSize + x] = vec3(1.0f);

    const double edge = tv::tileDifference(ref, shifted, kSize, kSize, kTile);
    const double change = tv::tileDifference(ref, brighter, kSize, kSize, kTile);
    TV_CHECK(edge > 0.0);
    TV_CHECK(change > 0.0);
    // Analytic: the shift changes the mean of 8 tiles by 1/8 (sum of squares 8/64), the
    // brightness change one tile by 1 (sum of squares 1): the ratio of the results is 2 sqrt(2).
    TV_CHECK(2.0 * edge < change);
    // Exact values: the reference is 1 on half of the 64 tiles, so meanA = 0.5.
    TV_CHECK(near(change, std::sqrt(1.0 / 64.0) / 0.5, 1e-6));
    TV_CHECK(near(edge, std::sqrt(8.0 * (1.0 / 64.0) * (1.0 / 64.0)) / 0.5, 1e-6));
}

TV_TEST(stability_tile_partial_edge_tiles) {
    // 10x10 image, tile 4: tiles of 4, 4 and 2 columns/rows (9 tiles, the last ones partial).
    // All ones, with one corner pixel (9,9) at 0 in b: its partial 2x2 tile has mean 0.75, so
    // sum of squares 0.0625 over 9 tiles, meanA = 1: result sqrt(0.0625 / 9) = 1/12.
    const std::vector<vec3> a = flatImage(100, vec3(1.0f));
    std::vector<vec3> b = a;
    b[9 * 10 + 9] = vec3(0.0f);
    TV_CHECK(near(tv::tileDifference(a, b, 10, 10, 4), 1.0 / 12.0, 1e-6));
    // A non-finite pixel counts as zero luminance: the same value.
    b[9 * 10 + 9] = vec3(kNaN);
    TV_CHECK(near(tv::tileDifference(a, b, 10, 10, 4), 1.0 / 12.0, 1e-6));
    // Tile size larger than the image: one partial tile.
    const double whole = tv::tileDifference(a, b, 10, 10, 64);
    // One tile: ta = 1, tb = 99/100 (mean luminance of 100 pixels, one black pixel);
    // sqrt((0.01)^2) / 1 = 0.01.
    TV_CHECK(near(whole, 0.01, 1e-6));
}
