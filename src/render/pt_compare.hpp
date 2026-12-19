#pragma once
// Statistical comparison of two independently accumulated path-traced images (GPU vs CPU
// reference, or an image vs an analytic constant). Part of tv_scene. Pure C++.
#include <cstdint>
#include <string>

#include "render/path_reference.hpp"

namespace tv {

struct PtCompareOptions {
    uint32_t tileSize = 8;        // square tiles; edge tiles are partial
    double zLimit = 5.0;          // per-tile |z| above this fails
    double minImageRelDiff = 0.005;// floor of the per-channel whole-image limit (see below)
};

struct PtCompareResult {
    uint32_t tiles = 0;
    uint32_t failedTiles = 0;
    double maxAbsZ = 0.0;
    double imageRelDiff[3] = {0, 0, 0}; // |meanA - meanB| / max(meanA, meanB, 1e-6) per channel
    double imageRelLimit = 0.0;         // the per-channel limit the comparison used
    uint32_t nonFinitePixels = 0;       // pixels of either image with a non-finite value
    std::string firstFailure;           // tile coordinates, means, z; or the channel; or NaN
    bool passed() const;                // nonFinitePixels == 0, failedTiles == 0, tiles > 0 and
                                        // every imageRelDiff <= imageRelLimit (NaN fails)
};

// Images must have the same size, width * height > 0, samples >= 1 and vectors of
// width * height entries (asserted). Any non-finite mean or second moment component in either
// image counts in nonFinitePixels and fails the comparison (its tile is skipped). Per tile T with P pixels and
// for each image: m = (1/P) sum_p luminance(mean_p); var_p = max(0, lumSecondMoment_p -
// luminance(mean_p)^2); se^2 = (1/P^2) sum_p var_p / samples. Then
// z = (mA - mB) / sqrt(seA^2 + seB^2 + floor^2) with floor = 1e-3 * max(|mA|, |mB|, 1e-6)
// (so deterministic images that differ only by float rounding pass). A tile fails when
// !(|z| <= zLimit) (so NaN fails). Whole-image per-channel means (average of mean_p) are
// compared with imageRelLimit = max(minImageRelDiff, 5 * sqrt(SA^2 + SB^2) / max(LA, LB,
// 1e-6)), where L is the whole-image mean luminance and S its standard error (the tile formula
// over all pixels): the channel check then catches colour errors that luminance hides, as
// tightly as the noise allows. A channel fails when !(imageRelDiff <= imageRelLimit).
// Accumulation in double.
PtCompareResult comparePtImages(const PtImage& a, const PtImage& b,
                                const PtCompareOptions& options = {});

// A constant image (every pixel = value, zero variance) with `samples` samples, for analytic
// checks (e.g. the furnace scene).
PtImage constantPtImage(uint32_t width, uint32_t height, vec3 value, uint32_t samples);

} // namespace tv
