#pragma once
// Image metrics of the M7 checks (--stability-check, --lod-check in app.hpp): frame-to-frame
// flicker of a still camera and a tile-averaged difference between two renderings. Part of
// tv_scene (-ffp-contract=off). Pure C++. Images are linear RGB, row-major, width * height.
#include <cstdint>
#include <vector>

#include "core/math.hpp"

namespace tv {

// Rows [y0, y1) of two frames a and b (same size; y0 < y1 <= height, asserted):
//   sumAbs = sum over pixels of |lum(a) - lum(b)|, sumLum = sum of lum(a)
//   (lum = pt::luminance, accumulated in double),
//   pixels = width * (y1 - y0), meanAbs = sumAbs / pixels,
//   relative = sumLum > 0 ? sumAbs / sumLum : 0.
// Non-finite luminance in either image: that pixel adds 1 to nonFinite and nothing to the
// sums (a check fails on nonFinite > 0).
// meanLum = sumLum / pixels (mean luminance of a over the rows): the checks also require it
// above a floor, so a black or empty render cannot pass as "stable".
struct FrameDiff {
    double meanLum = 0.0;
    double meanAbs = 0.0;
    double relative = 0.0;
    uint64_t pixels = 0;
    uint64_t nonFinite = 0;
};
FrameDiff frameDifference(const std::vector<vec3>& a, const std::vector<vec3>& b, uint32_t width,
                          uint32_t height, uint32_t y0, uint32_t y1);

// Tile difference of two renderings of the same view (e.g. LOD off vs on): the image is cut
// into tile x tile squares (edge tiles partial); per tile the mean luminance of a (ta) and of
// b (tb), in double. Returns sqrt(mean over tiles of (ta - tb)^2) / mean over tiles of ta
// (0 if that mean is <= 0). Averaging over tiles first tolerates sub-pixel shifts of edges,
// which LOD causes by design, while catching changes in brightness or missing geometry.
// Non-finite pixels count as 0 luminance. Same size, tile >= 1, width * height > 0 (asserted).
double tileDifference(const std::vector<vec3>& a, const std::vector<vec3>& b, uint32_t width,
                      uint32_t height, uint32_t tile);

} // namespace tv
