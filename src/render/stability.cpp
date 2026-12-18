// Image metrics of the M7 checks; definitions in render/stability.hpp.
#include "render/stability.hpp"

#include <algorithm>
#include <cmath>

#include "core/log.hpp"
#include "render/pt_common.hpp"

namespace tv {

namespace {

double lumOf(vec3 c) {
    return static_cast<double>(pt::luminance(c));
}

} // namespace

FrameDiff frameDifference(const std::vector<vec3>& a, const std::vector<vec3>& b, uint32_t width,
                          uint32_t height, uint32_t y0, uint32_t y1) {
    TV_ASSERT(width > 0 && height > 0, "frame %ux%u", width, height);
    TV_ASSERT(y0 < y1 && y1 <= height, "rows [%u, %u) of %u", y0, y1, height);
    const size_t count = size_t(width) * size_t(height);
    TV_ASSERT(a.size() == count && b.size() == count, "image sizes %zu %zu, expected %zu",
              a.size(), b.size(), count);

    FrameDiff diff;
    diff.pixels = uint64_t(width) * uint64_t(y1 - y0);
    double sumAbs = 0.0;
    double sumLum = 0.0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t i = size_t(y) * width + x;
            const double la = lumOf(a[i]);
            const double lb = lumOf(b[i]);
            if (!std::isfinite(la) || !std::isfinite(lb)) {
                ++diff.nonFinite;
                continue;
            }
            sumAbs += std::fabs(la - lb);
            sumLum += la;
        }
    }
    diff.meanAbs = diff.pixels > 0 ? sumAbs / static_cast<double>(diff.pixels) : 0.0;
    diff.meanLum = diff.pixels > 0 ? sumLum / static_cast<double>(diff.pixels) : 0.0;
    diff.relative = sumLum > 0.0 ? sumAbs / sumLum : 0.0;
    return diff;
}

double tileDifference(const std::vector<vec3>& a, const std::vector<vec3>& b, uint32_t width,
                      uint32_t height, uint32_t tile) {
    TV_ASSERT(width > 0 && height > 0, "image %ux%u", width, height);
    TV_ASSERT(tile >= 1, "tile=%u", tile);
    const size_t count = size_t(width) * size_t(height);
    TV_ASSERT(a.size() == count && b.size() == count, "image sizes %zu %zu, expected %zu",
              a.size(), b.size(), count);

    const uint32_t tilesX = (width + tile - 1) / tile;
    const uint32_t tilesY = (height + tile - 1) / tile;
    double sumSq = 0.0;   // sum over tiles of (ta - tb)^2
    double sumA = 0.0;    // sum over tiles of ta
    const auto finiteOrZero = [](double v) { return std::isfinite(v) ? v : 0.0; };

    for (uint32_t ty = 0; ty < tilesY; ++ty) {
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            const uint32_t x0 = tx * tile;
            const uint32_t y0 = ty * tile;
            const uint32_t x1 = std::min(width, x0 + tile);
            const uint32_t y1 = std::min(height, y0 + tile);
            double accA = 0.0;
            double accB = 0.0;
            for (uint32_t y = y0; y < y1; ++y) {
                for (uint32_t x = x0; x < x1; ++x) {
                    const size_t i = size_t(y) * width + x;
                    accA += finiteOrZero(lumOf(a[i]));
                    accB += finiteOrZero(lumOf(b[i]));
                }
            }
            const double pixels = static_cast<double>(x1 - x0) * static_cast<double>(y1 - y0);
            const double ta = accA / pixels;
            const double tb = accB / pixels;
            sumSq += (ta - tb) * (ta - tb);
            sumA += ta;
        }
    }

    const double tiles = static_cast<double>(tilesX) * static_cast<double>(tilesY);
    const double meanA = sumA / tiles;
    if (!(meanA > 0.0))
        return 0.0;
    return std::sqrt(sumSq / tiles) / meanA;
}

} // namespace tv
