#include "render/pt_compare.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "core/log.hpp"
#include "render/pt_common.hpp"

namespace tv {

namespace {

bool finite3(vec3 c) {
    return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z);
}

// Pixel i is usable when every mean and second moment of both images is finite there.
bool pixelFinite(const PtImage& a, const PtImage& b, size_t i) {
    return finite3(a.mean[i]) && finite3(b.mean[i]) && std::isfinite(a.lumSecondMoment[i]) &&
           std::isfinite(b.lumSecondMoment[i]);
}

struct TileStats {
    double mean = 0.0; // mean luminance over the tile
    double se2 = 0.0;  // squared standard error of that mean
};

// Tile statistics for pixels [x0, x1) x [y0, y1) of one image (see the header comment). The
// caller has checked that the pixels are finite.
TileStats tileStats(const PtImage& img, uint32_t x0, uint32_t x1, uint32_t y0, uint32_t y1) {
    double sumLum = 0.0;
    double sumVar = 0.0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t index = size_t(y) * img.width + x;
            const double lum = double(pt::luminance(img.mean[index]));
            sumLum += lum;
            sumVar += std::max(0.0, double(img.lumSecondMoment[index]) - lum * lum);
        }
    }
    const double count = double((x1 - x0) * (y1 - y0));
    TileStats stats;
    stats.mean = sumLum / count;
    stats.se2 = sumVar / (count * count) / double(img.samples);
    return stats;
}

// Whole-image statistics of one image over the pixels usable in both images (all pixels
// when none is non-finite): per-channel mean, mean luminance L and the squared standard error
// S^2 of that mean, computed with the tile formula over all pixels.
struct WholeStats {
    double channel[3] = {0.0, 0.0, 0.0};
    double lum = 0.0;
    double se2 = 0.0;
};

WholeStats wholeStats(const PtImage& img, const PtImage& other) {
    double sum[3] = {0.0, 0.0, 0.0};
    double sumLum = 0.0;
    double sumVar = 0.0;
    size_t n = 0;
    for (size_t i = 0; i < img.mean.size(); ++i) {
        if (!pixelFinite(img, other, i))
            continue;
        const vec3& c = img.mean[i];
        sum[0] += double(c.x);
        sum[1] += double(c.y);
        sum[2] += double(c.z);
        const double lum = double(pt::luminance(c));
        sumLum += lum;
        sumVar += std::max(0.0, double(img.lumSecondMoment[i]) - lum * lum);
        ++n;
    }
    WholeStats stats;
    if (n == 0)
        return stats;
    const double count = double(n);
    for (int c = 0; c < 3; ++c)
        stats.channel[c] = sum[c] / count;
    stats.lum = sumLum / count;
    stats.se2 = sumVar / (count * count) / double(img.samples);
    return stats;
}

} // namespace

bool PtCompareResult::passed() const {
    if (nonFinitePixels != 0 || failedTiles != 0 || tiles == 0)
        return false;
    for (double rel : imageRelDiff) {
        if (!(rel <= imageRelLimit)) // NaN fails
            return false;
    }
    return true;
}

PtCompareResult comparePtImages(const PtImage& a, const PtImage& b,
                                const PtCompareOptions& options) {
    TV_ASSERT(a.width == b.width && a.height == b.height, "size %ux%u vs %ux%u", a.width,
              a.height, b.width, b.height);
    TV_ASSERT(a.width > 0 && a.height > 0, "empty image %ux%u", a.width, a.height);
    const size_t count = size_t(a.width) * size_t(a.height);
    TV_ASSERT(a.mean.size() == count && a.lumSecondMoment.size() == count,
              "image A has %zu means and %zu moments, expected %zu", a.mean.size(),
              a.lumSecondMoment.size(), count);
    TV_ASSERT(b.mean.size() == count && b.lumSecondMoment.size() == count,
              "image B has %zu means and %zu moments, expected %zu", b.mean.size(),
              b.lumSecondMoment.size(), count);
    TV_ASSERT(a.samples >= 1 && b.samples >= 1, "samples %u / %u", a.samples, b.samples);
    TV_ASSERT(options.tileSize >= 1, "tileSize=%u", options.tileSize);

    PtCompareResult result;
    const uint32_t ts = options.tileSize;
    const uint32_t tilesX = (a.width + ts - 1) / ts;
    const uint32_t tilesY = (a.height + ts - 1) / ts;
    result.tiles = tilesX * tilesY;

    // Non-finite pixels: counted once each (in either image), and reported as the first failure.
    for (uint32_t y = 0; y < a.height; ++y) {
        for (uint32_t x = 0; x < a.width; ++x) {
            if (pixelFinite(a, b, size_t(y) * a.width + x))
                continue;
            if (result.nonFinitePixels == 0) {
                char message[160];
                std::snprintf(message, sizeof message, "non-finite value at pixel (%u,%u)", x,
                              y);
                result.firstFailure = message;
            }
            ++result.nonFinitePixels;
        }
    }

    for (uint32_t ty = 0; ty < tilesY; ++ty) {
        for (uint32_t tx = 0; tx < tilesX; ++tx) {
            const uint32_t x0 = tx * ts;
            const uint32_t x1 = std::min(a.width, x0 + ts);
            const uint32_t y0 = ty * ts;
            const uint32_t y1 = std::min(a.height, y0 + ts);

            // A tile with a non-finite pixel has no meaningful statistics; the non-finite
            // count already fails the comparison.
            bool finiteTile = true;
            for (uint32_t y = y0; y < y1 && finiteTile; ++y) {
                for (uint32_t x = x0; x < x1 && finiteTile; ++x)
                    finiteTile = pixelFinite(a, b, size_t(y) * a.width + x);
            }
            if (!finiteTile)
                continue;

            const TileStats sa = tileStats(a, x0, x1, y0, y1);
            const TileStats sb = tileStats(b, x0, x1, y0, y1);
            const double floorValue =
                1e-3 * std::max({std::fabs(sa.mean), std::fabs(sb.mean), 1e-6});
            const double denom = std::sqrt(sa.se2 + sb.se2 + floorValue * floorValue);
            const double z = (sa.mean - sb.mean) / denom;
            const double absZ = std::fabs(z);
            // NaN is kept (std::max would drop it).
            if (std::isnan(absZ))
                result.maxAbsZ = absZ;
            else if (!std::isnan(result.maxAbsZ))
                result.maxAbsZ = std::max(result.maxAbsZ, absZ);
            if (!(absZ <= options.zLimit)) {
                ++result.failedTiles;
                if (result.firstFailure.empty()) {
                    char message[256];
                    std::snprintf(message, sizeof message,
                                  "tile (%u,%u) pixels [%u,%u)x[%u,%u): meanA=%.6g meanB=%.6g "
                                  "z=%.3g",
                                  tx, ty, x0, x1, y0, y1, sa.mean, sb.mean, z);
                    result.firstFailure = message;
                }
            }
        }
    }

    // Whole-image colour check, with the limit set by the image noise (see the header).
    const WholeStats wa = wholeStats(a, b);
    const WholeStats wb = wholeStats(b, a);
    const double noise = 5.0 * std::sqrt(wa.se2 + wb.se2);
    const double meanLum = std::max({wa.lum, wb.lum, 1e-6});
    result.imageRelLimit = std::max(options.minImageRelDiff, noise / meanLum);
    static const char kChannelNames[3] = {'R', 'G', 'B'};
    for (int c = 0; c < 3; ++c) {
        const double denom = std::max({wa.channel[c], wb.channel[c], 1e-6});
        result.imageRelDiff[c] = std::fabs(wa.channel[c] - wb.channel[c]) / denom;
        if (!(result.imageRelDiff[c] <= result.imageRelLimit) && result.firstFailure.empty()) {
            char message[160];
            std::snprintf(message, sizeof message,
                          "channel %c: meanA=%.6g meanB=%.6g relDiff=%.3g limit=%.3g",
                          kChannelNames[c], wa.channel[c], wb.channel[c], result.imageRelDiff[c],
                          result.imageRelLimit);
            result.firstFailure = message;
        }
    }
    return result;
}

PtImage constantPtImage(uint32_t width, uint32_t height, vec3 value, uint32_t samples) {
    TV_ASSERT(samples >= 1, "samples=%u", samples);
    PtImage image;
    image.width = width;
    image.height = height;
    image.samples = samples;
    const size_t count = size_t(width) * size_t(height);
    const float lum = pt::luminance(value);
    image.mean.assign(count, value);
    image.lumSecondMoment.assign(count, lum * lum);
    return image;
}

} // namespace tv
