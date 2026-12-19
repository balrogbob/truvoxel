#include "render/light_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "core/log.hpp"
#include "render/pt_common.hpp"

namespace tv {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr uint64_t kRevisitTile = 8;
constexpr uint64_t kRegionMinPixels = 64;
constexpr double kShowFraction = 0.95;
constexpr double kTileLimit = 0.05;
constexpr double kAnalyticMeanLimit = 0.005;     // analytic mode: image mean within 0.5%
constexpr double kAnalyticZFailFraction = 0.001; // analytic mode: z-test failures at most 0.1%

using ull = unsigned long long;

template <typename... Args>
std::string fmt(const char* format, Args... args) {
    char buf[512];
    std::snprintf(buf, sizeof buf, format, args...);
    return buf;
}

void addFailure(std::string& failure, const std::string& message) {
    if (!failure.empty())
        failure += "; ";
    failure += message;
}

// A pixel the cache applies to: its texel hit a face (face 0 = camera inside a voxel).
bool isCachePixel(const VisibilityTexel& texel) {
    const DecodedVisibility d = unpackVisibility(texel);
    return d.hit && !(d.normal == ivec3{});
}

// A pixel shows the cache from floor(n) >= kCacheShowSamples on (n carries the commit run state in its fraction).
// A NaN n does not show it.
bool showsCache(const GpuHistory& h) {
    return std::floor(h.n) >= kCacheShowSamples;
}

// Relative RMSE of the tile x tile means of a against those of b, over the pixels with mask set.
// Only tiles with at least half their pixels masked count (partial tiles at the border are
// skipped). Returns NaN if no tile counts; non-finite values propagate to NaN or inf.
double tileRelativeRmse(uint64_t width, uint64_t height, uint64_t tile,
                        const std::vector<uint8_t>& mask, const std::vector<double>& a,
                        const std::vector<double>& b) {
    if (tile == 0)
        return kNaN;
    const uint64_t tilePixels = tile * tile;
    double sumSq = 0.0;
    double sumB = 0.0;
    uint64_t tiles = 0;
    for (uint64_t ty = 0; ty + tile <= height; ty += tile) {
        for (uint64_t tx = 0; tx + tile <= width; tx += tile) {
            double sa = 0.0;
            double sb = 0.0;
            uint64_t count = 0;
            for (uint64_t y = ty; y < ty + tile; ++y) {
                for (uint64_t x = tx; x < tx + tile; ++x) {
                    const size_t i = static_cast<size_t>(y * width + x);
                    if (!mask[i])
                        continue;
                    sa += a[i];
                    sb += b[i];
                    ++count;
                }
            }
            if (2 * count < tilePixels)
                continue;
            const double ma = sa / static_cast<double>(count);
            const double mb = sb / static_cast<double>(count);
            const double d = ma - mb;
            sumSq += d * d;
            sumB += mb;
            ++tiles;
        }
    }
    if (tiles == 0)
        return kNaN;
    const double n = static_cast<double>(tiles);
    return std::sqrt(sumSq / n) / (sumB / n);
}

} // namespace

uint64_t cacheHash(uint64_t key) {
    uint64_t z = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

ivec3 cacheKeyVoxel(uint64_t key) {
    return ivec3(static_cast<int32_t>(key & 0xFFFFu),
                 static_cast<int32_t>((key >> 16) & 0xFFFFu),
                 static_cast<int32_t>((key >> 32) & 0xFFFFu));
}

uint32_t cacheKeyFace(uint64_t key) {
    return static_cast<uint32_t>((key >> 48) & 7u);
}

uint32_t cacheKeyLevel(uint64_t key) {
    return static_cast<uint32_t>((key >> 51) & 15u);
}

vec3 facePoint(ivec3 voxel, uint32_t face, float u, float v, int32_t size) {
    const ivec3 normal = decodeFace(face);
    int a = -1;
    if (normal.x != 0)
        a = 0;
    else if (normal.y != 0)
        a = 1;
    else if (normal.z != 0)
        a = 2;
    if (a < 0)
        return vec3(voxel); // face 0 or out of range: no face plane, the voxel's corner
    // The other two axes, lower-numbered first: u along the first, v along the second.
    const int b = a == 0 ? 1 : 0;
    const int c = a == 2 ? 1 : 2;
    vec3 p{};
    p[a] = static_cast<float>(voxel[a] + (normal[a] > 0 ? size : 0));
    p[b] = static_cast<float>(voxel[b]) + u * static_cast<float>(size);
    p[c] = static_cast<float>(voxel[c]) + v * static_cast<float>(size);
    return p;
}

CpuLightCache::CpuLightCache(uint32_t capacity) : entries(capacity) {
    TV_ASSERT(capacity != 0 && (capacity & (capacity - 1)) == 0,
              "light cache capacity must be a power of two");
}

int64_t CpuLightCache::lookup(uint64_t key) const {
    if (key == 0)
        return -1;
    const uint64_t mask = entries.size() - 1;
    const uint64_t home = cacheHash(key);
    for (uint32_t i = 0; i < kCacheMaxProbe; ++i) {
        const size_t slot = static_cast<size_t>((home + i) & mask);
        const GpuCacheEntry& e = entries[slot];
        if (e.key == key)
            return static_cast<int64_t>(slot);
        // Entries are never removed one by one, so an empty slot ends the probe sequence.
        if (e.key == 0)
            return -1;
    }
    return -1;
}

int64_t CpuLightCache::lookupOrInsert(uint64_t key, uint32_t frameLo, bool& created) {
    created = false;
    if (key == 0)
        return -1;
    const uint64_t mask = entries.size() - 1;
    const uint64_t home = cacheHash(key);
    for (uint32_t i = 0; i < kCacheMaxProbe; ++i) {
        const size_t slot = static_cast<size_t>((home + i) & mask);
        GpuCacheEntry& e = entries[slot];
        if (e.key == key)
            return static_cast<int64_t>(slot);
        if (e.key == 0) {
            // Single-threaded: the compare-and-swap of the GPU always succeeds here.
            e.key = key;
            e.lastSeen = frameLo;
            liveList.push_back(static_cast<uint32_t>(slot));
            created = true;
            return static_cast<int64_t>(slot);
        }
    }
    ++insertFailed;
    return -1;
}

bool commitCacheResult(GpuCacheEntry& e, const GpuCacheResult& r, float cap, bool detect) {
    if (r.count == 0)
        return false;
    const float S = static_cast<float>(r.count);
    const vec3 m = r.sum / S;
    const float m2 = r.sumLum2 / S;

    // n = integer sample count + run state in eighths (1..2 a run above the mean, 5..6 below).
    const float nc = std::floor(e.n);
    const uint32_t stateIn = static_cast<uint32_t>((e.n - nc) * 8.0f + 0.5f);
    const float lMean = pt::luminance(e.mean);
    const float lBatch = pt::luminance(m);
    uint32_t state = 0;

    // Change detection: a run of kCacheDetectRuns batches on one side of the mean cuts.
    if (detect && nc >= kCacheDetectMinSamples) {
        const float thr = kCacheDetectSigma * std::sqrt(e.var * (1.0f / S + kCacheGrowth / nc)) +
                          kCacheDetectRelative * std::max(lMean, lBatch) + kCacheDetectAbsolute;
        if (std::fabs(lBatch - lMean) > thr) {
            const uint32_t dir = lBatch > lMean ? 0u : 4u;
            const uint32_t len = stateIn & 3u;
            const uint32_t run = ((stateIn & 4u) == dir && len != 0u) ? len + 1u : 1u;
            if (run >= kCacheDetectRuns) {
                // Cut: the batch is the new mean with one sample of weight; var is kept.
                e.mean = m;
                e.n = kCacheResetSamples;
                return true;
            }
            state = dir | run;
        }
    }

    // Update: growth weight for the mean, plain weight for var.
    const float nInt = std::min(nc + S, cap);
    const float nNew = nInt + static_cast<float>(state) * 0.125f;
    const float w = std::min(1.0f, kCacheGrowth * S / nInt);
    const float wv = S / nInt;
    const float d = nc == 0.0f ? std::max(0.0f, m2 - lBatch * lBatch)
                               : std::max(0.0f, m2 - 2.0f * lMean * lBatch + lMean * lMean);
    e.mean = e.mean + (m - e.mean) * w;
    e.var = e.var + (d - e.var) * wv;
    e.n = nNew;
    return false;
}

GpuHistory cacheDisplayHistory(vec3 emission, const GpuCacheEntry& entry, float historyCap) {
    const float lumLe = pt::luminance(emission);
    const float lumX = pt::luminance(entry.mean);
    GpuHistory h{};
    h.mean = emission + entry.mean;
    const float lumSum = lumLe + lumX;
    h.lum2 = lumSum * lumSum + entry.var;
    h.n = std::min(std::floor(entry.n), historyCap);
    return h;
}

CacheReferenceResult checkCacheReference(uint32_t width, const std::vector<VisibilityTexel>& texels,
                                         const std::vector<GpuHistory>& history,
                                         const std::vector<vec3>* reference, vec3 analytic,
                                         uint32_t tile) {
    CacheReferenceResult r;
    const size_t n = texels.size();
    const size_t refSize = reference ? reference->size() : n;
    if (history.size() != n || refSize != n) {
        r.failure = fmt("size mismatch: %zu texels, %zu history, %zu reference", n,
                        history.size(), refSize);
        return r;
    }

    const bool analyticMode = reference == nullptr;
    uint64_t biasFailures = 0;
    size_t firstBias = n;
    double sumMean[3] = {0, 0, 0};
    double sumRef[3] = {0, 0, 0};
    std::vector<uint8_t> mask(n, 0);
    std::vector<double> lumShown(n, 0.0);
    std::vector<double> lumRef(n, 0.0);

    for (size_t i = 0; i < n; ++i) {
        if (!isCachePixel(texels[i]))
            continue;
        mask[i] = 1;
        ++r.hitPixels;
        const GpuHistory& h = history[i];
        if (showsCache(h))
            ++r.showing;
        lumShown[i] = static_cast<double>(pt::luminance(h.mean));
        for (int c = 0; c < 3; ++c)
            sumMean[c] += static_cast<double>(h.mean[c]);

        if (analyticMode) {
            // Per-pixel bias bound (|mean - analytic| <= 2% of analytic) and the z-test with the
            // effective count nEff = floor(n) (2g - 1) / g^2 (the growth weight's variance).
            const double lm = lumShown[i];
            const double g = static_cast<double>(kCacheGrowth);
            const double nEff = std::floor(static_cast<double>(h.n)) * (2.0 * g - 1.0) / (g * g);
            const double var = std::max(static_cast<double>(h.lum2) - lm * lm, 1e-12);
            const double zSigma = 5.0 * std::sqrt(var / nEff);
            bool biasBad = false;
            bool zBad = false;
            for (int c = 0; c < 3; ++c) {
                const double a = static_cast<double>(analytic[c]);
                const double dev = std::fabs(static_cast<double>(h.mean[c]) - a);
                // Written as "must be at most": NaN fails.
                if (!(dev <= 0.02 * a))
                    biasBad = true;
                if (!(dev <= zSigma + 1e-3 * a))
                    zBad = true;
            }
            if (biasBad) {
                ++biasFailures;
                if (firstBias == n)
                    firstBias = i;
            }
            if (zBad)
                ++r.failedZ;
        } else {
            const vec3 ref = (*reference)[i];
            lumRef[i] = static_cast<double>(pt::luminance(ref));
            for (int c = 0; c < 3; ++c)
                sumRef[c] += static_cast<double>(ref[c]);
        }
    }

    if (r.hitPixels == 0) {
        r.failure = "no hit pixels to compare";
        return r;
    }
    const double hits = static_cast<double>(r.hitPixels);
    const double showing = static_cast<double>(r.showing);

    if (analyticMode) {
        static const char* const kAnalyticChannel[3] = {"red", "green", "blue"};
        for (int c = 0; c < 3; ++c) {
            const double a = static_cast<double>(analytic[c]);
            r.bias[c] = (sumMean[c] / hits - a) / (a != 0.0 ? a : 1.0);
            if (!(std::fabs(r.bias[c]) <= kAnalyticMeanLimit))
                addFailure(r.failure,
                           fmt("%s image mean %+g of analytic (limit %g)", kAnalyticChannel[c],
                               r.bias[c], kAnalyticMeanLimit));
        }
        if (r.showing != r.hitPixels)
            addFailure(r.failure,
                       fmt("%llu of %llu hit pixels do not show the cache (analytic mode needs "
                           "all, n >= %g)",
                           static_cast<ull>(r.hitPixels - r.showing),
                           static_cast<ull>(r.hitPixels), static_cast<double>(kCacheShowSamples)));
        if (biasFailures > 0) {
            const GpuHistory& h = history[firstBias];
            addFailure(r.failure,
                       fmt("%llu hit pixels exceed the 2%% bias bound (first such pixel %zu: "
                           "mean (%g, %g, %g), n %g, analytic %g)",
                           static_cast<ull>(biasFailures), firstBias,
                           static_cast<double>(h.mean.x), static_cast<double>(h.mean.y),
                           static_cast<double>(h.mean.z), static_cast<double>(h.n),
                           static_cast<double>(analytic.x)));
        }
        if (!(static_cast<double>(r.failedZ) <= kAnalyticZFailFraction * hits))
            addFailure(r.failure,
                       fmt("%llu of %llu hit pixels (%.3f%%) fail the z-test (limit 0.1%%)",
                           static_cast<ull>(r.failedZ), static_cast<ull>(r.hitPixels),
                           100.0 * static_cast<double>(r.failedZ) / hits));
        return r;
    }

    if (!(showing >= kShowFraction * hits))
        addFailure(r.failure,
                   fmt("only %llu of %llu hit pixels (%.1f%%) show the cache (need 95%%)",
                       static_cast<ull>(r.showing), static_cast<ull>(r.hitPixels),
                       100.0 * showing / hits));
    static const char* const kChannel[3] = {"red", "green", "blue"};
    for (int c = 0; c < 3; ++c) {
        r.bias[c] = (sumMean[c] - sumRef[c]) / sumRef[c];
        if (!(std::fabs(r.bias[c]) <= 0.03))
            addFailure(r.failure, fmt("%s relative bias %g (limit 0.03)", kChannel[c], r.bias[c]));
    }
    if (width == 0 || n % width != 0) {
        r.tileRmse = kNaN;
        addFailure(r.failure, fmt("image of %zu pixels is not a multiple of width %u", n, width));
    } else {
        r.tileRmse = tileRelativeRmse(width, n / width, tile, mask, lumShown, lumRef);
        if (!(r.tileRmse <= kTileLimit))
            addFailure(r.failure,
                       fmt("%llux%llu tile RMSE %g (limit 0.05; NaN: no tile with half its pixels "
                           "hit, or non-finite values)",
                           static_cast<ull>(tile), static_cast<ull>(tile), r.tileRmse));
    }
    return r;
}

CacheRevisitResult checkCacheRevisit(uint32_t width, const std::vector<VisibilityTexel>& texels,
                                     const std::vector<GpuHistory>& before,
                                     const std::vector<GpuHistory>& after) {
    CacheRevisitResult r;
    const size_t n = texels.size();
    if (before.size() != n || after.size() != n) {
        r.failure = fmt("size mismatch: %zu texels, %zu before, %zu after", n, before.size(),
                        after.size());
        return r;
    }
    std::vector<uint8_t> mask(n, 0);
    std::vector<double> lumAfter(n, 0.0);
    std::vector<double> lumBefore(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        if (!isCachePixel(texels[i]))
            continue;
        mask[i] = 1;
        ++r.hitPixels;
        if (std::floor(after[i].n) >= kCacheSeedSamples)
            ++r.showing;
        lumAfter[i] = static_cast<double>(pt::luminance(after[i].mean));
        lumBefore[i] = static_cast<double>(pt::luminance(before[i].mean));
    }
    if (r.hitPixels == 0) {
        r.failure = "no hit pixels to compare";
        return r;
    }
    const double hits = static_cast<double>(r.hitPixels);
    if (!(static_cast<double>(r.showing) >= kShowFraction * hits))
        addFailure(r.failure,
                   fmt("only %llu of %llu hit pixels (%.1f%%) show the cache after the revisit "
                       "(need 95%%)",
                       static_cast<ull>(r.showing), static_cast<ull>(r.hitPixels),
                       100.0 * static_cast<double>(r.showing) / hits));
    if (width == 0 || n % width != 0) {
        r.tileRmse = kNaN;
        addFailure(r.failure, fmt("image of %zu pixels is not a multiple of width %u", n, width));
    } else {
        r.tileRmse = tileRelativeRmse(width, n / width, kRevisitTile, mask, lumAfter, lumBefore);
        if (!(r.tileRmse <= kTileLimit))
            addFailure(r.failure,
                       fmt("8x8 tile RMSE of the revisit against the converged view %g (limit "
                           "0.05; NaN: no tile with half its pixels hit, or non-finite values)",
                           r.tileRmse));
    }
    return r;
}

CacheShadowResult checkCacheShadow(const std::vector<GpuHistory>& history,
                                   const std::vector<vec3>& reference,
                                   const std::vector<uint8_t>& floor,
                                   const std::vector<uint8_t>& shadowBefore,
                                   const std::vector<uint8_t>& shadowAfter) {
    CacheShadowResult r;
    const size_t n = history.size();
    if (reference.size() != n || floor.size() != n || shadowBefore.size() != n ||
        shadowAfter.size() != n) {
        r.failure = fmt("size mismatch: %zu history, %zu reference, %zu floor, %zu / %zu shadow",
                        n, reference.size(), floor.size(), shadowBefore.size(),
                        shadowAfter.size());
        return r;
    }
    // Regions: 0 nowLit (shadowed -> lit), 1 nowShadowed (lit -> shadowed), 2 lit (both 0),
    // 3 shadowed (both 1).
    static const char* const kRegion[4] = {"nowLit", "nowShadowed", "lit", "shadowed"};
    double sumShown[4] = {0, 0, 0, 0};
    double sumRef[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < n; ++i) {
        if (!floor[i])
            continue;
        const bool before = shadowBefore[i] != 0;
        const bool after = shadowAfter[i] != 0;
        int region = 0;
        if (before && !after)
            region = 0;
        else if (!before && after)
            region = 1;
        else
            region = before ? 3 : 2;
        ++r.regionPixels[region];
        sumShown[region] += static_cast<double>(pt::luminance(history[i].mean));
        sumRef[region] += static_cast<double>(pt::luminance(reference[i]));
    }
    for (int k = 0; k < 4; ++k) {
        if (r.regionPixels[k] < kRegionMinPixels)
            continue;
        const double cnt = static_cast<double>(r.regionPixels[k]);
        const double meanShown = sumShown[k] / cnt;
        const double meanRef = sumRef[k] / cnt;
        r.relError[k] = (meanShown - meanRef) / meanRef;
        if (!(std::fabs(r.relError[k]) <= 0.10))
            addFailure(r.failure,
                       fmt("%s: mean luminance error %+g (limit 0.10, %llu pixels)", kRegion[k],
                           r.relError[k], static_cast<ull>(r.regionPixels[k])));
    }
    if (r.regionPixels[0] < kRegionMinPixels)
        addFailure(r.failure, fmt("only %llu pixels became lit (need 64)",
                                  static_cast<ull>(r.regionPixels[0])));
    if (r.regionPixels[1] < kRegionMinPixels)
        addFailure(r.failure, fmt("only %llu pixels became shadowed (need 64)",
                                  static_cast<ull>(r.regionPixels[1])));
    return r;
}

double relativeNoise(const std::vector<VisibilityTexel>& texels, const std::vector<vec3>& a,
                     const std::vector<vec3>& b) {
    const size_t n = texels.size();
    if (a.size() != n || b.size() != n)
        return kNaN;
    double sumSq = 0.0;
    double sumLum = 0.0;
    uint64_t hits = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isCachePixel(texels[i]))
            continue;
        ++hits;
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(a[i][c]) - static_cast<double>(b[i][c]);
            sumSq += d * d;
        }
        const vec3 mid = (a[i] + b[i]) * 0.5f;
        sumLum += static_cast<double>(pt::luminance(mid));
    }
    if (hits == 0)
        return kNaN;
    const double count = static_cast<double>(hits);
    // sqrt(mean over pixels and channels of (a - b)^2 / 2) / mean luminance of the average.
    return std::sqrt(sumSq / (2.0 * 3.0 * count)) / (sumLum / count);
}

double relativeRmse(const std::vector<VisibilityTexel>& texels, const std::vector<vec3>& image,
                    const std::vector<vec3>& reference) {
    const size_t n = texels.size();
    if (image.size() != n || reference.size() != n)
        return kNaN;
    double sumSq = 0.0;
    double sumLum = 0.0;
    uint64_t hits = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!isCachePixel(texels[i]))
            continue;
        ++hits;
        for (int c = 0; c < 3; ++c) {
            const double d = static_cast<double>(image[i][c]) - static_cast<double>(reference[i][c]);
            sumSq += d * d;
        }
        sumLum += static_cast<double>(pt::luminance(reference[i]));
    }
    if (hits == 0)
        return kNaN;
    const double count = static_cast<double>(hits);
    return std::sqrt(sumSq / (3.0 * count)) / (sumLum / count);
}

} // namespace tv
