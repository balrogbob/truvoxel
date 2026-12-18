#include "render/denoise.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <sstream>

#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "render/reprojection.hpp"
#include "voxel/raycast.hpp"

namespace tv {
namespace {

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

} // namespace

double TemporalCheckResult::retainedFraction() const {
    return visibleBefore == 0 ? 1.0 : static_cast<double>(retained) / static_cast<double>(visibleBefore);
}

double TemporalCheckResult::resetFraction() const {
    return notVisibleBefore == 0 ? 1.0
                                 : static_cast<double>(reset) / static_cast<double>(notVisibleBefore);
}

bool TemporalCheckResult::passed() const {
    // Written as "must be at least": NaN fractions fail.
    return retainedFraction() >= 0.97 && resetFraction() >= 0.95 && visibleBefore * 2 >= hitPixels;
}

TemporalCheckResult checkTemporalReuse(const voxel::VoxelTree& tree, const FrameUniforms& prev,
                                       const FrameUniforms& cur, const VisibilityTexel* curTexels,
                                       const float* historyN) {
    TemporalCheckResult r;
    for (uint32_t py = 0; py < cur.height; ++py) {
        for (uint32_t px = 0; px < cur.width; ++px) {
            const size_t i = static_cast<size_t>(py) * cur.width + px;
            const DecodedVisibility d = unpackVisibility(curTexels[i]);
            if (!d.hit || d.normal == ivec3{0, 0, 0})
                continue;
            ++r.hitPixels;

            const vec3 p = hitPoint(cur, px, py, d.t);
            const vec3 nf{static_cast<float>(d.normal.x), static_cast<float>(d.normal.y),
                          static_cast<float>(d.normal.z)};

            // In view of the previous camera, front facing to it, and not occluded.
            vec2 q{};
            bool inView = projectToPixel(prev, p, q) && insidePrevFrame(prev, q);
            inView = inView && dot(prev.cameraPosition - p, nf) > 0.0f;
            bool occluded = !inView;
            bool ambiguous = false;
            if (inView) {
                // Ray from the previous camera to just outside the face. A hit within tol of P is
                // a sub-pixel occluder (the reuse rule treats it as the same surface): ambiguous.
                // A hit farther away is a real occluder: occluded.
                const vec3 outside = p + nf * 0.05f;
                const vec3 dir = outside - prev.cameraPosition;
                const voxel::RayHit hit =
                    voxel::raycast(tree, voxel::Ray{prev.cameraPosition, dir}, 1.0f - 1e-4f);
                if (hit.hit) {
                    const vec3 hp = prev.cameraPosition + dir * hit.t;
                    const float tol = reprojectTolerance(cur, p);
                    const vec3 diff = hp - p;
                    if (std::sqrt(dot(diff, diff)) <= tol)
                        ambiguous = true;
                    else
                        occluded = true;
                }
            }

            if (ambiguous) {
                ++r.ambiguous;
                continue;
            }

            // NaN counts as neither retained nor reset.
            const float n = historyN[i];
            if (!occluded) {
                ++r.visibleBefore;
                if (n > 1.5f)
                    ++r.retained;
            } else {
                ++r.notVisibleBefore;
                if (n < 1.5f)
                    ++r.reset;
            }
        }
    }
    return r;
}

bool DenoiseCheckResult::passed() const {
    // Each comparison is written so that NaN fails.
    return nonFinite == 0 && rmseDenoised <= ratioLimit * rmseRaw && std::fabs(bias[0]) <= 0.03 &&
           std::fabs(bias[1]) <= 0.03 && std::fabs(bias[2]) <= 0.03;
}

DenoiseCheckResult checkDenoised(const PtImage& reference, const std::vector<vec3>& raw,
                                 const std::vector<vec3>& denoised, double ratioLimit) {
    DenoiseCheckResult r;
    r.ratioLimit = ratioLimit;
    const size_t count = reference.mean.size();
    if (raw.size() != count || denoised.size() != count) {
        r.rmseRaw = kNaN;
        r.rmseDenoised = kNaN;
        r.bias[0] = r.bias[1] = r.bias[2] = kNaN;
        r.failure = "image sizes differ from the reference";
        return r;
    }

    for (const std::vector<vec3>* image : {&raw, &denoised}) {
        for (const vec3& v : *image) {
            for (const float c : {v.x, v.y, v.z}) {
                if (!std::isfinite(c))
                    ++r.nonFinite;
            }
        }
    }

    double sumSqRaw = 0.0, sumSqDen = 0.0, sumLumRef = 0.0;
    double sumRef[3] = {0, 0, 0}, sumDen[3] = {0, 0, 0};
    uint64_t pixels = 0;
    for (size_t i = 0; i < count; ++i) {
        const vec3& ref = reference.mean[i];
        if (!std::isfinite(ref.x) || !std::isfinite(ref.y) || !std::isfinite(ref.z))
            continue;
        ++pixels;
        const vec3& a = raw[i];
        const vec3& b = denoised[i];
        const double ref3[3] = {ref.x, ref.y, ref.z};
        const double raw3[3] = {a.x, a.y, a.z};
        const double den3[3] = {b.x, b.y, b.z};
        for (int c = 0; c < 3; ++c) {
            const double dr = raw3[c] - ref3[c];
            const double dd = den3[c] - ref3[c];
            sumSqRaw += dr * dr;
            sumSqDen += dd * dd;
            sumRef[c] += ref3[c];
            sumDen[c] += den3[c];
        }
        sumLumRef += static_cast<double>(pt::luminance(ref));
    }

    if (pixels == 0) {
        r.rmseRaw = kNaN;
        r.rmseDenoised = kNaN;
        r.bias[0] = r.bias[1] = r.bias[2] = kNaN;
        r.failure = "no finite reference pixels";
        return r;
    }

    const double m = static_cast<double>(pixels);
    const double meanLum = std::max(sumLumRef / m, 1e-6);
    r.rmseRaw = std::sqrt(sumSqRaw / (3.0 * m)) / meanLum;
    r.rmseDenoised = std::sqrt(sumSqDen / (3.0 * m)) / meanLum;
    for (int c = 0; c < 3; ++c) {
        const double meanRef = sumRef[c] / m;
        r.bias[c] = (sumDen[c] / m - meanRef) / std::max(meanRef, 1e-6);
    }

    std::ostringstream why;
    if (r.nonFinite > 0)
        why << r.nonFinite << " non-finite values; ";
    if (!(r.rmseDenoised <= r.ratioLimit * r.rmseRaw))
        why << "denoised rmse " << r.rmseDenoised << " > " << r.ratioLimit << " * raw rmse "
            << r.rmseRaw << "; ";
    for (int c = 0; c < 3; ++c) {
        if (!(std::fabs(r.bias[c]) <= 0.03))
            why << "bias[" << c << "] = " << r.bias[c] << "; ";
    }
    r.failure = why.str();
    return r;
}

} // namespace tv
