#pragma once
// M5 denoiser (SVGF-style, docs/PLAN.md §3.2 step 6) and TAA: what each shader computes, plus
// the CPU checks of the result. The shaders are shaders/denoise_prep.comp, atrous.comp,
// remodulate.comp and taa.comp (8x8 workgroups, push constants DenoisePush / TaaPush in
// gpu_types.hpp). Part of tv_scene. Pure C++.
//
// Notation per pixel: texel = visibility texel; hit = it hit with face != 0; Le, albedo = its
// material's emission and albedo; ns = shading normal (pt::shadingNormal of the texel);
// P = hitPoint(frame, px, py, t); fp = pixelFootprint(frame, |P - cameraPosition|);
// lum = pt::luminance. Non-hit pixels ("sky") are never filtered and never used as taps.
// Water (M10, pt_common.hpp "Water (M10)"): a water pixel uses albedo vec3(1) in the demodulation,
// the remodulation and the variance, is passed through by atrous.comp (never filtered), and
// takes only same-class taps (water or not) in denoise_prep's fresh-history bilateral and in
// taa.comp's colour box. Taps of the other class are never used (water edge stop).
// Specular materials (M13b, pt_common.hpp "Surface class"): the water flag generalises to the
// surface class (pt::surfaceClass; GLSL tvVisClass): 0 diffuse, 1 water, 2 glossy, 3 sharp. Classes
// 1 and 3 demodulate / remodulate with albedo vec3(1) (their illumination is the whole radiance);
// 0 and 2 use S.albedo. atrous passes classes 1 and 3 through and filters 0 and 2 with same-class
// taps only; denoise_prep's bilateral and taa's colour box take same-class taps only.
//
// denoise_prep.comp: reads GpuHistory h (this frame's), writes RGBA32F (illum, var):
//   sky: (0, 0, 0, -1)
//   illum = max(0, (h.mean - Le) / max(albedo, 0.001))       (per channel: demodulated)
//   if h.n >= 4: var = max(0, h.lum2 - lum(h.mean)^2) / h.n / max(lum(albedo), 0.001)^2
//                (variance of the mean, in illumination units: it shrinks as history grows,
//                 so the filter fades out on converged pixels)
//   else (fresh history, after a reset or disocclusion): a bilateral spatial estimate over
//         the 7x7 neighbourhood of hit pixels with the same face normal, each tap q weighted
//         by the a-trous edge weights of the centre p, w = wn * wp (step 1, below):
//         m1, m2 = sum w lum(illum_q) / sum w, sum w lum(illum_q)^2 / sum w;
//         var = max(0, m2 - m1^2) / 4. This is the spread of the per-pixel means, which
//         includes real shading structure, so it is scaled down (by the 1/n of the n >= 4
//         branch at n = 4). It must not make the image worse than the raw estimate:
//         gpu_denoise_terrain_fresh (--denoise-check 1, history n = 3) requires ratio <= 1.0
//         (measured: unweighted 1.28, weighted 1.20, weighted 3x3 1.13, weighted / 4 0.91).
//
// atrous.comp (iterations k = 0 .. denoiseIterations-1, step = 1 << k), input -> output,
// both RGBA32F (illum, var). For hit pixel p:
//   varBlur = 3x3 Gaussian (1/4, 1/2, 1/4 separable) of var over hit neighbours (weights
//             renormalised; the centre always counts)
//   for the 5x5 taps q = p + step * (i, j), i, j in -2..2, inside the image and hit:
//     h = kernel(i) * kernel(j), kernel = (1/16, 1/4, 3/8, 1/4, 1/16)
//     wn = max(0, dot(ns_p, ns_q))^128
//     wp = exp(-|dot(ns_p, P_q - P_p)| / (fp_p * step + 1e-3))     (distance off p's plane)
//     wl = exp(-|lum(illum_p) - lum(illum_q)| / (4 * sqrt(varBlur) + 1e-4))
//     w = h * wn * wp * wl          (the centre tap has wn = wp = wl = 1)
//   The luminance stop down-weights bright outliers of skewed low-spp noise, so the filtered
//   mean drifts below the true mean by about 1-2% on the box scene at 6 spp (multiplier 2:
//   -2.8%, 4: -1.3%, 8: -0.05% but worse RMSE on terrain). Kept at 4; within the 3% limit.
//   illum' = sum w illum_q / sum w;  var' = sum w^2 var_q / (sum w)^2
//   sky pixels are copied through unchanged.
//
// remodulate.comp: input RGBA32F (illum, var) -> output RGBA16F colour:
//   hit: Le + albedo * illum; face 0: 0; sky: pt::primaryMissRadiance(frame,
//   normalize(cameraRay direction))
//   With denoising off the renderer skips prep/atrous/remodulate and uses pathtrace's output.
//
// taa.comp: current colour c (RGBA16F) -> hdr, history buffers per pixel (packed half4):
//   without kTaaHavePrev: out = c
//   otherwise: q = projectToPixel(prev, P) for a hit, projectDirectionToPixel(prev, ray dir)
//     for sky, plus (prev.jitter - cur.jitter) (the history is an average over jittered
//     frames, so it lives at unjittered pixel centres: q = pixel for a still camera; without
//     this term the history was read up to a pixel off every frame and the image swam); if
//     that fails or q lies outside [-0.5, width - 0.5] x [-0.5, height - 0.5]:
//     out = c; else
//     hist = bilinear sample of historyIn at q (taps clamped to the image; a tap with weight
//       0 is skipped, not multiplied, so a non-finite texel can never spread)
//     lo, hi = per-channel min/max of the 3x3 neighbourhood of c in YCoCg
//     hist' = YCoCg->RGB(clamp(RGB->YCoCg(hist), lo, hi))
//     out = mix(hist', c, 0.1)
//   write tvHalfSafe(out) to `output` and to historyOut. YCoCg: Y = r/4 + g/2 + b/4, Co = r/2 - b/2,
//   Cg = -r/4 + g/2 - b/4.
//
// Half-precision stores (all M5 shaders and pathtrace.comp): every value written to an
// RGBA16F image or packed into half (TAA history) is tvHalfSafe(c): per channel, 0 if not
// finite, else clamp(c, 0, 65504). The sun disk's radiance (sunIrradiance / (2 pi (1 - cos r)))
// exceeds the half range at small --sun-size values (about 2.4e5 at 0.115 degrees), and where
// the driver converts it to inf (implementation-defined; lavapipe saturates instead) an inf
// would turn into NaN in the YCoCg conversion and spread through the bilinear history. (Defined in shaders/common/pt_common.glsl.)
#include <cstdint>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "render/path_reference.hpp"
#include "voxel/tree_view.hpp"

namespace tv {

inline constexpr uint32_t kDenoiseIterations = 5;
inline constexpr float kTaaBlend = 0.1f;

// --- Checks ---------------------------------------------------------------------------------

// Temporal reuse after a camera move (app --temporal-check). For every pixel of the new frame
// `cur` whose texel hit with face != 0 at P = hitPoint(cur, px, py, t), with
// tol = reprojectTolerance(cur, P) and the probe ray from prev.cameraPosition towards
// P' = P + nf * 0.05 (just outside the face), tMax 1 - 1e-4:
//   occluded (expect reset): projectToPixel(prev, P, q) fails or !insidePrevFrame(prev, q), or
//     the face does not face the previous camera (dot(prev.cameraPosition - P, nf) <= 0), or
//     the probe hits a voxel whose hit point is farther than tol from P;
//   ambiguous (not counted): the probe hits a voxel within tol of P (a sub-pixel occluder:
//     the reuse rule treats it as the same surface by design);
//   visibleBefore (expect retained): otherwise (in frame, front facing, probe misses).
// historyN[i] is the GpuHistory n of pixel i after the new frame (one sample added).
// retained: visibleBefore and n > 1.5; reset: occluded and n < 1.5.
struct TemporalCheckResult {
    uint64_t hitPixels = 0;
    uint64_t visibleBefore = 0;
    uint64_t retained = 0;
    uint64_t notVisibleBefore = 0; // occluded: disoccluded or newly in view
    uint64_t reset = 0;
    uint64_t ambiguous = 0;        // excluded from both fractions; logged
    double retainedFraction() const;  // retained / visibleBefore (1 if none)
    double resetFraction() const;     // reset / notVisibleBefore (1 if none)
    // retainedFraction >= 0.97, resetFraction >= 0.95, visibleBefore >= hitPixels / 2.
    bool passed() const;
};
TemporalCheckResult checkTemporalReuse(voxel::TreeView tree, const FrameUniforms& prev,
                                       const FrameUniforms& cur, const VisibilityTexel* curTexels,
                                       const float* historyN);

// Denoiser quality against a converged reference (app --denoise-check). Over pixels where
// the reference is finite: relative RMSE = sqrt(mean over pixels and channels of (img -
// ref)^2) / mean of luminance(ref); bias[c] = (mean img_c - mean ref_c) / max(mean ref_c, 1e-6).
// Non-finite values in raw or denoised fail.
struct DenoiseCheckResult {
    double rmseRaw = 0.0;      // the undenoised estimate (history mean) vs the reference
    double rmseDenoised = 0.0;
    double bias[3] = {0, 0, 0}; // of the denoised image
    uint32_t nonFinite = 0;
    std::string failure;       // empty if passed
    double ratioLimit = 0.6;   // --denoise-check-ratio
    // nonFinite == 0, rmseDenoised <= ratioLimit * rmseRaw and every |bias| <= 0.03 (NaN
    // fails). The ratio is per scene: 0.6 where the raw error is noise (box, lights); terrain
    // has sub-pixel shading structure from per-voxel smooth normals that no edge-stopping
    // filter may blur away, so its test only requires 0.9 ("helps, does no harm"), and the
    // fresh-history test (n = 3) requires 1.0.
    bool passed() const;
};
DenoiseCheckResult checkDenoised(const PtImage& reference, const std::vector<vec3>& raw,
                                 const std::vector<vec3>& denoised, double ratioLimit = 0.6);

} // namespace tv
