#pragma once
// Temporal reuse of path-tracing history (M5, docs/PLAN.md §3.2 step 6): which pixels of the
// previous frame a pixel of this frame may take its history from. C++ reference of
// shaders/common/reproject.glsl (names prefixed `tv`, same operation order, `precise`), used by
// tests and by the temporal check. Part of tv_scene (-ffp-contract=off). Pure C++.
//
// The rule (pathtrace.comp, per pixel (px, py) of this frame `cur`, previous frame `prev`):
//   - kPtResetHistory, or !kPtHavePrev: no history (n = 0).
//   - this pixel missed (sky): with kPtSameCamera, the same pixel's history if that texel also
//     missed; otherwise none (the sky is deterministic, so this only matters for the reference
//     comparison, which keeps the camera still).
//   - this pixel hit with face 0 (camera inside a voxel): none.
//   - this pixel hit voxel x with face normal nf at p = hitPoint(cur, px, py, t):
//       tol = reprojectTolerance(cur, p)
//       coarse = pixelFootprint(cur, length(p - cur.cameraPosition)) >= 1
//       kPtSameCamera: taps = {(px, py) weight 1}
//       otherwise: projectToPixel(prev, p, q) (none if it fails); q += prev.jitter -
//         cur.jitter (the GPU's tvJitterCorrection: history lives at unjittered pixel
//         centres; 0 whenever TAA is off, as in every CPU check); none unless
//         insidePrevFrame(prev, q); taps = bilinearTaps(prev, q)
//       each tap is kept if tapAccepted(prev, prevTexel(tap), tap, nf, p, tol, coarse, cls, ...),
//         cls = this pixel's surface class (texelClass: pt::surfaceClass of its hit, M10/M13b);
//       wAll = sum of all taps' weights, wKept = sum of kept taps' weights;
//       none unless wKept > 0 and wKept >= kReprojectMinWeight * wAll (the taps nearest q
//       must agree: a pixel whose own ray was blocked must not borrow a neighbour's history
//       across a silhouette); otherwise with weights renormalised over the kept taps
//       (w / wKept): mean = sum w * mean_i, lum2 = sum w * lum2_i,
//       n = min(sum w * n_i, historyCap); then, unless kPtSameCamera (water, glass and
//       mirrors are view dependent: their reflection and refraction move with the camera, so
//       their history is short): n = min(n, kWaterHistoryCap) for class 1 (water, M10) and
//       class 3 (sharp: glass, or specular with roughness < 0.35, M13b), n = min(n,
//       kGlossyHistoryCap) for class 2 (glossy specular).
// "Same surface" is therefore decided geometrically: the previous pixel saw a face whose plane
// distance to p is within tol. At 2.5 mm per voxel a pixel covers many voxels at distance, so
// requiring the identical voxel would reject almost all history on any motion. The distance
// is measured along nf (point to plane), not in 3D: at grazing angles a neighbouring pixel's
// hit point is fp / cos(theta) away in the plane while still being the same surface. When a
// pixel covers a voxel or more (coarse), columns narrower than a pixel make the visible face
// flip between top and side within the pixel, so any face not opposing nf is accepted.

//
// Moving voxel objects (M8, voxel/object.hpp). `instances` below is the frame's GpuInstance
// array (slot s at index s; persistent slots, so the previous frame's texels name the same
// objects). For a pixel whose hit is object instance k = slot + 1 (local voxel x, local face
// normal nf, local hit point pL = transformPoint(W2O, cameraPosition) +
// transformVector(W2O, dir0) * t, W2O = instances[slot].worldToObject; world point p =
// hitPoint(cur, px, py, t) for tol and coarse as above):
//   - kPtSameCamera and !(flags & kInstanceMoved): taps = {(px, py) weight 1}; otherwise
//     pPrev = transformPoint(prevObjectToWorld, pL) is projected into prev (with the jitter
//     correction) instead of p, and the bilinear taps are taken as above.
//   - a tap is kept iff prevTexel's instance == k, its face code equals nf's (or, coarse, its
//     local normal satisfies dot(nPrev, nf) >= 0), and its local hit point
//     qL = transformPoint(prevWorldToObject, hitPoint(prev, x, y, prev t)) satisfies
//     k * |dot(qL - pL, nf)| <= tol (k = the instance's scale; the world distance, so the
//     same tolerance as at k = 1).
// A world pixel (instance 0) keeps a tap only if the tap's texel is a world hit (instance 0)
// and passes the test above, so history never crosses between the world and an object (a
// surface an object uncovers starts over). Object pixels' history is otherwise reused like
// the world's; the matrices are those of the current frame's instance record.
#include <cstdint>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "voxel/lod.hpp"

namespace tv {

inline constexpr float kReprojectDistance = 1.5f;  // tolerance in voxels or pixel footprints
inline constexpr float kReprojectMinWeight = 0.5f; // kept bilinear weight / total weight
// M10: history count of a water pixel is capped at this unless the camera did not move
// (kPtSameCamera); see the rule above. GLSL: TV_WATER_HISTORY_CAP (reproject.glsl).
inline constexpr float kWaterHistoryCap = 4.0f;
// M13b: history count cap of a glossy (class 2) pixel unless kPtSameCamera. GLSL:
// TV_GLOSSY_HISTORY_CAP. Class 1 and 3 pixels use kWaterHistoryCap.
inline constexpr float kGlossyHistoryCap = 8.0f;

// cur.cameraPosition + cameraRay(cur, px, py).direction * t (precise, in this order).
vec3 hitPoint(const FrameUniforms& frame, uint32_t px, uint32_t py, float t);

// Inverse of the camera ray: the continuous pixel coordinate (x, y) at which `p` is seen, with
// pixel (i, j)'s ray (including this frame's jitter) at exactly (i, j):
//   v = p - cameraPosition; z = dot(v, forward); false if !(z > 1e-4)
//   ndcX = dot(v, right) / (z * (tanHalfFovY * aspect)); ndcY = dot(v, up) / (z * tanHalfFovY)
//   x = ((ndcX + 1) * 0.5) * width - 0.5 - jitterX
//   y = ((1 - ndcY) * 0.5) * height - 0.5 - jitterY
// (Up to float rounding; dot(a, b) = (a.x * b.x + a.y * b.y) + a.z * b.z.)
bool projectToPixel(const FrameUniforms& frame, vec3 p, vec2& pixel);
// Same for a direction (a point at infinity): v = dir, no position subtracted.
bool projectDirectionToPixel(const FrameUniforms& frame, vec3 dir, vec2& pixel);

// World size of one pixel at distance d from the camera, in voxels:
// 2 * tanHalfFovY * d * invHeight.
float pixelFootprint(const FrameUniforms& frame, float distance);
// kReprojectDistance * max(1, pixelFootprint(frame, length(p - cameraPosition))).
float reprojectTolerance(const FrameUniforms& frame, vec3 p);

struct ReprojectTap {
    int32_t x = 0, y = 0;
    float weight = 0.0f;
};
// Bilinear taps around continuous pixel coordinate q: i = floor(q.x), j = floor(q.y),
// f = q - (i, j); taps (i, j) (1-fx)(1-fy), (i+1, j) fx(1-fy), (i, j+1) (1-fx)fy,
// (i+1, j+1) fx fy, in that order, keeping those inside [0, width) x [0, height) with weight
// > 0. Returns the count (0..4); weights are not renormalised.
uint32_t bilinearTaps(const FrameUniforms& frame, vec2 q, ReprojectTap taps[4]);

// q lies inside the frame's image: -0.5 <= q.x < width - 0.5 and -0.5 <= q.y < height - 0.5
// (false for NaN). The same predicate decides "in view of the previous camera" in the
// temporal check.
bool insidePrevFrame(const FrameUniforms& frame, vec2 q);

// A previous texel is the same surface as this pixel's hit (face normal nf, point p) when it
// hit with face != 0, and
//   !coarse: its face code equals this pixel's (normal equal to nf);
//   coarse:  dot(nPrev, nf) >= 0 (integer face normals, so exact);
// and its hit point q = hitPoint(prev, x, y, prevTexel t) satisfies |dot(q - p, nf)| <= tol
// (point-to-plane distance; dot as in projectToPixel).
// M10/M13b: the tap's surface class must equal the pixel's (`cls`, texelClass of the pixel's
// hit): the class of the tap is texelClass(prev, prevTexel, materials, prevRecords), with
// prev.waterMaterial (the previous frame's water material) and the previous frame's LodRecords.
// A water pixel never takes ground history and ground never takes water history, even where the
// water level moved by a voxel; likewise a mirror never feeds a diffuse pixel. With `materials`
// null only water is told apart (class 1 vs 0: the M10 rule). `cls` is a bool-compatible
// uint32_t (false = 0 = diffuse, true = 1 = water).
bool tapAccepted(const FrameUniforms& prev, const VisibilityTexel& prevTexel, int32_t x,
                 int32_t y, ivec3 nf, vec3 p, float tol, bool coarse, uint32_t cls,
                 const GpuMaterial* materials = nullptr,
                 const voxel::LodRecord* prevRecords = nullptr);
// Surface class of a visibility texel (pt::surfaceClass of its surface, 0 diffuse, 1 water,
// 2 glossy, 3 sharp; 0 for a miss and for a face-0 texel's material as stored). `records` are
// the texel's frame's LodRecords (read at lodLevel > 0; null: class 0 there), `materials` null:
// water or diffuse only.
uint32_t texelClass(const FrameUniforms& frame, const VisibilityTexel& texel,
                    const GpuMaterial* materials, const voxel::LodRecord* records);
// M8: tapAccepted is the world pixel's rule and also requires the tap's texel to have
// instance 0. For an object pixel (instance k = slot + 1, local face normal nf, local hit
// point pL; `inst` = the current frame's instances[slot]) the object rule at the top of this
// file: instance equal, face test on the local normals, plane test with
// qL = transformPoint(inst.prevWorldToObject, hitPoint(prev, x, y, t)) (voxel::transformPoint
// order; GpuInstance rows = voxel::Mat3x4).
bool tapAcceptedObject(const FrameUniforms& prev, const VisibilityTexel& prevTexel, int32_t x,
                       int32_t y, uint32_t instance, ivec3 nf, vec3 pL, float tol, bool coarse,
                       const GpuInstance& inst, uint32_t cls = 0,
                       const GpuMaterial* materials = nullptr,
                       const voxel::LodRecord* prevRecords = nullptr);
// (M13b: with `materials` non-null the tap's class must also equal `cls`.)

// TAA sub-pixel jitter for frame number f: i = f % 16 + 1;
// (halton(i, 2) - 0.5, halton(i, 3) - 0.5), halton(i, b) = radical inverse of i in base b.
vec2 haltonJitter(uint64_t frameNumber);

} // namespace tv
