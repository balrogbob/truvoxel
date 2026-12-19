#pragma once
// Path-tracing building blocks shared by the GPU path tracer (shaders/pathtrace.comp, through
// the line-for-line GLSL mirror shaders/common/pt_common.glsl, names prefixed `tv`) and the
// CPU reference renderer (render/path_reference.hpp). Part of tv_scene (built with
// -ffp-contract=off). Pure C++, no Vulkan.
//
// The estimator (one sample of pixel (px, py); both implementations follow it step for step,
// so a converged GPU image must match the CPU reference within Monte Carlo noise):
//
//   rng = rngForSample(px, py, sampleIndex, frame.seed); L = 0; beta = 1
//   dir0 = cameraRay(frame, px, py).direction (as primary.comp traces it)
//   first hit = the visibility texel (GPU) / voxel::raycast(tree, cameraRay, +inf) (CPU)
//   miss            -> L = primaryMissRadiance(frame, normalize(dir0)); done
//   hit, face == 0  -> L = 0 (camera inside a solid voxel); done
//   x = hit cell's min corner, e = its lodLevel (s = 1 << e; M7, below), ng = face normal,
//   S = surface of the hit (Surface below: the material's, or the LOD cell's blended record),
//   sn = S.storedNormal, p = cameraPosition + dir0 * t
//   L += S.emission                                        (light seen directly)
//   for each bounce (a water event is not one, see "Water (M10)"): break once maxBounces cosine
//   bounces are done, or after kWaterEventCap water events:
//     draw exactly 9 numbers in this order (always all 9, used or not):
//       s0 s1 (sun cone)  l0 l1 (light select, alias)  l2 (face)  l3 l4 (point)  b0 b1 (bounce)
//     albedo = S.albedo; ns = shadingNormal(sn, ng); o = offsetFromFace(x, ng, p, s)
//     Sun NEE (no MIS; the sun disk is never added to escaped bounce rays):
//       if any(sunRadiance > 0):
//         l = sampleCone(sunDirection, sunCosAngle, s0, s1)
//         if dot(l, ng) > 0 and dot(l, ns) > 0 and the ray (o, l) hits nothing (tMax TV_FAR):
//           L += beta * albedo / pi * sunRadiance * dot(l, ns) / conePdf(sunCosAngle)
//     Emissive NEE (MIS, power heuristic):
//       if lightCount > 0:
//         j = aliasSelect(l0, l1); v = light j's voxel, Le = emission[light j's material]
//         if v is not inside cell (x, s) and sampleVoxelLight(v, o, l2, l3, l4, q, nl, pdfArea):
//           d = q - o; dist2 = dot(d, d); l = d / sqrt(dist2)
//           cosL = -dot(l, nl); cosS = dot(l, ns)
//           if cosL > 0 and dot(l, ng) > 0 and cosS > 0:
//             pdfLight = luminance(Le) / lightTotalPower * pdfArea * dist2 / cosL
//             trace (o, d) with tMax = 1 + 1e-3 (t in units of d); visible iff the world hit
//             (instance 0) y has cell (y, 1 << ey) containing v, where ey = 0 (the voxel itself)
//             or the detail floor is on (minCell > 1; see "Detail floor" below). Without the
//             floor a light inside a collapsed cell (ey > 0) is reached by bounces only.
//             if visible: L += beta * albedo / pi * Le * cosS / pdfLight * w, where
//                 w = misPower(pdfLight, cosS / pi) at ey = 0, and w = 1 at ey > 0 (floor only)
//     Bounce:
//       wi = sampleCosineHemisphere(ns, b0, b1)
//       if dot(wi, ng) <= 0: stop
//       beta *= albedo
//       trace (o, wi) with tMax TV_FAR (wi is unit, so t is a distance in voxels)
//       miss            -> L += beta * skyRadiance(frame, wi); stop
//       hit, face == 0  -> stop
//       hit cell y (lodLevel ey), face ny, surface S2, Le2 = S2.emission:
//         ey == 0 (a voxel): as M4:
//           nF = facingFaceCount(y, o); cosL = -dot(wi, ny); dist2 = t * t
//           if luminance(Le2) > 0 and lightCount > 0 and nF > 0 and cosL > 0:
//             pdfLight = luminance(Le2) / lightTotalPower * (1 / nF) * dist2 / cosL
//             L += beta * Le2 * misPower(dot(wi, ns) / pi, pdfLight)
//         ey > 0, minCell > 1 and lightCount > 0 (a collapsed emissive cell under the detail
//           floor, reached by NEE, see "Detail floor"): weight 0, nothing added
//         ey > 0 otherwise (a collapsed cell, NEE never counts it, so weight 1):
//           if luminance(Le2) > 0 and -dot(wi, ny) > 0: L += beta * Le2
//         x = y, e = ey, ng = ny, S = S2, sn = S2.storedNormal, p = o + wi * t
//   A sample with any non-finite or negative component is replaced by 0 (every return path,
//   including the primary miss and the camera-inside case).
//   maxBounces == 0 therefore shows only emission and the primary sky: no direct light.
//
// Level of detail (M7, voxel/lod.hpp): every trace above uses the frame's LodView, so hits
// are cells, whose surface is the blend of the voxels visible in them (lod.hpp, Appearance);
// "cell (x, s) contains v" is x <= v < x + s on every axis. Light sampling stays per voxel.
// The combined estimator is still unbiased for the simplified scene: a direction that
// reaches a light voxel at level 0 is weighted by MIS as before, one that reaches an emissive
// collapsed cell only by the bounce (weight 1, NEE reports it occluded). With LOD off every
// cell is a voxel (s = 1, e = 0) and this is the M4 estimator bit for bit.
//
// Detail floor (M13c, LodView::minCell m >= 2, lod.hpp): the descent stops at cells of m voxels
// or fewer, so a leaf is not a voxel (level 0) and the rules above would never count a light. The NEE
// visibility rule therefore becomes the cell rule: the world hit's cell (y, 1 << ey) contains
// v (`tvCellContains` / `insideCell`), at any level. Under the floor NEE is the only strategy
// for an emissive collapsed cell: its contribution has weight 1 (no MIS; the pdf is the
// voxel light pdf), and the bounce takes such a cell with weight 0 (when the light list is
// non-empty), so the two never both count. Specular hits (after a water event) and hits
// with no NEE (no light) keep weight 1. Floor off (m <= 1) keeps the rules above exactly,
// so LOD distance leaves are unchanged. The estimator is unbiased for the scene in which a
// light is its voxel seen through its cell's surface; the blended emission a bounce would
// see at the cell surface is not used under the floor. CPU (path_reference.cpp) and GPU
// (pt_path.glsl) follow this identically.
//
// Moving voxel objects (M8, voxel/object.hpp): every trace above is a scene trace
// (voxel::raycastScene on the CPU, tvTraceScene / tvOccludedScene on the GPU) over the world
// and the frame's object slots, with the same tMax. The sun shadow ray is
// occludedScene(o, l, TV_FAR). A surface is (instance, x, e, ngi, S, pL): ngi the integer
// face normal and pL the hit point, both in the space of the hit (the world's for instance 0;
// the object's local space otherwise: pL = hit.localOrigin + hit.localDir * hit.t, for the
// primary hit from the camera ray transformed by worldToObject as tvTraceScene does). Per
// bounce, for an object surface (instance i > 0, slot matrices O2W = objectToWorld):
//   ns = objectNormalToWorld(O2W, shadingNormal(sn, ngi)), ng = objectNormalToWorld(O2W, vec3(ngi))
//   (transformVector(O2W, n) / k: unit world normals at any scale k, object.hpp)
//   o  = transformPoint(O2W, offsetFromFace(x, ngi, pL, 1))
// (world surfaces: ns, ng, o exactly as before, ng = vec3(ngi)); everything else (sun NEE,
// bounce, the dot tests) uses these world vectors unchanged. Differences for objects:
//   - Emissive NEE skips the "v not inside cell (x, s)" test from an object surface (a world
//     light voxel is never part of an object); the light is visible iff the scene trace
//     (o, d, 1 + 1e-3) hits instance 0 whose cell contains v (level 0: voxel v; floor: see
//     "Detail floor"; an object in between occludes it).
//   - A bounce hit on an object (instance > 0) with emission Le2 adds beta * Le2 when
//     -dot(wi, hit.worldNormal) > 0 (weight 1, like a collapsed cell: objects are never in
//     the light list, so NEE never reaches them). World hits keep the rules above, using
//     hit.normal as before.
//   - Light cache (light_cache.hpp): a bounce hit on an object never looks up or inserts an
//     entry (the path continues); an object pixel is never shown from or gathered into the
//     cache, it is always traced per pixel like a cache-off pixel.
// The next surface after a bounce is (hit.instance, hit.voxel, 0 or the world's lodLevel,
// hit.normal, S2, hit.localOrigin + hit.localDir * hit.t). With no object slots (or none
// active) every scene trace is the world trace and the estimator is the M7 one bit for bit.
// Object surfaces use materials[attr] like world voxels (surfaceOf with lodLevel 0).
//
// Consequences (tested): in a closed box whose walls all have albedo a and emission Le, every
// pixel converges to Le * (1 + a + ... + a^maxBounces); a flat floor of albedo a under a
// uniform sky S (no sun) gives exactly a * S for maxBounces >= 1.
//
// Water (M10, docs/PLAN.md §6.4, voxel/water_surface.hpp). Shared by the GPU (pt_common.glsl,
// pt_path.glsl, water_traverse.glsl) and this CPU reference; names prefixed tvWater / waterX.
//   Water surface: a hit with instance 0, lodLevel 0 and material == frame.waterMaterial
//     (non-zero), any voxel of that material (isWaterSurface). Water voxels are not in the tree,
//     so they are never light-list members and never in LOD cells.
//   Bounces: a cosine bounce counts against maxBounces; a water event does NOT (it is a delta
//     event, so it adds no direct light by itself). The loop stops after maxBounces cosine bounces
//     and after kWaterEventCap = 2 water events per path (TV_WATER_EVENT_CAP in pt_common.glsl,
//     the hard bound on the extra iterations). A surface that is water (the first surface, or the
//     hit of the previous iteration) takes the water event below instead of the NEE and the cosine
//     bounce. Every iteration, of either kind, draws the 9 numbers anyway, in order.
//     Consequence: with maxBounces = 1 a sunlit floor seen through water (first hit water, the
//     refracted ray hits the floor) still gets its sun and light NEE on that one counted bounce.
//   Water event (no NEE, no light cache at a water surface):
//     n = the face normal (world, outward); d = the incoming unit direction (the camera ray,
//     normalized, for the first surface; the direction traced to the surface otherwise);
//     cosi = clamp(-dot(d, n), 0, 1); F = Schlick(cosi, F0), F0 = ((1 - ior)/(1 + ior))^2 with
//     ior = voxel::kWaterIor (waterFresnel: f0 + (1 - f0) * (1 - cosi)^5, the power by products).
//     if u7 < F: reflect, d' = d + 2 cosi n, origin = waterOffset(voxel, n, p, false) (air side).
//     else:      refract, eta = 1 / ior, d' = normalize(eta d + (eta cosi - sqrt(1 - eta^2 (1 - cosi^2))) n),
//                origin = waterOffset(voxel, n, p, true) (water side).
//     waterOffset = offsetFromFace(voxel, n, p, 1); refracted: the face-axis coordinate moves by
//     -2 kRayOffset along n (so it lies inside the water voxel). The lateral coordinates are as
//     offsetFromFace's, so they stay inside the column.
//     beta is unchanged: the Fresnel choice is sampled with probability F (reflect) or 1 - F
//     (refract), and the weights are F/F and (1 - F)/(1 - F). Radiance is not scaled by eta^2
//     (the path never leaves the surface through the water-to-air side, see Limits).
//     The new ray is traced with tMax TV_FAR; its hit is handled like a bounce hit below.
//   Bounce hit on water (a diffuse bounce reaches water): its emission (none in practice) is
//     weight 1, like the hit after a water event: no light sampling reaches water, and the
//     specular chain has no NEE. A bounce that hits a light voxel after a water event takes its
//     emission with weight 1 for the same reason; a hit on a non-water voxel is otherwise as M4.
//   Absorption: every segment multiplies its contribution by waterTransmittance(origin, dir, t)
//     (waterTransmit below): bounce and water-event segments multiply beta before their hit (t =
//     hit distance, TV_FAR for a sky miss), sun NEE multiplies its term (t = TV_FAR), emissive
//     NEE multiplies its term (t = light distance, dir = unit direction). Above water the factor
//     is exactly 1 and is skipped when frame.waterWidth == 0 (the CPU: water null or empty).
//   Shadow rays: the sun shadow (occludedScene) ignores water. The emissive NEE visibility trace
//     is a scene trace (tvTraceScene), so a water surface between a surface and a light blocks
//     that light's NEE sample; such a light is reached only by bounces through the water (its
//     path below the surface is absorbed). This is a deliberate choice (NEE would otherwise see
//     the light through the surface without refraction and without absorption).
//   Primary ray: traced in air, as always. A camera under water is not special-cased: the
//     primary ray does not see the surface from inside, and its path below the surface is not
//     absorbed (documented limitation).
//   Light cache: no lookup or insert at a water surface (bounce hits and pixel first hits). Other
//     faces keep the cache after a water event: the cached face irradiance is diffuse and does
//     not depend on the path that reached the face.
//   Denoiser (denoise_prep, atrous, remodulate, taa): a water pixel demodulates and remodulates
//     with albedo vec3(1). atrous passes water pixels through unchanged; a non-water pixel takes
//     no water taps. denoise_prep's fresh-history bilateral and taa's colour box take only taps
//     of the same class (water or not).
//   Reprojection (reprojection.hpp, M10 rule): a history tap is kept only if its water class
//     equals the pixel's class: tvWaterVis (pt::isWaterSurface) of the tap's previous-frame texel
//     with the previous frame's water material, against tvWaterVis of the current pixel. Without
//     this, ground history blends into water pixels (and back) when the water level moves by a
//     voxel, since the face and plane tests alone accept both. Object taps are unaffected (they
//     are never water).
//   Water history cap (reprojection.hpp, kWaterHistoryCap = 4; TV_WATER_HISTORY_CAP): a water
//     pixel's history count n is capped at 4 unless the camera did not move (TV_PT_SAME_CAMERA),
//     because its reflection and refraction are view dependent and go stale as the camera moves.
//   Shaded view (shade.comp): a water pixel is colour = F * sky(reflected) + (1 - F) *
//     S.albedo * (sun * max(0, n.sun) + ambient * (0.5 + 0.5 n.y)), where S.albedo is the water
//     voxel's own material albedo (the hit's surface, as shade.comp reads it); the lit material
//     below is not traced here. n = the face normal, F from the normalized camera ray; no cache
//     lookup and no emission term.
//   Limits: a ray that starts below the surface does not hit it from inside (water hits are
//     air-to-water faces only, water_surface.hpp), so it crosses the surface unrefracted and
//     without total internal reflection. Radiance is not scaled by eta^2. Emission reached through
//     water is weight 1 (see above).
#include <cstdint>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "voxel/lod.hpp"
#include "voxel/water_surface.hpp"

namespace tv::pt {

inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kRayOffset = 1.0f / 64.0f; // voxels; > float ulp at coordinate 65536
// Lateral inset of ray origins from voxel edges (offsetFromFace). Below 65536 a float step is
// at most 1/128 voxel, so voxel + 1/128 and voxel + 1 - 1/128 are exactly representable.
inline constexpr float kEdgeInset = 1.0f / 128.0f;
inline constexpr uint32_t kRandomsPerBounce = 9;
// M10: water events per path are capped at this (not counted as bounces). = TV_WATER_EVENT_CAP.
inline constexpr uint32_t kWaterEventCap = 2;

// PCG-RXS-M-XS 32-bit hash:
//   state = v * 747796405u + 2891336453u
//   word  = ((state >> ((state >> 28) + 4)) ^ state) * 277803737u
//   return (word >> 22) ^ word
uint32_t pcgHash(uint32_t v);

struct Rng {
    uint32_t state = 0;
};
// state = pcgHash(px ^ pcgHash(py ^ pcgHash(sampleIndex ^ pcgHash(seed))))
Rng rngForSample(uint32_t px, uint32_t py, uint32_t sampleIndex, uint32_t seed);
// state = state * 747796405u + 2891336453u; return float(pcgHash(state) >> 8) * 2^-24
// (in [0, 1), exactly representable, identical on CPU and GPU).
float rngNext(Rng& rng);

// dot(c, (0.2126, 0.7152, 0.0722)), evaluated as ((r * 0.2126 + g * 0.7152) + b * 0.0722).
float luminance(vec3 c);

// Orthonormal basis around unit n (Duff et al. 2017, "Building an Orthonormal Basis,
// Revisited"): sign = n.z >= 0 ? 1 : -1; a = -1 / (sign + n.z); b = n.x * n.y * a;
// t = (1 + sign * n.x * n.x * a, sign * b, -sign * n.x); bt = (b, sign + n.y * n.y * a, -n.y).
void orthonormalBasis(vec3 n, vec3& t, vec3& bt);

// Cosine-weighted direction around unit n: r = sqrt(u0), phi = 2 pi u1,
// local = (r cos phi, r sin phi, sqrt(max(0, 1 - u0))); returns normalize(t*x + bt*y + n*z).
// pdf = dot(dir, n) / pi.
vec3 sampleCosineHemisphere(vec3 n, float u0, float u1);

// Uniform direction in the cone of half-angle acos(cosMax) around unit axis:
// cosT = 1 - u0 * (1 - cosMax), sinT = sqrt(max(0, (1 - cosT) * (1 + cosT))), phi = 2 pi u1
// (the factored form keeps sin^2 accurate for small cones);
// returns normalize(t * (sinT cos phi) + bt * (sinT sin phi) + axis * cosT).
vec3 sampleCone(vec3 axis, float cosMax, float u0, float u1);
// 1 / (2 pi (1 - cosMax)).
float conePdf(float cosMax);

// Sky radiance (sun excluded) for unit d: d.y >= 0 -> mix(skyHorizon, skyZenith, sqrt(d.y));
// d.y < 0 -> skyGround.
vec3 skyRadiance(const FrameUniforms& frame, vec3 d);
// Seen by a primary ray that misses: skyRadiance + (dot(d, sunDirection) >= sunCosAngle ?
// sunRadiance : 0).
vec3 primaryMissRadiance(const FrameUniforms& frame, vec3 d);

// Power heuristic a^2 / (a^2 + b^2) (0 if both are 0).
float misPower(float a, float b);

// Shading normal: the decoded stored normal (voxel::decodeNormal, normalized) if stored != 0
// and dot(it, faceNormal) > 0; otherwise the face normal.
vec3 shadingNormal(uint16_t storedNormal, ivec3 faceNormal);

// Ray origin leaving the cell of `size` voxels at `voxel` (min corner) through face
// `faceNormal` near `hitPoint`: the face's axis coordinate is the face plane
// float(voxel[a] + (n[a] > 0 ? size : 0)) + float(n[a]) * kRayOffset; the other two
// coordinates are hitPoint's clamped to [lo + kEdgeInset, (lo + float(size)) - kEdgeInset],
// lo = float(voxel[b]), so float error in hitPoint can never place the origin in the
// neighbouring column (which may be solid at a corner). size 1: the M4 values exactly.
vec3 offsetFromFace(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, int32_t size = 1);

// Faces of the unit cube at `voxel` that face point p (p strictly outside the cube's slab on
// that axis): for each axis a (x, y, z order), p[a] < voxel[a] -> face -a, p[a] > voxel[a] + 1
// -> face +a. Returns the count (0..3) and writes the normals to faces[0..count).
uint32_t facingFaces(ivec3 voxel, vec3 p, ivec3 faces[3]);
inline uint32_t facingFaceCount(ivec3 voxel, vec3 p) {
    ivec3 f[3];
    return facingFaces(voxel, p, f);
}

// Samples a point on the facing faces of `voxel` seen from p: face k = min(uint(u0 * count),
// count - 1) of facingFaces; on that face the two other axes are voxel + (u1, u2) (first the
// lower-numbered axis); the face axis is the face plane. pdfArea = 1 / count (faces have unit
// area). Returns false (outputs untouched) when count == 0.
bool sampleVoxelLight(ivec3 voxel, vec3 p, float u0, float u1, float u2, vec3& point,
                      ivec3& normal, float& pdfArea);

// i = min(uint(u0 * count), count - 1); return u1 < lights[i].aliasProb ? i : lights[i].aliasIndex.
// (u0 has 24 bits, so with more than 2^24 lights not every column is reachable; the light list
// is per scene until M9 sectors split it.)
uint32_t aliasSelect(const GpuLight* lights, uint32_t count, float u0, float u1);

// Surface of a hit: what every consumer of a hit's appearance reads (the estimator above,
// cache refresh, denoiser demodulation, debug views), so a LOD cell looks the same in all.
// A hit is named by (lodLevel, id) with id = its surface id (visibility w, gpu_types.hpp):
//   lodLevel == 0: id = VoxelAttr word; m = min(id & 0xFFFF, kMaxMaterials - 1):
//     albedo = materials[m].albedo, emission = materials[m].emission,
//     storedNormal = id >> 16, material = m
//   lodLevel > 0: id = LodRecord index; r = records[id]:
//     albedo = voxel::unpackLodAlbedo(r.albedo), emission = voxel::unpackRgb9e5(r.emission),
//     storedNormal = r.normalMaterial & 0xFFFF,
//     material = min(r.normalMaterial >> 16, kMaxMaterials - 1)
// GLSL mirror (pt_common.glsl): TvSurface tvSurface(TvMaterialRef, TvLodRecordRef, uint level,
// uint id), with tvUnpackLodAlbedo / tvUnpackRgb9e5 decoding exactly as lod.hpp (float(x) /
// 1023.0; float(mantissa) * exp2(float(e) - 24.0), both exact in float).
struct Surface {
    vec3 albedo{};
    vec3 emission{};
    uint16_t storedNormal = 0;
    uint16_t material = 0;
};
Surface surfaceOf(const GpuMaterial* materials, const voxel::LodRecord* records,
                  uint32_t lodLevel, uint32_t id);
// The surface id of a CPU hit (voxel::RayHit): lodLevel > 0 ? hit.lodRecord
// : hit.attr.material | hit.attr.normal << 16.
uint32_t surfaceId(uint32_t lodLevel, uint32_t lodRecord, voxel::VoxelAttr attr);

// Light voxel and material of a list entry.
ivec3 lightVoxel(const GpuLight& light);
uint16_t lightMaterial(const GpuLight& light);

// Water (M10, the rules at the top of this file). GLSL: tvWaterVis, tvWaterF0, tvWaterFresnel,
// tvWaterReflect, tvWaterRefract, tvWaterOffset (pt_common.glsl), tvWaterTransmittance
// (water_traverse.glsl).

// True if a hit (instance, lodLevel, material id) is water in this frame: instance 0, lodLevel 0
// and material != 0 == frame.waterMaterial.
bool isWaterSurface(const FrameUniforms& frame, uint32_t instance, uint32_t lodLevel,
                    uint16_t material);
// ((1 - ior) / (1 + ior))^2 (r = (1 - ior) / (1 + ior), r * r).
float waterF0(float ior);
// Schlick: c = clamp(cosi, 0, 1), m = 1 - c, f0 + (1 - f0) * (m * m * m * m * m) with
// m5 = (m * m) * (m * m) * m.
float waterFresnel(float cosi, float f0);
// d + 2 cosi n (d, n unit; n the face normal facing the incoming ray).
vec3 waterReflect(vec3 d, vec3 n, float cosi);
// Refraction of unit d through the surface with normal n (cosi = -dot(d, n) in [0, 1]), eta =
// n1 / n2: k = 1 - eta^2 (1 - cosi^2) (clamped at 0), t = eta d + (eta cosi - sqrt(k)) n,
// normalized.
vec3 waterRefract(vec3 d, vec3 n, float cosi, float eta);
// Ray origin of a water event at hit point p on the water voxel `voxel` with face normal n:
// offsetFromFace(voxel, n, p, 1); refracted: the face-axis coordinate moves by -2 kRayOffset n
// (into the water).
vec3 waterOffset(ivec3 voxel, ivec3 faceNormal, vec3 hitPoint, bool refracted);
// waterTransmittance(water, origin, dir, t); (1, 1, 1) when water is null or empty.
vec3 waterTransmit(const voxel::WaterSurface* water, vec3 origin, vec3 dir, float t);

} // namespace tv::pt
