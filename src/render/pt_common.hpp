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
//
// Specular materials (M13b, docs/PLAN.md §6.5). Shared by the GPU (pt_common.glsl, pt_path.glsl)
// and this CPU reference; C++ names below, GLSL names prefixed tv (tvBsdfOf, tvGgxD, ...).
//   Material kinds (bsdfOf below), from the surface S of a hit and materials[S.material]:
//     glass    : transmission >= 0.5, instance 0 (the world) and lodLevel 0 (a voxel). Glass on
//                objects and in collapsed LOD cells is shaded as an opaque surface of the same
//                roughness with metallic 0 (the rules below with glass = false).
//     diffuse  : not glass, metallic == 0 and roughness >= kDiffuseRoughness (0.7): Lambertian
//                (a rough dielectric's F0 = 0.04 lobe is negligible; keeping it diffuse keeps the
//                light cache and the denoiser for most content). EVERY rule of the
//                M4-M13 estimator above applies unchanged, bit for bit (the diffuse branch is the
//                existing code; the only new factor is the glass shadow transmittance T below,
//                exactly 1 when no glass is crossed, and x * 1 is exact).
//     specular : the rest: GGX metallic-roughness ("BSDF" below), opaque.
//     LOD cells: S.albedo is the blended albedo and S.material the record's material; its
//     metallic and roughness are used (a far metal stays a metal).
//   Specular BSDF (n = ns, the shading normal; v = -dIn, the unit direction to the viewer;
//   dIn as tracked for water: the camera ray for the first surface, the traced direction else):
//     if dot(n, v) <= 0: n = ng (the face normal, world); if still dot(n, v) <= 0 the surface
//       takes no NEE and the path stops at its bounce (break).
//     alpha = max(roughness * roughness, kMinAlpha); m = metallic;
//     F0 = vec3(0.04 * (1 - m)) + albedo * m; Fv = schlick(dot(n, v), F0)
//     f(l) = fSpec(l) + fDiff, for l with dot(n, l) > 0 (else 0):
//       h = normalize(l + v); dg = ggxD(dot(n, h), alpha) * smithG2(dot(n, l), dot(n, v), alpha);
//       fSpec = ((schlick(dot(v, h), F0) * dg) / (4 * nl * nv)) with nl = dot(n, l), nv = dot(n, v)
//             and the product 4 * nl * nv taken left to right
//       fDiff = (1 - m) * albedo / pi * (1 - Fv)      (vec3, per channel)
//       Energy compensation (multiple scattering, Turquin 2019): fSpec is multiplied by
//       vec3(1) + F0 * ((1 - E) / E) with E = ggxEss(dot(n, v), roughness), the directional albedo of
//       the single-scattering lobe with F = 1 (a table, ggxEss below). A white metal then
//       reflects all the energy at every roughness (white furnace = 1); sampling and pdf are
//       unchanged (the factor only scales the weight).
//     lobe choice: wS = luminance(Fv), wD = luminance((1 - m) * albedo * (1 - Fv)),
//       pSpec = wS + wD > 0 ? wS / (wS + wD) : 1
//     pdf(l) = pSpec * ggxPdf(n, v, l, alpha) + (1 - pSpec) * max(dot(n, l), 0) / pi
//   Sun NEE at a specular surface: L += beta * f(l) * sunRadiance * dot(l, ns) / conePdf * T
//     (same l, same dot tests against ng and ns as the diffuse rule; ns = the n above).
//   Emissive NEE at a specular surface: as the diffuse rule with albedo / pi replaced by f(l) and
//     the MIS weight misPower(pdfLight, pdf(l)) (level 0; weight 1 under the floor). Glass
//     blocks emissive NEE (no T: see "Glass shadow transmittance").
//   Bounce at a specular surface (b0, b1): if b0 < pSpec: u = b0 / pSpec, wi = sampleGgxVndf(n, v,
//     alpha, u, b1); else u = (b0 - pSpec) / (1 - pSpec), wi = sampleCosineHemisphere(n, u, b1);
//     (u = min(u, kOneMinusUlp)). Stop if dot(wi, ng) <= 0 or dot(wi, n) <= 0; p = pdf(wi);
//     stop if !(p > 0); beta *= f(wi) * dot(wi, n) / p; the bounce counts against maxBounces.
//     A bounce hit's emission MIS uses p (misPower(p, pdfLight)) where the diffuse rule uses
//     dot(wd, ns) / pi; everything else about the hit is as the diffuse rule.
//   Glass (a delta dielectric; an event, not a bounce, like water: counts against kGlassEventCap
//   = 8 per path, not maxBounces; draws the 9 numbers; uses b0; no NEE, no light cache):
//     The path is in one of two glass states: entering (a hit on a glass voxel from outside) or
//     exiting (inside the glass, at face nOut of the last glass voxel c, point p, direction d).
//     Entering (x the glass voxel, ng its face, ior = materials[S.material].ior):
//       n = vec3(ng); cosi = clamp(-dot(dIn, n), 0, 1); F = fresnelDielectric(cosi, 1 / ior)
//       if b0 < F: reflect: wd = waterReflect(dIn, n, cosi), od = offsetFromFace(x, ng, pL, 1);
//         traced like a water event (the hit is specular: emission weight 1).
//       else: refract: d = waterRefract(dIn, n, cosi, 1 / ior); beta *= S.albedo (the tint);
//         march: r = glassMarch(materials, tree, waterOffset(x, ng, pL, true), d, x); exiting.
//     Exiting (r = the march result): r.kind Capped (kGlassMarchSteps voxels): the path stops
//       (break). Blocked by a solid non-glass voxel c' (r.voxel + r.nOut; a truncated node too):
//       the ray hits c' from inside the glass: the next surface is (instance 0, x = c', e = 0,
//       ng = -r.nOut, S = c''s surface (r.surface; a truncated node, r.nOut = 0: the path stops),
//       pL = r.point, dIn = d), a specular hit (emission weight 1, -dot(d, ng) > 0 always),
//       continuing as any surface (it is not glass, so no glass state), except that the rays leaving
//       it start inside the glass voxel r.voxel: its NEE shadow rays see that voxel as an
//       occluder (no NEE there) and its bounce ray continues as a march from its origin in
//       r.voxel along the bounce direction (state exiting, the same ior; it is the next glass
//       event). Exit: next event:
//       n = vec3(r.nOut); cosi = clamp(dot(d, n), 0, 1); F = fresnelDielectric(cosi, ior)
//       if b0 < F (always on total internal reflection, F = 1): d' = d - 2 cosi n; march again
//         from waterOffset(r.voxel, r.nOut, r.point, true) with d', stay exiting.
//       else: wd = waterRefract(d, -n, cosi, ior); od = waterOffset(r.voxel, r.nOut, r.point,
//         false) (outside); traced like a water event (specular hit, emission weight 1).
//     The ior of the glass state is the entered voxel's material's (all glass crossed in one
//     march counts as one body).
//   Sun disk: a ray that escapes adds primaryMissRadiance (sky + sun disk) instead of
//     skyRadiance iff every event since the primary hit was a water or glass event (a pure
//     delta chain from the camera, which has no NEE): the sun is then seen in water and glass.
//     Otherwise skyRadiance as before (the sun is NEE's).
//   Glass shadow transmittance T (sun NEE only, every surface kind): the sun's shadow ray
//     walks through world glass voxels straight (no refraction): up to kGlassShadowCap = 4 times:
//     h = the first hit of the shadow trace (objects and world, water ignored); if h is a world
//     voxel (lodLevel 0) of a glass
//     material (transmission >= 0.5, and not the water material: a voxel of frame.waterMaterial is
//     water, never glass, in the shadow walk on both sides): T *= its albedo; r = glassMarch(materials, tree, waterOffset(h.voxel, h.normal,
//     hp, true), dir, h.voxel); r not Exit: occluded; else continue the trace from
//     offsetFromFace(r.voxel, r.nOut, r.point, 1) with the remaining tMax (in units of the
//     ray's direction). A non-glass hit (or a fifth glass hit) occludes. T = 1 when no glass is
//     crossed. No double counting: a bounce that refracts through glass and escapes takes
//     skyRadiance (no sun disk; the chain is not pure). Emissive NEE does NOT walk glass: its
//     visibility trace stops at a glass hit (the light is occluded, as for water), because a
//     bounce refracting through the glass reaches the lamp with emission weight 1.
//   Light cache: a glass or specular surface never looks up, inserts or shows an entry (like
//     water); the path continues there. Diffuse faces reached after any event keep the cache.
//   Surface class (denoiser and reprojection; surfaceClass below): 0 diffuse, 1 water, 2 glossy
//     (specular with roughness >= kGlossyRoughness = 0.35), 3 sharp (glass, or specular with
//     roughness < 0.35). Demodulation albedo: S.albedo for 0 and 2, vec3(1) for 1 and 3. atrous
//     filters classes 0 and 2 with same-class taps only, passes 1 and 3 through; denoise_prep's
//     and taa's tap rules use class equality where M10 used the water flag. Reprojection keeps a
//     tap iff its class equals the pixel's; history caps: class 1 and 3 kWaterHistoryCap (4),
//     class 2 kGlossyHistoryCap (8), unless the camera did not move.
//   Shaded view (shade.comp): class 2 and 3 opaque: diffuse shading of (1 - m) albedo (1 - Fv)
//     plus Fv * sky(reflect(camera ray, n)); glass: as water with F = fresnelDielectric(cosi,
//     1 / ior) and the glass albedo.
//
// ReSTIR DI (M14c, docs/PLAN.md §4.4). Optional (`--restir off|ris|temporal|full`, default off; with
// off nothing below applies and the estimator above is bit-identical). It replaces the emissive
// NEE of the FIRST surface of a path (the primary hit) by resampled importance sampling (RIS) over
// the light list, with optional temporal and spatial reuse of reservoirs (GPU only). Everything
// else is unchanged: the sun NEE, the bounce, and the per-vertex emissive NEE with MIS at every
// later surface. The 9-number draws of the main stream are untouched (the first surface's l0..l4
// are drawn and unused), so `off` and the main stream of the other modes do not move.
//   Eligible first surface (restirEligible; ReSTIR then handles it, else the old rules apply to it
//   unchanged): frame.restirCandidates M > 0, lightCount > 0, maxBounces >= 1, a world surface
//   (instance 0; objects keep the old NEE), not water, not glass, and either diffuse or specular
//   with roughness >= kGlossyRoughness (a sharper lobe is far better sampled by its bounce, so
//   its MIS stays); a specular surface for which neither normal faces the viewer is not eligible
//   (its path stops before any NEE, as before). LOD cells (e > 0) are eligible like voxels.
//   Candidates (stream restirRng = rngForSample(px, py, sampleIndex, pcgHash(seed ^ kRestirSeedXor));
//   the reuse stages use pcgHash(seed ^ kRestirSeedXor ^ stage)): for m in 0..M-1 draw
//   6 numbers in this order, always all 6: l0 l1 (light select, alias) l2 (face) l3 l4 (point) s
//   (selection). Light j = aliasSelect(l0, l1), v, Le as in the NEE. The point on the light is chosen
//   so that the source density per unit area is the same at every pixel wherever the target is
//   positive (the reuse below needs that): the face's axis a = min(uint(l2 * 3), 2) uniformly, its
//   side the one facing o on that axis (n_a = -1 if o_a < v_a, +1 if o_a > v_a + 1; none, a dead
//   candidate, when o lies within the voxel's slab on a); in-face coordinates u' = (floor(u * 16384)
//   + 0.5) / 16384 for l3 and l4 (the sample is stored in 16 bytes, see GpuReservoir), the lower
//   numbered in-face axis first, q_a = v_a + (n_a > 0), q_b = v_b + u'. So pdfArea = 1 / 3 for every
//   facing face (not 1 / facing-face-count as sampleVoxelLight gives).
//   The candidate is dead (w = 0, but it counts in M) if v lies inside the surface's own cell (x, s),
//   or not (cosL > 0 and dot(l, ng) > 0 and cosS > 0) with the NEE's d, dist2, l,
//   cosL = -dot(l, nl), cosS = dot(l, ns). Otherwise
//     f = albedo / pi (diffuse) or specularEval(bsdf, ns, v, l); c = f * Le * (cosS * cosL / dist2)
//     (the unshadowed contribution per unit light area), p^ = luminance(c) (the target),
//     pSrc = luminance(Le) / lightTotalPower * pdfArea (the source density per unit area),
//     w = p^ / pSrc; wSum += w; the candidate replaces the selection iff w > 0 and s * wSum < w.
//   Reservoir: (selected light, sample, M, W) with W = wSum / (M * p^(selected)) (0 if nothing was
//   selected). `ris` contribution of the pixel:
//     V = 1 iff the shadow trace of the selected sample is visible by the emissive NEE's rule (the
//     world hit of (o, q - o) with tMax 1 + 1e-3 is instance 0 and its cell (y, 1 << ey) contains v,
//     ey = 0 or the detail floor is on; water and glass between block it); then
//       L += c * W * V * waterTransmittance(o, l, |d|)        (beta = 1 at the first surface)
//   which is an unbiased estimator of the first surface's direct emissive light: E[c W V] = integral
//   of f Le cosS G V over the facing faces of the lights (RIS with target p^ > 0 wherever the
//   contribution is > 0). It has weight 1 for every cell level: no MIS, the first bounce below
//   gives the same light weight 0.
//   MIS with the bounce (the consistent rule): when a pixel is handled by ReSTIR, the FIRST bounce
//   (the bounce of the first surface) hit on a light voxel at level 0 (the branch "A voxel", instance
//   0, not specular) adds NO emission (weight 0): ReSTIR alone counts the direct emissive light of
//   the first surface. The collapsed-cell branches (e > 0 under the detail floor: weight 0 as before;
//   e > 0 without the floor: weight 1 as before), an object's emission (weight 1), a hit after a
//   water or glass event (weight 1) and the emission of every later bounce (MIS as before) keep
//   their rules. This is exact whenever the candidate set reaches what the bounce reaches: every
//   exposed emissive voxel is in the list, a bounce that hits a light voxel face has cosL > 0,
//   dot(wi, ng) > 0 and cosS > 0, and the voxel's facing faces are exactly what the candidates cover;
//   the only difference is the visibility rule at grazing edges, as in the NEE.
//   Reuse (GPU only, `temporal`, `full`; the CPU reference has `ris`). Every reservoir holds the
//   unshadowed target (no shadow ray before the end), so a reused sample is shadow-tested for the
//   pixel it is used at, once (stage "resolve"), and visibility never biases the reuse. Each stage
//   re-evaluates p^ at the current pixel for a reused sample (the same f, cosines and G as above, 0
//   if the sample is not usable there). The merge is the unbiased ReSTIR DI rule (Bitterli et al.
//   2020, Algorithm 6 without visibility): the pixel's reservoir and the others r_i (confidence M_i,
//   capped as below) are merged by weighted reservoir sampling with weights p^_A(y_i) * W_i * M_i,
//   with A the current pixel; for the selected sample y the normaliser is Z(y) = the sum of the M_i
//   (the pixel's own included) over the reservoirs whose own pixel gives y a positive target
//   (p^_i(y) > 0, evaluated at that pixel's surface, rebuilt from its visibility texel), and
//   new W = (sum of the weights) / (Z * p^_A(y)), new M = min(sum of all M_i, 20 * M_current). The
//   source density of a candidate is the same at every pixel wherever the target is positive
//   (pdfArea = 1 / 3, above), which this rule needs for exactness. The remaining differences from
//   `ris`: the reuse correlates the pixels' (and frames') samples, so the accumulated image has a
//   higher variance than independent samples would and the tile z-test of --pt-reference (which assumes
//   independence) can fail on it: with `full`, and also with `temporal` (measured: at 512 spp or fewer on
//   `lights --detail 2`); the means agree (measured, docs/PLAN.md §4.4).
//   Temporal: the previous frame's final reservoir of the tap that reprojection finds for this pixel
//   (the same rules as reproject.glsl: the hit point projected with the previous camera, the nearest
//   pixel (the same pixel when the camera did not move), tvTapAccepted: hit, world, equal surface
//   class, the face and plane tests) is taken with M capped at 20 * M_current (kRestirTemporalCap).
//   It is unused (stage skipped) after a reset: the history reset (scene, sun, sky, bounces, seed,
//   size), a scene edit, a change of the light list (GpuVoxelScene::lightsGeneration, since a
//   reservoir names a light by index), a mode or candidate-count change, or a frame without a sample.
//   Spatial: kRestirSpatialSamples (4) neighbours at random offsets within a disk of
//   radius clamp(height / 16, 2, 16) px (kRestirSpatialRadius at most; the light density a pixel sees
//   changes with the distance in the world, so a small image gets a small disk) that pass the
//   surface test (a hit on the world, equal surface class, equal face normal, hit distances within
//   10 %) join the pixel's reservoir (in `full`, the neighbours' temporal outputs) by the same rule.
//   Light cache: the cache refresh paths (cache_refresh.comp) never use ReSTIR (they start at faces,
//   not pixels, with tvPathFromSurface); a pixel shown from the cache returns before its
//   path is traced and is not shaded by ReSTIR (its reservoir is computed and unused). A pixel that
//   traces its own path with cache lookups ends bounces at converged entries as before; the first
//   bounce's emission weight 0 does not affect cache entries (they hold reflected light, the
//   emission of a hit is added before the lookup).
#include <cstdint>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree_view.hpp"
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
// M14c ReSTIR DI (rules at the top of this file; GLSL: shaders/common/restir.glsl).
inline constexpr uint32_t kRestirUvSteps = 16384;       // the in-face coordinates of a sample
inline constexpr uint32_t kRestirSeedXor = 0xA5F00D00u; // seed ^ this: the ReSTIR random stream
inline constexpr uint32_t kRestirRandoms = 6;           // numbers drawn per candidate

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

// Specular materials (M13b, the rules at the top of this file). GLSL: same names prefixed tv.
inline constexpr float kMinAlpha = 0.0025f;          // roughness 0.05
inline constexpr float kDiffuseRoughness = 0.7f;     // = TV_DIFFUSE_ROUGHNESS
inline constexpr float kGlossyRoughness = 0.35f;     // surface class 2 vs 3
inline constexpr uint32_t kGlassEventCap = 8;        // = TV_GLASS_EVENT_CAP
inline constexpr uint32_t kGlassShadowCap = 4;       // = TV_GLASS_SHADOW_CAP
inline constexpr uint32_t kGlassMarchSteps = 512;    // = TV_GLASS_MARCH_STEPS
inline constexpr float kOneMinusUlp = 0x1.fffffep-1f;
inline constexpr float kDielectricF0 = 0.04f;

enum class BsdfKind : uint32_t { Diffuse = 0, Specular = 1, Glass = 2 };
struct Bsdf {
    BsdfKind kind = BsdfKind::Diffuse;
    vec3 albedo{};       // S.albedo
    float alpha = 1.0f;  // max(roughness^2, kMinAlpha)
    float roughness = 1.0f; // the material's (the energy compensation table's coordinate)
    float metallic = 0.0f;
    float ior = 1.5f;
};
// The kind and parameters of a surface (rules above): glass iff transmission >= 0.5 and
// instance == 0 and lodLevel == 0; diffuse iff not glass, metallic == 0 and roughness >=
// kDiffuseRoughness.
Bsdf bsdfOf(const GpuMaterial& material, vec3 albedo, uint32_t instance, uint32_t lodLevel);
// 0 diffuse, 1 water (isWaterSurface), 2 glossy, 3 sharp (rules above); 0 for every non-water
// surface when frame.hasSpecular == 0 (the material table has no non-diffuse-kind material, so
// the lookup is skipped; GLSL tvVisClass).
uint32_t surfaceClass(const FrameUniforms& frame, const GpuMaterial* materials, const Surface& s,
                      uint32_t instance, uint32_t lodLevel);

// Schlick per channel: c = clamp(cosTheta, 0, 1), k = 1 - c, k5 = (k * k) * (k * k) * k,
// F0 + (1 - F0) * k5.
vec3 schlick(float cosTheta, vec3 f0);
// GGX / Trowbridge-Reitz: a2 = alpha * alpha; c = clamp(nh, 0, 1); d = (1 - c * c) + (c * c) * a2
// (no cancellation near the peak, c -> 1); a2 / (pi * d * d).
float ggxD(float nh, float alpha);
// Smith Lambda for GGX: c = clamp(nx, 1e-7, 1); t2 = (1 - c * c) / (c * c);
// (-1 + sqrt(1 + alpha * alpha * t2)) * 0.5.
float smithLambda(float nx, float alpha);
// 1 / (1 + smithLambda(nl) + smithLambda(nv)) (height-correlated).
float smithG2(float nl, float nv, float alpha);
// 1 / (1 + smithLambda(nv)).
float smithG1(float nv, float alpha);
// Visible-normal sample (Heitz 2018) in the frame orthonormalBasis(n) = (t, bt, n): ve = (v.t,
// v.bt, v.n); vh = normalize(alpha ve.x, alpha ve.y, ve.z); len2 = vh.x^2 + vh.y^2;
// T1 = len2 > 0 ? (-vh.y, vh.x, 0) / sqrt(len2) : (1, 0, 0); T2 = cross(vh, T1); r = sqrt(u0);
// phi = 2 pi u1; t1 = r cos phi; t2 = r sin phi; s = 0.5 (1 + vh.z);
// t2 = (1 - s) sqrt(1 - t1 * t1) + s t2; nh = t1 T1 + t2 T2 + sqrt(max(0, 1 - t1^2 - t2^2)) vh;
// me = normalize(alpha nh.x, alpha nh.y, max(0, nh.z)); m = t me.x + bt me.y + n me.z;
// returns normalize(2 dot(v, m) m - v).
vec3 sampleGgxVndf(vec3 n, vec3 v, float alpha, float u0, float u1);
// Density of sampleGgxVndf for l: h = normalize(l + v); ggxD(dot(n, h)) * smithG1(dot(n, v)) /
// (4 dot(n, v)); 0 if dot(n, l) <= 0 or dot(n, v) <= 0.
float ggxPdf(vec3 n, vec3 v, vec3 l, float alpha);
// The specular BSDF f(l) (rules above; 0 if dot(n, l) <= 0 or dot(n, v) <= 0) and its lobe pdf.
vec3 specularEval(const Bsdf& b, vec3 n, vec3 v, vec3 l);
float specularPdf(const Bsdf& b, vec3 n, vec3 v, vec3 l);
// pSpec of the rules above.
float specularLobeProb(const Bsdf& b, vec3 n, vec3 v);
// Directional albedo of the GGX single-scattering lobe with F = 1 (M13b energy compensation):
// E(mu, r) = integral over the hemisphere of ggxD(n.h, a) smithG2(n.l, mu, a) / (4 mu) dl,
// a = max(r * r, kMinAlpha), tabulated at kGgxEssSize^2 points mu = max(i / (N - 1), 1e-3),
// r = j / (N - 1) (N = kGgxEssSize; row-major: index j * N + i), stored as float literals in
// shaders/common/ggx_ess.inc, included by both pt_common.cpp and pt_common.glsl (one table, so
// CPU and GPU use identical values). Lookup: x = clamp(mu, 0, 1) * (N - 1), y = clamp(r, 0, 1)
// * (N - 1); i0 = min(int(x), N - 2), j0 = min(int(y), N - 2), fx = x - i0, fy = y - j0;
// e0 = mix(E[j0][i0], E[j0][i0 + 1], fx) with mix(a, b, t) = a + (b - a) * t; e1 likewise at
// j0 + 1; return mix(e0, e1, fy). computeGgxEss (double quadrature) regenerates the table and
// a test checks the stored values against it.
inline constexpr uint32_t kGgxEssSize = 32;
float ggxEss(float nv, float roughness);
double computeGgxEss(double mu, double roughness);

// Exact unpolarized Fresnel for eta = n_incident / n_transmitted, cosi in [0, 1]:
// s2 = eta^2 (1 - cosi^2); s2 >= 1: 1 (total internal reflection); ct = sqrt(1 - s2);
// rs = (eta cosi - ct) / (eta cosi + ct); rp = (cosi - eta ct) / (cosi + eta ct);
// 0.5 (rs^2 + rp^2).
float fresnelDielectric(float cosi, float eta);

// Glass march (rules above): Amanatides-Woo through the voxels of `tree` from `origin` (inside
// voxel `start`) along `dir` (any length; t in units of dir). Each step crosses the face of the
// smallest next-boundary t (ties: x, then y, then z) into the neighbour c'. c' outside the
// tree or empty: Exit (voxel = the last glass voxel, nOut = the crossed face's outward normal
// of it, point = origin + dir * t at the crossing, t). c' a voxel of a glass material
// (transmission >= 0.5; materials[attr.material]): continue. Otherwise (a non-glass voxel, or
// c' inside a truncated node): Blocked, with voxel = the last glass voxel, nOut = the crossed
// face's outward normal of it, point and t as for Exit, and surface = the surface id of c'
// (attr.material | attr.normal << 16); a truncated node: nOut = (0, 0, 0) (nothing is known of
// c'). More than kGlassMarchSteps steps: Capped.
enum class MarchKind : uint32_t { Exit = 0, Blocked = 1, Capped = 2 };
struct GlassMarch {
    MarchKind kind = MarchKind::Capped;
    ivec3 voxel{};
    ivec3 nOut{};
    vec3 point{};
    float t = 0.0f;
    uint32_t surface = 0;
};
GlassMarch glassMarch(const GpuMaterial* materials, voxel::TreeView tree, vec3 origin, vec3 dir,
                      ivec3 start);

} // namespace tv::pt
