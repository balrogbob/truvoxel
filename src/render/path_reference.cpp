#include "render/path_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#include "core/log.hpp"
#include "render/camera.hpp"
#include "render/light_list.hpp"
#include "render/pt_common.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/water_surface.hpp"

namespace tv {

namespace {

// Length of bounce and sun rays (TV_FAR in shaders/common/gpu_types.glsl).
constexpr float kTFar = 3.0e38f;
constexpr float kInf = std::numeric_limits<float>::infinity();
// Emissive NEE shadow ray: t is in units of d, so this stops just short of the light face.
constexpr float kLightRayTMax = 1.0f + 1e-3f;

bool finiteNonNegative(vec3 c) {
    const auto ok = [](float v) { return std::isfinite(v) && v >= 0.0f; };
    return ok(c.x) && ok(c.y) && ok(c.z);
}

bool anyPositive(vec3 c) { return c.x > 0.0f || c.y > 0.0f || c.z > 0.0f; }

// v inside the cell of min corner `cell` and size `size` (x <= v < x + size on every axis).
bool insideCell(ivec3 cell, int32_t size, ivec3 v) {
    return v.x >= cell.x && v.x < cell.x + size && v.y >= cell.y && v.y < cell.y + size &&
           v.z >= cell.z && v.z < cell.z + size;
}

// The LodView of a frame with the given level-of-detail data (disabled when lod is null).
voxel::LodView lodView(const voxel::LodData* lod, const FrameUniforms& frame) {
    voxel::LodView view;
    view.camera = frame.cameraPosition;
    view.scale = frame.lodScale;
    view.minCell = frame.lodMinCell;
    if (lod != nullptr) {
        view.nodes = lod->nodes;
        view.records = lod->records;
    }
    return view;
}

// Surface of a hit (pt_common.hpp): the material's for a voxel, the LOD cell's record otherwise.
pt::Surface surfaceOfHit(std::span<const GpuMaterial, kMaxMaterials> materials,
                         const voxel::LodView& view, const voxel::RayHit& hit) {
    return pt::surfaceOf(materials.data(), view.records.data(), hit.lodLevel,
                         pt::surfaceId(hit.lodLevel, hit.lodRecord, hit.attr));
}

// Scene trace (pt_common.hpp, M8, M10). With no object slots and no water this is the world
// trace itself (voxel::raycast, instance 0, the ray unchanged), so the M7 operations are kept
// exactly; otherwise voxel::raycastScene (which casts the water after the world and objects).
voxel::SceneHit sceneTrace(voxel::TreeView tree, const voxel::LodView& view,
                           std::span<const voxel::ObjectSlot> objects,
                           const voxel::WaterSurface* water, const voxel::Ray& ray, float tMax) {
    const bool hasWater = water != nullptr && !water->empty();
    if (!objects.empty() || hasWater)
        return voxel::raycastScene(tree, &view, objects, water, ray, tMax);
    voxel::SceneHit scene;
    scene.hit = voxel::raycast(tree, ray, tMax, &view);
    scene.worldNormal = vec3(scene.hit.normal);
    scene.localOrigin = ray.origin;
    scene.localDir = ray.direction;
    return scene;
}

// Shadow query: is any scene hit within tMax (occludedScene; equal to the world's hit flag
// when there are no objects). Water casts no shadows (M10): the sun shadow ignores it.
bool sceneOccluded(voxel::TreeView tree, const voxel::LodView& view,
                   std::span<const voxel::ObjectSlot> objects, const voxel::Ray& ray,
                   float tMax) {
    if (!objects.empty())
        return voxel::occludedScene(tree, &view, objects, ray, tMax);
    return voxel::raycast(tree, ray, tMax, &view).hit;
}

// Glass shadow transmittance (pt_common.hpp, "Glass shadow transmittance T"; sun NEE only). `hit` is the first
// hit of the trace of `ray` (tMax in units of ray.direction) with `water` as given; walks
// through world glass voxels straight, up to kGlassShadowCap times, and returns the decisive
// hit (the first hit that is not a crossed glass voxel; hit.hit false when the ray escaped).
// `blocked` is set when a glass march did not exit. T multiplies by each crossed voxel's albedo.
voxel::SceneHit glassShadowWalk(voxel::TreeView tree, const FrameUniforms& frame,
                                std::span<const GpuMaterial, kMaxMaterials> materials,
                                const voxel::LodView& view,
                                std::span<const voxel::ObjectSlot> objects,
                                const voxel::WaterSurface* water, const voxel::Ray& ray,
                                float tMax, voxel::SceneHit hit, vec3& T, bool& blocked) {
    blocked = false;
    T = vec3(1.0f);
    voxel::Ray cur = ray;
    float curMax = tMax;
    for (uint32_t k = 0; k < pt::kGlassShadowCap; ++k) {
        if (!hit.hit.hit || hit.instance != 0 || hit.hit.lodLevel != 0 ||
            hit.hit.normal == ivec3{})
            return hit;
        const uint32_t m = std::min(uint32_t(hit.hit.attr.material), uint32_t(kMaxMaterials - 1));
        const GpuMaterial& gm = materials[m];
        if (!(gm.transmission >= 0.5f) || pt::isWaterSurface(frame, 0, 0, uint16_t(m)))
            return hit; // not glass (the water material is water, never glass)
        T = T * gm.albedo;
        const vec3 hp = hit.localOrigin + hit.localDir * hit.hit.t;
        const pt::GlassMarch r = pt::glassMarch(
            materials.data(), tree, pt::waterOffset(hit.hit.voxel, hit.hit.normal, hp, true),
            ray.direction, hit.hit.voxel);
        if (r.kind != pt::MarchKind::Exit) {
            blocked = true;
            return hit;
        }
        const vec3 no = pt::offsetFromFace(r.voxel, r.nOut, r.point, 1);
        curMax = tMax - dot(no - ray.origin, ray.direction) / dot(ray.direction, ray.direction);
        cur = {no, ray.direction};
        if (!(curMax > 0.0f)) {
            hit = voxel::SceneHit{};
            return hit;
        }
        hit = sceneTrace(tree, view, objects, water, cur, curMax);
    }
    return hit;
}


// ---- ReSTIR DI (M14c, pt_common.hpp "ReSTIR DI (M14c)"): the `ris` estimator of the first surface ----

// The first surface of a path as the emissive NEE sees it.
struct RestirSurface {
    vec3 o{};      // ray origin
    vec3 ns{};     // shading normal (for a specular surface: the n of the BSDF)
    vec3 ng{};     // face normal (world)
    vec3 v{};      // direction to the viewer (specular only)
    vec3 albedo{};
    bool spec = false;
    pt::Bsdf bsdf;
    ivec3 x{};     // the cell's min corner
    int32_t s = 1; // its size
};

// u quantized to the middle of one of kRestirUvSteps steps (the reservoir stores a sample in 16 bytes).
float restirQuantize(float u) {
    const uint32_t k = std::min(uint32_t(u * float(pt::kRestirUvSteps)), pt::kRestirUvSteps - 1u);
    return (float(k) + 0.5f) / float(pt::kRestirUvSteps);
}

// Direct emissive light of the first surface by RIS over `frame.restirCandidates` candidates and one
// shadow ray (the unbiased `ris` mode). Returns the radiance added to L (beta = 1).
vec3 restirDirect(voxel::TreeView tree, std::span<const GpuMaterial, kMaxMaterials> materials,
                  const LightList& lights, const FrameUniforms& frame, uint32_t px, uint32_t py,
                  uint32_t sampleIndex, const voxel::LodView& view,
                  std::span<const voxel::ObjectSlot> objects, const voxel::WaterSurface* water,
                  const RestirSurface& rs) {
    const uint32_t lightCount = uint32_t(lights.lights.size());
    pt::Rng rng = pt::rngForSample(px, py, sampleIndex, pt::pcgHash(frame.seed ^ pt::kRestirSeedXor));
    float wSum = 0.0f;
    float selP = 0.0f;
    vec3 selC{};
    vec3 selD{};
    float selDist2 = 0.0f;
    ivec3 selV{};
    for (uint32_t m = 0; m < frame.restirCandidates; ++m) {
        const float l0 = pt::rngNext(rng);
        const float l1 = pt::rngNext(rng);
        const float l2 = pt::rngNext(rng);
        const float l3 = pt::rngNext(rng);
        const float l4 = pt::rngNext(rng);
        const float us = pt::rngNext(rng);
        const uint32_t j = pt::aliasSelect(lights.lights.data(), lightCount, l0, l1);
        const GpuLight& light = lights.lights[j];
        const ivec3 v3 = pt::lightVoxel(light);
        const vec3 Le = materials[pt::lightMaterial(light)].emission;
        if (insideCell(rs.x, rs.s, v3))
            continue;
        // The face: an axis uniformly (1/3), the side of the voxel that faces o on that axis (none
        // when o lies within the voxel's slab on it: dead). The source density per unit area is
        // thus 1/3 wherever the target is positive, independent of the pixel (pt_common.hpp).
        const int axis = int(std::min(uint32_t(l2 * 3.0f), 2u));
        ivec3 nlI{};
        if (rs.o[axis] < float(v3[axis]))
            nlI[axis] = -1;
        else if (rs.o[axis] > float(v3[axis] + 1))
            nlI[axis] = 1;
        else
            continue;
        const float uvs[2] = {restirQuantize(l3), restirQuantize(l4)};
        vec3 q{};
        for (int a = 0, next = 0; a < 3; ++a)
            q[a] = nlI[a] != 0 ? float(v3[a] + (nlI[a] > 0 ? 1 : 0)) : float(v3[a]) + uvs[next++];
        const float pdfArea = 1.0f / 3.0f;
        const vec3 d = q - rs.o;
        const float dist2 = dot(d, d);
        const vec3 l = d / std::sqrt(dist2);
        const float cosL = -dot(l, vec3(nlI));
        const float cosS = dot(l, rs.ns);
        if (!(cosL > 0.0f && dot(l, rs.ng) > 0.0f && cosS > 0.0f))
            continue;
        const vec3 f = rs.spec ? pt::specularEval(rs.bsdf, rs.ns, rs.v, l) : rs.albedo / pt::kPi;
        const vec3 c = f * Le * (cosS * cosL / dist2);
        const float phat = pt::luminance(c);
        const float pSrc = pt::luminance(Le) / lights.totalPower * pdfArea;
        const float w = phat / pSrc;
        if (!(w > 0.0f))
            continue;
        wSum += w;
        if (us * wSum < w) {
            selP = phat;
            selC = c;
            selD = d;
            selDist2 = dist2;
            selV = v3;
        }
    }
    if (!(selP > 0.0f))
        return vec3{};
    const float W = wSum / (float(frame.restirCandidates) * selP);
    const voxel::SceneHit toLight = sceneTrace(tree, view, objects, water, {rs.o, selD}, kLightRayTMax);
    const bool floorOn = view.minCell > 1;
    if (!(toLight.instance == 0 && toLight.hit.hit && (toLight.hit.lodLevel == 0 || floorOn) &&
          insideCell(toLight.hit.voxel, int32_t(1) << toLight.hit.lodLevel, selV)))
        return vec3{};
    vec3 L = selC * W;
    if (water != nullptr && !water->empty())
        L = L * pt::waterTransmit(water, rs.o, selD / std::sqrt(selDist2), std::sqrt(selDist2));
    return L;
}

// One sample following pt_common.hpp step by step. Not sanitized (see tracePathSample).
vec3 traceUnchecked(voxel::TreeView tree,
                    std::span<const GpuMaterial, kMaxMaterials> materials,
                    const LightList& lights, const FrameUniforms& frame, uint32_t px,
                    uint32_t py, uint32_t sampleIndex, const voxel::LodView& view,
                    std::span<const voxel::ObjectSlot> objects,
                    const voxel::WaterSurface* water) {
    const bool hasWater = water != nullptr && !water->empty();
    pt::Rng rng = pt::rngForSample(px, py, sampleIndex, frame.seed);
    const voxel::Ray primary = cameraRay(frame, px, py);
    const voxel::SceneHit first = sceneTrace(tree, view, objects, water, primary, kInf);
    if (!first.hit.hit)
        return pt::primaryMissRadiance(frame, normalize(primary.direction));
    if (first.hit.normal == ivec3{}) // camera inside a solid voxel
        return vec3{};

    ivec3 x = first.hit.voxel;
    uint32_t e = first.hit.lodLevel; // exponent of the current surface cell (s = 1 << e)
    ivec3 ng = first.hit.normal;     // face normal in the space of the hit
    uint32_t instance = first.instance;
    pt::Surface S = surfaceOfHit(materials, view, first.hit);
    // Hit point in the space of the hit: world for instance 0, the object's local space else.
    vec3 pL = first.localOrigin + first.localDir * first.hit.t;
    // M10: the current surface is water, and the incoming unit direction of the path.
    bool onWater = pt::isWaterSurface(frame, instance, e, S.material);
    vec3 dIn = normalize(primary.direction);

    vec3 L = S.emission; // light seen directly
    vec3 beta{1.0f};
    const uint32_t lightCount = uint32_t(lights.lights.size());

    // M10: a water event is not a bounce (it does not count against maxBounces); the number of
    // water events per path is capped at pt::kWaterEventCap instead (pt_common.hpp, "Bounces").
    // M13b: glass events likewise count against pt::kGlassEventCap.
    uint32_t bounces = 0;
    uint32_t waterEvents = 0;
    uint32_t glassEvents = 0;
    // M14c: the first surface was handled by ReSTIR (its emissive NEE is the resampled one and the
    // first bounce's light-voxel emission has weight 0, pt_common.hpp "ReSTIR DI (M14c)").
    bool restirFirst = false;
    bool firstSurface = true;
    // M13b glass state: `exiting` is set after an entering refraction (the march result and
    // direction are in gr / gd, the glass's ior in glassIor). `chain`: every event since the
    // primary hit was a water or glass event (the sun disk is then seen, pt_common.hpp).
    bool exiting = false;
    bool chain = true;
    // The current surface was reached from inside a glass body (a blocked march): its rays start
    // in the glass voxel `glassVoxel`, so a bounce continues as a march inside the glass.
    bool fromGlass = false;
    ivec3 glassVoxel{};
    pt::GlassMarch gr{};
    vec3 gd{};
    float glassIor = 1.5f;
    while (true) {
        pt::Bsdf bsdf;
        bool glassEvent = false;
        if (!onWater) {
            bsdf = pt::bsdfOf(materials[S.material], S.albedo, instance, e);
            glassEvent = exiting || bsdf.kind == pt::BsdfKind::Glass;
        }
        if (onWater) {
            if (waterEvents >= pt::kWaterEventCap)
                break;
            ++waterEvents;
        } else if (glassEvent) {
            if (glassEvents >= pt::kGlassEventCap)
                break;
            ++glassEvents;
        } else {
            if (bounces >= frame.maxBounces)
                break;
            ++bounces;
        }
        // Always draw all nine numbers, used or not, so the stream does not depend on the path.
        const float s0 = pt::rngNext(rng);
        const float s1 = pt::rngNext(rng);
        const float l0 = pt::rngNext(rng);
        const float l1 = pt::rngNext(rng);
        const float l2 = pt::rngNext(rng);
        const float l3 = pt::rngNext(rng);
        const float l4 = pt::rngNext(rng);
        const float b0 = pt::rngNext(rng);
        const float b1 = pt::rngNext(rng);
        const bool isFirst = firstSurface; // M14c: only the first iteration is the primary hit's
        firstSurface = false;

        // Surface frame: world surfaces exactly as M7; an object surface's normals and origin
        // are transformed from its local space (pt_common.hpp).
        const vec3 albedo = S.albedo;
        const int32_t s = int32_t(1) << e;
        vec3 ns{};
        vec3 ngf{};
        vec3 o{};
        vec3 od{};  // origin of this bounce's (or the water / glass event's) ray
        vec3 wd{};  // its unit direction
        float pBounce = 0.0f; // pdf of the bounce direction (MIS of its emission hit)
        if (glassEvent) {
            // Glass event (M13b, pt_common.hpp "Glass"): Fresnel choice with b0.
            if (!exiting) {
                const vec3 n(ng);
                const float ior = bsdf.ior;
                const float cosi = std::min(std::max(-dot(dIn, n), 0.0f), 1.0f);
                const float F = pt::fresnelDielectric(cosi, 1.0f / ior);
                if (b0 < F) {
                    wd = pt::waterReflect(dIn, n, cosi);
                    od = pt::offsetFromFace(x, ng, pL, 1);
                } else {
                    const vec3 d = pt::waterRefract(dIn, n, cosi, 1.0f / ior);
                    beta = beta * S.albedo;
                    gr = pt::glassMarch(materials.data(), tree, pt::waterOffset(x, ng, pL, true),
                                        d, x);
                    gd = d;
                    glassIor = ior;
                    exiting = true;
                    continue;
                }
            } else {
                if (gr.kind == pt::MarchKind::Blocked && gr.nOut != ivec3{}) {
                    // The march met an opaque voxel c': it is hit from inside the glass at its
                    // face -nOut (pt_common.hpp, "Exiting"); a specular hit, emission weight 1.
                    const voxel::VoxelAttr a{uint16_t(gr.surface & 0xFFFFu),
                                             uint16_t(gr.surface >> 16)};
                    const pt::Surface S2 = pt::surfaceOf(materials.data(), view.records.data(), 0,
                                                         pt::surfaceId(0, 0, a));
                    if (pt::luminance(S2.emission) > 0.0f)
                        L = L + beta * S2.emission;
                    x = gr.voxel + gr.nOut;
                    e = 0;
                    ng = -gr.nOut;
                    instance = 0;
                    S = S2;
                    pL = gr.point;
                    onWater = pt::isWaterSurface(frame, 0, 0, S2.material);
                    dIn = gd;
                    exiting = false;
                    fromGlass = !onWater;
                    glassVoxel = gr.voxel;
                    continue;
                }
                if (gr.kind != pt::MarchKind::Exit)
                    break;
                const vec3 n(gr.nOut);
                const float cosi = std::min(std::max(dot(gd, n), 0.0f), 1.0f);
                const float F = pt::fresnelDielectric(cosi, glassIor);
                if (b0 < F) {
                    gd = gd - n * (2.0f * cosi);
                    gr = pt::glassMarch(materials.data(), tree,
                                        pt::waterOffset(gr.voxel, gr.nOut, gr.point, true), gd,
                                        gr.voxel);
                    continue;
                }
                wd = pt::waterRefract(gd, -n, cosi, glassIor);
                od = pt::waterOffset(gr.voxel, gr.nOut, gr.point, false);
                exiting = false;
            }
        } else if (!onWater) {
            if (instance == 0) {
                ns = pt::shadingNormal(S.storedNormal, ng);
                ngf = vec3(ng);
                o = pt::offsetFromFace(x, ng, pL, s);
            } else {
                const voxel::Mat3x4& toWorld = objects[instance - 1].objectToWorld;
                ns = voxel::objectNormalToWorld(toWorld, pt::shadingNormal(S.storedNormal, ng));
                ngf = voxel::objectNormalToWorld(toWorld, vec3(ng));
                o = voxel::transformPoint(toWorld, pt::offsetFromFace(x, ng, pL, 1));
            }

            // M13b: a specular surface shades with n (ns, or ng when ns faces away from the
            // viewer); with neither facing the viewer it takes no NEE and the path stops.
            const bool spec = bsdf.kind == pt::BsdfKind::Specular;
            vec3 v{};
            if (spec) {
                v = -dIn;
                if (dot(ns, v) <= 0.0f)
                    ns = ngf;
                if (dot(ns, v) <= 0.0f)
                    break;
            }

            // Sun NEE (no MIS). M10: the term is multiplied by the water transmittance of the
            // segment to the sun (1 when no water is under the origin). M13b: and by the glass
            // shadow transmittance T.
            if (anyPositive(frame.sunRadiance)) {
                const vec3 l = pt::sampleCone(frame.sunDirection, frame.sunCosAngle, s0, s1);
                if (dot(l, ngf) > 0.0f && dot(l, ns) > 0.0f) {
                    bool visible = true;
                    vec3 T(1.0f);
                    bool crossed = false;
                    if (sceneOccluded(tree, view, objects, {o, l}, kTFar)) {
                        // Occluded; unless the first hit is a world glass voxel the walk
                        // can pass through.
                        const voxel::SceneHit h =
                            sceneTrace(tree, view, objects, nullptr, {o, l}, kTFar);
                        bool blocked = false;
                        const voxel::SceneHit last = glassShadowWalk(
                            tree, frame, materials, view, objects, nullptr, {o, l}, kTFar, h, T,
                            blocked);
                        visible = !blocked && !last.hit.hit;
                        crossed = true;
                    }
                    if (visible) {
                        vec3 Ls{};
                        if (spec) {
                            const vec3 f = pt::specularEval(bsdf, ns, v, l);
                            Ls = beta * f * frame.sunRadiance *
                                 (dot(l, ns) / pt::conePdf(frame.sunCosAngle));
                        } else {
                            Ls = beta * albedo / pt::kPi * frame.sunRadiance *
                                 (dot(l, ns) / pt::conePdf(frame.sunCosAngle));
                        }
                        if (crossed)
                            Ls = Ls * T;
                        if (hasWater)
                            Ls = Ls * pt::waterTransmit(water, o, l, kTFar);
                        L = L + Ls;
                    }
                }
            }

            // M14c: an eligible first surface takes the resampled emissive NEE instead of the next block.
            if (isFirst && frame.restirCandidates > 0 && lightCount > 0 && instance == 0 &&
                (!spec || bsdf.roughness >= pt::kGlossyRoughness)) {
                RestirSurface rs;
                rs.o = o;
                rs.ns = ns;
                rs.ng = ngf;
                rs.v = v;
                rs.albedo = albedo;
                rs.spec = spec;
                rs.bsdf = bsdf;
                rs.x = x;
                rs.s = s;
                restirFirst = true;
                L = L + restirDirect(tree, materials, lights, frame, px, py, sampleIndex, view,
                                     objects, water, rs);
            }
            // Emissive NEE with power-heuristic MIS against the bounce strategy.
            if (lightCount > 0 && !restirFirst) {
                const uint32_t j = pt::aliasSelect(lights.lights.data(), lightCount, l0, l1);
                const GpuLight& light = lights.lights[j];
                const ivec3 v3 = pt::lightVoxel(light);
                const vec3 Le = materials[pt::lightMaterial(light)].emission;
                vec3 q{};
                ivec3 nlI{};
                float pdfArea = 0.0f;
                // An object surface never lies in the world's light cell, so the test is skipped.
                const bool insideLight = instance == 0 && insideCell(x, s, v3);
                if (!insideLight && pt::sampleVoxelLight(v3, o, l2, l3, l4, q, nlI, pdfArea)) {
                    const vec3 d = q - o;
                    const float dist2 = dot(d, d);
                    const vec3 l = d / std::sqrt(dist2);
                    const vec3 nl(nlI);
                    const float cosL = -dot(l, nl);
                    const float cosS = dot(l, ns);
                    if (cosL > 0.0f && dot(l, ngf) > 0.0f && cosS > 0.0f) {
                        const float pdfLight =
                            pt::luminance(Le) / lights.totalPower * pdfArea * dist2 / cosL;
                        // A water surface between the surface and the light blocks it (M10).
                        // Visible when the world's first hit's cell contains v (pt_common.hpp,
                        // "Emissive NEE"): v itself at level 0; under the detail floor a collapsed
                        // cell containing v too. Identical to the GPU rule (pt_path.glsl).
                        voxel::SceneHit toLight =
                            sceneTrace(tree, view, objects, water, {o, d}, kLightRayTMax);
                        // A glass hit occludes like water: a bounce through the glass reaches the
                        // light with emission weight 1 (no walk here: it would count it twice).
                        const bool floorOn = view.minCell > 1;
                        if (toLight.instance == 0 && toLight.hit.hit &&
                            (toLight.hit.lodLevel == 0 || floorOn) &&
                            insideCell(toLight.hit.voxel, int32_t(1) << toLight.hit.lodLevel, v3)) {
                            // Level 0: power-heuristic MIS against the bounce. A collapsed cell
                            // under the floor is reached by NEE alone: weight 1 (the bounce gives
                            // it weight 0 below).
                            vec3 Ls{};
                            if (spec) {
                                const vec3 f = pt::specularEval(bsdf, ns, v, l);
                                const float wMis =
                                    toLight.hit.lodLevel == 0
                                        ? pt::misPower(pdfLight, pt::specularPdf(bsdf, ns, v, l))
                                        : 1.0f;
                                Ls = beta * f * Le * (cosS / pdfLight) * wMis;
                            } else {
                                const float wMis = toLight.hit.lodLevel == 0
                                                       ? pt::misPower(pdfLight, cosS / pt::kPi)
                                                       : 1.0f;
                                Ls = beta * albedo / pt::kPi * Le * (cosS / pdfLight) * wMis;
                            }
                            if (hasWater)
                                Ls = Ls * pt::waterTransmit(water, o, l, std::sqrt(dist2));
                            L = L + Ls;
                        }
                    }
                }
            }

            if (!spec) {
                // Cosine bounce.
                const vec3 wi = pt::sampleCosineHemisphere(ns, b0, b1);
                if (dot(wi, ngf) <= 0.0f)
                    break;
                beta = beta * albedo;
                pBounce = dot(wi, ns) / pt::kPi;
                wd = wi;
            } else {
                // Specular bounce: lobe choice with b0 (pt_common.hpp "Bounce at a specular
                // surface").
                const float pSpec = pt::specularLobeProb(bsdf, ns, v);
                vec3 wi{};
                if (b0 < pSpec) {
                    const float u = std::min(b0 / pSpec, pt::kOneMinusUlp);
                    wi = pt::sampleGgxVndf(ns, v, bsdf.alpha, u, b1);
                } else {
                    const float u = std::min((b0 - pSpec) / (1.0f - pSpec), pt::kOneMinusUlp);
                    wi = pt::sampleCosineHemisphere(ns, u, b1);
                }
                if (dot(wi, ngf) <= 0.0f || dot(wi, ns) <= 0.0f)
                    break;
                const float p = pt::specularPdf(bsdf, ns, v, wi);
                if (!(p > 0.0f))
                    break;
                const vec3 f = pt::specularEval(bsdf, ns, v, wi);
                beta = beta * (f * dot(wi, ns) / p);
                pBounce = p;
                wd = wi;
            }
            chain = false;
            od = o;
        } else {
            // Water event (M10, pt_common.hpp): Fresnel choice with b0; beta unchanged.
            const vec3 n(ng);
            const float cosi = std::min(std::max(-dot(dIn, n), 0.0f), 1.0f);
            const float F = pt::waterFresnel(cosi, pt::waterF0(voxel::kWaterIor));
            if (b0 < F) {
                wd = pt::waterReflect(dIn, n, cosi);
                od = pt::waterOffset(x, ng, pL, false);
            } else {
                wd = pt::waterRefract(dIn, n, cosi, 1.0f / voxel::kWaterIor);
                od = pt::waterOffset(x, ng, pL, true);
            }
        }

        if (fromGlass) {
            // The bounce leaves a surface reached from inside glass: its origin is in the glass
            // voxel (pt_common.hpp, "Exiting"), so the ray marches on inside the body.
            fromGlass = false;
            gr = pt::glassMarch(materials.data(), tree, od, wd, glassVoxel);
            gd = wd;
            exiting = true;
            continue;
        }
        const voxel::SceneHit scene = sceneTrace(tree, view, objects, water, {od, wd}, kTFar);
        const voxel::RayHit& hit = scene.hit;
        // Water absorption of the segment (M10): multiplies beta before the hit is used.
        if (hasWater)
            beta = beta * pt::waterTransmit(water, od, wd, hit.hit ? hit.t : kTFar);
        if (!hit.hit) {
            // A pure delta chain from the camera sees the sun disk (M13b).
            L = L + beta * (chain ? pt::primaryMissRadiance(frame, wd) : pt::skyRadiance(frame, wd));
            break;
        }
        if (hit.normal == ivec3{}) // started inside a solid voxel
            break;

        const pt::Surface S2 = surfaceOfHit(materials, view, hit);
        const vec3 Le2 = S2.emission;
        const vec3 ny = scene.instance == 0 ? vec3(hit.normal) : scene.worldNormal;
        const float lumLe = pt::luminance(Le2);
        // M10: a water hit, or any hit after a water (or glass) event, is specular (weight 1
        // emission).
        const bool hitWater = pt::isWaterSurface(frame, scene.instance, hit.lodLevel, S2.material);
        const bool specular = onWater || glassEvent || hitWater;
        if (scene.instance > 0) {
            // An object: objects are never in the light list, so the bounce gets weight 1.
            if (lumLe > 0.0f && -dot(wd, ny) > 0.0f)
                L = L + beta * Le2;
        } else if (hit.lodLevel == 0 && !specular && restirFirst) {
            // M14c: the first bounce's light-voxel emission is ReSTIR's alone (weight 0).
        } else if (hit.lodLevel == 0 && !specular) {
            // A voxel: add its emission with MIS against light sampling.
            const uint32_t nF = pt::facingFaceCount(hit.voxel, o);
            const float cosL = -dot(wd, ny);
            const float dist2 = hit.t * hit.t;
            if (lumLe > 0.0f && lightCount > 0 && nF > 0 && cosL > 0.0f) {
                const float pdfLight =
                    lumLe / lights.totalPower * (1.0f / float(nF)) * dist2 / cosL;
                L = L + beta * Le2 * pt::misPower(pBounce, pdfLight);
            }
        } else if (view.minCell > 1 && !specular && lightCount > 0) {
            // Under the detail floor a collapsed emissive cell is reached by NEE (pt_common.hpp,
            // "Emissive NEE"): the bounce takes it with weight 0.
        } else {
            // A collapsed cell (no floor) or a specular hit: NEE never counts it, so weight 1.
            if (lumLe > 0.0f && -dot(wd, ny) > 0.0f)
                L = L + beta * Le2;
        }

        restirFirst = false;
        x = hit.voxel;
        e = hit.lodLevel;
        ng = hit.normal;
        instance = scene.instance;
        S = S2;
        pL = scene.localOrigin + scene.localDir * hit.t;
        onWater = hitWater;
        dIn = wd;
    }
    return L;
}

} // namespace

vec3 tracePathSample(voxel::TreeView tree,
                     std::span<const GpuMaterial, kMaxMaterials> materials,
                     const LightList& lights, const FrameUniforms& frame, uint32_t px,
                     uint32_t py, uint32_t sampleIndex, const voxel::LodData* lod,
                     std::span<const voxel::ObjectSlot> objects,
                     const voxel::WaterSurface* water) {
    const voxel::LodView view = lodView(lod, frame);
    const vec3 L = traceUnchecked(tree, materials, lights, frame, px, py, sampleIndex, view,
                                  objects, water);
    return finiteNonNegative(L) ? L : vec3{};
}

PtImage renderReference(voxel::TreeView tree,
                        std::span<const GpuMaterial, kMaxMaterials> materials,
                        const LightList& lights, const FrameUniforms& frame, uint32_t samples,
                        uint32_t threads, const voxel::LodData* lod,
                        std::span<const voxel::ObjectSlot> objects,
                        const voxel::WaterSurface* water) {
    TV_ASSERT(samples >= 1, "samples=%u", samples);

    PtImage image;
    image.width = frame.width;
    image.height = frame.height;
    image.samples = samples;
    const size_t count = size_t(frame.width) * size_t(frame.height);
    image.mean.assign(count, vec3{});
    image.lumSecondMoment.assign(count, 0.0f);
    if (count == 0)
        return image;

    if (threads == 0)
        threads = std::max(1u, std::thread::hardware_concurrency());
    threads = std::min(threads, frame.height);

    // Rows are dealt round-robin to the workers. Each pixel's samples are summed in a fixed
    // order by one thread, so the result does not depend on the thread count.
    const auto renderRows = [&](uint32_t firstRow, uint32_t rowStep) {
        const double inv = 1.0 / double(samples);
        for (uint32_t py = firstRow; py < frame.height; py += rowStep) {
            for (uint32_t px = 0; px < frame.width; ++px) {
                double sumR = 0.0, sumG = 0.0, sumB = 0.0, sumLum2 = 0.0;
                for (uint32_t s = 0; s < samples; ++s) {
                    const vec3 c = tracePathSample(tree, materials, lights, frame, px, py, s,
                                                   lod, objects, water);
                    sumR += double(c.x);
                    sumG += double(c.y);
                    sumB += double(c.z);
                    const double lum = double(pt::luminance(c));
                    sumLum2 += lum * lum;
                }
                const size_t index = size_t(py) * frame.width + px;
                image.mean[index] = vec3(float(sumR * inv), float(sumG * inv), float(sumB * inv));
                image.lumSecondMoment[index] = float(sumLum2 * inv);
            }
        }
    };

    if (threads <= 1) {
        renderRows(0, 1);
    } else {
        std::vector<std::thread> workers;
        workers.reserve(threads);
        for (uint32_t t = 0; t < threads; ++t)
            workers.emplace_back(renderRows, t, threads);
        for (std::thread& worker : workers)
            worker.join();
    }
    return image;
}

} // namespace tv
