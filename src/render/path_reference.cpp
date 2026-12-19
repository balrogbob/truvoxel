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
    uint32_t bounces = 0;
    uint32_t waterEvents = 0;
    while (true) {
        if (onWater) {
            if (waterEvents >= pt::kWaterEventCap)
                break;
            ++waterEvents;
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

        // Surface frame: world surfaces exactly as M7; an object surface's normals and origin
        // are transformed from its local space (pt_common.hpp).
        const vec3 albedo = S.albedo;
        const int32_t s = int32_t(1) << e;
        vec3 ns{};
        vec3 ngf{};
        vec3 o{};
        vec3 od{};  // origin of this bounce's (or the water event's) ray
        vec3 wd{};  // its unit direction
        if (!onWater) {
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

            // Sun NEE (no MIS). M10: the term is multiplied by the water transmittance of the
            // segment to the sun (1 when no water is under the origin).
            if (anyPositive(frame.sunRadiance)) {
                const vec3 l = pt::sampleCone(frame.sunDirection, frame.sunCosAngle, s0, s1);
                if (dot(l, ngf) > 0.0f && dot(l, ns) > 0.0f) {
                    if (!sceneOccluded(tree, view, objects, {o, l}, kTFar)) {
                        vec3 Ls = beta * albedo / pt::kPi * frame.sunRadiance *
                                  (dot(l, ns) / pt::conePdf(frame.sunCosAngle));
                        if (hasWater)
                            Ls = Ls * pt::waterTransmit(water, o, l, kTFar);
                        L = L + Ls;
                    }
                }
            }

            // Emissive NEE with power-heuristic MIS against the bounce strategy.
            if (lightCount > 0) {
                const uint32_t j = pt::aliasSelect(lights.lights.data(), lightCount, l0, l1);
                const GpuLight& light = lights.lights[j];
                const ivec3 v = pt::lightVoxel(light);
                const vec3 Le = materials[pt::lightMaterial(light)].emission;
                vec3 q{};
                ivec3 nlI{};
                float pdfArea = 0.0f;
                // An object surface never lies in the world's light cell, so the test is skipped.
                const bool insideLight = instance == 0 && insideCell(x, s, v);
                if (!insideLight && pt::sampleVoxelLight(v, o, l2, l3, l4, q, nlI, pdfArea)) {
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
                        const voxel::SceneHit toLight =
                            sceneTrace(tree, view, objects, water, {o, d}, kLightRayTMax);
                        const bool floorOn = view.minCell > 1;
                        if (toLight.instance == 0 && toLight.hit.hit &&
                            (toLight.hit.lodLevel == 0 || floorOn) &&
                            insideCell(toLight.hit.voxel, int32_t(1) << toLight.hit.lodLevel, v)) {
                            // Level 0: power-heuristic MIS against the bounce. A collapsed cell
                            // under the floor is reached by NEE alone: weight 1 (the bounce gives
                            // it weight 0 below).
                            const float wMis = toLight.hit.lodLevel == 0
                                                   ? pt::misPower(pdfLight, cosS / pt::kPi)
                                                   : 1.0f;
                            vec3 Ls = beta * albedo / pt::kPi * Le * (cosS / pdfLight) * wMis;
                            if (hasWater)
                                Ls = Ls * pt::waterTransmit(water, o, l, std::sqrt(dist2));
                            L = L + Ls;
                        }
                    }
                }
            }

            // Cosine bounce.
            const vec3 wi = pt::sampleCosineHemisphere(ns, b0, b1);
            if (dot(wi, ngf) <= 0.0f)
                break;
            beta = beta * albedo;
            od = o;
            wd = wi;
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

        const voxel::SceneHit scene = sceneTrace(tree, view, objects, water, {od, wd}, kTFar);
        const voxel::RayHit& hit = scene.hit;
        // Water absorption of the segment (M10): multiplies beta before the hit is used.
        if (hasWater)
            beta = beta * pt::waterTransmit(water, od, wd, hit.hit ? hit.t : kTFar);
        if (!hit.hit) {
            L = L + beta * pt::skyRadiance(frame, wd);
            break;
        }
        if (hit.normal == ivec3{}) // started inside a solid voxel
            break;

        const pt::Surface S2 = surfaceOfHit(materials, view, hit);
        const vec3 Le2 = S2.emission;
        const vec3 ny = scene.instance == 0 ? vec3(hit.normal) : scene.worldNormal;
        const float lumLe = pt::luminance(Le2);
        // M10: a water hit, or any hit after a water event, is specular (weight 1 emission).
        const bool hitWater = pt::isWaterSurface(frame, scene.instance, hit.lodLevel, S2.material);
        const bool specular = onWater || hitWater;
        if (scene.instance > 0) {
            // An object: objects are never in the light list, so the bounce gets weight 1.
            if (lumLe > 0.0f && -dot(wd, ny) > 0.0f)
                L = L + beta * Le2;
        } else if (hit.lodLevel == 0 && !specular) {
            // A voxel: add its emission with MIS against light sampling.
            const uint32_t nF = pt::facingFaceCount(hit.voxel, o);
            const float cosL = -dot(wd, ny);
            const float dist2 = hit.t * hit.t;
            if (lumLe > 0.0f && lightCount > 0 && nF > 0 && cosL > 0.0f) {
                const float pdfLight =
                    lumLe / lights.totalPower * (1.0f / float(nF)) * dist2 / cosL;
                L = L + beta * Le2 * pt::misPower(dot(wd, ns) / pt::kPi, pdfLight);
            }
        } else if (view.minCell > 1 && !specular && lightCount > 0) {
            // Under the detail floor a collapsed emissive cell is reached by NEE (pt_common.hpp,
            // "Emissive NEE"): the bounce takes it with weight 0.
        } else {
            // A collapsed cell (no floor) or a specular hit: NEE never counts it, so weight 1.
            if (lumLe > 0.0f && -dot(wd, ny) > 0.0f)
                L = L + beta * Le2;
        }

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
