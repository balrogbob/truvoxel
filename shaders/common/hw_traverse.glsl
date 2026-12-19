// Hardware scene ray cast (M11, docs/PLAN.md §3.1): tvTraceSceneObjectsHw, the "hw" counterpart
// of tvTraceSceneObjects (scene_traverse.glsl). Included by scene_traverse.glsl only when
// TV_HW_RT is defined (the "hw" shader variant, gpu/pipelines.hpp); it needs GL_EXT_ray_query.
//
// Boxes (voxel/hw_boxes.hpp has the full rules): the world is a set of aligned boxes in the
// TLAS (render/hw_scene.hpp), fine boxes (16^3, kind walk) and, with LOD on, coarse boxes
// (kind cell). Each object slot is an instance of the unit AABB, its SBT record offset is
// TV_HW_KIND_OBJECT and its custom index is the slot. The ray query visits the AABB candidates
// (an AABB test only, inflated by kHwBoxInflate: it culls, never decides a hit). Each candidate
// is then traced exactly on the CPU side of the shader:
//   world candidate: box = the packed primitive prims[customIndex + primitiveIndex]
//     (unpack: min, e), h = tvTraceRayBox(..., curMax, box, kind), kind from the SBT offset.
//   object candidate: slot = customIndex; if the instance is TV_INSTANCE_ACTIVE, the ray in
//     object space (tvXformPoint / tvXformVector with worldToObject) traced by tvTraceRay with
//     tvLodOff(), exactly as tvTraceSceneObjects does.
// curMax = best.hit ? best.t : tMax at the moment the candidate is processed.
//
// Hit rule (order independent: the result does not depend on the order the candidates come
// in, so the ray query's traversal order only affects speed; this is the rule of
// tvTraceSceneObjects, with the hw world rule of hw_boxes.hpp):
//   1. the smaller t wins;
//   2. on equal t a world hit beats an object hit;
//   3. world vs world: hwBetter (smaller voxel z, then y, then x, then smaller level);
//   4. object vs object: the smaller slot.
// Only a replacing hit is committed (rayQueryGenerateIntersectionEXT(q, h.t)); the result is
// the shader's own best (TvSceneHit), not the committed intersection. The steps are the sum
// over all candidates. stopAtFirst: the first hit found is returned (occlusion needs hit.hit).
//
// Why this equals the compute backend (tvTraceSceneObjects) except in grazing cases: the boxes
// cover every solid cell and a ray reaches a cell by entering its box, where tvTraceRayBox
// reports it at the entry t tvTraceRay would give (hw_boxes.hpp, "Why this covers raycast()").
// Ties and grazing rays (through a cell edge or corner) may visit a different voxel, exactly as
// raycast() and raycastReference() may (raycast.hpp). Empty-box and out-of-range rays give the
// same misses. The candidate set is pruned by the TLAS cull mask and the ray's tMax (tMaxQ).
//
// Non-finite origin/dir, a zero direction, or a tMax that is NaN or negative (-inf included):
// the same miss tvTraceRay returns (steps 0), no query. rayQueryInitializeEXT needs Tmax >= Tmin
// (= 0 here), so a negative tMax must never reach it. tMax = +inf is traced, with TV_FAR as the
// query's tMax.
#ifndef TV_HW_TRAVERSE_GLSL
#define TV_HW_TRAVERSE_GLSL

#extension GL_EXT_ray_query : require

#include "common/gpu_types.glsl"
#include "common/voxel_traverse.glsl"

// hw rule, world vs world (hw_boxes.hpp hwBetter): a strictly better than b (both hits).
bool tvHwWorldBetter(TvHit a, TvHit b) {
    if (a.voxel.z != b.voxel.z) return a.voxel.z < b.voxel.z;
    if (a.voxel.y != b.voxel.y) return a.voxel.y < b.voxel.y;
    if (a.voxel.x != b.voxel.x) return a.voxel.x < b.voxel.x;
    return a.level < b.level;
}

// Does a world hit h replace the best s (s.hit may be a miss)?
bool tvHwWorldWins(TvSceneHit s, TvHit h) {
    if (!s.hit.hit) return true;
    if (h.t < s.hit.t) return true;
    if (h.t > s.hit.t) return false;
    if (s.instance != 0u) return true;   // equal t: world beats object
    return tvHwWorldBetter(h, s.hit);
}

// Does an object hit at t with instance (slot + 1) replace the best s?
bool tvHwObjectWins(TvSceneHit s, float t, uint instance) {
    if (!s.hit.hit) return true;
    if (t < s.hit.t) return true;
    if (t > s.hit.t) return false;
    if (s.instance == 0u) return false;  // equal t: world beats object
    return instance < s.instance;        // object vs object: smaller slot
}

// Nearest hit over the world (through the TLAS boxes) and the frame's objects. Same contract as
// tvTraceSceneObjects (scene_traverse.glsl), with the frame's hw TLAS (f.hwTlas, cull mask
// f.hwCullMask != 0). stopAtFirst: returns at the first hit found.
TvSceneHit tvTraceSceneObjectsHw(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                                 TvFrameUniforms f, vec3 origin, vec3 dir, float tMax,
                                 bool stopAtFirst) {
    TvSceneHit s;
    s.instance = 0u;
    s.localOrigin = origin;
    s.localDir = dir;

    // Miss cases of tvTraceRay (non-finite, zero direction): no query. tvTraceRay returns
    // immediately for these (steps 0).
    // tMax = +inf is a valid input (query tMax TV_FAR). tMax >= 0.0 is false for NaN and for any
    // negative tMax (-inf included); those take the same miss, since a query needs Tmax >= Tmin.
    bool nonZero = false;
    bool finite = tMax >= 0.0;
    for (int a = 0; a < 3; ++a) {
        if (!tvIsFinite(origin[a]) || !tvIsFinite(dir[a])) {
            finite = false;
        }
        nonZero = nonZero || abs(dir[a]) >= 1.0e-30;
    }
    if (!finite || !nonZero) {
        s.hit = tvTraceRay(nodes, attrs, lod, rootLevel, origin, dir, tMax);
        s.worldNormal = vec3(s.hit.normal);
        return s;
    }
    s.hit.hit = false;
    s.hit.t = 0.0;
    s.hit.voxel = ivec3(0);
    s.hit.normal = ivec3(0);
    s.hit.attr = 0u;
    s.hit.steps = 0u;
    s.hit.level = 0u;
    s.worldNormal = vec3(0.0);

    // Query tMax: the given one when finite, else a large finite stand-in (TV_FAR).
    const float tMaxQ = tvIsFinite(tMax) ? tMax : TV_FAR;
    rayQueryEXT q;
    rayQueryInitializeEXT(q, accelerationStructureEXT(f.hwTlas),
                          stopAtFirst ? gl_RayFlagsTerminateOnFirstHitEXT : gl_RayFlagsNoneEXT,
                          f.hwCullMask, origin, 0.0, dir, tMaxQ);

    TvHwPrimRef prims = TvHwPrimRef(f.hwPrims);
    TvInstanceRef instances = TvInstanceRef(f.instances);
    uint steps = 0u;
    while (rayQueryProceedEXT(q)) {
        if (rayQueryGetIntersectionTypeEXT(q, false) != gl_RayQueryCandidateIntersectionAABBEXT) {
            continue;
        }
        const uint kind = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(q, false);
        const uint idx = rayQueryGetIntersectionInstanceCustomIndexEXT(q, false);
        const uint prim = rayQueryGetIntersectionPrimitiveIndexEXT(q, false);
        const float curMax = s.hit.hit ? s.hit.t : tMax;

        if (kind == TV_HW_KIND_OBJECT) {
            // Object instance: slot = custom index. Inactive slots are skipped (as the compute walk).
            const TvInstance inst = instances.i[idx];
            if ((inst.flags & TV_INSTANCE_ACTIVE) == 0u) {
                continue;
            }
            const vec3 oL = tvXformPoint(inst.worldToObject, origin);
            const vec3 dL = tvXformVector(inst.worldToObject, dir);
            const TvHit oh = tvTraceRay(TvNodeRef(inst.nodes), TvAttrRef(inst.attrs), tvLodOff(),
                                        inst.rootLevel, oL, dL, curMax);
            steps += oh.steps;
            if (oh.hit && tvHwObjectWins(s, oh.t, idx + 1u)) {
                s.hit = oh;
                s.instance = idx + 1u;
                s.worldNormal = tvObjectNormal(inst.objectToWorld, vec3(oh.normal));
                s.localOrigin = oL;
                s.localDir = dL;
                // stopAtFirst: the query is abandoned, so no committed intersection is needed.
                if (stopAtFirst) {
                    break;
                }
                rayQueryGenerateIntersectionEXT(q, oh.t);
            }
        } else {
            // World box: unpack HwBox (hw_boxes.hpp Packing).
            const uvec2 pk = prims.p[idx + prim];
            const ivec3 bmin = ivec3(int(pk.x & 0xFFFFu), int(pk.x >> 16), int(pk.y & 0xFFFFu));
            const uint boxExp = (pk.y >> 16) & 0xFFu;
            const TvHit h = tvTraceRayBox(nodes, attrs, lod, rootLevel, origin, dir, curMax, bmin,
                                          boxExp, kind);
            steps += h.steps;
            if (h.hit && tvHwWorldWins(s, h)) {
                s.hit = h;
                s.instance = 0u;
                s.worldNormal = vec3(h.normal);
                s.localOrigin = origin;
                s.localDir = dir;
                // stopAtFirst: the query is abandoned, so no committed intersection is needed.
                if (stopAtFirst) {
                    break;
                }
                rayQueryGenerateIntersectionEXT(q, h.t);
            }
        }
    }
    s.hit.steps = steps;
    return s;
}

#endif // TV_HW_TRAVERSE_GLSL
