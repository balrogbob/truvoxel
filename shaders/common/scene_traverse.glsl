// Scene ray cast (M8): the world tree plus the moving voxel objects of the frame, found through
// the instance BVH. GLSL mirror of voxel::raycastScene / occludedScene (src/voxel/object.hpp
// has the full rule: world first as instance 0, then every active slot whose world bounds the
// segment meets, object ray in object space with tMax' = best.t, no LOD; an object hit
// replaces best iff t < best.t, or t == best.t and slot + 1 < best.instance).
//
// BVH walk: an explicit stack (TV_BVH_STACK = 32 entries; depth <= 14 for kMaxObjectSlots)
// starting at node 0 when bvhNodeCount > 0. A node is visited iff the ray segment
// [0, tCur] meets its box (tvRayBox below, inclusive), tCur = best.hit ? best.t : tMax at the
// moment it is popped. Children are pushed far first (the child whose box entry t is
// smaller is visited first; ties: leftOrFirst first). Leaves test each slot's own box
// (the slot's worldBounds are not on the GPU: the leaf box test uses the leaf node's box,
// then each slot is traced if TV_INSTANCE_ACTIVE). Because the hit rule is order independent,
// the walk order only affects speed.
//
// Transforms (voxel/object.hpp): tvXformPoint(m, p).i = ((a * p.x + b * p.y) + c * p.z) + d,
// tvXformVector(m, v).i = (a * v.x + b * v.y) + c * v.z, every operation `precise`.
#ifndef TV_SCENE_TRAVERSE_GLSL
#define TV_SCENE_TRAVERSE_GLSL

#include "common/gpu_types.glsl"
#include "common/voxel_traverse.glsl"
#include "common/water_traverse.glsl"

#define TV_BVH_STACK 32

struct TvSceneHit {
    TvHit hit;          // as tvTraceRay; object hits: object-local voxel/normal, level 0,
                        // attr = VoxelAttr; steps = sum over all traversals of the cast
    uint instance;      // 0 = world (or miss), slot + 1 = object
    vec3 worldNormal;   // vec3(hit.normal) for the world; objectToWorld vector of it for objects
    vec3 localOrigin;   // ray in the hit's space (world: the input ray unchanged); the hit
    vec3 localDir;      // point there is localOrigin + localDir * hit.t (precise)
};

vec3 tvXformPoint(vec4 m[3], vec3 p);
vec3 tvXformVector(vec4 m[3], vec3 v);
// M13c: world face normal of an object-space axis normal: tvXformVector(objectToWorld, n) / k
// (object.cpp worldNormal; k read from the matrix, see tvInvScale).
vec3 tvObjectNormal(vec4 m[3], vec3 n);

// M11: the hardware scene walk (ray query over the TLAS, per-candidate boxes and objects;
// hw_traverse.glsl). Only in the "hw" variant (TV_HW_RT); the plain shaders never see it.
#if defined(TV_HW_RT)
#include "common/hw_traverse.glsl"
#endif

// Slab test of the segment origin + dir * [0, tMax] against box [bmin, bmax] (inclusive),
// written to give the same answer as the CPU's slab test in object.cpp: per axis with
// dir != 0: t0 = (bmin - o) * inv, t1 = (bmax - o) * inv (inv = 1 / dir, `precise`), sorted;
// dir == 0: inside iff bmin <= o <= bmax. tEntry = max(0, max of t0), tExit = min(tMax, min of
// t1); meets iff tEntry <= tExit. Returns tEntry in `entry`.
bool tvRayBox(vec3 origin, vec3 invDir, vec3 dir, vec3 bmin, vec3 bmax, float tMax, out float entry);

// Nearest hit along (origin, dir) with t <= tMax over the world (with LOD state lod) and the
// frame's objects (f.instances / f.bvhNodes / f.bvhLeafSlots; none when f.bvhNodeCount == 0,
// then this is tvTraceRay exactly).
TvSceneHit tvTraceScene(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                        TvFrameUniforms f, vec3 origin, vec3 dir, float tMax);

// tvTraceScene(...).hit.hit with the same arguments (t <= tMax, like tvTraceRay), but may stop
// at the first hit found.
bool tvOccludedScene(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                     TvFrameUniforms f, vec3 origin, vec3 dir, float tMax);

// tvXformPoint / tvXformVector: rows m[0], m[1], m[2] = (a, b, c, d) (GpuInstance matrices).
vec3 tvXformPoint(vec4 m[3], vec3 p) {
    vec3 r;
    for (int k = 0; k < 3; ++k) {
        precise float x = ((m[k].x * p.x + m[k].y * p.y) + m[k].z * p.z) + m[k].w;
        r[k] = x;
    }
    return r;
}

vec3 tvXformVector(vec4 m[3], vec3 v) {
    vec3 r;
    for (int k = 0; k < 3; ++k) {
        precise float x = (m[k].x * v.x + m[k].y * v.y) + m[k].z * v.z;
        r[k] = x;
    }
    return r;
}

vec3 tvObjectNormal(vec4 m[3], vec3 n) {
    return tvXformVector(m, n) * tvInvScale(m);
}

bool tvRayBox(vec3 origin, vec3 invDir, vec3 dir, vec3 bmin, vec3 bmax, float tMax, out float entry) {
    precise float tEntry = 0.0;   // max(0, max of the entry parameters)
    precise float tExit = tMax;   // min(tMax, min of the exit parameters)
    for (int a = 0; a < 3; ++a) {
        if (abs(dir[a]) < 1.0e-30) { // as object.cpp (kTinyDir)
            if (origin[a] < bmin[a] || origin[a] > bmax[a]) {
                entry = 0.0;
                return false;
            }
            continue;
        }
        precise float t0 = (bmin[a] - origin[a]) * invDir[a];
        precise float t1 = (bmax[a] - origin[a]) * invDir[a];
        if (t0 > t1) {
            precise float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        tEntry = t0 > tEntry ? t0 : tEntry;
        tExit = t1 < tExit ? t1 : tExit;
    }
    entry = tEntry;
    return tEntry <= tExit;
}

// The world and object walk shared by tvTraceScene and tvOccludedScene (stopAtFirst true:
// returns as soon as any hit with t <= tMax is found). tBegin (M14b beam pre-pass): the world walk
// starts at t >= tBegin; the objects are traced from t = 0 as always.
TvSceneHit tvTraceSceneObjects(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                               TvFrameUniforms f, vec3 origin, vec3 dir, float tMax, bool stopAtFirst,
                               float tBegin) {
    TvSceneHit s;
    s.hit = tvTraceRayFrom(nodes, attrs, lod, rootLevel, origin, dir, tMax, tBegin);
    s.instance = 0u;
    s.worldNormal = vec3(s.hit.normal);
    s.localOrigin = origin;
    s.localDir = dir;
    if (f.bvhNodeCount == 0u || (stopAtFirst && s.hit.hit)) {
        return s;
    }

    // Reciprocal direction for the box tests (0 where the component is 0; never read then).
    vec3 invDir;
    for (int a = 0; a < 3; ++a) {
        precise float inv = dir[a] != 0.0 ? 1.0 / dir[a] : 0.0;
        invDir[a] = inv;
    }

    TvBvhNodeRef bvh = TvBvhNodeRef(f.bvhNodes);
    TvInstanceRef instances = TvInstanceRef(f.instances);
    TvUintListRef leafSlots = TvUintListRef(f.bvhLeafSlots);
    uint steps = s.hit.steps;

    uint stack[TV_BVH_STACK];
    uint sp = 0u;
    stack[sp] = 0u;
    sp = 1u;
    while (sp > 0u) {
        sp -= 1u;
        const uint ni = stack[sp];
        const TvBvhNode node = bvh.n[ni];
        float entry;
        const float tCurNode = s.hit.hit ? s.hit.t : tMax;
        if (!tvRayBox(origin, invDir, dir, node.bmin, node.bmax, tCurNode, entry)) {
            continue;
        }

        if (node.count > 0u) {
            for (uint j = 0u; j < node.count; ++j) {
                const uint slot = leafSlots.v[node.leftOrFirst + j];
                const TvInstance inst = instances.i[slot];
                if ((inst.flags & TV_INSTANCE_ACTIVE) == 0u) {
                    continue;
                }
                const float tMaxObj = s.hit.hit ? s.hit.t : tMax;
                const vec3 oL = tvXformPoint(inst.worldToObject, origin);
                const vec3 dL = tvXformVector(inst.worldToObject, dir);
                const TvHit oh = tvTraceRay(TvNodeRef(inst.nodes), TvAttrRef(inst.attrs), tvLodOff(),
                                            inst.rootLevel, oL, dL, tMaxObj);
                steps += oh.steps;
                if (oh.hit && (!s.hit.hit || oh.t < s.hit.t ||
                               (oh.t == s.hit.t && slot + 1u < s.instance))) {
                    s.hit = oh;
                    s.instance = slot + 1u;
                    s.worldNormal = tvObjectNormal(inst.objectToWorld, vec3(oh.normal));
                    s.localOrigin = oL;
                    s.localDir = dL;
                    if (stopAtFirst) {
                        s.hit.steps = steps;
                        return s;
                    }
                }
            }
        } else {
            const uint c0 = node.leftOrFirst;
            const uint c1 = node.leftOrFirst + 1u;
            const TvBvhNode n0 = bvh.n[c0];
            const TvBvhNode n1 = bvh.n[c1];
            float e0;
            float e1;
            const bool m0 = tvRayBox(origin, invDir, dir, n0.bmin, n0.bmax, tCurNode, e0);
            const bool m1 = tvRayBox(origin, invDir, dir, n1.bmin, n1.bmax, tCurNode, e1);
            // Far child pushed first so the nearer one is popped first (ties: c0 nearer).
            if (m0 && m1) {
                if (e0 <= e1) {
                    stack[sp] = c1;
                    stack[sp + 1u] = c0;
                } else {
                    stack[sp] = c0;
                    stack[sp + 1u] = c1;
                }
                sp += 2u;
            } else if (m0) {
                stack[sp] = c0;
                sp += 1u;
            } else if (m1) {
                stack[sp] = c1;
                sp += 1u;
            }
        }
    }
    s.hit.steps = steps;
    return s;
}

// M10 (object.hpp, raycastScene with water): the water is cast after the world and the objects,
// with tMax' = best.hit ? best.t : tMax; its hit replaces best iff t < best.t (ties keep the
// world or an object). Water hits have instance 0 and the water material. Shadow queries skip it.
// The world and the objects without the water: the geometry hits only (the sun shadow walk of
// M13b ignores water, pt_common.hpp "Glass shadow transmittance").
TvSceneHit tvTraceSceneGeomFrom(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                                TvFrameUniforms f, vec3 origin, vec3 dir, float tMax, bool stopAtFirst,
                                float tBegin) {
#if defined(TV_HW_RT)
    // hw variant with the TLAS in use (hwCullMask != 0): the ray query walk. Otherwise the compute walk.
    return f.hwCullMask != 0u
               ? tvTraceSceneObjectsHw(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, stopAtFirst)
               : tvTraceSceneObjects(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, stopAtFirst, tBegin);
#else
    return tvTraceSceneObjects(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, stopAtFirst, tBegin);
#endif
}

TvSceneHit tvTraceSceneGeom(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                            TvFrameUniforms f, vec3 origin, vec3 dir, float tMax, bool stopAtFirst) {
    return tvTraceSceneGeomFrom(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, stopAtFirst, 0.0);
}

TvSceneHit tvTraceSceneImpl(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                            TvFrameUniforms f, vec3 origin, vec3 dir, float tMax, bool stopAtFirst,
                            float tBegin) {
    TvSceneHit s = tvTraceSceneGeomFrom(nodes, attrs, lod, rootLevel, f, origin, dir, tMax,
                                        stopAtFirst, tBegin);
    if (!stopAtFirst && f.waterWidth != 0u) {
        const float wMax = s.hit.hit ? s.hit.t : tMax;
        const TvHit wh = tvTraceWater(f, origin, dir, wMax);
        const uint total = s.hit.steps + wh.steps;
        if (wh.hit && (!s.hit.hit || wh.t < s.hit.t)) {
            s.hit = wh;
            s.instance = 0u;
            s.worldNormal = vec3(wh.normal);
            s.localOrigin = origin;
            s.localDir = dir;
        }
        s.hit.steps = total;
    }
    return s;
}

TvSceneHit tvTraceScene(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                        TvFrameUniforms f, vec3 origin, vec3 dir, float tMax) {
    return tvTraceSceneImpl(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, false, 0.0);
}

// tvTraceScene with the world walk starting at t >= tBegin (the beam start of the pixel's tile,
// shaders/beam.comp; a hw frame ignores it). The result is tvTraceScene's if no solid cell of the
// world lies before tBegin along this ray (grazing ties aside); steps count the walk from tBegin.
TvSceneHit tvTraceSceneFrom(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                            TvFrameUniforms f, vec3 origin, vec3 dir, float tMax, float tBegin) {
    return tvTraceSceneImpl(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, false, tBegin);
}

bool tvOccludedScene(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel,
                     TvFrameUniforms f, vec3 origin, vec3 dir, float tMax) {
    return tvTraceSceneImpl(nodes, attrs, lod, rootLevel, f, origin, dir, tMax, true, 0.0).hit.hit;
}

#endif // TV_SCENE_TRAVERSE_GLSL
