// GLSL mirror of src/render/reprojection.cpp (temporal reuse of path-tracing history, M5).
// Same operation order as the C++ (`precise` on every position, direction and t value), so
// the GPU and the CPU reference choose the same history taps. Names are prefixed `tv`.
#ifndef TV_REPROJECT_GLSL
#define TV_REPROJECT_GLSL

#include "common/camera.glsl"
#include "common/gpu_types.glsl"
#include "common/scene_traverse.glsl"
#include "common/pt_common.glsl"

#define TV_REPROJECT_DISTANCE 1.5
const float TV_REPROJECT_MIN_WEIGHT = 0.5;   // kReprojectMinWeight
// M10: history count cap of a water pixel when the camera moved (kWaterHistoryCap).
const float TV_WATER_HISTORY_CAP = 4.0;
// M13b: history count cap of a glossy (class 2) pixel when the camera moved (kGlossyHistoryCap);
// water (1) and sharp (3) pixels use TV_WATER_HISTORY_CAP.
const float TV_GLOSSY_HISTORY_CAP = 8.0;

// a.x*b.x + a.y*b.y + a.z*b.z, evaluated left to right (the builtin dot() order is not fixed).
float tvDot3(vec3 a, vec3 b) {
    precise float r = a.x * b.x + a.y * b.y + a.z * b.z;
    return r;
}

// tvCameraRay's origin + direction * t (see reprojection.hpp: hitPoint).
vec3 tvHitPoint(TvFrameUniforms f, uvec2 pixel, float t) {
    vec3 origin;
    vec3 dir;
    tvCameraRay(f, pixel, origin, dir);
    precise vec3 p = origin + dir * t;
    return p;
}

// Inverse of the camera ray for a position offset v (point or direction).
bool tvProjectVector(TvFrameUniforms f, vec3 v, out vec2 pixel) {
    precise float z = tvDot3(v, f.cameraForward);
    if (!(z > 1e-4)) {
        pixel = vec2(0.0);
        return false;
    }
    precise float ndcX = tvDot3(v, f.cameraRight) / (z * (f.tanHalfFovY * f.aspect));
    precise float ndcY = tvDot3(v, f.cameraUp) / (z * f.tanHalfFovY);
    precise float width = float(f.width);
    precise float height = float(f.height);
    precise float px = ((ndcX + 1.0) * 0.5) * width - 0.5 - f.jitterX;
    precise float py = ((1.0 - ndcY) * 0.5) * height - 0.5 - f.jitterY;
    pixel = vec2(px, py);
    return true;
}

bool tvProjectToPixel(TvFrameUniforms f, vec3 p, out vec2 pixel) {
    precise vec3 v = p - f.cameraPosition;
    return tvProjectVector(f, v, pixel);
}

bool tvProjectDirectionToPixel(TvFrameUniforms f, vec3 dir, out vec2 pixel) {
    return tvProjectVector(f, dir, pixel);
}

// History reprojection with jitter (TAA and the M5 path history). Both histories are
// averages over many jittered frames, so they live at unjittered pixel centres. A point p
// seen by this frame's jittered ray of a pixel moved from unjittered position u_prev(p) to
// u_cur(p) = pixel + jitter_cur; the pixel's history is at pixel + u_prev(p) - u_cur(p)
// = projectToPixel(prev, p) + jitter_prev - jitter_cur (= pixel for a still camera; equal
// to projectToPixel when neither frame is jittered).
vec2 tvJitterCorrection(TvFrameUniforms cur, TvFrameUniforms prev) {
    return vec2(prev.jitterX - cur.jitterX, prev.jitterY - cur.jitterY);
}

float tvPixelFootprint(TvFrameUniforms f, float distance) {
    precise float r = 2.0 * f.tanHalfFovY * distance * f.invHeight;
    return r;
}

float tvReprojectTolerance(TvFrameUniforms f, vec3 p) {
    precise vec3 v = p - f.cameraPosition;
    precise float distance = sqrt(tvDot3(v, v));
    precise float footprint = max(1.0, tvPixelFootprint(f, distance));
    precise float r = TV_REPROJECT_DISTANCE * footprint;
    return r;
}

// Bilinear taps around continuous pixel coordinate q; returns the count (0..4) and fills
// tapPos/tapW in order. Weights are not renormalised.
uint tvBilinearTaps(TvFrameUniforms f, vec2 q, out ivec2 tapPos[4], out float tapW[4]) {
    for (int k = 0; k < 4; ++k) {
        tapPos[k] = ivec2(0);
        tapW[k] = 0.0;
    }
    // Same guard as the C++ (far or non-finite q: no taps, and no undefined float-to-int).
    if (!(abs(q.x) < 1.0e8 && abs(q.y) < 1.0e8))
        return 0u;
    int i = int(floor(q.x));
    int j = int(floor(q.y));
    precise float fx = q.x - float(i);
    precise float fy = q.y - float(j);
    precise float wx0 = 1.0 - fx;
    precise float wy0 = 1.0 - fy;
    ivec2 pos[4] = ivec2[4](ivec2(i, j), ivec2(i + 1, j), ivec2(i, j + 1), ivec2(i + 1, j + 1));
    float ws[4] = float[4](wx0 * wy0, fx * wy0, wx0 * fy, fx * fy);
    int w = int(f.width);
    int h = int(f.height);
    uint count = 0u;
    for (int k = 0; k < 4; ++k) {
        if (pos[k].x < 0 || pos[k].x >= w || pos[k].y < 0 || pos[k].y >= h || !(ws[k] > 0.0))
            continue;
        tapPos[count] = pos[k];
        tapW[count] = ws[k];
        count++;
    }
    return count;
}

// q lies inside the frame's image: -0.5 <= q.x < width - 0.5 and -0.5 <= q.y < height - 0.5
// (false for NaN, since every comparison with NaN is false).
bool tvInsidePrevFrame(TvFrameUniforms f, vec2 q) {
    precise float width = float(f.width);
    precise float height = float(f.height);
    return q.x >= -0.5 && q.x < width - 0.5 && q.y >= -0.5 && q.y < height - 0.5;
}

// Same surface test as reprojection.cpp tapAccepted: the texel hit with face != 0; !coarse:
// its face code equals nf's; coarse: dot(nPrev, nf) >= 0 (integer normals, exact); and its hit
// point (from the previous frame's camera) lies within tol of p, measured along nf.
// M8: a world pixel's tap must also be a world hit (instance 0); object texels never match.
// M10/M13b: the tap's surface class (tvVisClass with the previous frame's water material and LOD
// records) must equal the pixel's class `cls`: a water tap never feeds ground history and vice
// versa, nor does a mirror feed a diffuse pixel.
bool tvTapAccepted(TvFrameUniforms prev, TvMaterialRef materials, uvec4 prevTexel, ivec2 tap,
                   ivec3 nf, vec3 p, float tol, bool coarse, uint cls) {
    if (!tvVisHit(prevTexel) || tvVisInstance(prevTexel) != 0u)
        return false;
    if (tvVisClass(prev, materials, TvLodRecordRef(prev.lodRecords), prevTexel) != cls)
        return false;
    const uint faceCode = tvVisFaceCode(prevTexel);
    if (faceCode == 0u)
        return false;
    if (!coarse) {
        if (faceCode != tvEncodeFace(nf))
            return false;
    } else {
        const ivec3 nPrev = tvDecodeFace(faceCode);
        const int facing = nPrev.x * nf.x + nPrev.y * nf.y + nPrev.z * nf.z;
        if (facing < 0)
            return false;
    }
    precise vec3 q = tvHitPoint(prev, uvec2(uint(tap.x), uint(tap.y)), tvVisT(prevTexel));
    precise vec3 diff = q - p;
    precise float planeDist = (diff.x * float(nf.x) + diff.y * float(nf.y)) + diff.z * float(nf.z);
    return abs(planeDist) <= tol;
}

// M8 object tap test (reprojection.hpp, tapAcceptedObject): the texel must be a hit of the same
// instance (instId = slot + 1); the face test is on the local normals (equal codes, or coarse:
// dot(nPrev, nf) >= 0); the plane test is in object space: qL = transformPoint(prevWorldToObject,
// hitPoint(prev, tap, prev t)) and k * |dot(qL - pL, nf)| <= tol (k = the instance's scale). inst = the current frame's record
// of that slot (its prev matrices are the ones used).
bool tvTapAcceptedObject(TvFrameUniforms prev, TvMaterialRef materials, uvec4 prevTexel, ivec2 tap,
                         uint instId, ivec3 nf, vec3 pL, float tol, bool coarse, uint cls,
                         TvInstance inst) {
    if (!tvVisHit(prevTexel) || tvVisInstance(prevTexel) != instId)
        return false;
    // M13b: an object's voxels may differ in surface class (a mirror next to a plain voxel).
    if (tvVisClass(prev, materials, TvLodRecordRef(prev.lodRecords), prevTexel) != cls)
        return false;
    const uint faceCode = tvVisFaceCode(prevTexel);
    if (faceCode == 0u)
        return false;
    if (!coarse) {
        if (faceCode != tvEncodeFace(nf))
            return false;
    } else {
        const ivec3 nPrev = tvDecodeFace(faceCode);
        const int facing = nPrev.x * nf.x + nPrev.y * nf.y + nPrev.z * nf.z;
        if (facing < 0)
            return false;
    }
    precise vec3 q = tvHitPoint(prev, uvec2(uint(tap.x), uint(tap.y)), tvVisT(prevTexel));
    precise vec3 qL = tvXformPoint(inst.prevWorldToObject, q);
    precise vec3 diff = qL - pL;
    precise float planeDist = (diff.x * float(nf.x) + diff.y * float(nf.y)) + diff.z * float(nf.z);
    // The distance in world voxels is k times the object-space one (k = 1 / tvInvScale, exact):
    // the same world tolerance as at k = 1 (reprojection.cpp tapAcceptedObject).
    return abs(planeDist) * (1.0 / tvInvScale(inst.objectToWorld)) <= tol;
}

#endif // TV_REPROJECT_GLSL
