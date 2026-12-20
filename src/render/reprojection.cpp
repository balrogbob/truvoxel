#include "render/reprojection.hpp"

#include <cmath>

#include "render/camera.hpp"
#include "render/pt_common.hpp"
#include "voxel/object.hpp"

namespace tv {

namespace {

// Shared inverse of the camera ray for a position offset v (point or direction): the
// continuous pixel coordinate of v, with the same operation order as the GLSL mirror.
bool projectVector(const FrameUniforms& frame, vec3 v, vec2& pixel) {
    const vec3 forward = frame.cameraForward;
    const float z = dot(v, forward);
    if (!(z > 1e-4f))
        return false;
    const float ndcX = dot(v, frame.cameraRight) / (z * (frame.tanHalfFovY * frame.aspect));
    const float ndcY = dot(v, frame.cameraUp) / (z * frame.tanHalfFovY);
    const float width = static_cast<float>(frame.width);
    const float height = static_cast<float>(frame.height);
    pixel.x = ((ndcX + 1.0f) * 0.5f) * width - 0.5f - frame.jitterX;
    pixel.y = ((1.0f - ndcY) * 0.5f) * height - 0.5f - frame.jitterY;
    return true;
}

// The face and point-to-plane test of tapAccepted (the texel already decoded as a hit).
bool sameFaceAndPlane(const FrameUniforms& prev, const VisibilityTexel& prevTexel,
                      const DecodedVisibility& d, int32_t x, int32_t y, ivec3 nf, vec3 p,
                      float tol, bool coarse) {
    // The stored face code is bits 16..18 of y; 0 means the camera was inside a voxel.
    const uint32_t faceCode = (prevTexel.y >> 16) & 7u;
    if (faceCode == 0)
        return false;
    if (!coarse) {
        if (faceCode != encodeFace(nf))
            return false;
    } else {
        // Coarse: the visible face may flip between top and side within the pixel, so any
        // face that does not oppose nf is the same surface.
        const ivec3 nPrev = d.normal;
        const int32_t facing = nPrev.x * nf.x + nPrev.y * nf.y + nPrev.z * nf.z;
        if (facing < 0)
            return false;
    }
    // Point-to-plane distance along nf, in the operation order of the GLSL mirror.
    const vec3 q = hitPoint(prev, static_cast<uint32_t>(x), static_cast<uint32_t>(y), d.t);
    const vec3 diff = q - p;
    const float nfx = static_cast<float>(nf.x);
    const float nfy = static_cast<float>(nf.y);
    const float nfz = static_cast<float>(nf.z);
    const float planeDist = (diff.x * nfx + diff.y * nfy) + diff.z * nfz;
    return std::fabs(planeDist) <= tol;
}

} // namespace

vec3 hitPoint(const FrameUniforms& frame, uint32_t px, uint32_t py, float t) {
    const voxel::Ray ray = cameraRay(frame, px, py);
    return frame.cameraPosition + ray.direction * t;
}

bool projectToPixel(const FrameUniforms& frame, vec3 p, vec2& pixel) {
    return projectVector(frame, p - frame.cameraPosition, pixel);
}

bool projectDirectionToPixel(const FrameUniforms& frame, vec3 dir, vec2& pixel) {
    return projectVector(frame, dir, pixel);
}

float pixelFootprint(const FrameUniforms& frame, float distance) {
    return 2.0f * frame.tanHalfFovY * distance * frame.invHeight;
}

float reprojectTolerance(const FrameUniforms& frame, vec3 p) {
    const float distance = length(p - frame.cameraPosition);
    return kReprojectDistance * std::fmax(1.0f, pixelFootprint(frame, distance));
}

uint32_t bilinearTaps(const FrameUniforms& frame, vec2 q, ReprojectTap taps[4]) {
    // Guard before the float-to-int conversion: far outside the frame there are no taps, and
    // the conversion would be undefined. NaN fails the comparison too.
    constexpr float kLimit = 1.0e8f;
    if (!(std::fabs(q.x) < kLimit && std::fabs(q.y) < kLimit))
        return 0;
    const int32_t i = static_cast<int32_t>(std::floor(q.x));
    const int32_t j = static_cast<int32_t>(std::floor(q.y));
    const float fx = q.x - static_cast<float>(i);
    const float fy = q.y - static_cast<float>(j);
    const float wx0 = 1.0f - fx;
    const float wy0 = 1.0f - fy;
    const int32_t xs[4] = {i, i + 1, i, i + 1};
    const int32_t ys[4] = {j, j, j + 1, j + 1};
    const float ws[4] = {wx0 * wy0, fx * wy0, wx0 * fy, fx * fy};
    const int32_t width = static_cast<int32_t>(frame.width);
    const int32_t height = static_cast<int32_t>(frame.height);
    uint32_t count = 0;
    for (int k = 0; k < 4; ++k) {
        if (xs[k] < 0 || xs[k] >= width || ys[k] < 0 || ys[k] >= height || !(ws[k] > 0.0f))
            continue;
        taps[count] = ReprojectTap{xs[k], ys[k], ws[k]};
        ++count;
    }
    return count;
}

bool insidePrevFrame(const FrameUniforms& frame, vec2 q) {
    const float width = static_cast<float>(frame.width);
    const float height = static_cast<float>(frame.height);
    return q.x >= -0.5f && q.x < width - 0.5f && q.y >= -0.5f && q.y < height - 0.5f;
}

uint32_t texelClass(const FrameUniforms& frame, const VisibilityTexel& texel,
                    const GpuMaterial* materials, const voxel::LodRecord* records) {
    const DecodedVisibility d = unpackVisibility(texel);
    if (!d.hit)
        return 0;
    if (pt::isWaterSurface(frame, d.instance, d.lodLevel, d.material))
        return 1;
    if (materials == nullptr || (d.lodLevel > 0 && records == nullptr))
        return 0;
    const uint32_t id = d.lodLevel > 0 ? d.lodRecord
                                       : (uint32_t(d.material) | (uint32_t(d.storedNormal) << 16));
    const pt::Surface s = pt::surfaceOf(materials, records, d.lodLevel, id);
    return pt::surfaceClass(frame, materials, s, d.instance, d.lodLevel);
}

bool tapAccepted(const FrameUniforms& prev, const VisibilityTexel& prevTexel, int32_t x,
                 int32_t y, ivec3 nf, vec3 p, float tol, bool coarse, uint32_t cls,
                 const GpuMaterial* materials, const voxel::LodRecord* prevRecords) {
    const DecodedVisibility d = unpackVisibility(prevTexel);
    if (!d.hit)
        return false;
    // M8: a world pixel never reuses an object hit's history.
    if (d.instance != 0)
        return false;
    // M10/M13b: the tap's surface class (previous frame's water material, materials and
    // records) must equal the pixel's.
    if (texelClass(prev, prevTexel, materials, prevRecords) != cls)
        return false;
    return sameFaceAndPlane(prev, prevTexel, d, x, y, nf, p, tol, coarse);
}

bool tapAcceptedObject(const FrameUniforms& prev, const VisibilityTexel& prevTexel, int32_t x,
                       int32_t y, uint32_t instance, ivec3 nf, vec3 pL, float tol, bool coarse,
                       const GpuInstance& inst, uint32_t cls, const GpuMaterial* materials,
                       const voxel::LodRecord* prevRecords) {
    const DecodedVisibility d = unpackVisibility(prevTexel);
    if (!d.hit || d.instance != instance)
        return false;
    if (materials != nullptr && texelClass(prev, prevTexel, materials, prevRecords) != cls)
        return false;
    // Face and plane tests in object space: the stored face is local (bits 19..21), the point
    // is qL. Face code 0 (camera inside the object) never matches.
    const uint32_t faceCode = encodeFace(d.normal);
    if (faceCode == 0)
        return false;
    if (!coarse) {
        if (faceCode != encodeFace(nf))
            return false;
    } else {
        const ivec3 nPrev = d.normal;
        const int32_t facing = nPrev.x * nf.x + nPrev.y * nf.y + nPrev.z * nf.z;
        if (facing < 0)
            return false;
    }
    voxel::Mat3x4 w2o{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            w2o.m[r][c] = inst.prevWorldToObject[4 * r + c];
    const vec3 q = hitPoint(prev, static_cast<uint32_t>(x), static_cast<uint32_t>(y), d.t);
    const vec3 qL = voxel::transformPoint(w2o, q);
    const vec3 diff = qL - pL;
    const float nfx = static_cast<float>(nf.x);
    const float nfy = static_cast<float>(nf.y);
    const float nfz = static_cast<float>(nf.z);
    const float planeDist = (diff.x * nfx + diff.y * nfy) + diff.z * nfz;
    // The world distance is k times the object-space one (k = 1 / objectInvScale, exact), so
    // the tolerance (world voxels) applies as at k = 1; k = 1 leaves the test unchanged.
    voxel::Mat3x4 o2w{};
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            o2w.m[r][c] = inst.objectToWorld[4 * r + c];
    const float k = 1.0f / voxel::objectInvScale(o2w);
    return std::fabs(planeDist) * k <= tol;
}

vec2 haltonJitter(uint64_t frameNumber) {
    const uint64_t i = frameNumber % 16 + 1;
    // Radical inverse computed in double and rounded once to float (the GPU never computes it).
    auto radicalInverse = [](uint64_t n, uint64_t base) {
        double result = 0.0;
        double f = 1.0 / static_cast<double>(base);
        while (n > 0) {
            result += f * static_cast<double>(n % base);
            n /= base;
            f /= static_cast<double>(base);
        }
        return result;
    };
    return vec2(static_cast<float>(radicalInverse(i, 2) - 0.5),
                static_cast<float>(radicalInverse(i, 3) - 0.5));
}

} // namespace tv
