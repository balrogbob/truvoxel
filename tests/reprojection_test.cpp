// Tests for temporal reuse of path-tracing history: the projection inverse, bilinear taps,
// the same-surface test, tolerances, TAA jitter, and the previous-frame rule end to end on
// the CPU (render/reprojection, render/camera, voxel/raycast).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/pt_common.hpp"
#include "render/reprojection.hpp"
#include "test.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "world/scenes.hpp"

namespace {

using tv::Camera;
using tv::DecodedVisibility;
using tv::FrameUniforms;
using tv::ivec3;
using tv::vec2;
using tv::vec3;
using tv::VisibilityTexel;
using tv::voxel::VoxelTree;

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr double kPi = 3.14159265358979323846;

FrameUniforms makeFrame(const Camera& c, uint32_t width, uint32_t height, float jx = 0.0f,
                        float jy = 0.0f) {
    FrameUniforms f{};
    tv::fillCameraUniforms(c, width, height, f);
    f.jitterX = jx;
    f.jitterY = jy;
    return f;
}

Camera makeCamera(vec3 position, float yaw, float pitch) {
    Camera c;
    c.position = position;
    c.yaw = yaw;
    c.pitch = pitch;
    return c;
}

// Visibility texel of a CPU ray cast, packed as the GPU stores it.
VisibilityTexel packHit(const tv::voxel::RayHit& hit) {
    DecodedVisibility d;
    d.hit = hit.hit;
    d.voxel = hit.voxel;
    d.normal = hit.normal;
    d.steps = hit.steps;
    d.t = hit.t;
    d.material = hit.attr.material;
    d.storedNormal = hit.attr.normal;
    return tv::packVisibility(d);
}

std::vector<VisibilityTexel> renderVisibility(const VoxelTree& tree, const FrameUniforms& frame) {
    std::vector<VisibilityTexel> texels(static_cast<size_t>(frame.width) * frame.height);
    for (uint32_t y = 0; y < frame.height; ++y)
        for (uint32_t x = 0; x < frame.width; ++x)
            texels[static_cast<size_t>(y) * frame.width + x] =
                packHit(tv::voxel::raycast(tree, tv::cameraRay(frame, x, y), kInf));
    return texels;
}

// Expected continuous pixel of a point with camera-space coordinates (a, b, c) (right, up,
// forward), computed in double precision from the pinhole model and the jitter.
void expectedPixel(const Camera& c, const FrameUniforms& f, double a, double b, double cc,
                   double& x, double& y) {
    const double tanHalf = std::tan(0.5 * static_cast<double>(c.verticalFov));
    const double aspect = static_cast<double>(f.width) / static_cast<double>(f.height);
    const double ndcX = a / (cc * tanHalf * aspect);
    const double ndcY = b / (cc * tanHalf);
    x = ((ndcX + 1.0) * 0.5) * static_cast<double>(f.width) - 0.5 - static_cast<double>(f.jitterX);
    y = ((1.0 - ndcY) * 0.5) * static_cast<double>(f.height) - 0.5 -
        static_cast<double>(f.jitterY);
}

} // namespace

TV_TEST(ReprojectRoundTrip) {
    struct Case {
        Camera camera;
        uint32_t width, height;
        float jx, jy;
        std::vector<float> ts;
    };
    const std::vector<Case> cases = {
        {makeCamera(vec3(0.0f, 0.0f, 0.0f), 0.0f, 0.0f), 64, 48, 0.0f, 0.0f, {0.5f, 3.0f, 20.0f}},
        {makeCamera(vec3(-7.5f, 3.25f, 12.0f), 1.1f, -0.4f), 65, 41, 0.3f, -0.2f,
         {0.5f, 3.0f, 20.0f, 100.0f}},
        // Near coordinate 32768: float positions have an ulp of 2^-8 there, so the hit points
        // are far enough away that the rounding stays well below 1e-3 px.
        {makeCamera(vec3(32768.0f, 30010.0f, 32768.0f), 0.5f, -0.2f), 97, 53, -0.4f, 0.45f,
         {300.0f, 600.0f}},
        {makeCamera(vec3(32700.0f, 30050.0f, 32800.0f), -2.5f, 0.9f), 33, 17, 0.0f, 0.0f,
         {150.0f, 400.0f}},
    };
    for (const Case& cs : cases) {
        const FrameUniforms f = makeFrame(cs.camera, cs.width, cs.height, cs.jx, cs.jy);
        for (float t : cs.ts) {
            for (uint32_t py = 0; py < cs.height; ++py) {
                for (uint32_t px = 0; px < cs.width; ++px) {
                    const vec3 p = tv::hitPoint(f, px, py, t);
                    vec2 q;
                    TV_REQUIRE(tv::projectToPixel(f, p, q));
                    TV_CHECK(std::fabs(q.x - static_cast<float>(px)) < 1e-3f);
                    TV_CHECK(std::fabs(q.y - static_cast<float>(py)) < 1e-3f);
                }
            }
        }
    }
}

TV_TEST(ReprojectTranslatedRotatedCamera) {
    // Points built from an explicit camera basis in double; projected pixel must match the
    // formula evaluated in double from the same basis.
    const Camera cams[] = {
        makeCamera(vec3(10.0f, -4.0f, 25.0f), 0.0f, 0.0f),
        makeCamera(vec3(-30.0f, 12.0f, 5.0f), 0.7f, -0.3f),
        makeCamera(vec3(100.0f, 20.0f, -50.0f), -1.9f, 0.6f),
    };
    for (const Camera& c : cams) {
        const FrameUniforms f = makeFrame(c, 80, 60, 0.2f, -0.1f);
        const double pitch = c.pitch;
        const double yaw = c.yaw;
        const double fwd[3] = {std::cos(pitch) * std::sin(yaw), std::sin(pitch),
                               std::cos(pitch) * std::cos(yaw)};
        // right = normalize(cross(fwd, (0,1,0))) = (-fwd.z, 0, fwd.x) / len.
        const double rl = std::sqrt(fwd[2] * fwd[2] + fwd[0] * fwd[0]);
        const double right[3] = {-fwd[2] / rl, 0.0, fwd[0] / rl};
        // up = cross(right, fwd).
        const double up[3] = {right[1] * fwd[2] - right[2] * fwd[1],
                              right[2] * fwd[0] - right[0] * fwd[2],
                              right[0] * fwd[1] - right[1] * fwd[0]};
        const double offsets[][3] = {{0.0, 0.0, 10.0}, {2.0, -1.5, 12.0}, {-6.0, 4.0, 30.0},
                                     {0.3, 0.1, 0.5}};
        for (const auto& o : offsets) {
            // World offset of the camera-space point (o0 right + o1 up + o2 fwd).
            double w[3];
            for (int k = 0; k < 3; ++k)
                w[k] = o[0] * right[k] + o[1] * up[k] + o[2] * fwd[k];
            const vec3 p = c.position + vec3(static_cast<float>(w[0]), static_cast<float>(w[1]),
                                             static_cast<float>(w[2]));
            vec2 q;
            TV_REQUIRE(tv::projectToPixel(f, p, q));
            double ex = 0.0, ey = 0.0;
            expectedPixel(c, f, o[0], o[1], o[2], ex, ey);
            TV_CHECK(std::fabs(q.x - ex) < 1e-3);
            TV_CHECK(std::fabs(q.y - ey) < 1e-3);
        }
    }
}

TV_TEST(ReprojectRejectsBehindCamera) {
    const Camera c = makeCamera(vec3(1.0f, 2.0f, 3.0f), 0.4f, 0.1f);
    const FrameUniforms f = makeFrame(c, 64, 48);
    vec2 q;
    TV_CHECK(!tv::projectToPixel(f, c.position - c.forward() * 5.0f, q));
    TV_CHECK(!tv::projectToPixel(f, c.position, q));                   // z = 0
    TV_CHECK(!tv::projectToPixel(f, c.position + c.right() * 3.0f, q)); // z = 0, sideways
    TV_CHECK(!tv::projectToPixel(f, c.position - c.forward() * 1e-3f, q));
    TV_CHECK(!tv::projectDirectionToPixel(f, -c.forward(), q));
    TV_CHECK(tv::projectToPixel(f, c.position + c.forward() * 1.0f, q));
}

TV_TEST(ReprojectDirectionMatchesRayPixel) {
    const Camera c = makeCamera(vec3(-3.0f, 9.0f, 4.0f), -0.8f, -0.35f);
    const FrameUniforms f = makeFrame(c, 41, 23, -0.25f, 0.4f);
    for (uint32_t py = 0; py < f.height; ++py) {
        for (uint32_t px = 0; px < f.width; ++px) {
            const vec3 dir = tv::cameraRay(f, px, py).direction;
            vec2 q;
            TV_REQUIRE(tv::projectDirectionToPixel(f, dir, q));
            TV_CHECK(std::fabs(q.x - static_cast<float>(px)) < 1e-3f);
            TV_CHECK(std::fabs(q.y - static_cast<float>(py)) < 1e-3f);
        }
    }
}

TV_TEST(ReprojectBilinearTaps) {
    const Camera c;
    const FrameUniforms f = makeFrame(c, 10, 10);
    tv::ReprojectTap taps[4];

    // Interior point: four taps in (i,j), (i+1,j), (i,j+1), (i+1,j+1) order.
    // q = (2.25, 3.5): fx = 0.25, fy = 0.5.
    TV_REQUIRE(tv::bilinearTaps(f, vec2(2.25f, 3.5f), taps) == 4);
    TV_CHECK(taps[0].x == 2 && taps[0].y == 3 && std::fabs(taps[0].weight - 0.375f) < 1e-6f);
    TV_CHECK(taps[1].x == 3 && taps[1].y == 3 && std::fabs(taps[1].weight - 0.125f) < 1e-6f);
    TV_CHECK(taps[2].x == 2 && taps[2].y == 4 && std::fabs(taps[2].weight - 0.375f) < 1e-6f);
    TV_CHECK(taps[3].x == 3 && taps[3].y == 4 && std::fabs(taps[3].weight - 0.125f) < 1e-6f);
    float sum = 0.0f;
    for (int k = 0; k < 4; ++k)
        sum += taps[k].weight;
    TV_CHECK(std::fabs(sum - 1.0f) < 1e-6f);

    // Integer coordinate: a single tap of weight 1.
    TV_REQUIRE(tv::bilinearTaps(f, vec2(3.0f, 4.0f), taps) == 1);
    TV_CHECK(taps[0].x == 3 && taps[0].y == 4 && taps[0].weight == 1.0f);
    TV_REQUIRE(tv::bilinearTaps(f, vec2(0.0f, 0.0f), taps) == 1);
    TV_CHECK(taps[0].x == 0 && taps[0].y == 0 && taps[0].weight == 1.0f);

    // Left edge: q = (-0.25, 0): taps at x = -1 are outside; only (0, 0) with weight 0.75 and
    // (0, 1) with weight 0 (dropped) remain.
    TV_REQUIRE(tv::bilinearTaps(f, vec2(-0.25f, 0.0f), taps) == 1);
    TV_CHECK(taps[0].x == 0 && taps[0].y == 0 && std::fabs(taps[0].weight - 0.75f) < 1e-6f);

    // Bottom-right corner: q = (9.5, 9.5): only (9, 9) is inside, weight 0.25.
    TV_REQUIRE(tv::bilinearTaps(f, vec2(9.5f, 9.5f), taps) == 1);
    TV_CHECK(taps[0].x == 9 && taps[0].y == 9 && std::fabs(taps[0].weight - 0.25f) < 1e-6f);

    // Last column at an integer x: (9, y) only, weights 1 for the row.
    TV_REQUIRE(tv::bilinearTaps(f, vec2(9.0f, 2.5f), taps) == 2);
    TV_CHECK(taps[0].x == 9 && taps[0].y == 2 && std::fabs(taps[0].weight - 0.5f) < 1e-6f);
    TV_CHECK(taps[1].x == 9 && taps[1].y == 3 && std::fabs(taps[1].weight - 0.5f) < 1e-6f);

    // Far outside the frame: no taps, no undefined conversion.
    TV_CHECK(tv::bilinearTaps(f, vec2(-5.0f, -5.0f), taps) == 0);
    TV_CHECK(tv::bilinearTaps(f, vec2(50.0f, 4.5f), taps) == 0);
}

TV_TEST(ReprojectTapAccepted) {
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    const FrameUniforms prev = makeFrame(c, 40, 30, 0.1f, 0.0f);
    const uint32_t px = 12, py = 9;
    const float t = 20.0f;
    const vec3 p = tv::hitPoint(prev, px, py, t);
    const float tol = 1.5f;

    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{1, 2, 3};
    d.normal = ivec3{0, 1, 0};
    d.t = t;
    const VisibilityTexel texel = tv::packVisibility(d);

    // The same voxel and face at the same point.
    TV_CHECK(tv::tapAccepted(prev, texel, static_cast<int32_t>(px), static_cast<int32_t>(py),
                             ivec3{0, 1, 0}, p, tol, false, false));
    // A point half a tolerance away is still the same surface.
    TV_CHECK(tv::tapAccepted(prev, texel, static_cast<int32_t>(px), static_cast<int32_t>(py),
                             ivec3{0, 1, 0}, p + vec3(0.0f, 0.5f * tol, 0.0f), tol, false, false));
    // A different face orientation is rejected (same point).
    TV_CHECK(!tv::tapAccepted(prev, texel, static_cast<int32_t>(px), static_cast<int32_t>(py),
                              ivec3{1, 0, 0}, p, tol, false, false));
    TV_CHECK(!tv::tapAccepted(prev, texel, static_cast<int32_t>(px), static_cast<int32_t>(py),
                              ivec3{0, -1, 0}, p, tol, false, false));
    // A point beyond the tolerance is rejected.
    TV_CHECK(!tv::tapAccepted(prev, texel, static_cast<int32_t>(px), static_cast<int32_t>(py),
                              ivec3{0, 1, 0}, p + vec3(0.0f, 2.0f * tol, 0.0f), tol, false, false));
    // A miss is never accepted.
    DecodedVisibility miss;
    miss.hit = false;
    miss.t = kInf;
    TV_CHECK(!tv::tapAccepted(prev, tv::packVisibility(miss), static_cast<int32_t>(px),
                              static_cast<int32_t>(py), ivec3{0, 1, 0}, p, tol, false, false));
}

TV_TEST(ReprojectFootprintAndTolerance) {
    const Camera c = makeCamera(vec3(0.0f, 0.0f, 0.0f), 0.0f, 0.0f); // verticalFov 60 deg
    const FrameUniforms f = makeFrame(c, 96, 54);
    const double tanHalf = std::tan(0.5 * 60.0 * kPi / 180.0);
    // footprint = 2 * tanHalfFovY * d / height.
    TV_CHECK(std::fabs(tv::pixelFootprint(f, 10.0f) - 2.0 * tanHalf * 10.0 / 54.0) < 1e-5);
    TV_CHECK(std::fabs(tv::pixelFootprint(f, 0.0f)) < 1e-12f);
    // Near points: the tolerance is kReprojectDistance (1.5) pixel footprints at least 1.
    TV_CHECK(std::fabs(tv::reprojectTolerance(f, vec3(0.0f, 0.0f, 0.5f)) - 1.5f) < 1e-6f);
    // Far points: 1.5 footprints at distance 100.
    const float far = tv::reprojectTolerance(f, vec3(0.0f, 0.0f, 100.0f));
    TV_CHECK(std::fabs(far - 1.5f * static_cast<float>(2.0 * tanHalf * 100.0 / 54.0)) < 1e-4f);
    TV_CHECK(far > 3.0f);
}

TV_TEST(ReprojectHaltonJitter) {
    // Frame 0: i = 1 -> (1/2, 1/3) - 0.5; frame 1: i = 2 -> (1/4, 2/3) - 0.5;
    // frame 2: i = 3 -> (3/4, 1/9) - 0.5; frame 3: i = 4 -> (1/8, 4/9) - 0.5.
    const vec2 j0 = tv::haltonJitter(0);
    TV_CHECK(std::fabs(j0.x - 0.0f) < 1e-7f);
    TV_CHECK(std::fabs(j0.y - (1.0f / 3.0f - 0.5f)) < 1e-6f);
    const vec2 j1 = tv::haltonJitter(1);
    TV_CHECK(std::fabs(j1.x - (0.25f - 0.5f)) < 1e-7f);
    TV_CHECK(std::fabs(j1.y - (2.0f / 3.0f - 0.5f)) < 1e-6f);
    const vec2 j2 = tv::haltonJitter(2);
    TV_CHECK(std::fabs(j2.x - (0.75f - 0.5f)) < 1e-7f);
    TV_CHECK(std::fabs(j2.y - (1.0f / 9.0f - 0.5f)) < 1e-6f);
    const vec2 j3 = tv::haltonJitter(3);
    TV_CHECK(std::fabs(j3.x - (0.125f - 0.5f)) < 1e-7f);
    TV_CHECK(std::fabs(j3.y - (4.0f / 9.0f - 0.5f)) < 1e-6f);

    // Period 16, and every offset lies in (-0.5, 0.5).
    for (uint64_t f = 0; f < 64; ++f) {
        const vec2 a = tv::haltonJitter(f);
        const vec2 b = tv::haltonJitter(f + 16);
        TV_CHECK(a.x == b.x && a.y == b.y);
        TV_CHECK(a.x > -0.5f && a.x < 0.5f && a.y > -0.5f && a.y < 0.5f);
    }
}

TV_TEST(ReprojectPreviousFrameReuse) {
    // End to end on the CPU: visibility texels of a small room from two cameras, then the
    // rule of reprojection.hpp (same pixel for a still camera; bilinear taps otherwise).
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, tv::world::SceneKind::Box, 64);
    const Camera still = info.defaultCamera;
    const Camera moved = makeCamera(still.position + still.right() * 0.25f, still.yaw,
                                    still.pitch);
    const uint32_t width = 96, height = 54;
    const FrameUniforms prev = makeFrame(still, width, height);
    const std::vector<VisibilityTexel> prevTexels = renderVisibility(tree, prev);
    // The same camera: the same pixel of the previous frame is the same surface point.
    const FrameUniforms stillCur = makeFrame(still, width, height);
    const std::vector<VisibilityTexel> stillTexels = renderVisibility(tree, stillCur);
    const FrameUniforms cur = makeFrame(moved, width, height);
    const std::vector<VisibilityTexel> curTexels = renderVisibility(tree, cur);

    size_t hits = 0, stillKept = 0, movedKept = 0;
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const size_t idx = static_cast<size_t>(y) * width + x;
            const DecodedVisibility dStill = tv::unpackVisibility(stillTexels[idx]);
            if (dStill.hit) {
                const vec3 p = tv::hitPoint(stillCur, x, y, dStill.t);
                const float tol = tv::reprojectTolerance(stillCur, p);
                const bool coarse = tv::pixelFootprint(stillCur, length(p - stillCur.cameraPosition)) >= 1.0f;
                if (tv::tapAccepted(prev, prevTexels[idx], static_cast<int32_t>(x),
                                    static_cast<int32_t>(y), dStill.normal, p, tol, coarse, false))
                    ++stillKept;
            }
            const DecodedVisibility d = tv::unpackVisibility(curTexels[idx]);
            if (!d.hit)
                continue;
            ++hits;
            const vec3 p = tv::hitPoint(cur, x, y, d.t);
            const float tol = tv::reprojectTolerance(cur, p);
            vec2 q;
            if (!tv::projectToPixel(prev, p, q) || !tv::insidePrevFrame(prev, q))
                continue;
            const bool coarse = tv::pixelFootprint(cur, length(p - cur.cameraPosition)) >= 1.0f;
            tv::ReprojectTap taps[4];
            const uint32_t n = tv::bilinearTaps(prev, q, taps);
            for (uint32_t k = 0; k < n; ++k) {
                const size_t tidx = static_cast<size_t>(taps[k].y) * width + taps[k].x;
                if (tv::tapAccepted(prev, prevTexels[tidx], taps[k].x, taps[k].y, d.normal, p,
                                    tol, coarse, false)) {
                    ++movedKept;
                    break;
                }
            }
        }
    }
    // The room is closed, so every pixel hits a wall.
    TV_REQUIRE(hits == static_cast<size_t>(width) * height);
    // A still camera keeps all history: the same pixel, the same point, the same face.
    TV_CHECK_EQ(stillKept, hits);
    // A small sideways move (a quarter voxel) keeps most of the history.
    TV_CHECK(static_cast<double>(movedKept) > 0.9 * static_cast<double>(hits));
}

TV_TEST(ReprojectInsidePrevFrame) {
    // 40 x 30 frame: the image is [-0.5, 39.5) x [-0.5, 29.5) in continuous pixel coordinates.
    const Camera c;
    const FrameUniforms f = makeFrame(c, 40, 30);
    TV_CHECK(tv::insidePrevFrame(f, vec2(-0.5f, 10.0f)));
    TV_CHECK(tv::insidePrevFrame(f, vec2(10.0f, -0.5f)));
    TV_CHECK(!tv::insidePrevFrame(f, vec2(-0.5001f, 10.0f)));
    TV_CHECK(!tv::insidePrevFrame(f, vec2(10.0f, -0.5001f)));
    TV_CHECK(!tv::insidePrevFrame(f, vec2(39.5f, 10.0f)));
    TV_CHECK(!tv::insidePrevFrame(f, vec2(10.0f, 29.5f)));
    TV_CHECK(tv::insidePrevFrame(f, vec2(39.4999f, 10.0f)));
    TV_CHECK(tv::insidePrevFrame(f, vec2(10.0f, 29.4999f)));
    const float nan = std::numeric_limits<float>::quiet_NaN();
    TV_CHECK(!tv::insidePrevFrame(f, vec2(nan, 10.0f)));
    TV_CHECK(!tv::insidePrevFrame(f, vec2(10.0f, nan)));
}

TV_TEST(ReprojectGrazingSameSurface) {
    // A floor (y = 0, normal (0, 1, 0)) seen at about 10 degrees elevation, so the incidence
    // angle to the normal is about 80 degrees. Along the plane, a neighbour's hit point is far
    // in 3D per pixel, so the test uses the plane distance rather than the 3D distance.
    const Camera c = makeCamera(vec3(0.0f, 1.0f, 0.0f), 0.0f, -0.1745329f);
    const FrameUniforms f = makeFrame(c, 256, 144);
    const uint32_t px = 128, py = 72;
    const vec3 dir = tv::cameraRay(f, px, py).direction;
    const float incidence = std::fabs(dir.y);      // cos(angle to the normal (0, 1, 0))
    TV_CHECK(incidence > 0.15f && incidence < 0.20f); // sin(10 deg) = 0.1736 (about 80 deg)
    const float t = -c.position.y / dir.y;
    const vec3 q = tv::hitPoint(f, px, py, t);      // on the floor
    TV_CHECK(std::fabs(q.y) < 1e-4f);

    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{0, -1, 0};
    d.normal = ivec3{0, 1, 0};
    d.t = t;
    const VisibilityTexel texel = tv::packVisibility(d);
    const int32_t x = static_cast<int32_t>(px), y = static_cast<int32_t>(py);
    const ivec3 nf{0, 1, 0};
    const float tol = 1.5f;

    // Same plane, 3 voxels away in 3D: accepted.
    const vec3 along = q + vec3(3.0f, 0.0f, 0.0f);
    TV_CHECK(length(along - q) > 1.5f);
    TV_CHECK(tv::tapAccepted(f, texel, x, y, nf, along, tol, false, false));
    // 2 voxels off the plane: rejected, even at the same along-plane position.
    TV_CHECK(!tv::tapAccepted(f, texel, x, y, nf, q + vec3(0.0f, 2.0f, 0.0f), tol, false, false));
    TV_CHECK(!tv::tapAccepted(f, texel, x, y, nf, q + vec3(3.0f, 2.0f, 0.0f), tol, false, false));
    TV_CHECK(!tv::tapAccepted(f, texel, x, y, nf, q + vec3(0.0f, -2.0f, 0.0f), tol, false, false));
}

TV_TEST(ReprojectCoarseFaceFlip) {
    // A pixel that covers a voxel or more sees a top face in one previous texel and a side
    // face in another: a top-face tap is accepted for a side-face pixel when coarse.
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    const FrameUniforms prev = makeFrame(c, 40, 30);
    const int32_t x = 12, y = 9;
    const float t = 20.0f;
    const vec3 p = tv::hitPoint(prev, 12, 9, t);
    const float tol = 1.5f;

    DecodedVisibility top;
    top.hit = true;
    top.voxel = ivec3{1, 2, 3};
    top.normal = ivec3{0, 1, 0};
    top.t = t;
    const VisibilityTexel topTexel = tv::packVisibility(top);

    DecodedVisibility opposing = top;
    opposing.normal = ivec3{-1, 0, 0};
    const VisibilityTexel opposingTexel = tv::packVisibility(opposing);

    const ivec3 sideNf{1, 0, 0};
    // Not coarse: the face codes differ, so the top-face tap is rejected.
    TV_CHECK(!tv::tapAccepted(prev, topTexel, x, y, sideNf, p, tol, false, false));
    // Coarse: dot(top, side) = 0 >= 0, so it is accepted.
    TV_CHECK(tv::tapAccepted(prev, topTexel, x, y, sideNf, p, tol, true, false));
    // An opposing face (dot < 0) is rejected even when coarse.
    TV_CHECK(!tv::tapAccepted(prev, opposingTexel, x, y, ivec3{1, 0, 0}, p, tol, true, false));
    TV_CHECK(tv::tapAccepted(prev, opposingTexel, x, y, ivec3{-1, 0, 0}, p, tol, true, false));
    // Without coarse, the same opposing face is accepted only when the codes match.
    TV_CHECK(tv::tapAccepted(prev, opposingTexel, x, y, ivec3{-1, 0, 0}, p, tol, false, false));
    TV_CHECK(!tv::tapAccepted(prev, opposingTexel, x, y, ivec3{1, 0, 0}, p, tol, false, false));
}

TV_TEST(ReprojectWorldRejectsObjectTexel) {
    // M8: a world pixel never takes history from an object hit, even one on the same plane.
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    const FrameUniforms prev = makeFrame(c, 40, 30);
    const uint32_t px = 12, py = 9;
    const float t = 20.0f;
    const vec3 p = tv::hitPoint(prev, px, py, t);
    const float tol = 1.5f;

    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{1, 2, 3};
    d.normal = ivec3{0, 1, 0};
    d.t = t;
    d.instance = 0;
    TV_CHECK(tv::tapAccepted(prev, tv::packVisibility(d), static_cast<int32_t>(px),
                             static_cast<int32_t>(py), ivec3{0, 1, 0}, p, tol, false, false));
    d.instance = 3;
    TV_CHECK(!tv::tapAccepted(prev, tv::packVisibility(d), static_cast<int32_t>(px),
                              static_cast<int32_t>(py), ivec3{0, 1, 0}, p, tol, false, false));
    TV_CHECK(!tv::tapAccepted(prev, tv::packVisibility(d), static_cast<int32_t>(px),
                              static_cast<int32_t>(py), ivec3{0, 1, 0}, p, tol, true, false));
}

TV_TEST(ReprojectTapAcceptedObject) {
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    const FrameUniforms prev = makeFrame(c, 40, 30);
    const int32_t px = 12, py = 9;
    const float t = 20.0f;
    const float tol = 1.5f;
    const uint32_t instance = 5;

    // Previous instance: identity matrices except a translation of (0, 2, 0) in the
    // prevWorldToObject (row 1, d), so the local point of the same world hit is shifted by
    // (0, 2, 0), along the face normal (0, 1, 0).
    tv::GpuInstance inst{};
    const float ident[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    std::copy(ident, ident + 12, inst.prevWorldToObject);
    inst.prevWorldToObject[7] = 2.0f;

    const vec3 q = tv::hitPoint(prev, static_cast<uint32_t>(px), static_cast<uint32_t>(py), t);
    const vec3 pL = q + vec3(0.0f, 2.0f, 0.0f); // the local point of the current hit

    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{7, 8, 9};
    d.normal = ivec3{0, 1, 0};
    d.t = t;
    d.instance = instance;
    d.material = 3;
    const VisibilityTexel texel = tv::packVisibility(d);

    // Same instance, same face, same local point: accepted.
    TV_CHECK(tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, 1, 0}, pL, tol,
                                   false, inst));
    // Coarse: any non-opposing face is the same surface.
    TV_CHECK(tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, 1, 0}, pL, tol,
                                   true, inst));
    // Half a tolerance off the plane: accepted; two tolerances off: rejected.
    TV_CHECK(tv::tapAcceptedObject(prev, texel, px, py, instance,
                                   ivec3{0, 1, 0}, pL + vec3(0.0f, 0.5f * tol, 0.0f), tol,
                                   false, inst));
    TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance,
                                    ivec3{0, 1, 0}, pL + vec3(0.0f, 2.0f * tol, 0.0f), tol,
                                    false, inst));
    // The untranslated point is not the local point of the previous hit: rejected.
    TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, 1, 0}, q, tol,
                                    false, inst));
    // Other face (not coarse), opposing face (coarse), other instance: rejected.
    TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{1, 0, 0}, pL, tol,
                                    false, inst));
    TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, -1, 0}, pL, tol,
                                    true, inst));
    TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance + 1, ivec3{0, 1, 0}, pL, tol,
                                    false, inst));
    // A world texel (instance 0) is never an object tap.
    d.instance = 0;
    TV_CHECK(!tv::tapAcceptedObject(prev, tv::packVisibility(d), px, py, instance,
                                    ivec3{0, 1, 0}, pL, tol, false, inst));
    // A miss is never accepted.
    DecodedVisibility miss;
    miss.hit = false;
    miss.t = kInf;
    TV_CHECK(!tv::tapAcceptedObject(prev, tv::packVisibility(miss), px, py, instance,
                                    ivec3{0, 1, 0}, pL, tol, false, inst));
}

TV_TEST(ReprojectWaterClass) {
    // M10: a tap is kept only if its water class equals the pixel's. The previous texel's class is
    // pt::isWaterSurface with the previous frame's water material, so a water level that moved by
    // a voxel cannot feed ground history into a water pixel (or water history into ground).
    constexpr uint16_t kGroundMat = 1;
    constexpr uint16_t kWaterMat = 3;
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    FrameUniforms prev = makeFrame(c, 40, 30, 0.1f, 0.0f);
    prev.waterMaterial = kWaterMat;
    const uint32_t px = 12, py = 9;
    const float t = 20.0f;
    const vec3 p = tv::hitPoint(prev, px, py, t);
    const float tol = 1.5f;
    const int32_t x = static_cast<int32_t>(px), y = static_cast<int32_t>(py);
    const ivec3 nf{0, 1, 0};

    const auto texelOf = [&](uint16_t material) {
        DecodedVisibility d;
        d.hit = true;
        d.voxel = ivec3{1, 2, 3};
        d.normal = nf;
        d.t = t;
        d.material = material;
        return tv::packVisibility(d);
    };
    const VisibilityTexel ground = texelOf(kGroundMat);
    const VisibilityTexel water = texelOf(kWaterMat);

    TV_CHECK(!tv::pt::isWaterSurface(prev, 0, 0, kGroundMat));
    TV_CHECK(tv::pt::isWaterSurface(prev, 0, 0, kWaterMat));

    // Ground pixel: the ground tap is kept, the water tap is rejected (both coarse and not).
    TV_CHECK(tv::tapAccepted(prev, ground, x, y, nf, p, tol, false, false));
    TV_CHECK(!tv::tapAccepted(prev, water, x, y, nf, p, tol, false, false));
    TV_CHECK(tv::tapAccepted(prev, ground, x, y, nf, p, tol, true, false));
    TV_CHECK(!tv::tapAccepted(prev, water, x, y, nf, p, tol, true, false));
    // Water pixel: the reverse.
    TV_CHECK(!tv::tapAccepted(prev, ground, x, y, nf, p, tol, false, true));
    TV_CHECK(tv::tapAccepted(prev, water, x, y, nf, p, tol, false, true));
    TV_CHECK(!tv::tapAccepted(prev, ground, x, y, nf, p, tol, true, true));
    TV_CHECK(tv::tapAccepted(prev, water, x, y, nf, p, tol, true, true));

    // The previous frame's material classifies its texels: with no water in the previous frame the
    // same stored material is ground.
    FrameUniforms noWaterPrev = prev;
    noWaterPrev.waterMaterial = 0;
    TV_CHECK(tv::tapAccepted(noWaterPrev, water, x, y, nf, p, tol, false, false));
    TV_CHECK(!tv::tapAccepted(noWaterPrev, water, x, y, nf, p, tol, false, true));
}
