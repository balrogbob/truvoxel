// Tests for the uniform power-of-two object scale (M13c, voxel/object.hpp "Transforms"):
//   - scale 1 (and any invalid scale) gives the M8 matrices bit for bit (a copy of the old
//     formulas below);
//   - scaled matrices are exact power-of-two multiples of the unscaled ones (rotation part);
//   - world -> object -> world round trips for k in {2, 4, 8};
//   - the CPU scene ray cast on a scaled shape hits the same surfaces, at the same t, with the
//     same voxel, attribute and world normal, as the same shape built at k times the
//     resolution (each voxel a k^3 block) at scale 1;
//   - world bounds of a scaled slot contain every transformed voxel corner.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "core/math.hpp"
#include "material_table.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "render/path_reference.hpp"
#include "render/pt_common.hpp"
#include "render/reprojection.hpp"
#include "test.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace {

using tv::Camera;
using tv::DecodedVisibility;
using tv::FrameUniforms;
using tv::ivec3;
using tv::vec3;
using tv::voxel::Aabb;
using tv::voxel::Mat3x4;
using tv::voxel::ObjectSlot;
using tv::voxel::quat;
using tv::voxel::Ray;
using tv::voxel::RigidTransform;
using tv::voxel::SceneHit;
using tv::voxel::SceneObject;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::VisibilityTexel;

Camera makeCamera(vec3 position, float yaw, float pitch) {
    Camera c;
    c.position = position;
    c.yaw = yaw;
    c.pitch = pitch;
    return c;
}

float uniform(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(rng);
}

quat randomRotation(std::mt19937& rng) {
    const vec3 axis{uniform(rng, -1.0f, 1.0f), uniform(rng, -1.0f, 1.0f),
                    uniform(rng, -1.0f, 1.0f)};
    return tv::voxel::quatFromAxisAngle(axis, uniform(rng, -3.1f, 3.1f));
}

RigidTransform randomTransform(std::mt19937& rng, float range) {
    RigidTransform t;
    t.rotation = randomRotation(rng);
    t.position = vec3{uniform(rng, 0.0f, range), uniform(rng, 0.0f, range),
                      uniform(rng, 0.0f, range)};
    t.pivot = vec3{uniform(rng, 0.0f, 8.0f), uniform(rng, 0.0f, 8.0f), uniform(rng, 0.0f, 8.0f)};
    return t;
}

VoxelAttr randomAttr(std::mt19937& rng) {
    VoxelAttr a;
    a.material = static_cast<uint16_t>(1 + rng() % 200);
    return a;
}

bool sameBits(const Mat3x4& a, const Mat3x4& b) {
    return std::memcmp(&a, &b, sizeof(Mat3x4)) == 0;
}

float maxAbs(vec3 v) {
    return std::max({std::fabs(v.x), std::fabs(v.y), std::fabs(v.z)});
}

bool near(vec3 a, vec3 b, float tol) {
    return std::fabs(a.x - b.x) <= tol && std::fabs(a.y - b.y) <= tol &&
           std::fabs(a.z - b.z) <= tol;
}

bool contains(const Aabb& box, vec3 p) {
    return p.x >= box.min.x && p.x <= box.max.x && p.y >= box.min.y && p.y <= box.max.y &&
           p.z >= box.min.z && p.z <= box.max.z;
}

// ---- The M8 matrices (before M13c), copied from the original object.cpp. ----

void oldRotationFromQuat(quat q, double r[3][3]) {
    const double x0 = q.x, y0 = q.y, z0 = q.z, w0 = q.w;
    const double n = std::sqrt(x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0);
    if (!(n > 0.0)) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r[i][j] = i == j ? 1.0 : 0.0;
        return;
    }
    const double x = x0 / n, y = y0 / n, z = z0 / n, w = w0 / n;
    r[0][0] = 1.0 - 2.0 * (y * y + z * z);
    r[0][1] = 2.0 * (x * y - z * w);
    r[0][2] = 2.0 * (x * z + y * w);
    r[1][0] = 2.0 * (x * y + z * w);
    r[1][1] = 1.0 - 2.0 * (x * x + z * z);
    r[1][2] = 2.0 * (y * z - x * w);
    r[2][0] = 2.0 * (x * z - y * w);
    r[2][1] = 2.0 * (y * z + x * w);
    r[2][2] = 1.0 - 2.0 * (x * x + y * y);
}

Mat3x4 oldMakeMat(const double r[3][3], const double t[3]) {
    Mat3x4 m{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            m.m[i][j] = static_cast<float>(r[i][j]);
        m.m[i][3] = static_cast<float>(t[i]);
    }
    return m;
}

Mat3x4 oldObjectToWorld(const RigidTransform& t) {
    double r[3][3];
    oldRotationFromQuat(t.rotation, r);
    const double pos[3] = {t.position.x, t.position.y, t.position.z};
    const double piv[3] = {t.pivot.x, t.pivot.y, t.pivot.z};
    double d[3];
    for (int i = 0; i < 3; ++i) {
        double rp = 0.0;
        for (int j = 0; j < 3; ++j)
            rp += r[i][j] * piv[j];
        d[i] = pos[i] - rp;
    }
    return oldMakeMat(r, d);
}

Mat3x4 oldWorldToObject(const RigidTransform& t) {
    double r[3][3];
    oldRotationFromQuat(t.rotation, r);
    const double pos[3] = {t.position.x, t.position.y, t.position.z};
    const double piv[3] = {t.pivot.x, t.pivot.y, t.pivot.z};
    double rt[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            rt[i][j] = r[j][i];
    double d[3];
    for (int i = 0; i < 3; ++i) {
        double rp = 0.0;
        for (int j = 0; j < 3; ++j)
            rp += rt[i][j] * pos[j];
        d[i] = piv[i] - rp;
    }
    return oldMakeMat(rt, d);
}

// A shape: its voxel cells (object space) and the tree holding them.
struct Shape {
    std::unique_ptr<VoxelTree> tree;
    std::vector<std::pair<ivec3, VoxelAttr>> cells;
};

// Random cells in [0, 16)^3 plus a solid block [4, 12)^3, in a tree of rootLevel 2 (extent 16).
Shape makeShape(std::mt19937& rng, int randomCells) {
    Shape s;
    s.tree = std::make_unique<VoxelTree>(2);
    auto put = [&](ivec3 p, VoxelAttr a) {
        s.cells.emplace_back(p, a);
    };
    for (int i = 0; i < randomCells; ++i)
        put(ivec3{static_cast<int32_t>(rng() % 16), static_cast<int32_t>(rng() % 16),
                  static_cast<int32_t>(rng() % 16)},
            randomAttr(rng));
    const VoxelAttr box = randomAttr(rng);
    for (int z = 4; z < 12; ++z)
        for (int y = 4; y < 12; ++y)
            for (int x = 4; x < 12; ++x)
                put(ivec3{x, y, z}, box);
    for (const auto& [p, a] : s.cells)
        s.tree->set(p, a);
    return s;
}

// Smallest rootLevel (>= 2) whose extent holds 16 * k.
uint32_t levelFor(int k) {
    uint32_t level = 2;
    while ((1 << (2 * level)) < 16 * k)
        ++level;
    return level;
}

} // namespace

TV_TEST(ObjectScaleOneBitExact) {
    // scale 1, and every invalid scale (treated as 1), gives the M8 matrices exactly.
    std::mt19937 rng(77);
    const float invalid[] = {0.0f, 0.5f, 3.0f, -2.0f, 16.0f, 1.5f};
    for (int i = 0; i < 300; ++i) {
        RigidTransform t = randomTransform(rng, 40.0f);
        t.scale = 1.0f;
        TV_CHECK(sameBits(tv::voxel::objectToWorld(t), oldObjectToWorld(t)));
        TV_CHECK(sameBits(tv::voxel::worldToObject(t), oldWorldToObject(t)));
        for (float s : invalid) {
            t.scale = s;
            TV_CHECK(sameBits(tv::voxel::objectToWorld(t), oldObjectToWorld(t)));
            TV_CHECK(sameBits(tv::voxel::worldToObject(t), oldWorldToObject(t)));
        }
    }
}

TV_TEST(ObjectScalePowerOfTwoExact) {
    // The rotation part is an exact power-of-two multiple: for any vector v,
    // objectToWorld_k(v) == k * objectToWorld_1(v) and worldToObject_k(v) == worldToObject_1(v) / k
    // bit for bit (float products and sums scale exactly by a power of two).
    std::mt19937 rng(5);
    for (int i = 0; i < 200; ++i) {
        RigidTransform t = randomTransform(rng, 40.0f);
        const Mat3x4 o1 = tv::voxel::objectToWorld(t);
        const Mat3x4 w1 = tv::voxel::worldToObject(t);
        for (float k : {2.0f, 4.0f, 8.0f}) {
            t.scale = k;
            const Mat3x4 ok = tv::voxel::objectToWorld(t);
            const Mat3x4 wk = tv::voxel::worldToObject(t);
            const vec3 v{uniform(rng, -10.0f, 10.0f), uniform(rng, -10.0f, 10.0f),
                         uniform(rng, -10.0f, 10.0f)};
            const vec3 a = tv::voxel::transformVector(ok, v);
            const vec3 b = tv::voxel::transformVector(o1, v) * k;
            TV_CHECK(a == b);
            const vec3 c = tv::voxel::transformVector(wk, v);
            const vec3 d = tv::voxel::transformVector(w1, v) * (1.0f / k);
            TV_CHECK(c == d);
        }
    }
}

TV_TEST(ObjectScaleRoundTrip) {
    std::mt19937 rng(31);
    for (float k : {2.0f, 4.0f, 8.0f}) {
        for (int i = 0; i < 150; ++i) {
            RigidTransform t = randomTransform(rng, 40.0f);
            t.scale = k;
            const Mat3x4 o2w = tv::voxel::objectToWorld(t);
            const Mat3x4 w2o = tv::voxel::worldToObject(t);
            for (int j = 0; j < 4; ++j) {
                const vec3 p{uniform(rng, -10.0f, 10.0f), uniform(rng, -10.0f, 10.0f),
                             uniform(rng, -10.0f, 10.0f)};
                const vec3 w = tv::voxel::transformPoint(o2w, p);
                const vec3 back = tv::voxel::transformPoint(w2o, w);
                const float tol = 2e-5f * (1.0f + maxAbs(w) + maxAbs(p));
                TV_CHECK(near(back, p, tol));
                const vec3 o = tv::voxel::transformPoint(w2o, p);
                const vec3 again = tv::voxel::transformPoint(o2w, o);
                TV_CHECK(near(again, p, 2e-5f * (1.0f + maxAbs(o) + maxAbs(p))));
            }
            // The pivot sits at the position; the position is the pivot in object space.
            TV_CHECK(near(tv::voxel::transformPoint(o2w, t.pivot), t.position,
                          2e-5f * (1.0f + maxAbs(t.position))));
            TV_CHECK(near(tv::voxel::transformPoint(w2o, t.position), t.pivot,
                          2e-5f * (1.0f + maxAbs(t.pivot))));
        }
    }
}

TV_TEST(ObjectScaleMatchesDoubleResolution) {
    // A shape at scale k hits the same surfaces as the same shape at k times the resolution at
    // scale 1: the transform keeps rotation and position, and the pivot is k times as far out.
    std::mt19937 rng(99);
    int hits = 0;
    int rays = 0;
    for (int k : {2, 4, 8}) {
        const uint32_t bigLevel = levelFor(k);
        const Shape small = makeShape(rng, 120);
        // The same cells at k times the resolution: each a k^3 block (same attributes).
        const std::unique_ptr<VoxelTree> big = std::make_unique<VoxelTree>(bigLevel);
        for (const auto& [p, a] : small.cells)
            for (int z = 0; z < k; ++z)
                for (int y = 0; y < k; ++y)
                    for (int x = 0; x < k; ++x)
                        big->set(ivec3{p.x * k + x, p.y * k + y, p.z * k + z}, a);

        for (int i = 0; i < 40; ++i) {
            RigidTransform t = randomTransform(rng, 20.0f);
            RigidTransform td = t;
            td.scale = 1.0f;
            td.pivot = t.pivot * static_cast<float>(k);
            t.scale = static_cast<float>(k);

            const std::vector<SceneObject> objA{SceneObject{small.tree.get(), t, t}};
            const std::vector<SceneObject> objB{SceneObject{big.get(), td, td}};
            const auto slotsA = tv::voxel::makeSlots(objA);
            const auto slotsB = tv::voxel::makeSlots(objB);
            VoxelTree empty(2);
            const TreeView world(empty);

            for (int r = 0; r < 20; ++r) {
                const vec3 dir{uniform(rng, -1.0f, 1.0f), uniform(rng, -1.0f, 1.0f),
                               uniform(rng, -1.0f, 1.0f)};
                const float fk = static_cast<float>(k);
                const vec3 target = t.position + vec3{uniform(rng, -8.0f, 8.0f),
                                                      uniform(rng, -8.0f, 8.0f),
                                                      uniform(rng, -8.0f, 8.0f)} * fk;
                // Origins far outside the shape (its reach is about 42 k from the position), so no ray
                // starts inside it.
                const Ray ray{target + dir * (100.0f * fk), -dir};
                const float tMax = 1.0e5f;
                const SceneHit a = tv::voxel::raycastScene(world, nullptr, slotsA, ray, tMax);
                const SceneHit b = tv::voxel::raycastScene(world, nullptr, slotsB, ray, tMax);
                ++rays;
                TV_CHECK_EQ(a.hit.hit, b.hit.hit);
                if (!a.hit.hit || !b.hit.hit)
                    continue;
                ++hits;
                TV_CHECK_EQ(a.instance, 1u);
                TV_CHECK_EQ(b.instance, 1u);
                TV_CHECK(std::fabs(a.hit.t - b.hit.t) <= 1e-4f * std::max(1.0f, a.hit.t));
                TV_CHECK(a.hit.attr == b.hit.attr);
                TV_CHECK(a.hit.normal == b.hit.normal); // same axis in both object spaces
                TV_CHECK(near(a.worldNormal, b.worldNormal, 1e-4f));
                // The world normal is a unit vector (objectToWorld / k, exactly).
                const float nLen2 = a.worldNormal.x * a.worldNormal.x +
                                    a.worldNormal.y * a.worldNormal.y +
                                    a.worldNormal.z * a.worldNormal.z;
                TV_CHECK(std::fabs(nLen2 - 1.0f) < 1e-5f);
                // The object-space direction is the world direction scaled by 1 / k.
                const float lenWorld = std::sqrt(ray.direction.x * ray.direction.x +
                                                 ray.direction.y * ray.direction.y +
                                                 ray.direction.z * ray.direction.z);
                const float lenObj = std::sqrt(a.localDir.x * a.localDir.x +
                                               a.localDir.y * a.localDir.y +
                                               a.localDir.z * a.localDir.z);
                TV_CHECK(std::fabs(lenObj * fk - lenWorld) <= 1e-5f * lenWorld);
                // The hit point agrees (the same world point, within float error).
                const vec3 pA = a.localOrigin + a.localDir * a.hit.t;
                const vec3 pWorldA = tv::voxel::transformPoint(
                    tv::voxel::objectToWorld(t), pA);
                const vec3 pWorld = ray.origin + ray.direction * a.hit.t;
                TV_CHECK(near(pWorldA, pWorld, 1e-3f * std::max(1.0f, maxAbs(pWorld))));
            }
        }
    }
    // The comparison is meaningful only if rays actually hit.
    TV_CHECK(hits > 100);
    TV_CHECK(rays == 3 * 40 * 20);
}

TV_TEST(ObjectScaleWorldBoundsContainVoxels) {
    std::mt19937 rng(2024);
    for (float k : {2.0f, 4.0f, 8.0f}) {
        for (int i = 0; i < 40; ++i) {
            const Shape s = makeShape(rng, 60);
            SceneObject o{s.tree.get(), randomTransform(rng, 60.0f), {}};
            o.transform.scale = k;
            o.prevTransform = o.transform;
            const std::vector<SceneObject> objs{o};
            const auto slots = tv::voxel::makeSlots(objs);
            TV_CHECK(slots[0].active);
            for (const auto& [p, a] : s.cells) {
                for (int c = 0; c < 8; ++c) {
                    const vec3 corner{static_cast<float>(p.x + (c & 1)),
                                      static_cast<float>(p.y + ((c >> 1) & 1)),
                                      static_cast<float>(p.z + ((c >> 2) & 1))};
                    const vec3 w = tv::voxel::transformPoint(slots[0].objectToWorld, corner);
                    TV_CHECK(contains(slots[0].worldBounds, w));
                }
            }
        }
    }
}

TV_TEST(ObjectScaleObjectNormalMatchesDoubleResolution) {
    // objectNormalToWorld of a scaled object equals that of the k = 1 twin (same rotation,
    // pivot k times as far out) bit for bit, and is a unit vector; objectInvScale is 1 / k.
    std::mt19937 rng(8);
    const vec3 axes[6] = {vec3{1, 0, 0}, vec3{-1, 0, 0}, vec3{0, 1, 0},
                          vec3{0, -1, 0}, vec3{0, 0, 1}, vec3{0, 0, -1}};
    for (int i = 0; i < 200; ++i) {
        const RigidTransform t = randomTransform(rng, 30.0f);
        TV_CHECK(tv::voxel::objectInvScale(tv::voxel::objectToWorld(t)) == 1.0f);
        for (float k : {2.0f, 4.0f, 8.0f}) {
            RigidTransform ts = t;
            ts.scale = k;
            RigidTransform td = t;
            td.pivot = t.pivot * k;
            const Mat3x4 os = tv::voxel::objectToWorld(ts);
            const Mat3x4 od = tv::voxel::objectToWorld(td);
            TV_CHECK(tv::voxel::objectInvScale(os) == 1.0f / k);
            for (const vec3& n : axes) {
                const vec3 a = tv::voxel::objectNormalToWorld(os, n);
                const vec3 b = tv::voxel::objectNormalToWorld(od, n);
                TV_CHECK(a == b);
                const float len2 = a.x * a.x + a.y * a.y + a.z * a.z;
                TV_CHECK(std::fabs(len2 - 1.0f) < 1e-5f);
            }
        }
    }
}

TV_TEST(ObjectScaleReprojectObjectTolerance) {
    // An object tap is accepted when the WORLD plane distance is within tol: the object-space
    // distance k * |d| is compared with tol. k = 1 is the old test (bit for bit).
    const Camera c = makeCamera(vec3(0.5f, 1.0f, -2.0f), 0.2f, -0.1f);
    FrameUniforms prev{};
    tv::fillCameraUniforms(c, 40, 30, prev);
    const int32_t px = 12, py = 9;
    const float t = 20.0f;
    const float tol = 1.5f;
    const uint32_t instance = 5;
    const vec3 q = tv::hitPoint(prev, static_cast<uint32_t>(px), static_cast<uint32_t>(py), t);

    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{7, 8, 9};
    d.normal = ivec3{0, 1, 0};
    d.t = t;
    d.instance = instance;
    d.material = 3;
    const VisibilityTexel texel = tv::packVisibility(d);

    for (float k : {1.0f, 2.0f, 8.0f}) {
        tv::GpuInstance inst{};
        // prevWorldToObject: translation (0, 2, 0). objectToWorld: k * identity (the scale).
        const float w2o[12] = {1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0};
        std::copy(w2o, w2o + 12, inst.prevWorldToObject);
        const float o2w[12] = {k, 0, 0, 0, 0, k, 0, 0, 0, 0, k, 0};
        std::copy(o2w, o2w + 12, inst.objectToWorld);
        const vec3 base = q + vec3(0.0f, 2.0f, 0.0f); // the local point of the same hit
        // Object-space offsets along the face normal: 0.9 tol / k is within tol in the world.
        const vec3 inside = base + vec3(0.0f, 0.9f * tol / k, 0.0f);
        const vec3 outside = base + vec3(0.0f, 1.1f * tol / k, 0.0f);
        TV_CHECK(tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, 1, 0}, inside, tol,
                                       false, inst));
        TV_CHECK(!tv::tapAcceptedObject(prev, texel, px, py, instance, ivec3{0, 1, 0}, outside,
                                        tol, false, inst));
    }
}

TV_TEST(ObjectScalePathReferenceMatchesDoubleResolution) {
    // A sun-lit solid cube as a scaled object (k = 2, 4) and as its k-times-resolution twin at
    // scale 1: the path reference's radiance per pixel and sample agrees. A wrong object normal
    // (not divided by k) would scale the sun term by k, so the comparison catches it.
    constexpr uint32_t kWidth = 32;
    constexpr uint32_t kHeight = 24;
    tvtest::MaterialTable materials;
    tv::GpuMaterial lambert{};
    lambert.albedo = vec3(0.5f);
    lambert.roughness = 1.0f;
    lambert.ior = 1.5f;
    materials[1] = lambert;

    for (int k : {2, 4}) {
        const auto kf = static_cast<float>(k);
        VoxelAttr a{};
        a.material = 1;
        VoxelTree small(2);
        small.fillBox(ivec3{3, 3, 3}, ivec3{13, 13, 13}, a);
        VoxelTree big(levelFor(k));
        big.fillBox(ivec3{3 * k, 3 * k, 3 * k}, ivec3{13 * k, 13 * k, 13 * k}, a);

        RigidTransform t;
        t.rotation = tv::voxel::quatFromAxisAngle(vec3{0.3f, 1.0f, 0.5f}, 0.8f);
        t.position = vec3{20.0f, 10.0f, 20.0f};
        t.pivot = vec3{3.0f, 3.0f, 3.0f};
        RigidTransform ts = t;
        ts.scale = kf;
        RigidTransform td = t;
        td.pivot = t.pivot * kf;

        // Camera in front of the cube's centre, looking down at it (yaw 0, pitch -0.5).
        const vec3 centre = tv::voxel::transformPoint(tv::voxel::objectToWorld(ts), vec3{8, 8, 8});
        const float pitch = -0.5f;
        const vec3 forward{0.0f, std::sin(pitch), std::cos(pitch)};
        const Camera camera = makeCamera(centre - forward * (40.0f * kf), 0.0f, pitch);
        FrameUniforms frame{};
        tv::fillCameraUniforms(camera, kWidth, kHeight, frame);
        frame.extent = 256;
        frame.sunDirection = vec3(0.0f, 1.0f, 0.0f);
        frame.sunRadiance = vec3(3.0f);
        frame.sunCosAngle = std::cos(0.01f);
        frame.skyZenith = vec3{};
        frame.skyHorizon = vec3{};
        frame.skyGround = vec3{};
        frame.maxBounces = 1;
        frame.seed = 1;
        frame.debugView = 0;
        frame.frameIndex = 0;
        frame.countUnique = 0;

        VoxelTree world(4);
        const tv::LightList lights = tv::buildLightList(world, materials);
        frame.lightCount = uint32_t(lights.lights.size());
        frame.lightTotalPower = lights.totalPower;

        const std::vector<SceneObject> objA{SceneObject{&small, ts, ts}};
        const std::vector<SceneObject> objB{SceneObject{&big, td, td}};
        const auto slotsA = tv::voxel::makeSlots(objA);
        const auto slotsB = tv::voxel::makeSlots(objB);

        uint32_t lit = 0;
        for (uint32_t py = 0; py < kHeight; ++py) {
            for (uint32_t px = 0; px < kWidth; ++px) {
                vec3 sumA{};
                vec3 sumB{};
                for (uint32_t sample = 0; sample < 2; ++sample) {
                    sumA = sumA + tv::tracePathSample(world, materials, lights, frame, px, py,
                                                      sample, nullptr, slotsA);
                    sumB = sumB + tv::tracePathSample(world, materials, lights, frame, px, py,
                                                      sample, nullptr, slotsB);
                }
                if (sumB.x > 0.0f || sumB.y > 0.0f || sumB.z > 0.0f)
                    ++lit;
                for (int ch = 0; ch < 3; ++ch) {
                    const float want = sumB[ch];
                    const float got = sumA[ch];
                    const float tolPx = 1e-3f * std::max(std::fabs(want), 0.01f);
                    TV_CHECK(std::fabs(got - want) <= tolPx);
                }
            }
        }
        TV_CHECK(lit > 20u); // about 40 pixels see the lit cube: the comparison is not vacuous
    }
}

// The shaded and denoise paths (shade.comp, denoise_prep.comp, atrous.comp: tvVisShadingNormal,
// the normal view) take an object hit's normal to world with tvObjectNormal, which divides the
// rotated vector by k. CPU equivalent: pt::shadingNormal then objectNormalToWorld. At k = 2, 4, 8
// every such normal is a unit vector (a scaled object does not get length-k normals, whose
// powers overflow in the denoiser's dot-product weights), and at k = 1 the result is bit-exact
// the plain rotation.
TV_TEST(ObjectScaleShadedNormalUnitAtScale) {
    std::mt19937 rng(11);
    const ivec3 faces[6] = {ivec3{1, 0, 0}, ivec3{-1, 0, 0}, ivec3{0, 1, 0},
                            ivec3{0, -1, 0}, ivec3{0, 0, 1}, ivec3{0, 0, -1}};
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    for (int i = 0; i < 200; ++i) {
        const RigidTransform t = randomTransform(rng, 30.0f);
        // A stored normal: a random direction on the hemisphere of each face (the decoded
        // normal is normalized, so the shading normal is unit).
        vec3 dirs[3];
        for (vec3& d : dirs) {
            do {
                d = vec3(unit(rng), unit(rng), unit(rng));
            } while (dot(d, d) < 0.01f);
            d = normalize(d);
        }
        for (float k : {1.0f, 2.0f, 4.0f, 8.0f}) {
            RigidTransform ts = t;
            ts.scale = k;
            const Mat3x4 os = tv::voxel::objectToWorld(ts);
            for (const ivec3& face : faces) {
                // Face path (stored == 0) and stored path (a stored normal in the face's half-space).
                const vec3 faceN = tv::pt::shadingNormal(0, face);
                const vec3 faceW = tv::voxel::objectNormalToWorld(os, faceN);
                const float len2 = dot(faceW, faceW);
                TV_CHECK(std::fabs(len2 - 1.0f) < 1e-5f);
                TV_CHECK(std::isfinite(std::pow(len2, 128.0f)));
                for (const vec3& d : dirs) {
                    const vec3 dd = dot(d, vec3(face)) > 0.0f ? d : -d;
                    const uint16_t stored = tv::voxel::encodeNormal(dd);
                    const vec3 sn = tv::pt::shadingNormal(stored, face);
                    const vec3 w = tv::voxel::objectNormalToWorld(os, sn);
                    const float wl2 = dot(w, w);
                    TV_CHECK(std::fabs(wl2 - 1.0f) < 1e-4f);
                    TV_CHECK(std::isfinite(std::pow(wl2, 128.0f)));
                    if (k == 1.0f) {
                        // k = 1: no division (objectInvScale == 1 exactly): the plain rotation.
                        TV_CHECK(tv::voxel::objectInvScale(os) == 1.0f);
                        TV_CHECK(tv::voxel::objectNormalToWorld(os, sn) ==
                                 tv::voxel::transformVector(os, sn));
                    }
                }
            }
        }
    }
}
