// Tests for moving voxel objects (voxel/object.hpp): quaternions and the rigid transform
// matrices, tight shape bounds, per-frame slots, the instance BVH, and the scene ray cast
// (world plus objects) against the world-only cast and a brute-force loop over the slots.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::Aabb;
using tv::voxel::BvhNode;
using tv::voxel::InstanceBvh;
using tv::voxel::kBvhLeafSize;
using tv::voxel::kObjectBoundsPad;
using tv::voxel::Mat3x4;
using tv::voxel::ObjectSlot;
using tv::voxel::quat;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::RigidTransform;
using tv::voxel::SceneHit;
using tv::voxel::SceneObject;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

constexpr double kPi = 3.14159265358979323846;

float uniform(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(rng);
}

VoxelAttr randomAttr(std::mt19937& rng) {
    VoxelAttr a;
    a.material = static_cast<uint16_t>(1 + rng() % 200);
    return a;
}

// A tree of rootLevel `level` with `count` random voxels, plus an optional solid box.
std::unique_ptr<VoxelTree> makeTree(uint32_t level, std::mt19937& rng, int count, bool box) {
    auto t = std::make_unique<VoxelTree>(level);
    const auto e = static_cast<uint32_t>(t->extent());
    for (int i = 0; i < count; ++i) {
        const ivec3 p{static_cast<int32_t>(rng() % e), static_cast<int32_t>(rng() % e),
                      static_cast<int32_t>(rng() % e)};
        t->set(p, randomAttr(rng));
    }
    if (box) { // the middle half of every axis: a large solid block
        const auto a = static_cast<int32_t>(e / 4);
        const auto b = static_cast<int32_t>(3 * e / 4);
        t->fillBox(ivec3{a, a, a}, ivec3{b, b, b}, randomAttr(rng));
    }
    return t;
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

// A ray from outside the scene aimed at a random point of it (so most rays hit something).
Ray randomRay(std::mt19937& rng) {
    const vec3 origin{uniform(rng, -20.0f, 80.0f), uniform(rng, -20.0f, 80.0f),
                      uniform(rng, -20.0f, 80.0f)};
    const vec3 target{uniform(rng, 10.0f, 54.0f), uniform(rng, 10.0f, 54.0f),
                      uniform(rng, 10.0f, 54.0f)};
    return Ray{origin, target - origin};
}

bool near(vec3 a, vec3 b, float tol) {
    return std::fabs(a.x - b.x) <= tol && std::fabs(a.y - b.y) <= tol &&
           std::fabs(a.z - b.z) <= tol;
}

bool contains(const Aabb& box, vec3 p) {
    return p.x >= box.min.x && p.x <= box.max.x && p.y >= box.min.y && p.y <= box.max.y &&
           p.z >= box.min.z && p.z <= box.max.z;
}

bool containsBox(const Aabb& outer, const Aabb& inner) {
    return contains(outer, inner.min) && contains(outer, inner.max);
}

// Nearest hit by brute force: every active slot is cast (no bounds test), the world first.
SceneHit bruteScene(TreeView world, std::span<const ObjectSlot> slots, const Ray& ray,
                    float tMax) {
    SceneHit r;
    r.hit = tv::voxel::raycast(world, ray, tMax);
    r.worldNormal = vec3(r.hit.normal);
    r.localOrigin = ray.origin;
    r.localDir = ray.direction;
    for (size_t s = 0; s < slots.size(); ++s) {
        const ObjectSlot& o = slots[s];
        if (!o.active)
            continue;
        const vec3 oo = tv::voxel::transformPoint(o.worldToObject, ray.origin);
        const vec3 od = tv::voxel::transformVector(o.worldToObject, ray.direction);
        const float limit = r.hit.hit ? r.hit.t : tMax;
        const RayHit h = tv::voxel::raycast(o.shape, Ray{oo, od}, limit);
        if (!h.hit)
            continue;
        const auto inst = static_cast<uint32_t>(s + 1);
        if (!r.hit.hit || h.t < r.hit.t || (h.t == r.hit.t && inst < r.instance)) {
            r.hit = h;
            r.instance = inst;
            r.worldNormal = tv::voxel::transformVector(o.objectToWorld, vec3(h.normal));
            r.localOrigin = oo;
            r.localDir = od;
        }
    }
    return r;
}

// Same answer in every field the contract fixes (steps are not compared: brute force does
// not cull, so it counts more traversals).
bool sameScene(const SceneHit& a, const SceneHit& b) {
    if (a.hit.hit != b.hit.hit || a.instance != b.instance)
        return false;
    if (!a.hit.hit)
        return true;
    return a.hit.t == b.hit.t && a.hit.voxel == b.hit.voxel && a.hit.normal == b.hit.normal &&
           a.hit.attr == b.hit.attr && a.worldNormal == b.worldNormal &&
           a.localOrigin == b.localOrigin && a.localDir == b.localDir;
}

struct Scene {
    std::unique_ptr<VoxelTree> world;
    std::vector<std::unique_ptr<VoxelTree>> shapes;
    std::vector<SceneObject> objects;
    std::vector<ObjectSlot> slots;
};

// World of extent 64 with random voxels, and `count` rotated objects of extent 16.
Scene makeScene(std::mt19937& rng, int objectCount, int worldVoxels) {
    Scene s;
    s.world = makeTree(3, rng, worldVoxels, false);
    for (int i = 0; i < objectCount; ++i) {
        s.shapes.push_back(makeTree(2, rng, 30 + i * 5, i % 2 == 0));
        SceneObject o;
        o.shape = s.shapes.back().get();
        o.transform = randomTransform(rng, 50.0f);
        o.prevTransform = o.transform;
        s.objects.push_back(o);
    }
    s.slots = tv::voxel::makeSlots(s.objects);
    return s;
}

} // namespace

TV_TEST(ObjectQuatIdentity) {
    const quat q = tv::voxel::quatFromAxisAngle(vec3{0.0f, 0.0f, 1.0f}, 0.0f);
    TV_CHECK(q.x == 0.0f && q.y == 0.0f && q.z == 0.0f && q.w == 1.0f);
    // The identity transform maps to the identity matrices, exactly.
    const Mat3x4 o2w = tv::voxel::objectToWorld(RigidTransform{});
    const Mat3x4 w2o = tv::voxel::worldToObject(RigidTransform{});
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c) {
            const float expect = c == r ? 1.0f : 0.0f;
            TV_CHECK(o2w.m[r][c] == expect);
            TV_CHECK(w2o.m[r][c] == expect);
        }
    // Normalisation: a non-unit quaternion gives the same matrices.
    RigidTransform scaled;
    scaled.rotation = quat{0.0f, 0.0f, 0.0f, 3.0f};
    const Mat3x4 same = tv::voxel::objectToWorld(scaled);
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 4; ++c)
            TV_CHECK(same.m[r][c] == (c == r ? 1.0f : 0.0f));
}

TV_TEST(ObjectQuatQuarterTurns) {
    // A 90-degree turn about each axis maps the axes to the expected axes (within the float
    // rounding of the quaternion's components).
    const float h = static_cast<float>(kPi / 2.0);
    const struct {
        vec3 axis;
        vec3 from;
        vec3 to;
    } cases[] = {
        {vec3{0, 0, 1}, vec3{1, 0, 0}, vec3{0, 1, 0}},
        {vec3{0, 0, 1}, vec3{0, 1, 0}, vec3{-1, 0, 0}},
        {vec3{1, 0, 0}, vec3{0, 1, 0}, vec3{0, 0, 1}},
        {vec3{0, 1, 0}, vec3{0, 0, 1}, vec3{1, 0, 0}},
    };
    for (const auto& c : cases) {
        RigidTransform t;
        t.rotation = tv::voxel::quatFromAxisAngle(c.axis, h);
        const Mat3x4 m = tv::voxel::objectToWorld(t);
        const vec3 out = tv::voxel::transformVector(m, c.from);
        TV_CHECK(near(out, c.to, 1e-6f));
    }
    // Two quarter turns are a half turn: (1,0,0) -> (-1,0,0).
    const quat q = tv::voxel::quatFromAxisAngle(vec3{0, 0, 1}, h);
    RigidTransform half;
    half.rotation = tv::voxel::quatMultiply(q, q);
    TV_CHECK(near(tv::voxel::transformVector(tv::voxel::objectToWorld(half), vec3{1, 0, 0}),
                  vec3{-1, 0, 0}, 1e-6f));
}

TV_TEST(ObjectQuatMultiplyOrder) {
    // quatMultiply(a, b) applies b first, then a.
    const float h = static_cast<float>(kPi / 2.0);
    const quat a = tv::voxel::quatFromAxisAngle(vec3{0, 0, 1}, h); // z turn
    const quat b = tv::voxel::quatFromAxisAngle(vec3{1, 0, 0}, h); // x turn
    RigidTransform ab;
    ab.rotation = tv::voxel::quatMultiply(a, b);
    RigidTransform ba;
    ba.rotation = tv::voxel::quatMultiply(b, a);
    // (1,0,0): x turn leaves it, then the z turn sends it to (0,1,0).
    TV_CHECK(near(tv::voxel::transformVector(tv::voxel::objectToWorld(ab), vec3{1, 0, 0}),
                  vec3{0, 1, 0}, 1e-6f));
    // (1,0,0): z turn sends it to (0,1,0), then the x turn sends it to (0,0,1).
    TV_CHECK(near(tv::voxel::transformVector(tv::voxel::objectToWorld(ba), vec3{1, 0, 0}),
                  vec3{0, 0, 1}, 1e-6f));
}

TV_TEST(ObjectMatrixInverse) {
    std::mt19937 rng(1234);
    for (int i = 0; i < 200; ++i) {
        const RigidTransform t = randomTransform(rng, 40.0f);
        const Mat3x4 o2w = tv::voxel::objectToWorld(t);
        const Mat3x4 w2o = tv::voxel::worldToObject(t);
        for (int k = 0; k < 4; ++k) {
            const vec3 p{uniform(rng, -10.0f, 10.0f), uniform(rng, -10.0f, 10.0f),
                         uniform(rng, -10.0f, 10.0f)};
            const vec3 back = tv::voxel::transformPoint(w2o, tv::voxel::transformPoint(o2w, p));
            TV_CHECK(near(back, p, 1e-4f));
        }
        // The pivot sits at the position; the position is the pivot in object space.
        TV_CHECK(near(tv::voxel::transformPoint(o2w, t.pivot), t.position, 1e-4f));
        TV_CHECK(near(tv::voxel::transformPoint(w2o, t.position), t.pivot, 1e-4f));
    }
}

TV_TEST(ObjectShapeBoundsEmpty) {
    VoxelTree tree(2);
    ivec3 lo{5, 5, 5}, hi{7, 7, 7};
    tv::voxel::shapeBounds(TreeView(tree), lo, hi);
    TV_CHECK(lo == ivec3(0));
    TV_CHECK(hi == ivec3(0));
    // An empty default view is empty too.
    tv::voxel::shapeBounds(TreeView(), lo, hi);
    TV_CHECK(lo == ivec3(0) && hi == ivec3(0));
}

TV_TEST(ObjectShapeBoundsTight) {
    VoxelTree tree(2); // extent 16
    VoxelAttr a;
    a.material = 1;
    tree.set(ivec3{3, 4, 5}, a);
    tree.set(ivec3{10, 1, 7}, a);
    ivec3 lo, hi;
    tv::voxel::shapeBounds(TreeView(tree), lo, hi);
    TV_CHECK(lo == (ivec3{3, 1, 5}));
    TV_CHECK(hi == (ivec3{11, 5, 8}));

    // Random trees: bounds equal the brute-force min/max of the solid voxels.
    std::mt19937 rng(7);
    for (int trial = 0; trial < 20; ++trial) {
        const auto t = makeTree(2, rng, 1 + trial * 3, trial % 3 == 0);
        ivec3 blo{1000, 1000, 1000}, bhi{-1000, -1000, -1000};
        const TreeView v(*t);
        for (int32_t z = 0; z < 16; ++z)
            for (int32_t y = 0; y < 16; ++y)
                for (int32_t x = 0; x < 16; ++x)
                    if (v.isSolid(ivec3{x, y, z})) {
                        blo = min(blo, ivec3{x, y, z});
                        bhi = max(bhi, ivec3{x + 1, y + 1, z + 1});
                    }
        ivec3 slo, shi;
        tv::voxel::shapeBounds(v, slo, shi);
        TV_CHECK(slo == blo);
        TV_CHECK(shi == bhi);
    }
}

TV_TEST(ObjectMakeSlotsInactive) {
    VoxelTree empty(2);
    VoxelAttr a;
    a.material = 2;
    VoxelTree one(2);
    one.set(ivec3{1, 1, 1}, a);
    const SceneObject objects[] = {
        SceneObject{nullptr, RigidTransform{}, RigidTransform{}},
        SceneObject{&empty, RigidTransform{}, RigidTransform{}},
        SceneObject{&one, RigidTransform{}, RigidTransform{}},
    };
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    TV_CHECK_EQ(slots.size(), size_t(3));
    for (size_t i = 0; i < 2; ++i) {
        TV_CHECK(!slots[i].active);
        TV_CHECK(!slots[i].moved);
        TV_CHECK_EQ(slots[i].rootLevel, 0u);
        TV_CHECK(slots[i].shape.nodes.empty());
    }
    TV_CHECK(slots[2].active);
    TV_CHECK_EQ(slots[2].rootLevel, 2u);
    TV_CHECK(slots[2].shape.nodes.data() == one.nodes().data());
}

TV_TEST(ObjectMakeSlotsMoved) {
    std::mt19937 rng(11);
    const auto tree = makeTree(2, rng, 20, false);
    RigidTransform t = randomTransform(rng, 30.0f);
    SceneObject o{tree.get(), t, t};
    std::vector<SceneObject> objects{o};
    TV_CHECK(!tv::voxel::makeSlots(objects)[0].moved);

    // Position change: moved.
    objects[0].prevTransform.position.x += 0.25f;
    TV_CHECK(tv::voxel::makeSlots(objects)[0].moved);

    // A rotation change is moved (the matrices differ bitwise).
    objects[0] = o;
    objects[0].prevTransform.rotation.x += 0.01f;
    TV_CHECK(tv::voxel::makeSlots(objects)[0].moved);

    // Pivot change alone moves the object only if it changes a matrix: the object-to-world
    // translation is position - R * pivot, so a pivot change moves it.
    objects[0] = o;
    objects[0].prevTransform.pivot.y += 1.0f;
    TV_CHECK(tv::voxel::makeSlots(objects)[0].moved);

    // Previous matrices are those of prevTransform.
    const ObjectSlot s = tv::voxel::makeSlots(objects)[0];
    const Mat3x4 prevO2w = tv::voxel::objectToWorld(objects[0].prevTransform);
    TV_CHECK(std::memcmp(&s.prevObjectToWorld, &prevO2w, sizeof(Mat3x4)) == 0);
    TV_CHECK(std::memcmp(&s.objectToWorld, &s.prevObjectToWorld, sizeof(Mat3x4)) != 0);
}

// The world-bounds pad of object.hpp: kObjectBoundsPad + kObjectBoundsPadRel * m, m = the largest
// |component| of the min/max corners and of the position.
float expectedPad(vec3 mn, vec3 mx, vec3 position) {
    float m = 0.0f;
    for (int a = 0; a < 3; ++a)
        m = std::max({m, std::fabs(mn[a]), std::fabs(mx[a]), std::fabs(position[a])});
    return kObjectBoundsPad + tv::voxel::kObjectBoundsPadRel * m;
}

TV_TEST(ObjectMakeSlotsBounds) {
    std::mt19937 rng(21);
    std::vector<std::unique_ptr<VoxelTree>> trees;
    std::vector<SceneObject> objects;
    for (int i = 0; i < 12; ++i) {
        trees.push_back(makeTree(2, rng, 25, i % 4 == 0));
        SceneObject o;
        o.shape = trees.back().get();
        o.transform = randomTransform(rng, 40.0f);
        o.prevTransform = o.transform;
        objects.push_back(o);
    }
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    for (size_t i = 0; i < slots.size(); ++i) {
        TV_CHECK(slots[i].active);
        TV_CHECK_EQ(slots[i].rootLevel, 2u);
        ivec3 lo, hi;
        tv::voxel::shapeBounds(slots[i].shape, lo, hi);
        const Mat3x4 o2w = tv::voxel::objectToWorld(objects[i].transform);
        TV_CHECK(std::memcmp(&o2w, &slots[i].objectToWorld, sizeof(Mat3x4)) == 0);
        // Every corner of the tight bounds lies within the world bounds.
        for (int k = 0; k < 8; ++k) {
            const vec3 c{static_cast<float>((k & 1) ? hi.x : lo.x),
                         static_cast<float>((k & 2) ? hi.y : lo.y),
                         static_cast<float>((k & 4) ? hi.z : lo.z)};
            TV_CHECK(contains(slots[i].worldBounds, tv::voxel::transformPoint(o2w, c)));
        }
        // Not loose: the bounds are the corner extent grown by the pad only.
        vec3 mn{1e30f, 1e30f, 1e30f}, mx{-1e30f, -1e30f, -1e30f};
        for (int k = 0; k < 8; ++k) {
            const vec3 c{static_cast<float>((k & 1) ? hi.x : lo.x),
                         static_cast<float>((k & 2) ? hi.y : lo.y),
                         static_cast<float>((k & 4) ? hi.z : lo.z)};
            const vec3 w = tv::voxel::transformPoint(o2w, c);
            mn = min(mn, w);
            mx = max(mx, w);
        }
        const float pad = expectedPad(mn, mx, objects[i].transform.position);
        TV_CHECK(near(slots[i].worldBounds.min, mn - vec3(pad), 1e-6f));
        TV_CHECK(near(slots[i].worldBounds.max, mx + vec3(pad), 1e-6f));
    }

    // Translation only: the bounds are the shape's box moved by the position.
    VoxelTree box(2);
    VoxelAttr a;
    a.material = 4;
    box.set(ivec3{1, 0, 0}, a);
    box.set(ivec3{3, 1, 1}, a);
    SceneObject moved{&box, RigidTransform{}, RigidTransform{}};
    moved.transform.position = vec3{5.0f, 6.0f, 7.0f};
    moved.prevTransform = moved.transform;
    const ObjectSlot s = tv::voxel::makeSlots(std::span<const SceneObject>(&moved, 1))[0];
    // Corners reach 9 (the largest magnitude), so the pad is 1/64 + 9 / 65536.
    const float pad = expectedPad(vec3{6.0f, 6.0f, 7.0f}, vec3{9.0f, 8.0f, 9.0f}, moved.transform.position);
    TV_CHECK(std::fabs(pad - (kObjectBoundsPad + 9.0f / 65536.0f)) < 1e-9f);
    TV_CHECK(near(s.worldBounds.min, vec3{6.0f - pad, 6.0f - pad, 7.0f - pad}, 1e-6f));
    TV_CHECK(near(s.worldBounds.max, vec3{9.0f + pad, 8.0f + pad, 9.0f + pad}, 1e-6f));
}

TV_TEST(ObjectBvhEmpty) {
    const std::vector<ObjectSlot> none(5);
    const InstanceBvh bvh = tv::voxel::buildInstanceBvh(none);
    TV_CHECK(bvh.nodes.empty());
    TV_CHECK(bvh.leafSlots.empty());
    const InstanceBvh empty = tv::voxel::buildInstanceBvh({});
    TV_CHECK(empty.nodes.empty());
}

TV_TEST(ObjectBvhInvariants) {
    std::mt19937 rng(31);
    std::vector<std::unique_ptr<VoxelTree>> trees;
    std::vector<SceneObject> objects;
    for (int i = 0; i < 37; ++i) {
        SceneObject o;
        if (i % 7 != 3) { // some inactive slots
            trees.push_back(makeTree(1 + static_cast<uint32_t>(i % 2), rng, 8, false));
            o.shape = trees.back().get();
        }
        o.transform = randomTransform(rng, 60.0f);
        o.prevTransform = o.transform;
        objects.push_back(o);
    }
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    const InstanceBvh bvh = tv::voxel::buildInstanceBvh(slots);
    TV_REQUIRE(!bvh.nodes.empty());

    // Every active slot in exactly one leaf; no inactive slot anywhere.
    std::vector<int> seen(slots.size(), 0);
    for (uint32_t s : bvh.leafSlots) {
        TV_REQUIRE(s < slots.size());
        TV_CHECK(slots[s].active);
        ++seen[s];
    }
    for (size_t s = 0; s < slots.size(); ++s)
        TV_CHECK_EQ(seen[s], slots[s].active ? 1 : 0);

    // Structure from the root: every node visited once; boxes contain their children; leaves
    // hold at most kBvhLeafSize slots and their box is the union of those slots' bounds.
    std::vector<int> visits(bvh.nodes.size(), 0);
    std::vector<uint32_t> stack{0};
    while (!stack.empty()) {
        const uint32_t n = stack.back();
        stack.pop_back();
        TV_REQUIRE(n < bvh.nodes.size());
        ++visits[n];
        const BvhNode& node = bvh.nodes[n];
        const Aabb box{node.min, node.max};
        if (node.count > 0) {
            TV_CHECK(node.count <= kBvhLeafSize);
            TV_REQUIRE(size_t(node.leftOrFirst) + node.count <= bvh.leafSlots.size());
            Aabb u{};
            bool first = true;
            for (uint32_t k = 0; k < node.count; ++k) {
                const Aabb& b = slots[bvh.leafSlots[node.leftOrFirst + k]].worldBounds;
                if (first) {
                    u = b;
                    first = false;
                } else {
                    u.min = min(u.min, b.min);
                    u.max = max(u.max, b.max);
                }
                TV_CHECK(containsBox(box, b));
            }
            TV_CHECK(near(u.min, box.min, 0.0f) && near(u.max, box.max, 0.0f));
        } else {
            TV_REQUIRE(node.leftOrFirst + 1 < bvh.nodes.size());
            for (uint32_t child = node.leftOrFirst; child <= node.leftOrFirst + 1; ++child) {
                const BvhNode& c = bvh.nodes[child];
                TV_CHECK(containsBox(box, Aabb{c.min, c.max}));
                stack.push_back(child);
            }
        }
    }
    for (int v : visits)
        TV_CHECK_EQ(v, 1);

    // Deterministic: the same slots give the same tree.
    const InstanceBvh again = tv::voxel::buildInstanceBvh(slots);
    TV_CHECK(again.leafSlots == bvh.leafSlots);
    TV_CHECK_EQ(again.nodes.size(), bvh.nodes.size());
    for (size_t i = 0; i < std::min(again.nodes.size(), bvh.nodes.size()); ++i) {
        TV_CHECK(again.nodes[i].min == bvh.nodes[i].min);
        TV_CHECK(again.nodes[i].max == bvh.nodes[i].max);
        TV_CHECK_EQ(again.nodes[i].leftOrFirst, bvh.nodes[i].leftOrFirst);
        TV_CHECK_EQ(again.nodes[i].count, bvh.nodes[i].count);
    }
}

TV_TEST(ObjectRaycastNoSlots) {
    // Without active objects the scene cast is the world cast, field for field.
    std::mt19937 rng(41);
    const auto world = makeTree(3, rng, 300, true);
    const TreeView view(*world);
    const std::vector<ObjectSlot> none(3); // inactive slots only
    int hits = 0;
    for (int i = 0; i < 400; ++i) {
        const Ray ray = randomRay(rng);
        const float tMax = i % 3 == 0 ? std::numeric_limits<float>::infinity() : 120.0f;
        const RayHit w = tv::voxel::raycast(view, ray, tMax);
        const SceneHit s = tv::voxel::raycastScene(view, nullptr, none, ray, tMax);
        TV_CHECK_EQ(s.hit.hit, w.hit);
        TV_CHECK_EQ(s.instance, 0u);
        TV_CHECK_EQ(s.hit.steps, w.steps);
        if (w.hit) {
            ++hits;
            TV_CHECK(s.hit.t == w.t);
            TV_CHECK(s.hit.voxel == w.voxel);
            TV_CHECK(s.hit.normal == w.normal);
            TV_CHECK(s.hit.attr == w.attr);
        }
        TV_CHECK(s.worldNormal == vec3(w.normal));
        TV_CHECK(s.localOrigin == ray.origin);
        TV_CHECK(s.localDir == ray.direction);
        TV_CHECK_EQ(tv::voxel::occludedScene(view, nullptr, none, ray, tMax),
                    tv::voxel::occluded(view, ray, tMax));
    }
    TV_CHECK(hits > 50);
}

TV_TEST(ObjectRaycastIdenticalToWorld) {
    // An object with identity rotation and an integer offset hits exactly where the same voxels
    // in the world do: same t, same world voxel (local + offset), same normal.
    std::mt19937 rng(51);
    const auto shape = makeTree(2, rng, 60, true);
    const ivec3 offset{17, 9, 30};
    VoxelTree world(3); // extent 64 holds the object at offset
    const TreeView sv(*shape);
    for (int32_t z = 0; z < 16; ++z)
        for (int32_t y = 0; y < 16; ++y)
            for (int32_t x = 0; x < 16; ++x) {
                const ivec3 p{x, y, z};
                if (const auto a = sv.get(p))
                    world.set(p + offset, *a);
            }
    VoxelTree empty(3);

    SceneObject o{shape.get(), RigidTransform{}, RigidTransform{}};
    o.transform.position = vec3(offset);
    o.prevTransform = o.transform;
    const std::vector<SceneObject> objects{o};
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);

    int hits = 0, bad = 0;
    for (int i = 0; i < 600; ++i) {
        const Ray ray = randomRay(rng);
        const RayHit w = tv::voxel::raycast(TreeView(world), ray, 400.0f);
        const SceneHit s = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 400.0f);
        if (w.hit != s.hit.hit) {
            ++bad;
            continue;
        }
        if (!w.hit)
            continue;
        ++hits;
        const float tol = 1e-4f * std::max(1.0f, w.t);
        if (std::fabs(s.hit.t - w.t) > tol || s.hit.voxel + offset != w.voxel ||
            s.hit.normal != w.normal || s.instance != 1u)
            ++bad;
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(hits > 50);
}

TV_TEST(ObjectRaycastRandomBrute) {
    // Rotated objects and a world: the culled scene cast equals the brute-force loop.
    std::mt19937 rng(61);
    Scene sc = makeScene(rng, 5, 250);
    int hits = 0, objectHits = 0, bad = 0;
    for (int i = 0; i < 1500; ++i) {
        const Ray ray = randomRay(rng);
        const float tMax = i % 4 == 0 ? 300.0f : std::numeric_limits<float>::infinity();
        const SceneHit fast =
            tv::voxel::raycastScene(TreeView(*sc.world), nullptr, sc.slots, ray, tMax);
        const SceneHit slow = bruteScene(TreeView(*sc.world), sc.slots, ray, tMax);
        if (!sameScene(fast, slow))
            ++bad;
        if (fast.hit.hit) {
            ++hits;
            if (fast.instance != 0)
                ++objectHits;
        }
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(hits > 300);
    TV_CHECK(objectHits > 50);
}

TV_TEST(ObjectRaycastSlotOrder) {
    // Reversing the slots gives the same nearest hit (object ids remapped).
    std::mt19937 rng(71);
    Scene sc = makeScene(rng, 6, 120);
    std::vector<ObjectSlot> reversed(sc.slots.rbegin(), sc.slots.rend());
    const auto n = static_cast<uint32_t>(sc.slots.size());
    int bad = 0;
    for (int i = 0; i < 800; ++i) {
        const Ray ray = randomRay(rng);
        const SceneHit a =
            tv::voxel::raycastScene(TreeView(*sc.world), nullptr, sc.slots, ray, 500.0f);
        const SceneHit b =
            tv::voxel::raycastScene(TreeView(*sc.world), nullptr, reversed, ray, 500.0f);
        if (a.hit.hit != b.hit.hit || a.hit.t != b.hit.t || a.hit.voxel != b.hit.voxel ||
            a.hit.normal != b.hit.normal) {
            ++bad;
            continue;
        }
        if (a.instance != 0 && b.instance != n - (a.instance - 1))
            ++bad;
    }
    TV_CHECK_EQ(bad, 0);
}

TV_TEST(ObjectOccludedMatchesRaycast) {
    std::mt19937 rng(81);
    Scene sc = makeScene(rng, 4, 200);
    int occluded = 0, bad = 0;
    for (int i = 0; i < 1500; ++i) {
        const Ray ray = randomRay(rng);
        const float tMax = uniform(rng, 0.0f, 150.0f);
        const bool occ =
            tv::voxel::occludedScene(TreeView(*sc.world), nullptr, sc.slots, ray, tMax);
        const bool hit =
            tv::voxel::raycastScene(TreeView(*sc.world), nullptr, sc.slots, ray, tMax).hit.hit;
        if (occ != hit)
            ++bad;
        occluded += occ ? 1 : 0;
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(occluded > 50);
}

TV_TEST(ObjectWorldWinsTies) {
    // A world voxel and an object voxel at the same place: the hit is the world's.
    VoxelTree world(2);
    VoxelAttr a;
    a.material = 3;
    world.set(ivec3{10, 0, 0}, a);
    VoxelTree shape(1);
    shape.set(ivec3{0, 0, 0}, a);
    SceneObject o{&shape, RigidTransform{}, RigidTransform{}};
    o.transform.position = vec3{10.0f, 0.0f, 0.0f};
    o.prevTransform = o.transform;
    const std::vector<SceneObject> objects{o};
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    const Ray ray{vec3{-5.0f, 0.5f, 0.5f}, vec3{1.0f, 0.0f, 0.0f}};

    const SceneHit both = tv::voxel::raycastScene(TreeView(world), nullptr, slots, ray, 100.0f);
    TV_CHECK(both.hit.hit);
    TV_CHECK_EQ(both.instance, 0u);
    TV_CHECK(both.hit.t == 15.0f);
    TV_CHECK(both.hit.voxel == (ivec3{10, 0, 0}));

    // The object alone (empty world) is found at the same t.
    VoxelTree empty(2);
    const SceneHit alone = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 100.0f);
    TV_CHECK(alone.hit.hit);
    TV_CHECK_EQ(alone.instance, 1u);
    TV_CHECK(alone.hit.t == 15.0f);
    TV_CHECK(alone.hit.voxel == ivec3(0));
    TV_CHECK(alone.worldNormal == vec3(-1.0f, 0.0f, 0.0f));
}

TV_TEST(ObjectLowerSlotWinsTies) {
    // Two identical objects: the lower slot is the hit, whatever the order of the array.
    VoxelTree shape(1);
    VoxelAttr a;
    a.material = 5;
    shape.set(ivec3{0, 0, 0}, a);
    VoxelTree empty(2);
    SceneObject o{&shape, RigidTransform{}, RigidTransform{}};
    o.transform.position = vec3{10.0f, 0.0f, 0.0f};
    o.prevTransform = o.transform;
    const std::vector<SceneObject> objects{o, o};
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    const Ray ray{vec3{-5.0f, 0.5f, 0.5f}, vec3{1.0f, 0.0f, 0.0f}};
    const SceneHit ab = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 100.0f);
    TV_CHECK_EQ(ab.instance, 1u);
    std::vector<ObjectSlot> swapped{slots[1], slots[0]};
    const SceneHit ba = tv::voxel::raycastScene(TreeView(empty), nullptr, swapped, ray, 100.0f);
    TV_CHECK_EQ(ba.instance, 1u);
    TV_CHECK(ab.hit.t == ba.hit.t);
}

TV_TEST(ObjectMakeSlotsRootLevelLimit) {
    // rootLevel 7 (16384 voxels per side) is the largest shape that is active; rootLevel 8 is not.
    VoxelAttr a;
    a.material = 9;
    VoxelTree big(7);
    big.set(ivec3{16383, 16383, 16383}, a);
    VoxelTree tooBig(8);
    tooBig.set(ivec3{0, 0, 0}, a);
    const SceneObject objects[] = {
        SceneObject{&big, RigidTransform{}, RigidTransform{}},
        SceneObject{&tooBig, RigidTransform{}, RigidTransform{}},
    };
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    TV_CHECK(slots[0].active);
    TV_CHECK_EQ(slots[0].rootLevel, 7u);
    TV_CHECK(!slots[1].active);
    TV_CHECK(slots[1].shape.nodes.empty());

    // The active one is traversed; the inactive one is never hit even on its own voxel.
    const Ray ray{vec3{-5.0f, 16383.5f, 16383.5f}, vec3{1.0f, 0.0f, 0.0f}};
    VoxelTree empty(2);
    const SceneHit hit = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 100000.0f);
    TV_CHECK(hit.hit.hit);
    TV_CHECK_EQ(hit.instance, 1u);
    TV_CHECK(hit.hit.voxel == (ivec3{16383, 16383, 16383}));
    const Ray ray2{vec3{-5.0f, 0.5f, 0.5f}, vec3{1.0f, 0.0f, 0.0f}};
    TV_CHECK(!tv::voxel::raycastScene(TreeView(empty), nullptr,
                                      std::span<const ObjectSlot>(slots.data() + 1, 1), ray2,
                                      100000.0f)
                  .hit.hit);
}

TV_TEST(ObjectRaycastFarObjectsBrute) {
    // Objects 30000..60000 voxels from the origin with random rotations: the culled scene cast
    // equals the brute-force loop (no bounds test) for rays aimed at the edges and corners of the
    // objects' world boxes.
    std::mt19937 rng(91);
    const auto world = makeTree(3, rng, 100, false);
    std::vector<std::unique_ptr<VoxelTree>> shapes;
    std::vector<SceneObject> objects;
    for (int i = 0; i < 6; ++i) {
        shapes.push_back(makeTree(2, rng, 40, true)); // solid block [4, 12)^3 in object space
        SceneObject o;
        o.shape = shapes.back().get();
        o.transform.rotation = randomRotation(rng);
        o.transform.position = vec3{uniform(rng, 30000.0f, 60000.0f),
                                    uniform(rng, 30000.0f, 60000.0f),
                                    uniform(rng, 30000.0f, 60000.0f)};
        o.transform.pivot = vec3{uniform(rng, 0.0f, 16.0f), uniform(rng, 0.0f, 16.0f),
                                 uniform(rng, 0.0f, 16.0f)};
        o.prevTransform = o.transform;
        objects.push_back(o);
    }
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);

    int bad = 0, objectHits = 0, hits = 0;
    for (int i = 0; i < 1000; ++i) {
        const auto index = static_cast<size_t>(rng() % slots.size());
        const ObjectSlot& target = slots[index];
        // Aim inside the solid block, at its edges and corners (just inside) or between them.
        vec3 local{};
        for (int a = 0; a < 3; ++a) {
            const auto pick = static_cast<uint32_t>(rng() % 3);
            local[a] = pick == 0 ? 4.001f : (pick == 1 ? 11.999f : uniform(rng, 4.0f, 12.0f));
        }
        const vec3 p = tv::voxel::transformPoint(target.objectToWorld, local);
        const vec3 dir{uniform(rng, -1.0f, 1.0f), uniform(rng, -1.0f, 1.0f),
                       uniform(rng, -1.0f, 1.0f)};
        const vec3 origin = p - dir * uniform(rng, 20.0f, 200.0f);
        const Ray ray{origin, p - origin};
        const float tMax = i % 4 == 0 ? 400.0f : std::numeric_limits<float>::infinity();
        const SceneHit fast = tv::voxel::raycastScene(TreeView(*world), nullptr, slots, ray, tMax);
        const SceneHit slow = bruteScene(TreeView(*world), slots, ray, tMax);
        if (!sameScene(fast, slow))
            ++bad;
        if (fast.hit.hit) {
            ++hits;
            if (fast.instance != 0)
                ++objectHits;
        }
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(hits > 200);
    TV_CHECK(objectHits > 100);
}

TV_TEST(ObjectRaycastRotatedIdenticalToWorld) {
    // An object turned by 90 degrees about y, with an integer translation, is the same voxels as
    // a world copy: local cell (x, y, z) occupies the world cell (z, y, -x - 1) + offset. Hits
    // agree in t (1e-4 relative) and in voxel once mapped back.
    std::mt19937 rng(53);
    const auto shape = makeTree(2, rng, 60, true);
    const ivec3 offset{32, 8, 40};
    VoxelTree world(3); // extent 64 holds the rotated object at offset
    const TreeView sv(*shape);
    for (int32_t z = 0; z < 16; ++z)
        for (int32_t y = 0; y < 16; ++y)
            for (int32_t x = 0; x < 16; ++x) {
                const ivec3 p{x, y, z};
                if (const auto a = sv.get(p))
                    world.set(ivec3{z, y, -x - 1} + offset, *a);
            }
    VoxelTree empty(3);

    SceneObject o{shape.get(), RigidTransform{}, RigidTransform{}};
    o.transform.rotation = tv::voxel::quatFromAxisAngle(vec3{0.0f, 1.0f, 0.0f}, 1.5707963f);
    o.transform.position = vec3(offset);
    o.prevTransform = o.transform;
    const std::vector<SceneObject> objects{o};
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);

    int hits = 0, bad = 0;
    for (int i = 0; i < 600; ++i) {
        // Rays from outside aimed at random points of the object's cube in the world.
        const vec3 target{uniform(rng, 32.0f, 48.0f), uniform(rng, 8.0f, 24.0f),
                          uniform(rng, 24.0f, 40.0f)};
        const vec3 origin{uniform(rng, -20.0f, 80.0f), uniform(rng, -20.0f, 80.0f),
                          uniform(rng, -20.0f, 80.0f)};
        const Ray ray{origin, target - origin};
        const RayHit w = tv::voxel::raycast(TreeView(world), ray, 400.0f);
        const SceneHit s = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 400.0f);
        if (w.hit != s.hit.hit) {
            ++bad;
            continue;
        }
        if (!w.hit)
            continue;
        ++hits;
        const ivec3 v = s.hit.voxel;
        const ivec3 mapped = ivec3{v.z, v.y, -v.x - 1} + offset;
        const float tol = 1e-4f * std::max(1.0f, w.t);
        if (std::fabs(s.hit.t - w.t) > tol || mapped != w.voxel || s.instance != 1u)
            ++bad;
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(hits > 50);
}

TV_TEST(ObjectCoplanarFaceTieWorldWins) {
    // The object's -x face lies exactly in the plane of the world voxel's -x face (x = 10), and
    // both cover the ray at y = 0.7, z = 0.5 (the object is offset by half a voxel in y). Both
    // hits are at t = 15: the world wins.
    VoxelTree world(2);
    VoxelAttr a;
    a.material = 3;
    world.set(ivec3{10, 0, 0}, a);
    VoxelTree shape(1);
    shape.set(ivec3{0, 0, 0}, a);
    SceneObject o{&shape, RigidTransform{}, RigidTransform{}};
    o.transform.position = vec3{10.0f, 0.5f, 0.0f};
    o.prevTransform = o.transform;
    const std::vector<SceneObject> objects{o};
    const std::vector<ObjectSlot> slots = tv::voxel::makeSlots(objects);
    const Ray ray{vec3{-5.0f, 0.7f, 0.5f}, vec3{1.0f, 0.0f, 0.0f}};

    const SceneHit both = tv::voxel::raycastScene(TreeView(world), nullptr, slots, ray, 100.0f);
    TV_CHECK(both.hit.hit);
    TV_CHECK(both.hit.t == 15.0f);
    TV_CHECK_EQ(both.instance, 0u);
    TV_CHECK(both.hit.voxel == (ivec3{10, 0, 0}));
    TV_CHECK(both.worldNormal == vec3(-1.0f, 0.0f, 0.0f));

    // The object alone is hit at the same t, so the tie is real.
    VoxelTree empty(2);
    const SceneHit alone = tv::voxel::raycastScene(TreeView(empty), nullptr, slots, ray, 100.0f);
    TV_CHECK(alone.hit.hit);
    TV_CHECK(alone.hit.t == 15.0f);
    TV_CHECK_EQ(alone.instance, 1u);
}
