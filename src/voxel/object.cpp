#include "voxel/object.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "voxel/water_surface.hpp"

namespace tv::voxel {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
// Direction components below this magnitude are treated as zero (raycast.hpp convention).
constexpr float kTinyDir = 1.0e-30f;

// Rotation matrix of a unit quaternion (q normalized in double; identity for a zero quat).
void rotationFromQuat(quat q, double r[3][3]) {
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

// M13c: the scale k of a transform (1, 2, 4 or 8; any other value is treated as 1), in double.
double scaleOf(float s) {
    return (s == 2.0f || s == 4.0f || s == 8.0f) ? static_cast<double>(s) : 1.0;
}

Mat3x4 makeMat(const double r[3][3], const double t[3]) {
    Mat3x4 m{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j)
            m.m[i][j] = static_cast<float>(r[i][j]);
        m.m[i][3] = static_cast<float>(t[i]);
    }
    return m;
}

// Bounds of a segment origin + dir * [0, tMax] against a box, inclusive; the GLSL tvRayBox
// order (scene_traverse.glsl): per axis t0 = (bmin - o) * inv, t1 = (bmax - o) * inv, sorted.
bool segmentMeetsBox(vec3 origin, vec3 dir, float tMax, const Aabb& box) {
    float tEntry = 0.0f;
    float tExit = tMax;
    for (int a = 0; a < 3; ++a) {
        const float d = dir[a];
        const float o = origin[a];
        const float lo = box.min[a];
        const float hi = box.max[a];
        if (std::fabs(d) < kTinyDir) {
            if (o < lo || o > hi)
                return false;
            continue;
        }
        const float inv = 1.0f / d;
        float t0 = (lo - o) * inv;
        float t1 = (hi - o) * inv;
        if (t0 > t1)
            std::swap(t0, t1);
        tEntry = std::max(tEntry, t0);
        tExit = std::min(tExit, t1);
    }
    return tEntry <= tExit;
}

// Recursive-free build of the instance BVH (see object.hpp for the rule).
struct BvhBuilder {
    std::span<const ObjectSlot> slots;
    std::vector<uint32_t>& order; // active slot indices, permuted in place
    InstanceBvh& out;

    vec3 centre(uint32_t s) const {
        const Aabb& b = slots[s].worldBounds;
        return (b.min + b.max) * 0.5f;
    }

    void build(uint32_t node, size_t begin, size_t end) {
        Aabb box{};
        bool first = true;
        for (size_t k = begin; k < end; ++k) {
            const Aabb& b = slots[order[k]].worldBounds;
            if (first) {
                box = b;
                first = false;
            } else {
                box.min = min(box.min, b.min);
                box.max = max(box.max, b.max);
            }
        }
        out.nodes[node].min = box.min;
        out.nodes[node].max = box.max;

        const size_t n = end - begin;
        if (n <= kBvhLeafSize) {
            out.nodes[node].leftOrFirst = static_cast<uint32_t>(out.leafSlots.size());
            out.nodes[node].count = static_cast<uint32_t>(n);
            for (size_t k = begin; k < end; ++k)
                out.leafSlots.push_back(order[k]);
            return;
        }

        // Axis along which the centres spread most (first axis on ties).
        vec3 cmin = centre(order[begin]);
        vec3 cmax = cmin;
        for (size_t k = begin + 1; k < end; ++k) {
            const vec3 c = centre(order[k]);
            cmin = min(cmin, c);
            cmax = max(cmax, c);
        }
        const vec3 spread = cmax - cmin;
        int axis = 0;
        if (spread.y > spread.x)
            axis = 1;
        if (spread.z > spread[axis])
            axis = 2;

        std::sort(order.begin() + static_cast<std::ptrdiff_t>(begin),
                  order.begin() + static_cast<std::ptrdiff_t>(end),
                  [&](uint32_t a, uint32_t b) {
                      const float ca = centre(a)[axis];
                      const float cb = centre(b)[axis];
                      if (ca != cb)
                          return ca < cb;
                      return a < b;
                  });

        const auto left = static_cast<uint32_t>(out.nodes.size());
        out.nodes.resize(out.nodes.size() + 2);
        out.nodes[node].leftOrFirst = left;
        out.nodes[node].count = 0;
        const size_t mid = begin + n / 2;
        build(left, begin, mid);
        build(left + 1, mid, end);
    }
};

} // namespace

float objectInvScale(const Mat3x4& o2w) {
    // The 3x3 part is k R and each column of R is unit, so the first column's length is k up to
    // the rounding of R; k is a power of two, so its exponent is the rounded log2 of that
    // length (exact; far from a rounding boundary). 1 for k = 1.
    const float a = o2w.m[0][0];
    const float b = o2w.m[1][0];
    const float c = o2w.m[2][0];
    const float len = std::sqrt(a * a + b * b + c * c);
    if (!(len > 0.0f && len < 1.0e30f))
        return 1.0f; // not a scaled rigid matrix (e.g. an all-zero record): k = 1
    const int e = static_cast<int>(std::lround(std::log2(len)));
    return std::ldexp(1.0f, -e);
}

vec3 objectNormalToWorld(const Mat3x4& objectToWorld, vec3 n) {
    return transformVector(objectToWorld, n) * objectInvScale(objectToWorld);
}

quat quatFromAxisAngle(vec3 axis, float radians) {
    const double ax = axis.x, ay = axis.y, az = axis.z;
    const double len = std::sqrt(ax * ax + ay * ay + az * az);
    if (!(len > 0.0))
        return quat{};
    const double half = 0.5 * static_cast<double>(radians);
    const double s = std::sin(half);
    quat q;
    q.x = static_cast<float>(ax / len * s);
    q.y = static_cast<float>(ay / len * s);
    q.z = static_cast<float>(az / len * s);
    q.w = static_cast<float>(std::cos(half));
    return q;
}

quat quatMultiply(quat a, quat b) {
    const double aw = a.w, ax = a.x, ay = a.y, az = a.z;
    const double bw = b.w, bx = b.x, by = b.y, bz = b.z;
    quat q;
    q.w = static_cast<float>(aw * bw - ax * bx - ay * by - az * bz);
    q.x = static_cast<float>(aw * bx + ax * bw + ay * bz - az * by);
    q.y = static_cast<float>(aw * by - ax * bz + ay * bw + az * bx);
    q.z = static_cast<float>(aw * bz + ax * by - ay * bx + az * bw);
    return q;
}

Mat3x4 objectToWorld(const RigidTransform& t) {
    double r[3][3];
    rotationFromQuat(t.rotation, r);
    const double k = scaleOf(t.scale);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[i][j] *= k; // k R: exact (k is a power of two; k = 1 leaves R as it is)
    const double pos[3] = {t.position.x, t.position.y, t.position.z};
    const double piv[3] = {t.pivot.x, t.pivot.y, t.pivot.z};
    double d[3];
    for (int i = 0; i < 3; ++i) {
        double rp = 0.0;
        for (int j = 0; j < 3; ++j)
            rp += r[i][j] * piv[j];
        d[i] = pos[i] - rp;
    }
    return makeMat(r, d);
}

Mat3x4 worldToObject(const RigidTransform& t) {
    double r[3][3];
    rotationFromQuat(t.rotation, r);
    const double pos[3] = {t.position.x, t.position.y, t.position.z};
    const double piv[3] = {t.pivot.x, t.pivot.y, t.pivot.z};
    const double inv = 1.0 / scaleOf(t.scale); // exact
    // Transposed rotation over k: row i of R^T / k is column i of R, divided by k.
    double rt[3][3];
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            rt[i][j] = r[j][i] * inv;
    double d[3];
    for (int i = 0; i < 3; ++i) {
        double rp = 0.0;
        for (int j = 0; j < 3; ++j)
            rp += rt[i][j] * pos[j];
        d[i] = piv[i] - rp;
    }
    return makeMat(rt, d);
}

vec3 transformPoint(const Mat3x4& m, vec3 p) {
    const float x = ((m.m[0][0] * p.x + m.m[0][1] * p.y) + m.m[0][2] * p.z) + m.m[0][3];
    const float y = ((m.m[1][0] * p.x + m.m[1][1] * p.y) + m.m[1][2] * p.z) + m.m[1][3];
    const float z = ((m.m[2][0] * p.x + m.m[2][1] * p.y) + m.m[2][2] * p.z) + m.m[2][3];
    return vec3{x, y, z};
}

vec3 transformVector(const Mat3x4& m, vec3 v) {
    const float x = (m.m[0][0] * v.x + m.m[0][1] * v.y) + m.m[0][2] * v.z;
    const float y = (m.m[1][0] * v.x + m.m[1][1] * v.y) + m.m[1][2] * v.z;
    const float z = (m.m[2][0] * v.x + m.m[2][1] * v.y) + m.m[2][2] * v.z;
    return vec3{x, y, z};
}

void shapeBounds(TreeView shape, ivec3& lo, ivec3& hi) {
    lo = ivec3{};
    hi = ivec3{};
    if (shape.nodes.empty() || shape.nodes[0].mask() == 0 || shape.rootLevel == 0)
        return;

    ivec3 mn{std::numeric_limits<int32_t>::max()};
    ivec3 mx{std::numeric_limits<int32_t>::min()};
    struct Item {
        uint32_t node;
        uint32_t level;
        ivec3 origin;
    };
    std::vector<Item> stack;
    stack.push_back(Item{0, shape.rootLevel, ivec3{}});
    while (!stack.empty()) {
        const Item it = stack.back();
        stack.pop_back();
        const Node& n = shape.nodes[it.node];
        const uint64_t mask = n.mask();
        uint32_t k = 0; // rank of the set bit within the run
        for (uint64_t m = mask; m != 0; m &= m - 1, ++k) {
            const auto i = static_cast<uint32_t>(std::countr_zero(m));
            if (it.level == 1) {
                const ivec3 p = it.origin + childCoord(i);
                mn = min(mn, p);
                mx = max(mx, p + ivec3{1, 1, 1});
            } else {
                const int32_t sc = levelSize(it.level - 1);
                stack.push_back(Item{n.childBase + k, it.level - 1,
                                     it.origin + childCoord(i) * sc});
            }
        }
    }
    lo = mn;
    hi = mx;
}

std::vector<ObjectSlot> makeSlots(std::span<const SceneObject> objects) {
    std::vector<ObjectSlot> slots(objects.size());
    for (size_t i = 0; i < objects.size(); ++i) {
        const SceneObject& o = objects[i];
        if (o.shape == nullptr)
            continue;
        const TreeView view(*o.shape);
        if (view.rootLevel > kMaxObjectRootLevel)
            continue; // too large for the GPU's instance encoding: inactive
        ivec3 lo{}, hi{};
        shapeBounds(view, lo, hi);
        if (lo == hi)
            continue; // empty shape: inactive

        ObjectSlot& s = slots[i];
        s.active = true;
        s.objectToWorld = objectToWorld(o.transform);
        s.worldToObject = worldToObject(o.transform);
        s.prevObjectToWorld = objectToWorld(o.prevTransform);
        s.prevWorldToObject = worldToObject(o.prevTransform);
        s.moved = std::memcmp(&s.objectToWorld, &s.prevObjectToWorld, sizeof(Mat3x4)) != 0 ||
                  std::memcmp(&s.worldToObject, &s.prevWorldToObject, sizeof(Mat3x4)) != 0;
        s.rootLevel = o.shape->rootLevel();
        s.shape = view;

        const vec3 flo{static_cast<float>(lo.x), static_cast<float>(lo.y),
                       static_cast<float>(lo.z)};
        const vec3 fhi{static_cast<float>(hi.x), static_cast<float>(hi.y),
                       static_cast<float>(hi.z)};
        vec3 mn{kInf, kInf, kInf};
        vec3 mx{-kInf, -kInf, -kInf};
        for (int k = 0; k < 8; ++k) {
            const vec3 c{(k & 1) != 0 ? fhi.x : flo.x, (k & 2) != 0 ? fhi.y : flo.y,
                         (k & 4) != 0 ? fhi.z : flo.z};
            const vec3 w = transformPoint(s.objectToWorld, c);
            mn = min(mn, w);
            mx = max(mx, w);
        }
        // Pad grows with magnitude (object.hpp, "World bounds"): m = largest |component| of the
        // min/max corners and of the position.
        float m = 0.0f;
        for (int a = 0; a < 3; ++a)
            m = std::max({m, std::fabs(mn[a]), std::fabs(mx[a]),
                          std::fabs(o.transform.position[a])});
        const float pad = kObjectBoundsPad + kObjectBoundsPadRel * m;
        s.worldBounds.min = mn - vec3{pad};
        s.worldBounds.max = mx + vec3{pad};
    }
    return slots;
}

InstanceBvh buildInstanceBvh(std::span<const ObjectSlot> slots) {
    InstanceBvh bvh;
    std::vector<uint32_t> order;
    for (size_t s = 0; s < slots.size(); ++s) {
        if (slots[s].active)
            order.push_back(static_cast<uint32_t>(s));
    }
    if (order.empty())
        return bvh;
    bvh.nodes.resize(1);
    BvhBuilder builder{slots, order, bvh};
    builder.build(0, 0, order.size());
    return bvh;
}

SceneHit raycastScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                      const Ray& ray, float tMax) {
    return raycastScene(world, lod, slots, nullptr, ray, tMax);
}

SceneHit raycastScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                      const WaterSurface* water, const Ray& ray, float tMax) {
    SceneHit result;
    result.hit = raycast(world, ray, tMax, lod);
    result.instance = 0;
    result.worldNormal = vec3(result.hit.normal);
    result.localOrigin = ray.origin;
    result.localDir = ray.direction;
    uint32_t steps = result.hit.steps;

    for (size_t s = 0; s < slots.size(); ++s) {
        const ObjectSlot& o = slots[s];
        if (!o.active)
            continue;
        const float segMax = result.hit.hit ? std::min(tMax, result.hit.t) : tMax;
        if (!segmentMeetsBox(ray.origin, ray.direction, segMax, o.worldBounds))
            continue;
        const vec3 objOrigin = transformPoint(o.worldToObject, ray.origin);
        const vec3 objDir = transformVector(o.worldToObject, ray.direction);
        const float limit = result.hit.hit ? result.hit.t : tMax;
        const RayHit h = raycast(o.shape, Ray{objOrigin, objDir}, limit, nullptr);
        steps += h.steps;
        if (!h.hit)
            continue;
        const auto inst = static_cast<uint32_t>(s + 1);
        const bool better = !result.hit.hit || h.t < result.hit.t ||
                            (h.t == result.hit.t && inst < result.instance);
        if (better) {
            result.hit = h;
            result.instance = inst;
            result.worldNormal = objectNormalToWorld(o.objectToWorld, vec3(h.normal));
            result.localOrigin = objOrigin;
            result.localDir = objDir;
        }
    }
    // Water (M10): tMax' = best.t if hit; replaces best iff t < best.t. raycastWater misses an
    // empty surface (O(1) with a valid summary), so no empty() test here.
    if (water != nullptr) {
        const float waterMax = result.hit.hit ? result.hit.t : tMax;
        const RayHit wh = raycastWater(*water, ray, waterMax);
        steps += wh.steps;
        if (wh.hit && (!result.hit.hit || wh.t < result.hit.t)) {
            result.hit = wh;
            result.instance = 0;
            result.worldNormal = vec3(wh.normal);
            result.localOrigin = ray.origin;
            result.localDir = ray.direction;
        }
    }
    result.hit.steps = steps;
    return result;
}

bool occludedScene(TreeView world, const LodView* lod, std::span<const ObjectSlot> slots,
                   const Ray& ray, float tMax) {
    if (raycast(world, ray, tMax, lod).hit)
        return true;
    for (const ObjectSlot& o : slots) {
        if (!o.active)
            continue;
        if (!segmentMeetsBox(ray.origin, ray.direction, tMax, o.worldBounds))
            continue;
        const vec3 objOrigin = transformPoint(o.worldToObject, ray.origin);
        const vec3 objDir = transformVector(o.worldToObject, ray.direction);
        if (raycast(o.shape, Ray{objOrigin, objDir}, tMax, nullptr).hit)
            return true;
    }
    return false;
}

} // namespace tv::voxel
