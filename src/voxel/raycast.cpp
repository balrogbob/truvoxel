#include "voxel/raycast.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>

#include "core/log.hpp"
#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace tv::voxel {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
// Direction components smaller than this are treated as exactly zero (the ray never crosses
// that axis). Keeps the reciprocal below 1e30, so no division or overflow surprises per step.
constexpr float kTinyDirection = 1e-30f;

// Per-ray constants, computed once: the direction with tiny components zeroed, and its
// reciprocal (0 where the component is 0; such axes are never crossed).
struct Setup {
    bool ok = false; // finite origin and direction, and a non-zero direction
    vec3 origin{};
    vec3 dir{};
    vec3 invDir{};
};

Setup setup(const Ray& ray) {
    Setup s;
    bool nonZero = false;
    for (int a = 0; a < 3; ++a) {
        const float o = ray.origin[a];
        const float d = ray.direction[a];
        if (!std::isfinite(o) || !std::isfinite(d))
            return s;
        s.origin[a] = o;
        const float dc = std::fabs(d) < kTinyDirection ? 0.0f : d;
        s.dir[a] = dc;
        s.invDir[a] = dc != 0.0f ? 1.0f / dc : 0.0f;
        nonZero = nonZero || dc != 0.0f;
    }
    s.ok = nonZero;
    return s;
}

// State shared by both traversals: the parameter and voxel at which the ray first meets the
// tree box, and the normal used for a hit on that voxel.
struct Entry {
    bool valid = false;
    float tEnter = 0.0f;
    ivec3 voxel{};
    ivec3 normal{};
};

// Voxel coordinate of a point along one axis, clamped to [0, hi]. Clamping happens in float
// before the conversion so that the cast is always defined.
int32_t voxelCoord(float p, int32_t hi) {
    const float c = std::clamp(p, 0.0f, static_cast<float>(hi));
    return static_cast<int32_t>(std::floor(c));
}

// Clips the ray against the half-open box [0, extent)^3. A point with a coordinate exactly at
// `extent` is outside; one at exactly 0 is inside.
Entry enterTree(const VoxelTree& tree, const Setup& s, float tMax) {
    Entry e;
    if (!s.ok)
        return e;
    const float extent = static_cast<float>(tree.extent());
    float tEntry = -kInf; // largest entry parameter over the axes
    float tExit = kInf;   // smallest exit parameter over the axes
    int entryAxis = -1;
    bool inside = true;
    for (int a = 0; a < 3; ++a) {
        const float o = s.origin[a];
        const float d = s.dir[a];
        if (o < 0.0f || o >= extent)
            inside = false;
        if (d == 0.0f) {
            // Parallel to this slab: the ray never crosses it, so it must lie inside it.
            if (o < 0.0f || o >= extent)
                return e;
            continue;
        }
        // The entry plane is the one the ray moves away from for d < 0 (the far face) and the
        // near face for d > 0; the exit plane is the other one.
        const float lo = d > 0.0f ? 0.0f : extent;
        const float hi = d > 0.0f ? extent : 0.0f;
        const float tIn = (lo - o) * s.invDir[a];
        const float tOut = (hi - o) * s.invDir[a];
        if (tIn > tEntry) {
            tEntry = tIn; // strict: lowest axis index wins ties
            entryAxis = a;
        }
        tExit = std::min(tExit, tOut);
    }
    const float tStart = std::max(0.0f, tEntry);
    // Half-open: the ray is in the box for t in [tStart, tExit). An origin inside the box on a
    // min face that points outward has tStart == tExit == 0, yet it starts inside the first
    // voxel, so that case is accepted at t = 0. !(...) also rejects NaN tMax.
    const bool startsInside = inside && tStart == 0.0f;
    if (!(tStart < tExit || startsInside) || !(tStart <= tMax))
        return e;
    e.valid = true;
    e.tEnter = tStart;

    const int32_t hi = tree.extent() - 1;
    const vec3 p = s.origin + s.dir * tStart;
    e.voxel = ivec3{voxelCoord(p.x, hi), voxelCoord(p.y, hi), voxelCoord(p.z, hi)};

    // Entered from outside the box: the hit normal is the entry face normal.
    if (!inside && entryAxis >= 0)
        e.normal[entryAxis] = s.dir[entryAxis] > 0.0f ? -1 : 1;
    return e;
}

// Maximum iterations either traversal can take before it stops with a miss. A correct
// traversal needs at most 3 * extent (every step moves some axis forward and no axis ever
// moves back), so this cap is only a guard.
uint32_t iterationCap(const VoxelTree& tree) {
    return 3u * static_cast<uint32_t>(tree.extent()) + 8u;
}

// True if voxels a and b lie in the same aligned cell of size 4^level.
bool sameCell(ivec3 a, ivec3 b, uint32_t level) {
    const int shift = 2 * static_cast<int>(level);
    return (a.x >> shift) == (b.x >> shift) && (a.y >> shift) == (b.y >> shift) &&
           (a.z >> shift) == (b.z >> shift);
}

// A LodView that is in use must have been built from this tree (lod.hpp): a stale array would
// read out of bounds. Checked once per call.
void checkView(const VoxelTree& tree, const LodView& view) {
    TV_ASSERT(view.nodes.size() == tree.nodes().size(),
              "stale LodView: %zu entries for a tree of %zu nodes", view.nodes.size(),
              tree.nodes().size());
}

// The attribute of a LOD hit on `record` (lodRecordAttr; {} when the view has no records).
VoxelAttr lodAttr(const LodView& view, uint32_t record) {
    if (view.records.empty())
        return VoxelAttr{};
    TV_ASSERT(record < view.records.size(), "LOD record %u out of %zu", record,
              view.records.size());
    return lodRecordAttr(view.records[record]);
}

} // namespace

RayHit raycastReference(const VoxelTree& tree, const Ray& ray, float tMax, const LodView* lod) {
    RayHit r;
    const Setup s = setup(ray);
    const Entry e = enterTree(tree, s, tMax);
    if (!e.valid)
        return r;
    const int32_t extent = tree.extent();
    const uint32_t cap = iterationCap(tree);
    const bool useLod = lod != nullptr && lod->enabled();
    if (useLod)
        checkView(tree, *lod);
    ivec3 v = e.voxel;
    ivec3 normal = e.normal;
    float t = e.tEnter;

    std::array<int32_t, 3> step{};
    for (int ax = 0; ax < 3; ++ax) {
        const float d = s.dir[ax];
        step[ax] = d > 0.0f ? 1 : (d < 0.0f ? -1 : 0);
    }
    // Parameter at which the ray crosses the next voxel face on `ax`, recomputed from the
    // origin each time (no accumulated rounding error).
    auto nextCross = [&](int ax) -> float {
        if (step[ax] == 0)
            return kInf;
        const int32_t boundary = v[ax] + (step[ax] > 0 ? 1 : 0);
        return (static_cast<float>(boundary) - s.origin[ax]) / s.dir[ax];
    };
    std::array<float, 3> tNext{};
    for (int ax = 0; ax < 3; ++ax)
        tNext[ax] = nextCross(ax);

    for (uint32_t it = 0; it < cap; ++it) {
        r.steps = it + 1;
        if (useLod) {
            const LodCell cell = lodQuery(tree, lod, v);
            if (cell.solid) {
                r.hit = true;
                r.t = t;
                r.voxel = cell.cellMin;
                r.normal = normal;
                r.attr = cell.attr;
                r.lodLevel = cell.level;
                r.lodRecord = cell.record;
                return r;
            }
        } else if (const auto start = tree.get(v)) {
            r.hit = true;
            r.t = t;
            r.voxel = v;
            r.normal = normal;
            r.attr = *start;
            return r;
        }
        // Ties resolve x, then y, then z (strict comparisons keep the earlier axis).
        int axis = 0;
        if (tNext[1] < tNext[axis])
            axis = 1;
        if (tNext[2] < tNext[axis])
            axis = 2;
        const float tCross = tNext[axis];
        if (!(tCross <= tMax) || !(tCross < kInf))
            return r;
        v[axis] += step[axis];
        if (v[axis] < 0 || v[axis] >= extent)
            return r;
        t = tCross;
        normal = ivec3{};
        normal[axis] = -step[axis];
        tNext[axis] = nextCross(axis);
    }
    return r; // cap reached: miss
}

RayHit raycast(const VoxelTree& tree, const Ray& ray, float tMax, const LodView* lod) {
    RayHit r;
    const Setup s = setup(ray);
    const Entry e = enterTree(tree, s, tMax);
    if (!e.valid)
        return r;
    const std::vector<Node>& nodes = tree.nodes();
    const std::vector<VoxelAttr>& attrs = tree.attrs();
    const uint32_t root = tree.rootLevel();
    const int32_t extent = tree.extent();
    const uint32_t cap = iterationCap(tree);
    const bool useLod = lod != nullptr && lod->enabled();
    if (useLod)
        checkView(tree, *lod);

    // nodeAt[L] is the node at level L whose cell contains the current voxel. Levels above
    // `level` are ancestors, so they stay valid until the voxel leaves them.
    std::array<uint32_t, kMaxRootLevel + 1> nodeAt{};
    nodeAt[root] = 0;
    uint32_t level = root;

    ivec3 v = e.voxel;
    float t = e.tEnter;
    ivec3 normal = e.normal;

    for (uint32_t it = 0; it < cap; ++it) {
        r.steps = it + 1;

        // Descend while the child is a node. Stop at an empty cell (skipped whole), at a
        // collapsed LOD cell (hit), or at a set voxel bit on level 1 (hit). The empty cell is
        // the child of the node at `level` that contains v, or a LOD group of size 2 sc.
        int32_t size = 0;
        ivec3 cellMin{};
        for (;;) {
            const uint32_t node = nodeAt[level];
            const Node& n = nodes[node];
            const uint64_t mask = n.mask();
            const int shift = 2 * (static_cast<int>(level) - 1);
            const ivec3 local{(v.x >> shift) & 3, (v.y >> shift) & 3, (v.z >> shift) & 3};
            const uint32_t i = childIndex(local);
            const int32_t sc = levelSize(level - 1);

            // Lod step 1: the group of v (2 sc per axis) as one cell.
            if (useLod) {
                const int32_t gSize = 2 * sc;
                const ivec3 gMin{v.x & ~(gSize - 1), v.y & ~(gSize - 1), v.z & ~(gSize - 1)};
                if (lodIsLeaf(*lod, gMin, gSize)) {
                    const uint32_t g = childGroup(i);
                    if (((lod->nodes[node].groups >> g) & 1u) != 0) {
                        r.hit = true;
                        r.t = t;
                        r.voxel = gMin;
                        r.normal = normal;
                        r.lodLevel = 2 * level - 1;
                        r.lodRecord = lodGroupRecord(lod->nodes[node], g);
                        r.attr = lodAttr(*lod, r.lodRecord);
                        return r;
                    }
                    size = gSize;
                    cellMin = gMin;
                    break;
                }
            }

            const bool set = ((mask >> i) & 1u) != 0;
            if (level == 1) {
                if (set) {
                    r.hit = true;
                    r.t = t;
                    r.voxel = v;
                    r.normal = normal;
                    r.attr = attrs[n.childBase + rankBelow(mask, i)];
                    return r;
                }
                size = 1;
                cellMin = v;
                break;
            }

            const ivec3 childMin{v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1)};
            // Lod step 3: the child cell is a leaf.
            if (useLod && lodIsLeaf(*lod, childMin, sc)) {
                if (set && ((lod->nodes[node].collapsed() >> i) & 1u) != 0) {
                    const uint32_t slot = n.childBase + rankBelow(mask, i);
                    r.hit = true;
                    r.t = t;
                    r.voxel = childMin;
                    r.normal = normal;
                    r.lodLevel = 2 * level - 2;
                    r.lodRecord = lod->nodes[slot].recordBase;
                    r.attr = lodAttr(*lod, r.lodRecord);
                    return r;
                }
                size = sc;
                cellMin = childMin;
                break;
            }
            if (!set) {
                size = sc;
                cellMin = childMin;
                break;
            }
            nodeAt[level - 1] = n.childBase + rankBelow(mask, i);
            --level;
        }

        // Exit the cell through the nearest face (ties x, y, z).
        int axis = -1;
        float tExit = kInf;
        for (int a = 0; a < 3; ++a) {
            const float d = s.dir[a];
            if (d == 0.0f)
                continue;
            const int32_t plane = d > 0.0f ? cellMin[a] + size : cellMin[a];
            const float te = (static_cast<float>(plane) - s.origin[a]) * s.invDir[a];
            if (axis < 0 || te < tExit) {
                tExit = te;
                axis = a;
            }
        }
        if (axis < 0 || !(tExit < kInf))
            return r; // unreachable: the direction is non-zero and finite
        if (!(tExit <= tMax))
            return r;
        t = std::max(t, tExit);

        // Next voxel. The exit axis moves to the neighbouring cell. Every other axis takes the
        // voxel containing the exit point, clamped to the range it may still move through:
        // forward only, and inside the current cell. Ties on those axes therefore never send
        // the ray backwards.
        ivec3 next{};
        for (int a = 0; a < 3; ++a) {
            const float d = s.dir[a];
            if (a == axis) {
                next[a] = d > 0.0f ? cellMin[a] + size : cellMin[a] - 1;
            } else if (d == 0.0f) {
                next[a] = v[a];
            } else {
                const int32_t lo = d > 0.0f ? v[a] : cellMin[a];
                const int32_t hi = d > 0.0f ? cellMin[a] + size - 1 : v[a];
                const float p = s.origin[a] + d * t;
                next[a] = static_cast<int32_t>(
                    std::floor(std::clamp(p, static_cast<float>(lo), static_cast<float>(hi))));
            }
        }
        if (next[axis] < 0 || next[axis] >= extent)
            return r;

        // Ancestors of the old voxel that also contain the new one stay on the stack: pop up
        // to the deepest level whose cell holds both.
        const ivec3 previous = v;
        v = next;
        while (level < root && !sameCell(v, previous, level))
            ++level;

        normal = ivec3{};
        normal[axis] = s.dir[axis] > 0.0f ? -1 : 1;
    }
    return r; // cap reached: miss
}

bool occluded(const VoxelTree& tree, const Ray& ray, float tMax, const LodView* lod) {
    return raycast(tree, ray, tMax, lod).hit;
}

} // namespace tv::voxel
