// M9 physics (physics/collide.hpp): voxel-native sphere contacts against cells.
#include "physics/collide.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

#include "voxel/object.hpp"

namespace tv::physics {
namespace {

// The sphere-vs-cells rule (collide.hpp). solid(ivec3) answers for cells of size c.
template <typename Solid>
bool sphereRule(vec3 p, float r, float m, uint32_t c, vec3 fallback, const Solid& solid,
                Contact& out) {
    const float cf = float(c);
    const ivec3 k = floorToInt(p / cf);
    if (solid(k)) {
        vec3 g{};
        for (int32_t dz = -1; dz <= 1; ++dz)
            for (int32_t dy = -1; dy <= 1; ++dy)
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;
                    const ivec3 o{dx, dy, dz};
                    if (!solid(k + o))
                        g = g + vec3(o);
                }
        out.normal = length(g) > 0.0f ? normalize(g) : fallback;
        out.separation = -(r + cf * 0.5f);
        out.point = p;
        return true;
    }

    const float reach = r + m;
    const ivec3 lo = floorToInt((p - vec3{reach, reach, reach}) / cf);
    const ivec3 hi = floorToInt((p + vec3{reach, reach, reach}) / cf);
    bool any = false;
    float best = 0.0f;
    for (int32_t z = lo.z; z <= hi.z; ++z)
        for (int32_t y = lo.y; y <= hi.y; ++y)
            for (int32_t x = lo.x; x <= hi.x; ++x) {
                const ivec3 j{x, y, z};
                if (!solid(j))
                    continue;
                const vec3 jl = vec3(j) * cf;
                const vec3 jh = jl + vec3{cf, cf, cf};
                const vec3 q = tv::min(tv::max(p, jl), jh);
                const vec3 dv = p - q;
                const float d = length(dv);
                if (!(d < reach && d > 0.0f))
                    continue;
                const float sep = d - r;
                if (!any || sep < best) {
                    any = true;
                    best = sep;
                    out.normal = dv / d;
                    out.separation = sep;
                    out.point = q;
                }
            }
    return any;
}

// Cell-solidity predicate of a body's collision shape (its own local cells).
// Samples of `from` (in from's space, mapped through the world) against the cells of `to`;
// results in world space. negate flips the normal (for the reverse direction).
uint32_t samplesAgainstBody(const RigidBody& from, const RigidBody& to, float margin,
                            bool negate, uint32_t featureBit, std::vector<Contact>& out) {
    const voxel::Mat3x4 fromToWorld = voxel::objectToWorld(from.transform());
    const voxel::Mat3x4 toToWorld = voxel::objectToWorld(to.transform());
    const voxel::Mat3x4 worldToTo = voxel::worldToObject(to.transform());
    const CollisionShape& cells = to.collision;
    const vec3 com = to.massProps.centreOfMass;
    const auto solid = [&cells](ivec3 j) { return cells.solidCell(j); };

    uint32_t n = 0;
    for (uint32_t s = 0; s < from.collision.samples.size(); ++s) {
        const vec3 pw = voxel::transformPoint(fromToWorld, from.collision.samples[s]);
        const vec3 pt = voxel::transformPoint(worldToTo, pw);
        const vec3 dir = pt - com;
        const vec3 fallback = length(dir) > 0.0f ? normalize(dir) : vec3{0.0f, 1.0f, 0.0f};
        Contact c;
        if (!sphereRule(pt, from.collision.radius, margin, cells.cellSize, fallback, solid, c))
            continue;
        c.point = voxel::transformPoint(toToWorld, c.point);
        const vec3 nw = voxel::transformVector(toToWorld, c.normal);
        c.normal = negate ? -nw : nw;
        c.feature = s | featureBit;
        out.push_back(c);
        ++n;
    }
    return n;
}

} // namespace

WorldCells::WorldCells(const voxel::World& world) : m_world(world) {}

void WorldCells::clear() { m_cache.clear(); }

bool WorldCells::solid(ivec3 cell, uint32_t cellSize) const {
    const int64_t c = cellSize;
    const int64_t ext = m_world.extent();
    int64_t lo[3], hi[3];
    for (int a = 0; a < 3; ++a) {
        lo[a] = c * cell[a];
        hi[a] = lo[a] + c;
        if (hi[a] <= 0 || lo[a] >= ext)
            return false; // outside the world extent
    }
    // Here every cell index is >= 0 (hi > 0 with lo = c * index).
    const bool cacheable = cell.x < 65536 && cell.y < 65536 && cell.z < 65536;
    uint64_t key = 0;
    if (cacheable) {
        const uint64_t log2c = uint64_t(std::countr_zero(cellSize));
        key = uint64_t(cell.x) | (uint64_t(cell.y) << 16) | (uint64_t(cell.z) << 32) |
              (log2c << 48);
        const auto it = m_cache.find(key);
        if (it != m_cache.end())
            return it->second;
    }

    bool result = false;
    if (cellSize >= 4) {
        // A whole number of bricks (c and the cell origin are multiples of 4).
        for (int64_t bz = lo[2]; bz < std::min(hi[2], ext) && !result; bz += 4)
            for (int64_t by = lo[1]; by < std::min(hi[1], ext) && !result; by += 4)
                for (int64_t bx = lo[0]; bx < std::min(hi[0], ext) && !result; bx += 4)
                    result = m_world.readBrick(ivec3{int32_t(bx), int32_t(by), int32_t(bz)}) != 0;
    } else {
        // Inside one brick: test the cell's bits.
        const int64_t bx = lo[0] & ~int64_t(3), by = lo[1] & ~int64_t(3),
                      bz = lo[2] & ~int64_t(3);
        uint64_t mask = 0;
        for (int64_t z = lo[2] - bz; z < lo[2] - bz + c; ++z)
            for (int64_t y = lo[1] - by; y < lo[1] - by + c; ++y)
                for (int64_t x = lo[0] - bx; x < lo[0] - bx + c; ++x)
                    mask |= uint64_t(1) << (x + 4 * y + 16 * z);
        result = (m_world.readBrick(ivec3{int32_t(bx), int32_t(by), int32_t(bz)}) & mask) != 0;
    }
    if (cacheable)
        m_cache.emplace(key, result);
    return result;
}

uint32_t collideWorld(const RigidBody& body, const WorldCells& world, float margin,
                      std::vector<Contact>& out) {
    const voxel::Mat3x4 toWorld = voxel::objectToWorld(body.transform());
    const CollisionShape& col = body.collision;
    const uint32_t cs = col.cellSize;
    const auto solid = [&world, cs](ivec3 j) { return world.solid(j, cs); };
    uint32_t n = 0;
    for (uint32_t s = 0; s < col.samples.size(); ++s) {
        const vec3 p = voxel::transformPoint(toWorld, col.samples[s]);
        Contact c;
        if (!sphereRule(p, col.radius, margin, cs, vec3{0.0f, 1.0f, 0.0f}, solid, c))
            continue;
        c.feature = s;
        out.push_back(c);
        ++n;
    }
    return n;
}

uint32_t collideBodies(const RigidBody& a, const RigidBody& b, float margin,
                       std::vector<Contact>& out) {
    uint32_t n = samplesAgainstBody(a, b, margin, false, 0u, out);
    n += samplesAgainstBody(b, a, margin, true, 1u << 31, out);
    return n;
}

uint32_t reduceContacts(std::span<Contact> contacts, uint32_t maxOut) {
    const uint32_t n = uint32_t(contacts.size());
    const uint32_t keep = std::min(n, maxOut);
    if (keep == 0)
        return 0;
    const std::vector<Contact> src(contacts.begin(), contacts.end());
    std::vector<bool> taken(n, false);
    std::vector<uint32_t> order;
    order.reserve(n);

    uint32_t first = 0;
    for (uint32_t i = 1; i < n; ++i)
        if (src[i].separation < src[first].separation)
            first = i;
    order.push_back(first);
    taken[first] = true;

    // Squared distance from each remaining contact to the nearest kept point.
    std::vector<float> minDist(n, std::numeric_limits<float>::infinity());
    const auto relax = [&](uint32_t picked) {
        for (uint32_t i = 0; i < n; ++i) {
            if (taken[i])
                continue;
            const vec3 d = src[i].point - src[picked].point;
            minDist[i] = std::min(minDist[i], dot(d, d));
        }
    };
    relax(first);

    while (order.size() < keep) {
        uint32_t pick = n;
        float bestDist = -1.0f;
        for (uint32_t i = 0; i < n; ++i) {
            if (!taken[i] && minDist[i] > bestDist) {
                bestDist = minDist[i];
                pick = i;
            }
        }
        order.push_back(pick);
        taken[pick] = true;
        relax(pick);
    }

    // Kept contacts in selection order, then the rest in original order.
    uint32_t k = 0;
    for (uint32_t idx : order)
        contacts[k++] = src[idx];
    for (uint32_t i = 0; i < n; ++i)
        if (!taken[i])
            contacts[k++] = src[i];
    return keep;
}

} // namespace tv::physics
