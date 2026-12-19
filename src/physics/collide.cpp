// M9 physics (physics/collide.hpp): voxel-native sphere contacts against cells.
#include "physics/collide.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>

#include "voxel/object.hpp"

namespace tv::physics {
namespace {

// Samples whose transformed centre has a larger coordinate than this are skipped, and cell
// indices are clamped to +-kIndexLimit before the float -> int conversion (no UB, no overflow).
constexpr float kMaxAbsPos = 1e9f;
constexpr float kIndexLimit = float(1 << 30);
// WorldCells cache entries before the cache is cleared.
constexpr std::size_t kMaxCacheEntries = std::size_t(1) << 20;

int32_t cellIndex(float v) {
    float f = std::floor(v);
    if (!(f > -kIndexLimit)) // also catches NaN
        f = -kIndexLimit;
    if (f > kIndexLimit)
        f = kIndexLimit;
    return static_cast<int32_t>(f);
}

ivec3 cellIndexOf(vec3 v) { return {cellIndex(v.x), cellIndex(v.y), cellIndex(v.z)}; }

bool finitePos(vec3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z) &&
           std::fabs(p.x) <= kMaxAbsPos && std::fabs(p.y) <= kMaxAbsPos &&
           std::fabs(p.z) <= kMaxAbsPos;
}

// The sphere-vs-cells rule (collide.hpp). solid(ivec3) answers for cells of size c; only cells
// inside the index box [boxLo, boxHi) can be solid (the caller passes the bounds of its shape,
// or the full int range for the world).
template <typename Solid>
bool sphereRule(vec3 p, float r, float m, uint32_t c, vec3 fallback, ivec3 boxLo, ivec3 boxHi,
                const Solid& solid, Contact& out) {
    if (!finitePos(p))
        return false;
    const float cf = float(c);
    const float reach = r + m;
    const vec3 u = p / cf;
    const ivec3 base = cellIndexOf(u);

    // Cells whose closed box contains p: per axis floor(p / c), and also the cell below when p
    // lies exactly on its low face (c is a power of two, so u is exact).
    int32_t idx[3][2];
    int nIdx[3];
    for (int a = 0; a < 3; ++a) {
        if (u[a] == float(base[a])) {
            idx[a][0] = base[a] - 1;
            idx[a][1] = base[a];
            nIdx[a] = 2;
        } else {
            idx[a][0] = base[a];
            nIdx[a] = 1;
        }
    }

    // Deep: every cell whose closed box contains p is solid (p inside the solid region). The
    // normal is the gradient of the empty neighbours of the lowest such cell (z, y, x order).
    bool allSolid = true;
    bool haveLowest = false;
    ivec3 lowest{};
    for (int iz = 0; iz < nIdx[2]; ++iz)
        for (int iy = 0; iy < nIdx[1]; ++iy)
            for (int ix = 0; ix < nIdx[0]; ++ix) {
                const ivec3 j{idx[0][ix], idx[1][iy], idx[2][iz]};
                if (solid(j)) {
                    if (!haveLowest) {
                        haveLowest = true;
                        lowest = j;
                    }
                } else {
                    allSolid = false;
                }
            }
    if (allSolid && haveLowest) {
        vec3 g{};
        for (int32_t dz = -1; dz <= 1; ++dz)
            for (int32_t dy = -1; dy <= 1; ++dy)
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0 && dz == 0)
                        continue;
                    const ivec3 o{dx, dy, dz};
                    if (!solid(lowest + o))
                        g = g + vec3(o);
                }
        out.normal = length(g) > 0.0f ? normalize(g) : fallback;
        out.separation = -(r + cf * 0.5f);
        out.point = p;
        return true;
    }

    // Otherwise: candidates are the solid cells j whose box is within reach of p. A cell with
    // p strictly outside it gives d > 0 and the usual normal (p - q) / d. A cell whose closed
    // box contains p (d == 0) gives separation -r and the normal of its exposed faces through
    // p: +e_a on a high face whose neighbour across it is empty, -e_a on a low face likewise.
    const vec3 reachV{reach, reach, reach};
    const ivec3 lo = tv::max(cellIndexOf((p - reachV) / cf), boxLo);
    const ivec3 hi = tv::min(cellIndexOf((p + reachV) / cf), boxHi - ivec3{1, 1, 1});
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
                vec3 normal{};
                float sep = 0.0f;
                if (d > 0.0f) {
                    if (!(d < reach))
                        continue;
                    sep = d - r;
                    normal = dv / d;
                } else {
                    // p in the closed box of j. Needs a positive reach to be a contact.
                    if (!(reach > 0.0f))
                        continue;
                    vec3 n{};
                    for (int a = 0; a < 3; ++a) {
                        if (p[a] == jh[a]) {
                            ivec3 nb = j;
                            nb[a] += 1;
                            if (!solid(nb))
                                n[a] += 1.0f;
                        } else if (p[a] == jl[a]) {
                            ivec3 nb = j;
                            nb[a] -= 1;
                            if (!solid(nb))
                                n[a] -= 1.0f;
                        }
                    }
                    if (length(n) == 0.0f)
                        continue;
                    normal = normalize(n);
                    sep = -r;
                }
                if (!any || sep < best) {
                    any = true;
                    best = sep;
                    out.normal = normal;
                    out.separation = sep;
                    out.point = q;
                }
            }
    return any;
}

// Radius around the body's centre of mass (its world position) that contains every collision
// sample centre and every cell of its collision shape (local frame).
float collisionRadius(const RigidBody& b) {
    const vec3 com = b.massProps.centreOfMass;
    float r2 = 0.0f;
    for (const vec3& s : b.collision.samples) {
        const vec3 d = s - com;
        r2 = std::max(r2, dot(d, d));
    }
    const CollisionShape& cells = b.collision;
    if (cells.cellSize != 0 && cells.cellLo.x < cells.cellHi.x &&
        cells.cellLo.y < cells.cellHi.y && cells.cellLo.z < cells.cellHi.z) {
        const float cf = float(cells.cellSize);
        const vec3 lo = vec3(cells.cellLo) * cf;
        const vec3 hi = vec3(cells.cellHi) * cf;
        // The farthest corner of the cell box, axis by axis.
        const vec3 far{std::max(std::fabs(lo.x - com.x), std::fabs(hi.x - com.x)),
                       std::max(std::fabs(lo.y - com.y), std::fabs(hi.y - com.y)),
                       std::max(std::fabs(lo.z - com.z), std::fabs(hi.z - com.z))};
        r2 = std::max(r2, dot(far, far));
    }
    return std::sqrt(r2);
}

// Samples of `from` (in from's space, mapped through the world) against the cells of `to`;
// results in world space. negate flips the normal (for the reverse direction).
uint32_t samplesAgainstBody(const RigidBody& from, const RigidBody& to, float margin,
                            bool negate, uint32_t featureBit, std::vector<Contact>& out) {
    const CollisionShape& cells = to.collision;
    if (cells.cellSize == 0 || from.collision.samples.empty() ||
        !(cells.cellLo.x < cells.cellHi.x && cells.cellLo.y < cells.cellHi.y &&
          cells.cellLo.z < cells.cellHi.z))
        return 0;
    const voxel::Mat3x4 fromToWorld = voxel::objectToWorld(from.transform());
    const voxel::Mat3x4 toToWorld = voxel::objectToWorld(to.transform());
    const voxel::Mat3x4 worldToTo = voxel::worldToObject(to.transform());
    const vec3 com = to.massProps.centreOfMass;
    const auto solid = [&cells](ivec3 j) { return cells.solidCell(j); };

    // The target's cell bounding box in its local frame, and the sample reach.
    const float cf = float(cells.cellSize);
    const vec3 boxLo = vec3(cells.cellLo) * cf;
    const vec3 boxHi = vec3(cells.cellHi) * cf;
    const float reach = from.collision.radius + margin;

    uint32_t n = 0;
    for (uint32_t s = 0; s < from.collision.samples.size(); ++s) {
        const vec3 pw = voxel::transformPoint(fromToWorld, from.collision.samples[s]);
        const vec3 pt = voxel::transformPoint(worldToTo, pw);
        // Early reject: the sample's reach must touch the target's cell box.
        if (!(pt.x >= boxLo.x - reach && pt.x <= boxHi.x + reach && pt.y >= boxLo.y - reach &&
              pt.y <= boxHi.y + reach && pt.z >= boxLo.z - reach && pt.z <= boxHi.z + reach))
            continue;
        const vec3 dir = pt - com;
        const vec3 fallback = length(dir) > 0.0f ? normalize(dir) : vec3{0.0f, 1.0f, 0.0f};
        Contact c;
        if (!sphereRule(pt, from.collision.radius, margin, cells.cellSize, fallback, cells.cellLo,
                        cells.cellHi, solid, c))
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
    if (cacheable) {
        if (m_cache.size() >= kMaxCacheEntries)
            m_cache.clear();
        m_cache.emplace(key, result);
    }
    return result;
}

uint32_t collideWorld(const RigidBody& body, const WorldCells& world, float margin,
                      std::vector<Contact>& out) {
    const voxel::Mat3x4 toWorld = voxel::objectToWorld(body.transform());
    const CollisionShape& col = body.collision;
    const uint32_t cs = col.cellSize;
    if (cs == 0)
        return 0;
    const auto solid = [&world, cs](ivec3 j) { return world.solid(j, cs); };
    const ivec3 noLo{std::numeric_limits<int32_t>::min(), std::numeric_limits<int32_t>::min(),
                     std::numeric_limits<int32_t>::min()};
    const ivec3 noHi{std::numeric_limits<int32_t>::max(), std::numeric_limits<int32_t>::max(),
                     std::numeric_limits<int32_t>::max()};
    uint32_t n = 0;
    for (uint32_t s = 0; s < col.samples.size(); ++s) {
        const vec3 p = voxel::transformPoint(toWorld, col.samples[s]);
        Contact c;
        if (!sphereRule(p, col.radius, margin, cs, vec3{0.0f, 1.0f, 0.0f}, noLo, noHi, solid, c))
            continue;
        c.feature = s;
        out.push_back(c);
        ++n;
    }
    return n;
}

uint32_t collideBodies(const RigidBody& a, const RigidBody& b, float margin,
                       std::vector<Contact>& out) {
    // Early out: every contact pair satisfies |a.position - b.position| <
    // R_a + R_b + max(r_a, r_b) + margin (see collisionRadius), so farther bodies cannot touch.
    const float limit = collisionRadius(a) + collisionRadius(b) +
                        std::max(a.collision.radius, b.collision.radius) + margin + 1e-3f;
    if (length(a.position - b.position) > limit)
        return 0;
    uint32_t n = samplesAgainstBody(a, b, margin, false, 0u, out);
    n += samplesAgainstBody(b, a, margin, true, 1u << 31, out);
    return n;
}

uint32_t reduceContacts(std::span<Contact> contacts, uint32_t maxOut) {
    const uint32_t n = uint32_t(contacts.size());
    const uint32_t keep = std::min(n, maxOut);
    if (keep == 0)
        return 0;
    // The contacts are only read until the final permutation, so no copy is needed.
    std::vector<bool> taken(n, false);
    std::vector<uint32_t> order;
    order.reserve(n);

    uint32_t first = 0;
    for (uint32_t i = 1; i < n; ++i)
        if (contacts[i].separation < contacts[first].separation)
            first = i;
    order.push_back(first);
    taken[first] = true;

    // Squared distance from each remaining contact to the nearest kept point.
    std::vector<float> minDist(n, std::numeric_limits<float>::infinity());
    const auto relax = [&](uint32_t picked) {
        for (uint32_t i = 0; i < n; ++i) {
            if (taken[i])
                continue;
            const vec3 d = contacts[i].point - contacts[picked].point;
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
    // The rest in original order, then apply the permutation new[k] = old[order[k]] in place
    // by following its cycles (taken is reused as the "written" flags).
    for (uint32_t i = 0; i < n; ++i)
        if (!taken[i])
            order.push_back(i);
    std::fill(taken.begin(), taken.end(), false);
    for (uint32_t start = 0; start < n; ++start) {
        if (taken[start])
            continue;
        const Contact carry = contacts[start];
        uint32_t j = start;
        for (;;) {
            taken[j] = true;
            const uint32_t from = order[j];
            if (from == start) {
                contacts[j] = carry;
                break;
            }
            contacts[j] = contacts[from];
            j = from;
        }
    }
    return keep;
}

} // namespace tv::physics
