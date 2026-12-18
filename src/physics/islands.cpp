// Destruction (M9, docs/PLAN.md §6.3): detached voxel islands of the world (islands.hpp).
#include "physics/islands.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <queue>
#include <unordered_map>
#include <utility>

#include "core/log.hpp"
#include "voxel/format.hpp"
#include "voxel/object.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"

namespace tv::physics {
namespace {

using voxel::VoxelAttr;

// Brick bit i = x + 4y + 16z. Masks of the voxels on each brick face.
constexpr uint64_t kXLo = 0x1111111111111111ull; // x == 0
constexpr uint64_t kXHi = 0x8888888888888888ull; // x == 3
constexpr uint64_t kYLo = 0x000F000F000F000Full; // y == 0
constexpr uint64_t kYHi = 0xF000F000F000F000ull; // y == 3
constexpr uint64_t kZLo = 0x000000000000FFFFull; // z == 0
constexpr uint64_t kZHi = 0xFFFF000000000000ull; // z == 3

// One step of 6-connected growth inside a brick: the voxels adjacent to m (not masked).
uint64_t adjacentWithin(uint64_t m) {
    return ((m & ~kXHi) << 1) | ((m & ~kXLo) >> 1) | ((m & ~kYHi) << 4) | ((m & ~kYLo) >> 4) |
           ((m & ~kZHi) << 16) | ((m & ~kZLo) >> 16);
}

// Voxels of m on the face in direction d (0 +x, 1 -x, 2 +y, 3 -y, 4 +z, 5 -z), moved to the
// bit positions of the neighbouring brick across that face.
uint64_t faceAcross(uint64_t m, int d) {
    switch (d) {
    case 0: return (m & kXHi) >> 3;
    case 1: return (m & kXLo) << 3;
    case 2: return (m & kYHi) >> 12;
    case 3: return (m & kYLo) << 12;
    case 4: return (m & kZHi) >> 48;
    default: return (m & kZLo) << 48;
    }
}

constexpr ivec3 kDirOffset[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};

uint64_t brickKey(ivec3 o) {
    return (uint64_t(uint32_t(o.x)) << 42) | (uint64_t(uint32_t(o.y)) << 21) | uint64_t(uint32_t(o.z));
}

// Lexicographic (z, y, x) key of a seed voxel: the order islands are returned in.
using SeedKey = std::array<int32_t, 3>;

struct Brick {
    ivec3 origin{};
    uint64_t solid = 0;   // world state at the start of the call (edits are applied at the end)
    uint64_t visited = 0; // voxels reached by any fill so far
    uint64_t own = 0;     // voxels reached by the current fill (valid when ownFill == current)
    uint32_t ownFill = 0;
    uint64_t pending = 0; // voxels queued for the current fill (valid when pendFill == current)
    uint32_t pendFill = 0;
};

struct Piece {
    ivec3 origin{};
    uint64_t mask = 0;
};

struct Found {
    SeedKey key{};
    Island island;
};

class Detacher {
public:
    Detacher(voxel::World& world, const DetachSettings& settings, DetachStats& stats)
        : m_world(world), m_settings(settings), m_stats(stats), m_extent(world.extent()) {}

    std::vector<Island> run(ivec3 lo, ivec3 hi);

private:
    voxel::World& m_world;
    const DetachSettings& m_settings;
    DetachStats& m_stats;
    int32_t m_extent;
    std::unordered_map<uint64_t, Brick> m_bricks;
    uint32_t m_fillId = 0;
    std::vector<Piece> m_erase; // island bricks to remove from the world after classification

    bool inWorld(ivec3 o) const {
        return o.x >= 0 && o.y >= 0 && o.z >= 0 && o.x < m_extent && o.y < m_extent && o.z < m_extent;
    }

    Brick& brick(ivec3 origin) {
        const uint64_t k = brickKey(origin);
        auto it = m_bricks.find(k);
        if (it == m_bricks.end()) {
            it = m_bricks.try_emplace(k).first;
            it->second.origin = origin;
            it->second.solid = m_world.readBrick(origin);
        }
        return it->second; // references stay valid across insertions
    }

    // Voxels of the brick at `origin` that count as ground: y <= groundY, or on or outside a
    // face of the anchor box.
    uint64_t groundMask(ivec3 origin) const {
        const ivec3& alo = m_settings.anchorLo;
        const ivec3& ahi = m_settings.anchorHi;
        uint64_t m = 0;
        for (int32_t i = 0; i < 4; ++i) {
            const int32_t x = origin.x + i, y = origin.y + i, z = origin.z + i;
            if (y <= m_settings.groundY || y <= alo.y || y >= ahi.y - 1)
                m |= kYLo << (4 * i);
            if (x <= alo.x || x >= ahi.x - 1)
                m |= kXLo << i;
            if (z <= alo.z || z >= ahi.z - 1)
                m |= kZLo << (16 * i);
        }
        return m;
    }

    // Bit-parallel flood fill of the component of the seed voxel. Returns true if grounded
    // (the fill stops at the first ground, boundary, contact or size-limit hit).
    bool fill(ivec3 seedOrigin, uint64_t seedBit, uint32_t f, std::vector<ivec3>& touched,
              uint64_t& count);

    // Island extraction and the bookkeeping of a non-grounded fill; returns false if the
    // island needs a root level above kMaxObjectRootLevel (grounded).
    bool extract(const std::vector<ivec3>& touched, uint64_t count, ivec3 seedLo, ivec3 seedHi,
                 Found& out);
};

bool Detacher::fill(ivec3 seedOrigin, uint64_t seedBit, uint32_t f, std::vector<ivec3>& touched,
                    uint64_t& count) {
    struct Entry {
        int32_t y;
        uint64_t seq;
        ivec3 origin;
    };
    // Lowest brick y first, ties by insertion order.
    auto later = [](const Entry& a, const Entry& b) { return a.y != b.y ? a.y > b.y : a.seq > b.seq; };
    std::priority_queue<Entry, std::vector<Entry>, decltype(later)> pq(later);
    uint64_t seq = 0;

    auto push = [&](ivec3 o, uint64_t bits) {
        Brick& b = brick(o);
        if (b.pendFill != f) {
            b.pendFill = f;
            b.pending = 0;
        }
        b.pending |= bits;
        pq.push(Entry{o.y, seq++, o});
    };
    push(seedOrigin, seedBit);

    const uint64_t maxVoxels = m_settings.maxIslandVoxels;
    const int32_t lastOrigin = m_extent - 4;

    while (!pq.empty()) {
        const Entry e = pq.top();
        pq.pop();
        Brick& b = brick(e.origin);
        if (b.pendFill != f)
            continue;
        const uint64_t n = b.pending & b.solid & ~b.visited;
        b.pending = 0;
        if (n == 0)
            continue;

        if (b.ownFill != f) {
            b.ownFill = f;
            b.own = 0;
            touched.push_back(e.origin);
        }
        b.own |= n;
        b.visited |= n;
        count += uint64_t(std::popcount(n));
        m_stats.voxelsVisited += uint64_t(std::popcount(n));

        bool grounded = false;
        for (;;) {
            if (count > maxVoxels) {
                grounded = true;
                break;
            }
            const uint64_t reach = adjacentWithin(b.own) & b.solid;
            // A voxel of an earlier fill next to this one: the two are one component, and that
            // component already touched the ground or a boundary (islands are complete).
            if ((reach & b.visited & ~b.own) != 0) {
                grounded = true;
                break;
            }
            const uint64_t grow = reach & ~b.own;
            if (grow == 0)
                break;
            b.own |= grow;
            b.visited |= grow;
            count += uint64_t(std::popcount(grow));
            m_stats.voxelsVisited += uint64_t(std::popcount(grow));
        }
        if (!grounded) {
            if ((b.own & groundMask(e.origin)) != 0)
                grounded = true;
            if ((e.origin.x == 0 && (b.own & kXLo)) || (e.origin.x == lastOrigin && (b.own & kXHi)) ||
                (e.origin.y == 0 && (b.own & kYLo)) || (e.origin.y == lastOrigin && (b.own & kYHi)) ||
                (e.origin.z == 0 && (b.own & kZLo)) || (e.origin.z == lastOrigin && (b.own & kZHi)))
                grounded = true;
        }
        if (grounded)
            return true;

        for (int d = 0; d < 6 && !grounded; ++d) {
            const uint64_t bits = faceAcross(b.own, d);
            if (bits == 0)
                continue;
            const ivec3 no = e.origin + kDirOffset[d] * 4;
            if (!inWorld(no))
                continue; // unreachable: boundary voxels were grounded above
            Brick& nb = brick(no);
            const uint64_t cand = bits & nb.solid;
            if (cand == 0)
                continue;
            const uint64_t otherVisited = nb.visited & ~(nb.ownFill == f ? nb.own : 0);
            if ((cand & otherVisited) != 0) {
                grounded = true;
                break;
            }
            const uint64_t fresh = cand & ~nb.visited;
            if (fresh != 0)
                push(no, fresh);
        }
        if (grounded)
            return true;
    }
    return false;
}

bool Detacher::extract(const std::vector<ivec3>& touched, uint64_t count, ivec3 seedLo, ivec3 seedHi,
                       Found& out) {
    ivec3 mn{std::numeric_limits<int32_t>::max()};
    ivec3 mx{std::numeric_limits<int32_t>::min()};
    for (const ivec3& o : touched) {
        const Brick& b = m_bricks.at(brickKey(o));
        for (uint64_t r = b.own; r != 0; r &= r - 1) {
            const ivec3 p = o + voxel::childCoord(uint32_t(std::countr_zero(r)));
            mn = min(mn, p);
            mx = max(mx, p);
        }
    }
    const ivec3 span = mx - mn + ivec3{1, 1, 1};
    const int32_t largest = std::max({span.x, span.y, span.z});
    uint32_t rootLevel = 1;
    while (voxel::levelSize(rootLevel) < largest)
        ++rootLevel;
    if (rootLevel > voxel::kMaxObjectRootLevel)
        return false;

    out.island.shape = std::make_unique<voxel::VoxelTree>(rootLevel);
    out.island.origin = mn;
    out.island.voxels = count;
    bool haveKey = false;
    for (const ivec3& o : touched) {
        const Brick& b = m_bricks.at(brickKey(o));
        std::vector<VoxelAttr> attrs;
        const uint64_t solid = m_world.readBrick(o, &attrs);
        for (uint64_t r = b.own; r != 0; r &= r - 1) {
            const uint32_t i = uint32_t(std::countr_zero(r));
            const ivec3 p = o + voxel::childCoord(i);
            out.island.shape->set(p - mn, attrs[voxel::rankBelow(solid, i)]);
            if (p.x >= seedLo.x && p.y >= seedLo.y && p.z >= seedLo.z && p.x < seedHi.x &&
                p.y < seedHi.y && p.z < seedHi.z) {
                const SeedKey k{p.z, p.y, p.x};
                if (!haveKey || k < out.key) {
                    out.key = k;
                    haveKey = true;
                }
            }
        }
        m_erase.push_back(Piece{o, b.own});
    }
    return true;
}

std::vector<Island> Detacher::run(ivec3 lo, ivec3 hi) {
    // Seeds: solid voxels of the edited box grown by one, clipped to the world.
    // lo, hi are clamped to [-1, extent + 1] first so that lo - 1 and hi + 1 cannot overflow;
    // the clipped result is the same (any box edge beyond the world gives an empty or full seed box).
    const ivec3 loC = max(min(lo, ivec3{m_extent + 1, m_extent + 1, m_extent + 1}), ivec3{-1, -1, -1});
    const ivec3 hiC = max(min(hi, ivec3{m_extent, m_extent, m_extent}), ivec3{-1, -1, -1});
    const ivec3 seedLo = max(loC - ivec3{1, 1, 1}, ivec3{0});
    const ivec3 seedHi = min(hiC + ivec3{1, 1, 1}, ivec3{m_extent});
    std::vector<Found> found;
    if (seedLo.x >= seedHi.x || seedLo.y >= seedHi.y || seedLo.z >= seedHi.z)
        return {};

    std::vector<ivec3> touched;
    for (int32_t bz = seedLo.z & ~3; bz < seedHi.z; bz += 4)
        for (int32_t by = seedLo.y & ~3; by < seedHi.y; by += 4)
            for (int32_t bx = seedLo.x & ~3; bx < seedHi.x; bx += 4) {
                const ivec3 o{bx, by, bz};
                uint64_t inBox = 0;
                for (uint32_t i = 0; i < 64; ++i) {
                    const ivec3 p = o + voxel::childCoord(i);
                    if (p.x >= seedLo.x && p.y >= seedLo.y && p.z >= seedLo.z && p.x < seedHi.x &&
                        p.y < seedHi.y && p.z < seedHi.z)
                        inBox |= uint64_t(1) << i;
                }
                if ((brick(o).solid & inBox) == 0)
                    continue;
                for (uint32_t i = 0; i < 64; ++i) {
                    const uint64_t bit = uint64_t(1) << i;
                    if ((inBox & bit) == 0)
                        continue;
                    const Brick& b = brick(o);
                    if ((b.solid & bit) == 0 || (b.visited & bit) != 0)
                        continue; // not solid, or classified by an earlier fill
                    const uint32_t f = ++m_fillId;
                    touched.clear();
                    uint64_t count = 0;
                    if (fill(o, bit, f, touched, count)) {
                        ++m_stats.componentsGrounded;
                        continue;
                    }
                    Found fd;
                    if (!extract(touched, count, seedLo, seedHi, fd)) {
                        ++m_stats.componentsGrounded;
                        continue;
                    }
                    found.push_back(std::move(fd));
                }
            }

    // Erase the islands (the world was not changed during classification).
    for (const Piece& p : m_erase) {
        std::vector<VoxelAttr> attrs;
        const uint64_t m = m_world.readBrick(p.origin, &attrs);
        const uint64_t keep = m & ~p.mask;
        if (keep == m)
            continue;
        std::vector<VoxelAttr> packed;
        uint32_t j = 0;
        for (uint64_t r = m; r != 0; r &= r - 1, ++j) {
            if ((keep >> std::countr_zero(r)) & 1u)
                packed.push_back(attrs[j]);
        }
        m_world.writeBrick(p.origin, keep, packed.data());
    }

    std::sort(found.begin(), found.end(), [](const Found& a, const Found& b) { return a.key < b.key; });
    std::vector<Island> out;
    out.reserve(found.size());
    for (Found& f : found)
        out.push_back(std::move(f.island));
    return out;
}

} // namespace

std::vector<Island> detachIslands(voxel::World& world, ivec3 lo, ivec3 hi,
                                  const DetachSettings& settings, DetachStats* stats) {
    DetachStats local;
    DetachStats& st = stats != nullptr ? *stats : local;
    st = DetachStats{};
    Detacher d(world, settings, st);
    return d.run(lo, hi);
}

} // namespace tv::physics
