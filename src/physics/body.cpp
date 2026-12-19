// Rigid voxel bodies (M9, docs/PLAN.md §6.3): mass properties, rotation matrices and collision
// samples of a voxel shape. Pure C++, library tv_physics.
#include "physics/body.hpp"

#include <bit>
#include <cmath>

#include "core/log.hpp"
#include "voxel/format.hpp"
#include "voxel/object.hpp"

namespace tv::physics {
namespace {

using voxel::Node;
using voxel::TreeView;

// Calls f(origin, mask) for every level-1 node of the shape with a non-empty mask: the 4^3
// brick at `origin` (a multiple of 4) whose solid voxels are the set bits of mask.
template <typename F>
void walkBricks(TreeView v, uint32_t idx, uint32_t level, ivec3 origin, F& f) {
    const Node& n = v.nodes[idx];
    const uint64_t m = n.mask();
    // A truncated node (M12) has no stored children: the region below it reads as empty.
    if (m == 0 || voxel::isTruncated(n))
        return;
    if (level == 1) {
        f(origin, m);
        return;
    }
    const int32_t childSize = voxel::levelSize(level - 1);
    for (uint64_t r = m; r != 0; r &= r - 1) {
        const uint32_t i = static_cast<uint32_t>(std::countr_zero(r));
        walkBricks(v, n.childBase + voxel::rankBelow(m, i), level - 1,
                   origin + voxel::childCoord(i) * childSize, f);
    }
}

template <typename F>
void forEachBrick(TreeView v, F&& f) {
    if (v.nodes.empty() || v.rootLevel == 0)
        return;
    walkBricks(v, 0, v.rootLevel, ivec3{}, f);
}

// Cell index of a non-negative voxel coordinate.
ivec3 cellOf(ivec3 p, uint32_t c) {
    const int32_t s = static_cast<int32_t>(c);
    return {p.x / s, p.y / s, p.z / s};
}

// Dense bitset of the solid cells of one cell size, over the tight cell bounds [lo, hi).
struct CellGrid {
    ivec3 lo{}, hi{};
    ivec3 dims{};
    std::vector<uint64_t> bits;

    uint64_t index(ivec3 c) const {
        return (uint64_t(c.z - lo.z) * uint64_t(dims.y) + uint64_t(c.y - lo.y)) * uint64_t(dims.x) +
               uint64_t(c.x - lo.x);
    }
    bool inside(ivec3 c) const {
        return c.x >= lo.x && c.y >= lo.y && c.z >= lo.z && c.x < hi.x && c.y < hi.y && c.z < hi.z;
    }
    bool solid(ivec3 c) const {
        if (!inside(c))
            return false;
        const uint64_t i = index(c);
        return ((bits[i >> 6] >> (i & 63)) & 1u) != 0;
    }
    void set(ivec3 c) {
        const uint64_t i = index(c);
        bits[i >> 6] |= uint64_t(1) << (i & 63);
    }
};

// Dense grid size cap: a cell size whose bounding-box cell count exceeds this is skipped
// (kMaxCellSize is always built).
constexpr uint64_t kMaxGridCells = uint64_t(1) << 24;

// Number of cells of size c over the tight bounds [bLo, bHi) (0 for an empty box).
uint64_t gridCellCount(ivec3 bLo, ivec3 bHi, uint32_t c) {
    if (!(bLo.x < bHi.x && bLo.y < bHi.y && bLo.z < bHi.z))
        return 0;
    const ivec3 lo = cellOf(bLo, c);
    const ivec3 hi = cellOf(bHi - ivec3{1, 1, 1}, c) + ivec3{1, 1, 1};
    return uint64_t(hi.x - lo.x) * uint64_t(hi.y - lo.y) * uint64_t(hi.z - lo.z);
}

CellGrid buildGrid(TreeView shape, ivec3 bLo, ivec3 bHi, uint32_t c) {
    CellGrid g;
    if (bLo.x < bHi.x && bLo.y < bHi.y && bLo.z < bHi.z) {
        g.lo = cellOf(bLo, c);
        g.hi = cellOf(bHi - ivec3{1, 1, 1}, c) + ivec3{1, 1, 1};
    }
    g.dims = g.hi - g.lo;
    const uint64_t total = uint64_t(g.dims.x) * uint64_t(g.dims.y) * uint64_t(g.dims.z);
    g.bits.assign((total + 63) / 64, 0);
    if (total == 0)
        return g;
    if (c >= 4) {
        // A 4^3 brick lies inside one cell when the cell size is a multiple of 4.
        forEachBrick(shape, [&](ivec3 o, uint64_t) { g.set(cellOf(o, c)); });
    } else {
        forEachBrick(shape, [&](ivec3 o, uint64_t m) {
            for (uint64_t r = m; r != 0; r &= r - 1) {
                const uint32_t i = static_cast<uint32_t>(std::countr_zero(r));
                g.set(cellOf(o + voxel::childCoord(i), c));
            }
        });
    }
    return g;
}

bool isSurfaceCell(const CellGrid& g, ivec3 cell) {
    if (!g.solid(cell))
        return false;
    const ivec3 offs[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (const ivec3& o : offs)
        if (!g.solid(cell + o))
            return true;
    return false;
}

// Number of surface cells; if `samples` is non-null, appends their centres in z, y, x order.
uint32_t collectSurface(const CellGrid& g, uint32_t c, std::vector<vec3>* samples) {
    uint32_t count = 0;
    for (int32_t z = g.lo.z; z < g.hi.z; ++z)
        for (int32_t y = g.lo.y; y < g.hi.y; ++y)
            for (int32_t x = g.lo.x; x < g.hi.x; ++x) {
                if (!isSurfaceCell(g, ivec3{x, y, z}))
                    continue;
                ++count;
                if (samples != nullptr) {
                    const float cf = float(c);
                    samples->push_back(vec3{cf * (float(x) + 0.5f), cf * (float(y) + 0.5f),
                                            cf * (float(z) + 0.5f)});
                }
            }
    return count;
}

} // namespace

mat3 transpose(const mat3& a) {
    mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = a.m[j][i];
    return r;
}

mat3 operator*(const mat3& a, const mat3& b) {
    mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            float s = 0.0f;
            for (int k = 0; k < 3; ++k)
                s += a.m[i][k] * b.m[k][j];
            r.m[i][j] = s;
        }
    return r;
}

vec3 operator*(const mat3& a, vec3 v) {
    return vec3{a.m[0][0] * v.x + a.m[0][1] * v.y + a.m[0][2] * v.z,
                a.m[1][0] * v.x + a.m[1][1] * v.y + a.m[1][2] * v.z,
                a.m[2][0] * v.x + a.m[2][1] * v.y + a.m[2][2] * v.z};
}

mat3 inverse(const mat3& a) {
    const double m00 = a.m[0][0], m01 = a.m[0][1], m02 = a.m[0][2];
    const double m10 = a.m[1][0], m11 = a.m[1][1], m12 = a.m[1][2];
    const double m20 = a.m[2][0], m21 = a.m[2][1], m22 = a.m[2][2];
    const double c00 = m11 * m22 - m12 * m21;
    const double c01 = m12 * m20 - m10 * m22;
    const double c02 = m10 * m21 - m11 * m20;
    const double det = m00 * c00 + m01 * c01 + m02 * c02;
    mat3 r{};
    for (auto& row : r.m)
        for (float& e : row)
            e = 0.0f;
    if (det == 0.0)
        return r;
    const double inv[3][3] = {
        {c00 / det, (m02 * m21 - m01 * m22) / det, (m01 * m12 - m02 * m11) / det},
        {c01 / det, (m00 * m22 - m02 * m20) / det, (m02 * m10 - m00 * m12) / det},
        {c02 / det, (m01 * m20 - m00 * m21) / det, (m00 * m11 - m01 * m10) / det},
    };
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = static_cast<float>(inv[i][j]);
    return r;
}

mat3 rotationMatrix(voxel::quat q) {
    // The same double expressions as voxel::objectToWorld (object.cpp), rounded once to float.
    const double x0 = q.x, y0 = q.y, z0 = q.z, w0 = q.w;
    const double n = std::sqrt(x0 * x0 + y0 * y0 + z0 * z0 + w0 * w0);
    mat3 r;
    if (!(n > 0.0))
        return r; // identity
    const double x = x0 / n, y = y0 / n, z = z0 / n, w = w0 / n;
    const double d[3][3] = {
        {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)},
        {2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)},
        {2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)},
    };
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r.m[i][j] = static_cast<float>(d[i][j]);
    return r;
}

MassProperties computeMassProperties(TreeView shape, float density) {
    MassProperties out;
    out.inertia = mat3{};
    for (auto& row : out.inertia.m)
        for (float& e : row)
            e = 0.0f;

    // Pass 1: voxel count and centre of mass (mean of voxel centres).
    double n = 0.0;
    double s[3] = {0.0, 0.0, 0.0};
    forEachBrick(shape, [&](ivec3 o, uint64_t m) {
        for (uint64_t r = m; r != 0; r &= r - 1) {
            const ivec3 p = o + voxel::childCoord(static_cast<uint32_t>(std::countr_zero(r)));
            n += 1.0;
            s[0] += p.x + 0.5;
            s[1] += p.y + 0.5;
            s[2] += p.z + 0.5;
        }
    });
    out.voxels = static_cast<uint64_t>(n);
    if (n == 0.0)
        return out;
    const double com[3] = {s[0] / n, s[1] / n, s[2] / n};
    out.centreOfMass = vec3{float(com[0]), float(com[1]), float(com[2])};

    // Pass 2: inertia about the centre of mass. Each voxel: (rho / 6) I3 + rho (|d|^2 I3 - d d^T).
    const double rho = density;
    double I[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    forEachBrick(shape, [&](ivec3 o, uint64_t m) {
        for (uint64_t r = m; r != 0; r &= r - 1) {
            const ivec3 p = o + voxel::childCoord(static_cast<uint32_t>(std::countr_zero(r)));
            const double d[3] = {p.x + 0.5 - com[0], p.y + 0.5 - com[1], p.z + 0.5 - com[2]};
            const double dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    I[i][j] += rho * ((i == j ? (1.0 / 6.0 + dd) : 0.0) - d[i] * d[j]);
        }
    });
    out.mass = rho * n;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            out.inertia.m[i][j] = static_cast<float>(I[i][j]);
    return out;
}

bool CollisionShape::solidCell(ivec3 cell) const {
    if (cell.x < cellLo.x || cell.y < cellLo.y || cell.z < cellLo.z || cell.x >= cellHi.x ||
        cell.y >= cellHi.y || cell.z >= cellHi.z)
        return false;
    const uint64_t dx = uint64_t(cellHi.x - cellLo.x), dy = uint64_t(cellHi.y - cellLo.y);
    const uint64_t i = (uint64_t(cell.z - cellLo.z) * dy + uint64_t(cell.y - cellLo.y)) * dx +
                       uint64_t(cell.x - cellLo.x);
    return ((occupancy[i >> 6] >> (i & 63)) & 1u) != 0;
}

CollisionShape buildCollisionShape(TreeView shape, uint32_t minCell) {
    TV_ASSERT(minCell >= 1 && minCell <= kMaxCellSize, "buildCollisionShape: minCell %u", minCell);
    ivec3 bLo{}, bHi{};
    voxel::shapeBounds(shape, bLo, bHi);

    // Smallest power of two >= minCell with at most kMaxSamples surface cells; kMaxCellSize
    // if none qualifies.
    // A size whose grid would hold more than kMaxGridCells cells is skipped (no allocation).
    uint32_t c = std::bit_ceil(minCell);
    CellGrid grid;
    for (;;) {
        if (c >= kMaxCellSize || gridCellCount(bLo, bHi, c) <= kMaxGridCells) {
            grid = buildGrid(shape, bLo, bHi, c);
            if (c >= kMaxCellSize || collectSurface(grid, c, nullptr) <= kMaxSamples)
                break;
        }
        c *= 2;
    }

    CollisionShape out;
    out.cellSize = c;
    out.radius = float(c) * 0.5f;
    collectSurface(grid, c, &out.samples);
    out.cellLo = grid.lo;
    out.cellHi = grid.hi;
    out.occupancy = std::move(grid.bits);
    return out;
}

mat3 RigidBody::invInertiaWorld() const {
    const mat3 r = rotationMatrix(orientation);
    return r * invInertiaLocal * transpose(r);
}

} // namespace tv::physics
