#include "voxel/water_surface.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

namespace tv::voxel {

// ---------------------------------------------------------------------------------------------
// Float operation list of raycastWater and tvTraceWater (shaders/common/water_traverse.glsl
// mirrors it line for line; every float there is `precise`, here -ffp-contract=off). c is the
// cell size float(1 << cellLog2), a power of two, so every division by c is exact. "float(n)"
// of an int is exact below 2^24 (voxel coordinates are far below that).
//
//  Guards: width, depth > 0 and cells.size() >= width * depth (else miss); every component of
//          origin and dir has |x| <= FLT_MAX (false for NaN and +-inf; else miss).
//  Setup:  d[a] = |dir[a]| < 1e-30 ? 0 : dir[a];   inv[a] = d[a] != 0 ? 1 / d[a] : 0;  o = origin.
//  Slab:   bmin = (float(ox), float(minY), float(oz)),
//          bmax = (float(ox + W*c), float(maxY), float(oz + D*c)) (integer sums, then float).
//          tEntry = 0; tExit = tMax; entryAxis = -1.
//          for a in x, y, z:
//            d[a] == 0: miss iff o[a] < bmin[a] || o[a] > bmax[a];
//            else  t0 = (bmin[a] - o[a]) * inv[a];  t1 = (bmax[a] - o[a]) * inv[a];
//                  if t0 > t1 swap(t0, t1);
//                  if t0 > tEntry { tEntry = t0; entryAxis = a; }
//                  tExit = t1 < tExit ? t1 : tExit;
//          miss iff !(tEntry <= tExit).
//  Entry cell, per horizontal axis a (x: ox, z: oz; p = o + d * tEntry, componentwise):
//          u = (p[a] - float(oa)) / c;  i = d[a] < 0 ? ceil(u) - 1 : floor(u);
//          clamp i to [0, n - 1].
//  Walk (ix, iz = entry cell; t0 = tEntry; enter = entryAxis x/z -> 0/1, else -1 (none);
//        hasPrev = false):
//    for at most W + D + 2 cells:
//      steps += 1; cell = cells[ix + W * iz]; wet = top > bottom (relative); bot = float(baseY
//      + bottom), top = float(baseY + top) (absolute); y0 = o.y + d.y * t0.
//      exit of this cell: for x (if d.x != 0): bx = ox + (ix + (sx > 0 ? 1 : 0)) * c,
//          tX = (float(bx) - o.x) * inv.x; likewise tZ. stepX = d.x != 0 && (d.z == 0 || tX <= tZ).
//          No x and no z step: last, t1 = tExit. Else tNext = stepX ? tX : tZ;
//          tNext > tExit: last, t1 = tExit; otherwise t1 = tNext.
//      side: if wet && enter >= 0: if bot <= y0 <= top and not
//          (hasPrev && prev wet && prevBot <= y0 < prevTop) -> hit (normal = -sign along enter,
//          point p = o + d * t0, the voxel: x or z = first (sign > 0) / last voxel of the cell
//          on the entered axis, the other horizontal coordinate floor(p) clamped to the cell,
//          y = floor(y0) clamped to [bot, top - 1]).
//      top:  if wet && d.y < 0: tTop = (top - o.y) / d.y; if (y0 >= top or the first cell
//          entered through the slab top plane) and tTop < t0: tTop = t0; if t0 <= tTop <= t1
//          -> hit (point p = o + d * tTop; x, z = floor clamped to the cell; y = top - 1;
//          normal +y).
//      if last: stop. Else step: prev = cell; if stepX { ix += sx; enter = 0; sign = sx; t0 = tX }
//          else { iz += sz; enter = 1; sign = sz; t0 = tZ }; leave the grid: stop.
// The hit: t (t0 or tTop), voxel and normal as above, attr = {material, 0}, steps = cells.
// Side hits need the entered axis to be x or z (a ray that starts inside, or enters through
// the bottom/top of the slab, has enter = -1 for its first cell).
// ---------------------------------------------------------------------------------------------

namespace {

constexpr float kTinyDir = 1.0e-30f;
// Largest finite float: |x| <= kFiniteMax is false for NaN and for +-inf.
constexpr float kFiniteMax = std::numeric_limits<float>::max();

bool wetCell(uint32_t c) { return (c >> 16) > (c & 0xFFFFu); }

struct Summary {
    bool any = false;
    int32_t minY = 0;
    int32_t maxY = 0;
};

// One pass over the cells: whether any cell holds water and the absolute slab bounds of the
// wet ones (the same values WaterSurface::empty/minY/maxY give).
Summary summarize(const WaterSurface& w) {
    Summary s;
    if (w.width == 0 || w.depth == 0)
        return s;
    const size_t n = std::min<size_t>(w.cells.size(), static_cast<size_t>(w.width) * w.depth);
    uint32_t lo = 0;
    uint32_t hi = 0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t c = w.cells[i];
        if (!wetCell(c))
            continue;
        const uint32_t b = c & 0xFFFFu;
        const uint32_t t = c >> 16;
        if (!s.any) {
            lo = b;
            hi = t;
            s.any = true;
        } else {
            lo = std::min(lo, b);
            hi = std::max(hi, t);
        }
    }
    if (s.any) {
        s.minY = w.baseY + static_cast<int32_t>(lo);
        s.maxY = w.baseY + static_cast<int32_t>(hi);
    } else {
        s.minY = w.baseY;
        s.maxY = w.baseY;
    }
    return s;
}

// Entry index along one horizontal axis (see the list above): p = the entry coordinate.
int32_t entryIndex(float p, int32_t origin, float d, float cell, int32_t n) {
    const float u = (p - static_cast<float>(origin)) / cell;
    float f = d < 0.0f ? std::ceil(u) - 1.0f : std::floor(u);
    const float hiF = static_cast<float>(n - 1);
    f = f < 0.0f ? 0.0f : f;
    f = f > hiF ? hiF : f;
    return static_cast<int32_t>(f);
}

// Clamp a float coordinate's floor into [lo, hi] (ints), as the GLSL voxel coordinate does.
int32_t clampFloor(float p, int32_t lo, int32_t hi) {
    float f = std::floor(p);
    const float loF = static_cast<float>(lo);
    const float hiF = static_cast<float>(hi);
    f = f < loF ? loF : f;
    f = f > hiF ? hiF : f;
    return static_cast<int32_t>(f);
}

// The cached summary when valid (O(1)), else one scan.
Summary summaryOf(const WaterSurface& w) {
    if (w.summaryValid)
        return Summary{!w.summaryEmpty, w.summaryMinY, w.summaryMaxY};
    return summarize(w);
}

} // namespace

void WaterSurface::updateSummary() {
    const Summary s = summarize(*this);
    summaryEmpty = !s.any;
    summaryMinY = s.minY;
    summaryMaxY = s.maxY;
    summaryValid = true;
}

bool WaterSurface::empty() const {
    return !summaryOf(*this).any;
}

int32_t WaterSurface::minY() const {
    return summaryOf(*this).minY;
}

int32_t WaterSurface::maxY() const {
    return summaryOf(*this).maxY;
}

bool WaterSurface::cellAt(float x, float z, uint32_t& i, uint32_t& k) const {
    if (width == 0 || depth == 0)
        return false;
    const float c = static_cast<float>(1u << cellLog2);
    const float fx = std::floor((x - static_cast<float>(originX)) / c);
    const float fz = std::floor((z - static_cast<float>(originZ)) / c);
    if (!(fx >= 0.0f && fx < static_cast<float>(width)))
        return false;
    if (!(fz >= 0.0f && fz < static_cast<float>(depth)))
        return false;
    i = static_cast<uint32_t>(fx);
    k = static_cast<uint32_t>(fz);
    return true;
}

bool WaterSurface::levelAt(float x, float z, float& level) const {
    uint32_t i = 0;
    uint32_t k = 0;
    if (!cellAt(x, z, i, k))
        return false;
    const uint32_t c = cells[i + width * k];
    if (!wetCell(c))
        return false;
    level = static_cast<float>(baseY + static_cast<int32_t>(c >> 16));
    return true;
}

RayHit raycastWater(const WaterSurface& water, const Ray& ray, float tMax) {
    RayHit miss;
    if (water.width == 0 || water.depth == 0)
        return miss;
    // Short cells vector: miss (no read past its end). Non-finite ray: miss (NaN fails every
    // comparison below, inf would give NaN slab times; both are rejected up front).
    if (water.cells.size() < static_cast<size_t>(water.width) * water.depth)
        return miss;
    if (!(std::fabs(ray.origin.x) <= kFiniteMax && std::fabs(ray.origin.y) <= kFiniteMax &&
          std::fabs(ray.origin.z) <= kFiniteMax && std::fabs(ray.direction.x) <= kFiniteMax &&
          std::fabs(ray.direction.y) <= kFiniteMax && std::fabs(ray.direction.z) <= kFiniteMax))
        return miss;
    const Summary sum = summaryOf(water);
    if (!sum.any)
        return miss;

    const uint32_t W = water.width;
    const uint32_t D = water.depth;
    const float cell = static_cast<float>(1u << water.cellLog2);
    const int32_t ox = water.originX;
    const int32_t oz = water.originZ;
    const int32_t spanX = static_cast<int32_t>(W << water.cellLog2);
    const int32_t spanZ = static_cast<int32_t>(D << water.cellLog2);

    // Setup.
    const float o[3] = {ray.origin.x, ray.origin.y, ray.origin.z};
    float d[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
    float inv[3];
    for (int a = 0; a < 3; ++a) {
        if (std::fabs(d[a]) < kTinyDir)
            d[a] = 0.0f;
        inv[a] = d[a] != 0.0f ? 1.0f / d[a] : 0.0f;
    }

    // Slab.
    const float bmin[3] = {static_cast<float>(ox), static_cast<float>(sum.minY),
                           static_cast<float>(oz)};
    const float bmax[3] = {static_cast<float>(ox + spanX), static_cast<float>(sum.maxY),
                           static_cast<float>(oz + spanZ)};
    float tEntry = 0.0f;
    float tExit = tMax;
    int entryAxis = -1;
    for (int a = 0; a < 3; ++a) {
        if (d[a] == 0.0f) {
            if (o[a] < bmin[a] || o[a] > bmax[a])
                return miss;
            continue;
        }
        float t0 = (bmin[a] - o[a]) * inv[a];
        float t1 = (bmax[a] - o[a]) * inv[a];
        if (t0 > t1)
            std::swap(t0, t1);
        if (t0 > tEntry) {
            tEntry = t0;
            entryAxis = a;
        }
        tExit = t1 < tExit ? t1 : tExit;
    }
    if (!(tEntry <= tExit))
        return miss;

    // Entry cell.
    const float px = o[0] + d[0] * tEntry;
    const float pz = o[2] + d[2] * tEntry;
    int32_t ix = entryIndex(px, ox, d[0], cell, static_cast<int32_t>(W));
    int32_t iz = entryIndex(pz, oz, d[2], cell, static_cast<int32_t>(D));

    const bool hasX = d[0] != 0.0f;
    const bool hasZ = d[2] != 0.0f;
    const int32_t sx = d[0] > 0.0f ? 1 : -1;
    const int32_t sz = d[2] > 0.0f ? 1 : -1;
    float t0 = tEntry;
    int enter = entryAxis == 0 ? 0 : (entryAxis == 2 ? 1 : -1); // 0 = x face, 1 = z face
    int32_t enterSign = enter == 0 ? sx : sz;
    bool hasPrev = false;
    int32_t prevI = 0;
    int32_t prevK = 0;

    const uint32_t maxCells = W + D + 2u;
    uint32_t steps = 0;
    for (uint32_t it = 0; it < maxCells; ++it) {
        ++steps;
        const uint32_t cellValue = water.cells[static_cast<size_t>(ix) + static_cast<size_t>(W) * iz];
        const bool wet = wetCell(cellValue);
        const float bot = static_cast<float>(water.baseY + static_cast<int32_t>(cellValue & 0xFFFFu));
        const float top = static_cast<float>(water.baseY + static_cast<int32_t>(cellValue >> 16));
        const int32_t cellMinX = ox + ix * static_cast<int32_t>(1u << water.cellLog2);
        const int32_t cellMinZ = oz + iz * static_cast<int32_t>(1u << water.cellLog2);
        const int32_t cellMaxX = cellMinX + static_cast<int32_t>(1u << water.cellLog2) - 1;
        const int32_t cellMaxZ = cellMinZ + static_cast<int32_t>(1u << water.cellLog2) - 1;

        // Exit of this cell.
        bool stepX = false;
        bool last = false;
        float t1 = tExit;
        float tX = 0.0f;
        float tZ = 0.0f;
        if (hasX) {
            const int32_t bx = ox + (ix + (sx > 0 ? 1 : 0)) * static_cast<int32_t>(1u << water.cellLog2);
            tX = (static_cast<float>(bx) - o[0]) * inv[0];
        }
        if (hasZ) {
            const int32_t bz = oz + (iz + (sz > 0 ? 1 : 0)) * static_cast<int32_t>(1u << water.cellLog2);
            tZ = (static_cast<float>(bz) - o[2]) * inv[2];
        }
        if (!hasX && !hasZ) {
            last = true;
            t1 = tExit;
        } else {
            stepX = hasX && (!hasZ || tX <= tZ);
            const float tNext = stepX ? tX : tZ;
            if (tNext > tExit) {
                last = true;
                t1 = tExit;
            } else {
                t1 = tNext;
            }
        }

        // Height at t0 (used by the side and the top tests).
        const float y0 = o[1] + d[1] * t0;

        // Side face (entered through x or z at t0).
        if (wet && enter >= 0) {
            if (bot <= y0 && y0 <= top) {
                bool prevHolds = false;
                if (hasPrev) {
                    const uint32_t prevValue =
                        water.cells[static_cast<size_t>(prevI) + static_cast<size_t>(W) * prevK];
                    if (wetCell(prevValue)) {
                        const float pb = static_cast<float>(water.baseY + static_cast<int32_t>(prevValue & 0xFFFFu));
                        const float pt = static_cast<float>(water.baseY + static_cast<int32_t>(prevValue >> 16));
                        prevHolds = pb <= y0 && y0 < pt;
                    }
                }
                if (!prevHolds) {
                    const float ps0 = o[0] + d[0] * t0; // point at t0 (x, z used below)
                    const float ps2 = o[2] + d[2] * t0;
                    RayHit h;
                    h.hit = true;
                    h.t = t0;
                    if (enter == 0) {
                        h.voxel.x = enterSign > 0 ? cellMinX : cellMaxX;
                        h.voxel.z = clampFloor(ps2, cellMinZ, cellMaxZ);
                        h.normal = ivec3{-enterSign, 0, 0};
                    } else {
                        h.voxel.z = enterSign > 0 ? cellMinZ : cellMaxZ;
                        h.voxel.x = clampFloor(ps0, cellMinX, cellMaxX);
                        h.normal = ivec3{0, 0, -enterSign};
                    }
                    h.voxel.y = clampFloor(y0, water.baseY + static_cast<int32_t>(cellValue & 0xFFFFu),
                                           water.baseY + static_cast<int32_t>(cellValue >> 16) - 1);
                    h.attr = VoxelAttr{water.material, 0};
                    h.steps = steps;
                    return h;
                }
            }
        }

        // Top face (ray going down onto the surface, inside this cell's time window). When the
        // ray is above the top at entry (y0 >= top, or the first cell entered through the slab's
        // top plane, where y(tEntry) = maxY >= top), the top is crossed at t0 or later: a tTop
        // rounded below t0 is taken as t0. So a ray the side test rejected (y0 > top) cannot also
        // be rejected here by rounding alone.
        if (wet && d[1] < 0.0f) {
            float tTop = (top - o[1]) / d[1];
            const bool fromAbove = (it == 0 && entryAxis == 1) || y0 >= top;
            if (fromAbove && tTop < t0)
                tTop = t0;
            if (t0 <= tTop && tTop <= t1) {
                const float px2 = o[0] + d[0] * tTop;
                const float pz2 = o[2] + d[2] * tTop;
                RayHit h;
                h.hit = true;
                h.t = tTop;
                h.voxel.x = clampFloor(px2, cellMinX, cellMaxX);
                h.voxel.z = clampFloor(pz2, cellMinZ, cellMaxZ);
                h.voxel.y = static_cast<int32_t>(top) - 1;
                h.normal = ivec3{0, 1, 0};
                h.attr = VoxelAttr{water.material, 0};
                h.steps = steps;
                return h;
            }
        }

        if (last)
            break;

        // Step into the next cell.
        hasPrev = true;
        prevI = ix;
        prevK = iz;
        if (stepX) {
            ix += sx;
            enter = 0;
            enterSign = sx;
            t0 = tX;
        } else {
            iz += sz;
            enter = 1;
            enterSign = sz;
            t0 = tZ;
        }
        if (ix < 0 || ix >= static_cast<int32_t>(W) || iz < 0 || iz >= static_cast<int32_t>(D))
            break;
    }
    miss.steps = steps;
    return miss;
}

vec3 waterTransmittance(const WaterSurface& water, vec3 origin, vec3 dir, float t) {
    uint32_t i = 0;
    uint32_t k = 0;
    if (!water.cellAt(origin.x, origin.z, i, k))
        return vec3{1.0f, 1.0f, 1.0f};
    const uint32_t c = water.cells[i + water.width * k];
    if (!wetCell(c))
        return vec3{1.0f, 1.0f, 1.0f};
    const float top = static_cast<float>(water.baseY + static_cast<int32_t>(c >> 16));
    if (!(origin.y < top))
        return vec3{1.0f, 1.0f, 1.0f};
    float len = t;
    if (dir.y > 0.0f) {
        const float tTop = (top - origin.y) / dir.y;
        len = tTop < t ? tTop : t;
    }
    return vec3{std::exp(-kWaterAbsorptionR * len), std::exp(-kWaterAbsorptionG * len),
                std::exp(-kWaterAbsorptionB * len)};
}

} // namespace tv::voxel
