// Water columns (M10): GLSL mirror of voxel::raycastWater and voxel::waterTransmittance
// (src/voxel/water_surface.hpp has the rules; src/voxel/water_surface.cpp has the float operation
// list, identical here line for line, every float `precise`). Fed by TvFrameUniforms::water*
// (gpu_types.glsl); waterWidth == 0 (or waterMinY >= waterMaxY): no water.
//
// Float operations (c = float(1 << waterCellLog2), a power of two, so divisions by c are exact):
//   Guard:  every component of origin and dir has |x| <= FLT_MAX (3.402823466e38, false for NaN
//           and +-inf; else miss). The CPU also misses a cells vector shorter than W * D.
//   Setup:  d[a] = |dir[a]| < 1e-30 ? 0 : dir[a];  inv[a] = d[a] != 0 ? 1 / d[a] : 0.
//   Slab:   bmin = (float(ox), float(minY), float(oz)), bmax = (float(ox + W*c), float(maxY),
//           float(oz + D*c)); tEntry = 0, tExit = tMax, entryAxis = -1; per axis: d == 0 misses
//           iff o outside [bmin, bmax]; else t0/t1 = (b - o) * inv, sorted; t0 > tEntry sets
//           tEntry and entryAxis; tExit = t1 < tExit ? t1 : tExit; miss iff !(tEntry <= tExit).
//   Entry:  u = (p - float(origin)) / c with p = o + d * tEntry; i = d < 0 ? ceil(u) - 1 : floor(u),
//           clamped to [0, n - 1].
//   Walk:   at most W + D + 2 cells; per cell the exit tX = (float(ox + (ix + (sx > 0)) * c) -
//           o.x) * inv.x (same for z), stepX = d.x != 0 && (d.z == 0 || tX <= tZ), tNext = the
//           chosen one; tNext > tExit ends the walk at tExit. y0 = o.y + d.y * t0 (per cell).
//           Side hit: y0 in [bot, top] and not (a previous wet cell with prevBot <= y0 < prevTop).
//           Top hit (d.y < 0, wet): tTop = (top - o.y) / d.y; if (y0 >= top or the first cell
//           entered through the slab top plane) and tTop < t0, tTop = t0; hit iff t0 <= tTop <= t1.
//           Hit points p = o + d * t.
//   Rounding: bit equality with the CPU assumes a correctly rounded 1 / x (and / by d.y), as
//           lavapipe gives. On hardware whose reciprocal differs by an ulp, a grazing ray can
//           change its hit (the traversal check then shows it as a grazing pixel).
#ifndef TV_WATER_TRAVERSE_GLSL
#define TV_WATER_TRAVERSE_GLSL

#include "common/gpu_types.glsl"
#include "common/voxel_traverse.glsl"

#define TV_WATER_ABSORPTION vec3(0.0045, 0.0018, 0.0010)  // per voxel (water_surface.hpp)
#define TV_WATER_IOR 1.33

layout(buffer_reference, scalar, buffer_reference_align = 4) readonly buffer TvWaterCellRef {
    uint c[];
};

// The nearest air-to-water surface hit with 0 <= t <= tMax (raycastWater). hit.attr = the
// water material (stored normal 0), hit.level = 0, hit.steps = cells visited.
TvHit tvTraceWater(TvFrameUniforms f, vec3 origin, vec3 dir, float tMax);

// Absolute water top at world (x, z); false outside the grid or where there is no water.
bool tvWaterLevelAt(TvFrameUniforms f, float x, float z, out float level);

// waterTransmittance(origin, dir, t): exp(-TV_WATER_ABSORPTION * L) for the part of the segment
// under the surface of the column at origin; vec3(1) when origin is not under water.
vec3 tvWaterTransmittance(TvFrameUniforms f, vec3 origin, vec3 dir, float t);

// True if material id m is water in this frame (m != 0 && m == f.waterMaterial).
bool tvIsWaterMaterial(TvFrameUniforms f, uint m) { return m != 0u && m == f.waterMaterial; }

// Packed cell value at (i, k): bottom (low 16) | top (high 16), relative to waterBaseY.
uint tvWaterCell(TvFrameUniforms f, int i, int k) {
    return TvWaterCellRef(f.waterCells).c[uint(i) + f.waterWidth * uint(k)];
}

// Entry index along one horizontal axis (see the list above).
int tvWaterEntryIndex(float p, int origin, float dd, float cell, int n) {
    precise float u = (p - float(origin)) / cell;
    precise float fl = dd < 0.0 ? ceil(u) - 1.0 : floor(u);
    fl = clamp(fl, 0.0, float(n - 1));
    return int(fl);
}

// floor(p) clamped into [lo, hi] (voxel coordinate of a hit point).
int tvWaterClampFloor(float p, int lo, int hi) {
    precise float fl = floor(p);
    fl = clamp(fl, float(lo), float(hi));
    return int(fl);
}

TvHit tvTraceWater(TvFrameUniforms f, vec3 origin, vec3 dir, float tMax) {
    TvHit r;
    r.hit = false;
    r.t = 0.0;
    r.voxel = ivec3(0);
    r.normal = ivec3(0);
    r.attr = 0u;
    r.steps = 0u;
    r.level = 0u;
    if (f.waterWidth == 0u || f.waterMinY >= f.waterMaxY) {
        return r;
    }
    // Non-finite origin or direction: miss (the CPU raycastWater returns a miss for these too).
    // !(abs(x) <= FLT_MAX) is true for NaN and for +-inf (3.402823466e38 rounds to FLT_MAX).
    if (!(abs(origin.x) <= 3.402823466e38) || !(abs(origin.y) <= 3.402823466e38) ||
        !(abs(origin.z) <= 3.402823466e38) || !(abs(dir.x) <= 3.402823466e38) ||
        !(abs(dir.y) <= 3.402823466e38) || !(abs(dir.z) <= 3.402823466e38)) {
        return r;
    }

    const int W = int(f.waterWidth);
    const int D = int(f.waterDepth);
    const uint cellU = 1u << f.waterCellLog2;
    const int cellI = int(cellU);
    const float cell = float(cellU);
    const int ox = f.waterOriginX;
    const int oz = f.waterOriginZ;
    const int spanX = int(f.waterWidth << f.waterCellLog2);
    const int spanZ = int(f.waterDepth << f.waterCellLog2);

    // Setup.
    vec3 o = origin;
    vec3 d;
    vec3 inv;
    for (int a = 0; a < 3; ++a) {
        d[a] = abs(dir[a]) < 1.0e-30 ? 0.0 : dir[a];
        precise float iv = d[a] != 0.0 ? 1.0 / d[a] : 0.0;
        inv[a] = iv;
    }

    // Slab.
    vec3 bmin = vec3(float(ox), float(f.waterMinY), float(oz));
    vec3 bmax = vec3(float(ox + spanX), float(f.waterMaxY), float(oz + spanZ));
    precise float tEntry = 0.0;
    precise float tExit = tMax;
    int entryAxis = -1;
    for (int a = 0; a < 3; ++a) {
        if (d[a] == 0.0) {
            if (o[a] < bmin[a] || o[a] > bmax[a]) {
                return r;
            }
            continue;
        }
        precise float t0 = (bmin[a] - o[a]) * inv[a];
        precise float t1 = (bmax[a] - o[a]) * inv[a];
        if (t0 > t1) {
            precise float tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > tEntry) {
            tEntry = t0;
            entryAxis = a;
        }
        tExit = t1 < tExit ? t1 : tExit;
    }
    if (!(tEntry <= tExit)) {
        return r;
    }

    // Entry cell.
    precise float px = o.x + d.x * tEntry;
    precise float pz = o.z + d.z * tEntry;
    int ix = tvWaterEntryIndex(px, ox, d.x, cell, W);
    int iz = tvWaterEntryIndex(pz, oz, d.z, cell, D);

    const bool hasX = d.x != 0.0;
    const bool hasZ = d.z != 0.0;
    const int sx = d.x > 0.0 ? 1 : -1;
    const int sz = d.z > 0.0 ? 1 : -1;
    precise float t0 = tEntry;
    int enter = entryAxis == 0 ? 0 : (entryAxis == 2 ? 1 : -1); // 0 = x face, 1 = z face
    int enterSign = enter == 0 ? sx : sz;
    bool hasPrev = false;
    int prevI = 0;
    int prevK = 0;

    const uint maxCells = uint(W + D + 2);
    uint steps = 0u;
    for (uint it = 0u; it < maxCells; ++it) {
        steps += 1u;
        const uint cellValue = tvWaterCell(f, ix, iz);
        const bool wet = (cellValue >> 16) > (cellValue & 0xFFFFu);
        precise float bot = float(f.waterBaseY + int(cellValue & 0xFFFFu));
        precise float top = float(f.waterBaseY + int(cellValue >> 16));
        const int cellMinX = ox + ix * cellI;
        const int cellMinZ = oz + iz * cellI;
        const int cellMaxX = cellMinX + cellI - 1;
        const int cellMaxZ = cellMinZ + cellI - 1;

        // Exit of this cell.
        bool stepX = false;
        bool last = false;
        precise float t1 = tExit;
        precise float tX = 0.0;
        precise float tZ = 0.0;
        if (hasX) {
            const int bx = ox + (ix + (sx > 0 ? 1 : 0)) * cellI;
            tX = (float(bx) - o.x) * inv.x;
        }
        if (hasZ) {
            const int bz = oz + (iz + (sz > 0 ? 1 : 0)) * cellI;
            tZ = (float(bz) - o.z) * inv.z;
        }
        if (!hasX && !hasZ) {
            last = true;
            t1 = tExit;
        } else {
            stepX = hasX && (!hasZ || tX <= tZ);
            precise float tNext = stepX ? tX : tZ;
            if (tNext > tExit) {
                last = true;
                t1 = tExit;
            } else {
                t1 = tNext;
            }
        }

        // Height at t0 (used by the side and the top tests).
        precise float y0 = o.y + d.y * t0;

        // Side face (entered through x or z at t0).
        if (wet && enter >= 0) {
            if (bot <= y0 && y0 <= top) {
                bool prevHolds = false;
                if (hasPrev) {
                    const uint prevValue = tvWaterCell(f, prevI, prevK);
                    if ((prevValue >> 16) > (prevValue & 0xFFFFu)) {
                        precise float pb = float(f.waterBaseY + int(prevValue & 0xFFFFu));
                        precise float pt = float(f.waterBaseY + int(prevValue >> 16));
                        prevHolds = pb <= y0 && y0 < pt;
                    }
                }
                if (!prevHolds) {
                    precise float ps0 = o.x + d.x * t0;
                    precise float ps2 = o.z + d.z * t0;
                    r.hit = true;
                    r.t = t0;
                    if (enter == 0) {
                        r.voxel.x = enterSign > 0 ? cellMinX : cellMaxX;
                        r.voxel.z = tvWaterClampFloor(ps2, cellMinZ, cellMaxZ);
                        r.normal = ivec3(-enterSign, 0, 0);
                    } else {
                        r.voxel.z = enterSign > 0 ? cellMinZ : cellMaxZ;
                        r.voxel.x = tvWaterClampFloor(ps0, cellMinX, cellMaxX);
                        r.normal = ivec3(0, 0, -enterSign);
                    }
                    r.voxel.y = tvWaterClampFloor(y0, f.waterBaseY + int(cellValue & 0xFFFFu),
                                                  f.waterBaseY + int(cellValue >> 16) - 1);
                    r.attr = f.waterMaterial;
                    r.steps = steps;
                    return r;
                }
            }
        }

        // Top face. Above the top at entry (y0 >= top, or the first cell entered through the slab's
        // top plane): tTop rounded below t0 is taken as t0 (CPU: the same rule).
        if (wet && d.y < 0.0) {
            precise float tTop = (top - o.y) / d.y;
            const bool fromAbove = (it == 0u && entryAxis == 1) || y0 >= top;
            if (fromAbove && tTop < t0) {
                tTop = t0;
            }
            if (t0 <= tTop && tTop <= t1) {
                precise float px2 = o.x + d.x * tTop;
                precise float pz2 = o.z + d.z * tTop;
                r.hit = true;
                r.t = tTop;
                r.voxel.x = tvWaterClampFloor(px2, cellMinX, cellMaxX);
                r.voxel.z = tvWaterClampFloor(pz2, cellMinZ, cellMaxZ);
                r.voxel.y = int(top) - 1;
                r.normal = ivec3(0, 1, 0);
                r.attr = f.waterMaterial;
                r.steps = steps;
                return r;
            }
        }

        if (last) {
            break;
        }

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
        if (ix < 0 || ix >= W || iz < 0 || iz >= D) {
            break;
        }
    }
    r.steps = steps;
    return r;
}

bool tvWaterLevelAt(TvFrameUniforms f, float x, float z, out float level) {
    level = 0.0;
    if (f.waterWidth == 0u) {
        return false;
    }
    const float cell = float(1u << f.waterCellLog2);
    precise float fx = floor((x - float(f.waterOriginX)) / cell);
    precise float fz = floor((z - float(f.waterOriginZ)) / cell);
    if (!(fx >= 0.0 && fx < float(f.waterWidth))) {
        return false;
    }
    if (!(fz >= 0.0 && fz < float(f.waterDepth))) {
        return false;
    }
    const uint c = tvWaterCell(f, int(fx), int(fz));
    if (!((c >> 16) > (c & 0xFFFFu))) {
        return false;
    }
    level = float(f.waterBaseY + int(c >> 16));
    return true;
}

vec3 tvWaterTransmittance(TvFrameUniforms f, vec3 origin, vec3 dir, float t) {
    if (f.waterWidth == 0u) {
        return vec3(1.0);
    }
    const float cell = float(1u << f.waterCellLog2);
    precise float fx = floor((origin.x - float(f.waterOriginX)) / cell);
    precise float fz = floor((origin.z - float(f.waterOriginZ)) / cell);
    if (!(fx >= 0.0 && fx < float(f.waterWidth))) {
        return vec3(1.0);
    }
    if (!(fz >= 0.0 && fz < float(f.waterDepth))) {
        return vec3(1.0);
    }
    const uint c = tvWaterCell(f, int(fx), int(fz));
    if (!((c >> 16) > (c & 0xFFFFu))) {
        return vec3(1.0);
    }
    precise float top = float(f.waterBaseY + int(c >> 16));
    if (!(origin.y < top)) {
        return vec3(1.0);
    }
    precise float len = t;
    if (dir.y > 0.0) {
        precise float tTop = (top - origin.y) / dir.y;
        len = tTop < t ? tTop : t;
    }
    return exp(-TV_WATER_ABSORPTION * len);
}

#endif // TV_WATER_TRAVERSE_GLSL
