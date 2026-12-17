// Hierarchical DDA over the sparse 64-tree: GLSL port of voxel::raycast() (src/voxel/raycast.cpp).
// Comments name the C++ step each block implements. Floats only, no recursion, no doubles.
// `precise` on every float that carries a parameter t, a position or a plane crossing stops
// FMA contraction so the GPU result matches the CPU build (-ffp-contract=off).
#ifndef TV_VOXEL_TRAVERSE_GLSL
#define TV_VOXEL_TRAVERSE_GLSL

#include "common/gpu_types.glsl"

struct TvHit {
    bool hit;
    float t;
    ivec3 voxel;
    ivec3 normal;
    uint attr;   // VoxelAttr as stored: material | normal << 16
    uint steps;  // loop iterations, including the finding one (clamped by the caller if needed)
};

// Finite test on the bit pattern (isnan/isinf may not be preserved by every shader compiler).
bool tvIsFinite(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) != 0x7f800000u;
}

// Bit i of the 64-bit child mask (i = x + 4y + 16z), split over the two mask words.
bool tvMaskBit(uvec4 n, uint i) {
    return i < 32u ? ((n.x >> i) & 1u) != 0u : ((n.y >> (i - 32u)) & 1u) != 0u;
}

// rankBelow(mask, i): number of set bits below bit i. No shift by 32 is ever issued: the low
// word is masked with (1 << i) - 1 for i < 32 (i == 0 gives an empty mask), and for i >= 32 the
// whole low word is counted and the high word is masked with (1 << (i - 32)) - 1 (i == 32 gives
// an empty mask).
uint tvMaskRank(uvec4 n, uint i) {
    if (i < 32u) {
        return uint(bitCount(n.x & ((1u << i) - 1u)));
    }
    uint j = i - 32u;
    return uint(bitCount(n.x)) + uint(bitCount(n.y & ((1u << j) - 1u)));
}

// Same aligned cell of size 4^level (C++ sameCell).
bool tvSameCell(ivec3 a, ivec3 b, int level) {
    int sh = 2 * level;
    return (a.x >> sh) == (b.x >> sh) && (a.y >> sh) == (b.y >> sh) && (a.z >> sh) == (b.z >> sh);
}

// Voxel coordinate of a tree-space point along one axis, clamped to [0, hi] (C++ voxelCoord).
int tvVoxelCoord(float p, int hi) {
    return int(floor(clamp(p, 0.0, float(hi))));
}

// Traces one ray through the tree rooted at node 0 at level rootLevel. Returns the first solid
// voxel with t <= tMax. origin/dir are tree space; dir need not be normalized. Returns a miss
// with steps = 0 for a non-finite input, a zero direction or an empty entry, as the CPU does.
TvHit tvTraceRay(TvNodeRef nodes, TvAttrRef attrs, uint rootLevel, vec3 origin, vec3 dir, float tMax) {
    rootLevel = min(rootLevel, 8u);   // nodeAt[9] holds levels 0..8
    TvHit r;
    r.hit = false;
    r.t = 0.0;
    r.voxel = ivec3(0);
    r.normal = ivec3(0);
    r.attr = 0u;
    r.steps = 0u;

    const float kTinyDirection = 1e-30;

    // ---- setup(): finite check, tiny components zeroed, reciprocal (0 where component is 0).
    vec3 o = origin;
    vec3 d = vec3(0.0);
    vec3 invD = vec3(0.0);
    bool nonZero = false;
    for (int a = 0; a < 3; ++a) {
        if (!tvIsFinite(origin[a]) || !tvIsFinite(dir[a])) {
            return r;
        }
        float dc = abs(dir[a]) < kTinyDirection ? 0.0 : dir[a];
        d[a] = dc;
        precise float inv = dc != 0.0 ? 1.0 / dc : 0.0;
        invD[a] = inv;
        nonZero = nonZero || dc != 0.0;
    }
    if (!nonZero) {
        return r;
    }

    // ---- enterTree(): clip against the half-open box [0, extent)^3.
    const int extI = int(1u << (2u * rootLevel));
    const float extent = float(extI);
    precise float tEntry = -TV_FAR; // largest entry parameter over the axes
    precise float tBoxExit = TV_FAR; // smallest exit parameter over the axes
    int entryAxis = -1;
    bool inside = true;
    for (int a = 0; a < 3; ++a) {
        const float oa = o[a];
        const float da = d[a];
        if (oa < 0.0 || oa >= extent) {
            inside = false;
        }
        if (da == 0.0) {
            // Parallel to this slab: must lie inside it, else never entered.
            if (oa < 0.0 || oa >= extent) {
                return r;
            }
            continue;
        }
        const float lo = da > 0.0 ? 0.0 : extent;
        const float hi = da > 0.0 ? extent : 0.0;
        precise float tIn = (lo - oa) * invD[a];
        precise float tOut = (hi - oa) * invD[a];
        if (tIn > tEntry) {   // strict: lowest axis index wins ties
            tEntry = tIn;
            entryAxis = a;
        }
        tBoxExit = tOut < tBoxExit ? tOut : tBoxExit;   // std::min(tExit, tOut)
    }
    // std::max(0, tEntry)
    precise float tStart = 0.0 < tEntry ? tEntry : 0.0;
    // Half-open box, plus the start-inside case accepted at t = 0. !(...) also rejects NaN tMax.
    const bool startsInside = inside && tStart == 0.0;
    if (!(tStart < tBoxExit || startsInside) || !(tStart <= tMax)) {
        return r;
    }

    // Entry voxel and entry normal (C++ enterTree tail).
    const int hiVox = extI - 1;
    precise vec3 pEntry = o + d * tStart;
    ivec3 vox = ivec3(tvVoxelCoord(pEntry.x, hiVox), tvVoxelCoord(pEntry.y, hiVox),
                      tvVoxelCoord(pEntry.z, hiVox));
    ivec3 normal = ivec3(0);
    if (!inside && entryAxis >= 0) {
        normal[entryAxis] = d[entryAxis] > 0.0 ? -1 : 1;
    }

    // ---- raycast(): hierarchical DDA.
    const uint cap = 3u * uint(extI) + 8u;   // iterationCap
    uint nodeAt[9] = uint[9](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u); // kMaxRootLevel + 1
    const int root = int(rootLevel);
    int level = root;
    nodeAt[level] = 0u;   // the root is node 0

    ivec3 v = vox;
    precise float t = tStart;

    for (uint it = 0u; it < cap; ++it) {
        r.steps = it + 1u;

        // Descend while the child is a node; stop at an empty child (skip its cell) or at a set
        // voxel bit on level 1 (hit).
        for (;;) {
            const int shift = 2 * (level - 1);
            const uint i = uint((v.x >> shift) & 3) + 4u * uint((v.y >> shift) & 3) +
                           16u * uint((v.z >> shift) & 3);   // childIndex(local)
            const uvec4 n = nodes.n[nodeAt[level]];
            if (!tvMaskBit(n, i)) {
                break;
            }
            const uint slot = n.z + tvMaskRank(n, i);   // childBase + rankBelow
            if (level == 1) {
                r.hit = true;
                r.t = t;
                r.voxel = v;
                r.normal = normal;
                r.attr = attrs.a[slot];
                return r;
            }
            nodeAt[level - 1] = slot;
            --level;
        }

        // The empty cell: the child of the node at `level` that contains v.
        const int size = 1 << (2 * (level - 1));
        const ivec3 cellMin = ivec3(v.x & ~(size - 1), v.y & ~(size - 1), v.z & ~(size - 1));

        // Exit the cell through the nearest face (ties x, y, z: strict <).
        int axis = -1;
        precise float tCellExit = TV_FAR;
        for (int a = 0; a < 3; ++a) {
            const float da = d[a];
            if (da == 0.0) {
                continue;
            }
            const int plane = da > 0.0 ? cellMin[a] + size : cellMin[a];
            precise float te = (float(plane) - o[a]) * invD[a];
            if (axis < 0 || te < tCellExit) {
                tCellExit = te;
                axis = a;
            }
        }
        if (axis < 0 || !(tCellExit < TV_FAR)) {
            return r;   // unreachable: direction non-zero and finite
        }
        if (!(tCellExit <= tMax)) {
            return r;
        }
        t = (t < tCellExit) ? tCellExit : t;   // std::max(t, tExit)

        // Next voxel. The exit axis moves to the neighbouring cell; every other axis takes the
        // voxel containing the exit point, clamped forward-only and inside the current cell.
        ivec3 nxt = ivec3(0);
        for (int a = 0; a < 3; ++a) {
            const float da = d[a];
            if (a == axis) {
                nxt[a] = da > 0.0 ? cellMin[a] + size : cellMin[a] - 1;
            } else if (da == 0.0) {
                nxt[a] = v[a];
            } else {
                const int lo = da > 0.0 ? v[a] : cellMin[a];
                const int hi = da > 0.0 ? cellMin[a] + size - 1 : v[a];
                precise float p = o[a] + da * t;
                nxt[a] = int(floor(clamp(p, float(lo), float(hi))));
            }
        }
        if (nxt[axis] < 0 || nxt[axis] >= extI) {
            return r;
        }

        // Pop to the deepest level whose cell holds both the old and the new voxel.
        const ivec3 previous = v;
        v = nxt;
        while (level < root && !tvSameCell(v, previous, level)) {
            ++level;
        }

        normal = ivec3(0);
        normal[axis] = d[axis] > 0.0 ? -1 : 1;
    }
    return r;   // cap reached: miss
}

#endif // TV_VOXEL_TRAVERSE_GLSL
