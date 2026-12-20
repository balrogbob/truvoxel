// Hierarchical DDA over the sparse 64-tree: GLSL port of voxel::raycast() (src/voxel/raycast.cpp)
// with the M7 level of detail of voxel/lod.hpp and voxel/raycast.hpp. Comments name the C++ step
// each block implements. Floats only, no recursion, no doubles.
// `precise` on every float that carries a parameter t, a position or a plane crossing stops
// FMA contraction so the GPU result matches the CPU build (-ffp-contract=off).
#ifndef TV_VOXEL_TRAVERSE_GLSL
#define TV_VOXEL_TRAVERSE_GLSL

#include "common/gpu_types.glsl"

// One hit. For a plain voxel hit level = 0 and voxel is the voxel. For an LOD hit, level = e of
// the solid cell (size 2^e, min corner `voxel`), and attr is the cell's attribute (lod.hpp).
struct TvHit {
    bool hit;
    float t;
    ivec3 voxel;
    ivec3 normal;
    uint attr;   // surface id (pt_common.hpp, Surface): level 0: VoxelAttr as stored
                 // (material | normal << 16); level > 0: the LodRecord index (lod.hpp step 1:
                 // groupRecord, step 3: the child's recordBase). Traversal never reads records.
    uint steps;  // loop iterations, including the finding one (clamped by the caller if needed)
    uint level;  // lodLevel e of the hit cell (RayHit::lodLevel); 0 for a voxel
};

// LOD state of one frame (lod.hpp, LodView). scale <= 0 = distance LOD off: no distance leaves.
// minCell = the detail floor (lod.hpp, LodView::minCell; <= 1 = none). No node data (nodes == 0)
// = LOD off and the tree has no truncated nodes. With node data the traversal reads the NodeLod
// of a truncated node (M12) even when scale <= 0.
struct TvLod {
    TvNodeLodRef nodes;  // NodeLod[node count], parallel to the nodes
    vec3 camera;         // tree space (FrameUniforms::cameraPosition)
    float scale;         // FrameUniforms::lodScale
    int minCell;         // FrameUniforms::lodMinCell (detail floor)
    bool enabled;        // LodView::enabled(): nodes != 0 && (scale > 0 || minCell > 1)
};

// LodView of this frame (lod.hpp, LodView::enabled): enabled iff lodNodes != 0 and
// (lodScale > 0 or lodMinCell > 1).
TvLod tvLodFromFrame(TvFrameUniforms f) {
    TvLod lod;
    const bool haveNodes = f.lodNodes != uint64_t(0);
    lod.scale = haveNodes ? f.lodScale : 0.0;
    lod.minCell = haveNodes ? int(f.lodMinCell) : 0;
    lod.nodes = TvNodeLodRef(f.lodNodes);
    lod.camera = f.cameraPosition;
    lod.enabled = haveNodes && (lod.scale > 0.0 || lod.minCell > 1);
    return lod;
}

// LOD off (plain traversal).
TvLod tvLodOff() {
    TvLod lod;
    lod.scale = 0.0;
    lod.minCell = 0;
    lod.nodes = TvNodeLodRef(uint64_t(0));
    lod.camera = vec3(0.0);
    lod.enabled = false;
    return lod;
}

// Leaf rule (lod.hpp, lodIsLeaf), false unless lod.enabled. A cell of at most minCell voxels
// (minCell > 1) is a leaf whatever the distance (integer test, first). Otherwise the cell
// (cellMin, size) is a leaf if
//   dist2 * (scale * scale) >= float(size) * float(size),
// dist2 from the cell centre c = float(cellMin[a]) + 0.5 * float(size) to the camera, in that
// float order. scale <= 0 never makes a leaf by distance.
bool tvLodIsLeaf(TvLod lod, ivec3 cellMin, int size) {
    if (!lod.enabled) {
        return false;
    }
    if (lod.minCell > 1 && size <= lod.minCell) {
        return true;
    }
    if (!(lod.scale > 0.0)) {
        return false;
    }
    const float fs = float(size);
    precise float cx = float(cellMin.x) + 0.5 * fs;
    precise float cy = float(cellMin.y) + 0.5 * fs;
    precise float cz = float(cellMin.z) + 0.5 * fs;
    precise float dx = cx - lod.camera.x;
    precise float dy = cy - lod.camera.y;
    precise float dz = cz - lod.camera.z;
    precise float dist2 = (dx * dx + dy * dy) + dz * dz;
    precise float scale2 = lod.scale * lod.scale;
    precise float lhs = dist2 * scale2;
    precise float rhs = fs * fs;
    return lhs >= rhs;
}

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

// Voxel coordinate of a tree-space point along one axis, clamped to [lo, hi] (C++ voxelCoord
// for the tree: lo = 0, hi = extent - 1; raycastInBox: the box's first and last voxel).
int tvVoxelCoord(float p, int lo, int hi) {
    return int(floor(clamp(p, float(lo), float(hi))));
}

// Traces one ray through the aligned box [boxMin, boxMin + 2^boxExp)^3 of the tree rooted at
// node 0 at level rootLevel (C++ raycastInBox, raycast.hpp; the tree itself is the box
// (0, 2 * rootLevel)). kind TV_HW_BOX_WALK walks the cells inside the box; TV_HW_BOX_CELL
// reports only the box's own cell, when the descent from the root stops exactly there and it
// is solid. A descent that stops at a cell larger than the box is a miss. The box is inside the
// tree (boxExp <= 2 * rootLevel). Returns the first solid voxel (cell with LOD on) of the box
// with t <= tMax; origin/dir are tree space; dir need not be normalized. A miss with steps = 0
// for a non-finite input, a zero direction or an empty entry, as the CPU does.
// tvTraceRay is this with the whole tree as the box, so the two are the same code.
// tvTraceRayBoxFrom starts the walk at t >= tBegin (beam pre-pass, shaders/beam.comp); tvTraceRayBox
// is tBegin = 0.
TvHit tvTraceRayBoxFrom(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel, vec3 origin,
                        vec3 dir, float tMax, ivec3 boxMin, uint boxExp, uint kind, float tBegin) {
    rootLevel = min(rootLevel, 8u);   // nodeAt[9] holds levels 0..8
    TvHit r;
    r.hit = false;
    r.t = 0.0;
    r.voxel = ivec3(0);
    r.normal = ivec3(0);
    r.attr = 0u;
    r.steps = 0u;
    r.level = 0u;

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

    // ---- enterTree(): clip against the half-open box [boxMin, boxMin + size)^3.
    const int boxSize = int(1u << boxExp);
    const bool cellKind = kind == TV_HW_BOX_CELL;
    precise float tEntry = -TV_FAR; // largest entry parameter over the axes
    precise float tBoxExit = TV_FAR; // smallest exit parameter over the axes
    int entryAxis = -1;
    bool inside = true;
    for (int a = 0; a < 3; ++a) {
        const float oa = o[a];
        const float da = d[a];
        const float slabLo = float(boxMin[a]);            // 0 for the tree
        const float slabHi = float(boxMin[a] + boxSize);  // extent for the tree
        if (oa < slabLo || oa >= slabHi) {
            inside = false;
        }
        if (da == 0.0) {
            // Parallel to this slab: must lie inside it, else never entered.
            if (oa < slabLo || oa >= slabHi) {
                return r;
            }
            continue;
        }
        const float lo = da > 0.0 ? slabLo : slabHi;
        const float hi = da > 0.0 ? slabHi : slabLo;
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
    // M14b beam pre-pass: the walk starts no earlier than tBegin (0 = the plain walk). tBegin comes
    // from beam.comp: no solid cell (voxel, LOD cell, truncated node) is met before it, so the cells
    // skipped are all empty and the hit is the one the walk from 0 finds. A ray that never meets the
    // box after tBegin misses.
    tStart = tStart < tBegin ? tBegin : tStart;
    // Half-open box, plus the start-inside case accepted at t = 0. !(...) also rejects NaN tMax.
    const bool startsInside = inside && tStart == 0.0;
    if (!(tStart < tBoxExit || startsInside) || !(tStart <= tMax)) {
        return r;
    }

    // Entry voxel and entry normal (C++ enterTree tail).
    precise vec3 pEntry = o + d * tStart;
    ivec3 vox = ivec3(tvVoxelCoord(pEntry.x, boxMin.x, boxMin.x + boxSize - 1),
                      tvVoxelCoord(pEntry.y, boxMin.y, boxMin.y + boxSize - 1),
                      tvVoxelCoord(pEntry.z, boxMin.z, boxMin.z + boxSize - 1));
    ivec3 normal = ivec3(0);
    if (!inside && entryAxis >= 0) {
        normal[entryAxis] = d[entryAxis] > 0.0 ? -1 : 1;
    }

    // ---- raycast(): hierarchical DDA.
    const uint cap = 3u * uint(boxSize) + 8u;   // iterationCap
    uint nodeAt[9] = uint[9](0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u); // kMaxRootLevel + 1
    const int root = int(rootLevel);
    int level = root;
    nodeAt[level] = 0u;   // the root is node 0

    ivec3 v = vox;
    precise float t = tStart;

    // LOD on iff the frame has node data and (lodScale > 0 or lodMinCell > 1) (tvLodFromFrame,
    // LodView::enabled).
    const bool lodOn = lod.enabled;
    for (uint it = 0u; it < cap; ++it) {
        r.steps = it + 1u;

        // Descend while the child is a node. Stop at an empty cell (skip it; size and cellMin
        // are set for the exit below) or at a solid cell (hit). With LOD on (lodOn) each node of
        // level L is checked in this order (lod.hpp, raycast.cpp lod steps 1, 3); with LOD off
        // only steps 2 and 4 run, which is the pre-M7 plain descent. A truncated node (level >= 2)
        // runs step 1 unconditionally and never descends (its children are not stored):
        // 1. the group of v (2 x 2 x 2 children, size 2 sc) if it is a leaf (always, when truncated);
        // 2. the child of v: at L == 1 the voxel itself;
        // 3. at L >= 2 the child if it is a leaf: solid iff its mask bit and its collapsed bit;
        // 4. otherwise the child node if its mask bit is set, else an empty child.
        // Box rules (raycastInBox): a solid cell is a hit only if it fits the box (size <=
        // boxSize) and, for the cell kind, is the box's own cell (size == boxSize); otherwise a
        // miss. An empty stop of a cell larger than the box, or of any cell for the cell kind,
        // is a miss too.
        int size = 0;
        ivec3 cellMin = ivec3(0);
        for (;;) {
            const int shift = 2 * (level - 1);
            const int sc = 1 << shift;               // child size
            const uint lx = uint((v.x >> shift) & 3);
            const uint ly = uint((v.y >> shift) & 3);
            const uint lz = uint((v.z >> shift) & 3);
            const uint i = lx + 4u * ly + 16u * lz;   // childIndex(local)
            const uint nodeIdx = nodeAt[level];
            const uvec4 n = nodes.n[nodeIdx];

            // 1. Group leaf (lod.hpp step 1). A truncated node (M12, level >= 2, TV_NODE_TRUNCATED)
            // always stops here, whatever lodIsLeaf says and with the distance LOD off (lod.hpp
            // "Truncation"); its LOD nodes are bound (the renderer guarantees it). The short
            // circuit keeps the non-truncated evaluation identical to the LOD-on path.
            const bool truncated = level >= 2 && (n.w & TV_NODE_TRUNCATED) != 0u;
            if (lodOn || truncated) {
                const int gsize = 2 * sc;
                const ivec3 gmin = ivec3(v.x & ~(gsize - 1), v.y & ~(gsize - 1), v.z & ~(gsize - 1));
                if (truncated || tvLodIsLeaf(lod, gmin, gsize)) {
                    const uint g = (lx >> 1u) | ((ly >> 1u) << 1u) | ((lz >> 1u) << 2u); // childGroup
                    const TvNodeLod ln = lod.nodes.l[nodeIdx];
                    if (((ln.b.x >> g) & 1u) != 0u) {
                        if (gsize > boxSize || (cellKind && gsize != boxSize)) {
                            return r;
                        }
                        r.hit = true;
                        r.t = t;
                        r.voxel = gmin;
                        r.normal = normal;
                        // lod.hpp step 1: groupRecord(N, g) = recordBase + 1 + popcount(groups below g).
                        r.attr = ln.b.y + 1u + uint(bitCount(ln.b.x & ((1u << g) - 1u)));
                        r.level = uint(2 * level - 1);
                        return r;
                    }
                    cellMin = gmin;
                    size = gsize;
                    break;
                }
            }

            // 2. Child voxel at level 1 (lod.hpp step 2).
            if (level == 1) {
                if (!tvMaskBit(n, i)) {
                    cellMin = ivec3(v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1));
                    size = sc;
                    break;
                }
                // Cell kind: a solid voxel is a hit only when the box is the voxel itself (boxSize 1).
                // The CPU (raycast.cpp, kHwBoxCell) also tests st.cellMin == boxMin. That check is
                // implied on the shader side: the descent only reaches a cell whose size == boxSize
                // (the group, child and empty-stop checks above enforce it), and it contains the
                // entry voxel, which lies inside the box. Cells are aligned to their size, so that
                // cell is exactly [boxMin, boxMin + boxSize).
                if (cellKind && boxSize != 1) {
                    return r;
                }
                const uint slot = n.z + tvMaskRank(n, i);   // childBase + rankBelow
                r.hit = true;
                r.t = t;
                r.voxel = v;
                r.normal = normal;
                r.attr = attrs.a[slot];
                r.level = 0u;
                return r;
            }

            // 3. Collapsed child leaf (lod.hpp step 3), LOD on only. Solid needs the mask bit as
            // well as the collapsed bit (raycast.cpp: set && collapsed), so a LOD buffer that is
            // inconsistent with the nodes never gives a slot from a clear mask bit.
            if (lodOn) {
                const ivec3 childMin = ivec3(v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1));
                if (tvLodIsLeaf(lod, childMin, sc)) {
                    const uvec4 collapsedWords = lod.nodes.l[nodeIdx].a;   // collapsed lo, hi
                    if (tvMaskBit(n, i) && tvMaskBit(collapsedWords, i)) {
                        if (sc > boxSize || (cellKind && sc != boxSize)) {
                            return r;
                        }
                        const uint slot = n.z + tvMaskRank(n, i);
                        r.hit = true;
                        r.t = t;
                        r.voxel = childMin;
                        r.normal = normal;
                        r.attr = lod.nodes.l[slot].b.y;   // lod.hpp step 3: the child's recordBase
                        r.level = uint(2 * level - 2);
                        return r;
                    }
                    cellMin = childMin;
                    size = sc;
                    break;
                }
            }

            // 4. Empty child: skip it. Otherwise descend into the child node.
            if (!tvMaskBit(n, i)) {
                cellMin = ivec3(v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1));
                size = sc;
                break;
            }
            const uint slot = n.z + tvMaskRank(n, i);   // childBase + rankBelow
            nodeAt[level - 1] = slot;
            --level;
        }
        // An empty stop: the cell kind never walks; the walk misses a cell larger than the box.
        if (cellKind || size > boxSize) {
            return r;
        }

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
        if (nxt[axis] < boxMin[axis] || nxt[axis] >= boxMin[axis] + boxSize) {
            return r;   // leaves the box (the tree, for tvTraceRay)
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

TvHit tvTraceRayBox(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel, vec3 origin,
                    vec3 dir, float tMax, ivec3 boxMin, uint boxExp, uint kind) {
    return tvTraceRayBoxFrom(nodes, attrs, lod, rootLevel, origin, dir, tMax, boxMin, boxExp, kind, 0.0);
}

// Traces one ray through the whole tree (rootLevel) with the LOD state lod (tvLodFromFrame, or
// tvLodOff()): tvTraceRayBox over the tree's box [0, 4^rootLevel)^3. Returns the first solid
// voxel, or with LOD on the first solid cell (lod.hpp), with t <= tMax. origin/dir are tree
// space; dir need not be normalized. Returns a miss with steps = 0 for a non-finite input, a
// zero direction or an empty entry, as the CPU does.
TvHit tvTraceRay(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel, vec3 origin,
                 vec3 dir, float tMax) {
    const uint root = min(rootLevel, 8u);
    return tvTraceRayBoxFrom(nodes, attrs, lod, root, origin, dir, tMax, ivec3(0), 2u * root,
                             TV_HW_BOX_WALK, 0.0);
}

// tvTraceRay starting at t >= tBegin (the beam start of the pixel's tile; tBegin >= TV_FAR: the
// world is never met, a miss with steps 0).
TvHit tvTraceRayFrom(TvNodeRef nodes, TvAttrRef attrs, TvLod lod, uint rootLevel, vec3 origin,
                     vec3 dir, float tMax, float tBegin) {
    const uint root = min(rootLevel, 8u);
    return tvTraceRayBoxFrom(nodes, attrs, lod, root, origin, dir, tMax, ivec3(0), 2u * root,
                             TV_HW_BOX_WALK, tBegin);
}

#endif // TV_VOXEL_TRAVERSE_GLSL
