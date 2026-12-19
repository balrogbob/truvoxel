#pragma once
// Mesh voxelizer (M13): textured triangles to 2.5 mm voxels, window by window.
//
// Copyright (c) 2025-2026 balrogbob. Derived from Procibattle; used under the Procibattle
// License (docs/procibattle.md, docs/PROCIBATTLE-LICENSE.txt).
// The algorithm follows Procibattle's voxel.py (balrogbob/Procibattle; surface sampling and
// the outermost-surface colour rule) and replaces its line-gap fill with a winding-number fill
// of closed components, which only needs the triangles crossing a line and so works on any
// window: voxelize(window) gives, for every voxel of the window, exactly what voxelizing the
// whole soup gives (windowed generation for streaming, M12 ChunkSource). Everything is a pure
// function of the soup, the settings and the voxel; voxelize() is const and thread-safe.
//
// Units. A TriangleSoup is in voxel units (double): voxel (x, y, z) is the cube
// [x, x+1) x [y, y+1) x [z, z+1). Callers place, scale (voxels per metre) and pose models when
// they build the soup (content/model.hpp).
//
// Closed components (markClosed). Vertices are welded by exact position (bitwise-equal
// doubles). Triangles sharing a welded vertex are in the same component (union-find over all
// triangles of the soup). A component is closed iff, over its non-degenerate triangles of
// non-cutout groups, every undirected edge {a, b} is used as often in the direction a->b as
// in b->a. Triangles of closed components get `closed = true`; all others (open surfaces,
// cutout groups, degenerate triangles) false. Only closed triangles take part in the fill.
//
// Degenerate triangle: |cross(p1-p0, p2-p0)| <= 1e-12, or any vertex coordinate non-finite
// or with |coord| > kVoxelizeMaxCoord (2^24 voxels). Degenerate triangles are skipped
// everywhere (bounds, closure edges, sampling, fill).
//
// Surface sampling (per non-degenerate triangle):
//   L_i = |p_(i+1)%3 - p_(i+2)%3| (edge opposite vertex i); k = the index of the smallest L
//   (first on ties); A = p_(k+1)%3, B = p_(k+2)%3, C = p_k (a rotation: orientation kept);
//   the same rotation applies to uv and colour. n = normalize(cross(B - A, C - A)).
//   h = settings.sampleSpacing; nb = max(1, ceil(|B - A| / h)), nc = max(1, ceil(|C - A| / h)).
//   For i in [0, nb], j in [0, nc]: s = i / nb, t = j / nc; if s + t > 1: (s, t) /= (s + t).
//     p = A + s (B - A) + t (C - A) (double, in this operation order per component); uv and
//     colour interpolate the same way.
//     Nudge toward the centroid g = (A + B + C) / 3: d = g - p; l = |d|;
//       p += d * (min(l, 1e-3) / max(l, 1e-9)).
//     The sample's voxel is floor(p - n * 1e-3) (a hair inside the surface).
//     Its face: axis a = argmax |n_a| (first on ties), neg = n_a < 0, face = 2a + neg (the
//     voxel face the sample looks out of); level = (neg ? -p_a : p_a) (the nudged p).
//     Its colour: texel = the group's base colour texture at uv (nearest texel, below), or
//     white; base = srgbToLinear(texel.rgb) * baseColorFactor.rgb * colour.rgb;
//     alpha = texel.a / 255 * baseColorFactor.a * colour.a. emission = (the group's emissive
//     texture texel at uv, srgbToLinear, or (1,1,1) without one) * group.emissiveFactor.
//     Opaque: alpha >= group.alphaCutoff for cutout groups; always for the others.
//   Texture lookup at uv: u' = wrap(u), v' = wrap(v) (Repeat: x - floor(x); Clamp: clamp to
//   [0, 1]; Mirror: f = x - 2 floor(x / 2), f > 1 ? 2 - f : f); texel (min(W - 1, floor(u' W)),
//   min(H - 1, floor(v' H))) (v = 0 is the top row, as glTF).
//   The samples' (i, j) grid is fixed by the triangle alone; a window only selects which
//   samples it evaluates (implementations may skip rows/columns that cannot reach the window,
//   but must give the same set of in-window samples).
//
// Surface voxels. Over all samples of all triangles: voxel V is a surface voxel iff it holds
// at least one opaque sample and opaque >= settings.cutoutCoverage * total samples of V.
// For each (V, face): top = the largest level of V's opaque samples with that face; the
// face's outermost samples are its opaque samples with level >= top - kOutermostLayer.
//
// Interior (Fill::Solid; Fill::Shell has none). For a voxel centre c = V + 0.5:
//   Crossings of the line through c along axis a (closed triangles only): triangle T crosses
//   it iff its projection onto the plane of the other two axes (u, v) = ((a+1)%3, (a+2)%3)
//   contains (c_u, c_v) and n_a != 0 (n from the triangle's own vertex order p0, p1, p2):
//     o = sign(n_a); for each edge (e0 -> e1) of (p0, p1, p2) in order: canonical endpoints
//     (lo, hi) = (e0, e1) sorted by (u, then v); E = (hi_u - lo_u) * (c_v - lo_v) -
//     (hi_v - lo_v) * (c_u - lo_u) (double, this order); e = (lo == e0) ? E : -E. With
//     dir = (e1 - e0) * o projected to (u, v): the point is inside iff for every edge either
//     e * o > 0, or e == 0 and (dir_v < 0 or (dir_v == 0 and dir_u > 0)).
//     The crossing position x_a = p0_a - (n_u (c_u - p0_u) + n_v (c_v - p0_v)) / n_a, with the
//     unnormalized n = cross(p1 - p0, p2 - p0).
//   V (not a surface voxel) is inside iff W(V) = sum over crossings of the x-line (axis 0)
//   with x_0 < c_0 of -sign(n_0) is non-zero.
//   dist_a(V) = min |x_a - c_a| over all crossings of the axis-a line through c (infinity if
//   none). An inside voxel is kept iff settings.shellDepth == 0 or min(dist_0, dist_1, dist_2)
//   <= settings.shellDepth (an interior shell under the surface; voxels deeper stay empty).
//   A voxel is empty iff it is neither a surface voxel nor a kept interior voxel.
//
// Attributes.
//   Surface voxel V: a face of V is open iff the 6-neighbour it looks out to (V + e_a for
//   neg = false, V - e_a for neg = true) is empty. Chosen samples: the outermost samples of
//   V's open faces; if there are none, the outermost samples of all of V's faces. Group =
//   the group with the most chosen samples (ties: the lowest group index). Colour = the mean
//   base colour of the chosen samples of that group; the material = the group's palette entry
//   nearest to linearToSrgb8(colour) (nearestColour). Normal = encodeNormal of the
//   normalized sum of the chosen samples' n (all groups), or 0 if that sum's length is
//   < 1e-6 or settings.storeNormals is false.
//   Interior voxel: the crossing of the x-line (axis 0) through c nearest to c_0 (ties: the
//   smaller x, then the lower triangle index) gives the triangle and the point q (that line at
//   x_0); its colour is the triangle's base colour at q (barycentric interpolation of uv and
//   colour, texture lookup as above); the material = the nearest palette entry of its group;
//   normal 0 (W(V) != 0 implies the x-line has a crossing).
//   Means and sums are taken in a fixed order: samples in (triangle index, i, j) order.
//
// Bounds: every non-empty voxel lies in [floor(min) - 1, floor(max) + 2) of the soup's
// vertex bounds (boundsMin/boundsMax below).
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "content/gltf.hpp"
#include "content/materials.hpp"
#include "content/png.hpp"
#include "core/math.hpp"
#include "voxel/format.hpp"

namespace tv::voxel {
class VoxelTree;
}

namespace tv::content {

inline constexpr double kOutermostLayer = 0.25; // voxels

struct PaletteEntry {
    Rgb8 colour;          // sRGB
    uint16_t material = 0; // MaterialTable id (non-zero)
};

// One material of the source mesh: how its samples are coloured, and its palette.
struct SoupGroup {
    const Image* baseColor = nullptr;     // may be null (white); must outlive the soup's use
    GltfWrap wrapS = GltfWrap::Repeat, wrapT = GltfWrap::Repeat;
    float baseColorFactor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    const Image* emissive = nullptr;
    GltfWrap emissiveWrapS = GltfWrap::Repeat, emissiveWrapT = GltfWrap::Repeat;
    float emissiveFactor[3] = {0.0f, 0.0f, 0.0f};
    bool cutout = false;                   // alpha MASK or BLEND
    float alphaCutoff = 0.5f;
    std::vector<PaletteEntry> palette;     // non-empty before voxelizing
};

struct SoupTriangle {
    double p[3][3] = {};                   // vertices, voxel units
    float uv[3][2] = {};
    float colour[3][4] = {{1, 1, 1, 1}, {1, 1, 1, 1}, {1, 1, 1, 1}}; // linear vertex colour
    uint32_t group = 0;                    // index into TriangleSoup::groups
    bool closed = false;                   // set by markClosed
};

struct TriangleSoup {
    std::vector<SoupGroup> groups;
    std::vector<SoupTriangle> triangles;
};

void markClosed(TriangleSoup& soup);

enum class Fill : uint8_t { Shell, Solid };

struct VoxelizeSettings {
    Fill fill = Fill::Solid;
    double shellDepth = 3.0;      // voxels of interior kept under the surface; 0 = all
    double sampleSpacing = 0.4;   // voxels (< 0.5 so every crossed voxel is sampled)
    double cutoutCoverage = 0.4;  // opaque fraction a voxel needs on cutout surfaces
    bool storeNormals = true;
};

struct VoxelOut {
    ivec3 p{};
    voxel::VoxelAttr attr{};
};

// One colour sample, for building palettes (content/model.hpp): every opaque sample of the
// soup's triangles taken with spacing `spacing` (the sampling grid above with h = spacing),
// in (triangle, i, j) order, as (group, sRGB base colour, linear emission). Degenerate
// triangles (above) are skipped; output stops after kMaxColourSamples samples.
inline constexpr double kVoxelizeMaxCoord = 16777216.0;
inline constexpr size_t kMaxColourSamples = size_t(1) << 26;

struct ColourSample {
    uint32_t group = 0;
    Rgb8 base;
    float emission[3] = {0.0f, 0.0f, 0.0f};
};
void sampleColours(const TriangleSoup& soup, double spacing, std::vector<ColourSample>& out);

class Voxelizer {
public:
    // Keeps a reference to `soup` (must outlive the Voxelizer and not change; markClosed and
    // every group's palette done before). Builds the line acceleration (2D bins of the closed
    // triangles' projections per axis, cell size settings-independent, 64 voxels).
    Voxelizer(const TriangleSoup& soup, const VoxelizeSettings& settings);

    ivec3 boundsMin() const { return m_min; } // floor(vertex min) - 1
    ivec3 boundsMax() const { return m_max; } // floor(vertex max) + 2 (exclusive)
    bool empty() const { return m_empty; }    // no non-degenerate triangle

    // Every non-empty voxel of [wMin, wMax), appended to `out` in (z, y, x) order. Cost: the
    // samples of triangles near the window plus the lines through the window.
    void voxelize(ivec3 wMin, ivec3 wMax, std::vector<VoxelOut>& out) const;
    // The same output (identical bytes, same order) computed with up to `threads` threads
    // (0 = std::thread::hardware_concurrency()); for whole models (parts, resident builds).
    void voxelize(ivec3 wMin, ivec3 wMax, std::vector<VoxelOut>& out, uint32_t threads) const;
    // The same written into `tree` at tree voxel = voxel + offset (voxels outside the tree are
    // skipped); returns the number of voxels written.
    uint64_t voxelizeInto(ivec3 wMin, ivec3 wMax, ivec3 offset, voxel::VoxelTree& tree) const;
    // Cheap emptiness test (M13d): false only if [wMin, wMax) certainly holds no voxel. With
    // Fill::Shell, or Fill::Solid and shellDepth > 0, a voxel needs a non-degenerate triangle
    // within d = ceil(shellDepth) + 2 voxels (a surface voxel holds a sample of one; a kept
    // interior voxel has a crossing within shellDepth along an axis), so the answer is false
    // when no such triangle overlaps the window grown by d on every side (a conservative
    // triangle/box overlap test). With Fill::Solid and shellDepth 0 (deep interiors), false
    // only when the window misses [boundsMin, boundsMax). Thread-safe; cost ~ the triangles
    // near the window (the existing grid index), no sampling.
    bool mayHaveVoxels(ivec3 wMin, ivec3 wMax) const;

private:
    const TriangleSoup& m_soup;
    VoxelizeSettings m_settings;
    ivec3 m_min{}, m_max{};
    bool m_empty = true;
    // Implementation data (bins etc.) lives behind this pointer.
    struct Accel;
    std::shared_ptr<const Accel> m_accel;
};

} // namespace tv::content
