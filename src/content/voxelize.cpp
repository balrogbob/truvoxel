#include "content/voxelize.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

#include "content/materials.hpp"
#include "voxel/tree.hpp"

namespace tv::content {

namespace voxelize_detail {

// Per-soup acceleration: spatial indices over the triangles, plus palettes.
struct Impl {
    const TriangleSoup* soup = nullptr;
    VoxelizeSettings settings;
    // (3D cell of 64 voxels, triangle) for every non-degenerate triangle, sorted.
    std::vector<std::pair<uint64_t, uint32_t>> grid;
    // (2D cell over the (u, v) plane of axis a, triangle) for closed triangles, sorted.
    std::vector<std::pair<uint64_t, uint32_t>> bins[3];
    std::vector<std::vector<Rgb8>> palette; // per group
    uint64_t serial = 0;                    // unique per Voxelizer (keys the per-thread caches)
};

} // namespace voxelize_detail

namespace {

using voxelize_detail::Impl;
using Entry = std::pair<uint64_t, uint32_t>;
using V3 = std::array<double, 3>;

constexpr int64_t kBlock = 64;           // blocks are aligned to multiples of this
constexpr int64_t kRegion = kBlock + 2;  // a block plus a one-voxel margin on each side
constexpr int64_t kRegionArea = kRegion * kRegion;
constexpr double kNudge = 1e-3;          // the sample nudge and the inward offset of its voxel
constexpr double kClipPad = 0.01;        // slack for the conservative row clipping
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kDegenerate = 1e-12;

int64_t floorDiv(int64_t a, int64_t b) { // b > 0
    int64_t q = a / b;
    if (a % b != 0 && a < 0) --q;
    return q;
}

V3 v3sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double v3dot(const V3& a, const V3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V3 v3cross(const V3& a, const V3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
double v3len(const V3& a) { return std::sqrt(v3dot(a, a)); }

V3 corner(const SoupTriangle& t, int k) {
    return {t.p[k][0], t.p[k][1], t.p[k][2]};
}

// Degenerate (header): a vanishing cross product, or any vertex coordinate that is non-finite
// or beyond kVoxelizeMaxCoord (checked first, so the cross product below never sees them).
bool isDegenerate(const SoupTriangle& t) {
    for (int k = 0; k < 3; ++k)
        for (int c = 0; c < 3; ++c) {
            const double x = t.p[k][c];
            if (!(std::fabs(x) <= kVoxelizeMaxCoord)) return true; // also NaN and infinity
        }
    const V3 p0 = corner(t, 0), p1 = corner(t, 1), p2 = corner(t, 2);
    return !(v3len(v3cross(v3sub(p1, p0), v3sub(p2, p0))) > kDegenerate); // also NaN
}

const std::array<float, 256>& srgbTable() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) t[size_t(i)] = srgbToLinear(uint8_t(i));
        return t;
    }();
    return table;
}

// Direct-mapped cache of nearestColour results, keyed by (group, packed sRGB). Valid for one
// Impl (its serial); a miss is the exact search.
struct NearestCache {
    struct Slot {
        uint64_t key = ~uint64_t(0);
        uint32_t idx = 0;
    };
    std::array<Slot, 4096> slot{};
};

// linearToSrgb8 (content/materials.cpp) by search. The function is non-decreasing in x, so its
// value at x > 0 is the number of k in [1, 255] with x >= thr[k], where thr[k] is the least float
// whose value is >= k (found once, by bisection on the float bit patterns in [0, 1]). NaN and
// x <= 0 give 0, as in the original. Identical to linearToSrgb8 for every float (tests check).
const std::array<float, 255>& srgbThresholds() {
    static const std::array<float, 255> thr = [] {
        std::array<float, 255> t{};
        for (int k = 1; k <= 255; ++k) {
            uint32_t lo = 0, hi = std::bit_cast<uint32_t>(1.0f); // value(lo) < k <= value(hi)
            while (lo < hi) {
                const uint32_t mid = lo + (hi - lo) / 2;
                if (linearToSrgb8(std::bit_cast<float>(mid)) >= k) hi = mid;
                else lo = mid + 1;
            }
            t[size_t(k - 1)] = std::bit_cast<float>(lo);
        }
        return t;
    }();
    return thr;
}

uint8_t linearToSrgb8Fast(float x) {
    if (!(x > 0.0f)) return 0;
    const auto& thr = srgbThresholds();
    return uint8_t(std::upper_bound(thr.begin(), thr.end(), x) - thr.begin());
}

// The nearest palette entry of group g to c, through the per-thread cache.
uint32_t nearestCached(NearestCache& cache, const Impl& I, uint32_t g, Rgb8 c) {
    const uint64_t key = (uint64_t(g) << 24) | (uint64_t(c.r) << 16) | (uint64_t(c.g) << 8) | c.b;
    NearestCache::Slot& s = cache.slot[(key * 0x9E3779B97F4A7C15ull) >> 52];
    if (s.key == key) return s.idx;
    s.key = key;
    s.idx = nearestColour(I.palette[g], c);
    return s.idx;
}

// Texture coordinate wrapping (glTF sampler modes), NaN-safe.
double wrapUv(double x, GltfWrap mode) {
    switch (mode) {
    case GltfWrap::Clamp:
        if (!(x > 0.0)) return 0.0;
        return x > 1.0 ? 1.0 : x;
    case GltfWrap::Mirror: {
        const double f = x - 2.0 * std::floor(x / 2.0);
        if (!(f >= 0.0)) return 0.0;
        return f > 1.0 ? 2.0 - f : f;
    }
    case GltfWrap::Repeat:
    default: {
        const double f = x - std::floor(x);
        return (f >= 0.0 && f < 1.0) ? f : 0.0;
    }
    }
}

// Nearest texel at (u, v) as RGBA bytes; white when there is no image.
void texelAt(const Image* img, GltfWrap ws, GltfWrap wt, double u, double v, uint8_t out[4]) {
    if (img == nullptr || img->empty()) {
        std::memset(out, 255, 4);
        return;
    }
    const double uu = wrapUv(u, ws), vv = wrapUv(v, wt);
    const int64_t w = img->width, h = img->height;
    int64_t x = int64_t(std::floor(uu * double(w)));
    int64_t y = int64_t(std::floor(vv * double(h)));
    x = std::clamp<int64_t>(x, 0, w - 1);
    y = std::clamp<int64_t>(y, 0, h - 1);
    std::memcpy(out, img->texel(uint32_t(x), uint32_t(y)), 4);
}

// Linear base colour and alpha of a point with texture coordinates (u, v) and linear vertex
// colour col: base = srgbToLinear(texel.rgb) * baseColorFactor.rgb * col.rgb.
void baseColour(const SoupGroup& g, double u, double v, const double col[4], float base[3],
                float& alpha) {
    uint8_t t[4];
    texelAt(g.baseColor, g.wrapS, g.wrapT, u, v, t);
    const auto& lin = srgbTable();
    for (int c = 0; c < 3; ++c)
        base[c] = lin[t[c]] * g.baseColorFactor[c] * float(col[c]);
    alpha = float(t[3]) / 255.0f * g.baseColorFactor[3] * float(col[3]);
}

// Linear emission of a sample: emissive texel (or 1) times the group's emissiveFactor.
void emissionAt(const SoupGroup& g, double u, double v, float out[3]) {
    float lin[3] = {1.0f, 1.0f, 1.0f};
    if (g.emissive != nullptr) {
        uint8_t t[4];
        texelAt(g.emissive, g.emissiveWrapS, g.emissiveWrapT, u, v, t);
        for (int c = 0; c < 3; ++c) lin[c] = srgbTable()[t[c]];
    }
    for (int c = 0; c < 3; ++c) out[c] = lin[c] * g.emissiveFactor[c];
}

// Parameter interval [t0, t1] (in/out) of P + t D lying within [lo, hi] on every axis.
bool clipSegment(const V3& P, const V3& D, const double lo[3], const double hi[3], double& t0,
                 double& t1) {
    for (int c = 0; c < 3; ++c) {
        if (D[c] == 0.0) {
            if (P[c] < lo[c] || P[c] > hi[c]) return false;
            continue;
        }
        double a = (lo[c] - P[c]) / D[c];
        double b = (hi[c] - P[c]) / D[c];
        if (a > b) std::swap(a, b);
        t0 = std::max(t0, a);
        t1 = std::min(t1, b);
        if (t0 > t1) return false;
    }
    return true;
}

// Floor / ceil of a parameter-space index, clamped to [-1, n + 1] so the cast is safe.
int64_t jFloor(double x, int64_t n) {
    double d = std::floor(x);
    if (!(d > -1.0)) d = -1.0;
    if (d > double(n) + 1.0) d = double(n) + 1.0;
    return int64_t(d);
}
int64_t jCeil(double x, int64_t n) {
    double d = std::ceil(x);
    if (!(d > -1.0)) d = -1.0;
    if (d > double(n) + 1.0) d = double(n) + 1.0;
    return int64_t(d);
}

struct SampleInfo {
    int64_t vox[3];
    V3 n;
    double level;
    double uu, vv;
    float base[3];
    uint32_t group;
    int face;
    bool opaque;
};

// A convex polygon of at most 16 vertices (a triangle clipped by the six box planes has <= 9).
// `overflow` is set if rounding ever produced more: callers then fall back to a conservative answer.
struct Poly {
    static constexpr int kCap = 16;
    V3 v[kCap];
    int n = 0;
    bool overflow = false;
    void push(const V3& p) {
        if (n < kCap) v[n++] = p;
        else overflow = true;
    }
};

// The part of the convex polygon `in` with p[c] >= bound (keepAbove) or p[c] <= bound.
Poly clipPoly(const Poly& in, int c, double bound, bool keepAbove) {
    Poly out;
    out.overflow = in.overflow;
    for (int k = 0; k < in.n; ++k) {
        const V3& a = in.v[k];
        const V3& b = in.v[(k + 1) % in.n];
        const double fa = keepAbove ? a[size_t(c)] - bound : bound - a[size_t(c)];
        const double fb = keepAbove ? b[size_t(c)] - bound : bound - b[size_t(c)];
        if (fa >= 0.0) out.push(a);
        if ((fa >= 0.0) != (fb >= 0.0)) {
            const double f = fa / (fa - fb);
            out.push(V3{a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]), a[2] + f * (b[2] - a[2])});
        }
    }
    return out;
}

// Rows i0..i1 (s = i / nb) of the sampling grid of triangle ABC that can hold a sample inside
// the padded box [lo, hi]; false when no row can. Unfolded samples (s + t <= 1) are points of
// the triangle, so their s values lie in the s range of the triangle clipped to the box (the
// clipped polygon's vertices, mapped to (s, t) by the affine inverse). Folded samples (s + t > 1)
// normalise onto the edge BC at u in [1 - s, 1 / (1 + s)]: BC's clip to the box, [u0, u1] when
// haveFold, bounds the rows that fold into it. One row of margin each side; the exact in-box
// test of every sample still decides.
bool clipRows(const V3& A, const V3& B, const V3& C, const V3& nrm, int64_t nb, const double lo[3],
              const double hi[3], bool haveFold, double u0, double u1, int64_t& i0, int64_t& i1) {
    Poly q;
    q.n = 3;
    q.v[0] = A;
    q.v[1] = B;
    q.v[2] = C;
    for (int c = 0; c < 3 && q.n > 0; ++c) {
        q = clipPoly(q, c, lo[c], true);
        if (q.n > 0) q = clipPoly(q, c, hi[c], false);
    }
    const V3 D1 = v3sub(C, A);
    const double nn = v3dot(nrm, nrm);
    bool have = false;
    if (q.overflow) { // not reachable for a convex polygon in exact arithmetic: keep every row
        i0 = 0;
        i1 = nb;
        return true;
    }
    if (q.n > 0) {
        double sMin = kInf, sMax = -kInf;
        for (int k = 0; k < q.n; ++k) {
            // q - A = s (B - A) + t (C - A); crossing with (C - A) leaves s nrm.
            const double s = v3dot(v3cross(v3sub(q.v[k], A), D1), nrm) / nn;
            sMin = std::min(sMin, s);
            sMax = std::max(sMax, s);
        }
        const double nbd = double(nb);
        i0 = std::max<int64_t>(0, jFloor(sMin * nbd, nb) - 1);
        i1 = std::min<int64_t>(nb, jCeil(sMax * nbd, nb) + 1);
        have = i0 <= i1;
    }
    if (haveFold) {
        const double sLo = std::max(0.0, 1.0 - u1);
        const double sHi = std::min(1.0, u0 > 0.0 ? 1.0 / u0 - 1.0 : 1.0);
        if (sLo <= sHi) {
            const double nbd = double(nb);
            const int64_t f0 = std::max<int64_t>(0, jFloor(sLo * nbd, nb) - 1);
            const int64_t f1 = std::min<int64_t>(nb, jCeil(sHi * nbd, nb) + 1);
            if (!have) {
                i0 = f0;
                i1 = f1;
                have = f0 <= f1;
            } else {
                i0 = std::min(i0, f0);
                i1 = std::max(i1, f1);
            }
        }
    }
    return have;
}

// Calls fn(SampleInfo) for every sample of triangle ti (in (i, j) order), following the
// sampling rules of the header; fn returns false to stop. With rmin/rmax (a voxel box
// [rmin, rmax)) only samples whose voxel lies in the box are reported: rows that cannot reach
// the box are skipped (clipRows), the columns of each row are bounded by clipping, and each
// evaluated sample is still tested exactly.
template <class Fn>
void forEachSample(const TriangleSoup& soup, uint32_t ti, double h, const int64_t* rmin,
                   const int64_t* rmax, Fn&& fn) {
    const SoupTriangle& T = soup.triangles[ti];
    const SoupGroup& G = soup.groups[T.group];
    const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
    if (isDegenerate(T)) return;

    double L[3];
    for (int i = 0; i < 3; ++i) L[i] = v3len(v3sub(P[(i + 1) % 3], P[(i + 2) % 3]));
    int k = 0;
    for (int i = 1; i < 3; ++i)
        if (L[i] < L[k]) k = i;
    const int ia = (k + 1) % 3, ib = (k + 2) % 3, ic = k;
    const V3 A = P[ia], B = P[ib], C = P[ic];
    double uvA[2] = {T.uv[ia][0], T.uv[ia][1]};
    double uvB[2] = {T.uv[ib][0], T.uv[ib][1]};
    double uvC[2] = {T.uv[ic][0], T.uv[ic][1]};
    double colA[4], colB[4], colC[4];
    for (int q = 0; q < 4; ++q) {
        colA[q] = T.colour[ia][q];
        colB[q] = T.colour[ib][q];
        colC[q] = T.colour[ic][q];
    }
    const V3 nrm = v3cross(v3sub(B, A), v3sub(C, A));
    const double nl = v3len(nrm);
    const V3 n = {nrm[0] / nl, nrm[1] / nl, nrm[2] / nl};
    const int64_t nb = std::max<int64_t>(1, int64_t(std::ceil(v3len(v3sub(B, A)) / h)));
    const int64_t nc = std::max<int64_t>(1, int64_t(std::ceil(v3len(v3sub(C, A)) / h)));
    const V3 g = {(A[0] + B[0] + C[0]) / 3.0, (A[1] + B[1] + C[1]) / 3.0,
                  (A[2] + B[2] + C[2]) / 3.0};

    const bool clip = rmin != nullptr;
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    int64_t i0 = 0, i1 = nb;
    double u0 = 0.0, u1 = 1.0; // BC inside the box: folded samples have u in [u0, u1]
    bool haveFold = true;
    if (clip) {
        for (int c = 0; c < 3; ++c) {
            lo[c] = double(rmin[c]) - kClipPad;
            hi[c] = double(rmax[c]) + kClipPad;
            const double tmin = std::min({A[c], B[c], C[c]});
            const double tmax = std::max({A[c], B[c], C[c]});
            if (tmax < lo[c] || tmin > hi[c]) return;
        }
        haveFold = clipSegment(B, v3sub(C, B), lo, hi, u0, u1);
        if (!clipRows(A, B, C, nrm, nb, lo, hi, haveFold, u0, u1, i0, i1)) return;
    }
    const V3 D1 = v3sub(C, A); // part of a row with s + t <= 1 runs along D1

    for (int64_t i = i0; i <= i1; ++i) {
        const double s = double(i) / double(nb);
        int64_t jlo = 0, jhi = nc;
        if (clip) {
            const V3 X0 = {A[0] + s * (B[0] - A[0]), A[1] + s * (B[1] - A[1]),
                           A[2] + s * (B[2] - A[2])};
            bool any = false;
            int64_t loJ = 0, hiJ = -1;
            double t0 = 0.0, t1 = 1.0 - s;
            if (clipSegment(X0, D1, lo, hi, t0, t1)) {
                any = true;
                loJ = jFloor(t0 * double(nc), nc) - 1;
                hiJ = jCeil(t1 * double(nc), nc) + 1;
            }
            // Folded samples need s > 0 (t <= 1 never folds at s = 0). With t = s tt / (1 - tt)
            // for tt in [u0, u1], the row's folded columns are the t range of that interval.
            if (haveFold && s > 0.0) {
                const double tL = u0 < 1.0 ? s * u0 / (1.0 - u0) : kInf;
                if (tL < kInf) {
                    const double tH = u1 < 1.0 ? s * u1 / (1.0 - u1) : kInf;
                    const int64_t a2 = jFloor(tL * double(nc), nc) - 1;
                    const int64_t b2 = tH < kInf ? jCeil(tH * double(nc), nc) + 1 : nc;
                    if (!any) {
                        loJ = a2;
                        hiJ = b2;
                    } else {
                        loJ = std::min(loJ, a2);
                        hiJ = std::max(hiJ, b2);
                    }
                    any = true;
                }
            }
            if (!any) continue;
            jlo = std::max<int64_t>(0, loJ);
            jhi = std::min<int64_t>(nc, hiJ);
            if (jlo > jhi) continue;
        }
        for (int64_t j = jlo; j <= jhi; ++j) {
            const double t = double(j) / double(nc);
            double ss = s, tt = t;
            if (s + t > 1.0) {
                const double sum = s + t;
                ss = s / sum;
                tt = t / sum;
            }
            V3 p = {A[0] + ss * (B[0] - A[0]) + tt * (C[0] - A[0]),
                    A[1] + ss * (B[1] - A[1]) + tt * (C[1] - A[1]),
                    A[2] + ss * (B[2] - A[2]) + tt * (C[2] - A[2])};
            const double uu = uvA[0] + ss * (uvB[0] - uvA[0]) + tt * (uvC[0] - uvA[0]);
            const double vv = uvA[1] + ss * (uvB[1] - uvA[1]) + tt * (uvC[1] - uvA[1]);
            double col[4];
            for (int q = 0; q < 4; ++q)
                col[q] = colA[q] + ss * (colB[q] - colA[q]) + tt * (colC[q] - colA[q]);
            // Nudge toward the centroid: at most kNudge, and never past it.
            const V3 d = v3sub(g, p);
            const double l = v3len(d);
            const double f = std::min(l, kNudge) / std::max(l, 1e-9);
            for (int c = 0; c < 3; ++c) p[c] += d[c] * f;

            SampleInfo info;
            for (int c = 0; c < 3; ++c) info.vox[c] = int64_t(std::floor(p[c] - n[c] * kNudge));
            if (clip) {
                bool inside = true;
                for (int c = 0; c < 3; ++c)
                    if (info.vox[c] < rmin[c] || info.vox[c] >= rmax[c]) inside = false;
                if (!inside) continue;
            }
            int a = 0;
            for (int c = 1; c < 3; ++c)
                if (std::fabs(n[c]) > std::fabs(n[a])) a = c;
            const bool neg = n[a] < 0.0;
            info.n = n;
            info.face = 2 * a + (neg ? 1 : 0);
            info.level = neg ? -p[a] : p[a];
            info.uu = uu;
            info.vv = vv;
            info.group = T.group;
            float alpha = 1.0f;
            baseColour(G, uu, vv, col, info.base, alpha);
            info.opaque = !G.cutout || alpha >= G.alphaCutoff;
            if (!fn(info)) return;
        }
    }
}

// Inside test of the projection (u, v) of triangle P for the point (cu, cv), with the edge rule
// of the header (o = sign of the normal's a component).
bool insideTri(const V3* P, int a, double cu, double cv, int o) {
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    const double od = double(o);
    for (int k = 0; k < 3; ++k) {
        const V3& e0 = P[k];
        const V3& e1 = P[(k + 1) % 3];
        const bool e0First = e0[u] < e1[u] || (e0[u] == e1[u] && e0[v] <= e1[v]);
        const V3& lo = e0First ? e0 : e1;
        const V3& hi = e0First ? e1 : e0;
        const double E = (hi[u] - lo[u]) * (cv - lo[v]) - (hi[v] - lo[v]) * (cu - lo[u]);
        const double e = e0First ? E : -E;
        const double du = (e1[u] - e0[u]) * od;
        const double dv = (e1[v] - e0[v]) * od;
        const bool ok = e * od > 0.0 || (e == 0.0 && (dv < 0.0 || (dv == 0.0 && du > 0.0)));
        if (!ok) return false;
    }
    return true;
}

// Barycentric weights of (cu, cv) in the (u, v) projection of triangle T.
void barycentric(const SoupTriangle& T, int u, int v, double cu, double cv, double w[3]) {
    const double p0u = T.p[0][u], p0v = T.p[0][v];
    const double p1u = T.p[1][u], p1v = T.p[1][v];
    const double p2u = T.p[2][u], p2v = T.p[2][v];
    const double D = (p1u - p0u) * (p2v - p0v) - (p1v - p0v) * (p2u - p0u);
    w[1] = ((cu - p0u) * (p2v - p0v) - (cv - p0v) * (p2u - p0u)) / D;
    w[2] = ((p1u - p0u) * (cv - p0v) - (p1v - p0v) * (cu - p0u)) / D;
    w[0] = 1.0 - w[1] - w[2];
}

uint64_t key3(int64_t x, int64_t y, int64_t z) {
    constexpr int64_t bias = int64_t(1) << 20;
    return (uint64_t(x + bias) << 42) | (uint64_t(y + bias) << 21) | uint64_t(z + bias);
}
uint64_t key2(int64_t u, int64_t v) {
    constexpr int64_t bias = int64_t(1) << 31;
    return (uint64_t(u + bias) << 32) | uint64_t(uint32_t(v + bias));
}

void gatherKey(const std::vector<Entry>& idx, uint64_t key, std::vector<uint32_t>& out) {
    auto it = std::lower_bound(idx.begin(), idx.end(), key,
                               [](const Entry& e, uint64_t k) { return e.first < k; });
    for (; it != idx.end() && it->first == key; ++it) out.push_back(it->second);
}

// Triangles of the 3D cells covering the voxel box [x0, x1] x [y0, y1] x [z0, z1] (inclusive).
void gather3(const std::vector<Entry>& idx, int64_t x0, int64_t x1, int64_t y0, int64_t y1,
             int64_t z0, int64_t z1, std::vector<uint32_t>& out) {
    for (int64_t cz = floorDiv(z0, kBlock); cz <= floorDiv(z1, kBlock); ++cz)
        for (int64_t cy = floorDiv(y0, kBlock); cy <= floorDiv(y1, kBlock); ++cy)
            for (int64_t cx = floorDiv(x0, kBlock); cx <= floorDiv(x1, kBlock); ++cx)
                gatherKey(idx, key3(cx, cy, cz), out);
}
void gather2(const std::vector<Entry>& idx, int64_t u0, int64_t u1, int64_t v0, int64_t v1,
             std::vector<uint32_t>& out) {
    for (int64_t cv = floorDiv(v0, kBlock); cv <= floorDiv(v1, kBlock); ++cv)
        for (int64_t cu = floorDiv(u0, kBlock); cu <= floorDiv(u1, kBlock); ++cu)
            gatherKey(idx, key2(cu, cv), out);
}

void sortUnique(std::vector<uint32_t>& v) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
}

// The same in two dimensions: does the projected triangle P2 meet the rectangle [lo, hi]?
bool triRectOverlap(const double P2[3][2], const double lo[2], const double hi[2]) {
    const double cu = 0.5 * (lo[0] + hi[0]), cv = 0.5 * (lo[1] + hi[1]);
    const double hu = 0.5 * (hi[0] - lo[0]), hv = 0.5 * (hi[1] - lo[1]);
    double v[3][2];
    for (int k = 0; k < 3; ++k) {
        v[k][0] = P2[k][0] - cu;
        v[k][1] = P2[k][1] - cv;
    }
    if (std::min({v[0][0], v[1][0], v[2][0]}) > hu || std::max({v[0][0], v[1][0], v[2][0]}) < -hu)
        return false;
    if (std::min({v[0][1], v[1][1], v[2][1]}) > hv || std::max({v[0][1], v[1][1], v[2][1]}) < -hv)
        return false;
    for (int k = 0; k < 3; ++k) { // triangle edge normals
        const int q = (k + 1) % 3;
        const double nu = -(v[q][1] - v[k][1]), nv = v[q][0] - v[k][0];
        const double p0 = nu * v[0][0] + nv * v[0][1];
        const double p1 = nu * v[1][0] + nv * v[1][1];
        const double p2 = nu * v[2][0] + nv * v[2][1];
        const double r = hu * std::fabs(nu) + hv * std::fabs(nv);
        if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
    }
    return true;
}

// Registers each non-degenerate triangle in the 64-voxel cells its padded box meets. A sample of
// cell C has its voxel in C, so its point lies in C's box grown by kNudge-sized slack; the padding
// kClipPad covers that. The triangle is projected along its dominant normal axis a: the (u, v)
// cells its projection meets (2D separating-axis test) give the a range, the plane's values over
// the padded rectangle's corners (a superset of the triangle's points in it). Closed triangles
// are also registered per axis in the 2D cells of their projection (the line bins).
void buildIndex(Impl& I, const TriangleSoup& soup) {
    for (uint32_t t = 0; t < soup.triangles.size(); ++t) {
        const SoupTriangle& T = soup.triangles[t];
        if (isDegenerate(T)) continue;
        const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
        const V3 nrm = v3cross(v3sub(P[1], P[0]), v3sub(P[2], P[0]));
        int a = 0;
        for (int c = 1; c < 3; ++c)
            if (std::fabs(nrm[size_t(c)]) > std::fabs(nrm[size_t(a)])) a = c;
        double mn[3] = {kInf, kInf, kInf}, mx[3] = {-kInf, -kInf, -kInf};
        for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c) {
                mn[c] = std::min(mn[c], T.p[k][c]);
                mx[c] = std::max(mx[c], T.p[k][c]);
            }
        int64_t lo[3], hi[3];
        for (int c = 0; c < 3; ++c) {
            lo[c] = int64_t(std::floor(mn[c])) - 2;
            hi[c] = int64_t(std::floor(mx[c])) + 2;
        }
        {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            const double P2[3][2] = {{P[0][u], P[0][v]}, {P[1][u], P[1][v]}, {P[2][u], P[2][v]}};
            for (int64_t cv = floorDiv(lo[v], kBlock); cv <= floorDiv(hi[v], kBlock); ++cv)
                for (int64_t cu = floorDiv(lo[u], kBlock); cu <= floorDiv(hi[u], kBlock); ++cu) {
                    const double rl[2] = {double(cu * kBlock) - kClipPad,
                                          double(cv * kBlock) - kClipPad};
                    const double rh[2] = {double((cu + 1) * kBlock) + kClipPad,
                                          double((cv + 1) * kBlock) + kClipPad};
                    if (!triRectOverlap(P2, rl, rh)) continue;
                    double amin = kInf, amax = -kInf;
                    for (int cr = 0; cr < 4; ++cr) {
                        const double pu = (cr & 1) ? rh[0] : rl[0];
                        const double pv = (cr & 2) ? rh[1] : rl[1];
                        const double pa = P[0][a] - (nrm[u] * (pu - P[0][u]) + nrm[v] * (pv - P[0][v])) / nrm[a];
                        amin = std::min(amin, pa);
                        amax = std::max(amax, pa);
                    }
                    const int64_t ca0 = floorDiv(int64_t(std::floor(amin - kClipPad)), kBlock);
                    const int64_t ca1 = floorDiv(int64_t(std::floor(amax + kClipPad)), kBlock);
                    for (int64_t ca = ca0; ca <= ca1; ++ca) {
                        int64_t cell[3];
                        cell[a] = ca;
                        cell[u] = cu;
                        cell[v] = cv;
                        I.grid.emplace_back(key3(cell[0], cell[1], cell[2]), t);
                    }
                }
        }
        if (!T.closed) continue;
        for (int a2 = 0; a2 < 3; ++a2) {
            const int u = (a2 + 1) % 3, v = (a2 + 2) % 3;
            const double P2[3][2] = {{P[0][u], P[0][v]}, {P[1][u], P[1][v]}, {P[2][u], P[2][v]}};
            for (int64_t cv = floorDiv(lo[v], kBlock); cv <= floorDiv(hi[v], kBlock); ++cv)
                for (int64_t cu = floorDiv(lo[u], kBlock); cu <= floorDiv(hi[u], kBlock); ++cu) {
                    const double rl[2] = {double(cu * kBlock) - kClipPad,
                                          double(cv * kBlock) - kClipPad};
                    const double rh[2] = {double((cu + 1) * kBlock) + kClipPad,
                                          double((cv + 1) * kBlock) + kClipPad};
                    if (triRectOverlap(P2, rl, rh)) I.bins[a2].emplace_back(key2(cu, cv), t);
                }
        }
    }
    auto cmp = [](const Entry& p, const Entry& q) {
        return p.first != q.first ? p.first < q.first : p.second < q.second;
    };
    std::sort(I.grid.begin(), I.grid.end(), cmp);
    for (auto& b : I.bins) std::sort(b.begin(), b.end(), cmp);
}

// One sample inside a block's region.
struct SampleRec {
    uint32_t key = 0;  // region-local voxel key
    uint32_t group = 0;
    uint8_t face = 0;
    bool opaque = false;
    float base[3] = {0, 0, 0};
    V3 n = {0, 0, 0};
    double level = 0;
};

// A line crossing (closed triangle, along the axis of its Lines set).
struct Crossing {
    double x;
    uint32_t tri;
    int32_t o;     // sign of the normal's component along the axis
    uint32_t line; // region-local line index
};

// Crossings of one axis, sorted by (line, x, tri).
struct Lines {
    std::vector<Crossing> cr;
    std::vector<uint32_t> start; // kRegionArea + 1
    std::vector<int32_t> pref;   // pref[k] = sum over cr[0..k) of -o
};

// A surface voxel of this block: its region key and its slot (see computeBlock).
struct SurfRec {
    uint32_t key;
    uint32_t slot;
};

constexpr size_t kRegionVol = size_t(kRegion) * size_t(kRegion) * size_t(kRegion);

// Reused across the blocks of one voxelize call and across calls on the same thread (see
// Voxelizer::voxelize). The per-voxel arrays are stamped with the block number instead of being
// cleared.
struct Scratch {
    uint64_t owner = 0; // serial of the Impl the nearest cache belongs to
    NearestCache near;
    std::vector<VoxelOut> sortTmp;   // the sort's second buffer
    std::vector<size_t> sortCount;   // its counting-sort buckets
    uint32_t stamp = 0;
    std::vector<uint32_t> stampSlot, slotOf;  // per region voxel: slot of this block
    std::vector<uint32_t> stampS;             // surface voxel of this block when == stamp
    std::vector<uint32_t> stampI;             // kept interior voxel of this block when == stamp
    std::vector<uint32_t> stampC;             // shell candidate already checked when == stamp
    std::vector<uint32_t> tris;
    std::vector<SampleRec> samples;
    std::vector<uint32_t> sampleSlot;
    std::vector<uint32_t> slotKey, slotTotal, slotOpq;
    std::vector<double> slotTop;              // 6 per slot: top level per face
    std::vector<uint32_t> slotOff, slotIdx, pos;
    std::vector<SurfRec> surf;
    std::vector<uint32_t> interior;
    std::vector<Crossing> raw;
    std::vector<std::pair<uint32_t, uint32_t>> gcount;
    Lines lines[3];
};

// Builds the sorted crossing list of axis a for the region's lines.
void buildLines(const Impl& I, int a, const int64_t R0[3], Scratch& sc) {
    const TriangleSoup& soup = *I.soup;
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    sc.tris.clear();
    gather2(I.bins[a], R0[u] - 2, R0[u] + kRegion + 2, R0[v] - 2, R0[v] + kRegion + 2, sc.tris);
    sortUnique(sc.tris);
    sc.raw.clear();
    for (uint32_t ti : sc.tris) {
        const SoupTriangle& T = soup.triangles[ti];
        const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
        const V3 n = v3cross(v3sub(P[1], P[0]), v3sub(P[2], P[0]));
        const double na = n[a];
        if (na == 0.0) continue;
        const int o = na > 0.0 ? 1 : -1;
        double mnu = kInf, mxu = -kInf, mnv = kInf, mxv = -kInf;
        for (int k = 0; k < 3; ++k) {
            mnu = std::min(mnu, P[k][u]);
            mxu = std::max(mxu, P[k][u]);
            mnv = std::min(mnv, P[k][v]);
            mxv = std::max(mxv, P[k][v]);
        }
        const int64_t ul = std::max<int64_t>(0, int64_t(std::floor(mnu - 0.5)) - R0[u] - 1);
        const int64_t uh = std::min<int64_t>(kRegion - 1, int64_t(std::floor(mxu - 0.5)) - R0[u] + 1);
        const int64_t vl = std::max<int64_t>(0, int64_t(std::floor(mnv - 0.5)) - R0[v] - 1);
        const int64_t vh = std::min<int64_t>(kRegion - 1, int64_t(std::floor(mxv - 0.5)) - R0[v] + 1);
        for (int64_t uu = ul; uu <= uh; ++uu) {
            const double cu = double(R0[u] + uu) + 0.5;
            for (int64_t vv = vl; vv <= vh; ++vv) {
                const double cv = double(R0[v] + vv) + 0.5;
                if (!insideTri(P, a, cu, cv, o)) continue;
                const double x = P[0][a] - (n[u] * (cu - P[0][u]) + n[v] * (cv - P[0][v])) / na;
                sc.raw.push_back(Crossing{x, ti, o, uint32_t(uu * kRegion + vv)});
            }
        }
    }
    // Counting sort by line, then (x, tri) within each line (a line has few crossings).
    Lines& out = sc.lines[a];
    out.start.assign(size_t(kRegionArea) + 1, 0);
    for (const Crossing& c : sc.raw) ++out.start[c.line + 1];
    for (size_t l = 0; l < size_t(kRegionArea); ++l) out.start[l + 1] += out.start[l];
    out.cr.resize(sc.raw.size());
    {
        std::vector<uint32_t>& pos = sc.pos;
        pos.assign(out.start.begin(), out.start.end() - 1);
        for (const Crossing& c : sc.raw) out.cr[pos[c.line]++] = c;
    }
    for (size_t l = 0; l < size_t(kRegionArea); ++l)
        if (out.start[l + 1] - out.start[l] > 1)
            std::sort(out.cr.begin() + out.start[l], out.cr.begin() + out.start[l + 1],
                      [](const Crossing& p, const Crossing& q) {
                          if (p.x != q.x) return p.x < q.x;
                          return p.tri < q.tri;
                      });
    out.pref.assign(out.cr.size() + 1, 0);
    for (size_t k = 0; k < out.cr.size(); ++k) out.pref[k + 1] = out.pref[k] - out.cr[k].o;
}

// Index of the first crossing of [s, e) with x >= c.
uint32_t firstAtOrAfter(const std::vector<Crossing>& cr, uint32_t s, uint32_t e, double c) {
    auto it = std::lower_bound(cr.begin() + s, cr.begin() + e, c,
                               [](const Crossing& q, double v) { return q.x < v; });
    return uint32_t(it - cr.begin());
}

// Sum of -o over the crossings of line [s, e) with x < c (the winding number W).
int32_t windingAt(const Lines& X, uint32_t s, uint32_t e, double c) {
    const uint32_t idx = firstAtOrAfter(X.cr, s, e, c);
    return X.pref[idx] - X.pref[s];
}

inline uint32_t keyOf(int64_t l0, int64_t l1, int64_t l2) {
    return uint32_t((l2 * kRegion + l1) * kRegion + l0);
}
inline void decodeKey(uint32_t key, int64_t L[3]) {
    L[0] = key % kRegion;
    L[1] = (key / kRegion) % kRegion;
    L[2] = key / kRegionArea;
}
inline uint32_t lineOf(int a, const int64_t L[3]) {
    return uint32_t(L[(a + 1) % 3] * kRegion + L[(a + 2) % 3]);
}
int64_t clampLocal(double d) {
    if (!(d > 0.0)) return 0;
    if (d > double(kRegion - 1)) return kRegion - 1;
    return int64_t(d);
}

// Computes the voxels of the block with region origin R0 (the block is [R0 + 1, R0 + 65)) that
// fall in the window [W0, W1), appending them to out (unsorted).
//
// Per block: (1) every sample landing in the region, grouped by voxel into slots (stable, so
// the samples of a slot stay in (triangle, i, j) order); (2) a voxel is a surface voxel by its
// slot's counts; (3) the crossings of the three axes through the region's lines; (4) interior
// voxels (kept inside voxels); (5) attributes of the block's surface and interior voxels.
void computeBlock(const Impl& I, const int64_t R0[3], const int64_t W0[3], const int64_t W1[3],
                  Scratch& sc, std::vector<VoxelOut>& out) {
    const TriangleSoup& soup = *I.soup;
    const VoxelizeSettings& S = I.settings;
    const int64_t R1[3] = {R0[0] + kRegion, R0[1] + kRegion, R0[2] + kRegion};
    if (sc.stampS.size() != kRegionVol) {
        sc.stampSlot.assign(kRegionVol, 0);
        sc.slotOf.assign(kRegionVol, 0);
        sc.stampS.assign(kRegionVol, 0);
        sc.stampI.assign(kRegionVol, 0);
        sc.stampC.assign(kRegionVol, 0);
    }
    if (sc.stamp == UINT32_MAX) { // wrap: forget every stamp before reusing the numbers
        for (auto* v : {&sc.stampSlot, &sc.stampS, &sc.stampI, &sc.stampC})
            std::fill(v->begin(), v->end(), 0u);
        sc.stamp = 0;
    }
    const uint32_t stamp = ++sc.stamp;

    // 1. Samples landing in the region.
    sc.tris.clear();
    gather3(I.grid, R0[0] - 1, R1[0] + 1, R0[1] - 1, R1[1] + 1, R0[2] - 1, R1[2] + 1, sc.tris);
    sortUnique(sc.tris);
    sc.samples.clear();
    for (uint32_t ti : sc.tris) {
        forEachSample(soup, ti, S.sampleSpacing, R0, R1, [&](const SampleInfo& s) {
            SampleRec r;
            r.key = keyOf(s.vox[0] - R0[0], s.vox[1] - R0[1], s.vox[2] - R0[2]);
            r.group = s.group;
            r.face = uint8_t(s.face);
            r.opaque = s.opaque;
            r.level = s.level;
            r.n = s.n;
            for (int c = 0; c < 3; ++c) r.base[c] = s.base[c];
            sc.samples.push_back(r);
            return true;
        });
    }

    // 2. Slots: one per voxel holding samples, with its counts and top levels per face.
    const size_t ns = sc.samples.size();
    sc.slotKey.clear();
    sc.slotTotal.clear();
    sc.slotOpq.clear();
    sc.slotTop.clear();
    sc.sampleSlot.resize(ns);
    for (size_t i = 0; i < ns; ++i) {
        const SampleRec& s = sc.samples[i];
        if (sc.stampSlot[s.key] != stamp) {
            sc.stampSlot[s.key] = stamp;
            sc.slotOf[s.key] = uint32_t(sc.slotKey.size());
            sc.slotKey.push_back(s.key);
            sc.slotTotal.push_back(0);
            sc.slotOpq.push_back(0);
            sc.slotTop.insert(sc.slotTop.end(), 6, -kInf);
        }
        const uint32_t sl = sc.slotOf[s.key];
        sc.sampleSlot[i] = sl;
        ++sc.slotTotal[sl];
        if (s.opaque) {
            ++sc.slotOpq[sl];
            double& t = sc.slotTop[size_t(sl) * 6 + size_t(s.face)];
            t = std::max(t, s.level);
        }
    }
    const size_t nslots = sc.slotKey.size();
    sc.surf.clear();
    for (size_t sl = 0; sl < nslots; ++sl) {
        const uint32_t opq = sc.slotOpq[sl];
        if (opq >= 1 && double(opq) >= S.cutoutCoverage * double(sc.slotTotal[sl])) {
            sc.surf.push_back(SurfRec{sc.slotKey[sl], uint32_t(sl)});
            sc.stampS[sc.slotKey[sl]] = stamp;
        }
    }
    // Samples grouped by slot, in sample order inside each slot (counting sort, stable).
    sc.slotOff.assign(nslots + 1, 0);
    for (size_t i = 0; i < ns; ++i) ++sc.slotOff[sc.sampleSlot[i] + 1];
    for (size_t sl = 0; sl < nslots; ++sl) sc.slotOff[sl + 1] += sc.slotOff[sl];
    sc.pos.assign(sc.slotOff.begin(), sc.slotOff.end() - 1);
    sc.slotIdx.resize(ns);
    for (size_t i = 0; i < ns; ++i) sc.slotIdx[sc.pos[sc.sampleSlot[i]]++] = uint32_t(i);

    // 3. Line crossings: only the axes the interior test reads (none for Fill::Shell; the x line
    //    alone for shellDepth 0).
    bool any = ns > 0;
    if (S.fill == Fill::Solid) {
        for (int a = 0; a < 3; ++a) {
            if (a != 0 && S.shellDepth <= 0.0) continue;
            buildLines(I, a, R0, sc);
            any = any || !sc.lines[a].cr.empty();
        }
    }
    if (!any) return;
    const Lines& X0 = sc.lines[0];

    // 4. Interior voxels: inside (W != 0) and kept. Shell depth 0 keeps every inside voxel;
    //    otherwise a voxel is kept when some crossing on one of its axis lines is within
    //    shellDepth of its centre (the header's min over the three distances). Surface voxels
    //    may be listed; they are skipped on output and count as solid.
    sc.interior.clear();
    if (S.fill == Fill::Solid && S.shellDepth <= 0.0) {
        // Every inside voxel: spans (x_m, x_{m+1}] of each x-line with W != 0.
        for (uint32_t l = 0; l < uint32_t(kRegionArea); ++l) {
            const uint32_t s = X0.start[l], e = X0.start[l + 1];
            for (uint32_t m = s; m < e; ++m) {
                const int32_t W = X0.pref[m + 1] - X0.pref[s];
                if (W == 0) continue;
                const double xm = X0.cr[m].x;
                const double xn = m + 1 < e ? X0.cr[m + 1].x : kInf;
                const double base = double(R0[0]) + 0.5;
                const int64_t k0 = clampLocal(std::floor(xm - base) - 1);
                const int64_t k1 = xn < kInf ? clampLocal(std::ceil(xn - base) + 1) : kRegion - 1;
                for (int64_t k = k0; k <= k1; ++k) {
                    const double c = base + double(k);
                    if (!(c > xm && c <= xn)) continue;
                    const uint32_t key = keyOf(k, l / kRegion, l % kRegion);
                    if (sc.stampI[key] == stamp) continue;
                    sc.stampI[key] = stamp;
                    sc.interior.push_back(key);
                }
            }
        }
    } else if (S.fill == Fill::Solid) {
        const double depth = S.shellDepth;
        for (int a = 0; a < 3; ++a) {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            const Lines& X = sc.lines[a];
            for (uint32_t l = 0; l < uint32_t(kRegionArea); ++l) {
                const uint32_t s = X.start[l], e = X.start[l + 1];
                for (uint32_t m = s; m < e; ++m) {
                    const double x = X.cr[m].x;
                    const double base = x - double(R0[a]) - 0.5;
                    // Crossings whose shell range misses the region contribute nothing.
                    if (std::ceil(base + depth) + 1.0 < 0.0 ||
                        std::floor(base - depth) - 1.0 > double(kRegion - 1))
                        continue;
                    const int64_t k0 = clampLocal(std::floor(base - depth) - 1);
                    const int64_t k1 = clampLocal(std::ceil(base + depth) + 1);
                    for (int64_t k = k0; k <= k1; ++k) {
                        // The exact header test for this axis: |x_a - c_a| <= shellDepth.
                        const double c = double(R0[a] + k) + 0.5;
                        if (!(std::fabs(x - c) <= depth)) continue;
                        int64_t L[3];
                        L[a] = k;
                        L[u] = l / kRegion;
                        L[v] = l % kRegion;
                        const uint32_t key = keyOf(L[0], L[1], L[2]);
                        if (sc.stampC[key] == stamp) continue; // checked (other axis or crossing)
                        sc.stampC[key] = stamp;
                        if (sc.stampS[key] == stamp) continue; // surface voxel
                        const double c0 = double(R0[0] + L[0]) + 0.5;
                        const uint32_t l0 = lineOf(0, L);
                        if (windingAt(X0, X0.start[l0], X0.start[l0 + 1], c0) == 0) continue;
                        sc.stampI[key] = stamp;
                        sc.interior.push_back(key);
                    }
                }
            }
        }
    }

    // Solid test of a region voxel: surface, or kept interior.
    auto isSolid = [&](int64_t key) {
        const uint32_t k = uint32_t(key);
        return sc.stampS[k] == stamp || sc.stampI[k] == stamp;
    };

    // 5. Output ------------------------------------------------------------------------------
    auto inWindow = [&](const int64_t L[3]) {
        for (int q = 0; q < 3; ++q) {
            const int64_t p = R0[q] + L[q];
            if (p < W0[q] || p >= W1[q]) return false;
        }
        return true;
    };
    auto inBlock = [](uint32_t key) {
        int64_t L[3];
        decodeKey(key, L);
        for (int q = 0; q < 3; ++q)
            if (L[q] < 1 || L[q] > kBlock) return false;
        return true;
    };

    auto surfaceVoxel = [&](const SurfRec& sr) -> voxel::VoxelAttr {
        const size_t sl = sr.slot;
        const double* top = &sc.slotTop[sl * 6];
        const int64_t stride[3] = {1, kRegion, kRegionArea};
        bool open[6];
        for (int f = 0; f < 6; ++f) {
            const int64_t st = stride[f / 2];
            open[f] = !isSolid(int64_t(sr.key) + ((f & 1) ? -st : st));
        }
        auto outer = [&](const SampleRec& s) {
            return s.opaque && s.level >= top[s.face] - kOutermostLayer;
        };
        const uint32_t q0 = sc.slotOff[sl], q1 = sc.slotOff[sl + 1];
        bool useOpen = false;
        for (uint32_t q = q0; q < q1; ++q) {
            const SampleRec& s = sc.samples[sc.slotIdx[q]];
            if (outer(s) && open[s.face]) useOpen = true;
        }
        auto chosen = [&](const SampleRec& s) {
            return outer(s) && (!useOpen || open[s.face]);
        };
        sc.gcount.clear();
        for (uint32_t q = q0; q < q1; ++q) {
            const SampleRec& s = sc.samples[sc.slotIdx[q]];
            if (!chosen(s)) continue;
            auto it = std::find_if(sc.gcount.begin(), sc.gcount.end(),
                                   [&](const auto& pr) { return pr.first == s.group; });
            if (it == sc.gcount.end()) sc.gcount.emplace_back(s.group, 1u);
            else ++it->second;
        }
        uint32_t best = 0, bestCount = 0;
        for (const auto& pr : sc.gcount)
            if (pr.second > bestCount || (pr.second == bestCount && pr.first < best)) {
                best = pr.first;
                bestCount = pr.second;
            }
        double csum[3] = {0, 0, 0};
        size_t cnt = 0;
        V3 nsum = {0, 0, 0};
        for (uint32_t q = q0; q < q1; ++q) {
            const SampleRec& s = sc.samples[sc.slotIdx[q]];
            if (!chosen(s)) continue;
            for (int c = 0; c < 3; ++c) nsum[c] += s.n[c];
            if (s.group == best) {
                for (int c = 0; c < 3; ++c) csum[c] += double(s.base[c]);
                ++cnt;
            }
        }
        const Rgb8 srgb{linearToSrgb8Fast(float(csum[0] / double(cnt))),
                        linearToSrgb8Fast(float(csum[1] / double(cnt))),
                        linearToSrgb8Fast(float(csum[2] / double(cnt)))};
        const uint32_t idx = nearestCached(sc.near, I, best, srgb);
        voxel::VoxelAttr attr;
        attr.material = soup.groups[best].palette[idx].material;
        attr.normal = 0;
        if (I.settings.storeNormals) {
            const double nl = v3len(nsum);
            if (nl >= 1e-6)
                attr.normal = voxel::encodeNormal(vec3(float(nsum[0] / nl), float(nsum[1] / nl),
                                                       float(nsum[2] / nl)));
        }
        return attr;
    };

    // An interior voxel's attribute depends only on its x-line and its chosen crossing (the line
    // fixes the centre (cu, cv) and the crossing fixes the triangle), so the last attribute is
    // reused while consecutive voxels choose the same crossing; the output walks each line's
    // voxels together, so these runs are long.
    struct InteriorMemo {
        bool valid = false;
        uint32_t line = 0, chosen = 0;
        voxel::VoxelAttr attr{};
    };
    auto interiorVoxel = [&](uint32_t key, InteriorMemo& memo) -> voxel::VoxelAttr {
        int64_t L[3];
        decodeKey(key, L);
        const uint32_t l0 = lineOf(0, L);
        const uint32_t s = X0.start[l0], e = X0.start[l0 + 1];
        const double c0 = double(R0[0] + L[0]) + 0.5;
        const double cu = double(R0[1] + L[1]) + 0.5;
        const double cv = double(R0[2] + L[2]) + 0.5;
        const uint32_t idx = firstAtOrAfter(X0.cr, s, e, c0);
        // Nearest crossing: the last one below c0 or the first one at or above it (ties: the
        // smaller x, then the lower triangle index, which the sort order gives).
        uint32_t chosen = idx;
        if (idx > s && (idx == e || c0 - X0.cr[idx - 1].x <= X0.cr[idx].x - c0)) {
            chosen = idx - 1;
            while (chosen > s && X0.cr[chosen - 1].x == X0.cr[idx - 1].x) --chosen;
        }
        if (memo.valid && memo.line == l0 && memo.chosen == chosen) return memo.attr;
        const Crossing& cc = X0.cr[chosen];
        const SoupTriangle& T = soup.triangles[cc.tri];
        double w[3];
        barycentric(T, 1, 2, cu, cv, w);
        double uu = 0, vv = 0, col[4] = {0, 0, 0, 0};
        for (int k = 0; k < 3; ++k) {
            uu += w[k] * T.uv[k][0];
            vv += w[k] * T.uv[k][1];
            for (int q = 0; q < 4; ++q) col[q] += w[k] * T.colour[k][q];
        }
        float base[3];
        float alpha = 1.0f;
        baseColour(soup.groups[T.group], uu, vv, col, base, alpha);
        const Rgb8 srgb{linearToSrgb8Fast(base[0]), linearToSrgb8Fast(base[1]), linearToSrgb8Fast(base[2])};
        const uint32_t pi = nearestCached(sc.near, I, T.group, srgb);
        voxel::VoxelAttr attr;
        attr.material = soup.groups[T.group].palette[pi].material;
        attr.normal = 0;
        memo = InteriorMemo{true, l0, chosen, attr};
        return attr;
    };

    for (const SurfRec& sr : sc.surf) {
        if (!inBlock(sr.key)) continue;
        int64_t L[3];
        decodeKey(sr.key, L);
        if (!inWindow(L)) continue;
        VoxelOut o;
        o.p = ivec3(int32_t(R0[0] + L[0]), int32_t(R0[1] + L[1]), int32_t(R0[2] + L[2]));
        o.attr = surfaceVoxel(sr);
        out.push_back(o);
    }
    InteriorMemo memo;
    for (uint32_t key : sc.interior) {
        if (!inBlock(key) || sc.stampS[key] == stamp) continue;
        int64_t L[3];
        decodeKey(key, L);
        if (!inWindow(L)) continue;
        VoxelOut o;
        o.p = ivec3(int32_t(R0[0] + L[0]), int32_t(R0[1] + L[1]), int32_t(R0[2] + L[2]));
        o.attr = interiorVoxel(key, memo);
        out.push_back(o);
    }
}

} // namespace

struct Voxelizer::Accel : voxelize_detail::Impl {};

namespace {

// Union-find helper for markClosed.
struct Dsu {
    std::vector<uint32_t> parent;
    explicit Dsu(size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    uint32_t find(uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }
    void unite(uint32_t a, uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) {
            if (a < b) parent[b] = a;
            else parent[a] = b;
        }
    }
};

uint64_t bitsOf(double d) {
    uint64_t b;
    std::memcpy(&b, &d, sizeof b);
    return b;
}

} // namespace

void markClosed(TriangleSoup& soup) {
    const size_t nt = soup.triangles.size();
    std::vector<uint8_t> nondeg(nt, 0);
    for (size_t t = 0; t < nt; ++t) nondeg[t] = isDegenerate(soup.triangles[t]) ? 0 : 1;

    // Weld vertices by bitwise-equal positions.
    struct Key {
        uint64_t a, b, c;
        uint32_t slot;
    };
    std::vector<Key> keys;
    keys.reserve(nt * 3);
    for (size_t t = 0; t < nt; ++t)
        for (int k = 0; k < 3; ++k)
            keys.push_back(Key{bitsOf(soup.triangles[t].p[k][0]), bitsOf(soup.triangles[t].p[k][1]),
                               bitsOf(soup.triangles[t].p[k][2]), uint32_t(3 * t + size_t(k))});
    std::sort(keys.begin(), keys.end(), [](const Key& p, const Key& q) {
        if (p.a != q.a) return p.a < q.a;
        if (p.b != q.b) return p.b < q.b;
        if (p.c != q.c) return p.c < q.c;
        return p.slot < q.slot;
    });
    std::vector<uint32_t> vid(nt * 3, 0);
    uint32_t nextId = 0;
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i == 0 || keys[i].a != keys[i - 1].a || keys[i].b != keys[i - 1].b ||
            keys[i].c != keys[i - 1].c)
            ++nextId;
        vid[keys[i].slot] = nextId - 1;
    }

    // Components: triangles sharing a welded vertex.
    Dsu dsu(nt);
    std::vector<uint32_t> firstTri(nextId, UINT32_MAX);
    for (size_t t = 0; t < nt; ++t)
        for (size_t k = 0; k < 3; ++k) {
            const uint32_t id = vid[3 * t + k];
            if (firstTri[id] == UINT32_MAX) firstTri[id] = uint32_t(t);
            else dsu.unite(uint32_t(t), firstTri[id]);
        }

    // Directed edges of the eligible triangles, balanced per component.
    struct Edge {
        uint32_t comp, lo, hi;
        int fwd;
    };
    std::vector<Edge> edges;
    for (size_t t = 0; t < nt; ++t) {
        const SoupTriangle& T = soup.triangles[t];
        if (!nondeg[t] || soup.groups[T.group].cutout) continue;
        const uint32_t root = dsu.find(uint32_t(t));
        for (size_t k = 0; k < 3; ++k) {
            const uint32_t a = vid[3 * t + k], b = vid[3 * t + (k + 1) % 3];
            if (a == b) continue;
            edges.push_back(Edge{root, std::min(a, b), std::max(a, b), a < b ? 1 : -1});
        }
    }
    std::sort(edges.begin(), edges.end(), [](const Edge& p, const Edge& q) {
        if (p.comp != q.comp) return p.comp < q.comp;
        if (p.lo != q.lo) return p.lo < q.lo;
        return p.hi < q.hi;
    });
    std::vector<uint8_t> bad(nt, 0);
    for (size_t i = 0; i < edges.size();) {
        size_t j = i;
        int balance = 0;
        while (j < edges.size() && edges[j].comp == edges[i].comp && edges[j].lo == edges[i].lo &&
               edges[j].hi == edges[i].hi) {
            balance += edges[j].fwd;
            ++j;
        }
        if (balance != 0) bad[edges[i].comp] = 1;
        i = j;
    }
    for (size_t t = 0; t < nt; ++t) {
        const SoupTriangle& T = soup.triangles[t];
        soup.triangles[t].closed =
            nondeg[t] && !soup.groups[T.group].cutout && !bad[dsu.find(uint32_t(t))];
    }
}

// Appends the opaque samples to `out` until it holds kMaxColourSamples entries (the cap counts
// every entry of `out`, so a caller's earlier samples count against it).
void sampleColours(const TriangleSoup& soup, double spacing, std::vector<ColourSample>& out) {
    for (uint32_t ti = 0; ti < soup.triangles.size(); ++ti) {
        if (out.size() >= kMaxColourSamples) return;
        forEachSample(soup, ti, spacing, nullptr, nullptr, [&](const SampleInfo& s) {
            if (!s.opaque) return true;
            const SoupGroup& G = soup.groups[s.group];
            ColourSample c;
            c.group = s.group;
            c.base = Rgb8{linearToSrgb8Fast(s.base[0]), linearToSrgb8Fast(s.base[1]),
                          linearToSrgb8Fast(s.base[2])};
            emissionAt(G, s.uu, s.vv, c.emission);
            out.push_back(c);
            return out.size() < kMaxColourSamples;
        });
    }
}

Voxelizer::Voxelizer(const TriangleSoup& soup, const VoxelizeSettings& settings)
    : m_soup(soup), m_settings(settings) {
    auto acc = std::make_shared<Accel>();
    acc->soup = &m_soup;
    static std::atomic<uint64_t> serials{1};
    acc->serial = serials.fetch_add(1);
    acc->settings = settings;
    acc->palette.resize(soup.groups.size());
    for (size_t g = 0; g < soup.groups.size(); ++g)
        for (const PaletteEntry& pe : soup.groups[g].palette) acc->palette[g].push_back(pe.colour);
    buildIndex(*acc, soup);

    double mn[3] = {kInf, kInf, kInf}, mx[3] = {-kInf, -kInf, -kInf};
    bool any = false;
    for (const SoupTriangle& T : soup.triangles) {
        if (isDegenerate(T)) continue;
        any = true;
        for (int k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c) {
                mn[c] = std::min(mn[c], T.p[k][c]);
                mx[c] = std::max(mx[c], T.p[k][c]);
            }
    }
    m_empty = !any;
    if (any) {
        m_min = ivec3(int32_t(std::floor(mn[0])) - 1, int32_t(std::floor(mn[1])) - 1,
                      int32_t(std::floor(mn[2])) - 1);
        m_max = ivec3(int32_t(std::floor(mx[0])) + 2, int32_t(std::floor(mx[1])) + 2,
                      int32_t(std::floor(mx[2])) + 2);
    }
    m_accel = acc;
}

// Stable counting sort of out[start..) by key(v) in [0, buckets): src -> dst.
template <class Key>
void countingPass(const VoxelOut* src, VoxelOut* dst, size_t n, size_t buckets, Key key,
                  std::vector<size_t>& cnt) {
    cnt.assign(buckets + 1, 0);
    for (size_t i = 0; i < n; ++i) ++cnt[key(src[i]) + 1];
    for (size_t k = 0; k < buckets; ++k) cnt[k + 1] += cnt[k];
    for (size_t i = 0; i < n; ++i) dst[cnt[key(src[i])]++] = src[i];
}

// Leaves out[start..) in (z, y, x) order. Every voxel lies in [lo, hi). Two stable counting
// passes (by x, then by the (z, y) pair) end in `out` itself, so the output is never copied;
// when the (z, y) buckets would be too many for the count, three passes (x, y, z) are used.
void sortZyx(std::vector<VoxelOut>& out, size_t start, ivec3 lo, ivec3 hi, Scratch& sc) {
    const size_t n = out.size() - start;
    if (n < 2) return;
    sc.sortTmp.resize(n);
    VoxelOut* a = out.data() + start;
    VoxelOut* b = sc.sortTmp.data();
    const size_t ex = size_t(hi.x - lo.x), ey = size_t(hi.y - lo.y), ez = size_t(hi.z - lo.z);
    auto kx = [&](const VoxelOut& v) { return size_t(v.p.x - lo.x); };
    auto ky = [&](const VoxelOut& v) { return size_t(v.p.y - lo.y); };
    auto kz = [&](const VoxelOut& v) { return size_t(v.p.z - lo.z); };
    auto kyz = [&](const VoxelOut& v) { return size_t(v.p.z - lo.z) * ey + size_t(v.p.y - lo.y); };
    if (ey * ez <= std::max<size_t>(4096, 4 * n)) {
        countingPass(a, b, n, ex, kx, sc.sortCount);   // out -> tmp, by x
        countingPass(b, a, n, ey * ez, kyz, sc.sortCount); // tmp -> out, by (z, y)
        return;
    }
    countingPass(a, b, n, ex, kx, sc.sortCount);
    countingPass(b, a, n, ey, ky, sc.sortCount);
    countingPass(a, b, n, ez, kz, sc.sortCount);
    std::copy(b, b + n, a);
}

void Voxelizer::voxelize(ivec3 wMin, ivec3 wMax, std::vector<VoxelOut>& out) const {
    if (m_empty) return;
    const ivec3 lo = max(wMin, m_min);
    const ivec3 hi = min(wMax, m_max);
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z) return;
    const Impl& I = *m_accel;
    const int64_t W0[3] = {lo.x, lo.y, lo.z};
    const int64_t W1[3] = {hi.x, hi.y, hi.z};
    const size_t start = out.size();
    // One scratch per thread, reused across calls (the arrays are stamped, not cleared).
    thread_local Scratch sc;
    if (sc.owner != I.serial) {
        sc.owner = I.serial;
        sc.near = NearestCache{};
    }
    for (int64_t bz = floorDiv(W0[2], kBlock); bz <= floorDiv(W1[2] - 1, kBlock); ++bz)
        for (int64_t by = floorDiv(W0[1], kBlock); by <= floorDiv(W1[1] - 1, kBlock); ++by)
            for (int64_t bx = floorDiv(W0[0], kBlock); bx <= floorDiv(W1[0] - 1, kBlock); ++bx) {
                const int64_t R0[3] = {bx * kBlock - 1, by * kBlock - 1, bz * kBlock - 1};
                computeBlock(I, R0, W0, W1, sc, out);
            }
    sortZyx(out, start, lo, hi, sc);
}

uint64_t Voxelizer::voxelizeInto(ivec3 wMin, ivec3 wMax, ivec3 offset, voxel::VoxelTree& tree) const {
    std::vector<VoxelOut> tmp;
    voxelize(wMin, wMax, tmp);
    uint64_t written = 0;
    for (const VoxelOut& v : tmp) {
        const ivec3 q = v.p + offset;
        if (!tree.contains(q)) continue;
        tree.set(q, v.attr);
        ++written;
    }
    return written;
}

namespace voxelize_detail {

// Test hook: the fast linear -> sRGB8 conversion the voxelizer uses (equal to linearToSrgb8).
uint8_t srgbFromLinearFast(float x) { return linearToSrgb8Fast(x); }

} // namespace voxelize_detail

} // namespace tv::content
