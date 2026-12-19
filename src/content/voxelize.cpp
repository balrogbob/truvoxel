#include "content/voxelize.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <exception>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <thread>
#include <tuple>
#include <utility>

#include "content/materials.hpp"
#include "voxel/tree.hpp"

namespace tv::content {

namespace voxelize_detail {

// A group's base colour lookup: the texture, and the products table: lf[c][b] = srgbToLinear(b) *
// baseColorFactor[c], at[b] = float(b) / 255 * baseColorFactor[3] (the first factors of the
// header's base and alpha, which the per-sample factors then multiply in the same order).
struct GroupCtx {
    const uint8_t* data = nullptr; // null: white
    int64_t w = 0, h = 0;
    bool huge = false;             // more than 2^31 texel bytes: offsets need 64 bits
    GltfWrap ws = GltfWrap::Repeat, wt = GltfWrap::Repeat;
    bool cutout = false;
    float cutoff = 0.5f;
    float lf[3][256];
    float at[256];
};

// Per-soup acceleration: spatial indices over the triangles, plus palettes.
struct Impl {
    const TriangleSoup* soup = nullptr;
    VoxelizeSettings settings;
    // (3D cell of 64 voxels, triangle) for every non-degenerate triangle, sorted.
    std::vector<std::pair<uint64_t, uint32_t>> grid;
    // (2D cell over the (u, v) plane of axis a, triangle) for closed triangles, sorted.
    std::vector<std::pair<uint64_t, uint32_t>> bins[3];
    // Per triangle (non-degenerate ones): its vertex bounds rounded outward to floats, so window
    // queries can reject the entries of a 64-voxel cell without touching the 150-byte triangle.
    std::vector<std::array<float, 6>> bb;
    std::vector<std::vector<Rgb8>> palette; // per group
    std::vector<GroupCtx> gctx;             // per group: base colour lookup
    uint64_t serial = 0;                    // unique per Voxelizer (keys the per-thread caches)
};

} // namespace voxelize_detail

namespace {

using voxelize_detail::GroupCtx;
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

// Direct-mapped cache of nearestColour results, keyed by (group, packed sRGB). Valid for one
// Impl (its serial); a miss is the exact search.
struct NearestCache {
    struct Slot {
        uint64_t key = ~uint64_t(0);
        uint32_t idx = 0;
    };
    std::array<Slot, 4096> slot{};
};

// Lookup tables of the sRGB conversions: lin = srgbToLinear of every byte; thr[k-1] = the least
// float whose linearToSrgb8 is >= k (k in [1, 255]); start[b] for the bucket b of float bit
// patterns (see linearToSrgb8Fast).
struct SrgbTables {
    static constexpr uint32_t kShift = 12;              // bucket = bits >> kShift
    static constexpr uint32_t kOne = 0x3f800000u;       // bit pattern of 1.0f
    std::array<float, 256> lin{};
    std::array<float, 255> thr{};
    std::array<uint8_t, (kOne >> kShift) + 1> start{};  // thresholds <= the bucket's first float
};

// linearToSrgb8 (content/materials.cpp) by search. The function is non-decreasing in x, so its
// value at x > 0 is the number of k in [1, 255] with x >= thr[k], where thr[k] is the least float
// whose value is >= k (found once, by bisection on the float bit patterns in [0, 1]). NaN and
// x <= 0 give 0, as in the original. Identical to linearToSrgb8 for every float (tests check).
#if defined(_MSC_VER)
#define TV_NOINLINE __declspec(noinline)
#else
#define TV_NOINLINE __attribute__((noinline))
#endif
TV_NOINLINE SrgbTables buildSrgbTables() {
    SrgbTables t;
    for (int i = 0; i < 256; ++i) t.lin[size_t(i)] = srgbToLinear(uint8_t(i));
    for (int k = 1; k <= 255; ++k) {
        uint32_t lo = 0, hi = std::bit_cast<uint32_t>(1.0f); // value(lo) < k <= value(hi)
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (linearToSrgb8(std::bit_cast<float>(mid)) >= k) hi = mid;
            else lo = mid + 1;
        }
        t.thr[size_t(k - 1)] = std::bit_cast<float>(lo);
    }
    for (size_t k = 0; k < t.start.size(); ++k) {
        const float first = std::bit_cast<float>(uint32_t(k) << SrgbTables::kShift);
        t.start[k] = uint8_t(std::upper_bound(t.thr.begin(), t.thr.end(), first) - t.thr.begin());
    }
    return t;
}

const SrgbTables& srgbTables() {
    static const SrgbTables tables = buildSrgbTables();
    return tables;
}

// linearToSrgb8 of x: the count of thresholds <= x, found from the bucket of x's bit pattern
// (start[] counts the thresholds below the bucket; the bucket holds at most a step or two, as the
// thresholds are sparser than 2^-11 relative spacing). Identical to linearToSrgb8 (tests check).
uint8_t linearToSrgb8Fast(float x) {
    if (!(x > 0.0f)) return 0;
    const SrgbTables& T = srgbTables();
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    if (bits >= SrgbTables::kOne) // x >= 1 (only from factors above one)
        return uint8_t(std::upper_bound(T.thr.begin(), T.thr.end(), x) - T.thr.begin());
    size_t k = T.start[bits >> SrgbTables::kShift];
    while (k < T.thr.size() && T.thr[k] <= x) ++k; // thr is sorted: the same count as upper_bound
    return uint8_t(k);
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

// Exact floor of a finite double (the casts are exact for |x| < 2^62), as an integer.
inline int64_t floorToInt(double x) {
    const int64_t i = int64_t(x);
    return i - int64_t(double(i) > x);
}
// std::floor / std::ceil without the libm call for the usual range (identical values; the sign of
// a zero result is not preserved, which no caller reads).
inline double floorD(double x) {
    if (!(std::fabs(x) < 4503599627370496.0)) return std::floor(x); // also NaN and infinity
    const double d = double(int64_t(x));
    return d > x ? d - 1.0 : d;
}
inline double ceilD(double x) {
    if (!(std::fabs(x) < 4503599627370496.0)) return std::ceil(x);
    const double d = double(int64_t(x));
    return d < x ? d + 1.0 : d;
}

inline double wrapRepeat(double x) {
    const double f = x - floorD(x);
    return (f >= 0.0 && f < 1.0) ? f : 0.0;
}

// Texture coordinate wrapping (glTF sampler modes), NaN-safe. The result is in [0, 1].
inline double wrapUv(double x, GltfWrap mode) {
    switch (mode) {
    case GltfWrap::Clamp:
        if (!(x > 0.0)) return 0.0;
        return x > 1.0 ? 1.0 : x;
    case GltfWrap::Mirror: {
        const double f = x - 2.0 * floorD(x / 2.0);
        if (!(f >= 0.0)) return 0.0;
        return f > 1.0 ? 2.0 - f : f;
    }
    case GltfWrap::Repeat:
    default: {
        const double f = x - floorD(x);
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
    int64_t x = int64_t(uu * double(w)); // uu * w >= 0: the cast is the floor
    int64_t y = int64_t(vv * double(h));
    x = std::clamp<int64_t>(x, 0, w - 1);
    y = std::clamp<int64_t>(y, 0, h - 1);
    std::memcpy(out, img->texel(uint32_t(x), uint32_t(y)), 4);
}

void makeGroupCtx(const SoupGroup& g, GroupCtx& c) {
    const SrgbTables& T = srgbTables();
    if (g.baseColor != nullptr && !g.baseColor->empty()) {
        c.data = g.baseColor->rgba.data();
        c.w = g.baseColor->width;
        c.h = g.baseColor->height;
        c.huge = c.w * c.h * 4 > INT32_MAX;
    }
    c.ws = g.wrapS;
    c.wt = g.wrapT;
    c.cutout = g.cutout;
    c.cutoff = g.alphaCutoff;
    for (int k = 0; k < 256; ++k) {
        for (int q = 0; q < 3; ++q) c.lf[q][k] = T.lin[size_t(k)] * g.baseColorFactor[q];
        c.at[k] = float(k) / 255.0f * g.baseColorFactor[3];
    }
}

// Linear base colour and alpha of a point with texture coordinates (u, v) and linear vertex
// colour cf (as floats): base = srgbToLinear(texel.rgb) * baseColorFactor.rgb * col.rgb.
inline void shadeAt(const GroupCtx& g, double u, double v, const float cf[4], float base[3],
                    float& alpha) {
    const uint8_t* t;
    static const uint8_t white[4] = {255, 255, 255, 255};
    if (g.data == nullptr) {
        t = white;
    } else {
        const double uu = g.ws == GltfWrap::Repeat ? wrapRepeat(u) : wrapUv(u, g.ws);
        const double vv = g.wt == GltfWrap::Repeat ? wrapRepeat(v) : wrapUv(v, g.wt);
        int64_t x = int64_t(uu * double(g.w)); // uu * w >= 0: the cast is the floor
        int64_t y = int64_t(vv * double(g.h));
        if (x > g.w - 1) x = g.w - 1;
        if (y > g.h - 1) y = g.h - 1;
        t = g.data + (size_t(y) * size_t(g.w) + size_t(x)) * 4;
    }
    for (int c = 0; c < 3; ++c) base[c] = g.lf[c][t[c]] * cf[c];
    alpha = g.at[t[3]] * cf[3];
}

inline void shadeAtD(const GroupCtx& g, double u, double v, const double col[4], float base[3],
                     float& alpha) {
    const float cf[4] = {float(col[0]), float(col[1]), float(col[2]), float(col[3])};
    shadeAt(g, u, v, cf, base, alpha);
}

// Linear emission of a sample: emissive texel (or 1) times the group's emissiveFactor.
void emissionAt(const SoupGroup& g, double u, double v, float out[3]) {
    float lin[3] = {1.0f, 1.0f, 1.0f};
    if (g.emissive != nullptr) {
        uint8_t t[4];
        texelAt(g.emissive, g.emissiveWrapS, g.emissiveWrapT, u, v, t);
        for (int c = 0; c < 3; ++c) lin[c] = srgbTables().lin[t[c]];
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

// The per-triangle sampling setup of the header: the rotation (A, B, C), the normal, the grid
// size, the centroid, and the interpolation constants. Shared by every sampler, so they all
// evaluate the same expressions.
struct TriPrep {
    V3 A, B, C;      // rotated vertices
    V3 dB, dC;       // B - A, C - A
    V3 nrm, n, nk, g; // unnormalised and unit normal, n * kNudge, centroid
    double uvA[2], duvB[2], duvC[2];       // uv at A, and its differences to B and C
    double colA[4], dcolB[4], dcolC[4];    // the same for the vertex colour
    int64_t nb = 1, nc = 1;
    int faceAxis = 0;
    bool faceNeg = false;
    int face = 0;
    uint32_t group = 0;
    bool colConst = false; // vertex colour equal at A, B and C (and finite)
};

// false for a degenerate triangle.
bool prepTriangle(const SoupTriangle& T, double h, TriPrep& R) {
    if (isDegenerate(T)) return false;
    const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
    double L[3];
    for (int i = 0; i < 3; ++i) L[i] = v3len(v3sub(P[(i + 1) % 3], P[(i + 2) % 3]));
    int k = 0;
    for (int i = 1; i < 3; ++i)
        if (L[i] < L[k]) k = i;
    const int ia = (k + 1) % 3, ib = (k + 2) % 3, ic = k;
    R.A = P[ia];
    R.B = P[ib];
    R.C = P[ic];
    R.dB = v3sub(R.B, R.A);
    R.dC = v3sub(R.C, R.A);
    for (int q = 0; q < 2; ++q) {
        R.uvA[q] = T.uv[ia][q];
        R.duvB[q] = double(T.uv[ib][q]) - double(T.uv[ia][q]);
        R.duvC[q] = double(T.uv[ic][q]) - double(T.uv[ia][q]);
    }
    R.colConst = true;
    for (int q = 0; q < 4; ++q) {
        R.colA[q] = T.colour[ia][q];
        R.dcolB[q] = double(T.colour[ib][q]) - double(T.colour[ia][q]);
        R.dcolC[q] = double(T.colour[ic][q]) - double(T.colour[ia][q]);
        if (!(R.dcolB[q] == 0.0 && R.dcolC[q] == 0.0 && std::isfinite(R.colA[q])))
            R.colConst = false;
    }
    R.nrm = v3cross(R.dB, R.dC);
    const double nl = v3len(R.nrm);
    R.n = {R.nrm[0] / nl, R.nrm[1] / nl, R.nrm[2] / nl};
    R.nk = {R.n[0] * kNudge, R.n[1] * kNudge, R.n[2] * kNudge};
    R.nb = std::max<int64_t>(1, int64_t(std::ceil(v3len(R.dB) / h)));
    R.nc = std::max<int64_t>(1, int64_t(std::ceil(v3len(R.dC) / h)));
    R.g = {(R.A[0] + R.B[0] + R.C[0]) / 3.0, (R.A[1] + R.B[1] + R.C[1]) / 3.0,
           (R.A[2] + R.B[2] + R.C[2]) / 3.0};
    R.faceAxis = 0;
    for (int c = 1; c < 3; ++c)
        if (std::fabs(R.n[c]) > std::fabs(R.n[R.faceAxis])) R.faceAxis = c;
    R.faceNeg = R.n[R.faceAxis] < 0.0;
    R.face = 2 * R.faceAxis + (R.faceNeg ? 1 : 0);
    R.group = T.group;
    return true;
}

// Row and column clipping against a voxel box [rmin, rmax) (padded): rows that cannot reach the
// box are skipped (clipRows), the columns of each row are bounded by clipping. Every sample is
// still tested exactly by its caller.
struct RowClip {
    bool clip = false;
    double lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
    double u0 = 0.0, u1 = 1.0; // BC inside the box: folded samples have u in [u0, u1]
    bool haveFold = true;
};

// Rows i0..i1 to visit; false when no sample can lie in the box. Without a box: every row.
bool setupClip(const TriPrep& R, const int64_t* rmin, const int64_t* rmax, RowClip& K, int64_t& i0,
               int64_t& i1) {
    i0 = 0;
    i1 = R.nb;
    if (rmin == nullptr) return true;
    K.clip = true;
    for (int c = 0; c < 3; ++c) {
        K.lo[c] = double(rmin[c]) - kClipPad;
        K.hi[c] = double(rmax[c]) + kClipPad;
        const double tmin = std::min({R.A[c], R.B[c], R.C[c]});
        const double tmax = std::max({R.A[c], R.B[c], R.C[c]});
        if (tmax < K.lo[c] || tmin > K.hi[c]) return false;
    }
    K.haveFold = clipSegment(R.B, v3sub(R.C, R.B), K.lo, K.hi, K.u0, K.u1);
    return clipRows(R.A, R.B, R.C, R.nrm, R.nb, K.lo, K.hi, K.haveFold, K.u0, K.u1, i0, i1);
}

// Columns jlo..jhi of the row with s = i / nb; false when none can lie in the box.
bool rowColumns(const TriPrep& R, const RowClip& K, double s, int64_t& jlo, int64_t& jhi) {
    jlo = 0;
    jhi = R.nc;
    if (!K.clip) return true;
    const V3 X0 = {R.A[0] + s * (R.B[0] - R.A[0]), R.A[1] + s * (R.B[1] - R.A[1]),
                   R.A[2] + s * (R.B[2] - R.A[2])};
    bool any = false;
    int64_t loJ = 0, hiJ = -1;
    double t0 = 0.0, t1 = 1.0 - s;
    if (clipSegment(X0, R.dC, K.lo, K.hi, t0, t1)) {
        any = true;
        loJ = jFloor(t0 * double(R.nc), R.nc) - 1;
        hiJ = jCeil(t1 * double(R.nc), R.nc) + 1;
    }
    // Folded samples need s > 0 (t <= 1 never folds at s = 0). With t = s tt / (1 - tt) for tt in
    // [u0, u1], the row's folded columns are the t range of that interval.
    if (K.haveFold && s > 0.0) {
        const double tL = K.u0 < 1.0 ? s * K.u0 / (1.0 - K.u0) : kInf;
        if (tL < kInf) {
            const double tH = K.u1 < 1.0 ? s * K.u1 / (1.0 - K.u1) : kInf;
            const int64_t a2 = jFloor(tL * double(R.nc), R.nc) - 1;
            const int64_t b2 = tH < kInf ? jCeil(tH * double(R.nc), R.nc) + 1 : R.nc;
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
    if (!any) return false;
    jlo = std::max<int64_t>(0, loJ);
    jhi = std::min<int64_t>(R.nc, hiJ);
    return jlo <= jhi;
}

// Calls fn(SampleInfo) for every sample of triangle ti (in (i, j) order), following the
// sampling rules of the header; fn returns false to stop. With rmin/rmax (a voxel box
// [rmin, rmax)) only samples whose voxel lies in the box are reported. This is the reference
// order of the samples; the block sampler (sampleTriangleBlock) evaluates the same expressions.
template <class Fn>
void forEachSample(const TriangleSoup& soup, const GroupCtx* gctx, uint32_t ti, double h,
                   const int64_t* rmin, const int64_t* rmax, Fn&& fn) {
    const SoupTriangle& T = soup.triangles[ti];
    TriPrep R;
    if (!prepTriangle(T, h, R)) return;
    const GroupCtx& G = gctx[T.group];
    RowClip K;
    int64_t i0 = 0, i1 = R.nb;
    if (!setupClip(R, rmin, rmax, K, i0, i1)) return;
    const bool clip = rmin != nullptr;

    for (int64_t i = i0; i <= i1; ++i) {
        const double s = double(i) / double(R.nb);
        int64_t jlo = 0, jhi = R.nc;
        if (!rowColumns(R, K, s, jlo, jhi)) continue;
        for (int64_t j = jlo; j <= jhi; ++j) {
            const double t = double(j) / double(R.nc);
            double ss = s, tt = t;
            if (s + t > 1.0) {
                const double sum = s + t;
                ss = s / sum;
                tt = t / sum;
            }
            V3 p = {R.A[0] + ss * R.dB[0] + tt * R.dC[0], R.A[1] + ss * R.dB[1] + tt * R.dC[1],
                    R.A[2] + ss * R.dB[2] + tt * R.dC[2]};
            // Nudge toward the centroid: at most kNudge, and never past it.
            const V3 d = v3sub(R.g, p);
            const double l = v3len(d);
            const double f = std::min(l, kNudge) / std::max(l, 1e-9);
            for (int c = 0; c < 3; ++c) p[c] += d[c] * f;

            SampleInfo info;
            for (int c = 0; c < 3; ++c) info.vox[c] = floorToInt(p[c] - R.nk[c]);
            if (clip) {
                bool inside = true;
                for (int c = 0; c < 3; ++c)
                    if (info.vox[c] < rmin[c] || info.vox[c] >= rmax[c]) inside = false;
                if (!inside) continue;
            }
            // Texture coordinates and colour: only for samples that are reported.
            const double uu = R.uvA[0] + ss * R.duvB[0] + tt * R.duvC[0];
            const double vv = R.uvA[1] + ss * R.duvB[1] + tt * R.duvC[1];
            double col[4];
            for (int q = 0; q < 4; ++q) col[q] = R.colA[q] + ss * R.dcolB[q] + tt * R.dcolC[q];
            info.n = R.n;
            info.face = R.face;
            info.level = R.faceNeg ? -p[size_t(R.faceAxis)] : p[size_t(R.faceAxis)];
            info.uu = uu;
            info.vv = vv;
            info.group = T.group;
            float alpha = 1.0f;
            shadeAtD(G, uu, vv, col, info.base, alpha);
            info.opaque = !G.cutout || alpha >= G.cutoff;
            if (!fn(info)) return;
        }
    }
}

// The edges of a triangle's projection (u, v) of axis a, with the constants of the inside test
// (header): canonical low end (lu, lv), the extents dU, dV of the canonical edge, the direction
// du, dv = (e1 - e0) * o, and whether e0 is the canonical low end.
struct ProjEdge {
    double lu, lv, dU, dV, du, dv;
    bool first;
    bool tie; // the rule for a point exactly on the edge: dv < 0 or (dv == 0 and du > 0)
};

void projEdges(const V3* P, int a, double od, ProjEdge out[3]) {
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    for (int k = 0; k < 3; ++k) {
        const V3& e0 = P[k];
        const V3& e1 = P[(k + 1) % 3];
        const bool e0First = e0[u] < e1[u] || (e0[u] == e1[u] && e0[v] <= e1[v]);
        const V3& lo = e0First ? e0 : e1;
        const V3& hi = e0First ? e1 : e0;
        out[k] = ProjEdge{lo[u], lo[v], hi[u] - lo[u], hi[v] - lo[v],
                          (e1[u] - e0[u]) * od, (e1[v] - e0[v]) * od, e0First, false};
        out[k].tie = out[k].dv < 0.0 || (out[k].dv == 0.0 && out[k].du > 0.0);
    }
}

// Inside test of the point (cu, cv) of the projection, with the edge rule of the header, for a
// column cu whose products dV * (cu - lu) are t2: E = dU * (cv - lv) - t2 is the header's E.
inline bool insideColumn(const ProjEdge* ed, const double* t2, double od, double cv) {
    for (int k = 0; k < 3; ++k) {
        const ProjEdge& q = ed[k];
        const double E = q.dU * (cv - q.lv) - t2[k];
        const double e = q.first ? E : -E;
        if (!(e * od > 0.0 || (e == 0.0 && q.tie))) return false;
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

// Triangles of the 3D cells covering the voxel box [x0, x1] x [y0, y1] x [z0, z1] (inclusive) whose
// bounds meet the box [lo, hi] (doubles).
void gather3Box(const Impl& I, int64_t x0, int64_t x1, int64_t y0, int64_t y1, int64_t z0, int64_t z1,
                const double lo[3], const double hi[3], std::vector<uint32_t>& out) {
    const float flo[3] = {std::nextafter(float(lo[0]), -INFINITY), std::nextafter(float(lo[1]), -INFINITY),
                          std::nextafter(float(lo[2]), -INFINITY)};
    const float fhi[3] = {std::nextafter(float(hi[0]), INFINITY), std::nextafter(float(hi[1]), INFINITY),
                          std::nextafter(float(hi[2]), INFINITY)};
    for (int64_t cz = floorDiv(z0, kBlock); cz <= floorDiv(z1, kBlock); ++cz)
        for (int64_t cy = floorDiv(y0, kBlock); cy <= floorDiv(y1, kBlock); ++cy)
            for (int64_t cx = floorDiv(x0, kBlock); cx <= floorDiv(x1, kBlock); ++cx) {
                const uint64_t key = key3(cx, cy, cz);
                auto it = std::lower_bound(I.grid.begin(), I.grid.end(), key,
                                           [](const Entry& e, uint64_t k) { return e.first < k; });
                for (; it != I.grid.end() && it->first == key; ++it) {
                    const std::array<float, 6>& b = I.bb[it->second];
                    if (b[3] < flo[0] || b[0] > fhi[0] || b[4] < flo[1] || b[1] > fhi[1] ||
                        b[5] < flo[2] || b[2] > fhi[2])
                        continue;
                    out.push_back(it->second);
                }
            }
}
// The same for the 2D bins of axis a: triangles whose (u, v) bounds meet [ulo, uhi] x [vlo, vhi].
void gather2Box(const Impl& I, int a, int64_t u0, int64_t u1, int64_t v0, int64_t v1, double ulo,
                double uhi, double vlo, double vhi, std::vector<uint32_t>& out) {
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    const float fulo = std::nextafter(float(ulo), -INFINITY), fuhi = std::nextafter(float(uhi), INFINITY);
    const float fvlo = std::nextafter(float(vlo), -INFINITY), fvhi = std::nextafter(float(vhi), INFINITY);
    const std::vector<Entry>& idx = I.bins[a];
    for (int64_t cv = floorDiv(v0, kBlock); cv <= floorDiv(v1, kBlock); ++cv)
        for (int64_t cu = floorDiv(u0, kBlock); cu <= floorDiv(u1, kBlock); ++cu) {
            const uint64_t key = key2(cu, cv);
            auto it = std::lower_bound(idx.begin(), idx.end(), key,
                                       [](const Entry& e, uint64_t k) { return e.first < k; });
            for (; it != idx.end() && it->first == key; ++it) {
                const std::array<float, 6>& b = I.bb[it->second];
                if (b[u + 3] < fulo || b[u] > fuhi || b[v + 3] < fvlo || b[v] > fvhi) continue;
                out.push_back(it->second);
            }
        }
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
    I.bb.assign(soup.triangles.size(), std::array<float, 6>{});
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
        for (int c = 0; c < 3; ++c) {
            I.bb[t][size_t(c)] = std::nextafter(float(mn[c]), -std::numeric_limits<float>::infinity());
            I.bb[t][size_t(c) + 3] = std::nextafter(float(mx[c]), std::numeric_limits<float>::infinity());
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

// A recorded sample: an opaque sample of a voxel whose attributes are wanted. Sorted by slot
// (voxel) in sample order, these are all the surface attribute pass reads.
struct Rec {
    uint32_t slot;  // the voxel's slot in this block
    uint32_t tri;   // block-local triangle index (n and group come from there)
    double level;
    float base[3];
    uint32_t face;
};

// Growable array of Rec without value-initialisation.
struct RecBuf {
    std::unique_ptr<Rec[]> p;
    size_t n = 0, cap = 0;
    void ensureExtra(size_t extra) {
        if (n + extra > cap) grow(n + extra);
    }
    void grow(size_t need) {
        const size_t nc = std::max(need, cap * 2 + 1024);
        std::unique_ptr<Rec[]> q(new Rec[nc]);
        if (n != 0) std::memcpy(q.get(), p.get(), n * sizeof(Rec));
        p = std::move(q);
        cap = nc;
    }
};

// A voxel of the region that holds samples. key is the region-local voxel key, with kRecFlag set
// when its attributes are wanted (it lies in the block and the window); tot and opq count all
// its samples and its opaque ones; rc counts its recorded samples.
struct Slot {
    uint32_t key;
    uint32_t tot, opq, rc;
};
constexpr uint32_t kRecFlag = 0x80000000u;
constexpr uint32_t kNoSlot = 0xFFFFFFFFu;

// Per-block data of a triangle that has recorded samples.
struct BlockTri {
    V3 n;
    uint32_t group;
};

// A group's accumulators over the chosen samples of one voxel.
struct GroupAcc {
    uint32_t group;
    uint32_t count;
    double csum[3];
};

// The consecutive records of one triangle in a voxel, and their highest level.
struct Run {
    const Rec* b;
    const Rec* e;
    uint32_t tri;
    uint32_t face;
    double maxLevel;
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

constexpr size_t kRegionVol = size_t(kRegion) * size_t(kRegion) * size_t(kRegion);

constexpr uint8_t kSurfaceBit = 1, kInteriorBit = 2, kCheckedBit = 4;

// Per-chunk column batches (see runSegment): phase 1 computes the position of every sample of a
// chunk with plain array loops (the compiler vectorises them: the operations are the IEEE
// operations of the header, lane by lane, so the results equal the scalar evaluation).
constexpr int kChunk = 128;

struct Batch {
    int32_t key[kChunk];                        // region-local voxel key of every sample
    int32_t cls[kChunk];                        // 0: outside the region, 1: in it, 2: also recorded
    double p0[kChunk], p1[kChunk], p2[kChunk];  // nudged position
    double ss[kChunk], tt[kChunk];              // grid coordinates after folding
    double uu[kChunk], vv[kChunk];
    int32_t tx[kChunk], ty[kChunk], tix[kChunk]; // texel column, row, and byte offset
    float cf[4][kChunk];                        // vertex colour (when it varies)
};

// Reused across the blocks of one voxelize call and across calls on the same thread (see
// Voxelizer::voxelize). The per-voxel arrays are reset through the lists of the voxels a block
// touched; `dirty` marks a block that did not finish (an exception), which forces a full reset.
struct Scratch {
    uint64_t owner = 0; // serial of the Impl the nearest cache belongs to
    NearestCache near;
    std::vector<std::vector<VoxelOut>> bout; // per block of a block row: its voxels, row by row
    std::vector<std::vector<uint32_t>> brow; // per block: where each (z, y) row starts in bout
    bool dirty = true;
    std::vector<uint32_t> slotOf;    // per region voxel: its slot in this block, or kNoSlot
    std::vector<uint8_t> vstate;     // per region voxel: kSurfaceBit | kInteriorBit | kCheckedBit
    std::vector<uint32_t> tris;
    RecBuf recs, sorted;
    Batch batch;
    std::vector<Slot> slots;
    std::vector<uint32_t> slotOff;
    std::vector<BlockTri> btris;
    std::vector<GroupAcc> gacc;
    std::vector<Run> runs;
    std::vector<uint32_t> interior;
    std::vector<uint32_t> checked;   // voxels marked kCheckedBit
    std::vector<Crossing> raw;
    std::vector<uint32_t> pos;
    std::vector<uint64_t> need;      // x-lines wanted by the two-phase interior pass: 2 words per row
    std::vector<uint32_t> cand;      // candidate interior voxels awaiting their winding number
    Lines lines[3];

    void prepare() {
        if (dirty || slotOf.size() != kRegionVol) {
            slotOf.assign(kRegionVol, kNoSlot);
            vstate.assign(kRegionVol, 0);
        }
        dirty = true;
        slots.clear();
        btris.clear();
        interior.clear();
        checked.clear();
        recs.n = 0;
        sorted.n = 0;
    }
    void finish() {
        for (const Slot& s : slots) {
            const uint32_t key = s.key & ~kRecFlag;
            slotOf[key] = kNoSlot;
            vstate[key] = 0;
        }
        for (uint32_t k : interior) vstate[k] = 0;
        for (uint32_t k : checked) vstate[k] = 0;
        dirty = false;
    }
};

inline uint32_t keyOf(int64_t l0, int64_t l1, int64_t l2) {
    return uint32_t((l2 * kRegion + l1) * kRegion + l0);
}

// Constants of one triangle's samples in one block, and of the row being sampled.
struct SegCtx {
    V3 A, dB, dC, g, nk;
    double uvA[2], duvB[2], duvC[2];
    double colA[4], dcolB[4], dcolC[4];
    double ncd;
    int faceAxis;
    double levelSign;
    int32_t R0[3];
    int32_t recLo[3], recHi[3];
    int32_t samLo[3], samHi[3]; // region-local voxels whose samples are counted (inclusive)
    const GroupCtx* G;
    bool cutout, colConst, constBase, textured;
    float cf[4];
    float baseK[3];
    float alphaK;
    uint32_t ltri;
    uint32_t face;
    Scratch* sc;
    // The row: s = i / nb, and the parts of the unfolded sums that do not depend on t.
    double s;
    double X0[3];
    double U0, V0;
    double C0[4];
};

// The batch loops below are plain array loops meant for the compiler's vectoriser. GCC only
// if-converts the selects of floating-point compares when told that no floating-point exception is
// observed (no-trapping-math: results are unchanged, only speculation of the compares is allowed).
// On x86-64 Linux they are also built for AVX2 (no FMA, so the results are the same IEEE
// operations) and picked at load time.
#if defined(__GNUC__) && !defined(__clang__)
#define TV_VEC_OPT __attribute__((optimize("no-trapping-math")))
#else
#define TV_VEC_OPT
#endif
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(__linux__) && !defined(TV_VOXELIZE_NO_CLONES)
#define TV_VEC_CLONES TV_VEC_OPT __attribute__((target_clones("avx2", "default")))
#else
#define TV_VEC_CLONES TV_VEC_OPT
#endif

// Phase 1: the position, voxel and level source of samples j0 .. j0 + n - 1 of the row.
// Unfolded: ss = s, tt = t. Folded: (ss, tt) = (s, t) / (s + t). The nudge toward the centroid and
// the voxel floor(p - nk) are those of the header (floor as a truncation corrected downwards).
template <bool Folded>
TV_VEC_CLONES void genPositions(const SegCtx& S, double j0, int n, Batch& B) {
    const double s = S.s, ncd = S.ncd;
    const double x0 = S.X0[0], x1 = S.X0[1], x2 = S.X0[2];
    const double a0 = S.A[0], a1 = S.A[1], a2 = S.A[2];
    const double b0 = S.dB[0], b1 = S.dB[1], b2 = S.dB[2];
    const double c0 = S.dC[0], c1 = S.dC[1], c2 = S.dC[2];
    const double g0 = S.g[0], g1 = S.g[1], g2 = S.g[2];
    const double nk0 = S.nk[0], nk1 = S.nk[1], nk2 = S.nk[2];
    const int32_t r0 = S.R0[0], r1 = S.R0[1], r2 = S.R0[2];
    int32_t* __restrict okey = B.key;
    int32_t* __restrict ocls = B.cls;
    const uint32_t rlo0 = uint32_t(S.recLo[0]), rlo1 = uint32_t(S.recLo[1]), rlo2 = uint32_t(S.recLo[2]);
    const uint32_t span0 = uint32_t(S.recHi[0]) - rlo0, span1 = uint32_t(S.recHi[1]) - rlo1,
                   span2 = uint32_t(S.recHi[2]) - rlo2;
    const uint32_t slo0 = uint32_t(S.samLo[0]), slo1 = uint32_t(S.samLo[1]), slo2 = uint32_t(S.samLo[2]);
    const uint32_t sspan0 = uint32_t(S.samHi[0]) - slo0, sspan1 = uint32_t(S.samHi[1]) - slo1,
                   sspan2 = uint32_t(S.samHi[2]) - slo2;
    double* __restrict q0 = B.p0;
    double* __restrict q1 = B.p1;
    double* __restrict q2 = B.p2;
    double* __restrict os = B.ss;
    double* __restrict ot = B.tt;
    for (int k = 0; k < n; ++k) {
        const double t = (j0 + double(k)) / ncd;
        double ss = s, tt = t;
        double p0, p1, p2;
        if constexpr (Folded) {
            const double sum = s + t;
            ss = s / sum;
            tt = t / sum;
            p0 = a0 + ss * b0 + tt * c0;
            p1 = a1 + ss * b1 + tt * c1;
            p2 = a2 + ss * b2 + tt * c2;
        } else {
            p0 = x0 + t * c0;
            p1 = x1 + t * c1;
            p2 = x2 + t * c2;
        }
        // Nudge toward the centroid: at most kNudge, and never past it.
        const double d0 = g0 - p0, d1 = g1 - p1, d2 = g2 - p2;
        const double l = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
        const double m = kNudge < l ? kNudge : l;  // std::min(l, kNudge)
        const double M = l < 1e-9 ? 1e-9 : l;      // std::max(l, 1e-9)
        const double f = m / M;
        p0 += d0 * f;
        p1 += d1 * f;
        p2 += d2 * f;
        const double u0 = p0 - nk0, u1 = p1 - nk1, u2 = p2 - nk2;
        int32_t i0 = int32_t(u0), i1 = int32_t(u1), i2 = int32_t(u2);
        i0 -= (double(i0) > u0) ? 1 : 0;
        i1 -= (double(i1) > u1) ? 1 : 0;
        i2 -= (double(i2) > u2) ? 1 : 0;
        const int32_t l0 = i0 - r0, l1 = i1 - r1, l2 = i2 - r2;
        const int inReg = int(uint32_t(l0) - slo0 <= sspan0) & int(uint32_t(l1) - slo1 <= sspan1) &
                          int(uint32_t(l2) - slo2 <= sspan2);
        const int inRec = int(uint32_t(l0) - rlo0 <= span0) & int(uint32_t(l1) - rlo1 <= span1) &
                          int(uint32_t(l2) - rlo2 <= span2);
        ocls[k] = inReg + inRec;
        // key = (l2 * kRegion + l1) * kRegion + l0, with kRegion = 66 = 64 + 2 (only read when in the region)
        const int32_t m2 = (l2 << 6) + (l2 << 1) + l1;
        okey[k] = (m2 << 6) + (m2 << 1) + l0;
        q0[k] = p0;
        q1[k] = p1;
        q2[k] = p2;
        os[k] = ss;
        ot[k] = tt;
    }
}

// The texture coordinates of the chunk from its (ss, tt): the header's (uvA + ss duvB) + tt duvC;
// for unfolded samples uvA + s duvB is the row constant U0 / V0 (the same sum).
template <bool Folded>
TV_VEC_CLONES void genUV(const SegCtx& S, int n, Batch& B) {
    const double u0 = S.U0, v0 = S.V0;
    const double ua = S.uvA[0], va = S.uvA[1];
    const double ub = S.duvB[0], vb = S.duvB[1];
    const double uc = S.duvC[0], vc = S.duvC[1];
    const double* __restrict ss = B.ss;
    const double* __restrict tt = B.tt;
    double* __restrict ou = B.uu;
    double* __restrict ov = B.vv;
    for (int k = 0; k < n; ++k) {
        if constexpr (Folded) {
            ou[k] = ua + ss[k] * ub + tt[k] * uc;
            ov[k] = va + ss[k] * vb + tt[k] * vc;
        } else {
            ou[k] = u0 + tt[k] * uc;
            ov[k] = v0 + tt[k] * vc;
        }
    }
}

// The vertex colour of the chunk, as floats (the header's colour interpolation, then float()).
template <bool Folded>
TV_VEC_CLONES void genColour(const SegCtx& S, int n, Batch& B) {
    const double* __restrict ss = B.ss;
    const double* __restrict tt = B.tt;
    for (int q = 0; q < 4; ++q) {
        const double ca = S.colA[q], cb = S.dcolB[q], cc = S.dcolC[q], c0 = S.C0[q];
        float* __restrict out = B.cf[q];
        for (int k = 0; k < n; ++k) {
            if constexpr (Folded) out[k] = float(ca + ss[k] * cb + tt[k] * cc);
            else out[k] = float(c0 + tt[k] * cc);
        }
    }
}

// The texel index along one axis for the texture coordinates in[0 .. n): wrapUv, then
// int(wrapped * extent) clamped to extent - 1. Returns false when a coordinate is out of the range
// the vector loop handles (|x| > 2^29, or NaN); the caller then redoes the chunk with wrapUv.
template <GltfWrap Mode>
TV_VEC_CLONES bool wrapIndex(const double* __restrict in, int n, double extent, int32_t last,
                             int32_t* __restrict out) {
    int bad = 0;
    for (int k = 0; k < n; ++k) {
        const double x0 = in[k];
        const int inRange = int(std::fabs(x0) < 536870912.0);
        bad |= inRange ^ 1;
        const double x = inRange ? x0 : 0.0;
        double f;
        if constexpr (Mode == GltfWrap::Clamp) {
            const double c = x > 1.0 ? 1.0 : x;
            f = x > 0.0 ? c : 0.0;
        } else if constexpr (Mode == GltfWrap::Mirror) {
            const double y = x / 2.0;
            const int32_t iy = int32_t(y);
            const double dy = double(iy);
            const double fl = dy > y ? dy - 1.0 : dy;
            const double r = x - 2.0 * fl;
            const double m = r > 1.0 ? 2.0 - r : r;
            f = r >= 0.0 ? m : 0.0;
        } else {
            const int32_t ix = int32_t(x);
            const double dx = double(ix);
            const double fl = dx > x ? dx - 1.0 : dx;
            const double r = x - fl;
            f = ((r >= 0.0) & (r < 1.0)) ? r : 0.0;
        }
        const int32_t i = int32_t(f * extent);
        out[k] = i > last ? last : i;
    }
    return bad == 0;
}

void wrapIndexMode(GltfWrap mode, const double* in, int n, double extent, int32_t last,
                   int32_t* out, bool& ok) {
    switch (mode) {
    case GltfWrap::Clamp: ok = wrapIndex<GltfWrap::Clamp>(in, n, extent, last, out) && ok; break;
    case GltfWrap::Mirror: ok = wrapIndex<GltfWrap::Mirror>(in, n, extent, last, out) && ok; break;
    case GltfWrap::Repeat:
    default: ok = wrapIndex<GltfWrap::Repeat>(in, n, extent, last, out) && ok; break;
    }
}

// The byte offset of the texel for (u, v), by the scalar wrap functions (exact for any input).
inline int64_t texOffsetSlow(const GroupCtx& g, double u, double v) {
    const double uu = wrapUv(u, g.ws), vv = wrapUv(v, g.wt);
    int64_t x = int64_t(uu * double(g.w));
    int64_t y = int64_t(vv * double(g.h));
    if (x > g.w - 1) x = g.w - 1;
    if (y > g.h - 1) y = g.h - 1;
    return (y * g.w + x) * 4;
}

// Texel byte offsets of the chunk (phase 1b).
TV_VEC_CLONES void texCombine(const int32_t* __restrict tx, const int32_t* __restrict ty, int n,
                              int32_t w, int32_t* __restrict out) {
    for (int k = 0; k < n; ++k) out[k] = (ty[k] * w + tx[k]) * 4;
}

// The samples of one grid row (s = i / nb) for columns ja..jb, all unfolded (Folded false: s + t <=
// 1, so ss = s and tt = t) or all folded, in chunks. Per chunk: (1) positions, voxels (vector
// loops); (2) when colours are needed, the texel offsets and vertex colours (vector loops); (3)
// per sample, in order: classify its voxel (outside the region: dropped; in the recorded range:
// counted and recorded; else counted only), shade, and update the voxel's slot.
template <bool Folded>
void runSegment(const SegCtx& S, int64_t ja, int64_t jb) {
    if (ja > jb) return;
    Scratch& sc = *S.sc;
    sc.recs.ensureExtra(size_t(jb - ja + 1));
    Rec* w = sc.recs.p.get() + sc.recs.n;
    uint32_t* const slotOf = sc.slotOf.data();
    const bool needShade = S.cutout;
    const GroupCtx& G = *S.G;
    // Locals: the stores below cannot be assumed not to alias the context.
    const bool cutout = S.cutout, constBase = S.constBase, textured = S.textured, colConst = S.colConst;
    const bool huge = G.huge;
    const uint8_t* const data = G.data;
    const float* const lf0 = G.lf[0];
    const float* const lf1 = G.lf[1];
    const float* const lf2 = G.lf[2];
    const float* const at = G.at;
    const float cutoff = G.cutoff;
    const float cfK[4] = {S.cf[0], S.cf[1], S.cf[2], S.cf[3]};
    const float baseK[3] = {S.baseK[0], S.baseK[1], S.baseK[2]};
    const float alphaK = S.alphaK;
    const uint32_t ltri = S.ltri;
    const uint32_t face = S.face;
    static const uint8_t white[4] = {255, 255, 255, 255};
    const bool wantTex = S.textured && !S.constBase;
    const bool wantCol = !S.colConst && !S.constBase;
    Batch& B = sc.batch;
    const double* const levelArr = S.faceAxis == 0 ? B.p0 : (S.faceAxis == 1 ? B.p1 : B.p2);
    const double sgn = S.levelSign;
    for (int64_t jc = ja; jc <= jb; jc += kChunk) {
        const int n = int(std::min<int64_t>(kChunk, jb - jc + 1));
        genPositions<Folded>(S, double(jc), n, B);
        if (wantTex) {
            genUV<Folded>(S, n, B);
            bool ok = true;
            wrapIndexMode(G.ws, B.uu, n, double(G.w), int32_t(G.w - 1), B.tx, ok);
            wrapIndexMode(G.wt, B.vv, n, double(G.h), int32_t(G.h - 1), B.ty, ok);
            if (ok && !G.huge) texCombine(B.tx, B.ty, n, int32_t(G.w), B.tix);
            else if (!G.huge)
                for (int k = 0; k < n; ++k) B.tix[k] = int32_t(texOffsetSlow(G, B.uu[k], B.vv[k]));
        }
        if (wantCol) genColour<Folded>(S, n, B);
        for (int k = 0; k < n; ++k) {
            const int32_t cls = B.cls[k];
            if (cls == 0) continue;
            const bool isRec = cls == 2;
            float base[3] = {0, 0, 0};
            bool opaque = true;
            if (isRec || needShade) {
                if (constBase) {
                    base[0] = baseK[0];
                    base[1] = baseK[1];
                    base[2] = baseK[2];
                    opaque = !cutout || alphaK >= cutoff;
                } else {
                    const uint8_t* tex = !textured ? white
                                         : (huge ? data + texOffsetSlow(G, B.uu[k], B.vv[k])
                                                 : data + B.tix[k]);
                    float c0f, c1f, c2f, c3f;
                    if (colConst) {
                        c0f = cfK[0];
                        c1f = cfK[1];
                        c2f = cfK[2];
                        c3f = cfK[3];
                    } else {
                        c0f = B.cf[0][k];
                        c1f = B.cf[1][k];
                        c2f = B.cf[2][k];
                        c3f = B.cf[3][k];
                    }
                    base[0] = lf0[tex[0]] * c0f;
                    base[1] = lf1[tex[1]] * c1f;
                    base[2] = lf2[tex[2]] * c2f;
                    opaque = !cutout || at[tex[3]] * c3f >= cutoff;
                }
            }
            const uint32_t key = uint32_t(B.key[k]);
            uint32_t sl = slotOf[key];
            if (sl == kNoSlot) {
                sl = uint32_t(sc.slots.size());
                slotOf[key] = sl;
                sc.slots.push_back(Slot{key | (isRec ? kRecFlag : 0u), 0, 0, 0});
            }
            Slot& sp = sc.slots[sl];
            ++sp.tot;
            if (!opaque) continue;
            ++sp.opq;
            if (!isRec) continue;
            ++sp.rc;
            w->slot = sl;
            w->tri = ltri;
            w->level = sgn * levelArr[k];
            w->base[0] = base[0];
            w->base[1] = base[1];
            w->base[2] = base[2];
            w->face = face;
            ++w;
        }
    }
    sc.recs.n = size_t(w - sc.recs.p.get());
}

// Evaluates every sample of triangle ti whose voxel lies in the region [R0, R0 + kRegion): counts
// them into their voxel's slot and records the opaque ones of the voxels in [recLo, recHi]
// (region-local, inclusive). The expressions are those of forEachSample, with the sums that do not
// depend on the column hoisted out of the column loop.
void sampleTriangleBlock(const Impl& I, uint32_t ti, const int64_t R0[3], const int64_t B0[3],
                         const int64_t B1[3], const int64_t recLo[3], const int64_t recHi[3], const int64_t samLo[3],
                         const int64_t samHi[3], Scratch& sc) {
    const SoupTriangle& T = I.soup->triangles[ti];
    TriPrep R;
    if (!prepTriangle(T, I.settings.sampleSpacing, R)) return;
    RowClip K;
    int64_t i0 = 0, i1 = R.nb;
    if (!setupClip(R, B0, B1, K, i0, i1)) return;

    SegCtx S;
    S.A = R.A;
    S.dB = R.dB;
    S.dC = R.dC;
    S.g = R.g;
    S.nk = R.nk;
    for (int q = 0; q < 2; ++q) {
        S.uvA[q] = R.uvA[q];
        S.duvB[q] = R.duvB[q];
        S.duvC[q] = R.duvC[q];
    }
    for (int q = 0; q < 4; ++q) {
        S.colA[q] = R.colA[q];
        S.dcolB[q] = R.dcolB[q];
        S.dcolC[q] = R.dcolC[q];
    }
    S.ncd = double(R.nc);
    S.faceAxis = R.faceAxis;
    S.levelSign = R.faceNeg ? -1.0 : 1.0;
    for (int c = 0; c < 3; ++c) {
        S.R0[c] = int32_t(R0[c]);
        S.recLo[c] = int32_t(recLo[c]);
        S.recHi[c] = int32_t(recHi[c]);
        S.samLo[c] = int32_t(samLo[c]);
        S.samHi[c] = int32_t(samHi[c]);
    }
    S.G = &I.gctx[T.group];
    S.cutout = S.G->cutout;
    S.textured = S.G->data != nullptr;
    // A vertex colour equal at all three corners interpolates to colA + 0 + 0 (ss and tt are
    // finite and non-negative, the differences exactly 0), whatever the sample.
    S.colConst = R.colConst;
    for (int q = 0; q < 4; ++q) S.cf[q] = float((R.colA[q] + 0.0) + 0.0);
    S.constBase = false;
    S.baseK[0] = S.baseK[1] = S.baseK[2] = 0.0f;
    S.alphaK = 1.0f;
    if (S.colConst && !S.textured) {
        // No texture: the colour is the same for every sample.
        S.constBase = true;
        for (int c = 0; c < 3; ++c) S.baseK[c] = S.G->lf[c][255] * S.cf[c];
        S.alphaK = S.G->at[255] * S.cf[3];
    }
    S.face = uint32_t(R.face);
    S.sc = &sc;
    S.ltri = uint32_t(sc.btris.size());
    sc.btris.push_back(BlockTri{R.n, T.group});
    const size_t recStart = sc.recs.n;

    for (int64_t i = i0; i <= i1; ++i) {
        const double s = double(i) / double(R.nb);
        int64_t jlo = 0, jhi = R.nc;
        if (!rowColumns(R, K, s, jlo, jhi)) continue;
        // The columns with s + t > 1 (folded) are a suffix: t = j / nc is non-decreasing in j, and
        // so is the rounded sum.
        int64_t jf = R.nc + 1;
        if (s > 0.0) {
            jf = std::clamp<int64_t>(int64_t((1.0 - s) * S.ncd), 0, R.nc + 1);
            while (jf > 0 && s + double(jf - 1) / S.ncd > 1.0) --jf;
            while (jf <= R.nc && !(s + double(jf) / S.ncd > 1.0)) ++jf;
        }
        S.s = s;
        for (int c = 0; c < 3; ++c) S.X0[c] = R.A[c] + s * R.dB[c];
        S.U0 = R.uvA[0] + s * R.duvB[0];
        S.V0 = R.uvA[1] + s * R.duvB[1];
        for (int q = 0; q < 4; ++q) S.C0[q] = R.colA[q] + s * R.dcolB[q];
        runSegment<false>(S, jlo, std::min(jhi, jf - 1));
        runSegment<true>(S, std::max(jlo, jf), jhi);
    }
    if (sc.recs.n == recStart) sc.btris.pop_back();
}


// Builds the sorted crossing list of axis a for the region's lines.
// With aLo <= aHi only the triangles whose extent along a meets [aLo, aHi] cross; with `need`
// (two words per u row, bit v) only the lines whose bit is set are computed.
void buildLines(const Impl& I, int a, const int64_t R0[3], const int64_t samLo[3],
                const int64_t samHi[3], Scratch& sc, double aLo = 1.0, double aHi = 0.0,
                const uint64_t* need = nullptr) {
    const TriangleSoup& soup = *I.soup;
    const int u = (a + 1) % 3, v = (a + 2) % 3;
    sc.tris.clear();
    gather2Box(I, a, R0[u] + samLo[u] - 2, R0[u] + samHi[u] + 3, R0[v] + samLo[v] - 2,
               R0[v] + samHi[v] + 3, double(R0[u] + samLo[u]) - 1.0, double(R0[u] + samHi[u]) + 2.0,
               double(R0[v] + samLo[v]) - 1.0, double(R0[v] + samHi[v]) + 2.0, sc.tris);
    sortUnique(sc.tris);
    sc.raw.clear();
    for (uint32_t ti : sc.tris) {
        const SoupTriangle& T = soup.triangles[ti];
        const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
        const V3 n = v3cross(v3sub(P[1], P[0]), v3sub(P[2], P[0]));
        const double na = n[a];
        if (na == 0.0) continue;
        if (aLo <= aHi && (std::max({P[0][a], P[1][a], P[2][a]}) < aLo ||
                           std::min({P[0][a], P[1][a], P[2][a]}) > aHi))
            continue;
        const int o = na > 0.0 ? 1 : -1;
        double mnu = kInf, mxu = -kInf, mnv = kInf, mxv = -kInf;
        for (int k = 0; k < 3; ++k) {
            mnu = std::min(mnu, P[k][u]);
            mxu = std::max(mxu, P[k][u]);
            mnv = std::min(mnv, P[k][v]);
            mxv = std::max(mxv, P[k][v]);
        }
        const int64_t ul = std::max<int64_t>(samLo[u], floorToInt(mnu - 0.5) - R0[u] - 1);
        const int64_t uh = std::min<int64_t>(samHi[u], floorToInt(mxu - 0.5) - R0[u] + 1);
        const int64_t vl = std::max<int64_t>(samLo[v], floorToInt(mnv - 0.5) - R0[v] - 1);
        const int64_t vh = std::min<int64_t>(samHi[v], floorToInt(mxv - 0.5) - R0[v] + 1);
        ProjEdge ed[3];
        projEdges(P, a, double(o), ed);
        const double od = double(o);
        for (int64_t uu = ul; uu <= uh; ++uu) {
            if (need != nullptr && need[2 * uu] == 0 && need[2 * uu + 1] == 0) continue;
            const double cu = double(R0[u] + uu) + 0.5;
            // The parts of the tests and of the crossing position that only depend on the column.
            const double t2[3] = {ed[0].dV * (cu - ed[0].lu), ed[1].dV * (cu - ed[1].lu),
                                  ed[2].dV * (cu - ed[2].lu)};
            const double nu = n[u] * (cu - P[0][u]);
            for (int64_t vv = vl; vv <= vh; ++vv) {
                if (need != nullptr && !((need[2 * uu + vv / 64] >> (vv % 64)) & 1)) continue;
                const double cv = double(R0[v] + vv) + 0.5;
                if (!insideColumn(ed, t2, od, cv)) continue;
                const double x = P[0][a] - (nu + n[v] * (cv - P[0][v])) / na;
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
// Per block: (1) every sample landing in the region, counted into its voxel's slot, and recorded
// when its voxel's attributes are wanted; (2) a voxel is a surface voxel by its slot's counts, the
// records are grouped by slot (stable, so a slot's samples stay in (triangle, i, j) order); (3) the
// crossings of the three axes through the region's lines; (4) interior voxels (kept inside
// voxels); (5) attributes of the block's surface and interior voxels.
void computeBlockBody(const Impl& I, const int64_t R0[3], const int64_t W0[3], const int64_t W1[3],
                      Scratch& sc, std::vector<VoxelOut>& out, std::vector<uint32_t>& rows) {
    const TriangleSoup& soup = *I.soup;
    const VoxelizeSettings& S = I.settings;
    // Region-local voxels whose attributes are wanted: the block's voxels inside the window.
    int64_t recLo[3], recHi[3];
    for (int c = 0; c < 3; ++c) {
        recLo[c] = std::max<int64_t>(1, W0[c] - R0[c]);
        recHi[c] = std::min<int64_t>(kBlock, W1[c] - 1 - R0[c]);
    }

    // What a window voxel's result depends on: its own samples (counts, records), its six
    // neighbours' solidity (their sample counts, and whether they are kept interior voxels:
    // the lines through them), and the lines through itself. So samples and lines are only
    // needed in the window grown by one voxel (clipped to the region), the sample box.
    int64_t samLo[3], samHi[3], S1[3], S0[3];
    for (int c = 0; c < 3; ++c) {
        samLo[c] = std::max<int64_t>(0, recLo[c] - 1);
        samHi[c] = std::min<int64_t>(kRegion - 1, recHi[c] + 1);
        S0[c] = R0[c] + samLo[c];
        S1[c] = R0[c] + samHi[c] + 1;
    }

    // 1. Samples landing in the sample box.
    sc.tris.clear();
    {
        // Triangles whose bounds meet the sample box (setupClip's test, with the same padding and
        // slack for the float bounds).
        double blo[3], bhi[3];
        for (int c = 0; c < 3; ++c) {
            blo[c] = double(S0[c]) - kClipPad;
            bhi[c] = double(S1[c]) + kClipPad;
        }
        gather3Box(I, S0[0] - 1, S1[0] + 1, S0[1] - 1, S1[1] + 1, S0[2] - 1, S1[2] + 1, blo, bhi,
                   sc.tris);
    }
    sortUnique(sc.tris);
    for (uint32_t ti : sc.tris) sampleTriangleBlock(I, ti, R0, S0, S1, recLo, recHi, samLo, samHi, sc);

    // 2. Surface voxels: opaque >= 1 and opaque >= cutoutCoverage * total.
    const size_t nslots = sc.slots.size();
    size_t nSurfRec = 0;
    for (size_t sl = 0; sl < nslots; ++sl) {
        const Slot& sp = sc.slots[sl];
        if (sp.opq >= 1 && double(sp.opq) >= S.cutoutCoverage * double(sp.tot)) {
            sc.vstate[sp.key & ~kRecFlag] |= kSurfaceBit;
            if (sp.key & kRecFlag) ++nSurfRec;
        }
    }
    // Records grouped by slot, in sample order inside each slot (counting sort, stable).
    if (nSurfRec != 0) {
        sc.slotOff.resize(nslots);
        uint32_t acc = 0;
        for (size_t sl = 0; sl < nslots; ++sl) {
            sc.slotOff[sl] = acc;
            acc += sc.slots[sl].rc;
        }
        sc.sorted.n = 0;
        sc.sorted.ensureExtra(sc.recs.n);
        const Rec* src = sc.recs.p.get();
        Rec* dst = sc.sorted.p.get();
        uint32_t* off = sc.slotOff.data();
        for (size_t i = 0; i < sc.recs.n; ++i) dst[off[src[i].slot]++] = src[i];
        sc.sorted.n = sc.recs.n;
    }

    // 3. Line crossings: only the axes the interior test reads (none for Fill::Shell; the x line
    //    alone for shellDepth 0).
    // A thin window (a slab) uses the two-phase interior pass: the crossings near the window give
    // the candidate voxels (a voxel is kept only within shellDepth of a crossing on one of its axis
    // lines), and only the x-lines through candidates are then built from every triangle (the
    // winding number needs the whole line).
    int64_t samVol = 1;
    for (int c = 0; c < 3; ++c) samVol *= samHi[c] - samLo[c] + 1;
    const bool twoPhase = S.fill == Fill::Solid && S.shellDepth > 0.0 && samVol * 5 < int64_t(kRegionVol) * 2;
    bool any = nslots > 0;
    if (S.fill == Fill::Solid) {
        for (int a = 0; a < 3; ++a) {
            if (a != 0 && S.shellDepth <= 0.0) continue;
            if (twoPhase)
                buildLines(I, a, R0, samLo, samHi, sc, double(R0[a] + samLo[a]) - S.shellDepth - 2.0,
                           double(R0[a] + samHi[a]) + S.shellDepth + 3.0);
            else
                buildLines(I, a, R0, samLo, samHi, sc);
            any = any || !sc.lines[a].cr.empty();
        }
    }
    if (!any) return;
    const Lines& X0 = sc.lines[0];

    // 4. Interior voxels: inside (W != 0) and kept. Shell depth 0 keeps every inside voxel;
    //    otherwise a voxel is kept when some crossing on one of its axis lines is within
    //    shellDepth of its centre (the header's min over the three distances). Surface voxels
    //    may be listed; they are skipped on output and count as solid.
    uint8_t* const vstate = sc.vstate.data();
    if (S.fill == Fill::Solid && S.shellDepth <= 0.0) {
        // Every inside voxel: spans (x_m, x_{m+1}] of each x-line with W != 0.
        for (int64_t ly = samLo[1]; ly <= samHi[1]; ++ly)
          for (int64_t lz = samLo[2]; lz <= samHi[2]; ++lz) {
            const uint32_t l = uint32_t(ly * kRegion + lz);
            const uint32_t s = X0.start[l], e = X0.start[l + 1];
            for (uint32_t m = s; m < e; ++m) {
                const int32_t W = X0.pref[m + 1] - X0.pref[s];
                if (W == 0) continue;
                const double xm = X0.cr[m].x;
                const double xn = m + 1 < e ? X0.cr[m + 1].x : kInf;
                const double base = double(R0[0]) + 0.5;
                const int64_t k0 = std::max(samLo[0], clampLocal(floorD(xm - base) - 1));
                const int64_t k1 = std::min(samHi[0], xn < kInf ? clampLocal(ceilD(xn - base) + 1) : kRegion - 1);
                for (int64_t k = k0; k <= k1; ++k) {
                    const double c = base + double(k);
                    if (!(c > xm && c <= xn)) continue;
                    const uint32_t key = keyOf(k, ly, lz);
                    if (vstate[key] & kInteriorBit) continue;
                    vstate[key] |= kInteriorBit;
                    sc.interior.push_back(key);
                }
            }
        }
    } else if (S.fill == Fill::Solid) {
        const double depth = S.shellDepth;
        if (twoPhase) {
            sc.need.assign(size_t(2 * kRegion), 0);
            sc.cand.clear();
        }
        for (int a = 0; a < 3; ++a) {
            const int u = (a + 1) % 3, v = (a + 2) % 3;
            const Lines& X = sc.lines[a];
            for (int64_t lu = samLo[u]; lu <= samHi[u]; ++lu)
              for (int64_t lv = samLo[v]; lv <= samHi[v]; ++lv) {
                const uint32_t l = uint32_t(lu * kRegion + lv);
                const uint32_t s = X.start[l], e = X.start[l + 1];
                if (s == e) continue;
                for (uint32_t m = s; m < e; ++m) {
                    const double x = X.cr[m].x;
                    const double base = x - double(R0[a]) - 0.5;
                    // Crossings whose shell range misses the region contribute nothing.
                    const double kLo = floorD(base - depth) - 1.0;
                    const double kHi = ceilD(base + depth) + 1.0;
                    if (kHi < 0.0 || kLo > double(kRegion - 1)) continue;
                    const int64_t k0 = std::max(samLo[a], clampLocal(kLo));
                    const int64_t k1 = std::min(samHi[a], clampLocal(kHi));
                    for (int64_t k = k0; k <= k1; ++k) {
                        // The exact header test for this axis: |x_a - c_a| <= shellDepth.
                        const double c = double(R0[a] + k) + 0.5;
                        if (!(std::fabs(x - c) <= depth)) continue;
                        int64_t L[3];
                        L[a] = k;
                        L[u] = lu;
                        L[v] = lv;
                        const uint32_t key = keyOf(L[0], L[1], L[2]);
                        const uint8_t st = vstate[key];
                        if (st & kCheckedBit) continue; // checked (other axis or crossing)
                        vstate[key] = uint8_t(st | kCheckedBit);
                        sc.checked.push_back(key);
                        if (st & kSurfaceBit) continue; // surface voxel
                        const uint32_t l0 = lineOf(0, L);
                        if (twoPhase) {
                            sc.cand.push_back(key);
                            sc.need[size_t(2 * L[1] + L[2] / 64)] |= uint64_t(1) << (L[2] % 64);
                            continue;
                        }
                        const double c0 = double(R0[0] + L[0]) + 0.5;
                        if (windingAt(X0, X0.start[l0], X0.start[l0 + 1], c0) == 0) continue;
                        vstate[key] |= kInteriorBit;
                        sc.interior.push_back(key);
                    }
                }
            }
        }
    }

    if (twoPhase && !sc.cand.empty()) {
        // Phase two: the x-lines through the candidates, from every triangle.
        buildLines(I, 0, R0, samLo, samHi, sc, 1.0, 0.0, sc.need.data());
        for (uint32_t key : sc.cand) {
            const uint32_t kr = uint32_t(kRegion);
            const uint32_t lx = key % kr, ly = (key / kr) % kr, lz = key / (kr * kr);
            const uint32_t l0 = ly * uint32_t(kRegion) + lz;
            const double c0 = double(R0[0] + lx) + 0.5;
            if (windingAt(X0, X0.start[l0], X0.start[l0 + 1], c0) == 0) continue;
            vstate[key] |= kInteriorBit;
            sc.interior.push_back(key);
        }
    }

    // Solid test of a region voxel: surface, or kept interior.
    auto isSolid = [&](int64_t key) {
        return (vstate[uint32_t(key)] & (kSurfaceBit | kInteriorBit)) != 0;
    };

    // 5. Output ------------------------------------------------------------------------------
    auto surfaceVoxel = [&](uint32_t sl) -> voxel::VoxelAttr {
        const Slot& sp = sc.slots[sl];
        const uint32_t key = sp.key & ~kRecFlag;
        const Rec* const r0 = sc.sorted.p.get() + (sc.slotOff[sl] - sp.rc);
        const Rec* const r1 = r0 + sp.rc;
        // The samples of one triangle are consecutive in a slot (samples are generated triangle by
        // triangle), and a triangle has one face: a run shares its face, group and normal.
        sc.runs.clear();
        double top[6] = {-kInf, -kInf, -kInf, -kInf, -kInf, -kInf};
        for (const Rec* r = r0; r != r1;) {
            const uint32_t tri = r->tri;
            double mx = r->level;
            const Rec* e = r + 1;
            for (; e != r1 && e->tri == tri; ++e) mx = std::max(mx, e->level);
            sc.runs.push_back(Run{r, e, tri, r->face, mx});
            top[r->face] = std::max(top[r->face], mx);
            r = e;
        }
        // The outermost layer of each face, and which faces look out to an empty voxel.
        double thr[6];
        for (int f = 0; f < 6; ++f) thr[f] = top[f] - kOutermostLayer;
        const int64_t stride[3] = {1, kRegion, kRegionArea};
        bool open[6];
        for (int f = 0; f < 6; ++f) {
            const int64_t st = stride[f / 2];
            open[f] = !isSolid(int64_t(key) + ((f & 1) ? -st : st));
        }
        // The outermost samples of the open faces; if there are none, of all faces: a run has an
        // outermost sample iff its highest level reaches the threshold.
        bool useOpen = false;
        for (const Run& run : sc.runs)
            if (open[run.face] && run.maxLevel >= thr[run.face]) useOpen = true;
        sc.gacc.clear();
        V3 nsum = {0, 0, 0};
        double nx = 0.0, ny = 0.0, nz = 0.0;
        for (const Run& run : sc.runs) {
            if (useOpen && !open[run.face]) continue;
            const double th = thr[run.face];
            if (!(run.maxLevel >= th)) continue;
            const BlockTri& bt = sc.btris[run.tri];
            GroupAcc* cur = nullptr;
            for (GroupAcc& ga : sc.gacc)
                if (ga.group == bt.group) {
                    cur = &ga;
                    break;
                }
            if (cur == nullptr) {
                sc.gacc.push_back(GroupAcc{bt.group, 0, {0, 0, 0}});
                cur = &sc.gacc.back();
            }
            const double bn0 = bt.n[0], bn1 = bt.n[1], bn2 = bt.n[2];
            uint32_t count = 0;
            double c0 = cur->csum[0], c1 = cur->csum[1], c2 = cur->csum[2];
            for (const Rec* r = run.b; r != run.e; ++r) {
                if (!(r->level >= th)) continue;
                nx += bn0;
                ny += bn1;
                nz += bn2;
                ++count;
                c0 += double(r->base[0]);
                c1 += double(r->base[1]);
                c2 += double(r->base[2]);
            }
            cur->count += count;
            cur->csum[0] = c0;
            cur->csum[1] = c1;
            cur->csum[2] = c2;
        }
        nsum = {nx, ny, nz};
        // The group with the most chosen samples (ties: the lowest group index).
        const GroupAcc* bestAcc = nullptr;
        uint32_t best = 0, bestCount = 0;
        for (const GroupAcc& ga : sc.gacc)
            if (ga.count > bestCount || (ga.count == bestCount && ga.group < best)) {
                best = ga.group;
                bestCount = ga.count;
                bestAcc = &ga;
            }
        const double cnt = double(bestCount);
        const Rgb8 srgb{linearToSrgb8Fast(float(bestAcc->csum[0] / cnt)),
                        linearToSrgb8Fast(float(bestAcc->csum[1] / cnt)),
                        linearToSrgb8Fast(float(bestAcc->csum[2] / cnt))};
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
    // fixes the centre (cu, cv) and the crossing fixes the triangle), so the attribute is reused
    // while consecutive voxels of a row choose the same crossing.
    struct InteriorMemo {
        bool valid = false;
        uint32_t chosen = 0;
        voxel::VoxelAttr attr{};
    };
    // The interior voxel at region-local (lx, ly, lz) of the row whose x-line crossings are
    // [s, e); `idx` is the first crossing at or after the previous voxel's centre (monotone along
    // the row).
    auto interiorVoxel = [&](int64_t lx, int64_t ly, int64_t lz, uint32_t s, uint32_t e,
                             uint32_t& idx, InteriorMemo& memo) -> voxel::VoxelAttr {
        const double c0 = double(R0[0] + lx) + 0.5;
        while (idx < e && X0.cr[idx].x < c0) ++idx;
        // Nearest crossing: the last one below c0 or the first one at or above it (ties: the
        // smaller x, then the lower triangle index, which the sort order gives).
        uint32_t chosen = idx;
        if (idx > s && (idx == e || c0 - X0.cr[idx - 1].x <= X0.cr[idx].x - c0)) {
            chosen = idx - 1;
            while (chosen > s && X0.cr[chosen - 1].x == X0.cr[idx - 1].x) --chosen;
        }
        if (memo.valid && memo.chosen == chosen) return memo.attr;
        const double cu = double(R0[1] + ly) + 0.5;
        const double cv = double(R0[2] + lz) + 0.5;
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
        shadeAtD(I.gctx[T.group], uu, vv, col, base, alpha);
        const Rgb8 srgb{linearToSrgb8Fast(base[0]), linearToSrgb8Fast(base[1]), linearToSrgb8Fast(base[2])};
        const uint32_t pi = nearestCached(sc.near, I, T.group, srgb);
        voxel::VoxelAttr attr;
        attr.material = soup.groups[T.group].palette[pi].material;
        attr.normal = 0;
        memo = InteriorMemo{true, chosen, attr};
        return attr;
    };

    // Rows of the block's voxels in the window, in (z, y, x) order: a surface voxel (its slot is
    // recorded: it lies in the window), or a kept interior voxel that is not a surface voxel.
    const bool anyInterior = !sc.interior.empty();
    const size_t outBase = out.size();
    size_t rowIdx = 0;
    for (int64_t lz = recLo[2]; lz <= recHi[2]; ++lz)
        for (int64_t ly = recLo[1]; ly <= recHi[1]; ++ly) {
            rows[rowIdx++] = uint32_t(out.size() - outBase);
            const uint8_t* const row = vstate + keyOf(0, ly, lz);
            uint32_t s = 0, e = 0, idx = 0;
            bool haveLine = false;
            InteriorMemo memo;
            for (int64_t lx = recLo[0]; lx <= recHi[0];) {
                if (lx + 8 <= recHi[0] + 1) { // skip empty runs a word at a time
                    uint64_t word;
                    std::memcpy(&word, row + lx, 8);
                    if (word == 0) {
                        lx += 8;
                        continue;
                    }
                }
                const uint8_t st = row[lx];
                if (st & kSurfaceBit) {
                    const uint32_t key = keyOf(lx, ly, lz);
                    VoxelOut o;
                    o.p = ivec3(int32_t(R0[0] + lx), int32_t(R0[1] + ly), int32_t(R0[2] + lz));
                    o.attr = surfaceVoxel(sc.slotOf[key]);
                    out.push_back(o);
                } else if ((st & kInteriorBit) && anyInterior) {
                    if (!haveLine) {
                        haveLine = true;
                        const uint32_t l0 = uint32_t(ly * kRegion + lz);
                        s = X0.start[l0];
                        e = X0.start[l0 + 1];
                        idx = s;
                    }
                    VoxelOut o;
                    o.p = ivec3(int32_t(R0[0] + lx), int32_t(R0[1] + ly), int32_t(R0[2] + lz));
                    o.attr = interiorVoxel(lx, ly, lz, s, e, idx, memo);
                    out.push_back(o);
                }
                ++lx;
            }
        }
    rows[rowIdx] = uint32_t(out.size() - outBase);
}

// Appends the block's voxels to out, row by row (z, then y, then x) over the rows of the block's
// part of the window: rows[r] is where row r starts (rows has one more entry than there are rows).
void computeBlock(const Impl& I, const int64_t R0[3], const int64_t W0[3], const int64_t W1[3],
                  Scratch& sc, std::vector<VoxelOut>& out, std::vector<uint32_t>& rows) {
    int64_t nrows = 1;
    for (int c = 1; c < 3; ++c)
        nrows *= std::min<int64_t>(kBlock, W1[c] - 1 - R0[c]) - std::max<int64_t>(1, W0[c] - R0[c]) + 1;
    rows.assign(size_t(nrows) + 1, 0);
    sc.prepare();
    computeBlockBody(I, R0, W0, W1, sc, out, rows);
    sc.finish();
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
    std::vector<GroupCtx> gctx(soup.groups.size());
    for (size_t g = 0; g < soup.groups.size(); ++g) makeGroupCtx(soup.groups[g], gctx[g]);
    for (uint32_t ti = 0; ti < soup.triangles.size(); ++ti) {
        if (out.size() >= kMaxColourSamples) return;
        forEachSample(soup, gctx.data(), ti, spacing, nullptr, nullptr, [&](const SampleInfo& s) {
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
    acc->gctx.resize(soup.groups.size());
    for (size_t g = 0; g < soup.groups.size(); ++g) makeGroupCtx(soup.groups[g], acc->gctx[g]);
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

// The calling thread's scratch, reset for I's nearest cache when it last served another Voxelizer.
static Scratch& threadScratch(const Impl& I) {
    thread_local Scratch sc;
    if (sc.owner != I.serial) {
        sc.owner = I.serial;
        sc.near = NearestCache{};
    }
    return sc;
}

// Every voxel of the window [lo, hi) (inside the bounds), appended to out in (z, y, x) order.
// One scratch per thread, reused across calls. The blocks of a row of blocks (same z and y block
// index) are computed one by one, each in (z, y, x) order; their rows are then interleaved.
void voxelizeWindow(const Impl& I, ivec3 lo, ivec3 hi, std::vector<VoxelOut>& out) {
    const int64_t W0[3] = {lo.x, lo.y, lo.z};
    const int64_t W1[3] = {hi.x, hi.y, hi.z};
    Scratch& sc = threadScratch(I);
    const int64_t bx0 = floorDiv(W0[0], kBlock), bx1 = floorDiv(W1[0] - 1, kBlock);
    const int64_t by0 = floorDiv(W0[1], kBlock), by1 = floorDiv(W1[1] - 1, kBlock);
    const size_t nbx = size_t(bx1 - bx0 + 1), nby = size_t(by1 - by0 + 1);
    if (sc.bout.size() < nbx * nby) {
        sc.bout.resize(nbx * nby);
        sc.brow.resize(nbx * nby);
    }
    for (int64_t bz = floorDiv(W0[2], kBlock); bz <= floorDiv(W1[2] - 1, kBlock); ++bz) {
        size_t total = 0;
        for (size_t j = 0; j < nby; ++j)
            for (size_t i = 0; i < nbx; ++i) {
                const size_t k = j * nbx + i;
                const int64_t R0[3] = {(bx0 + int64_t(i)) * kBlock - 1, (by0 + int64_t(j)) * kBlock - 1,
                                       bz * kBlock - 1};
                sc.bout[k].clear();
                computeBlock(I, R0, W0, W1, sc, sc.bout[k], sc.brow[k]);
                total += sc.bout[k].size();
            }
        // Interleave: for each z, each y block, each row: the row of every block in x order.
        const int64_t nlz = std::min(W1[2], bz * kBlock + kBlock) - std::max(W0[2], bz * kBlock);
        out.reserve(out.size() + total);
        for (int64_t lz = 0; lz < nlz; ++lz)
            for (size_t j = 0; j < nby; ++j) {
                const size_t nly = (sc.brow[j * nbx].size() - 1) / size_t(nlz);
                for (size_t ly = 0; ly < nly; ++ly) {
                    const size_t r = size_t(lz) * nly + ly;
                    for (size_t i = 0; i < nbx; ++i) {
                        const size_t k = j * nbx + i;
                        const VoxelOut* b = sc.bout[k].data();
                        out.insert(out.end(), b + sc.brow[k][r], b + sc.brow[k][r + 1]);
                    }
                }
            }
    }
}

void Voxelizer::voxelize(ivec3 wMin, ivec3 wMax, std::vector<VoxelOut>& out) const {
    voxelize(wMin, wMax, out, 1);
}

// Threads take whole z layers of the window (one 64-voxel block row each: the block grid is
// aligned, so every block is computed by one layer and a voxel is only kept by the layer that
// holds its z). Each layer's output is in (z, y, x) order and the layers are concatenated in z
// order, so the result is the single-threaded output exactly.
void Voxelizer::voxelize(ivec3 wMin, ivec3 wMax, std::vector<VoxelOut>& out, uint32_t threads) const {
    if (m_empty) return;
    const ivec3 lo = max(wMin, m_min);
    const ivec3 hi = min(wMax, m_max);
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z) return;
    const Impl& I = *m_accel;
    const int64_t bz0 = floorDiv(lo.z, kBlock), bz1 = floorDiv(hi.z - 1, kBlock); // inclusive
    const size_t nLayers = size_t(bz1 - bz0 + 1);
    uint32_t nt = threads == 0 ? std::thread::hardware_concurrency() : threads;
    nt = std::min<uint32_t>(std::max<uint32_t>(nt, 1), uint32_t(std::min<size_t>(nLayers, 1u << 16)));
    if (nt <= 1) {
        voxelizeWindow(I, lo, hi, out);
        return;
    }
    std::vector<std::vector<VoxelOut>> parts(nLayers);
    std::atomic<size_t> next{0};
    std::vector<std::exception_ptr> errors(nt);
    auto work = [&](uint32_t worker) {
        try {
            for (;;) {
                const size_t li = next.fetch_add(1);
                if (li >= nLayers) return;
                const int64_t bz = bz0 + int64_t(li);
                const ivec3 l(lo.x, lo.y, int32_t(std::max<int64_t>(lo.z, bz * kBlock)));
                const ivec3 h(hi.x, hi.y, int32_t(std::min<int64_t>(hi.z, (bz + 1) * kBlock)));
                voxelizeWindow(I, l, h, parts[li]);
            }
        } catch (...) {
            errors[worker] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(nt - 1);
    for (uint32_t t = 1; t < nt; ++t) pool.emplace_back(work, t);
    work(0);
    for (std::thread& th : pool) th.join();
    for (const std::exception_ptr& e : errors)
        if (e) std::rethrow_exception(e);
    size_t total = out.size();
    for (const auto& p : parts) total += p.size();
    out.reserve(total);
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
}

namespace {

// Writes the voxels of one block (voxel + offset in tree coordinates) into the tree a brick at a
// time: bucket the voxels by 4x4x4 brick (counting sort over the at most 17^3 bricks a block
// spans), then merge each brick with what the tree holds there (voxels not produced stay) and
// write it with one descent. The result equals one tree.set per voxel.
struct BrickWriter {
    static constexpr int kSpan = 17; // bricks a 64-voxel run can touch per axis
    std::vector<uint32_t> cnt = std::vector<uint32_t>(size_t(kSpan) * kSpan * kSpan + 1);
    std::vector<uint32_t> ord;
    std::vector<voxel::VoxelAttr> old;

    void write(const std::vector<VoxelOut>& vox, ivec3 offset, voxel::VoxelTree& tree) {
        if (vox.empty()) return;
        // Brick index range of the block: from its first voxel's brick (every voxel of a block lies
        // within 64 voxels of any other along each axis).
        int32_t mn[3] = {INT32_MAX, INT32_MAX, INT32_MAX};
        for (const VoxelOut& v : vox) {
            mn[0] = std::min(mn[0], v.p.x + offset.x);
            mn[1] = std::min(mn[1], v.p.y + offset.y);
            mn[2] = std::min(mn[2], v.p.z + offset.z);
        }
        const int32_t b0[3] = {mn[0] >> 2, mn[1] >> 2, mn[2] >> 2};
        std::fill(cnt.begin(), cnt.end(), 0u);
        ord.resize(vox.size());
        auto idOf = [&](const VoxelOut& v) {
            const int32_t qx = (v.p.x + offset.x) >> 2, qy = (v.p.y + offset.y) >> 2,
                          qz = (v.p.z + offset.z) >> 2;
            return uint32_t(((qz - b0[2]) * kSpan + (qy - b0[1])) * kSpan + (qx - b0[0]));
        };
        for (const VoxelOut& v : vox) ++cnt[idOf(v) + 1];
        for (size_t i = 0; i + 1 < cnt.size(); ++i) cnt[i + 1] += cnt[i];
        // cnt[id] = start of brick id; fill through a moving cursor (restored by the scan below).
        std::vector<uint32_t>& cur = cnt;
        for (uint32_t i = 0; i < vox.size(); ++i) ord[cur[idOf(vox[i])]++] = i;
        // After the fill cur[id] = end of brick id (= start of id + 1).
        uint32_t start = 0;
        std::array<voxel::VoxelAttr, 64> slots;
        std::array<voxel::VoxelAttr, 64> packed;
        for (size_t id = 0; id + 1 < cnt.size(); ++id) {
            const uint32_t end = cnt[id];
            if (end == start) continue;
            const int32_t bz = int32_t(id / (kSpan * kSpan)), by = int32_t((id / kSpan) % kSpan),
                          bx = int32_t(id % kSpan);
            const ivec3 origin(int32_t(b0[0] + bx) * 4, int32_t(b0[1] + by) * 4, int32_t(b0[2] + bz) * 4);
            uint64_t mask = 0;
            for (uint32_t k = start; k < end; ++k) {
                const VoxelOut& v = vox[ord[k]];
                const uint32_t li = uint32_t(((v.p.x + offset.x) & 3) + 4 * ((v.p.y + offset.y) & 3) +
                                             16 * ((v.p.z + offset.z) & 3));
                slots[li] = v.attr;
                mask |= uint64_t(1) << li;
            }
            old.clear();
            const uint64_t oldMask = tree.readBrick(origin, &old);
            if (oldMask != 0) {
                size_t j = 0;
                for (uint64_t m = oldMask; m != 0; m &= m - 1) {
                    const uint32_t li = uint32_t(std::countr_zero(m));
                    if (!(mask >> li & 1)) slots[li] = old[j];
                    ++j;
                }
                mask |= oldMask;
            }
            uint32_t n = 0;
            for (uint64_t m = mask; m != 0; m &= m - 1) packed[n++] = slots[size_t(std::countr_zero(m))];
            tree.writeBrick(origin, mask, packed.data());
            start = end;
        }
    }
};

} // namespace

uint64_t Voxelizer::voxelizeInto(ivec3 wMin, ivec3 wMax, ivec3 offset, voxel::VoxelTree& tree) const {
    if (m_empty) return 0;
    // The window clipped to the bounds and to the tree (tree voxel = voxel + offset), once.
    const int64_t ext = tree.extent();
    int64_t lo[3] = {std::max<int64_t>(wMin.x, m_min.x), std::max<int64_t>(wMin.y, m_min.y),
                     std::max<int64_t>(wMin.z, m_min.z)};
    int64_t hi[3] = {std::min<int64_t>(wMax.x, m_max.x), std::min<int64_t>(wMax.y, m_max.y),
                     std::min<int64_t>(wMax.z, m_max.z)};
    const int64_t off[3] = {offset.x, offset.y, offset.z};
    for (int c = 0; c < 3; ++c) {
        lo[c] = std::max<int64_t>(lo[c], -off[c]);
        hi[c] = std::min<int64_t>(hi[c], ext - off[c]);
        if (lo[c] >= hi[c]) return 0;
    }
    const Impl& I = *m_accel;
    Scratch& sc = threadScratch(I);
    thread_local BrickWriter bw;
    if (sc.bout.empty()) {
        sc.bout.resize(1);
        sc.brow.resize(1);
    }
    uint64_t written = 0;
    for (int64_t bz = floorDiv(lo[2], kBlock); bz <= floorDiv(hi[2] - 1, kBlock); ++bz)
        for (int64_t by = floorDiv(lo[1], kBlock); by <= floorDiv(hi[1] - 1, kBlock); ++by)
            for (int64_t bx = floorDiv(lo[0], kBlock); bx <= floorDiv(hi[0] - 1, kBlock); ++bx) {
                const int64_t R0[3] = {bx * kBlock - 1, by * kBlock - 1, bz * kBlock - 1};
                sc.bout[0].clear();
                computeBlock(I, R0, lo, hi, sc, sc.bout[0], sc.brow[0]);
                written += sc.bout[0].size();
                bw.write(sc.bout[0], offset, tree);
            }
    return written;
}

namespace {

// Does the triangle meet the closed box [lo, hi]? (Separating axis test: box axes, plane, nine
// edge cross products; the slack is the caller's.)
bool triBoxOverlap(const V3 P[3], const double lo[3], const double hi[3]) {
    double c[3], h[3];
    for (int k = 0; k < 3; ++k) {
        c[k] = 0.5 * (lo[k] + hi[k]);
        h[k] = 0.5 * (hi[k] - lo[k]);
    }
    V3 v[3];
    for (int i = 0; i < 3; ++i) v[i] = {P[i][0] - c[0], P[i][1] - c[1], P[i][2] - c[2]};
    for (int k = 0; k < 3; ++k) {
        const double mn = std::min({v[0][size_t(k)], v[1][size_t(k)], v[2][size_t(k)]});
        const double mx = std::max({v[0][size_t(k)], v[1][size_t(k)], v[2][size_t(k)]});
        if (mn > h[k] || mx < -h[k]) return false;
    }
    const V3 e[3] = {v3sub(v[1], v[0]), v3sub(v[2], v[1]), v3sub(v[0], v[2])};
    const V3 n = v3cross(e[0], e[1]);
    {
        const double r = h[0] * std::fabs(n[0]) + h[1] * std::fabs(n[1]) + h[2] * std::fabs(n[2]);
        const double d = v3dot(n, v[0]);
        if (std::fabs(d) > r) return false;
    }
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) {
            V3 ax = {0, 0, 0};
            ax[size_t(k)] = 1.0;
            const V3 a = v3cross(e[i], ax);
            const double p0 = v3dot(a, v[0]), p1 = v3dot(a, v[1]), p2 = v3dot(a, v[2]);
            const double r = h[0] * std::fabs(a[0]) + h[1] * std::fabs(a[1]) + h[2] * std::fabs(a[2]);
            if (std::min({p0, p1, p2}) > r || std::max({p0, p1, p2}) < -r) return false;
        }
    return true;
}

} // namespace

bool Voxelizer::mayHaveVoxels(ivec3 wMin, ivec3 wMax) const {
    if (m_empty) return false;
    if (wMin.x >= wMax.x || wMin.y >= wMax.y || wMin.z >= wMax.z) return false;
    if (wMin.x >= m_max.x || wMin.y >= m_max.y || wMin.z >= m_max.z || wMax.x <= m_min.x ||
        wMax.y <= m_min.y || wMax.z <= m_min.z)
        return false;
    if (m_settings.fill == Fill::Solid && !(m_settings.shellDepth > 0.0)) return true;
    // A surface voxel holds a sample of a triangle (within 1e-3 of the voxel); a kept interior
    // voxel has a crossing within shellDepth of its centre along an axis. Slack: kClipPad.
    const double d = m_settings.fill == Fill::Solid ? std::ceil(m_settings.shellDepth) + 2.0 : 2.0;
    if (!(d <= 4096.0)) return true; // absurd or non-finite depth: no cheap answer
    const int64_t extent[3] = {int64_t(wMax.x) - wMin.x, int64_t(wMax.y) - wMin.y, int64_t(wMax.z) - wMin.z};
    for (int64_t e : extent)
        if (e > int64_t(kBlock) * 64) return true; // a huge window: not worth the walk
    double lo[3] = {double(wMin.x) - d, double(wMin.y) - d, double(wMin.z) - d};
    double hi[3] = {double(wMax.x) + d, double(wMax.y) + d, double(wMax.z) + d};
    int64_t c0[3], c1[3];
    int64_t cells = 1;
    for (int k = 0; k < 3; ++k) {
        c0[k] = floorDiv(int64_t(std::floor(lo[k])), kBlock);
        c1[k] = floorDiv(int64_t(std::floor(hi[k])), kBlock);
        cells *= c1[k] - c0[k] + 1;
        lo[k] -= kClipPad;
        hi[k] += kClipPad;
    }
    if (cells > 4096) return true; // a huge window: not worth the walk
    const Impl& I = *m_accel;
    const TriangleSoup& soup = *I.soup;
    for (int64_t cz = c0[2]; cz <= c1[2]; ++cz)
        for (int64_t cy = c0[1]; cy <= c1[1]; ++cy)
            for (int64_t cx = c0[0]; cx <= c1[0]; ++cx) {
                const uint64_t key = key3(cx, cy, cz);
                auto it = std::lower_bound(I.grid.begin(), I.grid.end(), key,
                                           [](const Entry& e, uint64_t k) { return e.first < k; });
                for (; it != I.grid.end() && it->first == key; ++it) {
                    const std::array<float, 6>& b = I.bb[it->second];
                    if (double(b[3]) < lo[0] || double(b[0]) > hi[0] || double(b[4]) < lo[1] ||
                        double(b[1]) > hi[1] || double(b[5]) < lo[2] || double(b[2]) > hi[2])
                        continue;
                    const SoupTriangle& T = soup.triangles[it->second];
                    const V3 P[3] = {corner(T, 0), corner(T, 1), corner(T, 2)};
                    if (triBoxOverlap(P, lo, hi)) return true;
                }
            }
    return false;
}

namespace voxelize_detail {

// Test hook: the fast linear -> sRGB8 conversion the voxelizer uses (equal to linearToSrgb8).
uint8_t srgbFromLinearFast(float x) { return linearToSrgb8Fast(x); }

} // namespace voxelize_detail

} // namespace tv::content
