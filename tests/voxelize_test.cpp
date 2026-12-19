// M13: mesh voxelizer tests (content/voxelize.hpp). Soups are built by hand.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "content/materials.hpp"
#include "content/model.hpp"
#include "content/voxelize.hpp"
#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace tv::content::voxelize_detail {
// Test hook defined in content/voxelize.cpp: the fast linear -> sRGB8 conversion.
uint8_t srgbFromLinearFast(float x);
} // namespace tv::content::voxelize_detail

namespace {

using tv::ivec3;
using tv::content::Fill;
using tv::content::GltfWrap;
using tv::content::Image;
using tv::content::PaletteEntry;
using tv::content::Rgb8;
using tv::content::SoupGroup;
using tv::content::SoupTriangle;
using tv::content::TriangleSoup;
using tv::content::VoxelizeSettings;
using tv::content::VoxelOut;
using tv::content::Voxelizer;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

using P3 = std::array<double, 3>;
using Colour = std::array<float, 4>;

constexpr double kPi = 3.14159265358979323846;
constexpr Colour kWhite = {1.0f, 1.0f, 1.0f, 1.0f};
constexpr Colour kRed = {1.0f, 0.0f, 0.0f, 1.0f};
constexpr Colour kGreen = {0.0f, 1.0f, 0.0f, 1.0f};
constexpr Colour kBlue = {0.0f, 0.0f, 1.0f, 1.0f};

// Material ids of the test palettes.
constexpr uint16_t kMatRed = 16, kMatGreen = 17, kMatBlue = 18, kMatWhite = 19;

struct V {
    P3 p;
    float uv[2] = {0.0f, 0.0f};
    Colour col = kWhite;
};

SoupGroup plainGroup() {
    SoupGroup g;
    g.palette = {PaletteEntry{Rgb8{255, 0, 0}, kMatRed}, PaletteEntry{Rgb8{0, 255, 0}, kMatGreen},
                 PaletteEntry{Rgb8{0, 0, 255}, kMatBlue}, PaletteEntry{Rgb8{255, 255, 255}, kMatWhite}};
    return g;
}

void addTri(TriangleSoup& s, uint32_t g, const V& a, const V& b, const V& c) {
    SoupTriangle t;
    t.group = g;
    const V* vs[3] = {&a, &b, &c};
    for (int k = 0; k < 3; ++k) {
        for (int c3 = 0; c3 < 3; ++c3) t.p[k][c3] = vs[k]->p[size_t(c3)];
        t.uv[k][0] = vs[k]->uv[0];
        t.uv[k][1] = vs[k]->uv[1];
        for (int q = 0; q < 4; ++q) t.colour[k][q] = vs[k]->col[size_t(q)];
    }
    s.triangles.push_back(t);
}

// Quad as triangles (a, b, c), (a, c, d).
void addQuad(TriangleSoup& s, uint32_t g, const V& a, const V& b, const V& c, const V& d) {
    addTri(s, g, a, b, c);
    addTri(s, g, a, c, d);
}

// Triangle with winding chosen so its normal points away from `away`.
void addTriOutward(TriangleSoup& s, uint32_t g, const V& a, const V& b, const V& c, const P3& away) {
    P3 e1, e2;
    for (int k = 0; k < 3; ++k) {
        e1[size_t(k)] = b.p[size_t(k)] - a.p[size_t(k)];
        e2[size_t(k)] = c.p[size_t(k)] - a.p[size_t(k)];
    }
    const double n0 = e1[1] * e2[2] - e1[2] * e2[1];
    const double n1 = e1[2] * e2[0] - e1[0] * e2[2];
    const double n2 = e1[0] * e2[1] - e1[1] * e2[0];
    const double d = n0 * (away[0] - a.p[0]) + n1 * (away[1] - a.p[1]) + n2 * (away[2] - a.p[2]);
    if (d > 0.0) addTri(s, g, a, c, b);
    else addTri(s, g, a, b, c);
}

// Axis-aligned box: faces -x, +x, -y, +y, -z, +z (outward, CCW). faceCol (optional) colours
// each face; the uv of each vertex is its position in the face (for textured tests).
void addBox(TriangleSoup& s, uint32_t g, P3 lo, P3 hi, const Colour* faceCol = nullptr) {
    const double x0 = lo[0], y0 = lo[1], z0 = lo[2], x1 = hi[0], y1 = hi[1], z1 = hi[2];
    const P3 f[6][4] = {
        {{x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0}},
        {{x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1}, {x1, y0, z1}},
        {{x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1}},
        {{x0, y1, z0}, {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}},
        {{x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0}, {x1, y0, z0}},
        {{x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1}},
    };
    for (int face = 0; face < 6; ++face) {
        const Colour c = faceCol ? faceCol[face] : kWhite;
        V v[4];
        for (int k = 0; k < 4; ++k) {
            v[k].p = f[face][k];
            v[k].col = c;
        }
        addQuad(s, g, v[0], v[1], v[2], v[3]);
    }
}

// Solid with an x-face colour pattern: -x and +x faces coloured, others white.
Colour faceColours(int face, Colour minusX, Colour plusX) {
    if (face == 0) return minusX;
    if (face == 1) return plusX;
    return kWhite;
}

void rotateSoup(TriangleSoup& s, double angle) {
    // Rotation about (1, 2, 3)/sqrt(14) (Rodrigues).
    const double l = std::sqrt(14.0);
    const double kx = 1 / l, ky = 2 / l, kz = 3 / l;
    const double c = std::cos(angle), sn = std::sin(angle);
    for (SoupTriangle& t : s.triangles)
        for (int k = 0; k < 3; ++k) {
            const double x = t.p[k][0], y = t.p[k][1], z = t.p[k][2];
            const double dot = kx * x + ky * y + kz * z;
            const double cx = ky * z - kz * y, cy = kz * x - kx * z, cz = kx * y - ky * x;
            t.p[k][0] = x * c + cx * sn + kx * dot * (1 - c) + 20.0;
            t.p[k][1] = y * c + cy * sn + ky * dot * (1 - c) + 20.0;
            t.p[k][2] = z * c + cz * sn + kz * dot * (1 - c) + 20.0;
        }
}

std::vector<VoxelOut> run(const Voxelizer& vz, ivec3 a, ivec3 b) {
    std::vector<VoxelOut> out;
    vz.voxelize(a, b, out);
    return out;
}

bool sameVoxel(const VoxelOut& a, const VoxelOut& b) {
    return a.p == b.p && a.attr == b.attr;
}

const VoxelOut* findVoxel(const std::vector<VoxelOut>& v, ivec3 p) {
    for (const VoxelOut& o : v)
        if (o.p == p) return &o;
    return nullptr;
}


VoxelizeSettings solid(double depth) {
    VoxelizeSettings s;
    s.fill = Fill::Solid;
    s.shellDepth = depth;
    return s;
}

VoxelizeSettings shell() {
    VoxelizeSettings s;
    s.fill = Fill::Shell;
    return s;
}

// Textured 1-row RGBA image, alpha from `alpha` (one entry per texel).
Image alphaStrip(const std::vector<uint8_t>& alpha) {
    Image img;
    img.width = uint32_t(alpha.size());
    img.height = 1;
    for (uint8_t a : alpha) {
        img.rgba.push_back(255);
        img.rgba.push_back(255);
        img.rgba.push_back(255);
        img.rgba.push_back(a);
    }
    return img;
}

} // namespace

// --- markClosed -----------------------------------------------------------------------------

TV_TEST(voxelize_markclosed_box) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {0, 0, 0}, {4, 5, 6});
    tv::content::markClosed(s);
    bool all = true;
    for (const SoupTriangle& t : s.triangles) all = all && t.closed;
    TV_CHECK_EQ(s.triangles.size(), size_t(12));
    TV_CHECK(all);
}

TV_TEST(voxelize_markclosed_open_quad) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    V a{{0, 0, 0}}, b{{4, 0, 0}}, c{{4, 4, 0}}, d{{0, 4, 0}};
    addQuad(s, 0, a, b, c, d);
    tv::content::markClosed(s);
    bool any = false;
    for (const SoupTriangle& t : s.triangles) any = any || t.closed;
    TV_CHECK(!any);
}

TV_TEST(voxelize_markclosed_touching_boxes) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {0, 0, 0}, {4, 4, 4});
    addBox(s, 0, {4, 0, 0}, {8, 4, 4});
    tv::content::markClosed(s);
    bool all = true;
    for (const SoupTriangle& t : s.triangles) all = all && t.closed;
    TV_CHECK_EQ(s.triangles.size(), size_t(24));
    TV_CHECK(all);
}

TV_TEST(voxelize_markclosed_cutout_never) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    s.groups[0].cutout = true;
    addBox(s, 0, {0, 0, 0}, {4, 4, 4});
    tv::content::markClosed(s);
    bool any = false;
    for (const SoupTriangle& t : s.triangles) any = any || t.closed;
    TV_CHECK(!any);
}

TV_TEST(voxelize_markclosed_tetra) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const P3 v0{0, 0, 0}, v1{9, 1, 0}, v2{2, 8, 1}, v3{3, 2, 7};
    const V a{v0}, b{v1}, c{v2}, d{v3};
    addTriOutward(s, 0, a, b, c, v3);
    addTriOutward(s, 0, a, b, d, v2);
    addTriOutward(s, 0, a, c, d, v1);
    addTriOutward(s, 0, b, c, d, v0);
    tv::content::markClosed(s);
    bool all = true;
    for (const SoupTriangle& t : s.triangles) all = all && t.closed;
    TV_CHECK(all);
}

// --- solid, shell, integer and half-integer boxes ------------------------------------------

TV_TEST(voxelize_box_half_integer_solid_counts) {
    // Box [10.5, 30.5)^3: faces at x = 10.5 (voxel 10) and x = 30.5 (voxel 30). Every voxel
    // 10..30 per axis holds a face sample or is inside, so the solid set is 21^3 voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5});
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK_EQ(out.size(), size_t(21 * 21 * 21));
    int32_t lo = 1000, hi = -1000;
    for (const VoxelOut& o : out) {
        lo = std::min({lo, o.p.x, o.p.y, o.p.z});
        hi = std::max({hi, o.p.x, o.p.y, o.p.z});
    }
    TV_CHECK_EQ(lo, 10);
    TV_CHECK_EQ(hi, 30);
}

TV_TEST(voxelize_box_half_integer_shell_depth3) {
    // Interior voxels 11..29 are kept only within 3 voxels of a face on some axis:
    // 21^3 - 13^3 = 7064 solid voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5});
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(3.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK_EQ(out.size(), size_t(21 * 21 * 21 - 13 * 13 * 13));
    // The centre voxel is empty.
    TV_CHECK(findVoxel(out, ivec3(20, 20, 20)) == nullptr);
}

TV_TEST(voxelize_box_half_integer_shell_only) {
    // Surface only: 21^3 - 19^3 = 2402 voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5});
    tv::content::markClosed(s);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK_EQ(out.size(), size_t(21 * 21 * 21 - 19 * 19 * 19));
    TV_CHECK(findVoxel(out, ivec3(11, 11, 11)) == nullptr);
    TV_CHECK(findVoxel(out, ivec3(10, 20, 20)) != nullptr);
}

TV_TEST(voxelize_box_integer_corners_solid) {
    // Box [10, 30)^3 with corners on integers: the sample at x = 10 lands in voxel 10 (the
    // inward offset is a hair), and at x = 30 in voxel 29: 20^3 voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {10, 10, 10}, {30, 30, 30});
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK_EQ(out.size(), size_t(20 * 20 * 20));
    TV_CHECK(findVoxel(out, ivec3(9, 15, 15)) == nullptr);
    TV_CHECK(findVoxel(out, ivec3(30, 15, 15)) == nullptr);
    TV_CHECK(findVoxel(out, ivec3(10, 10, 10)) != nullptr);
    TV_CHECK(findVoxel(out, ivec3(29, 29, 29)) != nullptr);
}

// --- colours --------------------------------------------------------------------------------

TV_TEST(voxelize_colours_faces_use_palette) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    Colour faces[6];
    for (int f = 0; f < 6; ++f) faces[f] = faceColours(f, kRed, kGreen);
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5}, faces);
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(3.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const VoxelOut* minus = findVoxel(out, ivec3(10, 15, 15));
    const VoxelOut* plus = findVoxel(out, ivec3(30, 15, 15));
    TV_REQUIRE(minus != nullptr);
    TV_REQUIRE(plus != nullptr);
    TV_CHECK_EQ(minus->attr.material, kMatRed);
    TV_CHECK_EQ(plus->attr.material, kMatGreen);
    // The top face (white) is white.
    const VoxelOut* top = findVoxel(out, ivec3(15, 15, 30));
    TV_REQUIRE(top != nullptr);
    TV_CHECK_EQ(top->attr.material, kMatWhite);
}

TV_TEST(voxelize_colours_outermost_hides_inner_layer) {
    // An open red-free quad 0.3 voxel in front of the box's -x face (x = 10.2 vs 10.5, both in
    // voxel 10): the box's face is more than kOutermostLayer (0.25) behind, so it is hidden.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    Colour faces[6];
    for (int f = 0; f < 6; ++f) faces[f] = faceColours(f, kRed, kRed);
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5}, faces);
    {
        const double x = 10.2;
        const double y0 = 10.5, y1 = 30.5, z0 = 10.5, z1 = 30.5;
        V q[4] = {V{{x, y0, z0}, {0, 0}, kGreen}, V{{x, y0, z1}, {0, 0}, kGreen},
                  V{{x, y1, z1}, {0, 0}, kGreen}, V{{x, y1, z0}, {0, 0}, kGreen}};
        addQuad(s, 0, q[0], q[1], q[2], q[3]);
    }
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(3.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const VoxelOut* v = findVoxel(out, ivec3(10, 15, 15));
    TV_REQUIRE(v != nullptr);
    TV_CHECK_EQ(v->attr.material, kMatGreen);
}

TV_TEST(voxelize_colours_thin_wall_inside_not_tinting) {
    // A thin wall [20.2, 21.7] in x: its -x face (red) sits in voxel 20 and its +x face (blue)
    // in voxel 21. Voxel 20's +x neighbour is solid, so the blue face does not tint it.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    Colour faces[6];
    for (int f = 0; f < 6; ++f) faces[f] = faceColours(f, kRed, kBlue);
    addBox(s, 0, {20.2, 10.5, 10.5}, {21.7, 30.5, 30.5}, faces);
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(3.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const VoxelOut* a = findVoxel(out, ivec3(20, 15, 15));
    const VoxelOut* b = findVoxel(out, ivec3(21, 15, 15));
    TV_REQUIRE(a != nullptr);
    TV_REQUIRE(b != nullptr);
    TV_CHECK_EQ(a->attr.material, kMatRed);
    TV_CHECK_EQ(b->attr.material, kMatBlue);
}

// --- normals --------------------------------------------------------------------------------

TV_TEST(voxelize_normals_slab_45_degrees) {
    // Open quad in the plane x + y = 20: normal (1, 1, 0) / sqrt(2).
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    V a{{10, 10, 10}}, b{{10, 10, 30}}, c{{20, 0, 30}}, d{{20, 0, 10}};
    addQuad(s, 0, a, b, c, d);
    tv::content::markClosed(s);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_REQUIRE(!out.empty());
    const float r = float(std::sqrt(0.5));
    bool ok = true;
    for (const VoxelOut& o : out) {
        const tv::vec3 n = tv::voxel::decodeNormal(o.attr.normal);
        ok = ok && std::fabs(n.x - r) < 0.02f && std::fabs(n.y - r) < 0.02f && std::fabs(n.z) < 0.02f;
    }
    TV_CHECK(ok);
}

TV_TEST(voxelize_normals_disabled_gives_zero) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    V a{{10, 10, 10}}, b{{10, 10, 30}}, c{{20, 0, 30}}, d{{20, 0, 10}};
    addQuad(s, 0, a, b, c, d);
    tv::content::markClosed(s);
    VoxelizeSettings set = shell();
    set.storeNormals = false;
    Voxelizer vz(s, set);
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_REQUIRE(!out.empty());
    bool zero = true;
    for (const VoxelOut& o : out) zero = zero && o.attr.normal == 0;
    TV_CHECK(zero);
}

// --- cutout ---------------------------------------------------------------------------------

namespace {

TriangleSoup cutoutQuad(const Image& img) {
    TriangleSoup s;
    SoupGroup g = plainGroup();
    g.cutout = true;
    g.alphaCutoff = 0.5f;
    g.baseColor = &img;
    s.groups.push_back(g);
    // Quad in x = 10.5 over y, z in [10, 11]; u runs with y, v with z.
    V a{{10.5, 10, 10}, {0, 0}}, b{{10.5, 11, 10}, {1, 0}}, c{{10.5, 11, 11}, {1, 1}},
        d{{10.5, 10, 11}, {0, 1}};
    addQuad(s, 0, a, b, c, d);
    tv::content::markClosed(s);
    return s;
}

} // namespace

TV_TEST(voxelize_cutout_drops_mostly_transparent) {
    // One visible texel in four: about 25% of each voxel's samples are opaque (< 0.4).
    // Texel 3 (u in [0.75, 1)) is the only opaque one. u = 1 wraps to texel 0 (transparent), so
    // the samples on the quad's far edge do not make a neighbouring voxel a surface voxel.
    const Image img = alphaStrip({0, 0, 0, 255});
    const TriangleSoup s = cutoutQuad(img);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK_EQ(out.size(), size_t(0));
}

TV_TEST(voxelize_cutout_keeps_mostly_opaque) {
    // Three opaque texels in four: about 75% opaque, so voxel (10, 10, 10) survives.
    const Image img = alphaStrip({0, 255, 255, 255});
    const TriangleSoup s = cutoutQuad(img);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK(findVoxel(out, ivec3(10, 10, 10)) != nullptr);
}

// --- open surfaces and windows --------------------------------------------------------------

TV_TEST(voxelize_open_quad_no_interior) {
    // A single open quad: Solid adds nothing beyond the surface (no infinite runs).
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    V a{{10.5, 10.5, 10.5}}, b{{10.5, 40.5, 10.5}}, c{{10.5, 40.5, 40.5}}, d{{10.5, 10.5, 40.5}};
    addQuad(s, 0, a, b, c, d);
    tv::content::markClosed(s);
    Voxelizer vs(s, solid(0.0));
    Voxelizer vh(s, shell());
    const auto outS = run(vs, vs.boundsMin(), vs.boundsMax());
    const auto outH = run(vh, vh.boundsMin(), vh.boundsMax());
    TV_CHECK(!outS.empty());
    TV_CHECK_EQ(outS.size(), outH.size());
    bool planar = true;
    for (const VoxelOut& o : outS) planar = planar && o.p.x == 10;
    TV_CHECK(planar);
}

namespace {

// Compares voxelize(window) with the whole-bounds output restricted to the window.
int compareWindows(const TriangleSoup& soup, const VoxelizeSettings& set, uint32_t seed, int count) {
    Voxelizer vz(soup, set);
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    const auto full = run(vz, bmin, bmax);
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) {
        return std::uniform_int_distribution<int>(lo, hi)(rng);
    };
    int bad = 0;
    for (int n = 0; n < count; ++n) {
        ivec3 lo, hi;
        const int kind = pick(0, 9);
        if (kind == 0) {
            lo = bmin;
            hi = bmax;
        } else if (kind == 1) {
            lo = ivec3(bmin.x - 5, bmin.y - 5, bmin.z - 5);
            hi = ivec3(bmin.x + 1, bmin.y + 1, bmin.z + 1); // touches the bounds corner
        } else {
            const int size = kind < 4 ? pick(1, 3) : pick(4, 40);
            lo = ivec3(pick(bmin.x - 2, bmax.x), pick(bmin.y - 2, bmax.y), pick(bmin.z - 2, bmax.z));
            hi = ivec3(lo.x + size, lo.y + pick(1, size + 3), lo.z + pick(1, size + 2));
        }
        const auto win = run(vz, lo, hi);
        // Clip to the window before comparing.
        std::vector<VoxelOut> expect;
        for (const VoxelOut& o : full)
            if (o.p.x >= lo.x && o.p.x < hi.x && o.p.y >= lo.y && o.p.y < hi.y && o.p.z >= lo.z &&
                o.p.z < hi.z)
                expect.push_back(o);
        bool same = expect.size() == win.size();
        for (size_t i = 0; same && i < expect.size(); ++i) same = sameVoxel(expect[i], win[i]);
        if (!same) ++bad;
    }
    return bad;
}

} // namespace

TV_TEST(voxelize_window_exact_rotated_box) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {5.3, 4.7, 6.1}, {45.2, 30.6, 28.9});
    rotateSoup(s, 0.7);
    tv::content::markClosed(s);
    TV_CHECK_EQ(compareWindows(s, solid(3.0), 17, 60), 0);
    TV_CHECK_EQ(compareWindows(s, shell(), 18, 30), 0);
}

TV_TEST(voxelize_window_exact_tetrahedron) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const V a{{0, 0, 0}}, b{{50, 5, 0}}, c{{10, 40, 3}}, d{{20, 15, 35}};
    addTriOutward(s, 0, a, b, c, d.p);
    addTriOutward(s, 0, a, b, d, c.p);
    addTriOutward(s, 0, a, c, d, b.p);
    addTriOutward(s, 0, b, c, d, a.p);
    tv::content::markClosed(s);
    TV_CHECK_EQ(compareWindows(s, solid(0.0), 99, 60), 0);
    TV_CHECK_EQ(compareWindows(s, solid(3.0), 100, 30), 0);
}

// --- VoxelTree output -----------------------------------------------------------------------

TV_TEST(voxelize_into_tree_offset) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {10.5, 10.5, 10.5}, {30.5, 30.5, 30.5});
    tv::content::markClosed(s);
    Voxelizer vz(s, shell());
    const auto ref = run(vz, vz.boundsMin(), vz.boundsMax());

    VoxelTree tree(6); // 64^3
    const ivec3 offset(5, 5, 5);
    const uint64_t written = vz.voxelizeInto(vz.boundsMin(), vz.boundsMax(), offset, tree);
    TV_CHECK_EQ(written, uint64_t(ref.size()));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t(ref.size()));
    bool match = true;
    for (const VoxelOut& o : ref) {
        const auto got = tree.get(o.p + offset);
        match = match && got.has_value() && *got == o.attr;
    }
    TV_CHECK(match);

    // Part outside the tree is skipped: offset -20 in x removes voxels with x + offset < 0.
    VoxelTree small(6);
    const ivec3 off2(-20, 0, 0);
    size_t inside = 0;
    for (const VoxelOut& o : ref)
        if ((o.p + off2).x >= 0) ++inside;
    TV_CHECK_EQ(vz.voxelizeInto(vz.boundsMin(), vz.boundsMax(), off2, small), uint64_t(inside));
}

TV_TEST(voxelize_sample_colours_box) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    Colour faces[6];
    for (int f = 0; f < 6; ++f) faces[f] = faceColours(f, kRed, kGreen);
    addBox(s, 0, {0, 0, 0}, {20, 20, 20}, faces);
    std::vector<tv::content::ColourSample> cs;
    tv::content::sampleColours(s, 0.4, cs);
    TV_CHECK(cs.size() > 1000);
    bool red = false, green = false, white = false;
    for (const auto& c : cs) {
        red = red || (c.base == Rgb8{255, 0, 0});
        green = green || (c.base == Rgb8{0, 255, 0});
        white = white || (c.base == Rgb8{255, 255, 255});
        TV_CHECK_EQ(c.emission[0], 0.0f);
    }
    TV_CHECK(red);
    TV_CHECK(green);
    TV_CHECK(white);
}

// --- performance smoke ----------------------------------------------------------------------

TV_TEST(voxelize_sphere_smoke) {
    // A closed UV sphere of radius 16 voxels: Solid with no shell is about 4/3 pi 16^3 voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const int nLat = 32, nLon = 64;
    const double r = 16.0, cx = 32.0, cy = 32.0, cz = 32.0;
    auto pt = [&](int i, int j) {
        j %= nLon; // the seam must weld: pt(i, nLon) is bitwise pt(i, 0)
        if (i == 0) return P3{cx, cy + r, cz}; // poles: exact, so every longitude welds
        if (i == nLat) return P3{cx, cy - r, cz};
        const double th = kPi * double(i) / double(nLat), ph = 2.0 * kPi * double(j) / double(nLon);
        return P3{cx + r * std::sin(th) * std::cos(ph), cy + r * std::cos(th), cz + r * std::sin(th) * std::sin(ph)};
    };
    const P3 centre{cx, cy, cz};
    for (int i = 0; i < nLat; ++i)
        for (int j = 0; j < nLon; ++j) {
            const V a{pt(i, j)}, b{pt(i + 1, j)}, c{pt(i + 1, j + 1)}, d{pt(i, j + 1)};
            if (i == 0) addTriOutward(s, 0, a, b, c, centre); // a is the pole: (a, c, d) is degenerate
            else if (i + 1 == nLat) addTriOutward(s, 0, a, b, d, centre);
            else {
                addTriOutward(s, 0, a, b, c, centre);
                addTriOutward(s, 0, a, c, d, centre);
            }
        }
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const double ideal = 4.0 / 3.0 * kPi * r * r * r;
    // Voxels whose centre is inside, plus the surface voxels the sphere clips: between the
    // volume and the volume plus the surface area (4 pi r^2 voxels).
    TV_CHECK(double(out.size()) > 0.95 * ideal);
    TV_CHECK(double(out.size()) < ideal + 4.0 * kPi * r * r);
}

// --- review fixes: ties, textures, interior attributes, degenerate input, windows, timing --------

namespace {

// Reverses the winding of triangles [from, end): swaps vertices 1 and 2 with their uv and colour.
void reverseWinding(TriangleSoup& s, size_t from) {
    for (size_t t = from; t < s.triangles.size(); ++t) {
        SoupTriangle& T = s.triangles[t];
        std::swap(T.p[1], T.p[2]);
        std::swap(T.uv[1], T.uv[2]);
        std::swap(T.colour[1], T.colour[2]);
    }
}

// Square 10 x 10 at height z with the corners (0,0), (10,10): the same winding for every group.
void addSquare(TriangleSoup& s, uint32_t g, double z, Colour col) {
    const V a{{0, 0, z}, {0.0f, 0.0f}, col}, b{{10, 0, z}, {0.0f, 0.0f}, col},
        c{{10, 10, z}, {0.0f, 0.0f}, col}, d{{0, 10, z}, {0.0f, 0.0f}, col};
    addQuad(s, g, a, b, c, d);
}

// A 1-row RGBA image with one texel per colour (alpha 255).
Image rgbStrip(const std::vector<Rgb8>& texels) {
    Image img;
    img.width = uint32_t(texels.size());
    img.height = 1;
    for (const Rgb8& c : texels) {
        img.rgba.push_back(c.r);
        img.rgba.push_back(c.g);
        img.rgba.push_back(c.b);
        img.rgba.push_back(255);
    }
    return img;
}

std::string carPath() { return std::string(TV_TEST_DATA_DIR) + "/content/car_sedan.glb"; }

// The voxels of `whole` inside [lo, hi), in the same (z, y, x) order.
std::vector<VoxelOut> clipTo(const std::vector<VoxelOut>& whole, ivec3 lo, ivec3 hi) {
    std::vector<VoxelOut> r;
    for (const VoxelOut& o : whole)
        if (o.p.x >= lo.x && o.p.x < hi.x && o.p.y >= lo.y && o.p.y < hi.y && o.p.z >= lo.z &&
            o.p.z < hi.z)
            r.push_back(o);
    return r;
}

bool sameList(const std::vector<VoxelOut>& a, const std::vector<VoxelOut>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!sameVoxel(a[i], b[i])) return false;
    return true;
}

// Closed UV sphere of radius r (voxels) centred at (c, c, c), outward winding.
TriangleSoup sphereSoup(double r, double c, int nLat, int nLon) {
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    auto pt = [&](int i, int j) {
        j %= nLon;
        if (i == 0) return P3{c, c + r, c};
        if (i == nLat) return P3{c, c - r, c};
        const double th = kPi * double(i) / double(nLat), ph = 2.0 * kPi * double(j) / double(nLon);
        return P3{c + r * std::sin(th) * std::cos(ph), c + r * std::cos(th), c + r * std::sin(th) * std::sin(ph)};
    };
    const P3 centre{c, c, c};
    for (int i = 0; i < nLat; ++i)
        for (int j = 0; j < nLon; ++j) {
            const V a{pt(i, j)}, b{pt(i + 1, j)}, cc{pt(i + 1, j + 1)}, d{pt(i, j + 1)};
            if (i == 0) addTriOutward(s, 0, a, b, cc, centre);
            else if (i + 1 == nLat) addTriOutward(s, 0, a, b, d, centre);
            else {
                addTriOutward(s, 0, a, b, cc, centre);
                addTriOutward(s, 0, a, cc, d, centre);
            }
        }
    tv::content::markClosed(s);
    return s;
}

} // namespace

TV_TEST(voxelize_multi_group_tie_lowest_wins) {
    // Two groups with identical geometry: equal counts, so the lowest group index wins.
    TriangleSoup s;
    s.groups = {plainGroup(), plainGroup()};
    addSquare(s, 0, 5.5, kRed);
    addSquare(s, 1, 5.5, kGreen);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK(!out.empty());
    for (const VoxelOut& o : out) TV_CHECK_EQ(o.attr.material, kMatRed);
}

TV_TEST(voxelize_multi_group_majority_wins) {
    // Two layers of group 1 against one of group 0: group 1 has the most chosen samples.
    TriangleSoup s;
    s.groups = {plainGroup(), plainGroup()};
    addSquare(s, 0, 5.5, kRed);
    addSquare(s, 1, 5.5, kGreen);
    addSquare(s, 1, 5.5, kGreen);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK(!out.empty());
    for (const VoxelOut& o : out) TV_CHECK_EQ(o.attr.material, kMatGreen);
}

TV_TEST(voxelize_texture_wrap_clamp_mirror_repeat) {
    // uv = -0.3 over a 4-texel strip (red, green, blue, white): Repeat -> 0.7 (blue), Clamp -> 0
    // (red), Mirror -> 0.3 (green).
    const Image img = rgbStrip({Rgb8{255, 0, 0}, Rgb8{0, 255, 0}, Rgb8{0, 0, 255}, Rgb8{255, 255, 255}});
    const GltfWrap modes[3] = {GltfWrap::Repeat, GltfWrap::Clamp, GltfWrap::Mirror};
    const Rgb8 expect[3] = {Rgb8{0, 0, 255}, Rgb8{255, 0, 0}, Rgb8{0, 255, 0}};
    for (int m = 0; m < 3; ++m) {
        TriangleSoup s;
        SoupGroup g = plainGroup();
        g.baseColor = &img;
        g.wrapS = g.wrapT = modes[m];
        s.groups.push_back(g);
        const V a{{0, 0, 0}, {-0.3f, 0.5f}, kWhite}, b{{10, 0, 0}, {-0.3f, 0.5f}, kWhite},
            c{{0, 10, 0}, {-0.3f, 0.5f}, kWhite};
        addTri(s, 0, a, b, c);
        std::vector<tv::content::ColourSample> cs;
        tv::content::sampleColours(s, 0.4, cs);
        TV_CHECK(!cs.empty());
        for (const auto& c2 : cs) TV_CHECK(c2.base == expect[m]);
    }
}

TV_TEST(voxelize_interior_nearest_crossing_colour) {
    // Solid box, -x face red and +x face blue: an interior voxel takes the colour of the
    // crossing nearest its centre along x.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    Colour faces[6];
    for (int f = 0; f < 6; ++f) faces[f] = faceColours(f, kRed, kBlue);
    addBox(s, 0, {0, 0, 0}, {20, 20, 20}, faces);
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const VoxelOut* near0 = findVoxel(out, ivec3(2, 10, 10));
    TV_REQUIRE(near0 != nullptr);
    TV_CHECK_EQ(near0->attr.material, kMatRed);
    const VoxelOut* near1 = findVoxel(out, ivec3(17, 10, 10));
    TV_REQUIRE(near1 != nullptr);
    TV_CHECK_EQ(near1->attr.material, kMatBlue);
}

TV_TEST(voxelize_interior_barycentric_colour) {
    // The -x face is coloured red at y = 0 and green at y = 20 (linear in y): an interior voxel
    // looking at it takes the interpolated colour at its (y, z) centre.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {0, 0, 0}, {20, 20, 20});
    for (SoupTriangle& T : s.triangles)
        for (int k = 0; k < 3; ++k)
            if (T.p[k][0] == 0.0) {
                const float f = float(T.p[k][1] / 20.0);
                T.colour[k][0] = 1.0f - f;
                T.colour[k][1] = f;
                T.colour[k][2] = 0.0f;
            }
    tv::content::markClosed(s);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    const VoxelOut* low = findVoxel(out, ivec3(2, 3, 10));
    TV_REQUIRE(low != nullptr);
    TV_CHECK_EQ(low->attr.material, kMatRed);
    const VoxelOut* high = findVoxel(out, ivec3(2, 16, 10));
    TV_REQUIRE(high != nullptr);
    TV_CHECK_EQ(high->attr.material, kMatGreen);
}

TV_TEST(voxelize_overlapping_closed_components_and_negative_winding) {
    // Two overlapping closed boxes: the overlap is inside (W = 2) and so is each box alone.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {0, 0, 0}, {20, 20, 20});
    addBox(s, 0, {10, 5, 5}, {30, 25, 25});
    tv::content::markClosed(s);
    for (const SoupTriangle& T : s.triangles) TV_CHECK(T.closed);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK(findVoxel(out, ivec3(15, 12, 12)) != nullptr);
    TV_CHECK(findVoxel(out, ivec3(5, 12, 12)) != nullptr);
    TV_CHECK(findVoxel(out, ivec3(25, 12, 12)) != nullptr);
}

TV_TEST(voxelize_negative_winding_cancels_overlap) {
    // The second box is wound inwards: W = +1 - 1 = 0 in the overlap, so it is empty there,
    // while the parts of each box outside the other stay solid.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    addBox(s, 0, {0, 0, 0}, {20, 20, 20});
    const size_t from = s.triangles.size();
    addBox(s, 0, {10, 5, 5}, {30, 25, 25});
    reverseWinding(s, from);
    tv::content::markClosed(s);
    for (const SoupTriangle& T : s.triangles) TV_CHECK(T.closed);
    Voxelizer vz(s, solid(0.0));
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_CHECK(findVoxel(out, ivec3(15, 12, 12)) == nullptr);
    TV_CHECK(findVoxel(out, ivec3(5, 12, 12)) != nullptr);
    TV_CHECK(findVoxel(out, ivec3(25, 12, 12)) != nullptr);
}

TV_TEST(voxelize_vertex_colours_interpolate) {
    // Vertex colours red, green, blue: the vertices are sampled exactly, and the interior of the
    // triangle has mixed colours.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const V a{{0, 0, 0}, {0.0f, 0.0f}, kRed}, b{{20, 0, 0}, {0.0f, 0.0f}, kGreen},
        c{{0, 20, 0}, {0.0f, 0.0f}, kBlue};
    addTri(s, 0, a, b, c);
    std::vector<tv::content::ColourSample> cs;
    tv::content::sampleColours(s, 0.4, cs);
    bool hasR = false, hasG = false, hasB = false, mixed = false;
    for (const auto& c2 : cs) {
        hasR = hasR || c2.base == Rgb8{255, 0, 0};
        hasG = hasG || c2.base == Rgb8{0, 255, 0};
        hasB = hasB || c2.base == Rgb8{0, 0, 255};
        mixed = mixed || (c2.base.r > 0 && c2.base.g > 0 && c2.base.b > 0);
    }
    TV_CHECK(hasR);
    TV_CHECK(hasG);
    TV_CHECK(hasB);
    TV_CHECK(mixed);
}

TV_TEST(voxelize_emission_factor_and_texture) {
    // Without an emissive texture the emission is the factor; with one it is the texel's linear
    // value times the factor. Only opaque samples are reported.
    TriangleSoup s;
    SoupGroup g = plainGroup();
    g.emissiveFactor[0] = 2.0f;
    g.emissiveFactor[1] = 0.5f;
    g.emissiveFactor[2] = 0.0f;
    s.groups.push_back(g);
    addTri(s, 0, V{{0, 0, 0}}, V{{10, 0, 0}}, V{{0, 10, 0}});
    std::vector<tv::content::ColourSample> cs;
    tv::content::sampleColours(s, 0.4, cs);
    TV_CHECK(!cs.empty());
    for (const auto& c2 : cs) {
        TV_CHECK_EQ(c2.emission[0], 2.0f);
        TV_CHECK_EQ(c2.emission[1], 0.5f);
        TV_CHECK_EQ(c2.emission[2], 0.0f);
    }

    const Image emis = rgbStrip({Rgb8{128, 128, 128}});
    TriangleSoup t;
    SoupGroup h = plainGroup();
    h.emissive = &emis;
    h.emissiveFactor[0] = h.emissiveFactor[1] = h.emissiveFactor[2] = 2.0f;
    t.groups.push_back(h);
    addTri(t, 0, V{{0, 0, 0}}, V{{10, 0, 0}}, V{{0, 10, 0}});
    std::vector<tv::content::ColourSample> ct;
    tv::content::sampleColours(t, 0.4, ct);
    TV_CHECK(!ct.empty());
    const float want = tv::content::srgbToLinear(128) * 2.0f;
    for (const auto& c2 : ct) TV_CHECK_EQ(c2.emission[0], want);
}

TV_TEST(voxelize_textured_alpha_cutout_drops_transparent_part) {
    // Alpha texture 255 for the first quarter of u and 0 elsewhere: the transparent part of the
    // quad leaves no surface voxels.
    const Image alpha = alphaStrip({255, 0, 0, 0});
    TriangleSoup s;
    SoupGroup g = plainGroup();
    g.cutout = true;
    g.alphaCutoff = 0.5f;
    g.baseColor = &alpha;
    s.groups.push_back(g);
    const V a{{0, 0, 5.5}, {0.0f, 0.5f}, kWhite}, b{{10, 0, 5.5}, {0.99f, 0.5f}, kWhite},
        c{{10, 10, 5.5}, {0.99f, 0.5f}, kWhite}, d{{0, 10, 5.5}, {0.0f, 0.5f}, kWhite};
    addQuad(s, 0, a, b, c, d);
    Voxelizer vz(s, shell());
    const auto out = run(vz, vz.boundsMin(), vz.boundsMax());
    bool near = false, far = false;
    for (const VoxelOut& o : out) {
        near = near || o.p.x <= 1;
        far = far || o.p.x >= 4;
    }
    TV_CHECK(near);
    TV_CHECK(!far);
}

TV_TEST(voxelize_large_flat_quad_window_timing) {
    // A 50 m flat quad (20000 voxels a side at 400 voxels/m). The window lies in the unfolded part
    // of the triangles (their folded edge, the diagonal, stays outside it), so it is a 256 x 256
    // surface: exactly 65536 voxels.
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const double z = 20000.5;
    const V a{{1000, 1000, z}}, b{{21000, 1000, z}}, c{{21000, 21000, z}}, d{{1000, 21000, z}};
    addQuad(s, 0, a, b, c, d);
    Voxelizer vz(s, shell());
    const auto t0 = std::chrono::steady_clock::now();
    const auto out = run(vz, ivec3(15000, 3000, 20000), ivec3(15256, 3256, 20001));
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    TV_CHECK(sec < 3.0);
    TV_CHECK_EQ(out.size(), size_t(256 * 256));
}

TV_TEST(voxelize_large_tilted_quad_window_timing) {
    // A 50 m quad (20000 voxels a side at 400 voxels/m) tilted 45 degrees, the plane z = y: its
    // index build and a 256^3 window that cuts a diagonal band of it. (The 100 m quad is the
    // same work four times over; it is timed in Release, see the change notes.)
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    const V a{{1000, 1000, 1000}}, b{{21000, 1000, 1000}}, c{{21000, 21000, 21000}},
        d{{1000, 21000, 21000}};
    addQuad(s, 0, a, b, c, d);
    const auto t0 = std::chrono::steady_clock::now();
    Voxelizer vz(s, shell());
    const auto out = run(vz, ivec3(10000, 10000, 10000), ivec3(10256, 10256, 10256));
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    TV_CHECK(sec < 3.0);
    TV_CHECK(out.size() > 60000 && out.size() < 75000);
}

TV_TEST(voxelize_car_windows_equal_whole) {
    // Chunk-aligned windows (64-voxel cells) and 1-voxel borders of the bounds, on a real asset.
    tv::content::MaterialTable tab(16);
    tv::content::ModelSettings ms;
    ms.voxelsPerMetre = 32.0;
    ms.voxelize.shellDepth = 3.0;
    tv::content::VoxelModel model;
    std::string err;
    TV_REQUIRE(model.load(carPath(), tab, ms, &err));
    TriangleSoup soup;
    model.buildSoup(-1, 0, tv::content::Placement{}, soup);
    Voxelizer vz(soup, ms.voxelize);
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    const auto whole = run(vz, bmin, bmax);
    TV_REQUIRE(!whole.empty());
    int bad = 0;
    auto check = [&](ivec3 lo, ivec3 hi) {
        if (!sameList(run(vz, lo, hi), clipTo(whole, lo, hi))) ++bad;
    };
    // 64-aligned chunks covering the bounds.
    for (int32_t z = bmin.z / 64 * 64; z < bmax.z; z += 64)
        for (int32_t y = bmin.y / 64 * 64; y < bmax.y; y += 64)
            for (int32_t x = bmin.x / 64 * 64; x < bmax.x; x += 64)
                check(ivec3(x, y, z), ivec3(x + 64, y + 64, z + 64));
    // One-voxel slabs on each face of the bounds, and on a 64 boundary.
    check(bmin, ivec3(bmin.x + 1, bmax.y, bmax.z));
    check(ivec3(bmax.x - 1, bmin.y, bmin.z), bmax);
    check(ivec3(bmin.x, bmin.y, bmin.z), ivec3(bmax.x, bmin.y + 1, bmax.z));
    check(ivec3(bmin.x, bmax.y - 1, bmin.z), bmax);
    check(ivec3(bmin.x, bmin.y, bmin.z), ivec3(bmax.x, bmax.y, bmin.z + 1));
    check(ivec3(bmin.x, bmin.y, bmax.z - 1), bmax);
    check(ivec3(bmin.x + 63, bmin.y + 63, bmin.z + 63), ivec3(bmin.x + 65, bmax.y, bmax.z));
    TV_CHECK_EQ(bad, 0);
}

TV_TEST(voxelize_threaded_byte_identical) {
    // voxelize() is const and thread-safe: four threads give the single-thread output.
    const TriangleSoup s = sphereSoup(12.0, 16.0, 24, 48);
    Voxelizer vz(s, solid(3.0));
    const ivec3 lo = vz.boundsMin(), hi = vz.boundsMax();
    const auto single = run(vz, lo, hi);
    TV_REQUIRE(!single.empty());
    std::vector<std::vector<VoxelOut>> results(4);
    std::vector<std::thread> threads;
    for (size_t k = 0; k < results.size(); ++k)
        threads.emplace_back([&, k] { vz.voxelize(lo, hi, results[k]); });
    for (std::thread& th : threads) th.join();
    for (const auto& r : results) TV_CHECK(sameList(r, single));
}

TV_TEST(voxelize_degenerate_nonfinite_soup_skipped) {
    // NaN, infinite, 1e30 and beyond-2^24 vertices make a triangle degenerate: it changes
    // neither the bounds, the closed flags, the voxels nor the colour samples.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    TriangleSoup clean;
    clean.groups.push_back(plainGroup());
    addBox(clean, 0, {5, 5, 5}, {25, 25, 25});
    tv::content::markClosed(clean);

    TriangleSoup dirty = clean;
    const size_t firstBad = dirty.triangles.size();
    const P3 bad[5][3] = {
        {{nan, 0, 0}, {1, 0, 0}, {0, 1, 0}},
        {{inf, 0, 0}, {1, 0, 0}, {0, 1, 0}},
        {{-inf, 1, 0}, {1, 0, 0}, {0, 1, 0}},
        {{1e30, 0, 0}, {1e30 + 1e15, 0, 0}, {1e30, 1, 1}},
        {{16777217.0, 0, 0}, {16777217.0, 1, 0}, {16777217.0, 0, 1}},
    };
    for (const auto& t : bad) {
        const V a{t[0]}, b{t[1]}, c{t[2]};
        addTri(dirty, 0, a, b, c);
    }
    tv::content::markClosed(dirty);
    for (size_t t = firstBad; t < dirty.triangles.size(); ++t) TV_CHECK(!dirty.triangles[t].closed);
    for (size_t t = 0; t < firstBad; ++t) TV_CHECK(dirty.triangles[t].closed == clean.triangles[t].closed);

    Voxelizer vc(clean, solid(3.0)), vd(dirty, solid(3.0));
    TV_CHECK(!vd.empty());
    TV_CHECK(vd.boundsMin() == vc.boundsMin());
    TV_CHECK(vd.boundsMax() == vc.boundsMax());
    const auto oc = run(vc, vc.boundsMin(), vc.boundsMax());
    const auto od = run(vd, vd.boundsMin(), vd.boundsMax());
    TV_CHECK(!oc.empty());
    TV_CHECK(sameList(oc, od));

    std::vector<tv::content::ColourSample> cc, cd;
    tv::content::sampleColours(clean, 0.4, cc);
    tv::content::sampleColours(dirty, 0.4, cd);
    TV_CHECK(!cc.empty());
    TV_CHECK_EQ(cc.size(), cd.size());
    for (size_t i = 0; i < cc.size() && i < cd.size(); ++i) TV_CHECK(cc[i].base == cd[i].base);

    // Only degenerate triangles: an empty voxelizer, nothing out.
    TriangleSoup only;
    only.groups.push_back(plainGroup());
    const V a{{nan, 0, 0}}, b{{1, 0, 0}}, c{{0, 1, 0}};
    addTri(only, 0, a, b, c);
    Voxelizer vo(only, solid(3.0));
    TV_CHECK(vo.empty());
    std::vector<tv::content::ColourSample> co;
    tv::content::sampleColours(only, 0.4, co);
    TV_CHECK(co.empty());
}

TV_TEST(voxelize_linear_to_srgb8_matches_reference) {
    // The fast conversion equals linearToSrgb8: a sweep over the bit patterns of all floats
    // (every 8192nd, with NaN, infinities and negatives), the special values, and every
    // threshold with its neighbours, found here by bisection on the reference.
    using tv::content::linearToSrgb8;
    using tv::content::voxelize_detail::srgbFromLinearFast;
    int mismatches = 0;
    auto check = [&](float x) {
        if (srgbFromLinearFast(x) != linearToSrgb8(x)) ++mismatches;
    };
    for (uint64_t bits = 0; bits <= 0xFFFFFFFFull; bits += 8192)
        check(std::bit_cast<float>(uint32_t(bits)));
    const float specials[] = {0.0f, -0.0f, -1.0f, 1.0f, 2.0f, 0.0031308f, 1e-40f,
                              std::numeric_limits<float>::infinity(),
                              -std::numeric_limits<float>::infinity(),
                              std::numeric_limits<float>::quiet_NaN()};
    for (float x : specials) check(x);
    for (int k = 1; k <= 255; ++k) {
        uint32_t lo = 0, hi = std::bit_cast<uint32_t>(1.0f);
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (linearToSrgb8(std::bit_cast<float>(mid)) >= k) hi = mid;
            else lo = mid + 1;
        }
        for (int d = -1; d <= 1; ++d) check(std::bit_cast<float>(uint32_t(int64_t(lo) + d)));
    }
    TV_CHECK_EQ(mismatches, 0);
}

namespace {

// voxelize(window, threads) for a window, as a list.
std::vector<VoxelOut> runThreads(const Voxelizer& vz, ivec3 a, ivec3 b, uint32_t threads) {
    std::vector<VoxelOut> out;
    vz.voxelize(a, b, out, threads);
    return out;
}

} // namespace

TV_TEST(voxelize_threaded_overload_car_equals_single) {
    // The threaded overload gives the single-thread bytes and order, for 2, 3 and 7 threads
    // (1 thread is the single-thread path itself), on a real asset at 32 voxels per metre: the
    // left third of its bounds.
    tv::content::MaterialTable tab(16);
    tv::content::ModelSettings ms;
    ms.voxelsPerMetre = 32.0;
    ms.voxelize.shellDepth = 3.0;
    tv::content::VoxelModel model;
    std::string err;
    TV_REQUIRE(model.load(carPath(), tab, ms, &err));
    TriangleSoup soup;
    model.buildSoup(-1, 0, tv::content::Placement{}, soup);
    Voxelizer vz(soup, ms.voxelize);
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    const ivec3 hi(bmin.x + (bmax.x - bmin.x) / 3, bmax.y, bmax.z);
    const auto single = runThreads(vz, bmin, hi, 1);
    TV_REQUIRE(!single.empty());
    for (uint32_t threads : {2u, 3u, 7u}) TV_CHECK(sameList(runThreads(vz, bmin, hi, threads), single));
    // Threads 0 (hardware concurrency) on the same window, and the window's own clip.
    TV_CHECK(sameList(runThreads(vz, bmin, hi, 0), single));
    const ivec3 wlo(bmin.x + 3, bmin.y, bmin.z + 17);
    TV_CHECK(sameList(runThreads(vz, wlo, hi, 3), clipTo(single, wlo, hi)));
}

TV_TEST(voxelize_threaded_overload_random_windows) {
    // Random windows of a sphere spanning two 64-voxel z layers (some crossing the boundary): the
    // threaded output is the single-thread output of the same window, byte for byte.
    const TriangleSoup s = sphereSoup(30.0, 40.0, 20, 40);
    Voxelizer vz(s, solid(3.0));
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    std::mt19937 rng(20260419u);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    int bad = 0;
    for (int n = 0; n < 5; ++n) {
        const int size = pick(1, 80);
        const ivec3 lo(pick(bmin.x - 2, bmax.x), pick(bmin.y - 2, bmax.y), pick(bmin.z - 2, 60));
        const ivec3 hi(lo.x + pick(1, size + 3), lo.y + pick(1, size + 3), lo.z + pick(1, size + 3));
        const auto one = runThreads(vz, lo, hi, 1);
        const uint32_t threads = uint32_t(pick(2, 5));
        if (!sameList(runThreads(vz, lo, hi, threads), one)) ++bad;
    }
    if (!sameList(runThreads(vz, bmin, bmax, 3), run(vz, bmin, bmax))) ++bad;
    TV_CHECK_EQ(bad, 0);
}

// --- M13d: window-clipped sampling, mayHaveVoxels, bulk tree writes --------------------------------

namespace {

std::string contentPath(const char* name) { return std::string(TV_TEST_DATA_DIR) + "/content/" + name; }

// Soup of one asset at `vpm` voxels per metre (rest pose).
struct LoadedAsset {
    tv::content::MaterialTable tab{16};
    tv::content::VoxelModel model;
    TriangleSoup soup;
};
bool loadAsset(LoadedAsset& a, const char* name, double vpm, const VoxelizeSettings& vs) {
    tv::content::ModelSettings ms;
    ms.voxelsPerMetre = vpm;
    ms.paletteVoxelsPerMetre = 8.0;
    ms.voxelize = vs;
    std::string err;
    if (!a.model.load(contentPath(name), a.tab, ms, &err)) return false;
    a.model.buildSoup(-1, 0, tv::content::Placement{}, a.soup);
    return true;
}

// Slabs of thickness 1, 4 and 16 on each axis at random offsets give exactly the whole output
// clipped to the slab. Returns the number of mismatches.
int checkSlabs(const Voxelizer& vz, const std::vector<VoxelOut>& whole, uint32_t seed, int perKind) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    int bad = 0;
    for (int axis = 0; axis < 3; ++axis)
        for (int thick : {1, 4, 16})
            for (int n = 0; n < perKind; ++n) {
                ivec3 lo = bmin - ivec3(3), hi = bmax + ivec3(3);
                const int a0 = pick(bmin[axis] - 2, bmax[axis]);
                lo[axis] = a0;
                hi[axis] = a0 + thick;
                if (!sameList(run(vz, lo, hi), clipTo(whole, lo, hi))) ++bad;
            }
    return bad;
}

} // namespace

TV_TEST(voxelize_thin_slabs_equal_whole_car) {
    const VoxelizeSettings variants[3] = {solid(3.0), shell(), solid(0.0)};
    for (int v = 0; v < 3; ++v) {
        LoadedAsset a;
        TV_REQUIRE(loadAsset(a, "car_sedan.glb", 32.0, variants[v]));
        Voxelizer vz(a.soup, variants[v]);
        const auto whole = run(vz, vz.boundsMin(), vz.boundsMax());
        TV_REQUIRE(!whole.empty());
        TV_CHECK_EQ(checkSlabs(vz, whole, 7000u + uint32_t(v), 8), 0);
    }
}

TV_TEST(voxelize_thin_slabs_equal_whole_all_assets) {
    for (const char* name : {"car_sedan.glb", "excavator.glb", "tree_oak.glb", "building_shop.glb",
                             "street_light.glb"}) {
        LoadedAsset a;
        TV_REQUIRE(loadAsset(a, name, 12.0, solid(3.0)));
        Voxelizer vz(a.soup, solid(3.0));
        const auto whole = run(vz, vz.boundsMin(), vz.boundsMax());
        TV_REQUIRE(!whole.empty());
        TV_CHECK_EQ(checkSlabs(vz, whole, 9100u, 3), 0);
    }
}

TV_TEST(voxelize_thin_slabs_across_block_boundaries) {
    // Slabs that straddle the 64-voxel block planes, and windows of a few voxels in the corner of a block.
    const TriangleSoup s = sphereSoup(70.0, 80.0, 28, 56);
    Voxelizer vz(s, solid(3.0));
    const auto whole = run(vz, vz.boundsMin(), vz.boundsMax());
    TV_REQUIRE(!whole.empty());
    int bad = 0;
    for (int axis = 0; axis < 3; ++axis)
        for (int plane : {64, 128})
            for (int thick : {1, 2, 4, 16})
                for (int back : {0, 1, 3, 15}) {
                    ivec3 lo(0), hi(200);
                    lo[axis] = plane - back;
                    hi[axis] = lo[axis] + thick;
                    if (!sameList(run(vz, lo, hi), clipTo(whole, lo, hi))) ++bad;
                }
    for (int c = 0; c < 6; ++c) {
        const ivec3 lo(62 + (c & 1) * 2, 62 + ((c >> 1) & 1) * 2, 126 + (c % 3));
        const ivec3 hi = lo + ivec3(4, 3, 5);
        if (!sameList(run(vz, lo, hi), clipTo(whole, lo, hi))) ++bad;
    }
    TV_CHECK_EQ(bad, 0);
}

namespace {

// Random open triangles in [0, extent)^3 plus a few closed boxes, like the fuzz soups of the
// window tests.
TriangleSoup fuzzSoup(uint32_t seed, int tris, double extent) {
    std::mt19937 rng(seed);
    auto r = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
    TriangleSoup s;
    s.groups.push_back(plainGroup());
    for (int i = 0; i < tris; ++i) {
        const double cx = r(0, extent), cy = r(0, extent), cz = r(0, extent);
        const double sz = r(0.5, 12.0);
        auto pt = [&] { return V{{cx + r(-sz, sz), cy + r(-sz, sz), cz + r(-sz, sz)}}; };
        addTri(s, 0, pt(), pt(), pt());
    }
    for (int i = 0; i < 3; ++i) {
        const double x = r(0, extent - 30), y = r(0, extent - 30), z = r(0, extent - 30);
        addBox(s, 0, {x, y, z}, {x + r(4, 25), y + r(4, 25), z + r(4, 25)});
    }
    tv::content::markClosed(s);
    return s;
}

struct MayStats {
    int bad = 0;        // false although the window holds voxels
    int empty = 0;      // windows without voxels
    int emptyFalse = 0; // of those, mayHaveVoxels false
};

MayStats checkMayHave(const Voxelizer& vz, uint32_t seed, int count, int maxSize) {
    std::mt19937 rng(seed);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    MayStats st;
    for (int n = 0; n < count; ++n) {
        const int size = pick(1, maxSize);
        const ivec3 lo(pick(bmin.x - 30, bmax.x + 10), pick(bmin.y - 30, bmax.y + 10), pick(bmin.z - 30, bmax.z + 10));
        const ivec3 hi(lo.x + pick(1, size), lo.y + pick(1, size), lo.z + pick(1, size));
        const bool may = vz.mayHaveVoxels(lo, hi);
        const bool has = !run(vz, lo, hi).empty();
        if (has && !may) ++st.bad;
        if (!has) {
            ++st.empty;
            if (!may) ++st.emptyFalse;
        }
    }
    return st;
}

} // namespace

TV_TEST(voxelize_may_have_voxels_is_conservative) {
    int bad = 0, empty = 0, emptyFalse = 0;
    auto add = [&](const MayStats& m) {
        bad += m.bad;
        empty += m.empty;
        emptyFalse += m.emptyFalse;
    };
    const VoxelizeSettings sets[4] = {solid(3.0), solid(0.0), shell(), solid(1.0)};
    // A real asset.
    for (int v = 0; v < 4; ++v) {
        LoadedAsset a;
        TV_REQUIRE(loadAsset(a, "car_sedan.glb", 24.0, sets[v]));
        Voxelizer vz(a.soup, sets[v]);
        add(checkMayHave(vz, 100u + uint32_t(v), 150, 40));
    }
    for (const char* name : {"excavator.glb", "tree_oak.glb", "street_light.glb"}) {
        LoadedAsset a;
        TV_REQUIRE(loadAsset(a, name, 10.0, solid(3.0)));
        Voxelizer vz(a.soup, solid(3.0));
        add(checkMayHave(vz, 300u, 100, 50));
    }
    // Fuzz soups and a sphere.
    for (int v = 0; v < 4; ++v) {
        const TriangleSoup fs = fuzzSoup(500u + uint32_t(v), 60, 90.0);
        Voxelizer vz(fs, sets[v]);
        add(checkMayHave(vz, 700u + uint32_t(v), 150, 30));
        const TriangleSoup sp = sphereSoup(25.0, 40.0, 16, 32);
        Voxelizer vs(sp, sets[v]);
        add(checkMayHave(vs, 900u + uint32_t(v), 120, 40));
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(empty > 50);
    // A good share of the empty windows is recognised (deep interiors of Solid depth 0 are not).
    TV_CHECK(emptyFalse * 3 > empty);
}

TV_TEST(voxelize_may_have_voxels_edge_cases) {
    const TriangleSoup sp = sphereSoup(20.0, 30.0, 16, 32);
    Voxelizer vz(sp, solid(3.0));
    const ivec3 bmin = vz.boundsMin(), bmax = vz.boundsMax();
    TV_CHECK(vz.mayHaveVoxels(bmin, bmax));
    TV_CHECK(!vz.mayHaveVoxels(bmax, bmax + ivec3(5)));                  // beyond the bounds
    TV_CHECK(!vz.mayHaveVoxels(bmin - ivec3(9), bmin));                  // before them
    TV_CHECK(!vz.mayHaveVoxels(ivec3(30, 30, 30), ivec3(30, 31, 31)));   // empty window
    TV_CHECK(!vz.mayHaveVoxels(ivec3(29, 29, 29), ivec3(31, 31, 31)));   // the sphere's hollow core (depth 3)
    TV_CHECK(vz.mayHaveVoxels(ivec3(49, 29, 29), ivec3(52, 31, 31)));    // the surface at x = 50
    const TriangleSoup none;
    Voxelizer ev(none, solid(3.0));
    TV_CHECK(!ev.mayHaveVoxels(ivec3(-5), ivec3(5)));
}

TV_TEST(voxelize_into_tree_matches_per_voxel_set) {
    // voxelizeInto onto a tree that already holds voxels (the brick merge keeps them), for
    // random windows and offsets (including ones that cut the tree and unaligned ones), equals
    // writing the voxelize() output with tree.set.
    const TriangleSoup s = sphereSoup(30.0, 40.0, 20, 40);
    Voxelizer vz(s, solid(3.0));
    std::mt19937 rng(424242u);
    auto pick = [&](int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); };
    int bad = 0;
    for (int n = 0; n < 12; ++n) {
        VoxelTree a(3), b(3); // 64^3: voxels land on both sides of its faces
        for (int k = 0; k < 400; ++k) {
            const ivec3 p(pick(0, 63), pick(0, 63), pick(0, 63));
            const VoxelAttr at{uint16_t(pick(1, 40)), uint16_t(pick(0, 3))};
            a.set(p, at);
            b.set(p, at);
        }
        const ivec3 off(pick(-60, 40), pick(-60, 40), pick(-60, 40));
        const ivec3 lo(pick(0, 50), pick(0, 50), pick(0, 50));
        const ivec3 hi = n % 4 == 0 ? vz.boundsMax() : lo + ivec3(pick(1, 90), pick(1, 90), pick(1, 90));
        const auto vox = run(vz, lo, hi);
        uint64_t expect = 0;
        for (const VoxelOut& v : vox) {
            const ivec3 q = v.p + off;
            if (!b.contains(q)) continue;
            b.set(q, v.attr);
            ++expect;
        }
        const uint64_t got = vz.voxelizeInto(lo, hi, off, a);
        if (got != expect) ++bad;
        if (a.stats().voxelCount != b.stats().voxelCount) ++bad;
        for (int32_t z = 0; z < 64; z += 4)
            for (int32_t y = 0; y < 64; y += 4)
                for (int32_t x = 0; x < 64; x += 4) {
                    std::vector<VoxelAttr> aa, ba;
                    const uint64_t am = a.readBrick(ivec3(x, y, z), &aa), bm = b.readBrick(ivec3(x, y, z), &ba);
                    if (am != bm || aa != ba) ++bad;
                }
    }
    TV_CHECK_EQ(bad, 0);
}
