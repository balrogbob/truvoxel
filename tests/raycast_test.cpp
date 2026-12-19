// Tests for the CPU ray queries (voxel/raycast.hpp). The hierarchical raycast() must agree with
// the voxel-stepping raycastReference() on random scenes, within the tie rules in raycast.hpp.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::occluded;
using tv::voxel::raycast;
using tv::voxel::raycastReference;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

// Deterministic generator for all random choices in this file.
class Rng {
public:
    explicit Rng(uint32_t seed) : m_gen(seed) {}

    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(m_gen); }
    // Uniform integer in [lo, hi].
    int32_t range(int32_t lo, int32_t hi) { return std::uniform_int_distribution<int32_t>(lo, hi)(m_gen); }
    bool chance(float p) { return uniform(0.0f, 1.0f) < p; }
    VoxelAttr attr() {
        VoxelAttr a;
        a.material = static_cast<uint16_t>(range(1, 7));
        a.normal = static_cast<uint16_t>(range(0, 0xFFFF));
        return a;
    }

private:
    std::mt19937 m_gen;
};

// Random direction on the unit sphere (rejection sampling from the cube).
vec3 randomUnit(Rng& rng) {
    for (;;) {
        const vec3 d{rng.uniform(-1.0f, 1.0f), rng.uniform(-1.0f, 1.0f), rng.uniform(-1.0f, 1.0f)};
        const float len2 = dot(d, d);
        if (len2 > 1e-4f && len2 <= 1.0f)
            return d / std::sqrt(len2);
    }
}

// Mix of origins inside the box, on a sphere around it, and integer lattice origins; directions
// include random, axis-aligned, 45 degree and 3-axis diagonals, zero components and
// non-normalized vectors.
Ray randomRay(Rng& rng, float n) {
    vec3 origin;
    if (rng.chance(0.5f)) {
        origin = vec3{rng.uniform(0.0f, n), rng.uniform(0.0f, n), rng.uniform(0.0f, n)};
        if (rng.chance(0.2f))
            origin = vec3{std::floor(origin.x), std::floor(origin.y), std::floor(origin.z)};
    } else {
        const vec3 center{0.5f * n, 0.5f * n, 0.5f * n};
        const vec3 unit = normalize(randomUnit(rng));
        const float radius = n * rng.uniform(1.0f, 1.6f);
        origin = center + unit * radius;
    }

    vec3 dir;
    switch (rng.range(0, 7)) {
    case 0:
    case 1:
        dir = randomUnit(rng);
        break;
    case 2: { // axis-aligned
        const int32_t axis = rng.range(0, 2);
        dir[axis] = rng.chance(0.5f) ? 1.0f : -1.0f;
        break;
    }
    case 3: { // 45 degree diagonal, not normalized
        const int32_t a = rng.range(0, 2);
        const int32_t b = (a + rng.range(1, 2)) % 3;
        dir[a] = rng.chance(0.5f) ? 1.0f : -1.0f;
        dir[b] = rng.chance(0.5f) ? 1.0f : -1.0f;
        break;
    }
    case 4: // 3-axis diagonal
        dir = vec3{rng.chance(0.5f) ? 1.0f : -1.0f, rng.chance(0.5f) ? 1.0f : -1.0f,
                   rng.chance(0.5f) ? 1.0f : -1.0f};
        break;
    case 5: { // zero component
        dir = randomUnit(rng);
        dir[rng.range(0, 2)] = 0.0f;
        break;
    }
    case 6: { // non-normalized
        const vec3 unit = randomUnit(rng);
        const float length = rng.uniform(0.1f, 10.0f);
        dir = unit * length;
        break;
    }
    default:
        dir = randomUnit(rng);
        break;
    }
    if (dot(dir, dir) == 0.0f)
        dir = vec3{1.0f, 0.0f, 0.0f};
    return Ray{origin, dir};
}

// Infinite, random, or random finite tMax.
float randomTMax(Rng& rng, float n) {
    switch (rng.range(0, 9)) {
    case 0:
    case 1:
    case 2:
        return std::numeric_limits<float>::infinity();
    case 3:
    case 4:
    case 5:
        return rng.uniform(0.0f, 2.0f * n);
    default:
        return rng.uniform(0.0f, 4.0f * n);
    }
}

// A normal is either zero (ray started inside solid, so t == 0) or a unit axis vector that
// faces the ray.
bool validNormal(ivec3 normal, vec3 dir, float t, float tol) {
    if (normal == ivec3{0, 0, 0})
        return std::fabs(t) <= tol;
    const int32_t nonzero = (normal.x != 0 ? 1 : 0) + (normal.y != 0 ? 1 : 0) + (normal.z != 0 ? 1 : 0);
    const int32_t length = std::abs(normal.x) + std::abs(normal.y) + std::abs(normal.z);
    const bool unitAxis = nonzero == 1 && length == 1;
    return unitAxis && dot(vec3(normal), dir) < 0.0f;
}

// True if the ray meets two voxel-grid planes at once at parameter t (an exact edge or corner
// crossing). Only there may the two traversals resolve the ray differently (raycast.hpp, ties).
// "Exact" means up to float rounding of origin + t * direction: a few ulps of the magnitude
// involved, not a fraction of a voxel.
bool atTie(const Ray& ray, float t) {
    int crossings = 0;
    for (int axis = 0; axis < 3; ++axis) {
        if (ray.direction[axis] == 0.0f)
            continue;
        const float pos = ray.origin[axis] + t * ray.direction[axis];
        const float magnitude = std::max({1.0f, std::fabs(ray.origin[axis]), std::fabs(pos)});
        const float posTol = 8.0f * std::numeric_limits<float>::epsilon() * magnitude;
        if (std::fabs(pos - std::round(pos)) <= posTol)
            ++crossings;
    }
    return crossings >= 2;
}

// Double-precision slab test against one voxel grown (grow > 0) or shrunk (grow < 0) by a
// margin. Returns the entry parameter, or +inf if the ray misses it within [0, tMax].
double slabEntry(const double o[3], const double d[3], const ivec3& v, double grow, double tMax) {
    const double inf = std::numeric_limits<double>::infinity();
    double t0 = 0.0;
    double t1 = tMax;
    for (int a = 0; a < 3; ++a) {
        const double lo = v[a] - grow;
        const double hi = v[a] + 1 + grow;
        if (d[a] == 0.0) {
            if (o[a] < lo || o[a] > hi)
                return inf;
            continue;
        }
        double a0 = (lo - o[a]) / d[a];
        double a1 = (hi - o[a]) / d[a];
        if (a0 > a1)
            std::swap(a0, a1);
        t0 = std::max(t0, a0);
        t1 = std::min(t1, a1);
        if (t0 > t1)
            return inf;
    }
    return t0;
}

// Margin, in voxels, of the slab bounds used to check accepted tie resolutions.
constexpr double kSlabMargin = 0.02;

// A hit's t must lie in the double-precision interval of its voxel: no earlier than the entry into
// the voxel grown by the margin, and no later than the entry into the voxel shrunk by it.
bool withinSlabInterval(const Ray& ray, float tMax, const RayHit& h) {
    const double o[3] = {ray.origin.x, ray.origin.y, ray.origin.z};
    const double d[3] = {ray.direction.x, ray.direction.y, ray.direction.z};
    const double tm = static_cast<double>(tMax);
    const double tIn = slabEntry(o, d, h.voxel, kSlabMargin, tm);
    const double tOut = slabEntry(o, d, h.voxel, -kSlabMargin, tm);
    const double t = static_cast<double>(h.t);
    const double tol = 1e-3 * std::max(1.0, std::fabs(t));
    return t >= tIn - tol && t <= tOut + tol;
}

// For a tie resolution that disagreement() accepted: each hit must still be a valid entry of
// its voxel. Empty string if so.
std::string checkAcceptedTie(const Ray& ray, float tMax, const RayHit& a, const RayHit& b) {
    for (const RayHit* h : {&a, &b}) {
        if (h->hit && !withinSlabInterval(ray, tMax, *h))
            return "accepted tie: hit t outside the slab interval of its voxel";
    }
    return {};
}

// Checks one hit on its own: t range, stored attribute, normal convention.
std::string checkHit(const VoxelTree& tree, const Ray& ray, float tMax, const RayHit& h, float tol) {
    if (h.t < -tol || h.t > tMax + tol)
        return "t outside [0, tMax]";
    const std::optional<VoxelAttr> stored = tree.get(h.voxel);
    if (!stored || !(*stored == h.attr))
        return "attr differs from tree.get(voxel)";
    if (!validNormal(h.normal, ray.direction, h.t, tol))
        return "normal is not a unit axis facing the ray";
    if (!(h.normal == ivec3{0, 0, 0})) {
        // The hit point lies on the voxel face the normal names.
        const int32_t ax = h.normal.x != 0 ? 0 : (h.normal.y != 0 ? 1 : 2);
        const float face = static_cast<float>(h.voxel[ax] + (h.normal[ax] < 0 ? 0 : 1));
        const float pos = ray.origin[ax] + h.t * ray.direction[ax];
        if (std::fabs(pos - face) > 1e-3f * std::max(1.0f, std::fabs(face)))
            return "hit point is not on the reported entry face";
    }
    return {};
}

// Empty string when the two hits agree under the conventions in raycast.hpp, otherwise a
// description of the disagreement.
std::string disagreement(const VoxelTree& tree, const Ray& ray, float tMax, const RayHit& a,
                         const RayHit& b) {
    if (!a.hit && !b.hit)
        return {};
    const float tEstimate = std::max(a.hit ? std::fabs(a.t) : 0.0f, b.hit ? std::fabs(b.t) : 0.0f);
    const float tol = 1e-4f * std::max(1.0f, tEstimate);

    if (a.hit != b.hit) {
        // Only an exact multi-plane crossing may hit in one traversal and miss in the other.
        const RayHit& hit = a.hit ? a : b;
        if (!atTie(ray, hit.t))
            return "hit flag differs";
    } else if (std::fabs(a.t - b.t) > tol) {
        // Ties can send the reference through a neighbouring voxel, which shifts the first hit.
        if (!atTie(ray, std::min(a.t, b.t)))
            return "t differs";
    } else if (!(a.voxel == b.voxel) && !atTie(ray, std::min(a.t, b.t))) {
        // Two hits at the same point name different voxels only on a voxel edge or corner.
        return "voxels differ away from an exact tie";
    }

    if (a.hit) {
        const std::string why = checkHit(tree, ray, tMax, a, tol);
        if (!why.empty())
            return why;
    }
    if (b.hit) {
        const std::string why = checkHit(tree, ray, tMax, b, tol);
        if (!why.empty())
            return why;
    }
    return {};
}

void reportMismatch(const char* scene, const Ray& ray, float tMax, const std::string& why,
                    const RayHit& a, const RayHit& b) {
    std::printf("    [%s] %s: origin (%g, %g, %g) dir (%g, %g, %g) tMax %g\n", scene, why.c_str(),
                ray.origin.x, ray.origin.y, ray.origin.z, ray.direction.x, ray.direction.y,
                ray.direction.z, tMax);
    std::printf("      raycast:    hit=%d t=%g voxel (%d, %d, %d) normal (%d, %d, %d)\n", a.hit ? 1 : 0,
                a.t, a.voxel.x, a.voxel.y, a.voxel.z, a.normal.x, a.normal.y, a.normal.z);
    std::printf("      reference:  hit=%d t=%g voxel (%d, %d, %d) normal (%d, %d, %d)\n", b.hit ? 1 : 0,
                b.t, b.voxel.x, b.voxel.y, b.voxel.z, b.normal.x, b.normal.y, b.normal.z);
}

// Random rays against one scene: hierarchical and reference traversal must agree, and
// occluded() must match raycast().hit.
void checkScene(const char* scene, const VoxelTree& tree, uint32_t seed, int rayCount) {
    Rng rng(seed);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    int hits = 0;
    int tieResolved = 0;
    for (int i = 0; i < rayCount; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        const RayHit a = raycast(tree, ray, tMax);
        const RayHit b = raycastReference(tree, ray, tMax);
        if (a.hit)
            ++hits;

        std::string why = disagreement(tree, ray, tMax, a, b);
        if (why.empty() && occluded(tree, ray, tMax) != a.hit)
            why = "occluded() disagrees with raycast().hit";
        const bool tieDiffers =
            a.hit != b.hit || (a.hit && std::fabs(a.t - b.t) > 1e-4f * std::max(1.0f, std::fabs(a.t)));
        if (why.empty() && tieDiffers) {
            ++tieResolved;
            why = checkAcceptedTie(ray, tMax, a, b);
        }
        if (!why.empty()) {
            if (mismatches < 5)
                reportMismatch(scene, ray, tMax, why, a, b);
            ++mismatches;
        }
    }
    std::printf("    [%s] %d rays, %d hits, %d mismatches, %d exact-tie resolutions accepted (%.3f%%)\n",
                scene, rayCount, hits, mismatches, tieResolved,
                100.0 * static_cast<double>(tieResolved) / rayCount);
    TV_CHECK_EQ(mismatches, 0);
    TV_CHECK(tieResolved * 100 <= rayCount); // at most 1% of rays may be tie resolutions
    TV_CHECK(hits > 0);
}

// Same-named helper for the hand-made cases: checks the expected hit exactly.
void expectHit(const VoxelTree& tree, const Ray& ray, float tMax, ivec3 voxel, float t,
               ivec3 normal) {
    const RayHit a = raycast(tree, ray, tMax);
    const RayHit b = raycastReference(tree, ray, tMax);
    TV_REQUIRE(a.hit);
    TV_REQUIRE(b.hit);
    TV_CHECK(a.voxel == voxel);
    TV_CHECK(a.normal == normal);
    TV_CHECK(std::fabs(a.t - t) <= 1e-4f * std::max(1.0f, std::fabs(t)));
    TV_CHECK(b.voxel == voxel);
    TV_CHECK(b.normal == normal);
    TV_CHECK(std::fabs(b.t - t) <= 1e-4f * std::max(1.0f, std::fabs(t)));
    TV_CHECK(occluded(tree, ray, tMax));
    const std::string why = disagreement(tree, ray, tMax, a, b);
    if (!why.empty())
        ::tvtest::reportFailure(__FILE__, __LINE__, "raycast and reference disagree: " + why);
}

void expectMiss(const VoxelTree& tree, const Ray& ray, float tMax) {
    const RayHit a = raycast(tree, ray, tMax);
    const RayHit b = raycastReference(tree, ray, tMax);
    TV_CHECK(!a.hit);
    TV_CHECK(!b.hit);
    TV_CHECK(!occluded(tree, ray, tMax));
}

// Random sparse scene: a few thousand isolated voxels, a small cube and a sphere.
void populateSparse(VoxelTree& tree, Rng& rng) {
    const int32_t n = tree.extent();
    for (int i = 0; i < 3000; ++i) {
        const ivec3 p{rng.range(0, n - 1), rng.range(0, n - 1), rng.range(0, n - 1)};
        tree.set(p, rng.attr());
    }
    tree.fillBox(ivec3{100, 100, 100}, ivec3{108, 108, 108}, VoxelAttr{3, 0});
    tree.fillSphere(vec3{200.0f, 50.0f, 128.0f}, 10.0f, VoxelAttr{5, 0});
}

} // namespace

TV_TEST(RaycastEmptyTree) {
    VoxelTree tree(3);
    Rng rng(0xE000);
    const float n = static_cast<float>(tree.extent());
    for (int i = 0; i < 500; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        expectMiss(tree, ray, tMax);
    }
}

TV_TEST(RaycastSingleVoxelAxes) {
    // Voxel (10, 20, 30) with rays from each of the six axis directions. Expected t is the
    // distance along the (unnormalized) direction to the entry face.
    VoxelTree tree(3);
    const ivec3 v{10, 20, 30};
    const VoxelAttr attr{5, 77};
    TV_REQUIRE(tree.set(v, attr));

    // Origins outside the tree (the tree is [0, 64)^3); lateral offsets hit the voxel centre.
    expectHit(tree, Ray{vec3{-5.0f, 20.5f, 30.5f}, vec3{1.0f, 0.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), v, 15.0f, ivec3{-1, 0, 0});
    expectHit(tree, Ray{vec3{100.0f, 20.5f, 30.5f}, vec3{-1.0f, 0.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), v, 89.0f, ivec3{1, 0, 0});
    expectHit(tree, Ray{vec3{10.5f, -7.0f, 30.5f}, vec3{0.0f, 1.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), v, 27.0f, ivec3{0, -1, 0});
    expectHit(tree, Ray{vec3{10.5f, 100.0f, 30.5f}, vec3{0.0f, -1.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), v, 79.0f, ivec3{0, 1, 0});
    expectHit(tree, Ray{vec3{10.5f, 20.5f, -3.0f}, vec3{0.0f, 0.0f, 1.0f}},
              std::numeric_limits<float>::infinity(), v, 33.0f, ivec3{0, 0, -1});
    expectHit(tree, Ray{vec3{10.5f, 20.5f, 100.0f}, vec3{0.0f, 0.0f, -1.0f}},
              std::numeric_limits<float>::infinity(), v, 69.0f, ivec3{0, 0, 1});

    // Non-unit direction: t is in multiples of the direction, so it halves.
    expectHit(tree, Ray{vec3{100.0f, 20.5f, 30.5f}, vec3{-2.0f, 0.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), v, 44.5f, ivec3{1, 0, 0});

    // Returned attribute is the stored one.
    const RayHit hit = raycast(tree, Ray{vec3{-5.0f, 20.5f, 30.5f}, vec3{1.0f, 0.0f, 0.0f}}, 100.0f);
    TV_CHECK(hit.attr == attr);
}

TV_TEST(RaycastStartInsideSolid) {
    VoxelTree tree(3);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{8, 8, 8}, VoxelAttr{2, 0});

    // Ray starts inside solid voxel (2, 2, 2): hit at t = 0 with a zero normal.
    const Ray inside{vec3{2.5f, 2.5f, 2.5f}, vec3{1.0f, 0.0f, 0.0f}};
    const RayHit hit = raycast(tree, inside, 100.0f);
    TV_REQUIRE(hit.hit);
    TV_CHECK_EQ(hit.t, 0.0f);
    TV_CHECK(hit.voxel == (ivec3{2, 2, 2}));
    TV_CHECK(hit.normal == (ivec3{0, 0, 0}));
    TV_CHECK(hit.attr == (VoxelAttr{2, 0}));
    expectHit(tree, inside, 100.0f, ivec3{2, 2, 2}, 0.0f, ivec3{0, 0, 0});

    // Ray starts outside the tree and enters the block from -x.
    expectHit(tree, Ray{vec3{-5.0f, 2.5f, 2.5f}, vec3{1.0f, 0.0f, 0.0f}},
              std::numeric_limits<float>::infinity(), ivec3{0, 2, 2}, 5.0f, ivec3{-1, 0, 0});
}

TV_TEST(RaycastMissesBox) {
    VoxelTree tree(3);
    tree.set(ivec3{10, 20, 30}, VoxelAttr{1, 0});
    // Parallel to x, but beside the box (box is [0, 64)^3).
    expectMiss(tree, Ray{vec3{-5.0f, 100.0f, 30.0f}, vec3{1.0f, 0.0f, 0.0f}},
               std::numeric_limits<float>::infinity());
    expectMiss(tree, Ray{vec3{-5.0f, -1.0f, 30.0f}, vec3{1.0f, 0.0f, 0.0f}},
               std::numeric_limits<float>::infinity());
    // Points away from the box.
    expectMiss(tree, Ray{vec3{-5.0f, 20.5f, 30.5f}, vec3{-1.0f, 0.0f, 0.0f}},
               std::numeric_limits<float>::infinity());
    // Enters the box but passes below the only solid voxel (10, 20, 30).
    expectMiss(tree, Ray{vec3{-5.0f, -5.0f, 0.5f}, vec3{1.0f, 0.5f, 0.0f}},
               std::numeric_limits<float>::infinity());
}

TV_TEST(RaycastTMaxLimit) {
    VoxelTree tree(3);
    tree.set(ivec3{10, 20, 30}, VoxelAttr{1, 0});
    const Ray ray{vec3{-5.0f, 20.5f, 30.5f}, vec3{1.0f, 0.0f, 0.0f}}; // t = 15
    expectMiss(tree, ray, 14.9f);
    expectMiss(tree, ray, 0.0f);
    expectHit(tree, ray, 15.01f, ivec3{10, 20, 30}, 15.0f, ivec3{-1, 0, 0});
    expectHit(tree, ray, std::numeric_limits<float>::infinity(), ivec3{10, 20, 30}, 15.0f,
              ivec3{-1, 0, 0});
    TV_CHECK(!occluded(tree, ray, 14.9f));
    TV_CHECK(occluded(tree, ray, 15.01f));
}

TV_TEST(RaycastRandomDensity0005) {
    VoxelTree tree(3);
    tv::world::generateRandom(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 0.0005f, 11);
    checkScene("density 0.0005", tree, 0xD005, 2400);
}

TV_TEST(RaycastRandomDensity001) {
    VoxelTree tree(3);
    tv::world::generateRandom(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 0.01f, 12);
    checkScene("density 0.01", tree, 0xD001, 2400);
}

TV_TEST(RaycastRandomDensity02) {
    VoxelTree tree(3);
    tv::world::generateRandom(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 0.2f, 13);
    checkScene("density 0.2", tree, 0xD020, 2400);
}

TV_TEST(RaycastSpheres) {
    VoxelTree tree(3);
    tv::world::generateSpheres(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 25, 2.0f, 6.0f, 5);
    checkScene("spheres 64^3", tree, 0x5F01, 2400);

    VoxelTree small(2);
    tv::world::generateSpheres(small, ivec3{0, 0, 0}, ivec3{16, 16, 16}, 6, 1.0f, 3.0f, 9);
    checkScene("spheres 16^3", small, 0x5F02, 2400);
}

TV_TEST(RaycastTerrain) {
    VoxelTree tree(3);
    tv::world::TerrainDesc desc;
    desc.minCorner = ivec3{0, 0, 0};
    desc.maxExclusive = ivec3{64, 32, 64};
    desc.baseHeight = 12.0f;
    desc.amplitude = 8.0f;
    desc.wavelength = 32.0f;
    desc.octaves = 3;
    desc.seed = 7;
    desc.shell = 4;
    tv::world::generateTerrain(tree, desc);
    TV_REQUIRE(tree.stats().voxelCount > 0);
    checkScene("terrain 64x32x64", tree, 0x7E22, 2400);
}

TV_TEST(RaycastSparse256) {
    VoxelTree tree(4); // 256^3
    Rng rng(0x2560);
    populateSparse(tree, rng);
    TV_REQUIRE(tree.validate());
    checkScene("sparse 256^3", tree, 0x2561, 2400);
}

TV_TEST(RaycastSparseStepCount) {
    VoxelTree tree(4); // 256^3
    Rng sceneRng(0x2570);
    populateSparse(tree, sceneRng);

    Rng rng(0x2571);
    const float n = static_cast<float>(tree.extent());
    const int rayCount = 2000;
    uint64_t hierarchical = 0;
    uint64_t reference = 0;
    for (int i = 0; i < rayCount; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = std::numeric_limits<float>::infinity();
        hierarchical += raycast(tree, ray, tMax).steps;
        reference += raycastReference(tree, ray, tMax).steps;
    }
    const double avgHierarchical = static_cast<double>(hierarchical) / rayCount;
    const double avgReference = static_cast<double>(reference) / rayCount;
    std::printf("    average steps: raycast %.1f, reference %.1f (ratio %.3f)\n", avgHierarchical,
                avgReference, avgHierarchical / avgReference);
    TV_CHECK(avgHierarchical < avgReference);
    // Regression bound: 1.5 times the average measured with this scene and these rays (15.8).
    constexpr double kMaxAverageSteps = 1.5 * 15.8;
    TV_CHECK(avgHierarchical < kMaxAverageSteps);
}

TV_TEST(RaycastOccludedMatchesHit) {
    VoxelTree tree(3);
    tv::world::generateBlobs(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 24.0f, 0.2f, 21);
    Rng rng(0x0CC1);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    for (int i = 0; i < 1000; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        if (occluded(tree, ray, tMax) != raycast(tree, ray, tMax).hit)
            ++mismatches;
    }
    TV_CHECK_EQ(mismatches, 0);
}

namespace {

// The corner-clustered scene of s2.cpp / s3.cpp, built with the same random sequence and the
// same argument expressions so the hang reproducer ray hits the same voxels. Returns the voxels
// that were newly set.
std::vector<ivec3> populateCornerScene(VoxelTree& tree) {
    const int32_t E = tree.extent();
    std::mt19937 g(7);
    auto I = [&](int a, int b) { return std::uniform_int_distribution<int>(a, b)(g); };
    std::vector<ivec3> solid;
    auto put = [&](int x, int y, int z) {
        const ivec3 p{x, y, z};
        if (tree.set(p, VoxelAttr{1, 0}))
            solid.push_back(p);
    };
    for (int cx : {0, E - 1})
        for (int cy : {0, E - 1})
            for (int cz : {0, E - 1})
                for (int k = 0; k < 8; k++)
                    put(std::clamp(cx + (cx ? -1 : 1) * I(0, 300), 0, E - 1),
                        std::clamp(cy + (cy ? -1 : 1) * I(0, 300), 0, E - 1),
                        std::clamp(cz + (cz ? -1 : 1) * I(0, 300), 0, E - 1));
    for (int k = 0; k < 200; k++)
        put(I(0, E - 1), I(0, E - 1), I(0, E - 1));
    return solid;
}

// Both traversals agree on one ray under the tie rules, and both stay within the iteration bound.
void checkRayAgrees(const char* scene, const VoxelTree& tree, const Ray& ray, float tMax) {
    const RayHit a = raycast(tree, ray, tMax);
    const RayHit b = raycastReference(tree, ray, tMax);
    const uint32_t bound = 3u * static_cast<uint32_t>(tree.extent());
    TV_CHECK(a.steps <= bound);
    TV_CHECK(b.steps <= bound);
    TV_CHECK(occluded(tree, ray, tMax) == a.hit);
    const std::string why = disagreement(tree, ray, tMax, a, b);
    if (!why.empty())
        reportMismatch(scene, ray, tMax, why, a, b);
    TV_CHECK(why.empty());
}

// Rays aimed at random solid voxels from inside and outside the tree. Each hit must lie between
// the earliest entry into an expanded solid voxel and the earliest entry into a shrunk one (a
// margin of 0.02 voxel makes the bounds robust to float rounding); a hit must exist whenever the
// shrunk bound exists; and no ray may reach the iteration cap.
void checkAgainstSlabOracle(const char* scene, const VoxelTree& tree, const std::vector<ivec3>& solid,
                            uint32_t seed, int rayCount) {
    Rng rng(seed);
    const float n = static_cast<float>(tree.extent());
    const uint32_t bound = 3u * static_cast<uint32_t>(tree.extent());
    const double inf = std::numeric_limits<double>::infinity();
    const double margin = 0.02;
    const float tMax = 1e7f;
    int capHits = 0;
    int falseMisses = 0;
    int falseHits = 0;
    int hits = 0;
    for (int i = 0; i < rayCount; ++i) {
        const ivec3 target = solid[static_cast<size_t>(rng.range(0, static_cast<int32_t>(solid.size()) - 1))];
        const vec3 origin = (i & 1) ? vec3{rng.uniform(0.0f, n), rng.uniform(0.0f, n), rng.uniform(0.0f, n)}
                                    : vec3{rng.uniform(-2.0f, n + 2.0f), rng.uniform(-2.0f, n + 2.0f),
                                           rng.uniform(-2.0f, n + 2.0f)};
        vec3 dir{static_cast<float>(target.x) + rng.uniform(0.0f, 1.0f) - origin.x,
                 static_cast<float>(target.y) + rng.uniform(0.0f, 1.0f) - origin.y,
                 static_cast<float>(target.z) + rng.uniform(0.0f, 1.0f) - origin.z};
        if (dot(dir, dir) == 0.0f)
            continue;
        if (i % 5 == 0)
            dir = normalize(dir);

        const double od[3] = {origin.x, origin.y, origin.z};
        const double dd[3] = {dir.x, dir.y, dir.z};
        double tIn = inf;
        double tOut = inf;
        for (const ivec3& v : solid) {
            tIn = std::min(tIn, slabEntry(od, dd, v, margin, tMax));
            tOut = std::min(tOut, slabEntry(od, dd, v, -margin, tMax));
        }

        const RayHit h = raycast(tree, Ray{origin, dir}, tMax);
        if (h.steps > bound)
            ++capHits;
        if (h.hit)
            ++hits;
        const double tol = 1e-3 * std::max(1.0, std::fabs(tOut < inf ? tOut : tIn));
        bool bad = false;
        if (tOut < inf && !h.hit) {
            ++falseMisses;
            bad = true;
        } else if (h.hit && h.t < tIn - tol) {
            ++falseHits;
            bad = true;
        } else if (h.hit && tOut < inf && h.t > tOut + tol) {
            ++falseHits;
            bad = true;
        }
        if (bad && falseMisses + falseHits <= 3) {
            std::printf("    [%s] o=(%.9g %.9g %.9g) d=(%.9g %.9g %.9g) hit=%d t=%.9g oracle tIn=%.9g tOut=%.9g\n",
                        scene, origin.x, origin.y, origin.z, dir.x, dir.y, dir.z, h.hit ? 1 : 0, h.t, tIn,
                        tOut);
        }
    }
    std::printf("    [%s] %d rays, %d hits, %d cap hits, %d false misses, %d false hits\n", scene, rayCount,
                hits, capHits, falseMisses, falseHits);
    TV_CHECK_EQ(capHits, 0);
    TV_CHECK_EQ(falseMisses, 0);
    TV_CHECK_EQ(falseHits, 0);
    TV_CHECK(hits > 0);
}

} // namespace

TV_TEST(RaycastHangReproducer) {
    // The rootLevel-5 ray that made the earlier traversal step back and forth between two voxels
    // at a near-tie and never finish. It must now terminate within the iteration bound, and agree
    // with the reference.
    VoxelTree tree(5);
    populateCornerScene(tree);
    const Ray ray{vec3{516.766113f, 872.727234f, 869.529236f},
                  vec3{-151.140137f, -469.971222f, -459.666718f}};
    const RayHit a = raycast(tree, ray, 1e7f);
    TV_CHECK(a.steps <= 3u * static_cast<uint32_t>(tree.extent()));
    checkRayAgrees("hang reproducer", tree, ray, 1e7f);
}

TV_TEST(RaycastRandomHitsSlabOracle) {
    // 50k rays per scene, each aimed at a random solid voxel, checked against the double-precision
    // slab oracle (rootLevel 5 and rootLevel 8, the same corner-clustered scene).
    {
        VoxelTree tree(5);
        const std::vector<ivec3> solid = populateCornerScene(tree);
        checkAgainstSlabOracle("corners rootLevel 5", tree, solid, 0x0A05, 50000);
    }
    {
        VoxelTree tree(8);
        const std::vector<ivec3> solid = populateCornerScene(tree);
        checkAgainstSlabOracle("corners rootLevel 8", tree, solid, 0x0A08, 50000);
    }
}

TV_TEST(RaycastNonFiniteInputs) {
    // Every one of these would hit a solid tree if it were valid: the box is full.
    VoxelTree tree(3);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{64, 64, 64}, VoxelAttr{1, 0});
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<Ray> invalid = {
        Ray{vec3{nan, 5.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}},
        Ray{vec3{-5.0f, nan, 5.5f}, vec3{1.0f, 0.0f, 0.0f}},
        Ray{vec3{-5.0f, 5.5f, inf}, vec3{0.0f, 0.0f, 1.0f}},
        Ray{vec3{-5.0f, 5.5f, -inf}, vec3{1.0f, 0.0f, 0.0f}},
        Ray{vec3{-5.0f, 5.5f, 5.5f}, vec3{nan, 0.0f, 0.0f}},
        Ray{vec3{-5.0f, 5.5f, 5.5f}, vec3{inf, 0.0f, 0.0f}},
        Ray{vec3{-5.0f, 5.5f, 5.5f}, vec3{0.0f, -inf, 0.0f}},
        Ray{vec3{10.5f, 10.5f, 10.5f}, vec3{0.0f, 0.0f, 0.0f}},     // zero direction, inside
        Ray{vec3{-5.0f, 5.5f, 5.5f}, vec3{1e-31f, 0.0f, 0.0f}},      // below the tiny threshold
        Ray{vec3{-5.0f, 5.5f, 5.5f}, vec3{1e-31f, -1e-31f, 1e-31f}}, // all components tiny
    };
    for (const Ray& ray : invalid) {
        const RayHit a = raycast(tree, ray, inf);
        const RayHit b = raycastReference(tree, ray, inf);
        TV_CHECK(!a.hit);
        TV_CHECK(!b.hit);
        TV_CHECK_EQ(a.steps, 0u);
        TV_CHECK_EQ(b.steps, 0u);
        TV_CHECK(!occluded(tree, ray, inf));
    }
}

TV_TEST(RaycastBoundaryOrigin) {
    VoxelTree tree(2); // extent 16
    TV_REQUIRE(tree.set(ivec3{15, 5, 5}, VoxelAttr{1, 0}));
    TV_REQUIRE(tree.set(ivec3{0, 5, 5}, VoxelAttr{1, 0}));
    const float inf = std::numeric_limits<float>::infinity();

    // Origin exactly on the face x = 16 is outside the half-open box: a ray leaving it misses.
    expectMiss(tree, Ray{vec3{16.0f, 5.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf);
    // A ray entering through that face hits at t = 0 with the entry normal.
    expectHit(tree, Ray{vec3{16.0f, 5.5f, 5.5f}, vec3{-1.0f, 0.0f, 0.0f}}, inf, ivec3{15, 5, 5}, 0.0f,
              ivec3{1, 0, 0});
    // Parallel to the face and outside the box: a miss.
    expectMiss(tree, Ray{vec3{16.0f, 5.5f, 5.5f}, vec3{0.0f, 1.0f, 0.0f}}, inf);

    // Origin exactly on x = 0 is inside: the voxel it starts in is solid, so t = 0, zero normal,
    // and the hit takes one iteration.
    expectHit(tree, Ray{vec3{0.0f, 5.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf, ivec3{0, 5, 5}, 0.0f,
              ivec3{0, 0, 0});
    TV_CHECK_EQ(raycast(tree, Ray{vec3{0.0f, 5.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf).steps, 1u);
    TV_CHECK_EQ(raycastReference(tree, Ray{vec3{0.0f, 5.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf).steps, 1u);
}

TV_TEST(RaycastHalfIntegerTies) {
    // Half-integer origins with integer directions cross voxel edges and corners exactly. The two
    // traversals may then resolve differently, but only at such a tie (see disagreement()).
    Rng rng(0x7113);
    const float densities[] = {0.002f, 0.032f, 0.062f, 0.092f, 0.152f};
    uint32_t seed = 1;
    for (const float density : densities) {
        VoxelTree tree(3); // 64^3
        tv::world::generateRandom(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, density, seed++);
        const int32_t extent = tree.extent();
        const uint32_t bound = 3u * static_cast<uint32_t>(extent);
        int mismatches = 0;
        int ties = 0;
        for (int i = 0; i < 1500; ++i) {
            // Half-integer coordinates in [0, extent) for odd i, in [-2, extent + 2) otherwise.
            const int32_t lo = (i & 1) ? 0 : -4;
            const int32_t hi = (i & 1) ? 2 * extent - 1 : 2 * extent + 3;
            const vec3 origin{static_cast<float>(rng.range(lo, hi)) * 0.5f,
                              static_cast<float>(rng.range(lo, hi)) * 0.5f,
                              static_cast<float>(rng.range(lo, hi)) * 0.5f};
            vec3 dir{static_cast<float>(rng.range(-2, 2)), static_cast<float>(rng.range(-2, 2)),
                     static_cast<float>(rng.range(-2, 2))};
            if (dot(dir, dir) == 0.0f)
                dir.y = 1.0f;
            const Ray ray{origin, dir};
            const RayHit a = raycast(tree, ray, 500.0f);
            const RayHit b = raycastReference(tree, ray, 500.0f);
            if (a.steps > bound || b.steps > bound)
                ++mismatches;
            std::string why = disagreement(tree, ray, 500.0f, a, b);
            const bool tieDiffers = a.hit != b.hit || (a.hit && a.t != b.t);
            if (why.empty() && tieDiffers) {
                ++ties;
                why = checkAcceptedTie(ray, 500.0f, a, b);
            }
            if (!why.empty()) {
                if (mismatches < 3)
                    reportMismatch("half-integer ties", ray, 500.0f, why, a, b);
                ++mismatches;
            }
        }
        std::printf("    [half-integer ties, density %g] 1500 rays, %d tie resolutions accepted (%.3f%%), %d mismatches\n",
                    static_cast<double>(density), ties, 100.0 * ties / 1500.0, mismatches);
        TV_CHECK_EQ(mismatches, 0);
        TV_CHECK(ties * 100 <= 1500); // at most 1% of rays may be tie resolutions
    }
}

TV_TEST(RaycastBoundaryCases) {
    const float inf = std::numeric_limits<float>::infinity();
    {
        VoxelTree tree(3);
        tree.set(ivec3{0, 0, 5}, VoxelAttr{1, 0});
        // Enters through the x=0, y=0 edge of the tree box: the tie is broken x before y.
        expectHit(tree, Ray{vec3{-2.0f, -2.0f, 5.5f}, vec3{1.0f, 1.0f, 0.0f}}, inf, ivec3{0, 0, 5}, 2.0f,
                  ivec3{-1, 0, 0});
        // tMax exactly equal to the hit distance is a hit; anything smaller is a miss.
        expectHit(tree, Ray{vec3{-5.0f, 0.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, 5.0f, ivec3{0, 0, 5}, 5.0f,
                  ivec3{-1, 0, 0});
        expectMiss(tree, Ray{vec3{-5.0f, 0.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, 4.9f);

        tree.set(ivec3{10, 0, 5}, VoxelAttr{1, 0});
        tree.erase(ivec3{0, 0, 5});
        expectHit(tree, Ray{vec3{-5.0f, 0.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, 15.0f, ivec3{10, 0, 5}, 15.0f,
                  ivec3{-1, 0, 0});
        expectMiss(tree, Ray{vec3{-5.0f, 0.5f, 5.5f}, vec3{1.0f, 0.0f, 0.0f}}, 14.9f);
    }
    {
        VoxelTree tree(3);
        tree.set(ivec3{0, 0, 0}, VoxelAttr{1, 0});
        // Origin on the min face of the tree (inside the half-open box), pointing outward: the
        // ray starts inside voxel (0, 0, 0), so the hit is at t = 0 with a zero normal.
        expectHit(tree, Ray{vec3{0.0f, 0.5f, 0.5f}, vec3{-1.0f, 0.0f, 0.0f}}, inf, ivec3{0, 0, 0}, 0.0f,
                  ivec3{0, 0, 0});
        // tMax == 0 inside solid: still a hit at t = 0.
        expectHit(tree, Ray{vec3{0.5f, 0.5f, 0.5f}, vec3{1.0f, 0.0f, 0.0f}}, 0.0f, ivec3{0, 0, 0}, 0.0f,
                  ivec3{0, 0, 0});
    }
    {
        VoxelTree tree(3);
        tree.set(ivec3{10, 0, 30}, VoxelAttr{1, 0});
        tree.set(ivec3{0, 20, 30}, VoxelAttr{1, 0});
        // Parallel to x, lying exactly on the y = 0 plane (inside the half-open box).
        expectHit(tree, Ray{vec3{-5.0f, 0.0f, 30.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf, ivec3{10, 0, 30}, 15.0f,
                  ivec3{-1, 0, 0});
        // Origin exactly on the entry face x = 0, moving in: inside the voxel, zero normal.
        expectHit(tree, Ray{vec3{0.0f, 20.5f, 30.5f}, vec3{1.0f, 0.0f, 0.0f}}, inf, ivec3{0, 20, 30}, 0.0f,
                  ivec3{0, 0, 0});
    }
}

// ---- Level of detail (voxel/lod.hpp, raycast.hpp "Level of detail") ----

namespace {

using tv::voxel::buildLod;
using tv::voxel::LodCell;
using tv::voxel::LodData;
using tv::voxel::LodView;
using tv::voxel::lodQuery;
using tv::voxel::NodeLod;

// Same hit in every field, t compared bitwise.
bool identicalHit(const RayHit& a, const RayHit& b) {
    return a.hit == b.hit && std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t) &&
           a.voxel == b.voxel && a.normal == b.normal && a.attr == b.attr && a.steps == b.steps &&
           a.lodLevel == b.lodLevel && a.lodRecord == b.lodRecord;
}

// Checks one LOD hit against lodQuery: the hit names a solid cell of the simplified scene, its
// attribute and level agree with that cell, and t and the normal describe its entry face.
std::string checkLodHit(const VoxelTree& tree, const LodView& view, const Ray& ray, float tMax,
                        const RayHit& h, float tol) {
    if (h.t < -tol || h.t > tMax + tol)
        return "t outside [0, tMax]";
    const LodCell cell = lodQuery(tree, &view, h.voxel);
    if (!cell.solid)
        return "hit cell is not solid in lodQuery";
    if (!(cell.cellMin == h.voxel) || cell.level != h.lodLevel)
        return "hit (cell min, level) differs from lodQuery";
    if (!(cell.attr == h.attr))
        return "hit attr differs from lodQuery";
    if (cell.record != h.lodRecord)
        return "hit record differs from lodQuery";
    if (h.lodLevel > 0 && h.lodRecord >= view.records.size())
        return "hit record is out of range";
    if (!validNormal(h.normal, ray.direction, h.t, tol))
        return "normal is not a unit axis facing the ray";
    if (!(h.normal == ivec3{0, 0, 0})) {
        const int32_t ax = h.normal.x != 0 ? 0 : (h.normal.y != 0 ? 1 : 2);
        const float size = static_cast<float>(1u << h.lodLevel);
        const float face = static_cast<float>(h.voxel[ax]) + (h.normal[ax] < 0 ? 0.0f : size);
        const float pos = ray.origin[ax] + h.t * ray.direction[ax];
        if (std::fabs(pos - face) > 1e-3f * std::max(1.0f, std::fabs(face)))
            return "hit point is not on the reported entry face";
    }
    return {};
}

// As disagreement(), for LOD hits: the same agreement rules with "voxel" read as (cell, level),
// and each hit checked against lodQuery.
std::string disagreementLod(const VoxelTree& tree, const LodView& view, const Ray& ray, float tMax,
                            const RayHit& a, const RayHit& b) {
    if (!a.hit && !b.hit)
        return {};
    const float tEstimate = std::max(a.hit ? std::fabs(a.t) : 0.0f, b.hit ? std::fabs(b.t) : 0.0f);
    const float tol = 1e-4f * std::max(1.0f, tEstimate);

    if (a.hit != b.hit) {
        const RayHit& hit = a.hit ? a : b;
        if (!atTie(ray, hit.t))
            return "hit flag differs";
    } else if (std::fabs(a.t - b.t) > tol) {
        if (!atTie(ray, std::min(a.t, b.t)))
            return "t differs";
    } else if (!(a.voxel == b.voxel && a.lodLevel == b.lodLevel) && !atTie(ray, std::min(a.t, b.t))) {
        return "cells differ away from an exact tie";
    }
    if (a.hit) {
        const std::string why = checkLodHit(tree, view, ray, tMax, a, tol);
        if (!why.empty())
            return why;
    }
    if (b.hit) {
        const std::string why = checkLodHit(tree, view, ray, tMax, b, tol);
        if (!why.empty())
            return why;
    }
    return {};
}

// Number of hits per lodLevel (index = lodLevel; the largest is 2 * rootLevel - 1 <= 15).
using LevelHistogram = std::array<int, 16>;

// Rays from makeRay(rng, n) with LOD on: raycast() and raycastReference() must agree, occluded()
// must match raycast().hit, and enough hits must sit on LOD cells (lodLevel > 0) for the test to
// mean something. Returns the histogram of lodLevel over the hits.
template <typename MakeRay>
LevelHistogram checkRaysLod(const char* scene, const VoxelTree& tree, const LodView& view,
                            uint32_t seed, int rayCount, MakeRay makeRay) {
    Rng rng(seed);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    int hits = 0;
    int lodHits = 0;
    int tieResolved = 0;
    LevelHistogram levels{};
    for (int i = 0; i < rayCount; ++i) {
        const Ray ray = makeRay(rng, n);
        const float tMax = randomTMax(rng, n);
        const RayHit a = raycast(tree, ray, tMax, &view);
        const RayHit b = raycastReference(tree, ray, tMax, &view);
        if (a.hit) {
            ++hits;
            ++levels[a.lodLevel];
        }
        if (a.hit && a.lodLevel > 0)
            ++lodHits;

        std::string why = disagreementLod(tree, view, ray, tMax, a, b);
        if (why.empty() && occluded(tree, ray, tMax, &view) != a.hit)
            why = "occluded() disagrees with raycast().hit";
        const bool tieDiffers =
            a.hit != b.hit || (a.hit && std::fabs(a.t - b.t) > 1e-4f * std::max(1.0f, std::fabs(a.t)));
        if (why.empty() && tieDiffers)
            ++tieResolved;
        if (!why.empty()) {
            if (mismatches < 5)
                reportMismatch(scene, ray, tMax, why, a, b);
            ++mismatches;
        }
    }
    std::printf("    [%s] LOD: %d rays, %d hits (%d on LOD cells), %d mismatches, %d tie resolutions\n",
                scene, rayCount, hits, lodHits, mismatches, tieResolved);
    TV_CHECK_EQ(mismatches, 0);
    TV_CHECK(tieResolved * 100 <= rayCount);
    TV_CHECK(hits > 0);
    TV_CHECK(lodHits > 0);
    return levels;
}

// Random rays (randomRay) with LOD on; see checkRaysLod.
LevelHistogram checkSceneLod(const char* scene, const VoxelTree& tree, const LodView& view,
                             uint32_t seed, int rayCount) {
    return checkRaysLod(scene, tree, view, seed, rayCount,
                        [](Rng& rng, float n) { return randomRay(rng, n); });
}

// A ray from a random point 300 to 1500 voxels from one of `targets`, aimed at it with a small
// random miss. Used where random rays rarely reach the solid parts of a large, sparse tree.
Ray aimedRay(Rng& rng, const std::vector<vec3>& targets) {
    const vec3 target = targets[static_cast<size_t>(rng.range(0, static_cast<int32_t>(targets.size()) - 1))];
    const vec3 origin = target + randomUnit(rng) * rng.uniform(300.0f, 1500.0f);
    const vec3 aim = target + randomUnit(rng) * rng.uniform(0.0f, 100.0f);
    return Ray{origin, aim - origin};
}

} // namespace

TV_TEST(RaycastLodDisabledIsIdentical) {
    VoxelTree tree(4); // 256^3
    Rng sceneRng(0x10D0);
    populateSparse(tree, sceneRng);
    const LodData lodData = buildLod(tree);
    const vec3 camera{100.0f, 20.0f, 50.0f};
    const LodView zeroScale{lodData.nodes, camera, 0.0f, 0, lodData.records};
    const LodView noNodes{std::span<const NodeLod>{}, camera, 1.0f, 0, {}};

    Rng rng(0x10D1);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    for (int i = 0; i < 1000; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        const RayHit base = raycast(tree, ray, tMax);
        const RayHit baseRef = raycastReference(tree, ray, tMax);
        const bool baseOcc = occluded(tree, ray, tMax);
        for (const LodView* view : {static_cast<const LodView*>(nullptr), &zeroScale, &noNodes}) {
            if (!identicalHit(raycast(tree, ray, tMax, view), base))
                ++mismatches;
            if (!identicalHit(raycastReference(tree, ray, tMax, view), baseRef))
                ++mismatches;
            if (occluded(tree, ray, tMax, view) != baseOcc)
                ++mismatches;
        }
    }
    TV_CHECK_EQ(mismatches, 0);
}

TV_TEST(RaycastLodAgreesWithReferenceBlobs) {
    VoxelTree tree(3); // 64^3
    tv::world::generateBlobs(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 24.0f, 0.2f, 21);
    const LodData lodData = buildLod(tree);
    const LodView near{lodData.nodes, vec3{32.0f, 32.0f, -60.0f}, 0.1f, 0, lodData.records};
    checkSceneLod("blobs 64^3, camera near", tree, near, 0x1B01, 600);
    const LodView far{lodData.nodes, vec3{32.0f, 32.0f, -200.0f}, 0.1f, 0, lodData.records};
    checkSceneLod("blobs 64^3, camera far", tree, far, 0x1B02, 600);
}

TV_TEST(RaycastLodAgreesWithReferenceSparse) {
    VoxelTree tree(4); // 256^3
    Rng sceneRng(0x10A0);
    populateSparse(tree, sceneRng);
    // Large solid objects, so that enough rays hit (LOD cells are big only where it matters).
    tree.fillSphere(vec3{128.0f, 128.0f, 128.0f}, 60.0f, VoxelAttr{4, 0});
    tree.fillBox(ivec3{20, 150, 30}, ivec3{90, 200, 70}, VoxelAttr{6, 0});
    const LodData lodData = buildLod(tree);
    const LodView outside{lodData.nodes, vec3{128.0f, 128.0f, 400.0f}, 0.1f, 0, lodData.records};
    checkSceneLod("sparse 256^3, camera outside", tree, outside, 0x1A01, 1200);
    const LodView inside{lodData.nodes, vec3{100.0f, 100.0f, 100.0f}, 0.05f, 0, lodData.records};
    checkSceneLod("sparse 256^3, camera inside", tree, inside, 0x1A02, 1200);
}

TV_TEST(RaycastLodOccludedMatchesHit) {
    VoxelTree tree(3);
    tv::world::generateBlobs(tree, ivec3{0, 0, 0}, ivec3{64, 64, 64}, 24.0f, 0.2f, 22);
    const LodData lodData = buildLod(tree);
    const LodView view{lodData.nodes, vec3{32.0f, 32.0f, -120.0f}, 0.1f, 0, lodData.records};
    Rng rng(0x0CC2);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    int lodOccluded = 0;
    for (int i = 0; i < 500; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        const RayHit h = raycast(tree, ray, tMax, &view);
        if (occluded(tree, ray, tMax, &view) != h.hit)
            ++mismatches;
        if (h.hit && h.lodLevel > 0)
            ++lodOccluded;
    }
    TV_CHECK_EQ(mismatches, 0);
    TV_CHECK(lodOccluded > 0);
}

TV_TEST(RaycastLodMixedLevels) {
    VoxelTree tree(4); // 256^3
    Rng sceneRng(0x7A11);
    populateSparse(tree, sceneRng);
    tree.fillSphere(vec3{128.0f, 128.0f, 128.0f}, 60.0f, VoxelAttr{4, 0});
    tree.fillBox(ivec3{20, 150, 30}, ivec3{90, 200, 70}, VoxelAttr{6, 0});
    const LodData lodData = buildLod(tree);
    // Camera beside one part of the scene: near hits are voxels (lodLevel 0), far hits are cells
    // of several sizes, odd (groups) and even (node cells) alike.
    const LodView view{lodData.nodes, vec3{100.0f, 100.0f, 100.0f}, 0.05f, 0, lodData.records};
    const LevelHistogram levels =
        checkSceneLod("sparse 256^3, camera beside one part", tree, view, 0x7A12, 1500);

    int distinct = 0;
    for (const int count : levels)
        distinct += count > 0 ? 1 : 0;
    bool evenCell = false; // lodLevel = 2k, k >= 1: a node cell
    bool oddCell = false;  // lodLevel = 2k - 1: a group
    for (int l = 1; l < 16; ++l) {
        if (levels[l] > 0)
            ((l & 1) == 0 ? evenCell : oddCell) = true;
    }
    TV_CHECK(levels[0] > 0);
    TV_CHECK(distinct >= 3);
    TV_CHECK(evenCell);
    TV_CHECK(oddCell);
}

TV_TEST(RaycastLodRootLevel1) {
    VoxelTree tree(1); // 4^3: the root is a level-1 node, its groups are 2^3 voxels
    tree.fillBox(ivec3{0, 0, 0}, ivec3{2, 4, 4}, VoxelAttr{3, 0});
    tree.set(ivec3{3, 3, 3}, VoxelAttr{5, 0});
    const LodData lodData = buildLod(tree);
    // Large scale and a camera 30 voxels away: every root group (size 2) is a leaf.
    const LodView view{lodData.nodes, vec3{-30.0f, 2.0f, 2.0f}, 1.0f, 0, lodData.records};
    const LevelHistogram levels = checkSceneLod("root level 1, groups are leaves", tree, view, 0x0A01, 800);
    TV_CHECK(levels[1] > 0); // lodLevel 2 * 1 - 1: the root's groups
}

TV_TEST(RaycastLodRootLevel8Sparse) {
    VoxelTree tree(8); // 65536^3
    // Three 128^3 boxes far apart in the tree, but close to each other near the camera.
    const ivec3 corners[3] = {ivec3{29950, 29950, 29950}, ivec3{30200, 30050, 29800},
                              ivec3{29800, 30250, 30300}};
    std::vector<vec3> targets;
    for (const ivec3& c : corners) {
        tree.fillBox(c, c + ivec3{128, 128, 128}, VoxelAttr{3, 0});
        targets.push_back(vec3{static_cast<float>(c.x) + 64.0f, static_cast<float>(c.y) + 64.0f,
                               static_cast<float>(c.z) + 64.0f});
    }
    const LodData lodData = buildLod(tree);
    // The camera about 1500 voxels from the boxes: at scale 0.1 cells up to ~150 voxels are
    // leaves there, so the boxes show as LOD cells (a box much smaller than the cells at its
    // distance is correctly simplified away). Rays are aimed at the boxes.
    const LodView view{lodData.nodes, vec3{30000.0f, 30000.0f, 28500.0f}, 0.1f, 0, lodData.records};
    const LevelHistogram levels = checkRaysLod(
        "sparse 65536^3, three boxes", tree, view, 0x8A01, 300,
        [&targets](Rng& rng, float) { return aimedRay(rng, targets); });
    TV_CHECK(levels[0] == 0); // the hits are all LOD cells (no voxel is near the camera)
}

TV_TEST(RaycastLodEmptyTree) {
    VoxelTree tree(3); // 64^3, no voxels
    const LodData lodData = buildLod(tree);
    // A scale so small that no cell is a leaf: the traversal must equal the plain one exactly.
    const LodView noLeaves{lodData.nodes, vec3{10.0f, 10.0f, -50.0f}, 1e-9f, 0, lodData.records};
    // A large scale and a far camera: every cell that can be a leaf is one, and still nothing hits.
    const LodView big{lodData.nodes, vec3{32.0f, 32.0f, -200.0f}, 1.0f, 0, lodData.records};
    Rng rng(0xE0D1);
    const float n = static_cast<float>(tree.extent());
    int mismatches = 0;
    int bigHits = 0;
    for (int i = 0; i < 500; ++i) {
        const Ray ray = randomRay(rng, n);
        const float tMax = randomTMax(rng, n);
        const RayHit base = raycast(tree, ray, tMax);
        const RayHit baseRef = raycastReference(tree, ray, tMax);
        if (!identicalHit(raycast(tree, ray, tMax, &noLeaves), base))
            ++mismatches;
        if (!identicalHit(raycastReference(tree, ray, tMax, &noLeaves), baseRef))
            ++mismatches;
        if (raycast(tree, ray, tMax, &big).hit || raycastReference(tree, ray, tMax, &big).hit)
            ++bigHits;
        if (occluded(tree, ray, tMax, &big))
            ++bigHits;
    }
    TV_CHECK_EQ(mismatches, 0);
    TV_CHECK_EQ(bigHits, 0);
}

// ---- Detail floor (M13c, LodView::minCell) ----------------------------------------------------

// raycast() with a detail floor agrees with raycastReference() and lodQuery(), and nothing finer
// than minCell voxels is hit: a hit cell of lodLevel e has 2^e voxels per side, so 2^e < minCell
// must never occur. The scene is dense (60% of the voxels), so that the coarse cells the floor
// makes leaves are solid and the rays hit them.
TV_TEST(RaycastDetailFloorAgreesWithReference) {
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(0xF10A);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    for (int32_t z = 0; z < 64; ++z)
        for (int32_t y = 0; y < 64; ++y)
            for (int32_t x = 0; x < 64; ++x)
                if (unit(gen) < 0.6f)
                    tree.set(ivec3{x, y, z}, VoxelAttr{static_cast<uint16_t>(1 + (x + y + z) % 5), 0});
    const LodData lodData = buildLod(tree);
    struct Case {
        int32_t minCell;
        float scale;
        vec3 camera;
        uint32_t seed;
    };
    const Case cases[] = {
        {2, 0.0f, vec3{32.0f, 32.0f, -200.0f}, 0x1F02},
        {8, 0.0f, vec3{32.0f, 32.0f, -200.0f}, 0x1F08},
        {32, 0.0f, vec3{32.0f, 32.0f, -200.0f}, 0x1F20},
        {8, 0.1f, vec3{32.0f, 32.0f, -60.0f}, 0x1F81}, // floor and distance
        {32, 0.1f, vec3{32.0f, 32.0f, -60.0f}, 0x1F82},
    };
    for (const Case& c : cases) {
        const LodView view{lodData.nodes, c.camera, c.scale, c.minCell, lodData.records};
        const LevelHistogram levels =
            checkSceneLod("dense 64^3, detail floor", tree, view, c.seed, 600);
        int finer = 0;
        for (int32_t e = 0; (1 << e) < c.minCell; ++e)
            finer += levels[static_cast<size_t>(e)];
        TV_CHECK_EQ(finer, 0);
    }
}

// A large solid object and a sparse scatter in a 256^3 tree, with floors 8 and 32: the same
// agreement and the same "nothing finer than the floor" rule.
TV_TEST(RaycastDetailFloorSparse) {
    VoxelTree tree(4); // 256^3
    Rng sceneRng(0x10A0);
    populateSparse(tree, sceneRng);
    tree.fillBox(ivec3{40, 40, 40}, ivec3{200, 200, 200}, VoxelAttr{4, 0});
    const LodData lodData = buildLod(tree);
    const LodView coarse{lodData.nodes, vec3{128.0f, 128.0f, 400.0f}, 0.0f, 32, lodData.records};
    const LevelHistogram levels = checkSceneLod("sparse 256^3, detail floor 32", tree, coarse, 0x1A32, 1200);
    for (size_t e = 0; e < 5; ++e)
        TV_CHECK_EQ(levels[e], 0);
    const LodView fine{lodData.nodes, vec3{100.0f, 100.0f, 100.0f}, 0.05f, 8, lodData.records};
    const LevelHistogram fineLevels = checkSceneLod("sparse 256^3, detail floor 8", tree, fine, 0x1A08, 1200);
    for (size_t e = 0; e < 3; ++e)
        TV_CHECK_EQ(fineLevels[e], 0);
}
