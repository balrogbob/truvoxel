// Standalone benchmark for the CPU voxel tree: terrain build, compaction, and camera-style ray
// casting with the hierarchical raycast() and the stepping raycastReference().
//
// Usage: voxel_bench [--root-level N] [--size N] [--rays N] [--seed N] [--camera]
//   --root-level N  tree rootLevel, 5..8 (extent 4^N). Default 5 (1024^3).
//   --size N        terrain is N x 256 x N voxels, N a multiple of 4 in [4, extent]. Default
//                   min(1024, extent).
//   --rays N        random camera rays in the default mode. Default 1000000.
//   --seed N        seed of the random ray generator (decimal or 0x hex). Default 0xCA3E12A.
//   --camera        pinhole camera mode: a 2560x1440 grid of coherent rays from a viewpoint above
//                   the terrain, looking at it about 30 degrees down. Ignores --rays and --seed.
// The final line is machine-readable: RESULT build_s=... voxels=... bytes=... mrays=... avg_steps=...
// unique_voxels=...
// Exit status: 0 if every hit agrees with raycastReference() outside exact edge/corner ties, 1 if
// not, 2 for bad usage. Timings are only meaningful in an optimized build (-O2 -DNDEBUG).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using tv::ivec3;
using tv::vec3;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::VoxelTree;

constexpr int32_t kTerrainHeight = 256;      // Y extent of the benchmark terrain
constexpr int32_t kMaxRegionSize = 1024;     // default terrain footprint
constexpr int kDefaultRayCount = 1000000;
constexpr int kMaxRayCount = 10000000;
constexpr int kReferenceRayCount = 10000;    // rays also run through raycastReference()
constexpr float kTMax = 2000.0f;
constexpr uint64_t kDefaultSeed = 0xCA3E12Au;
constexpr int kCameraWidth = 2560;
constexpr int kCameraHeight = 1440;

double secondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// splitmix64: a fixed, portable generator, so ray sets and checksums do not depend on the
// standard library's distributions.
class SplitMix64 {
public:
    explicit SplitMix64(uint64_t seed) : m_state(seed) {}

    uint64_t next() {
        uint64_t z = (m_state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    // Uniform in [0, 1): 24 random bits, exact in float.
    float unit() { return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f); }
    float signedUnit() { return 2.0f * unit() - 1.0f; }

private:
    uint64_t m_state;
};

// Rays from above the terrain (camera height 150..250 voxels), half looking down and half
// looking sideways, directions not normalized.
std::vector<Ray> makeCameraRays(int count, int32_t size, uint64_t seed) {
    SplitMix64 gen(seed);
    const float extent = static_cast<float>(size);

    std::vector<Ray> rays;
    rays.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        const float ox = gen.unit() * extent;
        const float oy = 150.0f + 100.0f * gen.unit();
        const float oz = gen.unit() * extent;
        const vec3 origin{ox, oy, oz};
        vec3 dir;
        if (gen.unit() < 0.5f) {
            // Looking down, with a tilt of up to 0.4 per horizontal axis.
            const float dx = 0.4f * gen.signedUnit();
            const float dz = 0.4f * gen.signedUnit();
            dir = vec3{dx, -1.0f, dz};
        } else {
            // Sideways, dipping slightly or looking a little up.
            const float dx = gen.signedUnit();
            const float dy = -0.3f * gen.unit() + 0.05f * gen.signedUnit();
            const float dz = gen.signedUnit();
            dir = vec3{dx, dy, dz};
        }
        rays.push_back(Ray{origin, dir});
    }
    return rays;
}

// Pinhole camera: eye 200 voxels up, 180 voxels in front of the region centre, looking about 30
// degrees down with a 50 degree vertical field of view. Rays are generated row by row.
std::vector<Ray> makeCameraGridRays(int32_t size) {
    const float pi = 3.14159265358979f;
    const float s = static_cast<float>(size);
    const vec3 eye{0.5f * s, 200.0f, 0.5f * s - 180.0f};
    const float pitch = 30.0f * pi / 180.0f;
    const vec3 forward{0.0f, -std::sin(pitch), std::cos(pitch)};
    const vec3 right{1.0f, 0.0f, 0.0f};
    const vec3 up{0.0f, std::cos(pitch), std::sin(pitch)};
    const float tanHalfV = std::tan(25.0f * pi / 180.0f);
    const float tanHalfH = tanHalfV * static_cast<float>(kCameraWidth) / static_cast<float>(kCameraHeight);

    std::vector<Ray> rays;
    rays.reserve(static_cast<size_t>(kCameraWidth) * static_cast<size_t>(kCameraHeight));
    for (int py = 0; py < kCameraHeight; ++py) {
        const float ny = (1.0f - 2.0f * (static_cast<float>(py) + 0.5f) / static_cast<float>(kCameraHeight)) * tanHalfV;
        for (int px = 0; px < kCameraWidth; ++px) {
            const float nx = (2.0f * (static_cast<float>(px) + 0.5f) / static_cast<float>(kCameraWidth) - 1.0f) * tanHalfH;
            const vec3 dir = forward + right * nx + up * ny;
            rays.push_back(Ray{eye, dir});
        }
    }
    return rays;
}

// Voxel coordinates packed into one key (each axis in 21 bits; the tree extent is at most 65536).
uint64_t packVoxel(ivec3 v) {
    const uint64_t mask = (uint64_t{1} << 21) - 1;
    return ((static_cast<uint64_t>(v.x) & mask) << 42) | ((static_cast<uint64_t>(v.y) & mask) << 21) |
           (static_cast<uint64_t>(v.z) & mask);
}

// True if the ray meets two voxel-grid planes at once at parameter t (an exact edge or corner
// crossing). Only there may raycast() and raycastReference() resolve the ray differently
// (raycast.hpp, ties). "Exact" means up to a few ulps of the magnitudes involved.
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

enum class Verdict { Agree, TieResolved, Mismatch };

// Compares the hierarchical and reference results for one ray under the rules in raycast.hpp.
Verdict compare(const Ray& ray, const RayHit& a, const RayHit& b) {
    if (!a.hit && !b.hit)
        return Verdict::Agree;
    if (a.hit != b.hit)
        return atTie(ray, a.hit ? a.t : b.t) ? Verdict::TieResolved : Verdict::Mismatch;
    const float tol = 1e-4f * std::max(1.0f, std::fabs(b.t));
    const bool tDiffers = std::fabs(a.t - b.t) > tol;
    if (!tDiffers && a.voxel == b.voxel)
        return Verdict::Agree;
    return atTie(ray, std::min(a.t, b.t)) ? Verdict::TieResolved : Verdict::Mismatch;
}

struct Options {
    uint32_t rootLevel = 5;
    int32_t size = 0; // 0: default min(kMaxRegionSize, extent)
    int rayCount = kDefaultRayCount;
    uint64_t seed = kDefaultSeed;
    bool camera = false;
};

void printUsage() {
    std::fprintf(stderr,
                 "usage: voxel_bench [--root-level N] [--size N] [--rays N] [--seed N] [--camera]\n");
}

bool parseLong(const char* text, long long* out) {
    char* end = nullptr;
    *out = std::strtoll(text, &end, 10);
    return end != text && *end == '\0';
}

bool parseArgs(int argc, char** argv, Options* opt) {
    for (int i = 1; i < argc; ++i) {
        const bool hasValue = i + 1 < argc;
        if (std::strcmp(argv[i], "--camera") == 0) {
            opt->camera = true;
        } else if (std::strcmp(argv[i], "--root-level") == 0 && hasValue) {
            long long v = 0;
            if (!parseLong(argv[++i], &v))
                return false;
            opt->rootLevel = static_cast<uint32_t>(v);
            if (v < 5 || v > 8) {
                std::fprintf(stderr, "voxel_bench: --root-level must be in [5, 8]\n");
                return false;
            }
        } else if (std::strcmp(argv[i], "--size") == 0 && hasValue) {
            long long v = 0;
            if (!parseLong(argv[++i], &v))
                return false;
            opt->size = static_cast<int32_t>(v);
        } else if (std::strcmp(argv[i], "--rays") == 0 && hasValue) {
            long long v = 0;
            if (!parseLong(argv[++i], &v))
                return false;
            if (v < 1 || v > kMaxRayCount) {
                std::fprintf(stderr, "voxel_bench: --rays must be in [1, %d]\n", kMaxRayCount);
                return false;
            }
            opt->rayCount = static_cast<int>(v);
        } else if (std::strcmp(argv[i], "--seed") == 0 && hasValue) {
            char* end = nullptr;
            opt->seed = std::strtoull(argv[++i], &end, 0);
            if (end == argv[i] || *end != '\0')
                return false;
        } else {
            printUsage();
            return false;
        }
    }
    const int32_t extent = tv::voxel::levelSize(opt->rootLevel);
    if (opt->size == 0)
        opt->size = std::min(kMaxRegionSize, extent);
    if (opt->size < 4 || opt->size > extent || opt->size % 4 != 0) {
        std::fprintf(stderr, "voxel_bench: --size must be a multiple of 4 in [4, %d]\n", extent);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    if (!parseArgs(argc, argv, &opt))
        return 2;
#ifndef NDEBUG
    std::printf("WARNING: unoptimized build (NDEBUG not defined); timings are meaningless\n");
#endif

    // Build the terrain.
    VoxelTree tree(opt.rootLevel);
    const int32_t size = opt.size;
    tv::world::TerrainDesc desc;
    desc.minCorner = ivec3{0, 0, 0};
    desc.maxExclusive = ivec3{size, kTerrainHeight, size};
    desc.baseHeight = 96.0f;
    desc.amplitude = 64.0f;
    desc.wavelength = 256.0f;
    desc.octaves = 5;
    desc.seed = 1;
    desc.shell = 4;
    desc.storeNormals = true;

    auto start = Clock::now();
    tv::world::generateTerrain(tree, desc);
    const double buildSec = secondsSince(start);

    tv::voxel::TreeStats s = tree.stats();
    const double bytesPerVoxel =
        s.voxelCount != 0 ? static_cast<double>(s.bytes) / static_cast<double>(s.voxelCount) : 0.0;
    std::printf("terrain %d x %d x %d, rootLevel %u (extent %d)\n", size, kTerrainHeight, size,
                opt.rootLevel, tree.extent());
    std::printf("build:     %.3f s\n", buildSec);
    std::printf("before compact: voxels %llu, nodes %llu (slots %llu), attr slots %llu, bytes %llu\n",
                static_cast<unsigned long long>(s.voxelCount),
                static_cast<unsigned long long>(s.nodeCount),
                static_cast<unsigned long long>(s.nodeSlots),
                static_cast<unsigned long long>(s.attrSlots),
                static_cast<unsigned long long>(s.bytes));

    // Compaction.
    start = Clock::now();
    tree.compact();
    const double compactSec = secondsSince(start);
    s = tree.stats();
    const double compactBytesPerVoxel =
        s.voxelCount != 0 ? static_cast<double>(s.bytes) / static_cast<double>(s.voxelCount) : 0.0;
    std::printf("compact:   %.3f s\n", compactSec);
    std::printf("voxels %llu, leaves %llu, nodes %llu, bytes %llu (%.2f MiB), bytes/voxel %.3f "
                "(before compact %.3f)\n",
                static_cast<unsigned long long>(s.voxelCount),
                static_cast<unsigned long long>(s.leafCount),
                static_cast<unsigned long long>(s.nodeCount),
                static_cast<unsigned long long>(s.bytes),
                static_cast<double>(s.bytes) / (1024.0 * 1024.0), compactBytesPerVoxel,
                bytesPerVoxel);

    // Hierarchical raycast over the rays (timed). Hit voxels are collected for the unique count.
    const std::vector<Ray> rays = opt.camera ? makeCameraGridRays(size)
                                             : makeCameraRays(opt.rayCount, size, opt.seed);
    const uint64_t rayTotal = static_cast<uint64_t>(rays.size());
    uint64_t hits = 0;
    uint64_t steps = 0;
    uint64_t checksum = 0;
    std::vector<uint64_t> hitKeys;
    hitKeys.reserve(rays.size());
    start = Clock::now();
    for (const Ray& ray : rays) {
        const RayHit hit = tv::voxel::raycast(tree, ray, kTMax);
        steps += hit.steps;
        if (hit.hit) {
            ++hits;
            checksum += static_cast<uint64_t>(hit.voxel.x + hit.voxel.y + hit.voxel.z);
            hitKeys.push_back(packVoxel(hit.voxel));
        }
    }
    const double raySec = secondsSince(start);
    const std::unordered_set<uint64_t> uniqueVoxels(hitKeys.begin(), hitKeys.end());
    const double mrays = static_cast<double>(rayTotal) / raySec / 1e6;
    const double avgSteps = static_cast<double>(steps) / static_cast<double>(rayTotal);
    std::printf("raycast:   %llu rays in %.3f s = %.2f Mrays/s, avg steps %.1f, hit %.1f%%, "
                "unique hit voxels %zu, checksum %llu\n",
                static_cast<unsigned long long>(rayTotal), raySec, mrays, avgSteps,
                100.0 * static_cast<double>(hits) / static_cast<double>(rayTotal), uniqueVoxels.size(),
                static_cast<unsigned long long>(checksum));

    // Reference stepping on an evenly spaced subset, timed; agreement is checked outside the timed
    // loop.
    const size_t refCount = std::min(static_cast<size_t>(kReferenceRayCount), rays.size());
    const size_t stride = rays.size() / refCount;
    start = Clock::now();
    uint64_t referenceSteps = 0;
    for (size_t i = 0; i < refCount; ++i)
        referenceSteps += tv::voxel::raycastReference(tree, rays[i * stride], kTMax).steps;
    const double referenceSec = secondsSince(start);

    int mismatches = 0;
    int tieResolved = 0;
    for (size_t i = 0; i < refCount; ++i) {
        const Ray& ray = rays[i * stride];
        const RayHit a = tv::voxel::raycast(tree, ray, kTMax);
        const RayHit b = tv::voxel::raycastReference(tree, ray, kTMax);
        switch (compare(ray, a, b)) {
        case Verdict::Agree:
            break;
        case Verdict::TieResolved:
            ++tieResolved;
            break;
        case Verdict::Mismatch:
            ++mismatches;
            break;
        }
    }
    std::printf("reference: %zu rays in %.3f s = %.3f Mrays/s, avg steps %.1f\n", refCount, referenceSec,
                static_cast<double>(refCount) / referenceSec / 1e6,
                static_cast<double>(referenceSteps) / static_cast<double>(refCount));
    std::printf("agreement over %zu rays: exact-tie resolutions %d, mismatches %d\n", refCount, tieResolved,
                mismatches);

    std::printf("RESULT build_s=%.3f voxels=%llu bytes=%llu mrays=%.3f avg_steps=%.2f unique_voxels=%zu\n",
                buildSec, static_cast<unsigned long long>(s.voxelCount),
                static_cast<unsigned long long>(s.bytes), mrays, avgSteps, uniqueVoxels.size());
    return mismatches == 0 ? 0 : 1;
}
