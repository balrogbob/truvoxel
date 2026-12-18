// CPU reference comparison of a GPU visibility buffer. The acceptance rules (Exact, Grazing)
// are documented in traversal_check.hpp; this file implements them literally. Geometry is
// done in double precision.
#include "render/traversal_check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

#include "core/log.hpp"
#include "render/camera.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"

namespace tv {

namespace {

constexpr double kRelativeTol = 1e-4;   // tol(t) = kRelativeTol * max(1, t)
constexpr double kParallel = 1e-30;     // |d| below this is treated as 0, as in raycast()
constexpr double kEpsBase = 0.02;       // eps = kEpsBase + 2^-20 * max |coordinate|
constexpr double kEpsPerCoord = 1.0 / 1048576.0;
constexpr double kInfinity = std::numeric_limits<double>::infinity();

using Vec3d = std::array<double, 3>;

double tolerance(double t) { return kRelativeTol * std::max(1.0, t); }

// Absolute boundary distance (voxels) for a pixel: float precision at the coordinates involved.
double boundaryEps(const voxel::Ray& ray, const ivec3* voxelA, const ivec3* voxelB) {
    double magnitude = 0.0;
    for (int a = 0; a < 3; ++a)
        magnitude = std::max(magnitude, std::fabs(static_cast<double>(ray.origin[a])));
    for (const ivec3* v : {voxelA, voxelB}) {
        if (v == nullptr)
            continue;
        for (int a = 0; a < 3; ++a)
            magnitude = std::max(magnitude, std::fabs(static_cast<double>((*v)[a])));
    }
    return kEpsBase + magnitude * kEpsPerCoord;
}

Vec3d rayOrigin(const voxel::Ray& ray) {
    return {static_cast<double>(ray.origin.x), static_cast<double>(ray.origin.y),
            static_cast<double>(ray.origin.z)};
}

Vec3d rayDirection(const voxel::Ray& ray) {
    return {static_cast<double>(ray.direction.x), static_cast<double>(ray.direction.y),
            static_cast<double>(ray.direction.z)};
}

double directionLength(const voxel::Ray& ray) {
    const Vec3d d = rayDirection(ray);
    return std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
}

// Box of the cell at v of size `size` (voxels; 1 for a voxel) grown by `grow` on every side:
// [v - grow, v + size + grow].
void voxelBox(ivec3 v, int32_t size, double grow, Vec3d& lo, Vec3d& hi) {
    const double s = static_cast<double>(size);
    lo = {static_cast<double>(v.x) - grow, static_cast<double>(v.y) - grow,
          static_cast<double>(v.z) - grow};
    hi = {static_cast<double>(v.x) + s + grow, static_cast<double>(v.y) + s + grow,
          static_cast<double>(v.z) + s + grow};
}

// Double-precision slab test of the ray origin + t * direction (t >= 0) against the closed box
// [lo, hi]. On a hit, tEntry is the entry parameter (clamped to >= 0, i.e. 0 when the origin is
// inside the box).
bool slabEntry(const voxel::Ray& ray, const Vec3d& lo, const Vec3d& hi, double& tEntry) {
    const Vec3d o = rayOrigin(ray);
    const Vec3d d = rayDirection(ray);
    double tNear = 0.0;
    double tFar = kInfinity;
    for (size_t a = 0; a < 3; ++a) {
        if (lo[a] > hi[a])
            return false;
        if (std::fabs(d[a]) < kParallel) {
            if (o[a] < lo[a] || o[a] > hi[a])
                return false;
            continue;
        }
        double t1 = (lo[a] - o[a]) / d[a];
        double t2 = (hi[a] - o[a]) / d[a];
        if (t1 > t2)
            std::swap(t1, t2);
        tNear = std::max(tNear, t1);
        tFar = std::min(tFar, t2);
        if (tNear > tFar)
            return false;
    }
    tEntry = tNear;
    return true;
}

// Does the point origin + t * direction lie within eps of two face planes of voxel v (i.e. near
// an edge of the voxel), and within the voxel grown by eps?
bool nearEdgeAt(const voxel::Ray& ray, ivec3 v, int32_t size, double t, double eps) {
    const Vec3d o = rayOrigin(ray);
    const Vec3d d = rayDirection(ray);
    Vec3d lo{};
    Vec3d hi{};
    voxelBox(v, size, eps, lo, hi);
    int nearPlanes = 0;
    for (size_t a = 0; a < 3; ++a) {
        const double p = o[a] + t * d[a];
        if (!(p >= lo[a] && p <= hi[a]))
            return false;
        const double plane0 = static_cast<double>(v[static_cast<int>(a)]);
        const double plane1 = plane0 + static_cast<double>(size);
        if (std::fabs(p - plane0) <= eps || std::fabs(p - plane1) <= eps)
            ++nearPlanes;
    }
    return nearPlanes >= 2;
}

// The surface id of a GPU hit (gpu_types.hpp: the LodRecord index at lodLevel > 0, else the
// packed attribute) and of a CPU hit (pt_common.hpp surfaceId).
uint32_t gpuSurface(const DecodedVisibility& gpu) {
    return gpu.lodLevel > 0 ? gpu.lodRecord
                            : voxel::packAttr(voxel::VoxelAttr{gpu.material, gpu.storedNormal});
}

uint32_t cpuSurface(const voxel::RayHit& cpu) {
    return cpu.lodLevel > 0 ? cpu.lodRecord : voxel::packAttr(cpu.attr);
}

// The tree's solid cell at p (lodQuery: the plain voxel when the view is disabled) has min
// corner p, exponent `level` and surface id `surface` (the record index at level > 0, the
// packed attribute at level 0).
bool cellMatches(const voxel::VoxelTree& tree, const voxel::LodView* view, ivec3 p,
                 uint32_t level, uint32_t surface) {
    if (!tree.contains(p))
        return false;
    const voxel::LodCell cell = voxel::lodQuery(tree, view, p);
    if (!cell.solid || cell.cellMin != p || cell.level != level)
        return false;
    return level > 0 ? cell.record == surface : voxel::packAttr(cell.attr) == surface;
}

std::string describePixel(uint32_t x, uint32_t y, const voxel::Ray& ray,
                          const DecodedVisibility& gpu, const voxel::RayHit& cpu,
                          const char* reason) {
    char buf[1024];
    std::snprintf(
        buf, sizeof buf,
        "pixel (%u,%u): %s; ray origin (%.7g,%.7g,%.7g) dir (%.7g,%.7g,%.7g); "
        "GPU hit=%d voxel (%d,%d,%d) level %u normal (%d,%d,%d) t=%.7g surface=%u; "
        "CPU hit=%d voxel (%d,%d,%d) level %u normal (%d,%d,%d) t=%.7g surface=%u",
        x, y, reason, ray.origin.x, ray.origin.y, ray.origin.z, ray.direction.x, ray.direction.y,
        ray.direction.z, static_cast<int>(gpu.hit), gpu.voxel.x, gpu.voxel.y, gpu.voxel.z,
        gpu.lodLevel, gpu.normal.x, gpu.normal.y, gpu.normal.z, static_cast<double>(gpu.t),
        static_cast<unsigned>(gpuSurface(gpu)), static_cast<int>(cpu.hit), cpu.voxel.x,
        cpu.voxel.y, cpu.voxel.z, cpu.lodLevel, cpu.normal.x, cpu.normal.y, cpu.normal.z,
        static_cast<double>(cpu.t), static_cast<unsigned>(cpuSurface(cpu)));
    return std::string(buf);
}

// Grazing rule (a): same voxel, different face or t. Returns nullptr when accepted.
const char* checkSameVoxel(const voxel::Ray& ray, const DecodedVisibility& gpu,
                           const voxel::RayHit& cpu) {
    const double eps = boundaryEps(ray, &cpu.voxel, nullptr);
    const double dirLength = directionLength(ray);
    const double tCpu = static_cast<double>(cpu.t);
    const double tGpu = static_cast<double>(gpu.t);
    if (!(std::fabs(tGpu - tCpu) * dirLength <= eps))
        return "same voxel, t differs by more than eps (along the ray)";
    if (!nearEdgeAt(ray, cpu.voxel, int32_t(1) << cpu.lodLevel, tCpu, eps))
        return gpu.normal == cpu.normal
                   ? "same voxel and face, t differs and the CPU hit point is not near an edge"
                   : "same voxel, face differs and the CPU hit point is not near an edge";
    return nullptr;
}

// Grazing rule (b): different voxels, or one side missed. Returns nullptr when accepted.
const char* checkDifferentVoxels(const voxel::Ray& ray, const DecodedVisibility& gpu,
                                 const voxel::RayHit& cpu) {
    const bool gpuIsEarlier = gpu.hit && (!cpu.hit || static_cast<double>(gpu.t) <=
                                                          static_cast<double>(cpu.t));
    const ivec3 earlierVoxel = gpuIsEarlier ? gpu.voxel : cpu.voxel;
    const int32_t earlierSize = int32_t(1) << (gpuIsEarlier ? gpu.lodLevel : cpu.lodLevel);
    const ivec3* laterVoxel = nullptr;
    int32_t laterSize = 1;
    double laterT = 0.0;
    if (gpu.hit && cpu.hit) {
        laterVoxel = gpuIsEarlier ? &cpu.voxel : &gpu.voxel;
        laterSize = int32_t(1) << (gpuIsEarlier ? cpu.lodLevel : gpu.lodLevel);
        laterT = gpuIsEarlier ? static_cast<double>(cpu.t) : static_cast<double>(gpu.t);
    }

    const double eps = boundaryEps(ray, &earlierVoxel, laterVoxel);
    const double dirLength = directionLength(ray);

    // The earlier hit E: the CPU ray misses E's box but meets it grown by eps, or meets E's box
    // with its entry point within eps of an edge of E.
    Vec3d exactLo{};
    Vec3d exactHi{};
    Vec3d grownLo{};
    Vec3d grownHi{};
    voxelBox(earlierVoxel, earlierSize, 0.0, exactLo, exactHi);
    voxelBox(earlierVoxel, earlierSize, eps, grownLo, grownHi);
    double tEntryExact = 0.0;
    double tEntryGrown = 0.0;
    const bool meetsExact = slabEntry(ray, exactLo, exactHi, tEntryExact);
    const bool meetsGrown = slabEntry(ray, grownLo, grownHi, tEntryGrown);
    const bool earlierOk = meetsExact ? nearEdgeAt(ray, earlierVoxel, earlierSize, tEntryExact, eps)
                                      : meetsGrown;
    if (!earlierOk)
        return "hits differ and the CPU ray does not pass within eps of the earlier hit";

    // The later hit L, if any: the CPU ray meets L's box grown by eps, and its t is the slab
    // entry into L's exact box (or into the grown box if the exact box is missed), within
    // tol(t_L) + 2 eps / |dir|.
    if (laterVoxel != nullptr) {
        Vec3d lExactLo{};
        Vec3d lExactHi{};
        Vec3d lGrownLo{};
        Vec3d lGrownHi{};
        voxelBox(*laterVoxel, laterSize, 0.0, lExactLo, lExactHi);
        voxelBox(*laterVoxel, laterSize, eps, lGrownLo, lGrownHi);
        double tEntryL = 0.0;
        double tEntryLGrown = 0.0;
        const bool laterExact = slabEntry(ray, lExactLo, lExactHi, tEntryL);
        const bool laterGrown = slabEntry(ray, lGrownLo, lGrownHi, tEntryLGrown);
        if (!laterGrown)
            return "later hit: the CPU ray does not meet its voxel's box grown by eps";
        const double reference = laterExact ? tEntryL : tEntryLGrown;
        const double slack = tolerance(laterT) + 2.0 * eps / dirLength;
        if (!(std::fabs(laterT - reference) <= slack))
            return "later hit: t does not match the CPU ray's entry into its voxel";
    }
    return nullptr;
}

} // namespace

TraversalCheckResult checkTraversal(const voxel::VoxelTree& tree, const FrameUniforms& frame,
                                    const VisibilityTexel* texels, uint32_t stride,
                                    const voxel::LodData* lod) {
    TV_ASSERT(stride >= 1, "stride=%u", stride);
    TV_ASSERT(texels != nullptr);
    TV_ASSERT(frame.width > 0 && frame.height > 0, "render size %ux%u", frame.width, frame.height);

    TraversalCheckResult result;
    std::unordered_set<uint64_t> uniqueVoxels;
    const float infinity = std::numeric_limits<float>::infinity();
    voxel::LodView view;
    view.camera = frame.cameraPosition;
    view.scale = frame.lodScale;
    if (lod != nullptr) {
        view.nodes = lod->nodes;
        view.records = lod->records;
    }

    for (uint32_t y = 0; y < frame.height; y += stride) {
        for (uint32_t x = 0; x < frame.width; x += stride) {
            const DecodedVisibility gpu =
                unpackVisibility(texels[static_cast<size_t>(y) * frame.width + x]);
            const voxel::Ray ray = cameraRay(frame, x, y);
            const voxel::RayHit cpu = voxel::raycast(tree, ray, infinity, &view);

            ++result.checked;
            if (gpu.hit) {
                ++result.gpuHits;
                uniqueVoxels.insert(voxelKey(gpu.voxel));
            }
            if (cpu.hit)
                ++result.cpuHits;

            // Exact: both miss, or the same voxel and face with t within tol(t) and the GPU's
            // attributes equal to the stored ones.
            bool exact = false;
            if (!gpu.hit && !cpu.hit) {
                exact = true;
            } else if (gpu.hit && cpu.hit && gpu.voxel == cpu.voxel &&
                       gpu.lodLevel == cpu.lodLevel && gpu.normal == cpu.normal &&
                       std::fabs(static_cast<double>(gpu.t) - static_cast<double>(cpu.t)) <=
                           tolerance(static_cast<double>(cpu.t)) &&
                       cellMatches(tree, &view, gpu.voxel, gpu.lodLevel, gpuSurface(gpu))) {
                exact = true;
            }
            if (exact) {
                ++result.exactMatches;
                continue;
            }

            // Grazing: every reported hit must be a solid voxel with the reported material and
            // normal; then one of the two float-rounding rules must explain the difference.
            const char* problem = nullptr;
            if (gpu.hit && !cellMatches(tree, &view, gpu.voxel, gpu.lodLevel, gpuSurface(gpu))) {
                problem = "GPU hit is not a solid voxel with the reported surface";
            } else if (cpu.hit && !cellMatches(tree, &view, cpu.voxel, cpu.lodLevel, cpuSurface(cpu))) {
                problem = "CPU hit is not a solid voxel with its stored surface";
            } else if (gpu.hit && cpu.hit && gpu.voxel == cpu.voxel &&
                       gpu.lodLevel == cpu.lodLevel) {
                problem = checkSameVoxel(ray, gpu, cpu);
            } else {
                problem = checkDifferentVoxels(ray, gpu, cpu);
            }

            if (problem == nullptr) {
                ++result.grazing;
                continue;
            }
            ++result.mismatches;
            if (result.firstMismatch.empty())
                result.firstMismatch = describePixel(x, y, ray, gpu, cpu, problem);
        }
    }

    result.cpuUniqueVoxels = uniqueVoxels.size();
    return result;
}

} // namespace tv
