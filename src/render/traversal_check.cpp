// CPU reference comparison of a GPU visibility buffer. The acceptance rules (Exact, Grazing)
// are documented in traversal_check.hpp; this file implements them literally. Geometry is
// done in double precision.
#include "render/traversal_check.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>

#include "core/log.hpp"
#include "render/camera.hpp"
#include "voxel/lod.hpp"
#include "voxel/object.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree_view.hpp"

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
// packed attribute at level 0). Object shapes are checked with a null view (no LOD).
bool cellMatches(voxel::TreeView tree, const voxel::LodView* view, ivec3 p,
                 uint32_t level, uint32_t surface) {
    if (!tree.contains(p))
        return false;
    const voxel::LodCell cell = voxel::lodQuery(tree, view, p);
    if (!cell.solid || cell.cellMin != p || cell.level != level)
        return false;
    return level > 0 ? cell.record == surface : voxel::packAttr(cell.attr) == surface;
}

// One side of a pixel's comparison, in the space of its hit: the world (instance 0) or an
// object's local space. `t` is the world ray parameter (equal to the local one).
struct SpaceHit {
    bool hit = false;
    double t = 0.0;
    ivec3 voxel{};
    ivec3 normal{};
    int32_t size = 1;      // cell size (1 << lodLevel; objects are never LOD)
    uint32_t instance = 0; // 0 = world, s + 1 = object slot s
    voxel::Ray ray{};      // the camera ray in that space
};

// The camera ray in the space of `instance` (world: unchanged; object: worldToObject, as the
// scene trace builds it). Requires a valid instance.
voxel::Ray spaceRay(std::span<const voxel::ObjectSlot> objects, uint32_t instance,
                    const voxel::Ray& world) {
    if (instance == 0)
        return world;
    const voxel::ObjectSlot& slot = objects[instance - 1];
    return {voxel::transformPoint(slot.worldToObject, world.origin),
            voxel::transformVector(slot.worldToObject, world.direction)};
}

// M10: is p a water voxel of the surface (inside a column's [baseY + bottom, baseY + top),
// level 0, surface = the packed water attribute {material, 0})?
bool waterCellMatches(const voxel::WaterSurface* water, ivec3 p, uint32_t level,
                      uint32_t surface) {
    if (water == nullptr || water->empty() || level != 0 ||
        surface != voxel::packAttr({static_cast<uint16_t>(water->material), 0}))
        return false;
    uint32_t i = 0;
    uint32_t k = 0;
    if (!water->cellAt(static_cast<float>(p.x) + 0.5f, static_cast<float>(p.z) + 0.5f, i, k))
        return false;
    const int32_t lo = water->baseY + static_cast<int32_t>(water->bottom(i, k));
    const int32_t hi = water->baseY + static_cast<int32_t>(water->top(i, k));
    return p.y >= lo && p.y < hi;
}

// Is the hit a solid cell of its space's tree (or, M10, a water voxel) with the reported
// surface?
bool hitIsSolid(voxel::TreeView tree, const voxel::LodView* view,
                std::span<const voxel::ObjectSlot> objects, uint32_t instance, ivec3 voxel,
                uint32_t level, uint32_t surface, const voxel::WaterSurface* water) {
    if (instance == 0)
        return cellMatches(tree, view, voxel, level, surface) ||
               waterCellMatches(water, voxel, level, surface);
    return cellMatches(objects[instance - 1].shape, nullptr, voxel, level, surface);
}

std::string describePixel(uint32_t x, uint32_t y, const voxel::Ray& ray,
                          const DecodedVisibility& gpu, const voxel::RayHit& cpu,
                          uint32_t cpuInstance, const char* reason) {
    char buf[1100];
    std::snprintf(
        buf, sizeof buf,
        "pixel (%u,%u): %s; ray origin (%.7g,%.7g,%.7g) dir (%.7g,%.7g,%.7g); "
        "GPU hit=%d instance %u voxel (%d,%d,%d) level %u normal (%d,%d,%d) t=%.7g surface=%u; "
        "CPU hit=%d instance %u voxel (%d,%d,%d) level %u normal (%d,%d,%d) t=%.7g surface=%u",
        x, y, reason, ray.origin.x, ray.origin.y, ray.origin.z, ray.direction.x, ray.direction.y,
        ray.direction.z, static_cast<int>(gpu.hit), gpu.instance, gpu.voxel.x, gpu.voxel.y,
        gpu.voxel.z, gpu.lodLevel, gpu.normal.x, gpu.normal.y, gpu.normal.z,
        static_cast<double>(gpu.t), static_cast<unsigned>(gpuSurface(gpu)),
        static_cast<int>(cpu.hit), cpuInstance, cpu.voxel.x, cpu.voxel.y, cpu.voxel.z,
        cpu.lodLevel, cpu.normal.x, cpu.normal.y, cpu.normal.z, static_cast<double>(cpu.t),
        static_cast<unsigned>(cpuSurface(cpu)));
    return std::string(buf);
}

// Grazing rule (a): same voxel and instance, different face or t. Returns nullptr when accepted.
const char* checkSameVoxel(const SpaceHit& gpu, const SpaceHit& cpu) {
    const double eps = boundaryEps(cpu.ray, &cpu.voxel, nullptr);
    const double dirLength = directionLength(cpu.ray);
    const double tCpu = cpu.t;
    const double tGpu = gpu.t;
    if (!(std::fabs(tGpu - tCpu) * dirLength <= eps))
        return "same voxel, t differs by more than eps (along the ray)";
    if (!nearEdgeAt(cpu.ray, cpu.voxel, cpu.size, tCpu, eps))
        return gpu.normal == cpu.normal
                   ? "same voxel and face, t differs and the CPU hit point is not near an edge"
                   : "same voxel, face differs and the CPU hit point is not near an edge";
    return nullptr;
}

// Grazing rule (c): both sides hit, different instances (so one is an object): the two hits are
// at the same distance along the ray, within eps (coplanar faces of the world and an object, or
// of two objects). `worldRay` is the camera ray; t is the world parameter in every space. eps is
// the larger of the two sides' boundary distances, each from its own space's coordinates.
bool coplanarInstanceHits(const SpaceHit& gpu, const SpaceHit& cpu, const voxel::Ray& worldRay) {
    const double eps = std::max(boundaryEps(gpu.ray, &gpu.voxel, nullptr),
                                boundaryEps(cpu.ray, &cpu.voxel, nullptr));
    return std::fabs(gpu.t - cpu.t) * directionLength(worldRay) <= eps;
}

// Grazing rule (b): different voxels or instances, or one side missed. Each side is tested in
// its own space. Returns nullptr when accepted.
const char* checkDifferentVoxels(const SpaceHit& gpu, const SpaceHit& cpu) {
    const bool gpuIsEarlier = gpu.hit && (!cpu.hit || gpu.t <= cpu.t);
    const SpaceHit& earlier = gpuIsEarlier ? gpu : cpu;
    const SpaceHit* later = (gpu.hit && cpu.hit) ? (gpuIsEarlier ? &cpu : &gpu) : nullptr;

    double eps = boundaryEps(earlier.ray, &earlier.voxel, nullptr);
    if (later != nullptr)
        eps = std::max(eps, boundaryEps(later->ray, &later->voxel, nullptr));

    // The earlier hit E: the CPU ray misses E's box but meets it grown by eps, or meets E's box
    // with its entry point within eps of an edge of E.
    Vec3d exactLo{};
    Vec3d exactHi{};
    Vec3d grownLo{};
    Vec3d grownHi{};
    voxelBox(earlier.voxel, earlier.size, 0.0, exactLo, exactHi);
    voxelBox(earlier.voxel, earlier.size, eps, grownLo, grownHi);
    // E is tested with the ray of its own space.
    double tEntryExact = 0.0;
    double tEntryGrown = 0.0;
    const bool meetsExact = slabEntry(earlier.ray, exactLo, exactHi, tEntryExact);
    const bool meetsGrown = slabEntry(earlier.ray, grownLo, grownHi, tEntryGrown);
    const bool earlierOk = meetsExact ? nearEdgeAt(earlier.ray, earlier.voxel, earlier.size,
                                                   tEntryExact, eps)
                                      : meetsGrown;
    if (!earlierOk)
        return "hits differ and the CPU ray does not pass within eps of the earlier hit";

    // The later hit L, if any: its ray meets L's box grown by eps, and its t is the slab entry
    // into L's exact box (or into the grown box if the exact box is missed), within
    // tol(t_L) + 2 eps / |dir|.
    if (later != nullptr) {
        Vec3d lExactLo{};
        Vec3d lExactHi{};
        Vec3d lGrownLo{};
        Vec3d lGrownHi{};
        voxelBox(later->voxel, later->size, 0.0, lExactLo, lExactHi);
        voxelBox(later->voxel, later->size, eps, lGrownLo, lGrownHi);
        double tEntryL = 0.0;
        double tEntryLGrown = 0.0;
        const bool laterExact = slabEntry(later->ray, lExactLo, lExactHi, tEntryL);
        const bool laterGrown = slabEntry(later->ray, lGrownLo, lGrownHi, tEntryLGrown);
        if (!laterGrown)
            return "later hit: the CPU ray does not meet its voxel's box grown by eps";
        const double reference = laterExact ? tEntryL : tEntryLGrown;
        const double slack = tolerance(later->t) + 2.0 * eps / directionLength(later->ray);
        if (!(std::fabs(later->t - reference) <= slack))
            return "later hit: t does not match the CPU ray's entry into its voxel";
    }
    return nullptr;
}

// Rule (d): a tie on a boundary shared by two cells, both world hits. The cells have the same size
// and the same face normal, and they touch: they differ only along axes where their min corners
// differ by the cell size. The CPU hit point (at tCpu) lies within eps of the plane shared along
// each such axis, inside both cells grown by eps, and on the face of each with the shared normal.
// So the ray passes through an edge or corner shared by the two cells, where a float traversal
// may pick either one; the two t values agree within tol(t). Whatever else differs is strict.
bool sharedBoundaryTie(const SpaceHit& gpu, const SpaceHit& cpu) {
    if (gpu.size != cpu.size || gpu.normal != cpu.normal || gpu.voxel == cpu.voxel)
        return false;
    if (!(std::fabs(gpu.t - cpu.t) <= tolerance(cpu.t)))
        return false;
    int normalAxis = -1;
    for (int a = 0; a < 3; ++a) {
        if (cpu.normal[a] == 0)
            continue;
        if (normalAxis >= 0 || std::abs(cpu.normal[a]) != 1)
            return false; // a face normal is one unit axis
        normalAxis = a;
    }
    if (normalAxis < 0)
        return false;

    const double eps = boundaryEps(cpu.ray, &gpu.voxel, &cpu.voxel);
    const Vec3d o = rayOrigin(cpu.ray);
    const Vec3d d = rayDirection(cpu.ray);
    Vec3d p{};
    for (size_t a = 0; a < 3; ++a)
        p[a] = o[a] + cpu.t * d[a];

    for (int a = 0; a < 3; ++a) {
        const int32_t step = cpu.voxel[a] - gpu.voxel[a];
        if (step != 0 && std::abs(step) != cpu.size)
            return false; // not adjacent across that axis
        if (step != 0) {
            const double shared = static_cast<double>(std::max(gpu.voxel[a], cpu.voxel[a]));
            if (std::fabs(p[static_cast<size_t>(a)] - shared) > eps)
                return false;
        }
    }
    for (const SpaceHit* h : {&gpu, &cpu}) {
        Vec3d lo{};
        Vec3d hi{};
        voxelBox(h->voxel, h->size, eps, lo, hi);
        for (size_t a = 0; a < 3; ++a)
            if (!(p[a] >= lo[a] && p[a] <= hi[a]))
                return false;
        const double face = static_cast<double>(h->voxel[normalAxis]) +
                            (h->normal[normalAxis] > 0 ? static_cast<double>(h->size) : 0.0);
        if (std::fabs(p[static_cast<size_t>(normalAxis)] - face) > eps)
            return false;
    }
    return true;
}

} // namespace

TraversalCheckResult checkTraversal(voxel::TreeView tree, const FrameUniforms& frame,
                                    const VisibilityTexel* texels, uint32_t stride,
                                    const voxel::LodData* lod,
                                    std::span<const voxel::ObjectSlot> objects,
                                    const voxel::WaterSurface* water) {
    TV_ASSERT(stride >= 1, "stride=%u", stride);
    TV_ASSERT(texels != nullptr);
    TV_ASSERT(frame.width > 0 && frame.height > 0, "render size %ux%u", frame.width, frame.height);

    TraversalCheckResult result;
    std::unordered_set<uint64_t> uniqueVoxels;
    const float infinity = std::numeric_limits<float>::infinity();
    const bool hasWater = water != nullptr && !water->empty();
    // M10: a water hit is a world hit with the water material (primary.comp keeps it out of the
    // unique-voxel hash set; it is excluded here too).
    const auto isWaterHit = [&](const DecodedVisibility& v) {
        return hasWater && v.instance == 0 && v.lodLevel == 0 && v.material == water->material;
    };
    voxel::LodView view;
    view.camera = frame.cameraPosition;
    view.scale = frame.lodScale;
    view.minCell = frame.lodMinCell;
    if (lod != nullptr) {
        view.nodes = lod->nodes;
        view.records = lod->records;
    }

    for (uint32_t y = 0; y < frame.height; y += stride) {
        for (uint32_t x = 0; x < frame.width; x += stride) {
            const DecodedVisibility gpu =
                unpackVisibility(texels[static_cast<size_t>(y) * frame.width + x]);
            const voxel::Ray ray = cameraRay(frame, x, y);

            // CPU result: the scene trace (instance 0 is the world; no objects = the world trace).
            voxel::SceneHit cpuScene;
            if (objects.empty() && !hasWater) {
                cpuScene.hit = voxel::raycast(tree, ray, infinity, &view);
                cpuScene.worldNormal = vec3(cpuScene.hit.normal);
                cpuScene.localOrigin = ray.origin;
                cpuScene.localDir = ray.direction;
            } else {
                cpuScene = voxel::raycastScene(tree, &view, objects, water, ray, infinity);
            }
            const voxel::RayHit& cpu = cpuScene.hit;
            const uint32_t cpuInstance = cpuScene.instance;

            ++result.checked;
            if (gpu.hit) {
                ++result.gpuHits;
                if (gpu.instance == 0 && !isWaterHit(gpu))
                    uniqueVoxels.insert(voxelKey(gpu.voxel));
            }
            if (cpu.hit)
                ++result.cpuHits;

            // A GPU instance id outside the slots is a failure outright.
            if (gpu.instance > objects.size()) {
                ++result.mismatches;
                if (result.firstMismatch.empty())
                    result.firstMismatch = describePixel(x, y, ray, gpu, cpu, cpuInstance,
                                                         "GPU instance id is not an object slot");
                continue;
            }

            // A GPU hit naming a slot that is not active (no shape this frame) cannot be right.
            if (gpu.hit && gpu.instance > 0 && !objects[gpu.instance - 1].active) {
                ++result.mismatches;
                if (result.firstMismatch.empty())
                    result.firstMismatch = describePixel(x, y, ray, gpu, cpu, cpuInstance,
                                                         "GPU instance slot inactive");
                continue;
            }

            // Exact: both miss, or the same instance, voxel and face with t within tol(t) and the
            // GPU's attributes equal to the stored ones.
            bool exact = false;
            if (!gpu.hit && !cpu.hit) {
                exact = true;
            } else if (gpu.hit && cpu.hit && gpu.instance == cpuInstance &&
                       gpu.voxel == cpu.voxel && gpu.lodLevel == cpu.lodLevel &&
                       gpu.normal == cpu.normal &&
                       std::fabs(static_cast<double>(gpu.t) - static_cast<double>(cpu.t)) <=
                           tolerance(static_cast<double>(cpu.t)) &&
                       hitIsSolid(tree, &view, objects, gpu.instance, gpu.voxel, gpu.lodLevel,
                                  gpuSurface(gpu), water)) {
                exact = true;
            }
            if (exact) {
                ++result.exactMatches;
                continue;
            }

            // Grazing: every reported hit must be a solid voxel with the reported material and
            // normal; then one of the two float-rounding rules must explain the difference.
            SpaceHit gpuSpace;
            gpuSpace.hit = gpu.hit;
            gpuSpace.t = static_cast<double>(gpu.t);
            gpuSpace.voxel = gpu.voxel;
            gpuSpace.normal = gpu.normal;
            gpuSpace.size = int32_t(1) << gpu.lodLevel;
            gpuSpace.instance = gpu.instance;
            gpuSpace.ray = spaceRay(objects, gpu.instance, ray);
            SpaceHit cpuSpace;
            cpuSpace.hit = cpu.hit;
            cpuSpace.t = static_cast<double>(cpu.t);
            cpuSpace.voxel = cpu.voxel;
            cpuSpace.normal = cpu.normal;
            cpuSpace.size = int32_t(1) << cpu.lodLevel;
            cpuSpace.instance = cpuInstance;
            cpuSpace.ray = spaceRay(objects, cpuInstance, ray);

            const char* problem = nullptr;
            bool tie = false;
            if (gpu.hit && !hitIsSolid(tree, &view, objects, gpu.instance, gpu.voxel, gpu.lodLevel,
                                       gpuSurface(gpu), water)) {
                problem = "GPU hit is not a solid voxel with the reported surface";
            } else if (cpu.hit && !hitIsSolid(tree, &view, objects, cpuInstance, cpu.voxel,
                                              cpu.lodLevel, cpuSurface(cpu), water)) {
                problem = "CPU hit is not a solid voxel with its stored surface";
            } else if (gpu.hit && cpu.hit && gpu.instance == cpuInstance &&
                       gpu.voxel == cpu.voxel && gpu.lodLevel == cpu.lodLevel) {
                problem = checkSameVoxel(gpuSpace, cpuSpace);
            } else if (gpu.hit && cpu.hit && gpu.instance != cpuInstance &&
                       coplanarInstanceHits(gpuSpace, cpuSpace, ray)) {
                // Rule (c): accepted as is (problem stays null).
            } else if (gpu.hit && cpu.hit && gpu.instance == 0 && cpuInstance == 0 &&
                       sharedBoundaryTie(gpuSpace, cpuSpace)) {
                // Rule (d): accepted as is (problem stays null), counted as a tie.
                tie = true;
            } else {
                problem = checkDifferentVoxels(gpuSpace, cpuSpace);
            }

            if (problem == nullptr) {
                ++result.grazing;
                if (tie)
                    ++result.sharedTies;
                continue;
            }
            ++result.mismatches;
            if (result.firstMismatch.empty())
                result.firstMismatch = describePixel(x, y, ray, gpu, cpu, cpuInstance, problem);
        }
    }

    result.cpuUniqueVoxels = uniqueVoxels.size();
    return result;
}

} // namespace tv
