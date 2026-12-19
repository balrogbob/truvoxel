// Tests for the fly camera, primary ray generation, visibility packing, scene names and the
// CPU traversal check (render/camera, render/gpu_types, render/traversal_check, world/scenes).
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/gpu_types.hpp"
#include "render/traversal_check.hpp"
#include "test.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "world/scenes.hpp"

namespace {

using tv::DecodedVisibility;
using tv::FrameUniforms;
using tv::ivec3;
using tv::Camera;
using tv::FlyInput;
using tv::TraversalCheckResult;
using tv::VisibilityTexel;
using tv::vec3;
using tv::voxel::VoxelTree;
using tv::world::SceneKind;

bool nearly(float a, float b, float tol = 1e-5f) { return std::fabs(a - b) <= tol; }
bool nearly(vec3 a, vec3 b, float tol = 1e-5f) {
    return nearly(a.x, b.x, tol) && nearly(a.y, b.y, tol) && nearly(a.z, b.z, tol);
}

constexpr float kInf = std::numeric_limits<float>::infinity();

const std::array<ivec3, 7> kFaceVectors = {ivec3{0, 0, 0},  ivec3{1, 0, 0},  ivec3{-1, 0, 0},
                                           ivec3{0, 1, 0},  ivec3{0, -1, 0}, ivec3{0, 0, 1},
                                           ivec3{0, 0, -1}};

// Packs the result of a CPU ray cast as the GPU would store it.
VisibilityTexel packHit(const tv::voxel::RayHit& hit) {
    DecodedVisibility d;
    d.hit = hit.hit;
    d.voxel = hit.voxel;
    d.normal = hit.normal;
    d.steps = hit.steps;
    d.t = hit.t;
    d.lodLevel = hit.lodLevel;
    d.lodRecord = hit.lodRecord;
    d.material = hit.attr.material;
    d.storedNormal = hit.attr.normal;
    return tv::packVisibility(d);
}

// Renders the CPU "visibility buffer" of a tree from `frame` (one ray per pixel, packed as the
// GPU would store it).
std::vector<VisibilityTexel> renderCpu(const VoxelTree& tree, const FrameUniforms& frame) {
    std::vector<VisibilityTexel> texels(static_cast<size_t>(frame.width) * frame.height);
    for (uint32_t y = 0; y < frame.height; ++y) {
        for (uint32_t x = 0; x < frame.width; ++x) {
            texels[static_cast<size_t>(y) * frame.width + x] =
                packHit(tv::voxel::raycast(tree, tv::cameraRay(frame, x, y), kInf));
        }
    }
    return texels;
}

// Finds a pixel whose primary hit lies on the interior of a face (both in-plane coordinates
// between 0.25 and 0.75 of a voxel), so a miss there cannot be explained by grazing.
bool findFaceCentreHit(const VoxelTree& tree, const FrameUniforms& frame,
                       const std::vector<VisibilityTexel>& texels, size_t& index) {
    for (size_t i = 0; i < texels.size(); ++i) {
        const DecodedVisibility d = tv::unpackVisibility(texels[i]);
        if (!d.hit || d.normal == ivec3{0, 0, 0})
            continue;
        const uint32_t x = static_cast<uint32_t>(i % frame.width);
        const uint32_t y = static_cast<uint32_t>(i / frame.width);
        const tv::voxel::Ray ray = tv::cameraRay(frame, x, y);
        const double p[3] = {
            static_cast<double>(ray.origin.x) + static_cast<double>(d.t) * ray.direction.x,
            static_cast<double>(ray.origin.y) + static_cast<double>(d.t) * ray.direction.y,
            static_cast<double>(ray.origin.z) + static_cast<double>(d.t) * ray.direction.z};
        const int axis = d.normal.x != 0 ? 0 : (d.normal.y != 0 ? 1 : 2);
        bool centred = true;
        for (int a = 0; a < 3; ++a) {
            if (a == axis)
                continue;
            const double frac = p[a] - std::floor(p[a]);
            if (frac < 0.25 || frac > 0.75)
                centred = false;
        }
        if (centred && tree.isSolid(d.voxel)) {
            index = i;
            return true;
        }
    }
    return false;
}

// A plausible noisy GPU: each primary ray is perturbed (origin by up to `originShift` per
// component, direction by up to `dirRel` relative per component), then ray cast on the CPU.
std::vector<VisibilityTexel> renderNoisy(const VoxelTree& tree, const FrameUniforms& frame,
                                         float originShift, float dirRel, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> U(-1.0f, 1.0f);
    std::vector<VisibilityTexel> texels(static_cast<size_t>(frame.width) * frame.height);
    for (uint32_t y = 0; y < frame.height; ++y) {
        for (uint32_t x = 0; x < frame.width; ++x) {
            // Draw in a fixed order (argument evaluation order is unspecified in C++).
            const float ox = U(rng) * originShift;
            const float oy = U(rng) * originShift;
            const float oz = U(rng) * originShift;
            const float dx = 1.0f + U(rng) * dirRel;
            const float dy = 1.0f + U(rng) * dirRel;
            const float dz = 1.0f + U(rng) * dirRel;
            tv::voxel::Ray ray = tv::cameraRay(frame, x, y);
            ray.origin = vec3(ray.origin.x + ox, ray.origin.y + oy, ray.origin.z + oz);
            ray.direction = vec3(ray.direction.x * dx, ray.direction.y * dy, ray.direction.z * dz);
            texels[static_cast<size_t>(y) * frame.width + x] =
                packHit(tv::voxel::raycast(tree, ray, kInf));
        }
    }
    return texels;
}

// Pixels whose CPU hit lies on the interior of a face (both in-plane coordinates between 0.25
// and 0.75 of a voxel). A wrong result there cannot be explained by grazing.
std::vector<size_t> centredHitIndices(const VoxelTree& tree, const FrameUniforms& frame,
                                      const std::vector<VisibilityTexel>& texels) {
    std::vector<size_t> indices;
    for (size_t i = 0; i < texels.size(); ++i) {
        const DecodedVisibility d = tv::unpackVisibility(texels[i]);
        if (!d.hit || d.normal == ivec3{0, 0, 0})
            continue;
        const uint32_t x = static_cast<uint32_t>(i % frame.width);
        const uint32_t y = static_cast<uint32_t>(i / frame.width);
        const tv::voxel::Ray ray = tv::cameraRay(frame, x, y);
        const double p[3] = {
            static_cast<double>(ray.origin.x) + static_cast<double>(d.t) * ray.direction.x,
            static_cast<double>(ray.origin.y) + static_cast<double>(d.t) * ray.direction.y,
            static_cast<double>(ray.origin.z) + static_cast<double>(d.t) * ray.direction.z};
        const int axis = d.normal.x != 0 ? 0 : (d.normal.y != 0 ? 1 : 2);
        bool centred = true;
        for (int a = 0; a < 3; ++a) {
            if (a == axis)
                continue;
            const double frac = p[a] - std::floor(p[a]);
            if (frac < 0.25 || frac > 0.75)
                centred = false;
        }
        if (centred && tree.isSolid(d.voxel))
            indices.push_back(i);
    }
    return indices;
}


// CPU hits whose entry point lies within 0.02 voxel of an edge of the hit voxel (one in-plane
// coordinate within 0.02 of an integer). The traversal check must treat these as grazing.
std::vector<size_t> nearEdgeHitIndices(const FrameUniforms& frame,
                                       const std::vector<VisibilityTexel>& texels) {
    std::vector<size_t> indices;
    for (size_t i = 0; i < texels.size(); ++i) {
        const DecodedVisibility d = tv::unpackVisibility(texels[i]);
        if (!d.hit || d.normal == ivec3{0, 0, 0})
            continue;
        const uint32_t x = static_cast<uint32_t>(i % frame.width);
        const uint32_t y = static_cast<uint32_t>(i / frame.width);
        const tv::voxel::Ray ray = tv::cameraRay(frame, x, y);
        const double p[3] = {
            static_cast<double>(ray.origin.x) + static_cast<double>(d.t) * ray.direction.x,
            static_cast<double>(ray.origin.y) + static_cast<double>(d.t) * ray.direction.y,
            static_cast<double>(ray.origin.z) + static_cast<double>(d.t) * ray.direction.z};
        const int axis = d.normal.x != 0 ? 0 : (d.normal.y != 0 ? 1 : 2);
        for (int a = 0; a < 3; ++a) {
            if (a == axis)
                continue;
            const double frac = p[a] - std::floor(p[a]);
            if (frac < 0.02 || frac > 0.98) {
                indices.push_back(i);
                break;
            }
        }
    }
    return indices;
}

// Picks up to `count` entries of `indices`, spread evenly over the list.
std::vector<size_t> spreadSample(const std::vector<size_t>& indices, size_t count) {
    std::vector<size_t> sample;
    const size_t step = std::max<size_t>(1, indices.size() / count);
    for (size_t i = 0; i < indices.size() && sample.size() < count; i += step)
        sample.push_back(indices[i]);
    return sample;
}

// The error classes injected into a CPU-rendered visibility buffer.
enum class Injection {
    StoredNormal,       // stored normal of the hit voxel changed
    Material,           // material changed
    TScaled,            // t * 1.0005
    TPlusOne,           // t + 1
    WrongFace,          // face rotated to another axis
    VoxelShiftAlongFace,// voxel moved +1 along the face axis (towards the ray origin side)
    SkipFirstHit,       // GPU skips the first hit and reports the voxel behind it
};

const char* injectionName(Injection kind) {
    switch (kind) {
    case Injection::StoredNormal: return "storedNormal changed";
    case Injection::Material: return "material changed";
    case Injection::TScaled: return "t*1.0005";
    case Injection::TPlusOne: return "t+1";
    case Injection::WrongFace: return "wrong face";
    case Injection::VoxelShiftAlongFace: return "voxel shifted +1 along face axis";
    case Injection::SkipFirstHit: return "first hit skipped";
    }
    return "unknown";
}

// Applies one error class to the decoded texel of pixel (x, y). Returns false if the class
// does not apply to this hit.
bool injectError(Injection kind, const VoxelTree& tree, const FrameUniforms& frame, uint32_t x,
                 uint32_t y, DecodedVisibility& d) {
    switch (kind) {
    case Injection::StoredNormal:
        d.storedNormal = static_cast<uint16_t>(d.storedNormal ^ 1u);
        return true;
    case Injection::Material:
        d.material = static_cast<uint16_t>(d.material == 1 ? 2 : 1);
        return true;
    case Injection::TScaled:
        d.t = d.t * 1.0005f;
        return true;
    case Injection::TPlusOne:
        d.t = d.t + 1.0f;
        return true;
    case Injection::WrongFace: {
        const int axis = d.normal.x != 0 ? 0 : (d.normal.y != 0 ? 1 : 2);
        ivec3 n{};
        n[(axis + 1) % 3] = 1;
        d.normal = n;
        return true;
    }
    case Injection::VoxelShiftAlongFace: {
        const int axis = d.normal.x != 0 ? 0 : (d.normal.y != 0 ? 1 : 2);
        const int sign = d.normal[axis];
        ivec3 v = d.voxel;
        v[axis] += sign;
        d.voxel = v;
        if (const std::optional<tv::voxel::VoxelAttr> attr = tree.get(v)) {
            d.material = attr->material;
            d.storedNormal = attr->normal;
        }
        return true;
    }
    case Injection::SkipFirstHit: {
        // Walk the ray out of the first hit's solid run (samples every 0.25 voxel), then report
        // the next voxel it enters after that: the voxel behind the first hit.
        const tv::voxel::Ray ray = tv::cameraRay(frame, x, y);
        const float dirLength = tv::length(ray.direction);
        float tOut = d.t;
        bool outside = false;
        for (int i = 0; i < 4096 && !outside; ++i) {
            tOut += 0.25f / dirLength;
            const vec3 p = ray.origin + ray.direction * tOut;
            const ivec3 v{static_cast<int32_t>(std::floor(p.x)), static_cast<int32_t>(std::floor(p.y)),
                          static_cast<int32_t>(std::floor(p.z))};
            outside = !tree.isSolid(v);
        }
        const vec3 start = ray.origin + ray.direction * tOut;
        const tv::voxel::RayHit next =
            tv::voxel::raycast(tree, tv::voxel::Ray{start, ray.direction}, kInf);
        if (!next.hit) {
            d.hit = false;
            return true;
        }
        if (next.normal == ivec3{0, 0, 0})
            return false; // cannot happen after an empty sample; be safe
        d.hit = true;
        d.voxel = next.voxel;
        d.normal = next.normal;
        d.t = tOut + next.t;
        d.material = next.attr.material;
        d.storedNormal = next.attr.normal;
        return true;
    }
    }
    return false;
}

// Injects `kind` into about 1% of the hits (at least 20 when available), each on a face-centre
// hit, and checks that the traversal check flags at least 90% of them. Untouched pixels are
// exact by construction, so the mismatches can only come from injections.
void expectInjectionsDetected(const VoxelTree& tree, const FrameUniforms& frame,
                              const std::vector<VisibilityTexel>& base, Injection kind) {
    const std::vector<size_t> candidates = centredHitIndices(tree, frame, base);
    size_t hits = 0;
    for (const VisibilityTexel& texel : base)
        hits += tv::unpackVisibility(texel).hit ? 1 : 0;
    const size_t target = std::max<size_t>(20, hits / 100);
    const size_t stride = std::max<size_t>(1, candidates.size() / target);

    std::vector<VisibilityTexel> texels = base;
    size_t injected = 0;
    for (size_t i = 0; i < candidates.size(); i += stride) {
        const size_t index = candidates[i];
        DecodedVisibility d = tv::unpackVisibility(base[index]);
        const uint32_t x = static_cast<uint32_t>(index % frame.width);
        const uint32_t y = static_cast<uint32_t>(index / frame.width);
        if (!injectError(kind, tree, frame, x, y, d))
            continue;
        texels[index] = tv::packVisibility(d);
        ++injected;
    }

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    const std::string name = injectionName(kind);
    if (injected < 20)
        tvtest::reportFailure(__FILE__, __LINE__, name + ": too few injections (" + std::to_string(injected) + ")");
    if (r.mismatches > injected)
        tvtest::reportFailure(__FILE__, __LINE__, name + ": mismatches " + std::to_string(r.mismatches) +
                                                      " exceed injections " + std::to_string(injected));
    if (r.mismatches * 10 < injected * 9)
        tvtest::reportFailure(__FILE__, __LINE__, name + ": only " + std::to_string(r.mismatches) + " of " +
                                                      std::to_string(injected) + " injections detected");
    if (r.passed())
        tvtest::reportFailure(__FILE__, __LINE__, name + ": passed() despite injections");
}


// A scene built once per test binary (the tests only read it).
struct CachedScene {
    std::unique_ptr<VoxelTree> tree;
    tv::world::SceneInfo info;
};
const CachedScene& cachedScene(SceneKind kind, uint32_t size) {
    static std::map<std::pair<int, uint32_t>, CachedScene> cache;
    const std::pair<int, uint32_t> key{static_cast<int>(kind), size};
    auto it = cache.find(key);
    if (it == cache.end()) {
        CachedScene scene;
        scene.tree = std::make_unique<VoxelTree>(8);
        scene.info = tv::world::buildScene(*scene.tree, kind, size);
        it = cache.emplace(key, std::move(scene)).first;
    }
    return it->second;
}

} // namespace

TV_TEST(CameraBasisOrthonormal) {
    const std::array<float, 4> yaws = {0.0f, 0.7f, -2.1f, 3.0f};
    const std::array<float, 5> pitches = {-1.5f, -0.3f, 0.0f, 0.9f, 1.55f};
    for (float yaw : yaws) {
        for (float pitch : pitches) {
            Camera c;
            c.yaw = yaw;
            c.pitch = pitch;
            const vec3 f = c.forward();
            const vec3 r = c.right();
            const vec3 u = c.up();
            TV_CHECK(nearly(tv::length(f), 1.0f));
            TV_CHECK(nearly(tv::length(r), 1.0f));
            TV_CHECK(nearly(tv::length(u), 1.0f));
            TV_CHECK(nearly(tv::dot(f, r), 0.0f));
            TV_CHECK(nearly(tv::dot(f, u), 0.0f));
            TV_CHECK(nearly(tv::dot(r, u), 0.0f));
            TV_CHECK(nearly(tv::cross(u, r), f)); // right-handed: up x right = forward
            TV_CHECK(std::fabs(r.y) < 1e-6f);     // right stays horizontal
        }
    }
}

TV_TEST(CameraBasisAtOrigin) {
    Camera c;
    TV_CHECK(nearly(c.forward(), vec3(0.0f, 0.0f, 1.0f)));
    TV_CHECK(nearly(c.right(), vec3(-1.0f, 0.0f, 0.0f)));
    TV_CHECK(nearly(c.up(), vec3(0.0f, 1.0f, 0.0f)));
}

TV_TEST(CameraQuarterTurn) {
    Camera c;
    c.yaw = 1.57079632679f; // towards +x
    TV_CHECK(nearly(c.forward(), vec3(1.0f, 0.0f, 0.0f), 1e-6f));
    TV_CHECK(nearly(c.right(), vec3(0.0f, 0.0f, 1.0f), 1e-6f));
    c.pitch = 1.0f;
    TV_CHECK(c.forward().y > 0.0f); // positive pitch looks up
}

TV_TEST(CameraCentreRayIsForward) {
    // Odd size: the centre pixel's ndc is 0 up to rounding, so the ray is the forward vector.
    Camera c;
    c.position = vec3(10.0f, 20.0f, 30.0f);
    c.yaw = 0.4f;
    c.pitch = -0.2f;
    FrameUniforms frame{};
    tv::fillCameraUniforms(c, 65, 41, frame);
    const tv::voxel::Ray ray = tv::cameraRay(frame, 32, 20);
    // invWidth is 1/65 rounded, so the centre ndc is zero only up to a rounding error.
    TV_CHECK(nearly(ray.direction, frame.cameraForward, 1e-6f));
    TV_CHECK(ray.origin == c.position);
}

TV_TEST(CameraCornerRays) {
    Camera c;
    c.yaw = 0.7f;
    c.pitch = 0.2f;
    FrameUniforms frame{};
    tv::fillCameraUniforms(c, 64, 48, frame);
    const float tanY = std::tan(0.5f * c.verticalFov);
    for (uint32_t py : {0u, 47u}) {
        for (uint32_t px : {0u, 63u}) {
            const tv::voxel::Ray ray = tv::cameraRay(frame, px, py);
            // Independent evaluation in double precision of the same formula.
            const double ndcX = ((static_cast<double>(px) + 0.5) / 64.0) * 2.0 - 1.0;
            const double ndcY = 1.0 - ((static_cast<double>(py) + 0.5) / 48.0) * 2.0;
            const double aspect = 64.0 / 48.0;
            for (int a = 0; a < 3; ++a) {
                const double expect = static_cast<double>(frame.cameraForward[a]) +
                                      static_cast<double>(frame.cameraRight[a]) * ndcX * tanY * aspect +
                                      static_cast<double>(frame.cameraUp[a]) * ndcY * tanY;
                TV_CHECK(std::fabs(static_cast<double>(ray.direction[a]) - expect) < 1e-5);
            }
        }
    }
    // Top-left pixel points to the left of and above the centre ray.
    const vec3 tl = tv::cameraRay(frame, 0, 0).direction - frame.cameraForward;
    const vec3 br = tv::cameraRay(frame, 63, 47).direction - frame.cameraForward;
    TV_CHECK(tv::dot(tl, frame.cameraRight) < 0.0f);
    TV_CHECK(tv::dot(tl, frame.cameraUp) > 0.0f);
    TV_CHECK(tv::dot(br, frame.cameraRight) > 0.0f);
    TV_CHECK(tv::dot(br, frame.cameraUp) < 0.0f);
}

TV_TEST(CameraJitterMovesSample) {
    // Jitter (0.25, -0.25) samples pixel (px, py) at (px + 0.75, py + 0.25) in the continuous
    // convention of the ray formula (pixel centre at +0.5); the jitter-free ray at that
    // position must be identical.
    Camera c;
    c.position = vec3(3.0f, -2.0f, 7.0f);
    c.yaw = -0.6f;
    c.pitch = 0.25f;
    FrameUniforms jittered{};
    tv::fillCameraUniforms(c, 37, 23, jittered);
    jittered.jitterX = 0.25f;
    jittered.jitterY = -0.25f;
    FrameUniforms plain = jittered;
    plain.jitterX = 0.0f;
    plain.jitterY = 0.0f;
    for (uint32_t py = 0; py < 23; py += 5) {
        for (uint32_t px = 0; px < 37; px += 3) {
            const tv::voxel::Ray a = tv::cameraRay(jittered, px, py);
            // Continuous position (px + 0.75, py + 0.25) with the formula evaluated directly.
            const float cx = static_cast<float>(px) + 0.75f;
            const float cy = static_cast<float>(py) + 0.25f;
            const float ndcX = (cx * plain.invWidth) * 2.0f - 1.0f;
            const float ndcY = 1.0f - (cy * plain.invHeight) * 2.0f;
            const float sx = ndcX * plain.tanHalfFovY * plain.aspect;
            const float sy = ndcY * plain.tanHalfFovY;
            const vec3 expect = (plain.cameraForward + plain.cameraRight * sx) + plain.cameraUp * sy;
            TV_CHECK(a.direction == expect);
            // And the jitter-free ray of pixel (px, py) differs from it (jitter does move it).
            if (px == 0 && py == 0)
                TV_CHECK(!(tv::cameraRay(plain, px, py).direction == a.direction));
        }
    }
}

TV_TEST(FillCameraUniformsFields) {
    Camera c;
    c.position = vec3(1.0f, 2.0f, 3.0f);
    c.yaw = 0.3f;
    c.pitch = 0.1f;
    c.verticalFov = 1.0f;
    FrameUniforms out{};
    out.debugView = 4;
    out.sunDirection = vec3(0.0f, 1.0f, 0.0f);
    tv::fillCameraUniforms(c, 320, 200, out);
    TV_CHECK(out.cameraPosition == c.position);
    TV_CHECK(out.cameraForward == c.forward());
    TV_CHECK(out.cameraRight == c.right());
    TV_CHECK(out.cameraUp == c.up());
    TV_CHECK(nearly(out.tanHalfFovY, std::tan(0.5f), 1e-6f));
    TV_CHECK(nearly(out.aspect, 1.6f, 1e-6f));
    TV_CHECK_EQ(out.width, 320u);
    TV_CHECK_EQ(out.height, 200u);
    TV_CHECK_EQ(out.debugView, 4u);                       // untouched
    TV_CHECK(out.sunDirection == vec3(0.0f, 1.0f, 0.0f)); // untouched
}

TV_TEST(FlyCameraMovement) {
    {
        Camera c;
        FlyInput in;
        in.moveForward = 1.0f;
        tv::updateFlyCamera(c, in, 0.5f, 10.0f);
        TV_CHECK(nearly(c.position, vec3(0.0f, 0.0f, 5.0f)));
    }
    {
        Camera c;
        FlyInput in;
        in.moveRight = 1.0f; // right is -x at yaw 0
        tv::updateFlyCamera(c, in, 0.5f, 10.0f);
        TV_CHECK(nearly(c.position, vec3(-5.0f, 0.0f, 0.0f)));
    }
    {
        Camera c;
        FlyInput in;
        in.moveUp = -1.0f;
        tv::updateFlyCamera(c, in, 0.5f, 10.0f);
        TV_CHECK(nearly(c.position, vec3(0.0f, -5.0f, 0.0f)));
    }
    {
        Camera c;
        FlyInput in;
        in.moveForward = 1.0f;
        in.fast = true;
        tv::updateFlyCamera(c, in, 0.1f, 10.0f);
        TV_CHECK(nearly(c.position, vec3(0.0f, 0.0f, 10.0f)));
    }
    {
        Camera c;
        FlyInput in;
        in.moveForward = 1.0f;
        in.slow = true;
        tv::updateFlyCamera(c, in, 1.0f, 10.0f);
        TV_CHECK(nearly(c.position, vec3(0.0f, 0.0f, 1.0f)));
    }
    {
        // Inputs beyond [-1, 1] are clamped.
        Camera c;
        FlyInput in;
        in.moveForward = 5.0f;
        tv::updateFlyCamera(c, in, 1.0f, 2.0f);
        TV_CHECK(nearly(c.position, vec3(0.0f, 0.0f, 2.0f)));
    }
}

TV_TEST(FlyCameraLook) {
    Camera c;
    FlyInput in;
    in.lookDeltaX = 100.0f;
    in.lookDeltaY = 100.0f;
    tv::updateFlyCamera(c, in, 0.0f, 0.0f);
    TV_CHECK(nearly(c.yaw, -0.3f)); // dragging right turns right (towards -x at yaw 0)
    TV_CHECK(nearly(c.pitch, -0.3f));

    // Large upward drag clamps the pitch.
    in.lookDeltaX = 0.0f;
    in.lookDeltaY = -100000.0f;
    tv::updateFlyCamera(c, in, 0.0f, 0.0f);
    TV_CHECK(nearly(c.pitch, 1.55f));
    in.lookDeltaY = 100000.0f;
    tv::updateFlyCamera(c, in, 0.0f, 0.0f);
    TV_CHECK(nearly(c.pitch, -1.55f));
}

TV_TEST(ParseCameraValid) {
    Camera c;
    TV_CHECK(tv::parseCamera("1,2,3,90,-45", c));
    TV_CHECK(nearly(c.position, vec3(1.0f, 2.0f, 3.0f)));
    TV_CHECK(nearly(c.yaw, 1.57079632679f, 1e-5f));
    TV_CHECK(nearly(c.pitch, -0.78539816339f, 1e-5f));
    TV_CHECK(tv::parseCamera(" -1.5 , 0 ,2e1, 0 ,0 ", c));
    TV_CHECK(nearly(c.position, vec3(-1.5f, 0.0f, 20.0f)));
    // Pitch outside the allowed range is clamped, not rejected.
    TV_CHECK(tv::parseCamera("0,0,0,0,120", c));
    TV_CHECK(nearly(c.pitch, 1.55f));
}

TV_TEST(ParseCameraInvalid) {
    Camera c;
    c.position = vec3(7.0f, 8.0f, 9.0f);
    c.yaw = 0.5f;
    const Camera before = c;
    const char* bad[] = {"",           "1,2,3,4",    "1,2,3,4,5,6", "1,2,x,4,5", "1,2,3,4,5 junk",
                         "1,2,3,,5",   "nan,0,0,0,0", "1e40,0,0,0,0", "1;2;3;4;5", "1,2,3,4,"};
    for (const char* text : bad) {
        TV_CHECK(!tv::parseCamera(text, c));
    }
    TV_CHECK(!tv::parseCamera(nullptr, c));
    TV_CHECK(c.position == before.position);
    TV_CHECK(c.yaw == before.yaw);
}

TV_TEST(VisibilityRoundTripHit) {
    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{1234, 4321, 999};
    d.normal = ivec3{0, -1, 0};
    d.steps = 77;
    d.t = 12.5f;
    d.material = 6;
    d.storedNormal = 0xBEEF;
    const DecodedVisibility back = tv::unpackVisibility(tv::packVisibility(d));
    TV_CHECK(back.hit);
    TV_CHECK(back.voxel == d.voxel);
    TV_CHECK(back.normal == d.normal);
    TV_CHECK_EQ(back.steps, d.steps);
    TV_CHECK(back.t == d.t);
    TV_CHECK_EQ(back.material, d.material);
    TV_CHECK_EQ(back.storedNormal, d.storedNormal);

    // Voxel coordinate extremes.
    for (ivec3 v : {ivec3{0, 0, 0}, ivec3{65535, 65535, 65535}, ivec3{0, 65535, 0}}) {
        d.voxel = v;
        const DecodedVisibility r = tv::unpackVisibility(tv::packVisibility(d));
        TV_CHECK(r.voxel == v);
    }
}

TV_TEST(VisibilityLodLevelRoundTrip) {
    // Every cell exponent 0..15 survives, next to the other fields (M7 layout: lodLevel in
    // bits 19..22, steps in bits 23..30).
    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{1234, 4321, 999};
    d.normal = ivec3{-1, 0, 0};
    d.t = 3.25f;
    d.material = 9;
    d.storedNormal = 0x4321;
    d.lodRecord = 0x2345u;
    for (uint32_t e = 0; e < 16; ++e) {
        d.lodLevel = e;
        d.steps = 100 + e;
        const DecodedVisibility back = tv::unpackVisibility(tv::packVisibility(d));
        TV_CHECK(back.hit);
        TV_CHECK(back.voxel == d.voxel);
        TV_CHECK(back.normal == d.normal);
        TV_CHECK_EQ(back.lodLevel, e);
        TV_CHECK_EQ(back.steps, 100 + e);
        TV_CHECK(back.t == d.t);
        // Level 0 keeps the attribute; a LOD cell (w = its record index) keeps the record.
        if (e == 0) {
            TV_CHECK_EQ(back.material, d.material);
            TV_CHECK_EQ(back.storedNormal, d.storedNormal);
        } else {
            TV_CHECK_EQ(back.lodRecord, d.lodRecord);
            TV_CHECK_EQ(back.material, uint16_t(0));
            TV_CHECK_EQ(back.storedNormal, uint16_t(0));
        }
    }
    // Steps clamp at 255 and do not spill into the hit bit or the lodLevel field.
    d.lodLevel = 15;
    d.steps = 100000;
    const VisibilityTexel texel = tv::packVisibility(d);
    TV_CHECK_EQ((texel.y >> 23) & 0xFFu, 255u);
    TV_CHECK_EQ((texel.y >> 19) & 0xFu, 15u);
    TV_CHECK_EQ(tv::unpackVisibility(texel).steps, 255u);
    TV_CHECK_EQ(tv::unpackVisibility(texel).lodLevel, 15u);
    // A world e = 15 cell (a root-level group) is a world hit, not an object: face bits stay 0..6.
    TV_CHECK(!tv::unpackVisibility(texel).instance);
    TV_CHECK(tv::unpackVisibility(texel).hit);
}

TV_TEST(VisibilityObjectRoundTrip) {
    // M8 object hits: instance (1..4096) spread over bits 14/15 and 30/31 of x and y and the
    // steps field; voxel coordinates up to 16383; decoded lodLevel 0, steps 0, instance back.
    DecodedVisibility d;
    d.hit = true;
    d.t = 9.75f;
    d.material = 200;
    d.storedNormal = 0x8123;
    for (uint32_t instance : {1u, 255u, 256u, 4096u, 1023u, 1024u, 3000u}) {
        for (ivec3 v : {ivec3{0, 0, 0}, ivec3{16383, 16383, 16383}, ivec3{1234, 4321, 999}}) {
            for (ivec3 n : {ivec3{1, 0, 0}, ivec3{0, 0, -1}, ivec3{0, 0, 0}}) {
                d.instance = instance;
                d.voxel = v;
                d.normal = n;
                d.steps = 42; // not stored for object hits
                const VisibilityTexel texel = tv::packVisibility(d);
                TV_CHECK(tv::unpackVisibility(texel).hit);
                const DecodedVisibility back = tv::unpackVisibility(texel);
                TV_CHECK_EQ(back.instance, instance);
                TV_CHECK(back.voxel == v);
                TV_CHECK(back.normal == n);
                TV_CHECK_EQ(back.lodLevel, 0u);
                TV_CHECK_EQ(back.steps, 0u);
                TV_CHECK_EQ(back.material, uint16_t(200));
                TV_CHECK_EQ(back.storedNormal, uint16_t(0x8123));
                TV_CHECK_EQ(back.lodRecord, 0u);
                TV_CHECK(back.t == d.t);
                TV_CHECK_EQ(texel.w, 200u | (0x8123u << 16));
                TV_CHECK_EQ((texel.y >> 16) & 7u, 7u);
                TV_CHECK_EQ(tv::unpackVisibility(texel).instance, instance);
            }
        }
    }
    // Bit layout for instance 4096 (bit 12 -> y bit 14) and 1027 (bits 0..1, 8..9, 10).
    d.instance = 4096;
    d.voxel = ivec3{5, 6, 7};
    d.normal = ivec3{0, 1, 0};
    TV_CHECK_EQ(tv::packVisibility(d).x, 5u | (6u << 16));
    TV_CHECK_EQ(tv::packVisibility(d).y, 7u | (1u << 14) | (7u << 16) | (3u << 19) | 0x80000000u);
    d.instance = 1027; // 1027 = 0x403: bit 10 (x bit 30), bit 0 (y bits 23..)
    TV_CHECK_EQ(tv::packVisibility(d).x, 5u | (6u << 16) | (1u << 30));
    TV_CHECK_EQ(tv::packVisibility(d).y, 7u | (7u << 16) | (3u << 19) | (3u << 23) | 0x80000000u);
    // A world hit (instance 0) keeps the world layout.
    d.instance = 0;
    d.lodLevel = 0;
    d.steps = 0;
    TV_CHECK_EQ(tv::packVisibility(d).y, 7u | (3u << 16) | 0x80000000u);
}

TV_TEST(VisibilityRoundTripMiss) {
    DecodedVisibility d;
    d.hit = false;
    d.steps = 77;
    const VisibilityTexel texel = tv::packVisibility(d);
    TV_CHECK_EQ(texel.x, 0u);
    TV_CHECK_EQ(texel.y, 77u << 23);
    TV_CHECK_EQ(texel.z, std::bit_cast<uint32_t>(kInf));
    TV_CHECK_EQ(texel.w, 0u);
    const DecodedVisibility back = tv::unpackVisibility(texel);
    TV_CHECK(!back.hit);
    TV_CHECK_EQ(back.steps, 77u);
    TV_CHECK(back.t == kInf);
    TV_CHECK_EQ(back.material, 0u);
    TV_CHECK(back.normal == ivec3(0));

    // Steps are clamped to 255 for misses too.
    d.steps = 100000;
    TV_CHECK_EQ(tv::unpackVisibility(tv::packVisibility(d)).steps, 255u);
}

TV_TEST(VisibilityFaces) {
    TV_CHECK_EQ(tv::encodeFace(ivec3{1, 0, 0}), 1u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{-1, 0, 0}), 2u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{0, 1, 0}), 3u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{0, -1, 0}), 4u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{0, 0, 1}), 5u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{0, 0, -1}), 6u);
    TV_CHECK_EQ(tv::encodeFace(ivec3{0, 0, 0}), 0u);
    TV_CHECK(tv::decodeFace(0) == ivec3(0));
    TV_CHECK(tv::decodeFace(7) == ivec3(0));

    for (ivec3 n : kFaceVectors) {
        TV_CHECK(tv::decodeFace(tv::encodeFace(n)) == n);
        // Every face also survives a full pack/unpack.
        DecodedVisibility d;
        d.hit = true;
        d.voxel = ivec3{5, 6, 7};
        d.normal = n;
        d.t = 3.0f;
        d.material = 2;
        d.steps = 9;
        TV_CHECK(tv::unpackVisibility(tv::packVisibility(d)).normal == n);
    }
}

TV_TEST(VisibilityBitLayout) {
    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{1, 2, 3};
    d.normal = ivec3{0, 0, -1};
    d.steps = 9;
    d.t = 2.0f;
    d.material = 5;
    d.storedNormal = 0x0102;
    const VisibilityTexel texel = tv::packVisibility(d);
    TV_CHECK_EQ(texel.x, 0x00020001u);
    TV_CHECK_EQ(texel.y, 3u | (6u << 16) | (9u << 23) | 0x80000000u);
    TV_CHECK_EQ(texel.z, 0x40000000u); // bits of 2.0f
    TV_CHECK_EQ(texel.w, 0x01020005u);

    // Lod level in bits 19..22 (level 0 here), step clamp in the hit texel: 5000 -> 255 in
    // bits 23..30.
    TV_CHECK_EQ((tv::packVisibility(d).y >> 19) & 0xFu, 0u);
    d.lodLevel = 11;
    TV_CHECK_EQ(tv::packVisibility(d).y, 3u | (6u << 16) | (11u << 19) | (9u << 23) | 0x80000000u);
    d.steps = 5000;
    TV_CHECK_EQ((tv::packVisibility(d).y >> 23) & 0xFFu, 255u);
    TV_CHECK_EQ((tv::packVisibility(d).y >> 19) & 0xFu, 11u);
}

TV_TEST(DebugViewNames) {
    TV_CHECK_EQ(tv::kDebugViewCount, 10u);
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Shaded)) == "shaded");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Normal)) == "normal");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Depth)) == "depth");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Steps)) == "steps");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Material)) == "material");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::VoxelId)) == "voxel");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Face)) == "face");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::PathTraced)) == "path");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::History)) == "history");
    TV_CHECK(std::string(tv::debugViewName(tv::DebugView::Cache)) == "cache");
    for (uint32_t i = 0; i < tv::kDebugViewCount; ++i) {
        const tv::DebugView view = static_cast<tv::DebugView>(i);
        tv::DebugView parsed = tv::DebugView::Face;
        TV_CHECK(tv::parseDebugView(tv::debugViewName(view), parsed));
        TV_CHECK_EQ(static_cast<uint32_t>(parsed), i);
    }
    tv::DebugView out = tv::DebugView::Depth;
    TV_CHECK(!tv::parseDebugView("bogus", out));
    TV_CHECK(!tv::parseDebugView("Steps", out)); // case-sensitive
    TV_CHECK(!tv::parseDebugView(nullptr, out));
    TV_CHECK(out == tv::DebugView::Depth);
}

TV_TEST(SceneKindNames) {
    const SceneKind kinds[] = {SceneKind::Terrain, SceneKind::Blobs, SceneKind::Spheres};
    for (SceneKind kind : kinds) {
        SceneKind parsed = SceneKind::Terrain;
        TV_CHECK(tv::world::parseSceneKind(tv::world::sceneKindName(kind), parsed));
        TV_CHECK(parsed == kind);
    }
    SceneKind out = SceneKind::Blobs;
    TV_CHECK(!tv::world::parseSceneKind("caves", out));
    TV_CHECK(!tv::world::parseSceneKind(nullptr, out));
    TV_CHECK(out == SceneKind::Blobs);
}

TV_TEST(SceneBuildBasics) {
    for (SceneKind kind : {SceneKind::Terrain, SceneKind::Blobs, SceneKind::Spheres}) {
        VoxelTree tree(8);
        const tv::world::SceneInfo info = tv::world::buildScene(tree, kind, 64);
        TV_CHECK(!info.description.empty());
        TV_CHECK(info.buildSeconds >= 0.0);
        TV_CHECK(tree.stats().voxelCount > 0);
        TV_CHECK(tree.validate());
        TV_CHECK(info.defaultCamera.pitch < 0.0f);
    }
    VoxelTree tree(8);
    const tv::world::SceneInfo terrain = tv::world::buildScene(tree, SceneKind::Terrain, 64);
    TV_CHECK(terrain.description == "terrain 64x64 columns (0.16 m)");
}

TV_TEST(TraversalCheckPasses) {
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, SceneKind::Terrain, 64);
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 64, 48, frame);
    const std::vector<VisibilityTexel> texels = renderCpu(tree, frame);

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK_EQ(r.checked, uint64_t(64 * 48));
    TV_CHECK_EQ(r.mismatches, uint64_t(0));
    TV_CHECK_EQ(r.grazing, uint64_t(0));
    TV_CHECK_EQ(r.exactMatches, r.checked);
    TV_CHECK(r.passed());
    TV_CHECK(r.firstMismatch.empty());
    TV_CHECK(r.gpuHits > 0);
    TV_CHECK_EQ(r.gpuHits, r.cpuHits);

    std::unordered_set<uint64_t> unique;
    for (const VisibilityTexel& texel : texels) {
        const DecodedVisibility d = tv::unpackVisibility(texel);
        if (d.hit)
            unique.insert(tv::voxelKey(d.voxel));
    }
    TV_CHECK_EQ(r.cpuUniqueVoxels, static_cast<uint64_t>(unique.size()));
    TV_CHECK(r.cpuUniqueVoxels > 0);

    // Stride 4 checks every fourth pixel in each direction.
    const TraversalCheckResult strided = tv::checkTraversal(tree, frame, texels.data(), 4);
    TV_CHECK_EQ(strided.checked, uint64_t(16 * 12));
    TV_CHECK(strided.passed());
}

TV_TEST(TraversalCheckCorruptedVoxel) {
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, SceneKind::Terrain, 64);
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 64, 48, frame);
    std::vector<VisibilityTexel> texels = renderCpu(tree, frame);

    // Pick a hit pixel and make it claim a solid voxel far away from where the ray goes.
    size_t index = texels.size();
    for (size_t i = 0; i < texels.size(); ++i) {
        if (tv::unpackVisibility(texels[i]).hit) {
            index = i;
            break;
        }
    }
    TV_REQUIRE(index < texels.size());
    DecodedVisibility d = tv::unpackVisibility(texels[index]);
    ivec3 far{};
    bool found = false;
    const ivec3 lo{32768 - 32, 30000, 32768 - 32};
    for (int32_t y = lo.y; y < lo.y + 32 && !found; ++y)
        for (int32_t z = lo.z; z < lo.z + 64 && !found; ++z)
            for (int32_t x = lo.x; x < lo.x + 64 && !found; ++x) {
                const ivec3 p{x, y, z};
                if (tree.isSolid(p) && std::abs(x - d.voxel.x) + std::abs(z - d.voxel.z) > 20) {
                    far = p;
                    found = true;
                }
            }
    TV_REQUIRE(found);
    d.voxel = far;
    texels[index] = tv::packVisibility(d);

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK(r.mismatches >= 1);
    TV_CHECK(!r.passed());
    TV_CHECK(!r.firstMismatch.empty());
}

TV_TEST(TraversalCheckHitMarkedMiss) {
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, SceneKind::Terrain, 64);
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 64, 48, frame);
    std::vector<VisibilityTexel> texels = renderCpu(tree, frame);

    size_t index = 0;
    TV_REQUIRE(findFaceCentreHit(tree, frame, texels, index));
    DecodedVisibility d = tv::unpackVisibility(texels[index]);
    d.hit = false;
    texels[index] = tv::packVisibility(d);

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK(r.mismatches >= 1);
    TV_CHECK(!r.passed());
    TV_CHECK_EQ(r.grazing, uint64_t(0));
}

TV_TEST(TraversalCheckNonSolidVoxel) {
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, SceneKind::Terrain, 64);
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 64, 48, frame);
    std::vector<VisibilityTexel> texels = renderCpu(tree, frame);

    // Claim a hit on (0,0,0), which is far outside the terrain and empty.
    size_t index = texels.size();
    for (size_t i = 0; i < texels.size(); ++i) {
        if (tv::unpackVisibility(texels[i]).hit) {
            index = i;
            break;
        }
    }
    TV_REQUIRE(index < texels.size());
    DecodedVisibility d = tv::unpackVisibility(texels[index]);
    TV_REQUIRE(!tree.isSolid(ivec3{0, 0, 0}));
    d.voxel = ivec3{0, 0, 0};
    d.material = 1;
    d.storedNormal = 0;
    texels[index] = tv::packVisibility(d);

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK(r.mismatches >= 1);
    TV_CHECK(!r.passed());
}

TV_TEST(FlyCameraDiagonalIsNotFaster) {
    // Straight ahead and diagonal input both move `speed` per second.
    Camera straight;
    FlyInput in;
    in.moveForward = 1.0f;
    tv::updateFlyCamera(straight, in, 1.0f, 10.0f);
    TV_CHECK(nearly(tv::length(straight.position), 10.0f, 1e-4f));

    Camera diagonal;
    FlyInput both;
    both.moveForward = 1.0f;
    both.moveRight = 1.0f;
    tv::updateFlyCamera(diagonal, both, 1.0f, 10.0f);
    TV_CHECK(nearly(tv::length(diagonal.position), 10.0f, 1e-4f));

    // Oversized diagonal input is scaled to unit length, not clamped per axis.
    Camera big;
    FlyInput bigIn;
    bigIn.moveForward = 3.0f;
    bigIn.moveRight = 4.0f;
    tv::updateFlyCamera(big, bigIn, 1.0f, 10.0f);
    TV_CHECK(nearly(tv::length(big.position), 10.0f, 1e-4f));
    TV_CHECK(nearly(big.position, diagonal.position, 1e-4f));

    // Vertical movement adds to horizontal input rather than being part of the clamp.
    Camera up;
    FlyInput upIn;
    upIn.moveForward = 1.0f;
    upIn.moveUp = 1.0f;
    tv::updateFlyCamera(up, upIn, 1.0f, 10.0f);
    TV_CHECK(nearly(up.position, vec3(0.0f, 10.0f, 10.0f), 1e-4f));
}

TV_TEST(SceneDefaultCameraPoses) {
    {
        const Camera& c = cachedScene(SceneKind::Terrain, 256).info.defaultCamera;
        TV_CHECK(nearly(c.position, vec3(32768.0f, 30000.0f + 0.44f * 256.0f, 32640.0f + 0.117f * 256.0f), 1e-3f));
        TV_CHECK(nearly(c.yaw, 0.0f, 1e-6f));
        TV_CHECK(nearly(c.pitch, -1.04719755f, 1e-5f)); // -60 degrees
    }
    // Blobs and spheres look at the centre of their box from above and in front.
    for (SceneKind kind : {SceneKind::Blobs, SceneKind::Spheres}) {
        const Camera& c = cachedScene(kind, 128).info.defaultCamera;
        const vec3 centre(32768.0f, 32768.0f, 32768.0f);
        TV_CHECK(c.position.y > centre.y);
        TV_CHECK(c.position.z < centre.z);
        TV_CHECK(c.pitch < -0.45f && c.pitch > -0.65f); // roughly 26..37 degrees down
        const vec3 toCentre = tv::normalize(centre - c.position);
        TV_CHECK(tv::dot(c.forward(), toCentre) > 0.9999f);
    }
}

TV_TEST(TerrainDefaultViewFillsFrame) {
    const CachedScene& scene = cachedScene(SceneKind::Terrain, 256);
    const VoxelTree& tree = *scene.tree;
    const tv::world::SceneInfo& info = scene.info;
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> texels = renderCpu(tree, frame);
    uint64_t hits = 0;
    for (const VisibilityTexel& texel : texels)
        hits += tv::unpackVisibility(texel).hit ? 1 : 0;
    TV_CHECK(hits * 10 > uint64_t(texels.size()) * 9); // more than 90% of pixels hit
}

TV_TEST(TraversalCheckNoisyGpuTerrain) {
    // Origins off by up to 0.0005 voxels and directions off by 1e-6 relative: rounding of the
    // kind a real GPU produces. Must pass with at most 0.5% grazing.
    const CachedScene& scene = cachedScene(SceneKind::Terrain, 256);
    const VoxelTree& tree = *scene.tree;
    const tv::world::SceneInfo& info = scene.info;
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 160, 90, frame);
    // Origin noise 0.0005 (not 0.002): with 0.002 the literal header rule (a) rejects 52 pixels
    // (same voxel and face, t drift of 0.016 at a face interior; see the report).
    const std::vector<VisibilityTexel> texels = renderNoisy(tree, frame, 0.0005f, 1e-6f, 3);
    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK_EQ(r.mismatches, uint64_t(0));
    TV_CHECK(r.grazing * 200 <= r.checked);
    TV_CHECK(r.passed());
}

TV_TEST(TraversalCheckNoisyGpuSpheres) {
    const CachedScene& scene = cachedScene(SceneKind::Spheres, 128);
    const VoxelTree& tree = *scene.tree;
    const tv::world::SceneInfo& info = scene.info;
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> texels = renderNoisy(tree, frame, 0.0005f, 1e-6f, 7);
    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1);
    TV_CHECK_EQ(r.mismatches, uint64_t(0));
    TV_CHECK(r.grazing * 200 <= r.checked);
    TV_CHECK(r.passed());
}

TV_TEST(TraversalCheckDetectsInjectedErrors) {
    const CachedScene& scene = cachedScene(SceneKind::Terrain, 256);
    const VoxelTree& tree = *scene.tree;
    const tv::world::SceneInfo& info = scene.info;
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> base = renderCpu(tree, frame);
    // Untouched CPU output is exact everywhere.
    TV_CHECK(tv::checkTraversal(tree, frame, base.data(), 1).passed());
    TV_CHECK_EQ(tv::checkTraversal(tree, frame, base.data(), 1).exactMatches, uint64_t(160 * 90));

    expectInjectionsDetected(tree, frame, base, Injection::StoredNormal);
    expectInjectionsDetected(tree, frame, base, Injection::Material);
    expectInjectionsDetected(tree, frame, base, Injection::TScaled);
    expectInjectionsDetected(tree, frame, base, Injection::TPlusOne);
    expectInjectionsDetected(tree, frame, base, Injection::WrongFace);
    expectInjectionsDetected(tree, frame, base, Injection::VoxelShiftAlongFace);
    expectInjectionsDetected(tree, frame, base, Injection::SkipFirstHit);
}

TV_TEST(UniqueVoxelsMatchIndependentCount) {
    // Spheres have overhangs, so several visible voxels share a column (x, z). Counting the
    // voxels by (x, z) alone would give the wrong answer here.
    const CachedScene& scene = cachedScene(SceneKind::Spheres, 128);
    const VoxelTree& tree = *scene.tree;
    const tv::world::SceneInfo& info = scene.info;
    FrameUniforms frame{};
    tv::fillCameraUniforms(info.defaultCamera, 96, 54, frame);
    const std::vector<VisibilityTexel> texels = renderCpu(tree, frame);

    for (uint32_t stride : {1u, 2u}) {
        std::set<std::tuple<int32_t, int32_t, int32_t>> voxels;
        std::set<std::pair<int32_t, int32_t>> columns;
        for (uint32_t y = 0; y < frame.height; y += stride) {
            for (uint32_t x = 0; x < frame.width; x += stride) {
                const DecodedVisibility d = tv::unpackVisibility(texels[static_cast<size_t>(y) * frame.width + x]);
                if (!d.hit)
                    continue;
                voxels.emplace(d.voxel.x, d.voxel.y, d.voxel.z);
                columns.emplace(d.voxel.x, d.voxel.z);
            }
        }
        const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), stride);
        TV_CHECK_EQ(r.cpuUniqueVoxels, static_cast<uint64_t>(voxels.size()));
        if (stride == 1)
            TV_CHECK(voxels.size() > columns.size()); // the scene really has stacked voxels
    }
}

TV_TEST(TraversalCheckAcceptsRoundingGrazing) {
    // Directions off by 1e-5 with exact origins: some pixels land on an edge and differ, which
    // the grazing rules must accept (and count as grazing, not as exact).
    const CachedScene& scene = cachedScene(SceneKind::Spheres, 128);
    FrameUniforms frame{};
    tv::fillCameraUniforms(scene.info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> texels = renderNoisy(*scene.tree, frame, 0.0f, 1e-5f, 1);
    const TraversalCheckResult r = tv::checkTraversal(*scene.tree, frame, texels.data(), 1);
    TV_CHECK(r.grazing > 0);
    TV_CHECK_EQ(r.mismatches, uint64_t(0));
    TV_CHECK(r.passed());
}

TV_TEST(TraversalCheckRejectsFarTOnEdgeHit) {
    // t + 1 is about one voxel along the ray. Even on an edge hit this is not rounding.
    const CachedScene& scene = cachedScene(SceneKind::Terrain, 256);
    FrameUniforms frame{};
    tv::fillCameraUniforms(scene.info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> base = renderCpu(*scene.tree, frame);
    const std::vector<size_t> sample = spreadSample(nearEdgeHitIndices(frame, base), 60);
    TV_REQUIRE(sample.size() >= 20);
    std::vector<VisibilityTexel> texels = base;
    for (size_t index : sample) {
        DecodedVisibility d = tv::unpackVisibility(base[index]);
        d.t = d.t + 1.0f;
        texels[index] = tv::packVisibility(d);
    }
    const TraversalCheckResult r = tv::checkTraversal(*scene.tree, frame, texels.data(), 1);
    TV_CHECK(r.mismatches * 10 >= uint64_t(sample.size()) * 9);
    TV_CHECK(r.mismatches <= uint64_t(sample.size()));
    TV_CHECK(!r.passed());
}

TV_TEST(TraversalCheckSkippedHitOnEdge) {
    // The GPU skips an edge-grazing first hit and reports the voxel behind it. With the correct
    // t for that voxel this is an accepted grazing difference; with t off by one it is not.
    const CachedScene& scene = cachedScene(SceneKind::Terrain, 256);
    FrameUniforms frame{};
    tv::fillCameraUniforms(scene.info.defaultCamera, 160, 90, frame);
    const std::vector<VisibilityTexel> base = renderCpu(*scene.tree, frame);
    const std::vector<size_t> sample = spreadSample(nearEdgeHitIndices(frame, base), 60);
    TV_REQUIRE(sample.size() >= 20);

    std::vector<VisibilityTexel> accepted = base;
    std::vector<VisibilityTexel> shifted = base;
    size_t withLater = 0;
    for (size_t index : sample) {
        DecodedVisibility d = tv::unpackVisibility(base[index]);
        const uint32_t x = static_cast<uint32_t>(index % frame.width);
        const uint32_t y = static_cast<uint32_t>(index / frame.width);
        if (!injectError(Injection::SkipFirstHit, *scene.tree, frame, x, y, d))
            continue;
        accepted[index] = tv::packVisibility(d);
        if (d.hit) {
            ++withLater;
            d.t = d.t + 1.0f;
        }
        shifted[index] = tv::packVisibility(d);
    }
    TV_REQUIRE(withLater >= 10);

    const TraversalCheckResult ok = tv::checkTraversal(*scene.tree, frame, accepted.data(), 1);
    TV_CHECK_EQ(ok.mismatches, uint64_t(0));
    const TraversalCheckResult bad = tv::checkTraversal(*scene.tree, frame, shifted.data(), 1);
    TV_CHECK(bad.mismatches * 10 >= uint64_t(withLater) * 9);
}

TV_TEST(TraversalCheckWithLodSpan) {
    // Terrain 256 from 200 voxels behind its default view, 64x36 (cheap): far cells are below the
    // LOD bias (4 pixels) and merge, so the GPU-style texels carry lodLevel > 0. The CPU rays use
    // the same LodView as checkTraversal's lod span.
    VoxelTree tree(8);
    const tv::world::SceneInfo info = tv::world::buildScene(tree, SceneKind::Terrain, 256);
    Camera camera = info.defaultCamera;
    camera.position = camera.position - camera.forward() * 200.0f;
    FrameUniforms frame{};
    tv::fillCameraUniforms(camera, 64, 36, frame);
    frame.lodScale = tv::voxel::lodScale(4.0f, frame.tanHalfFovY, frame.height);
    TV_REQUIRE(frame.lodScale > 0.0f);
    const tv::voxel::LodData lod = tv::voxel::buildLod(tree);
    const tv::voxel::LodView view{lod.nodes, frame.cameraPosition, frame.lodScale, 0, lod.records};

    std::vector<VisibilityTexel> texels(static_cast<size_t>(frame.width) * frame.height);
    uint64_t lodTexels = 0;
    for (uint32_t y = 0; y < frame.height; ++y) {
        for (uint32_t x = 0; x < frame.width; ++x) {
            const tv::voxel::RayHit hit = tv::voxel::raycast(tree, tv::cameraRay(frame, x, y), kInf, &view);
            DecodedVisibility d;
            d.hit = hit.hit;
            d.voxel = hit.voxel;
            d.normal = hit.normal;
            d.steps = hit.steps;
            d.t = hit.t;
            d.lodLevel = hit.lodLevel;
            d.material = hit.attr.material;
            d.storedNormal = hit.attr.normal;
            d.lodRecord = hit.lodRecord;
            texels[static_cast<size_t>(y) * frame.width + x] = tv::packVisibility(d);
            if (hit.hit && hit.lodLevel > 0)
                ++lodTexels;
        }
    }
    TV_REQUIRE(lodTexels > 0);

    const TraversalCheckResult r = tv::checkTraversal(tree, frame, texels.data(), 1, &lod);
    TV_CHECK_EQ(r.checked, uint64_t(64 * 36));
    TV_CHECK_EQ(r.mismatches, uint64_t(0));
    TV_CHECK(r.passed());
    TV_CHECK(r.gpuHits > 0);
    TV_CHECK_EQ(r.gpuHits, r.cpuHits);

    // Corrupt the lod level of one LOD hit: the cell reported is not the cell the ray meets.
    size_t corrupted = 0;
    VisibilityTexel good{};
    for (size_t i = 0; i < texels.size(); ++i) {
        DecodedVisibility d = tv::unpackVisibility(texels[i]);
        if (!d.hit || d.lodLevel == 0)
            continue;
        corrupted = i;
        good = texels[i];
        d.lodLevel += 1;
        texels[i] = tv::packVisibility(d);
        break;
    }
    const TraversalCheckResult bad = tv::checkTraversal(tree, frame, texels.data(), 1, &lod);
    TV_CHECK(bad.mismatches >= 1);
    TV_CHECK(!bad.passed());
    TV_CHECK(!bad.firstMismatch.empty());

    // Restore that texel and corrupt its record (the surface id) instead: a mismatch too.
    texels[corrupted] = good;
    DecodedVisibility recordBad = tv::unpackVisibility(good);
    recordBad.lodRecord += 1;
    texels[corrupted] = tv::packVisibility(recordBad);
    const TraversalCheckResult badRecord = tv::checkTraversal(tree, frame, texels.data(), 1, &lod);
    TV_CHECK(!badRecord.passed());
}

TV_TEST(VisibilityLodRecordIsSurfaceId) {
    // At lodLevel > 0 the texel's w is the LodRecord index and unpack restores it (the attr
    // fields are not stored there); at level 0 w is the attribute word, as before.
    DecodedVisibility d;
    d.hit = true;
    d.voxel = ivec3{100, 200, 300};
    d.normal = ivec3{0, 0, 1};
    d.t = 7.5f;
    d.steps = 12;
    d.lodLevel = 4;
    d.lodRecord = 0x1ABCDEu;
    const VisibilityTexel texel = tv::packVisibility(d);
    TV_CHECK_EQ(texel.w, 0x1ABCDEu);
    const DecodedVisibility back = tv::unpackVisibility(texel);
    TV_CHECK(back.hit);
    TV_CHECK(back.voxel == d.voxel);
    TV_CHECK(back.normal == d.normal);
    TV_CHECK_EQ(back.lodLevel, 4u);
    TV_CHECK_EQ(back.lodRecord, 0x1ABCDEu);
    TV_CHECK_EQ(back.material, uint16_t(0));
    TV_CHECK_EQ(back.storedNormal, uint16_t(0));
    TV_CHECK(back.t == d.t);
    TV_CHECK_EQ(back.steps, 12u);

    // Level 0 keeps material | storedNormal << 16 in w, and lodRecord stays 0.
    d.lodLevel = 0;
    d.material = 6;
    d.storedNormal = 0xBEEF;
    const VisibilityTexel voxelTexel = tv::packVisibility(d);
    TV_CHECK_EQ(voxelTexel.w, 6u | (0xBEEFu << 16));
    const DecodedVisibility voxelBack = tv::unpackVisibility(voxelTexel);
    TV_CHECK_EQ(voxelBack.material, uint16_t(6));
    TV_CHECK_EQ(voxelBack.storedNormal, uint16_t(0xBEEF));
    TV_CHECK_EQ(voxelBack.lodRecord, 0u);
}
