// Tests for the denoiser and temporal-reuse checks (render/denoise): checkDenoised on synthetic
// images, and checkTemporalReuse on a small CPU-rendered scene after a sideways camera move.
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "render/camera.hpp"
#include "render/denoise.hpp"
#include "render/gpu_types.hpp"
#include "render/path_reference.hpp"
#include "render/reprojection.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"

namespace {

using tv::DecodedVisibility;
using tv::FrameUniforms;
using tv::ivec3;
using tv::PtImage;
using tv::VisibilityTexel;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

constexpr float kNaNf = std::numeric_limits<float>::quiet_NaN();

// A reference image of varied colours, 16 x 8 pixels.
PtImage makeReference(std::vector<vec3>& pixels) {
    PtImage img;
    img.width = 16;
    img.height = 8;
    img.samples = 1;
    pixels.clear();
    for (uint32_t i = 0; i < 16 * 8; ++i) {
        const float k = static_cast<float>(i % 5);
        pixels.push_back(vec3(0.3f + 0.1f * k, 0.4f, 0.5f));
    }
    img.mean = pixels;
    img.lumSecondMoment.assign(pixels.size(), 0.0f);
    return img;
}

// Zero-mean noise: alternating sign over the pixel index (an even pixel count gives exactly
// zero mean per channel).
float noiseSign(size_t i) { return (i % 2 == 0) ? 0.2f : -0.2f; }

std::vector<vec3> addNoise(const std::vector<vec3>& ref, float scale) {
    std::vector<vec3> out;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float e = scale * noiseSign(i);
        out.push_back(ref[i] + vec3(e, e, e));
    }
    return out;
}

TV_TEST(denoise_check_identical_images_pass) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const tv::DenoiseCheckResult r = tv::checkDenoised(img, ref, ref);
    TV_CHECK(r.passed());
    TV_CHECK(r.rmseRaw == 0.0);
    TV_CHECK(r.rmseDenoised == 0.0);
    TV_CHECK_EQ(r.nonFinite, 0u);
    TV_CHECK(r.failure.empty());
}

TV_TEST(denoise_check_half_noise_passes) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const std::vector<vec3> raw = addNoise(ref, 1.0f);
    const std::vector<vec3> denoised = addNoise(ref, 0.5f);
    const tv::DenoiseCheckResult r = tv::checkDenoised(img, raw, denoised);
    TV_CHECK(r.rmseRaw > 0.0);
    TV_CHECK(std::fabs(r.rmseDenoised - 0.5 * r.rmseRaw) < 1e-6 * r.rmseRaw);
    TV_CHECK(r.passed());
    TV_CHECK(r.failure.empty());
}

TV_TEST(denoise_check_bias_fails) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const std::vector<vec3> raw = addNoise(ref, 1.0f);
    std::vector<vec3> denoised;
    for (const vec3& v : ref)
        denoised.push_back(v * 1.05f); // 5% too bright, noise-free
    const tv::DenoiseCheckResult r = tv::checkDenoised(img, raw, denoised);
    TV_CHECK(std::fabs(r.bias[0] - 0.05) < 1e-4);
    TV_CHECK(!r.passed());
    TV_CHECK(!r.failure.empty());
}

TV_TEST(denoise_check_ratio_limit) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const std::vector<vec3> raw = addNoise(ref, 1.0f);
    const std::vector<vec3> denoised = addNoise(ref, 0.85f); // rmse ratio 0.85
    const tv::DenoiseCheckResult loose = tv::checkDenoised(img, raw, denoised, 0.9);
    TV_CHECK(std::fabs(loose.rmseDenoised / loose.rmseRaw - 0.85) < 1e-6);
    TV_CHECK(loose.ratioLimit == 0.9);
    TV_CHECK(loose.passed());
    TV_CHECK(loose.failure.empty());
    const tv::DenoiseCheckResult strict = tv::checkDenoised(img, raw, denoised, 0.6);
    TV_CHECK(strict.ratioLimit == 0.6);
    TV_CHECK(!strict.passed());
    TV_CHECK(strict.failure.find("0.6") != std::string::npos);
}

TV_TEST(denoise_check_nan_fails) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const std::vector<vec3> raw = addNoise(ref, 1.0f);
    std::vector<vec3> denoised = addNoise(ref, 0.5f);
    denoised[5].y = kNaNf;
    const tv::DenoiseCheckResult r = tv::checkDenoised(img, raw, denoised);
    TV_CHECK_EQ(r.nonFinite, 1u);
    TV_CHECK(!r.passed());
    TV_CHECK(!r.failure.empty());
}

TV_TEST(denoise_check_noisier_than_raw_fails) {
    std::vector<vec3> ref;
    const PtImage img = makeReference(ref);
    const std::vector<vec3> raw = addNoise(ref, 1.0f);
    const std::vector<vec3> denoised = addNoise(ref, 2.0f);
    const tv::DenoiseCheckResult r = tv::checkDenoised(img, raw, denoised);
    TV_CHECK(r.rmseDenoised > r.rmseRaw);
    TV_CHECK(!r.passed());
    TV_CHECK(!r.failure.empty());
}

// --- Temporal reuse -------------------------------------------------------------------------

// Frame uniforms of a camera for a width x height render (no jitter).
FrameUniforms makeFrame(const tv::Camera& camera, uint32_t width, uint32_t height, int32_t extent) {
    FrameUniforms f{};
    tv::fillCameraUniforms(camera, width, height, f);
    f.extent = static_cast<uint32_t>(extent);
    return f;
}

std::vector<VisibilityTexel> renderVisibility(const VoxelTree& tree, const FrameUniforms& frame) {
    std::vector<VisibilityTexel> texels;
    texels.reserve(static_cast<size_t>(frame.width) * frame.height);
    for (uint32_t y = 0; y < frame.height; ++y) {
        for (uint32_t x = 0; x < frame.width; ++x) {
            const tv::voxel::RayHit hit =
                tv::voxel::raycast(tree, tv::cameraRay(frame, x, y), std::numeric_limits<float>::infinity());
            DecodedVisibility d;
            d.hit = hit.hit;
            d.voxel = hit.voxel;
            d.normal = hit.normal;
            d.steps = hit.steps;
            d.t = hit.t;
            d.material = hit.attr.material;
            d.storedNormal = hit.attr.normal;
            texels.push_back(tv::packVisibility(d));
        }
    }
    return texels;
}

// Independent expectation: is the surface point p (seen by `cur`) inside `prev`'s image, front
// facing to the previous camera, and unoccluded from it? Uses its own projection formula and
// samples the segment in steps of 0.05 voxels, so it shares no code with the checker.
bool expectVisibleBefore(const VoxelTree& tree, const FrameUniforms& prev, vec3 p, ivec3 normal) {
    const vec3 nf{static_cast<float>(normal.x), static_cast<float>(normal.y),
                  static_cast<float>(normal.z)};
    const vec3 v = p - prev.cameraPosition;
    const float z = dot(v, prev.cameraForward);
    if (!(z > 1e-4f))
        return false;
    const float ndcX = dot(v, prev.cameraRight) / (z * prev.tanHalfFovY * prev.aspect);
    const float ndcY = dot(v, prev.cameraUp) / (z * prev.tanHalfFovY);
    const float x = (ndcX + 1.0f) * 0.5f * static_cast<float>(prev.width) - 0.5f;
    const float y = (1.0f - ndcY) * 0.5f * static_cast<float>(prev.height) - 0.5f;
    // Inside the previous frame: -0.5 <= x < width - 0.5 (the half-pixel band counts).
    const float maxX = static_cast<float>(prev.width) - 0.5f;
    const float maxY = static_cast<float>(prev.height) - 0.5f;
    if (!(x >= -0.5f && x < maxX && y >= -0.5f && y < maxY))
        return false;
    if (!(dot(prev.cameraPosition - p, nf) > 0.0f))
        return false;

    const vec3 d = p - prev.cameraPosition;
    const float len = std::sqrt(dot(d, d));
    const float margin = 0.1f; // do not sample the surface itself
    for (float s = 0.0f; s < len - margin; s += 0.05f) {
        const vec3 q = prev.cameraPosition + d * (s / len);
        const ivec3 cell{static_cast<int32_t>(std::floor(q.x)), static_cast<int32_t>(std::floor(q.y)),
                         static_cast<int32_t>(std::floor(q.z))};
        if (tree.isSolid(cell))
            return false;
    }
    return true;
}

// Floor at y in [0, 1) and a box occluder; a 64 x 64 floor in a rootLevel 5 tree.
void buildScene(VoxelTree& tree) {
    const VoxelAttr floorAttr{1, 0};
    const VoxelAttr boxAttr{2, 0};
    tree.fillBox(ivec3{0, 0, 0}, ivec3{64, 1, 64}, floorAttr);
    tree.fillBox(ivec3{24, 1, 24}, ivec3{28, 5, 28}, boxAttr);
}

constexpr uint32_t kWidth = 64;
constexpr uint32_t kHeight = 36;
constexpr uint32_t kSingleW = 1;

struct Scene {
    VoxelTree tree{5};
    FrameUniforms prev{};
    FrameUniforms cur{};
    std::vector<VisibilityTexel> texels;
    std::vector<float> historyN; // per pixel, filled by the test
    std::vector<bool> expected;  // expected visibleBefore per pixel (hit pixels only)
    uint64_t expectedVisible = 0;
    uint64_t expectedNotVisible = 0;
};

// Camera A looks at the box from the front; camera B has moved 4 voxels sideways, which
// reveals floor behind the box and brings new floor into view.
void setupScene(Scene& s) {
    buildScene(s.tree);
    tv::Camera a;
    a.position = vec3(26.0f, 7.0f, 6.0f);
    a.yaw = 0.0f;
    a.pitch = -0.35f;
    tv::Camera b = a;
    b.position = vec3(30.0f, 7.0f, 6.0f);
    s.prev = makeFrame(a, kWidth, kHeight, s.tree.extent());
    s.cur = makeFrame(b, kWidth, kHeight, s.tree.extent());
    s.texels = renderVisibility(s.tree, s.cur);

    const size_t n = static_cast<size_t>(kWidth) * kHeight;
    s.historyN.assign(n, 0.0f);
    s.expected.assign(n, false);
    for (uint32_t py = 0; py < kHeight; ++py) {
        for (uint32_t px = 0; px < kWidth; ++px) {
            const size_t i = static_cast<size_t>(py) * kWidth + px;
            const DecodedVisibility d = tv::unpackVisibility(s.texels[i]);
            if (!d.hit || d.normal == ivec3{0, 0, 0})
                continue;
            const tv::voxel::Ray ray = tv::cameraRay(s.cur, px, py);
            const vec3 p = ray.origin + ray.direction * d.t;
            const bool visible = expectVisibleBefore(s.tree, s.prev, p, d.normal);
            s.expected[i] = visible;
            if (visible)
                ++s.expectedVisible;
            else
                ++s.expectedNotVisible;
            s.historyN[i] = visible ? 17.0f : 1.0f;
        }
    }
}

TV_TEST(temporal_reuse_correct_counts_pass) {
    Scene s;
    setupScene(s);
    TV_REQUIRE(s.expectedVisible > 0);
    TV_REQUIRE(s.expectedNotVisible > 0); // the move must reveal something
    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(s.tree, s.prev, s.cur, s.texels.data(), s.historyN.data());
    TV_CHECK_EQ(r.visibleBefore, s.expectedVisible);
    TV_CHECK_EQ(r.notVisibleBefore, s.expectedNotVisible);
    TV_CHECK_EQ(r.retained, s.expectedVisible);
    TV_CHECK_EQ(r.reset, s.expectedNotVisible);
    TV_CHECK(r.passed());
}

TV_TEST(temporal_reuse_count_on_disoccluded_pixels_fails) {
    Scene s;
    setupScene(s);
    TV_REQUIRE(s.expectedNotVisible > 0);
    // Claim full history on every disoccluded pixel.
    for (size_t i = 0; i < s.expected.size(); ++i) {
        const DecodedVisibility d = tv::unpackVisibility(s.texels[i]);
        if (d.hit && d.normal != ivec3{0, 0, 0} && !s.expected[i])
            s.historyN[i] = 17.0f;
    }
    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(s.tree, s.prev, s.cur, s.texels.data(), s.historyN.data());
    TV_CHECK(!r.passed());
    TV_CHECK(r.resetFraction() < 0.95);
}

// --- Classification of single hit pixels ------------------------------------------------------

// A 1 x 36 frame where only row 18 hits (normal `normal`, distance t). The reprojection tolerance
// stays at kReprojectDistance (1.5 voxels) for surfaces a few voxels away.
constexpr uint32_t kSingleRows = 36;
constexpr uint32_t kSingleRow = 18;

std::vector<VisibilityTexel> singleHit(ivec3 normal, float t) {
    std::vector<VisibilityTexel> texels;
    for (uint32_t y = 0; y < kSingleRows; ++y) {
        DecodedVisibility d{};
        if (y == kSingleRow) {
            d.hit = true;
            d.normal = normal;
            d.t = t;
        }
        texels.push_back(tv::packVisibility(d));
    }
    return texels;
}

// Camera nearly looking straight down at the floor top (y = 1) below (32, 7, 32).
tv::Camera overheadCamera() {
    tv::Camera c;
    c.position = vec3(32.0f, 7.0f, 32.0f);
    c.yaw = 0.0f;
    c.pitch = -1.5f;
    return c;
}

// Distance t along the centre ray of row kSingleRow to the floor top at y = 1.
float floorDistance(const FrameUniforms& cur) {
    const tv::voxel::Ray ray = tv::cameraRay(cur, 0, kSingleRow);
    return (1.0f - ray.origin.y) / ray.direction.y;
}

TV_TEST(temporal_reuse_probe_hit_within_tol_is_ambiguous) {
    VoxelTree tree(5);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{64, 1, 64}, VoxelAttr{1, 0});
    // A block on the floor around P: the probe ray from the previous camera enters it at its
    // top face, about 1 voxel from P.
    tree.fillBox(ivec3{28, 1, 28}, ivec3{36, 2, 36}, VoxelAttr{2, 0});
    const FrameUniforms cur = makeFrame(overheadCamera(), kSingleW, kSingleRows, tree.extent());
    const FrameUniforms prev = cur;
    const std::vector<VisibilityTexel> texels = singleHit(ivec3{0, 1, 0}, floorDistance(cur));
    std::vector<float> historyN(kSingleRows, 0.0f);
    historyN[kSingleRow] = 17.0f;

    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(tree, prev, cur, texels.data(), historyN.data());
    TV_CHECK_EQ(r.hitPixels, uint64_t{1});
    TV_CHECK_EQ(r.ambiguous, uint64_t{1});
    TV_CHECK_EQ(r.notVisibleBefore, uint64_t{0}); // not occluded
    TV_CHECK_EQ(r.visibleBefore, uint64_t{0});    // excluded from both
    TV_CHECK_EQ(r.reset, uint64_t{0});
}

TV_TEST(temporal_reuse_probe_hit_beyond_tol_is_occluded) {
    VoxelTree tree(5);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{64, 1, 64}, VoxelAttr{1, 0});
    // A slab 4 voxels above the floor: the probe hits it about 4 voxels from P, beyond tol.
    tree.fillBox(ivec3{28, 4, 28}, ivec3{36, 5, 36}, VoxelAttr{2, 0});
    const FrameUniforms cur = makeFrame(overheadCamera(), kSingleW, kSingleRows, tree.extent());
    const FrameUniforms prev = cur;
    const std::vector<VisibilityTexel> texels = singleHit(ivec3{0, 1, 0}, floorDistance(cur));
    std::vector<float> historyN(kSingleRows, 1.0f);

    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(tree, prev, cur, texels.data(), historyN.data());
    TV_CHECK_EQ(r.ambiguous, uint64_t{0});
    TV_CHECK_EQ(r.visibleBefore, uint64_t{0});
    TV_CHECK_EQ(r.notVisibleBefore, uint64_t{1});
    TV_CHECK_EQ(r.reset, uint64_t{1}); // n = 1 after the reset
}

TV_TEST(temporal_reuse_half_pixel_band_is_visible) {
    VoxelTree tree(5);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{64, 1, 64}, VoxelAttr{1, 0});
    tv::Camera a;
    a.position = vec3(32.0f, 7.0f, 20.0f);
    a.yaw = 0.0f;
    a.pitch = -0.35f;
    const FrameUniforms cur = makeFrame(a, 1, 1, tree.extent());
    const std::vector<VisibilityTexel> texels = renderVisibility(tree, cur);
    const DecodedVisibility d = tv::unpackVisibility(texels[0]);
    TV_REQUIRE(d.hit);

    // Move the previous camera sideways so the centre point lands at x = -0.25 in the previous
    // frame: inside the half-pixel band, outside the image proper. With a 1 x 1 frame (aspect 1),
    // x = -s / (z tanHalfFovY) / 2 - 0.5 + 0.5 for lateral offset s, z the depth of P.
    const tv::voxel::Ray ray = tv::cameraRay(cur, 0, 0);
    const vec3 p = ray.origin + ray.direction * d.t;
    const float z = dot(p - cur.cameraPosition, cur.cameraForward);
    const float tanHalf = std::tan(0.5f * a.verticalFov);
    tv::Camera b = a;
    b.position = a.position + a.right() * (0.5f * z * tanHalf);
    const FrameUniforms prev = makeFrame(b, 1, 1, tree.extent());
    tv::vec2 q{};
    TV_REQUIRE(tv::projectToPixel(prev, p, q));
    TV_REQUIRE(q.x >= -0.5f && q.x < 0.0f);

    std::vector<float> historyN(1, 17.0f);
    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(tree, prev, cur, texels.data(), historyN.data());
    TV_CHECK_EQ(r.hitPixels, uint64_t{1});
    TV_CHECK_EQ(r.visibleBefore, uint64_t{1});
    TV_CHECK_EQ(r.retained, uint64_t{1});
    TV_CHECK_EQ(r.notVisibleBefore, uint64_t{0});
    TV_CHECK_EQ(r.ambiguous, uint64_t{0});
}

TV_TEST(temporal_reuse_reset_on_retained_pixels_fails) {
    Scene s;
    setupScene(s);
    // Reset every other visible pixel (n = 1) as if the history had been thrown away.
    uint64_t toggled = 0;
    for (size_t i = 0; i < s.expected.size(); ++i) {
        if (s.expected[i] && (toggled++ % 2 == 0))
            s.historyN[i] = 1.0f;
    }
    const tv::TemporalCheckResult r =
        tv::checkTemporalReuse(s.tree, s.prev, s.cur, s.texels.data(), s.historyN.data());
    TV_CHECK(r.retainedFraction() < 0.97);
    TV_CHECK(!r.passed());
}

} // namespace
