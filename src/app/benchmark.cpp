// M14a benchmark suite: see benchmark.hpp for the timeline, the measurements, the edit-latency definition and
// the JSON schema.
#include "app/benchmark.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

#include "content/json.hpp"
#include "core/log.hpp"
#include "core/math.hpp"
#include "gpu/context.hpp"
#include "gpu/profiler.hpp"
#include "render/voxel_renderer.hpp"
#include "voxel/raycast.hpp"
#include "voxel/world.hpp"
#include "world/scenes.hpp"

#ifndef TV_GIT_DESCRIBE
#define TV_GIT_DESCRIBE "unknown"
#endif
#ifndef TV_BUILD_TYPE
#define TV_BUILD_TYPE "unknown"
#endif
#ifndef TV_BENCH_CONTENT_DIR
#define TV_BENCH_CONTENT_DIR "tests/data/content"
#endif

namespace tv::bench {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kMiB = 1024.0 * 1024.0;
constexpr uint32_t kEditCooldown = 4;       // frames between an edit trial's visible frame and the next trial
constexpr uint32_t kEditMaxWait = 120;      // frames an edit may take to become visible (else the trial fails)
constexpr uint32_t kEditFirstTrial = 4;     // frames after the warm-up before the first trial
constexpr uint32_t kEditMaxRadius = 48;
constexpr float kAltReferenceSize = 4096.0f; // Scenario::altVoxels: altitudes are voxels at this scene size

} // namespace

enum class PathMode { Offset, Ground, Orbit };

// A keyframe, evenly spaced in time. Offset: position = start + (x, y, z) * sceneSize, yaw/pitch = start +
// (yaw, pitch) degrees. Ground: x, z as Offset; y = altitude above the ground (a fraction of sceneSize, or
// voxels at a 4096 voxel scene, scaled with the scene size, if Scenario::altVoxels); yaw as Offset; pitch absolute (degrees). Orbit: yaw = azimuth about the centre
// (degrees), y = height offset (fraction of sceneSize), pitch as Offset, x and z unused.
struct PathKey {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    float yaw = 0.0f, pitch = 0.0f;
};

struct Scenario {
    const char* name;
    const char* description;
    PathMode mode;
    bool altVoxels;          // Ground: y is in voxels
    float orbitDistance;     // Orbit: distance (fraction of sceneSize) from the camera to the orbit centre
    std::vector<PathKey> keys;
    uint32_t renderW, renderH; // default render size (the paper floor: 720p; unique_4m: 4K)
    bool edit;
};

static const std::vector<Scenario>& table() {
    static const std::vector<Scenario> scenarios = {
        {"terrain_large",
         "streamed terrain (--bench-terrain-size, default 16384 voxels = 41 m square), low flight over half of it", PathMode::Ground, false, 0.0f,
         {{0.00f, 0.045f, 0.00f, 0.0f, -30.0f},
          {0.04f, 0.040f, 0.12f, 12.0f, -22.0f},
          {-0.03f, 0.050f, 0.25f, -10.0f, -28.0f},
          {0.02f, 0.040f, 0.38f, 6.0f, -20.0f},
          {0.00f, 0.045f, 0.50f, 0.0f, -30.0f}},
         1280, 720, false},
        {"models_400",
         "the five Procibattle models (car, excavator, tree, shop, street light) at 400 voxels/m, streamed",
         PathMode::Offset, false, 0.0f,
         {{0.00f, 0.00f, 0.00f, 0.0f, 0.0f},
          {0.05f, 0.01f, 0.03f, -12.0f, 0.0f},
          {0.10f, 0.00f, 0.05f, -22.0f, 0.0f},
          {0.00f, 0.02f, 0.02f, 6.0f, 0.0f},
          {-0.08f, 0.01f, 0.03f, 18.0f, 0.0f}},
         1280, 720, false},
        {"unique_4m",
         "terrain at 2.5 mm seen from 4-5 m above the ground, looking down at 45 degrees: the unique-voxel scene (>= 4 M)",
         PathMode::Ground, true, 0.0f,
         {{0.000f, 1800.0f, 0.00f, 0.0f, -45.0f},
          {0.004f, 1700.0f, 0.01f, 8.0f, -42.0f},
          {-0.004f, 1900.0f, 0.02f, -8.0f, -45.0f}},
         3840, 2160, false},
        {"materials",
         "the specular materials row (metals, glossy, glass) on a checkered ground, orbit", PathMode::Orbit, false,
         0.643f,
         {{0.0f, 0.00f, 0.0f, -35.0f, 0.0f},
          {0.0f, 0.02f, 0.0f, -12.0f, -2.0f},
          {0.0f, 0.00f, 0.0f, 12.0f, 0.0f},
          {0.0f, 0.02f, 0.0f, 35.0f, -2.0f}},
         1280, 720, false},
        {"water", "terrain flooded to 0.19 of its size (islands) with a moving hull (waves), resident",
         PathMode::Offset, false, 0.0f,
         {{0.00f, 0.00f, 0.00f, 0.0f, 0.0f},
          {0.04f, -0.01f, 0.04f, 8.0f, 0.0f},
          {-0.04f, -0.01f, 0.06f, -8.0f, 0.0f}},
         1280, 720, false},
        {"objects", "terrain with 24 moving voxel objects (rigid transforms, instanced), resident",
         PathMode::Offset, false, 0.0f,
         {{0.00f, 0.00f, 0.00f, 0.0f, 0.0f},
          {0.04f, -0.01f, 0.04f, 8.0f, 0.0f},
          {-0.04f, -0.01f, 0.06f, -8.0f, 0.0f}},
         1280, 720, false},
        {"edit", "edit latency: 10 k-voxel sphere carves on a resident terrain, still camera", PathMode::Offset,
         false, 0.0f,
         {{0.0f, 0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f}}, 1280, 720, true},
    };
    return scenarios;
}

static const Scenario* find(const std::string& name) {
    for (const Scenario& s : table())
        if (name == s.name) return &s;
    return nullptr;
}

namespace {

// Catmull-Rom through evenly spaced keys (end keys repeated), u in [0, 1].
PathKey samplePath(const std::vector<PathKey>& keys, float u) {
    const size_t n = keys.size();
    if (n == 1) return keys[0];
    const float s = std::clamp(u, 0.0f, 1.0f) * static_cast<float>(n - 1);
    const size_t i = std::min(static_cast<size_t>(s), n - 2);
    const float f = s - static_cast<float>(i);
    auto at = [&](ptrdiff_t k) { return keys[static_cast<size_t>(std::clamp<ptrdiff_t>(k, 0, static_cast<ptrdiff_t>(n) - 1))]; };
    const PathKey p0 = at(static_cast<ptrdiff_t>(i) - 1), p1 = at(static_cast<ptrdiff_t>(i)),
                  p2 = at(static_cast<ptrdiff_t>(i) + 1), p3 = at(static_cast<ptrdiff_t>(i) + 2);
    auto cr = [&](float a, float b, float c, float d) {
        const float f2 = f * f, f3 = f2 * f;
        return 0.5f * ((2.0f * b) + (-a + c) * f + (2.0f * a - 5.0f * b + 4.0f * c - d) * f2 +
                       (-a + 3.0f * b - 3.0f * c + d) * f3);
    };
    PathKey out;
    out.x = cr(p0.x, p1.x, p2.x, p3.x);
    out.y = cr(p0.y, p1.y, p2.y, p3.y);
    out.z = cr(p0.z, p1.z, p2.z, p3.z);
    out.yaw = cr(p0.yaw, p1.yaw, p2.yaw, p3.yaw);
    out.pitch = cr(p0.pitch, p1.pitch, p2.pitch, p3.pitch);
    return out;
}

struct Stat {
    double mean = 0.0, median = 0.0, p95 = 0.0, p99 = 0.0, min = 0.0, max = 0.0;
};

double percentile(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double pos = p * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double f = pos - static_cast<double>(lo);
    return sorted[lo] * (1.0 - f) + sorted[hi] * f;
}

Stat statOf(std::vector<double> v) {
    Stat s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    std::sort(v.begin(), v.end());
    s.mean = sum / static_cast<double>(v.size());
    s.median = percentile(v, 0.5);
    s.p95 = percentile(v, 0.95);
    s.p99 = percentile(v, 0.99);
    s.min = v.front();
    s.max = v.back();
    return s;
}

struct FrameRecord {
    double frameMs = 0.0, cpuMs = 0.0, gpuMs = 0.0;
    std::vector<float> passes; // by pass index
    bool gpuValid = false;
    bool statsValid = false;
    uint32_t unique = 0, hits = 0, maxSteps = 0, hashOverflow = 0;
    double avgSteps = 0.0;
    double sceneMiB = 0.0, allocReservedMiB = 0.0, allocUsedMiB = 0.0, commitMs = 0.0;
    float cam[5] = {};
    uint32_t streamPending = 0;
    double streamRetainedMiB = 0.0;
    uint64_t streamGenerated = 0;
    double streamGpuMiB = 0.0, streamBudgetMiB = 0.0;
    bool streamLimited = false;
    uint32_t streamCoarsened = 0, streamDropped = 0;
    bool hardware = false;
    bool recorded = false;
};

struct EditTrial {
    bool blocking = false;
    uint32_t radius = 0;
    uint64_t voxels = 0;
    uint64_t frameApplied = 0;
    bool applied = false;
    bool visible = false;
    uint32_t latencyFrames = 0;
    double latencyMs = 0.0;
    double commitMs = 0.0, updateMs = 0.0;
    uint32_t chunksRebuilt = 0;
    uint64_t bytes = 0;         // the edit's own uploads (the pool compaction's are counted apart)
    uint64_t compactBytes = 0;  // M14d: bytes of pool compaction uploaded by the trial's commits
    double compactMs = 0.0;     // ... and the commits' CPU time spent on it (not in commitMs)
    bool noSurface = false;
};

struct Target {
    std::string name;
    double value = 0.0;
    double limit = 0.0;
    std::string op; // ">=" or "<="
    std::string status; // PASS, FAIL, n/a
    std::string note;
};

struct Summary {
    Stat frame, cpu, gpu;
    double fpsMedian = 0.0, fpsMean = 0.0;
    std::vector<std::pair<std::string, Stat>> passes;
    Stat unique, hits, avgSteps;
    double hitFractionMedian = 0.0;
    uint32_t maxSteps = 0;
    double sceneMiB = 0.0, allocReservedMiB = 0.0, allocUsedMiB = 0.0;
    uint32_t streamPendingMax = 0;
    double streamRetainedMiBMax = 0.0;
    uint64_t streamGenerated = 0;
    double streamGpuMiBMax = 0.0, streamBudgetMiB = 0.0;
    uint32_t streamLimitedFrames = 0, streamCoarsenedMax = 0, streamDroppedMax = 0;
    std::vector<Target> targets;
    double editFramesMax = 0.0, editMsMedian = 0.0;
};

} // namespace

struct Run::Impl {
    const Scenario* scenario = nullptr;
    AppOptions options;
    uint32_t framesInFlight = 2;
    uint32_t warmup = 16;
    uint32_t pathFrames = 0;
    std::vector<Camera> cameras; // pathFrames entries
    Camera start;
    uint32_t sceneSize = 0;
    std::string description;
    bool streamed = false;
    double gpuSceneMiB = 0.0;

    std::vector<std::string> passNames;
    std::vector<FrameRecord> records; // index = frame - warmup
    uint64_t lastMeasured = UINT64_MAX; // the last recorded frame
    uint64_t endFrame = 0;              // edit scenario: frames rendered in total (0 = not known yet)

    // Edit trials.
    EditTrial trials[kEditTrials];
    uint32_t trialIndex = 0;
    bool waiting = false;
    bool visiblePending = false;
    uint64_t visibleFrame = 0;
    uint64_t nextTrialFrame = 0;
    std::chrono::steady_clock::time_point editTime;
    bool editFailed = false;
    double frameCommitMs = 0.0; // this frame's commit + GPU scene update (CPU)

    Summary summary;
    bool summarized = false;
    uint32_t renderW = 0, renderH = 0;

    uint32_t passIndex(const std::string& name) {
        for (size_t i = 0; i < passNames.size(); ++i)
            if (passNames[i] == name) return static_cast<uint32_t>(i);
        passNames.push_back(name);
        for (FrameRecord& r : records) r.passes.resize(passNames.size(), 0.0f);
        return static_cast<uint32_t>(passNames.size() - 1);
    }
};

Run::Run(const Scenario& scenario, const AppOptions& options, uint32_t framesInFlight)
    : m_impl(std::make_unique<Impl>()) {
    m_impl->scenario = &scenario;
    m_impl->options = options;
    m_impl->framesInFlight = framesInFlight;
    m_impl->warmup = options.benchWarmup;
    m_impl->pathFrames = scenario.edit ? 1u : std::max(1u, options.benchFrames);
    m_impl->renderW = options.renderWidth;
    m_impl->renderH = options.renderHeight;
    m_frameLimit = scenario.edit ? 0 : static_cast<uint64_t>(m_impl->warmup) + m_impl->pathFrames + framesInFlight;
    if (!scenario.edit) m_impl->records.resize(m_impl->pathFrames);
    m_impl->lastMeasured = scenario.edit ? UINT64_MAX : m_impl->warmup + m_impl->pathFrames - 1;
    m_impl->nextTrialFrame = static_cast<uint64_t>(m_impl->warmup) + kEditFirstTrial;
}

Run::~Run() = default;

const char* Run::name() const { return m_impl->scenario->name; }

bool Run::editScenario() const { return m_impl->scenario->edit; }

void Run::begin(Camera& camera, uint32_t sceneSize, GroundFn ground) {
    Impl& d = *m_impl;
    const Scenario& sc = *d.scenario;
    d.sceneSize = sceneSize;
    d.start = camera;
    const float size = static_cast<float>(sceneSize);
    d.cameras.assign(d.pathFrames, camera);

    // Orbit: the centre is on the start camera's forward ray.
    const vec3 centre = camera.position + camera.forward() * (sc.orbitDistance * size);
    std::vector<float> groundY(d.pathFrames, camera.position.y);
    std::vector<bool> haveGround(d.pathFrames, false);
    for (uint32_t i = 0; i < d.pathFrames; ++i) {
        const float u = d.pathFrames > 1 ? static_cast<float>(i) / static_cast<float>(d.pathFrames - 1) : 0.0f;
        const PathKey k = samplePath(sc.keys, u);
        Camera c = camera;
        switch (sc.mode) {
        case PathMode::Offset:
            c.position = camera.position + vec3(k.x * size, k.y * size, k.z * size);
            c.yaw = camera.yaw + static_cast<float>(k.yaw * kDegToRad);
            c.pitch = camera.pitch + static_cast<float>(k.pitch * kDegToRad);
            break;
        case PathMode::Ground:
            c.position = vec3(camera.position.x + k.x * size, camera.position.y, camera.position.z + k.z * size);
            c.yaw = camera.yaw + static_cast<float>(k.yaw * kDegToRad);
            c.pitch = static_cast<float>(k.pitch * kDegToRad);
            if (ground) {
                int32_t top = 0;
                if (ground(static_cast<int32_t>(std::floor(c.position.x)), static_cast<int32_t>(std::floor(c.position.z)),
                           top)) {
                    groundY[i] = static_cast<float>(top);
                    haveGround[i] = true;
                }
            }
            break;
        case PathMode::Orbit: {
            const float az = static_cast<float>(k.yaw * kDegToRad);
            const vec3 off = camera.position - centre;
            c.position = vec3(centre.x + off.x * std::cos(az) + off.z * std::sin(az), camera.position.y + k.y * size,
                              centre.z - off.x * std::sin(az) + off.z * std::cos(az));
            c.yaw = camera.yaw + az;
            c.pitch = camera.pitch + static_cast<float>(k.pitch * kDegToRad);
            break;
        }
        }
        d.cameras[i] = c;
    }
    if (sc.mode == PathMode::Ground) {
        // The ground heights are conservative (chunk-column content ranges) and step from column to column:
        // smooth them along the path (moving average over +-15 frames) so the altitude is steady.
        const int w = 15;
        for (uint32_t i = 0; i < d.pathFrames; ++i) {
            double sum = 0.0;
            int count = 0;
            for (int j = -w; j <= w; ++j) {
                const int64_t idx = static_cast<int64_t>(i) + j;
                if (idx < 0 || idx >= static_cast<int64_t>(d.pathFrames) || !haveGround[static_cast<size_t>(idx)]) continue;
                sum += groundY[static_cast<size_t>(idx)];
                ++count;
            }
            const float u = d.pathFrames > 1 ? static_cast<float>(i) / static_cast<float>(d.pathFrames - 1) : 0.0f;
            const PathKey k = samplePath(sc.keys, u);
            const float alt = sc.altVoxels ? k.y * size / kAltReferenceSize : k.y * size;
            if (count > 0) d.cameras[i].position.y = static_cast<float>(sum / count) + alt;
            else d.cameras[i].position.y = camera.position.y + alt;
        }
    }
    camera = d.cameras[0];
    d.start = camera;
}

void Run::setSceneInfo(const std::string& description, bool streamed, double gpuSceneMiB) {
    m_impl->description = description;
    m_impl->streamed = streamed;
    m_impl->gpuSceneMiB = gpuSceneMiB;
}

bool Run::finished(uint64_t nextFrame) const {
    const Impl& d = *m_impl;
    if (m_frameLimit != 0) return nextFrame >= m_frameLimit;
    return d.endFrame != 0 && nextFrame >= d.endFrame;
}

bool Run::lastFrame(uint64_t frame) const {
    const Impl& d = *m_impl;
    if (m_frameLimit != 0) return frame + 1 == m_frameLimit;
    return d.endFrame != 0 && frame + 1 == d.endFrame;
}

void Run::applyCamera(uint64_t frame, Camera& camera) const {
    const Impl& d = *m_impl;
    if (d.cameras.empty()) return;
    const uint64_t i = frame < d.warmup ? 0 : std::min<uint64_t>(frame - d.warmup, d.cameras.size() - 1);
    camera = d.cameras[static_cast<size_t>(i)];
}

namespace {

// The screen-centre-ish aim points of the edit trials (normalised device coordinates, y up).
constexpr float kAim[kEditTrials][2] = {{0.0f, -0.1f}, {-0.6f, -0.4f}, {0.6f, -0.4f}, {0.0f, -0.8f}};

voxel::Ray screenRay(const Camera& camera, float nx, float ny, float aspect) {
    const float tanHalf = std::tan(camera.verticalFov * 0.5f);
    const vec3 dir = camera.forward() + camera.right() * (nx * tanHalf * aspect) + camera.up() * (ny * tanHalf);
    return voxel::Ray{camera.position, normalize(dir)};
}

// Solid voxels of the world inside the sphere (centre, radius).
uint64_t solidInSphere(const voxel::World& world, vec3 c, float r) {
    const int32_t x0 = static_cast<int32_t>(std::floor(c.x - r)), x1 = static_cast<int32_t>(std::ceil(c.x + r));
    const int32_t y0 = static_cast<int32_t>(std::floor(c.y - r)), y1 = static_cast<int32_t>(std::ceil(c.y + r));
    const int32_t z0 = static_cast<int32_t>(std::floor(c.z - r)), z1 = static_cast<int32_t>(std::ceil(c.z + r));
    uint64_t count = 0;
    for (int32_t z = z0; z <= z1; ++z)
        for (int32_t y = y0; y <= y1; ++y)
            for (int32_t x = x0; x <= x1; ++x) {
                const vec3 p(static_cast<float>(x) + 0.5f - c.x, static_cast<float>(y) + 0.5f - c.y,
                             static_cast<float>(z) + 0.5f - c.z);
                if (p.x * p.x + p.y * p.y + p.z * p.z > r * r) continue;
                if (world.get(ivec3(x, y, z)).has_value()) ++count;
            }
    return count;
}

} // namespace

void Run::beforeCommit(uint64_t frame, voxel::World& world, const Camera& camera, float aspect,
                       voxel::CommitOptions& options) {
    Impl& d = *m_impl;
    if (!d.scenario->edit || d.waiting || d.trialIndex >= kEditTrials || frame < d.nextTrialFrame) return;
    EditTrial& t = d.trials[d.trialIndex];
    t.blocking = d.trialIndex == kEditTrials - 1;
    t.frameApplied = frame;
    const voxel::Ray ray = screenRay(camera, kAim[d.trialIndex][0], kAim[d.trialIndex][1], aspect);
    const voxel::RayHit hit = voxel::raycast(world.view(), ray, std::numeric_limits<float>::infinity(), nullptr);
    if (!hit.hit) {
        TV_LOG_ERROR("benchmark edit: trial %u: the aim ray meets no surface", d.trialIndex);
        t.noSurface = true;
        d.editFailed = true;
        ++d.trialIndex;
        d.nextTrialFrame = frame + kEditCooldown;
        if (d.trialIndex == kEditTrials) {
            d.lastMeasured = frame;
            d.endFrame = frame + 1 + d.framesInFlight + 1;
        }
        return;
    }
    const vec3 centre = ray.origin + ray.direction * hit.t;
    // The smallest radius that carves at least kEditVoxels solid voxels.
    float radius = 6.0f;
    uint64_t solid = solidInSphere(world, centre, radius);
    while (solid < kEditVoxels && radius < static_cast<float>(kEditMaxRadius)) {
        radius += 1.0f;
        solid = solidInSphere(world, centre, radius);
    }
    t.radius = static_cast<uint32_t>(radius);
    t.voxels = solid;
    t.applied = true;
    if (solid < kEditVoxels)
        TV_LOG_WARN("benchmark edit: trial %u carves only %llu voxels (radius %u)", d.trialIndex,
                    static_cast<unsigned long long>(solid), t.radius);
    d.editTime = std::chrono::steady_clock::now();
    world.eraseSphere(centre, radius);
    d.waiting = true;
    if (t.blocking) options.wait = true;
}

void Run::afterCommit(uint64_t frame, bool worldDirty, double commitMs, double updateMs, uint32_t chunksRebuilt,
                      uint64_t bytes, uint64_t compactBytes, double compactMs) {
    Impl& d = *m_impl;
    d.frameCommitMs = commitMs + updateMs;
    if (!d.waiting) return;
    EditTrial& t = d.trials[d.trialIndex];
    t.commitMs += commitMs;
    t.updateMs += updateMs;
    t.chunksRebuilt += chunksRebuilt;
    t.bytes += bytes;
    t.compactBytes += compactBytes;
    t.compactMs += compactMs;
    if (!worldDirty) {
        t.visible = true;
        t.latencyFrames = static_cast<uint32_t>(frame - t.frameApplied);
        d.visiblePending = true;
        d.visibleFrame = frame;
        d.waiting = false;
    } else if (frame - t.frameApplied >= kEditMaxWait) {
        TV_LOG_ERROR("benchmark edit: trial %u was not visible after %u frames", d.trialIndex, kEditMaxWait);
        t.visible = false;
        d.editFailed = true;
        d.waiting = false;
        ++d.trialIndex;
        d.nextTrialFrame = frame + kEditCooldown;
        if (d.trialIndex == kEditTrials) {
            d.lastMeasured = frame + 2;
            d.endFrame = d.lastMeasured + 1 + d.framesInFlight + 1;
        }
    }
}

bool Run::wantsFenceWait(uint64_t frame) const {
    const Impl& d = *m_impl;
    return d.visiblePending && frame == d.visibleFrame;
}

void Run::gpuResolved(uint64_t frame, const GpuProfiler& profiler, const VoxelFrameStats& stats) {
    Impl& d = *m_impl;
    if (frame < d.framesInFlight) return;
    const uint64_t resolved = frame - d.framesInFlight;
    if (resolved < d.warmup) return;
    const uint64_t idx = resolved - d.warmup;
    if (idx >= d.records.size()) return;
    FrameRecord& r = d.records[static_cast<size_t>(idx)];
    if (profiler.supported()) {
        r.passes.assign(d.passNames.size(), 0.0f);
        double total = 0.0;
        for (const GpuTiming& timing : profiler.timings()) {
            if (timing.depth != 0) continue;
            const uint32_t p = d.passIndex(timing.name);
            if (r.passes.size() < d.passNames.size()) r.passes.resize(d.passNames.size(), 0.0f);
            r.passes[p] += static_cast<float>(timing.lastMs);
            total += timing.lastMs;
        }
        r.gpuMs = total;
        r.gpuValid = true;
    }
    if (stats.valid && stats.frameNumber == resolved) {
        r.statsValid = true;
        r.unique = stats.uniqueVoxels;
        r.hits = stats.hitPixels;
        r.avgSteps = stats.averageSteps;
        r.maxSteps = stats.maxSteps;
        r.hashOverflow = stats.hashOverflow;
    }
}

void Run::endFrame(const FrameSample& s) {
    Impl& d = *m_impl;
    // Edit trial finished: the frame's fence was waited for by the app.
    if (d.visiblePending && s.frame == d.visibleFrame) {
        EditTrial& t = d.trials[d.trialIndex];
        t.latencyMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d.editTime).count();
        d.visiblePending = false;
        ++d.trialIndex;
        d.nextTrialFrame = s.frame + kEditCooldown;
        if (d.trialIndex == kEditTrials) {
            d.lastMeasured = s.frame + 2;
            d.endFrame = d.lastMeasured + 1 + d.framesInFlight + 1;
        }
    }
    if (s.frame < d.warmup || s.frame > d.lastMeasured) return;
    const uint64_t idx = s.frame - d.warmup;
    if (idx >= d.records.size()) {
        if (!d.scenario->edit) return;
        d.records.resize(static_cast<size_t>(idx) + 1);
    }
    FrameRecord& r = d.records[static_cast<size_t>(idx)];
    r.recorded = true;
    r.commitMs = d.frameCommitMs;
    r.frameMs = s.intervalMs;
    r.cpuMs = s.cpuMs;
    r.sceneMiB = s.sceneMiB;
    r.allocReservedMiB = static_cast<double>(s.allocReserved) / kMiB;
    r.allocUsedMiB = static_cast<double>(s.allocUsed) / kMiB;
    r.hardware = s.hardware;
    r.streamPending = s.streamPending;
    r.streamRetainedMiB = static_cast<double>(s.streamRetainedBytes) / kMiB;
    r.streamGenerated = s.streamGenerated;
    r.streamGpuMiB = static_cast<double>(s.streamGpuBytes) / kMiB;
    r.streamBudgetMiB = static_cast<double>(s.streamBudgetBytes) / kMiB;
    r.streamLimited = s.streamLimited;
    r.streamCoarsened = s.streamCoarsened;
    r.streamDropped = s.streamDropped;
    if (s.camera != nullptr) {
        r.cam[0] = s.camera->position.x;
        r.cam[1] = s.camera->position.y;
        r.cam[2] = s.camera->position.z;
        r.cam[3] = static_cast<float>(s.camera->yaw * kRadToDeg);
        r.cam[4] = static_cast<float>(s.camera->pitch * kRadToDeg);
    }
}

namespace {

std::vector<double> column(const std::vector<FrameRecord>& records, double FrameRecord::*member) {
    std::vector<double> v;
    v.reserve(records.size());
    for (const FrameRecord& r : records)
        if (r.recorded) v.push_back(r.*member);
    return v;
}

Target makeTarget(const char* name, double value, double limit, const char* op, bool applicable, const char* note) {
    Target t;
    t.name = name;
    t.value = value;
    t.limit = limit;
    t.op = op;
    t.note = note;
    if (!applicable) {
        t.status = "n/a";
        return t;
    }
    const bool pass = std::strcmp(op, ">=") == 0 ? value >= limit : value <= limit;
    t.status = pass ? "PASS" : "FAIL";
    return t;
}

} // namespace

bool Run::finish(std::string& problem) {
    Impl& d = *m_impl;
    const Scenario& sc = *d.scenario;
    Summary& s = d.summary;
    s = Summary{};
    d.summarized = true;
    std::vector<FrameRecord> rec;
    for (const FrameRecord& r : d.records)
        if (r.recorded) rec.push_back(r);
    bool ok = true;
    auto fail = [&](const std::string& text) {
        ok = false;
        if (!problem.empty()) problem += "; ";
        problem += text;
    };
    if (rec.empty()) {
        fail("no frame was measured");
        return false;
    }
    if (m_nonFinite != 0) fail(std::to_string(m_nonFinite) + " non-finite pixel(s) in the last frame");
    if (m_validationErrors != 0) fail(std::to_string(m_validationErrors) + " validation error(s)");
    if (sc.edit && d.editFailed) fail("an edit trial failed (no surface, or not visible)");

    s.frame = statOf(column(rec, &FrameRecord::frameMs));
    s.cpu = statOf(column(rec, &FrameRecord::cpuMs));
    std::vector<double> gpu, unique, hits, steps, hitFrac;
    for (const FrameRecord& r : rec) {
        if (r.gpuValid) gpu.push_back(r.gpuMs);
        if (r.statsValid) {
            unique.push_back(r.unique);
            hits.push_back(r.hits);
            steps.push_back(r.avgSteps);
            s.maxSteps = std::max(s.maxSteps, r.maxSteps);
            const double px = static_cast<double>(d.renderW) * d.renderH;
            if (px > 0.0) hitFrac.push_back(r.hits / px);
        }
        s.sceneMiB = r.sceneMiB;
        s.allocReservedMiB = std::max(s.allocReservedMiB, r.allocReservedMiB);
        s.allocUsedMiB = std::max(s.allocUsedMiB, r.allocUsedMiB);
        s.streamPendingMax = std::max(s.streamPendingMax, r.streamPending);
        s.streamRetainedMiBMax = std::max(s.streamRetainedMiBMax, r.streamRetainedMiB);
        s.streamGenerated = std::max(s.streamGenerated, r.streamGenerated);
        s.streamGpuMiBMax = std::max(s.streamGpuMiBMax, r.streamGpuMiB);
        s.streamBudgetMiB = r.streamBudgetMiB;
        s.streamLimitedFrames += r.streamLimited ? 1u : 0u;
        s.streamCoarsenedMax = std::max(s.streamCoarsenedMax, r.streamCoarsened);
        s.streamDroppedMax = std::max(s.streamDroppedMax, r.streamDropped);
    }
    s.gpu = statOf(gpu);
    s.unique = statOf(unique);
    s.hits = statOf(hits);
    s.avgSteps = statOf(steps);
    s.hitFractionMedian = statOf(hitFrac).median;
    s.fpsMedian = s.frame.median > 0.0 ? 1000.0 / s.frame.median : 0.0;
    s.fpsMean = s.frame.mean > 0.0 ? 1000.0 / s.frame.mean : 0.0;
    for (size_t p = 0; p < d.passNames.size(); ++p) {
        std::vector<double> v;
        for (const FrameRecord& r : rec)
            if (r.gpuValid) v.push_back(p < r.passes.size() ? r.passes[p] : 0.0f);
        s.passes.emplace_back(d.passNames[p], statOf(v));
    }

    // Targets (docs/PLAN.md §1).
    const uint64_t pixels = static_cast<uint64_t>(d.renderW) * d.renderH;
    if (d.renderW == 1280 && d.renderH == 720)
        s.targets.push_back(makeTarget("fps", s.fpsMedian, 60.0, ">=", true, "720p floor: >= 60 fps (median)"));
    else if (d.renderW == 1920 && d.renderH == 1080)
        s.targets.push_back(makeTarget("fps", s.fpsMedian, 30.0, ">=", true, "1080p floor: >= 30 fps (median)"));
    else if (d.renderW == 2560 && d.renderH == 1440)
        s.targets.push_back(makeTarget("fps", s.fpsMedian, 60.0, ">=", true, "1440p goal: >= 60 fps (median)"));
    else
        s.targets.push_back(makeTarget("fps", s.fpsMedian, 0.0, ">=", false, "no target at this render size"));
    if (std::strcmp(sc.name, "unique_4m") == 0) {
        const bool big = pixels >= 4000000;
        s.targets.push_back(makeTarget("unique_voxels", s.unique.median, 4.0e6, ">=", big,
                                       big ? ">= 4 M unique voxels hit by primary rays (median frame)"
                                           : "needs >= 4 M pixels (1440p is 3.69 M): use --render-size 2560x1600 or larger"));
    }
    if (sc.edit) {
        double framesMax = 0.0;
        std::vector<double> ms;
        bool allVisible = true;
        for (const EditTrial& t : d.trials) {
            if (!t.applied) continue;
            if (!t.visible) {
                allVisible = false;
                continue;
            }
            if (!t.blocking) framesMax = std::max(framesMax, static_cast<double>(t.latencyFrames));
            ms.push_back(t.latencyMs);
        }
        s.editFramesMax = allVisible ? framesMax : 1e9;
        s.editMsMedian = statOf(ms).median;
        s.targets.push_back(makeTarget("edit_latency_frames", s.editFramesMax, 1.0, "<=", true,
                                       "a 10 k-voxel edit visible within the next frame (non-blocking commits)"));
    }
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------
// JSON output

namespace {

class JsonOut {
public:
    std::string str() const { return m_s; }
    void beginObject() { open('{'); }
    void endObject() { close('}'); }
    void beginArray() { open('['); }
    void endArray() { close(']'); }
    void key(const char* k) {
        comma();
        str(k);
        m_s += ':';
        m_first.back() = true; // the value follows without a comma
        m_afterKey = true;
    }
    void value(double v) {
        elem();
        if (!std::isfinite(v)) {
            m_s += "null";
            return;
        }
        char buf[40];
        std::snprintf(buf, sizeof buf, "%.7g", v);
        m_s += buf;
    }
    void value(uint64_t v) {
        elem();
        m_s += std::to_string(v);
    }
    void value(uint32_t v) { value(static_cast<uint64_t>(v)); }
    void value(int v) {
        elem();
        m_s += std::to_string(v);
    }
    void value(bool v) {
        elem();
        m_s += v ? "true" : "false";
    }
    void value(const std::string& v) {
        elem();
        str(v.c_str());
    }
    void value(const char* v) { value(std::string(v)); }
    void newline() { m_s += '\n'; }

private:
    void str(const char* t) {
        m_s += '"';
        for (const char* p = t; *p; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            if (c == '"' || c == '\\') {
                m_s += '\\';
                m_s += static_cast<char>(c);
            } else if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                m_s += buf;
            } else {
                m_s += static_cast<char>(c);
            }
        }
        m_s += '"';
    }
    void comma() {
        if (!m_first.empty() && !m_first.back()) m_s += ',';
        if (!m_first.empty()) m_first.back() = false;
    }
    void elem() {
        if (m_afterKey) {
            m_afterKey = false;
            m_first.back() = false;
            return;
        }
        comma();
    }
    void open(char c) {
        elem();
        m_s += c;
        m_first.push_back(true);
    }
    void close(char c) {
        m_first.pop_back();
        m_s += c;
    }
    std::string m_s;
    std::vector<bool> m_first;
    bool m_afterKey = false;
};

void writeStat(JsonOut& j, const char* name, const Stat& s) {
    j.key(name);
    j.beginObject();
    j.key("mean"); j.value(s.mean);
    j.key("median"); j.value(s.median);
    j.key("p95"); j.value(s.p95);
    j.key("p99"); j.value(s.p99);
    j.key("min"); j.value(s.min);
    j.key("max"); j.value(s.max);
    j.endObject();
}

void writeArray(JsonOut& j, const char* name, const std::vector<FrameRecord>& rec, double (*get)(const FrameRecord&)) {
    j.key(name);
    j.beginArray();
    for (const FrameRecord& r : rec) j.value(get(r));
    j.endArray();
}

const char* backendOf(const std::vector<FrameRecord>& rec) {
    size_t hw = 0;
    for (const FrameRecord& r : rec)
        if (r.hardware) ++hw;
    if (hw == 0) return "compute";
    return hw == rec.size() ? "hardware" : "mixed";
}

} // namespace

// Defined here (not inline) so Impl stays private to this file.
static void writeScenario(JsonOut& j, Run& run, const AppOptions& opt, bool ok, const std::string& problem) {
    Run::Impl& d = run.impl();
    const Summary& s = d.summary;
    std::vector<FrameRecord> rec;
    for (const FrameRecord& r : d.records)
        if (r.recorded) rec.push_back(r);
    j.beginObject();
    j.key("name"); j.value(d.scenario->name);
    j.key("description"); j.value(d.scenario->description);
    j.key("scene_description"); j.value(d.description);
    j.key("ok"); j.value(ok);
    if (!problem.empty()) { j.key("problem"); j.value(problem); }
    j.key("backend"); j.value(backendOf(rec));
    j.key("render");
    j.beginObject();
    j.key("width"); j.value(d.renderW);
    j.key("height"); j.value(d.renderH);
    j.key("pixels"); j.value(static_cast<uint64_t>(d.renderW) * d.renderH);
    j.endObject();
    j.key("scene");
    j.beginObject();
    j.key("size"); j.value(d.sceneSize);
    j.key("streamed"); j.value(d.streamed);
    j.key("voxels_per_metre"); j.value(400);
    j.key("model_vpm"); j.value(opt.models ? opt.modelVpm : 0u);
    j.key("gpu_scene_mib"); j.value(d.gpuSceneMiB);
    j.endObject();
    j.key("settings");
    j.beginObject();
    j.key("view"); j.value("path");
    j.key("bounces"); j.value(opt.bounces);
    j.key("spp"); j.value(1);
    j.key("denoise"); j.value(opt.denoise);
    j.key("taa"); j.value(opt.taa);
    j.key("light_cache"); j.value(opt.lightCache);
    j.key("lod"); j.value(opt.lod);
    j.key("lod_bias"); j.value(static_cast<double>(opt.lodBias));
    j.endObject();
    j.key("frames"); j.value(static_cast<uint64_t>(rec.size()));
    j.key("summary");
    j.beginObject();
    writeStat(j, "frame_ms", s.frame);
    j.key("fps_median"); j.value(s.fpsMedian);
    j.key("fps_mean"); j.value(s.fpsMean);
    writeStat(j, "cpu_ms", s.cpu);
    writeStat(j, "gpu_ms", s.gpu);
    j.key("passes");
    j.beginObject();
    for (const auto& [name, st] : s.passes) {
        j.key(name.c_str());
        j.beginObject();
        j.key("mean"); j.value(st.mean);
        j.key("median"); j.value(st.median);
        j.key("p95"); j.value(st.p95);
        j.endObject();
    }
    j.endObject();
    auto writeCount = [&](const char* name, const Stat& st) {
        j.key(name);
        j.beginObject();
        j.key("mean"); j.value(st.mean);
        j.key("median"); j.value(st.median);
        j.key("max"); j.value(st.max);
        j.endObject();
    };
    writeCount("unique_voxels", s.unique);
    writeCount("hit_pixels", s.hits);
    j.key("hit_fraction_median"); j.value(s.hitFractionMedian);
    writeCount("avg_steps", s.avgSteps);
    j.key("max_steps"); j.value(s.maxSteps);
    j.key("scene_mib"); j.value(s.sceneMiB);
    j.key("alloc_reserved_mib"); j.value(s.allocReservedMiB);
    j.key("alloc_used_mib"); j.value(s.allocUsedMiB);
    if (d.streamed) {
        j.key("stream");
        j.beginObject();
        j.key("pending_max"); j.value(s.streamPendingMax);
        j.key("retained_mib_max"); j.value(s.streamRetainedMiBMax);
        j.key("generated"); j.value(s.streamGenerated);
        j.key("gpu_budget_mib"); j.value(s.streamBudgetMiB);
        j.key("budget_source"); j.value(run.budgetSource());
        j.key("device_heap_mib"); j.value(run.budgetHeapMiB());
        j.key("budget_basis_mib"); j.value(run.budgetBasisMiB());
        j.key("gpu_used_mib_max"); j.value(s.streamGpuMiBMax);
        j.key("budget_limited_frames"); j.value(s.streamLimitedFrames);
        j.key("coarsened_max"); j.value(s.streamCoarsenedMax);
        j.key("dropped_max"); j.value(s.streamDroppedMax);
        j.endObject();
    }
    j.endObject(); // summary
    j.key("targets");
    j.beginArray();
    for (const Target& t : s.targets) {
        j.beginObject();
        j.key("name"); j.value(t.name);
        j.key("value"); j.value(t.value);
        j.key("limit"); j.value(t.limit);
        j.key("op"); j.value(t.op);
        j.key("status"); j.value(t.status);
        j.key("note"); j.value(t.note);
        j.endObject();
    }
    j.endArray();
    if (d.scenario->edit) {
        j.key("edit");
        j.beginObject();
        j.key("voxels_target"); j.value(kEditVoxels);
        j.key("trials");
        j.beginArray();
        for (const EditTrial& t : d.trials) {
            j.beginObject();
            j.key("blocking"); j.value(t.blocking);
            j.key("radius"); j.value(t.radius);
            j.key("voxels"); j.value(t.voxels);
            j.key("frame_applied"); j.value(t.frameApplied);
            j.key("visible"); j.value(t.visible);
            j.key("latency_frames"); j.value(t.latencyFrames);
            j.key("latency_ms"); j.value(t.latencyMs);
            j.key("commit_ms"); j.value(t.commitMs);
            j.key("update_ms"); j.value(t.updateMs);
            j.key("chunks_rebuilt"); j.value(t.chunksRebuilt);
            j.key("bytes"); j.value(t.bytes);
            j.key("compact_bytes"); j.value(t.compactBytes);
            j.key("compact_ms"); j.value(t.compactMs);
            j.endObject();
        }
        j.endArray();
        j.key("latency_frames_max"); j.value(s.editFramesMax);
        j.key("latency_ms_median"); j.value(s.editMsMedian);
        j.endObject();
    }
    j.key("per_frame");
    j.beginObject();
    writeArray(j, "frame_ms", rec, [](const FrameRecord& r) { return r.frameMs; });
    writeArray(j, "cpu_ms", rec, [](const FrameRecord& r) { return r.cpuMs; });
    writeArray(j, "gpu_ms", rec, [](const FrameRecord& r) { return r.gpuMs; });
    writeArray(j, "unique_voxels", rec, [](const FrameRecord& r) { return static_cast<double>(r.unique); });
    writeArray(j, "hit_pixels", rec, [](const FrameRecord& r) { return static_cast<double>(r.hits); });
    writeArray(j, "avg_steps", rec, [](const FrameRecord& r) { return r.avgSteps; });
    writeArray(j, "max_steps", rec, [](const FrameRecord& r) { return static_cast<double>(r.maxSteps); });
    writeArray(j, "scene_mib", rec, [](const FrameRecord& r) { return r.sceneMiB; });
    writeArray(j, "commit_ms", rec, [](const FrameRecord& r) { return r.commitMs; });
    j.key("camera");
    j.beginArray();
    for (const FrameRecord& r : rec) {
        j.beginArray();
        for (float c : r.cam) j.value(static_cast<double>(c));
        j.endArray();
    }
    j.endArray();
    j.key("passes");
    j.beginObject();
    for (size_t p = 0; p < d.passNames.size(); ++p) {
        j.key(d.passNames[p].c_str());
        j.beginArray();
        for (const FrameRecord& r : rec) j.value(p < r.passes.size() ? static_cast<double>(r.passes[p]) : 0.0);
        j.endArray();
    }
    j.endObject();
    j.endObject(); // per_frame
    j.endObject();
    j.newline();
}

std::vector<std::string> scenarioNames() {
    std::vector<std::string> names;
    for (const Scenario& s : table()) names.emplace_back(s.name);
    return names;
}

bool isScenarioName(const std::string& name) { return name == "all" || find(name) != nullptr; }

// ---------------------------------------------------------------------------------------------------------------
// Scenario configuration

bool configureScenario(const std::string& scenario, const AppOptions& user, AppOptions& out, std::string& error) {
    const Scenario* sc = find(scenario);
    if (sc == nullptr) {
        error = "unknown benchmark scenario '" + scenario + "'";
        return false;
    }
    out = user;
    const bool small = user.benchSmall;
    out.benchmark = scenario;
    out.vsync = false;
    out.countUnique = true;
    out.view = static_cast<uint32_t>(DebugView::PathTraced);
    out.maxSamples = 0;
    out.frames = 0; // the Run decides
    out.verify = false;
    if (!user.screenshot.empty()) {
        std::string path = user.screenshot;
        const size_t dot = path.rfind('.');
        const size_t slash = path.find_last_of("/\\");
        const bool hasExt = dot != std::string::npos && (slash == std::string::npos || dot > slash);
        path.insert(hasExt ? dot : path.size(), "-" + scenario);
        out.screenshot = path;
    }
    out.stream = false;
    out.streamWait = false;
    out.models = false;
    out.materials = false;
    out.furnace = false;
    out.water = false;
    out.physics = false;
    out.objects = 0;
    out.modelFiles.clear();
    out.modelObjects.clear();
    out.hasCamera = false;
    out.scene = static_cast<uint32_t>(world::SceneKind::Terrain);
    out.checkRun = false;
    if (user.renderWidth == 0 || user.renderHeight == 0) {
        out.renderWidth = small ? 96 : sc->renderW;
        out.renderHeight = small ? 54 : sc->renderH;
    }
    const std::string name = scenario;
    if (name == "terrain_large") {
        out.stream = true;
        out.streamWait = true;
        out.sceneSize = small ? 2048 : user.benchTerrainSize;
    } else if (name == "unique_4m") {
        out.stream = true;
        out.streamWait = true;
        out.sceneSize = small ? 1024 : 4096;
    } else if (name == "models_400") {
        const std::string dir = user.benchContent.empty() ? std::string(TV_BENCH_CONTENT_DIR) : user.benchContent;
        for (const char* file : {"car_sedan.glb", "excavator.glb", "tree_oak.glb", "building_shop.glb", "street_light.glb"})
            out.modelFiles.push_back(dir + "/" + file);
        out.models = true;
        out.stream = true;
        out.streamWait = true;
        out.sceneSize = 2048;
        out.modelVpm = small ? 32 : 400;
        out.modelPaletteVpm = small ? 8 : 64;
    } else if (name == "materials") {
        out.materials = true;
        out.scene = static_cast<uint32_t>(world::SceneKind::Box);
        out.sceneSize = small ? 512 : 2048;
        out.hasSun = true;
        out.sun[0] = 150.0f;
        out.sun[1] = 45.0f;
    } else if (name == "water") {
        out.sceneSize = small ? 256 : 1024;
        out.water = true;
        out.hasWaterLevel = true; // the terrain's bottom is at y = 30000 (scenes.cpp); most of the ground is flooded
        out.waterLevel = 30000.0f + 0.19f * static_cast<float>(out.sceneSize);
    } else if (name == "objects") {
        out.sceneSize = small ? 256 : 1024;
        out.objects = 24;
    } else if (name == "edit") {
        out.sceneSize = small ? 512 : 2048;
    }
    if (out.models) {
        for (const std::string& f : out.modelFiles) {
            if (!std::ifstream(f, std::ios::binary).good()) {
                error = "model file '" + f + "' cannot be read (--bench-content DIR)";
                return false;
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Suite

namespace {

std::string compilerName() {
#if defined(__clang__)
    return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("gcc ") + __VERSION__;
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

std::string fixed(double v, int digits) {
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.*f", digits, v);
    return buf;
}

std::string compact(double v) {
    char buf[48];
    if (v >= 1e6) std::snprintf(buf, sizeof buf, "%.2fM", v / 1e6);
    else if (v >= 1e3) std::snprintf(buf, sizeof buf, "%.1fk", v / 1e3);
    else std::snprintf(buf, sizeof buf, "%.0f", v);
    return buf;
}

} // namespace

int runSuite(const AppOptions& user, const std::function<int(const AppOptions&, Run&)>& runOne) {
    std::vector<std::string> names;
    if (user.benchmark == "all") names = scenarioNames();
    else names.push_back(user.benchmark);

    struct Result {
        std::unique_ptr<Run> run;
        AppOptions options;
        bool ok = false;
        std::string problem;
    };
    std::vector<Result> results;
    int exitCode = 0;
    for (const std::string& name : names) {
        Result r;
        std::string error;
        if (!configureScenario(name, user, r.options, error)) {
            TV_LOG_ERROR("benchmark %s: %s", name.c_str(), error.c_str());
            return 1;
        }
        r.run = std::make_unique<Run>(*find(name), r.options, kFramesInFlight);
        TV_LOG_INFO("benchmark %s: %s (%ux%u, %s)", name.c_str(), find(name)->description, r.options.renderWidth,
                    r.options.renderHeight, user.benchSmall ? "small" : "full");
        const int rc = runOne(r.options, *r.run);
        if (rc == 77) {
            TV_LOG_WARN("benchmark %s: skipped (exit 77)", name.c_str());
            return 77;
        }
        std::string problem;
        if (rc != 0) problem = "the run failed (exit " + std::to_string(rc) + ")";
        const bool ok = r.run->finish(problem) && rc == 0;
        r.ok = ok;
        r.problem = problem;
        if (!ok) {
            TV_LOG_ERROR("benchmark %s failed: %s", name.c_str(), problem.c_str());
            exitCode = 1;
        }
        results.push_back(std::move(r));
    }

    // JSON.
    DeviceInfo device = results.empty() ? DeviceInfo{} : results.front().run->device();
    JsonOut j;
    j.beginObject();
    j.key("schema"); j.value(kSchema);
    j.key("build");
    j.beginObject();
    j.key("type"); j.value(TV_BUILD_TYPE);
    j.key("git"); j.value(TV_GIT_DESCRIBE);
    j.key("compiler"); j.value(compilerName());
    j.key("small"); j.value(user.benchSmall);
    j.endObject();
    j.key("device");
    j.beginObject();
    j.key("name"); j.value(device.name);
    j.key("driver"); j.value(device.driver);
    j.key("api"); j.value(device.api);
    j.key("vendor_id"); j.value(device.vendorId);
    j.key("type"); j.value(device.type);
    j.endObject();
    j.key("run");
    j.beginObject();
    j.key("frames"); j.value(user.benchFrames);
    j.key("warmup"); j.value(user.benchWarmup);
    j.key("bench_small"); j.value(user.benchSmall);
    j.key("validation"); j.value(user.validation);
    j.endObject();
    j.key("scenarios");
    j.beginArray();
    j.newline();
    for (Result& r : results) writeScenario(j, *r.run, r.options, r.ok, r.problem);
    j.endArray();
    j.endObject();
    j.newline();
    const std::string text = j.str();

    std::string out = user.benchOut;
    if (out.empty()) out = "bench-" + user.benchmark + ".json";
    {
        std::ofstream f(out, std::ios::binary | std::ios::trunc);
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!f.good()) {
            TV_LOG_ERROR("benchmark: cannot write '%s'", out.c_str());
            return 1;
        }
    }
    // The file must parse (the compare tool and CI rely on it).
    {
        std::ifstream f(out, std::ios::binary);
        std::stringstream buffer;
        buffer << f.rdbuf();
        content::JsonValue root;
        std::string perr;
        if (!content::parseJson(buffer.str(), root, &perr)) {
            TV_LOG_ERROR("benchmark: '%s' does not parse: %s", out.c_str(), perr.c_str());
            return 1;
        }
        const content::JsonValue* scen = root.find("scenarios");
        if (scen == nullptr || scen->size() != results.size()) {
            TV_LOG_ERROR("benchmark: '%s' lacks its scenarios", out.c_str());
            return 1;
        }
    }

    // Summary table.
    std::printf("\nbenchmark summary (%s, %s, git %s, device \"%s\")\n", TV_BUILD_TYPE, user.benchSmall ? "small" : "full",
                TV_GIT_DESCRIBE, device.name.c_str());
    std::printf("%-14s %-8s %-10s %6s %8s %8s %8s %8s %8s %9s %7s  %s\n", "scenario", "backend", "render", "frames",
                "fps_med", "ms_med", "ms_p95", "ms_p99", "gpu_med", "unique", "steps", "targets");
    for (Result& r : results) {
        Run::Impl& d = r.run->impl();
        const Summary& s = d.summary;
        std::vector<FrameRecord> rec;
        for (const FrameRecord& fr : d.records)
            if (fr.recorded) rec.push_back(fr);
        std::string targets;
        for (const Target& t : s.targets) {
            if (!targets.empty()) targets += ", ";
            targets += t.name + " ";
            if (t.status == "n/a") targets += "n/a";
            else targets += t.status + " (" + fixed(t.value, t.value >= 100 ? 0 : 1) + " " + t.op + " " + fixed(t.limit, t.limit >= 100 ? 0 : 1) + ")";
        }
        std::printf("%-14s %-8s %-10s %6zu %8s %8s %8s %8s %8s %9s %7s  %s%s\n", d.scenario->name, backendOf(rec),
                    (std::to_string(d.renderW) + "x" + std::to_string(d.renderH)).c_str(), rec.size(),
                    fixed(s.fpsMedian, 1).c_str(), fixed(s.frame.median, 2).c_str(), fixed(s.frame.p95, 2).c_str(),
                    fixed(s.frame.p99, 2).c_str(), fixed(s.gpu.median, 2).c_str(), compact(s.unique.median).c_str(),
                    fixed(s.avgSteps.median, 1).c_str(), targets.c_str(), r.ok ? "" : "  [FAILED]");
    }
    std::printf("\n");
    for (Result& r : results) {
        Run::Impl& d = r.run->impl();
        if (!d.scenario->edit) continue;
        std::printf("edit latency (%s): voxels per edit, frames after the next frame until visible (0 = the next frame), ms until done\n",
                    d.scenario->name);
        for (const EditTrial& t : d.trials)
            std::printf("  %s radius %2u voxels %6llu: %s, %u frame(s), %.2f ms (commit %.2f ms, update %.2f ms, %u chunk(s), %llu B; pool compaction apart: %.2f ms, %llu B)\n",
                        t.blocking ? "blocking    " : "non-blocking", t.radius, static_cast<unsigned long long>(t.voxels),
                        t.visible ? "visible" : "NOT VISIBLE", t.latencyFrames, t.latencyMs, t.commitMs, t.updateMs,
                        t.chunksRebuilt, static_cast<unsigned long long>(t.bytes), t.compactMs,
                        static_cast<unsigned long long>(t.compactBytes));
    }
    std::printf("results written to %s\n", out.c_str());
    std::fflush(stdout);
    return exitCode;
}

} // namespace tv::bench
