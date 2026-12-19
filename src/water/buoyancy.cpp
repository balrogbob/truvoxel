// Buoyancy, drag and hull loads (water/buoyancy.hpp, docs/PLAN.md §6.4).
#include "water/buoyancy.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include "physics/body.hpp"
#include "voxel/object.hpp"

namespace tv::water {

namespace {

// One body's samples as the force hook needs them (a snapshot of one applyBuoyancy call).
struct FrameBody {
    uint32_t id = 0;
    float sensed = 0.0f;            // the filtered sensed level (fixed for the step)
    float side = 0.0f;              // sample side s = min(cs, c)
    float half = 0.0f;              // s / 2
    float sampleVolume = 0.0f;      // s^3
    double solidVolume = 0.0;       // all solid collision cells, dry ones too (cs^3 each)
    float reach = 0.0f;             // max |local centre - centre of mass| + s / 2, wet samples
    uint32_t first = 0, count = 0;  // the wet samples: Frame::localCentres[first, first + count)
};

struct Frame {
    std::vector<FrameBody> bodies;  // bodies with a sensed level and at least one wet sample
    std::vector<vec3> localCentres; // sample centres in body-local voxels, body after body
};

// Buoyancy and drag of every awake body in the frame, at its current pose (one substep).
void substepForces(physics::PhysicsScene& scene, const WaterSim& sim, const Frame& frame,
                   const BuoyancySettings& settings, float h) {
    const vec3 up = -scene.settings().gravity;
    for (const FrameBody& fb : frame.bodies) {
        physics::RigidBody* body = scene.body(fb.id);
        if (!body || !body->awake)
            continue;
        // Conservative early out: the lowest point of any sample is at least position.y - reach,
        // so when that is above the level no sample is submerged.
        if (body->position.y - fb.reach > fb.sensed)
            continue;
        const voxel::Mat3x4 toWorld = voxel::objectToWorld(body->transform());
        double submerged = 0.0;
        for (uint32_t n = fb.first; n < fb.first + fb.count; ++n) {
            const vec3 p = voxel::transformPoint(toWorld, frame.localCentres[n]);
            uint32_t i = 0, k = 0;
            // Wet now: water or a body's load over the bed (a body that pushed the water out of
            // a column still floats on it).
            if (!sim.cellAt(p.x, p.z, i, k) || sim.depthAt(i, k) + sim.load(i, k) <= 0.0f)
                continue;
            const float f = std::clamp((fb.sensed - (p.y - fb.half)) / fb.side, 0.0f, 1.0f);
            const float vol = f * fb.sampleVolume;
            if (!(vol > 0.0f))
                continue;
            submerged += double(vol);
            scene.addForce(fb.id, up * (settings.waterDensity * vol), p);
        }
        if (submerged > 0.0 && fb.solidVolume > 0.0) {
            // Drag in proportion to the submerged fraction of the body's solid volume.
            const float frac = std::min(1.0f, float(submerged / fb.solidVolume));
            const float mass = float(body->massProps.mass);
            // Implicit linear drag: the velocity change over this substep is -v * a * h with
            // a = kf / (1 + kf * h), kf = linearDrag * frac (never overshoots zero).
            const float kl = settings.linearDrag * frac;
            const float al = kl / (1.0f + kl * h);
            scene.addForce(fb.id, body->linearVelocity * (-al * mass), body->position);
            // Quadratic drag on the submerged cross-section (sum V)^(2/3), capped so that one
            // substep at most halves the speed.
            const float speed = length(body->linearVelocity);
            if (speed > 0.0f && h > 0.0f) {
                const float area = std::cbrt(float(submerged));
                const float quad = settings.quadraticDrag * settings.waterDensity * area * area * speed * speed;
                const float magnitude = std::min(quad, mass * speed / (2.0f * h));
                scene.addForce(fb.id, body->linearVelocity * (-magnitude / speed), body->position);
            }
            // Implicit angular drag, the same form on the torque: -(I_world w) * a'.
            const float ka = settings.angularDrag * frac;
            const float aa = ka / (1.0f + ka * h);
            const physics::mat3 R = physics::rotationMatrix(body->orientation);
            const physics::mat3 inertiaWorld = R * body->massProps.inertia * physics::transpose(R);
            scene.addTorque(fb.id, (inertiaWorld * body->angularVelocity) * (-aa));
        }
    }
}

} // namespace

void applyBuoyancy(physics::PhysicsScene& scene, WaterSim& sim, BuoyancyState& state, float dt,
                   const BuoyancySettings& settings, BuoyancyStats* stats) {
    const uint32_t W = sim.width();
    const uint32_t D = sim.depth();
    const float c = float(sim.cellSize());
    const float c2 = c * c;

    // Levels of the state before this call's loads (the previous frame's loads included):
    // buoyancy and the sleepers' checks use these, then the loads are rebuilt from scratch.
    std::vector<float>& levels = state.levels; // scratch, reused across calls
    levels.resize(size_t(W) * D);
    for (uint32_t k = 0; k < D; ++k)
        for (uint32_t i = 0; i < W; ++i)
            levels[i + size_t(W) * k] = sim.level(i, k);
    sim.clearLoads();
    BuoyancyStats st{};
    // Wet: the pre-call level is above the bed (water or the previous loads).
    const auto wet = [&](uint32_t idx) {
        return levels[idx] > sim.ground(idx % W, idx / W);
    };

    // The pre-call level of the water column under world (x, z).
    const auto levelAt = [&](float x, float z, float& lvl) -> bool {
        uint32_t i = 0, k = 0;
        if (!sim.cellAt(x, z, i, k))
            return false;
        lvl = levels[i + size_t(W) * k];
        return true;
    };

    struct WetSample {
        vec3 p;           // world centre of the sample at this frame's pose
        uint32_t i, k;    // the water cell under it
    };
    std::vector<WetSample> samples;
    std::vector<uint32_t> footprint;   // sorted water cell indices under the body
    auto frame = std::make_shared<Frame>();
    for (uint32_t id = 0; id < scene.slotCount(); ++id) {
        physics::RigidBody* body = scene.body(id);
        if (!body) {
            state.sleepLevel.erase(id);
            state.sensedLevel.erase(id);
            continue;
        }
        const physics::CollisionShape& col = body->collision;
        // Samples: a collision cell of side cs gives (cs/c)^3 sub-cells of side c when cs > c,
        // else itself (side cs).
        const uint32_t cellSize = col.cellSize;
        const uint32_t split = cellSize > sim.cellSize() ? cellSize / sim.cellSize() : 1u;
        const float cs = float(cellSize);
        const float side = float(cellSize / split);
        const float half = 0.5f * side;
        const float sideVolume = side * side * side;
        const double cellVolume = double(cellSize) * double(cellSize) * double(cellSize);
        const voxel::Mat3x4 toWorld = voxel::objectToWorld(body->transform());
        const vec3 pivot = body->massProps.centreOfMass;
        const bool awake = body->awake;

        // Pass 1: the wet samples and the body's footprint on the grid.
        samples.clear();
        footprint.clear();
        const uint32_t firstLocal = uint32_t(frame->localCentres.size());
        double solidVolume = 0.0;
        float reach = 0.0f;
        for (int32_t z = col.cellLo.z; z < col.cellHi.z; ++z) {
            for (int32_t y = col.cellLo.y; y < col.cellHi.y; ++y) {
                for (int32_t x = col.cellLo.x; x < col.cellHi.x; ++x) {
                    if (!col.solidCell(ivec3{x, y, z}))
                        continue;
                    solidVolume += cellVolume;
                    for (uint32_t sz = 0; sz < split; ++sz) {
                        for (uint32_t sy = 0; sy < split; ++sy) {
                            for (uint32_t sx = 0; sx < split; ++sx) {
                                const vec3 local{float(x) * cs + (float(sx) + 0.5f) * side,
                                                 float(y) * cs + (float(sy) + 0.5f) * side,
                                                 float(z) * cs + (float(sz) + 0.5f) * side};
                                const vec3 p = voxel::transformPoint(toWorld, local);
                                uint32_t i = 0, k = 0;
                                if (!sim.cellAt(p.x, p.z, i, k) || !wet(i + W * k))
                                    continue;
                                samples.push_back({p, i, k});
                                footprint.push_back(i + W * k);
                                frame->localCentres.push_back(local);
                                reach = std::max(reach, length(local - pivot));
                            }
                        }
                    }
                }
            }
        }
        std::sort(footprint.begin(), footprint.end());
        footprint.erase(std::unique(footprint.begin(), footprint.end()), footprint.end());

        // The sensed level: the mean pre-call level of the wet cells around the footprint
        // (8-neighbours not in it, once per adjacency), i.e. the water beside the body, which the
        // body's own load does not lift at once.
        double ringSum = 0.0;
        uint32_t ringCount = 0;
        for (uint32_t idx : footprint) {
            const int32_t ci = int32_t(idx % W), ck = int32_t(idx / W);
            for (int32_t dk = -1; dk <= 1; ++dk) {
                for (int32_t di = -1; di <= 1; ++di) {
                    const int32_t ni = ci + di, nk = ck + dk;
                    if ((di == 0 && dk == 0) || ni < 0 || nk < 0 || ni >= int32_t(W) ||
                        nk >= int32_t(D))
                        continue;
                    const uint32_t n = uint32_t(ni) + W * uint32_t(nk);
                    if (std::binary_search(footprint.begin(), footprint.end(), n) || !wet(n))
                        continue;
                    ringSum += double(levels[n]);
                    ++ringCount;
                }
            }
        }
        // No wet cell beside the body: the mean of ground + depth over the footprint (the loads
        // left out, so the body cannot feed back on its own load).
        if (ringCount == 0) {
            for (uint32_t idx : footprint) {
                const uint32_t i = idx % W, k = idx / W;
                ringSum += double(sim.ground(i, k)) + double(sim.depthAt(i, k));
                ++ringCount;
            }
        }
        const float ring = ringCount > 0 ? float(ringSum / double(ringCount)) : 0.0f;
        // Low-pass filtered per body (time constant levelSmoothing): the water beside a body
        // answers its push within a substep, and buoyancy from that level one frame late pumps a
        // self-sustained bob; filtered, bodies ride the swell but not their own ripples.
        float sensed = ring;
        if (samples.empty()) {
            state.sensedLevel.erase(id);
        } else {
            const auto it = state.sensedLevel.find(id);
            if (it == state.sensedLevel.end() || settings.levelSmoothing <= 0.0f) {
                state.sensedLevel[id] = ring;
            } else {
                const float a = 1.0f - std::exp(-dt / settings.levelSmoothing);
                it->second += a * (ring - it->second);
                sensed = it->second;
            }
        }

        // Pass 2: buoyancy and loads from the submersion of the wet samples below the level.
        double submerged = 0.0;
        for (const WetSample& smp : samples) {
            const float f = std::clamp((sensed - (smp.p.y - half)) / side, 0.0f, 1.0f);
            const float vol = f * sideVolume;
            if (!(vol > 0.0f))
                continue;
            sim.addLoad(smp.i, smp.k, vol / c2);
            submerged += double(vol);
        }

        if (!samples.empty()) {
            frame->bodies.push_back(FrameBody{id, sensed, side, half, sideVolume, solidVolume,
                                              reach + half, firstLocal,
                                              uint32_t(frame->localCentres.size()) - firstLocal});
        }

        if (submerged > 0.0) {
            st.bodiesInWater++;
            st.submergedVolume += submerged;
        }

        if (awake) {
            state.sleepLevel.erase(id);
        } else {
            // A sleeper keeps its loads and is woken when the level under its centre moved.
            float lvl = 0.0f;
            if (levelAt(body->position.x, body->position.z, lvl)) {
                const auto it = state.sleepLevel.find(id);
                if (it == state.sleepLevel.end()) {
                    state.sleepLevel.emplace(id, lvl);
                } else if (std::fabs(lvl - it->second) > settings.wakeLevelChange) {
                    scene.wake(id);
                    state.sleepLevel.erase(it);
                }
            }
        }
    }

    if (stats)
        *stats = st;

    // Forces in every substep of the next step, at the body's pose then (physics/scene.hpp,
    // setForceHook), against the snapshot taken above (fixed for the step).
    const std::shared_ptr<const Frame> snapshot = frame;
    scene.setForceHook([simPtr = &sim, snapshot, settings](physics::PhysicsScene& sc, float h) {
        substepForces(sc, *simPtr, *snapshot, settings, h);
    });
}

void addBoxLoad(WaterSim& sim, vec3 lo, vec3 hi) {
    const float c = float(sim.cellSize());
    const float ox = float(sim.origin().x);
    const float oz = float(sim.origin().y);
    const float boxH = hi.y - lo.y;
    if (!(boxH > 0.0f) || !std::isfinite(lo.x) || !std::isfinite(lo.z) || !std::isfinite(hi.x) ||
        !std::isfinite(hi.z) || !std::isfinite(lo.y) || !std::isfinite(hi.y))
        return;
    // The cell index range [first, end) overlapping [a, b) along one axis, clamped to the grid.
    const auto span = [c](float a, float b, float origin, uint32_t n, uint32_t& first,
                          uint32_t& end) {
        first = uint32_t(std::clamp(std::floor((a - origin) / c), 0.0f, float(n)));
        end = uint32_t(std::clamp(std::ceil((b - origin) / c), 0.0f, float(n)));
    };
    uint32_t i0 = 0, i1 = 0, k0 = 0, k1 = 0;
    span(lo.x, hi.x, ox, sim.width(), i0, i1);
    span(lo.z, hi.z, oz, sim.depth(), k0, k1);
    for (uint32_t k = k0; k < k1; ++k) {
        const float z0 = oz + float(k) * c;
        const float overlapZ = std::min(hi.z, z0 + c) - std::max(lo.z, z0);
        if (!(overlapZ > 0.0f))
            continue;
        for (uint32_t i = i0; i < i1; ++i) {
            const float x0 = ox + float(i) * c;
            const float overlapX = std::min(hi.x, x0 + c) - std::max(lo.x, x0);
            if (!(overlapX > 0.0f))
                continue;
            const float covered = overlapX * overlapZ / (c * c);
            // The box is the submerged part: a fixed thickness, independent of the level.
            sim.addLoad(i, k, boxH * covered);
        }
    }
}

} // namespace tv::water
