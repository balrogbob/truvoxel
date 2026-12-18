// Buoyancy, drag and hull loads (water/buoyancy.hpp, docs/PLAN.md §6.4).
#include "water/buoyancy.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "physics/body.hpp"
#include "voxel/object.hpp"

namespace tv::water {

namespace {

// Buoyancy and drag of every awake body with a sensed level, at its current pose (one substep).
void substepForces(physics::PhysicsScene& scene, const WaterSim& sim,
                   const std::unordered_map<uint32_t, float>& sensedLevels,
                   const BuoyancySettings& settings, float h) {
    const vec3 up = -scene.settings().gravity;
    for (const auto& [id, sensed] : sensedLevels) {
        physics::RigidBody* body = scene.body(id);
        if (!body || !body->awake)
            continue;
        const physics::CollisionShape& col = body->collision;
        const float cs = float(col.cellSize);
        const float cellVol = cs * cs * cs;
        const voxel::Mat3x4 toWorld = voxel::objectToWorld(body->transform());
        double submerged = 0.0;
        uint64_t solid = 0;
        for (int32_t z = col.cellLo.z; z < col.cellHi.z; ++z) {
            for (int32_t y = col.cellLo.y; y < col.cellHi.y; ++y) {
                for (int32_t x = col.cellLo.x; x < col.cellHi.x; ++x) {
                    if (!col.solidCell(ivec3{x, y, z}))
                        continue;
                    ++solid;
                    const vec3 local{(float(x) + 0.5f) * cs, (float(y) + 0.5f) * cs,
                                     (float(z) + 0.5f) * cs};
                    const vec3 p = voxel::transformPoint(toWorld, local);
                    uint32_t i = 0, k = 0;
                    // Wet: water or a body's load over the bed (a body that pushed the
                    // water out of a column still floats on it).
                    if (!sim.cellAt(p.x, p.z, i, k) || sim.depthAt(i, k) + sim.load(i, k) <= 0.0f)
                        continue;
                    const float f = std::clamp((sensed - (p.y - 0.5f * cs)) / cs, 0.0f, 1.0f);
                    const float vol = f * cellVol;
                    if (!(vol > 0.0f))
                        continue;
                    submerged += double(vol);
                    scene.addForce(id, up * (settings.waterDensity * vol), p);
                }
            }
        }
        if (submerged > 0.0 && solid > 0) {
            // Drag in proportion to the submerged fraction of the solid cells.
            const float frac = std::min(1.0f, float(submerged / (double(solid) * double(cellVol))));
            const float mass = float(body->massProps.mass);
            scene.addForce(id, body->linearVelocity * (-settings.linearDrag * frac * mass),
                           body->position);
            // Quadratic drag on the submerged cross-section (sum V)^(2/3), capped so that one
            // substep at most halves the speed.
            const float speed = length(body->linearVelocity);
            if (speed > 0.0f && h > 0.0f) {
                const float area = std::cbrt(float(submerged));
                const float quad = settings.quadraticDrag * settings.waterDensity * area * area * speed * speed;
                const float magnitude = std::min(quad, mass * speed / (2.0f * h));
                scene.addForce(id, body->linearVelocity * (-magnitude / speed), body->position);
            }
            const physics::mat3 R = physics::rotationMatrix(body->orientation);
            const physics::mat3 inertiaWorld = R * body->massProps.inertia * physics::transpose(R);
            scene.addTorque(id, (inertiaWorld * body->angularVelocity) * (-settings.angularDrag * frac));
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
    std::vector<float> levels(size_t(W) * D);
    for (uint32_t k = 0; k < D; ++k)
        for (uint32_t i = 0; i < W; ++i)
            levels[i + size_t(W) * k] = sim.level(i, k);
    sim.clearLoads();
    BuoyancyStats st{};
    // Wet: the pre-call level (water and the previous loads) is over the bed.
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

    struct CellSample {
        vec3 p;           // world centre of a solid collision cell
        uint32_t i, k;    // the water cell under it
    };
    std::vector<CellSample> samples;
    std::vector<uint32_t> footprint;   // sorted water cell indices under the body
    for (uint32_t id = 0; id < scene.slotCount(); ++id) {
        physics::RigidBody* body = scene.body(id);
        if (!body) {
            state.sleepLevel.erase(id);
            state.sensedLevel.erase(id);
            continue;
        }
        const physics::CollisionShape& col = body->collision;
        const float cs = float(col.cellSize);
        const float cellVol = cs * cs * cs;
        const voxel::Mat3x4 toWorld = voxel::objectToWorld(body->transform());
        const bool awake = body->awake;

        // Pass 1: the solid cells over water and the body's footprint on the grid.
        samples.clear();
        footprint.clear();
        for (int32_t z = col.cellLo.z; z < col.cellHi.z; ++z) {
            for (int32_t y = col.cellLo.y; y < col.cellHi.y; ++y) {
                for (int32_t x = col.cellLo.x; x < col.cellHi.x; ++x) {
                    if (!col.solidCell(ivec3{x, y, z}))
                        continue;
                    const vec3 local{(float(x) + 0.5f) * cs, (float(y) + 0.5f) * cs,
                                     (float(z) + 0.5f) * cs};
                    const vec3 p = voxel::transformPoint(toWorld, local);
                    uint32_t i = 0, k = 0;
                    if (!sim.cellAt(p.x, p.z, i, k) || !wet(i + W * k))
                        continue;
                    samples.push_back({p, i, k});
                    footprint.push_back(i + W * k);
                }
            }
        }
        std::sort(footprint.begin(), footprint.end());
        footprint.erase(std::unique(footprint.begin(), footprint.end()), footprint.end());

        // The sensed level: the mean pre-call level of the wet cells around the footprint
        // (8-neighbours not in it, once per adjacency), i.e. the water beside the body, which the
        // body's own load does not lift at once. No such cell: the mean over the footprint.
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
        if (ringCount == 0) {
            for (uint32_t idx : footprint) {
                ringSum += double(levels[idx]);
                ++ringCount;
            }
        }
        const float ring = ringCount > 0 ? float(ringSum / double(ringCount)) : 0.0f;
        // Low-pass filtered per body (time constant levelSmoothing): the water beside a body
        // answers its push within a substep, and buoyancy from that level one frame late pumps a
        // self-sustained bob; filtered, bodies ride the swell but not their own ripples.
        float sensed = ring;
        if (ringCount > 0) {
            const auto it = state.sensedLevel.find(id);
            if (it == state.sensedLevel.end() || settings.levelSmoothing <= 0.0f) {
                state.sensedLevel[id] = ring;
            } else {
                const float a = 1.0f - std::exp(-dt / settings.levelSmoothing);
                it->second += a * (ring - it->second);
                sensed = it->second;
            }
        } else {
            state.sensedLevel.erase(id);
        }

        // Pass 2: buoyancy and loads from the submersion below the sensed level.
        double submerged = 0.0;
        for (const CellSample& smp : samples) {
            const float f = std::clamp((sensed - (smp.p.y - 0.5f * cs)) / cs, 0.0f, 1.0f);
            const float vol = f * cellVol;
            if (!(vol > 0.0f))
                continue;
            sim.addLoad(smp.i, smp.k, vol / c2);
            submerged += double(vol);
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
    // setForceHook), against the levels sensed above (fixed for the step).
    scene.setForceHook([simPtr = &sim, sensed = state.sensedLevel, settings](
                           physics::PhysicsScene& sc, float h) {
        substepForces(sc, *simPtr, sensed, settings, h);
    });
}

void addBoxLoad(WaterSim& sim, vec3 lo, vec3 hi) {
    const float c = float(sim.cellSize());
    const float ox = float(sim.origin().x);
    const float oz = float(sim.origin().y);
    const float boxH = hi.y - lo.y;
    if (!(boxH > 0.0f))
        return;
    for (uint32_t k = 0; k < sim.depth(); ++k) {
        const float z0 = oz + float(k) * c;
        const float overlapZ = std::min(hi.z, z0 + c) - std::max(lo.z, z0);
        if (!(overlapZ > 0.0f))
            continue;
        for (uint32_t i = 0; i < sim.width(); ++i) {
            const float x0 = ox + float(i) * c;
            const float overlapX = std::min(hi.x, x0 + c) - std::max(lo.x, x0);
            if (!(overlapX > 0.0f))
                continue;
            const float covered = overlapX * overlapZ / (c * c);
            // The part of the box below the cell's level presses on the column.
            const float thickness = std::clamp(sim.level(i, k) - lo.y, 0.0f, boxH);
            if (thickness > 0.0f)
                sim.addLoad(i, k, thickness * covered);
        }
    }
}

} // namespace tv::water
