// M9 physics (physics/scene.hpp): the rigid-body scene, its step, sleeping and baking.
#include "physics/scene.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numeric>
#include <utility>

#include "voxel/object.hpp"

namespace tv::physics {
namespace {

constexpr float kEps = 1e-6f;

mat3 zeroMat3() {
    mat3 z;
    for (auto& row : z.m)
        for (float& e : row)
            e = 0.0f;
    return z;
}

// One side of a contact for the solver: a dynamic awake body, or the static world / a
// sleeping body (body == nullptr: no velocity, no mass, no lever arm).
struct Endpoint {
    RigidBody* body = nullptr;
    float invMass = 0.0f;
    mat3 invInertia = zeroMat3();
};

vec3 leverArm(const Endpoint& e, vec3 point) {
    return e.body ? point - e.body->position : vec3{};
}

vec3 pointVelocity(const Endpoint& e, vec3 r) {
    if (!e.body)
        return {};
    return e.body->linearVelocity + cross(e.body->angularVelocity, r);
}

// Effective inverse mass along direction n at lever arm r (the k term of the solver).
float effectiveMass(const Endpoint& e, vec3 r, vec3 n) {
    if (!e.body)
        return 0.0f;
    return e.invMass + dot(n, cross(e.invInertia * cross(r, n), r));
}

// Applies impulse P at lever arm r: sign +1 for the A side (vA += invMA P), -1 for B.
void applyImpulse(const Endpoint& e, vec3 r, vec3 P, float sign) {
    if (!e.body || e.invMass == 0.0f)
        return;
    e.body->linearVelocity = e.body->linearVelocity + P * (sign * e.invMass);
    e.body->angularVelocity = e.body->angularVelocity + (e.invInertia * cross(r, P)) * sign;
}

// Friction basis of the relative velocity: t1 along its tangential part (or any direction
// perpendicular to n), t2 = n x t1.
void tangentBasis(vec3 vRel, vec3 n, vec3& t1, vec3& t2) {
    const vec3 vt = vRel - n * dot(vRel, n);
    const float len = length(vt);
    if (len > 1e-6f) {
        t1 = vt / len;
    } else {
        const vec3 a = std::fabs(n.x) < 0.9f ? vec3{1.0f, 0.0f, 0.0f} : vec3{0.0f, 1.0f, 0.0f};
        t1 = normalize(cross(a, n));
    }
    t2 = cross(n, t1);
}

struct Manifold {
    uint32_t a = 0;               // body index (lower of a pair)
    uint32_t b = kWorldBody;      // body index, or kWorldBody
    float margin = 0.0f;          // speculative margin used to find the contacts
    std::vector<Contact> contacts;
    std::vector<float> lambdaN;
    std::vector<std::array<float, 2>> lambdaT;
    std::vector<std::array<vec3, 2>> basis; // friction basis per contact, fixed for the substep
};

uint64_t pairKey(uint32_t a, uint32_t b) {
    return (uint64_t(a) << 32) | uint64_t(b);
}

// World bounds of a body (voxel::ObjectSlot rule); false if the slot is inactive.
bool worldBoundsOf(const RigidBody& body, voxel::Aabb& out) {
    const voxel::SceneObject obj{body.shape.get(), body.transform(), body.transform()};
    const auto slots = voxel::makeSlots(std::span<const voxel::SceneObject>(&obj, 1));
    if (!slots[0].active)
        return false;
    out = slots[0].worldBounds;
    return true;
}

bool overlaps(const voxel::Aabb& a, const voxel::Aabb& b) {
    return a.min.x <= b.max.x && a.max.x >= b.min.x && a.min.y <= b.max.y &&
           a.max.y >= b.min.y && a.min.z <= b.max.z && a.max.z >= b.min.z;
}

voxel::Aabb grown(voxel::Aabb box, float m) {
    box.min = box.min - vec3{m, m, m};
    box.max = box.max + vec3{m, m, m};
    return box;
}

voxel::quat normalizedQuat(voxel::quat q) {
    const double n = std::sqrt(double(q.x) * q.x + double(q.y) * q.y + double(q.z) * q.z +
                               double(q.w) * q.w);
    if (!(n > 0.0))
        return voxel::quat{};
    voxel::quat r;
    r.x = float(q.x / n);
    r.y = float(q.y / n);
    r.z = float(q.z / n);
    r.w = float(q.w / n);
    return r;
}

} // namespace

PhysicsScene::PhysicsScene(const PhysicsSettings& settings) : m_settings(settings) {}

uint32_t PhysicsScene::addBody(std::unique_ptr<voxel::VoxelTree> shape, vec3 origin,
                               vec3 linearVelocity, vec3 angularVelocity) {
    assert(shape && shape->rootLevel() <= voxel::kMaxObjectRootLevel);
    RigidBody body;
    body.shape = std::move(shape);
    const voxel::TreeView view(*body.shape);
    body.massProps = computeMassProperties(view, m_settings.density);
    assert(body.massProps.voxels > 0);
    body.collision = buildCollisionShape(view, m_settings.minCellSize);
    body.invMass = body.massProps.mass > 0.0 ? float(1.0 / body.massProps.mass) : 0.0f;
    body.invInertiaLocal = inverse(body.massProps.inertia);
    body.position = origin + body.massProps.centreOfMass;
    body.orientation = voxel::quat{};
    body.linearVelocity = linearVelocity;
    body.angularVelocity = angularVelocity;
    body.awake = true;
    body.sleepTimer = 0.0f;
    body.touchingWorld = false;
    body.prevTransform = body.transform();

    uint32_t id = uint32_t(m_slots.size());
    for (uint32_t i = 0; i < m_slots.size(); ++i) {
        if (!m_slots[i] && m_freedAtStep[i] + 2 <= m_stepCount) {
            id = i;
            break;
        }
    }
    if (id == m_slots.size()) {
        m_slots.emplace_back();
        m_freedAtStep.push_back(0);
    }
    m_slots[id] = std::move(body);
    return id;
}

void PhysicsScene::removeBody(uint32_t id) {
    if (id >= m_slots.size() || !m_slots[id])
        return;
    if (m_slots[id]->shape)
        m_retired.push_back(std::move(m_slots[id]->shape));
    m_slots[id].reset();
    m_freedAtStep[id] = m_stepCount;
    m_warm.clear();
}

RigidBody* PhysicsScene::body(uint32_t id) {
    return id < m_slots.size() && m_slots[id] ? &*m_slots[id] : nullptr;
}

const RigidBody* PhysicsScene::body(uint32_t id) const {
    return id < m_slots.size() && m_slots[id] ? &*m_slots[id] : nullptr;
}

uint32_t PhysicsScene::slotCount() const {
    return uint32_t(m_slots.size());
}

uint32_t PhysicsScene::bodyCount() const {
    uint32_t count = 0;
    for (const auto& s : m_slots)
        count += s ? 1u : 0u;
    return count;
}

void PhysicsScene::wakeInBox(ivec3 lo, ivec3 hi) {
    const voxel::Aabb box{vec3(lo), vec3(hi)};
    for (auto& slot : m_slots) {
        if (!slot || slot->awake)
            continue;
        voxel::Aabb bounds;
        if (!worldBoundsOf(*slot, bounds) || !overlaps(bounds, box))
            continue;
        slot->awake = true;
        slot->sleepTimer = 0.0f;
    }
}

StepStats PhysicsScene::step(voxel::World& world) {
    StepStats stats;
    ++m_stepCount;
    const PhysicsSettings cfg = m_settings;
    const uint32_t n = uint32_t(m_slots.size());
    const uint32_t substeps = std::max<uint32_t>(cfg.substeps, 1u);
    const float h = cfg.dt / float(substeps);
    const WorldCells cells(world); // the world is only edited after the substeps

    std::vector<Manifold> manifolds; // of the current substep; after the loop, the last one
    std::vector<Contact> scratch;
    std::vector<voxel::Aabb> bounds(n);
    std::vector<uint8_t> hasBounds(n, 0);
    std::vector<float> margin(n, 0.0f);
    std::vector<Endpoint> endpoints(n);

    for (uint32_t sub = 0; sub < substeps; ++sub) {
        // 1. Velocities: gravity, damping, speed cap.
        for (auto& slot : m_slots) {
            if (!slot || !slot->awake)
                continue;
            RigidBody& b = *slot;
            b.linearVelocity = b.linearVelocity + cfg.gravity * h;
            b.linearVelocity = b.linearVelocity * (1.0f / (1.0f + h * cfg.linearDamping));
            b.angularVelocity = b.angularVelocity * (1.0f / (1.0f + h * cfg.angularDamping));
            const float cellSize = float(b.collision.cellSize);
            const float cap = cfg.maxCellsPerSubstep * cellSize / h;
            const float speed = length(b.linearVelocity);
            if (speed > cap)
                b.linearVelocity = b.linearVelocity * (cap / speed);
        }

        // Bounds and margins (after the velocity step, as the contacts are found).
        for (uint32_t i = 0; i < n; ++i) {
            RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            hasBounds[i] = (b && worldBoundsOf(*b, bounds[i])) ? 1 : 0;
            margin[i] = 0.0f;
            if (b && b->awake) {
                const float reach = cfg.maxCellsPerSubstep * float(b->collision.cellSize);
                margin[i] = std::min(length(b->linearVelocity) * h, reach);
            }
        }

        // 2. Contacts. The previous substep's impulses are the warm-start source.
        auto previous = std::move(m_warm);
        m_warm.clear();
        manifolds.clear();
        for (uint32_t i = 0; i < n; ++i) {
            RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            if (!b || !b->awake)
                continue;
            scratch.clear();
            collideWorld(*b, cells, margin[i], scratch);
            b->touchingWorld = !scratch.empty();
            if (scratch.empty())
                continue;
            const uint32_t keep = reduceContacts(std::span<Contact>(scratch), kMaxManifoldContacts);
            scratch.resize(keep);
            Manifold m;
            m.a = i;
            m.b = kWorldBody;
            m.margin = margin[i];
            m.contacts = scratch;
            manifolds.push_back(std::move(m));
        }
        for (uint32_t a = 0; a < n; ++a) {
            if (!hasBounds[a])
                continue;
            for (uint32_t b = a + 1; b < n; ++b) {
                if (!hasBounds[b])
                    continue;
                RigidBody& A = *m_slots[a];
                RigidBody& B = *m_slots[b];
                if (!A.awake && !B.awake)
                    continue;
                if (!overlaps(grown(bounds[a], margin[a]), grown(bounds[b], margin[b])))
                    continue;
                scratch.clear();
                collideBodies(A, B, margin[a] + margin[b], scratch);
                if (scratch.empty())
                    continue;
                const uint32_t keep =
                    reduceContacts(std::span<Contact>(scratch), kMaxManifoldContacts);
                scratch.resize(keep);
                bool penetrating = false;
                for (const Contact& c : scratch)
                    penetrating = penetrating || c.separation < 0.0f;
                if (penetrating) {
                    for (RigidBody* sleeper : {&A, &B}) {
                        if (!sleeper->awake) {
                            sleeper->awake = true;
                            sleeper->sleepTimer = 0.0f;
                        }
                    }
                }
                Manifold m;
                m.a = a;
                m.b = b;
                m.margin = margin[a] + margin[b];
                m.contacts = scratch;
                manifolds.push_back(std::move(m));
            }
        }

        // Endpoints of the solve (after any wake-ups): awake bodies move, others are static.
        for (uint32_t i = 0; i < n; ++i) {
            RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            endpoints[i] = Endpoint{};
            if (b && b->awake)
                endpoints[i] = Endpoint{b, b->invMass, b->invInertiaWorld()};
        }

        // 3. Warm start.
        for (Manifold& m : manifolds) {
            const size_t count = m.contacts.size();
            m.lambdaN.assign(count, 0.0f);
            m.lambdaT.assign(count, std::array<float, 2>{0.0f, 0.0f});
            m.basis.resize(count);
            const Endpoint A = endpoints[m.a];
            const Endpoint B = m.b == kWorldBody ? Endpoint{} : endpoints[m.b];
            const auto it = previous.find(pairKey(m.a, m.b));
            for (size_t k = 0; k < count; ++k) {
                const Contact& c = m.contacts[k];
                const vec3 rA = leverArm(A, c.point);
                const vec3 rB = leverArm(B, c.point);
                vec3 t1, t2;
                tangentBasis(pointVelocity(A, rA) - pointVelocity(B, rB), c.normal, t1, t2);
                m.basis[k] = {t1, t2};
                if (it == previous.end())
                    continue;
                for (const PhysicsScene::CachedContact& cc : it->second) {
                    if (cc.feature != c.feature)
                        continue;
                    m.lambdaN[k] = cc.normalImpulse;
                    m.lambdaT[k] = {cc.tangentImpulse[0], cc.tangentImpulse[1]};
                    break;
                }
                if (m.lambdaN[k] == 0.0f && m.lambdaT[k][0] == 0.0f && m.lambdaT[k][1] == 0.0f)
                    continue;
                const vec3 P = c.normal * m.lambdaN[k] + t1 * m.lambdaT[k][0] + t2 * m.lambdaT[k][1];
                applyImpulse(A, rA, P, 1.0f);
                applyImpulse(B, rB, P, -1.0f);
            }
        }

        // 4. Solve.
        for (uint32_t iter = 0; iter < cfg.velocityIterations; ++iter) {
            for (Manifold& m : manifolds) {
                const Endpoint A = endpoints[m.a];
                const Endpoint B = m.b == kWorldBody ? Endpoint{} : endpoints[m.b];
                for (size_t k = 0; k < m.contacts.size(); ++k) {
                    const Contact& c = m.contacts[k];
                    const vec3 nrm = c.normal;
                    const vec3 rA = leverArm(A, c.point);
                    const vec3 rB = leverArm(B, c.point);

                    // Normal: approach until touching (speculative), push out when penetrating.
                    const float vn = dot(pointVelocity(A, rA) - pointVelocity(B, rB), nrm);
                    const float kN = effectiveMass(A, rA, nrm) + effectiveMass(B, rB, nrm);
                    if (kN > kEps) {
                        const float s = c.separation;
                        const float vTarget =
                            s > 0.0f ? -s / h
                                     : std::min(cfg.baumgarte / h * std::max(-s - cfg.slop, 0.0f),
                                                cfg.maxCorrection);
                        const float lambda = m.lambdaN[k];
                        const float next = std::max(lambda + (vTarget - vn) / kN, 0.0f);
                        m.lambdaN[k] = next;
                        const vec3 P = nrm * (next - lambda);
                        applyImpulse(A, rA, P, 1.0f);
                        applyImpulse(B, rB, P, -1.0f);
                    }

                    // Friction: Coulomb box of the normal impulse, along t1 then t2 (the
                    // basis of the substep, so the accumulated impulses stay meaningful).
                    const float limit = cfg.friction * m.lambdaN[k];
                    const vec3 tangents[2] = {m.basis[k][0], m.basis[k][1]};
                    for (int t = 0; t < 2; ++t) {
                        const vec3 T = tangents[t];
                        const float kT = effectiveMass(A, rA, T) + effectiveMass(B, rB, T);
                        if (kT <= kEps)
                            continue;
                        const float vt = dot(pointVelocity(A, rA) - pointVelocity(B, rB), T);
                        const float old = m.lambdaT[k][t];
                        const float next = std::clamp(old - vt / kT, -limit, limit);
                        m.lambdaT[k][t] = next;
                        const vec3 P = T * (next - old);
                        applyImpulse(A, rA, P, 1.0f);
                        applyImpulse(B, rB, P, -1.0f);
                    }
                }
            }
        }

        // Store this substep's impulses for the next substep's warm start.
        for (const Manifold& m : manifolds) {
            auto& cache = m_warm[pairKey(m.a, m.b)];
            cache.resize(m.contacts.size());
            for (size_t k = 0; k < m.contacts.size(); ++k) {
                cache[k].feature = m.contacts[k].feature;
                cache[k].normalImpulse = m.lambdaN[k];
                cache[k].tangentImpulse[0] = m.lambdaT[k][0];
                cache[k].tangentImpulse[1] = m.lambdaT[k][1];
            }
        }

        // 5. Positions.
        for (auto& slot : m_slots) {
            if (!slot || !slot->awake)
                continue;
            RigidBody& b = *slot;
            b.position = b.position + b.linearVelocity * h;
            const voxel::quat spin{b.angularVelocity.x, b.angularVelocity.y, b.angularVelocity.z,
                                   0.0f};
            const voxel::quat dq = voxel::quatMultiply(spin, b.orientation);
            voxel::quat q = b.orientation;
            q.x += 0.5f * h * dq.x;
            q.y += 0.5f * h * dq.y;
            q.z += 0.5f * h * dq.z;
            q.w += 0.5f * h * dq.w;
            b.orientation = normalizedQuat(q);
        }
    }

    stats.manifolds = uint32_t(manifolds.size());
    for (const Manifold& m : manifolds)
        stats.contacts += uint32_t(m.contacts.size());

    // Sleeping: islands are the components of the last substep's body-body manifolds with
    // a contact closer than its margin (the world does not connect islands).
    std::vector<uint32_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0u);
    auto find = [&parent](uint32_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (const Manifold& m : manifolds) {
        if (m.b == kWorldBody)
            continue;
        const bool close = std::any_of(m.contacts.begin(), m.contacts.end(),
                                       [&](const Contact& c) { return c.separation < m.margin; });
        if (!close)
            continue;
        const uint32_t ra = find(m.a), rb = find(m.b);
        if (ra != rb)
            parent[std::max(ra, rb)] = std::min(ra, rb);
    }
    std::vector<std::vector<uint32_t>> islands(n);
    for (uint32_t i = 0; i < n; ++i)
        if (m_slots[i])
            islands[find(i)].push_back(i);

    for (uint32_t root = 0; root < n; ++root) {
        const auto& members = islands[root];
        if (members.empty())
            continue;
        bool anyAwake = false, calm = true;
        for (uint32_t i : members) {
            RigidBody& b = *m_slots[i];
            if (!b.awake) {
                b.sleepTimer += cfg.dt;
                continue;
            }
            anyAwake = true;
            if (length(b.linearVelocity) >= cfg.sleepLinear ||
                length(b.angularVelocity) >= cfg.sleepAngular)
                calm = false;
        }
        if (!anyAwake)
            continue;
        bool rested = true;
        for (uint32_t i : members) {
            RigidBody& b = *m_slots[i];
            if (!b.awake)
                continue;
            b.sleepTimer = calm ? b.sleepTimer + cfg.dt : 0.0f;
            rested = rested && b.sleepTimer >= cfg.sleepTime;
        }
        if (!rested)
            continue;
        for (uint32_t i : members) {
            RigidBody& b = *m_slots[i];
            if (!b.awake)
                continue;
            b.awake = false;
            b.linearVelocity = {};
            b.angularVelocity = {};
        }
    }

    // Bake: resting bodies touching the world are written into it and removed.
    bool haveBox = false;
    for (uint32_t i = 0; cfg.bake && i < n; ++i) {
        RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
        if (!b || b->awake || !b->touchingWorld)
            continue;
        if (b->sleepTimer < cfg.sleepTime + cfg.bakeAfter)
            continue;
        ivec3 lo{}, hi{};
        bakeInto(*b, world, lo, hi);
        if (!haveBox) {
            stats.bakedLo = lo;
            stats.bakedHi = hi;
            haveBox = true;
        } else {
            stats.bakedLo = min(stats.bakedLo, lo);
            stats.bakedHi = max(stats.bakedHi, hi);
        }
        stats.baked.push_back(i);
        // Bodies resting on or next to the baked voxels re-check their contacts.
        wakeInBox(lo, hi);
        removeBody(i);
    }

    for (const auto& slot : m_slots)
        stats.awakeBodies += (slot && slot->awake) ? 1u : 0u;
    return stats;
}

void PhysicsScene::sceneObjects(std::vector<voxel::SceneObject>& out) const {
    out.assign(m_slots.size(), voxel::SceneObject{});
    for (size_t s = 0; s < m_slots.size(); ++s) {
        if (!m_slots[s])
            continue;
        const RigidBody& b = *m_slots[s];
        out[s].shape = b.shape.get();
        out[s].transform = b.transform();
        out[s].prevTransform = b.prevTransform;
    }
}

void PhysicsScene::markFrame() {
    for (auto& slot : m_slots)
        if (slot)
            slot->prevTransform = slot->transform();
}

std::vector<std::unique_ptr<voxel::VoxelTree>> PhysicsScene::takeRetiredShapes() {
    return std::exchange(m_retired, {});
}

uint64_t bakeInto(const RigidBody& body, voxel::World& world, ivec3& lo, ivec3& hi) {
    lo = ivec3{};
    hi = ivec3{};
    if (!body.shape)
        return 0;
    voxel::Aabb bounds;
    if (!worldBoundsOf(body, bounds))
        return 0;
    const int32_t extent = world.extent();
    lo = max(floorToInt(bounds.min), ivec3{0, 0, 0});
    hi = min(floorToInt(bounds.max) + ivec3{1, 1, 1}, ivec3{extent, extent, extent});
    hi = max(hi, lo);

    const voxel::Mat3x4 toObject = voxel::worldToObject(body.transform());
    uint64_t written = 0;
    for (int32_t z = lo.z; z < hi.z; ++z)
        for (int32_t y = lo.y; y < hi.y; ++y)
            for (int32_t x = lo.x; x < hi.x; ++x) {
                const ivec3 w{x, y, z};
                if (world.get(w))
                    continue;
                const vec3 local = voxel::transformPoint(
                    toObject, vec3{float(x) + 0.5f, float(y) + 0.5f, float(z) + 0.5f});
                const ivec3 v = floorToInt(local);
                if (!body.shape->contains(v))
                    continue;
                const auto attr = body.shape->get(v);
                if (!attr)
                    continue;
                if (world.set(w, *attr))
                    ++written;
            }
    return written;
}

} // namespace tv::physics
