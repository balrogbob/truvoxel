// M9 physics (physics/scene.hpp): the rigid-body scene, its step, sleeping and baking.
#include "physics/scene.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "voxel/object.hpp"

namespace tv::physics {
namespace {

constexpr float kEps = 1e-6f;
constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kFrictionBasisSpeed = 1.0f; // voxels / s: below it the friction basis is from n
constexpr float kBakeSnapAngle = 0.05f;     // rad: bake alignment (scene.hpp)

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
void applyContactImpulse(const Endpoint& e, vec3 r, vec3 P, float sign) {
    if (!e.body || e.invMass == 0.0f)
        return;
    e.body->linearVelocity = e.body->linearVelocity + P * (sign * e.invMass);
    e.body->angularVelocity = e.body->angularVelocity + (e.invInertia * cross(r, P)) * sign;
}

// Friction basis of a contact: t1 along the tangential part of vRel when that is at least
// kFrictionBasisSpeed; otherwise (a resting contact, where vRel's tangential part is noise) a
// deterministic t1 = normalize(n x e), e the unit axis of the smallest |n| component. t2 = n x t1.
void tangentBasis(vec3 vRel, vec3 n, vec3& t1, vec3& t2) {
    const vec3 vt = vRel - n * dot(vRel, n);
    const float speed = length(vt);
    if (speed >= kFrictionBasisSpeed) {
        t1 = vt / speed;
    } else {
        int k = 0;
        for (int a = 1; a < 3; ++a)
            if (std::fabs(n[a]) < std::fabs(n[k]))
                k = a;
        vec3 axis{};
        axis[k] = 1.0f;
        t1 = normalize(cross(n, axis));
    }
    t2 = cross(n, t1);
}

uint64_t pairKey(uint32_t a, uint32_t b) {
    return (uint64_t(a) << 32) | uint64_t(b);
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

float quatDot(voxel::quat a, voxel::quat b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// The 8 corners of a box (x fastest).
std::array<vec3, 8> cornersOf(const voxel::Aabb& box) {
    std::array<vec3, 8> c{};
    for (int k = 0; k < 8; ++k)
        c[k] = vec3{(k & 1) != 0 ? box.max.x : box.min.x, (k & 2) != 0 ? box.max.y : box.min.y,
                    (k & 4) != 0 ? box.max.z : box.min.z};
    return c;
}

bool hasLocalBounds(const voxel::Aabb& box) {
    return box.min.x < box.max.x && box.min.y < box.max.y && box.min.z < box.max.z;
}

// Max distance from the centre of mass to a corner of the local bounds: the body's reach R.
float boundsRadius(const RigidBody& body) {
    float r2 = 0.0f;
    for (const vec3 c : cornersOf(body.localBounds)) {
        const vec3 d = c - body.massProps.centreOfMass;
        r2 = std::max(r2, dot(d, d));
    }
    return std::sqrt(r2);
}

// World bounds of a body, with the voxel::ObjectSlot rule (same arithmetic as makeSlots, from
// the cached local bounds); false for a body without a shape.
bool worldBoundsOf(const RigidBody& body, voxel::Aabb& out) {
    if (!body.shape || !hasLocalBounds(body.localBounds))
        return false;
    const voxel::Mat3x4 m = voxel::objectToWorld(body.transform());
    vec3 mn{kInf, kInf, kInf};
    vec3 mx{-kInf, -kInf, -kInf};
    for (const vec3 c : cornersOf(body.localBounds)) {
        const vec3 w = voxel::transformPoint(m, c);
        mn = min(mn, w);
        mx = max(mx, w);
    }
    float mag = 0.0f;
    for (int a = 0; a < 3; ++a)
        mag = std::max({mag, std::fabs(mn[a]), std::fabs(mx[a]), std::fabs(body.position[a])});
    const float pad = voxel::kObjectBoundsPad + voxel::kObjectBoundsPadRel * mag;
    out.min = mn - vec3{pad, pad, pad};
    out.max = mx + vec3{pad, pad, pad};
    return true;
}

// The 24 rotations that map the coordinate axes onto themselves, as unit quaternions (one of
// each +-q pair), generated by closure from the quarter turns about x, y and z.
const std::vector<voxel::quat>& axisAlignedRotations() {
    static const std::vector<voxel::quat> table = [] {
        const float s = std::sqrt(0.5f);
        const voxel::quat gens[3] = {{s, 0.0f, 0.0f, s}, {0.0f, s, 0.0f, s}, {0.0f, 0.0f, s, s}};
        std::vector<voxel::quat> set{voxel::quat{}};
        for (size_t i = 0; i < set.size(); ++i)
            for (const voxel::quat& g : gens) {
                const voxel::quat p = voxel::quatMultiply(g, set[i]);
                const bool known = std::any_of(set.begin(), set.end(), [&](const voxel::quat& q) {
                    return std::fabs(quatDot(p, q)) > 1.0f - 1e-4f;
                });
                if (!known)
                    set.push_back(p);
            }
        return set;
    }();
    return table;
}

// Bake alignment (scene.hpp): a body within kBakeSnapAngle of an axis-aligned rotation is
// snapped to it, and shifted by a whole-voxel amount so that the min corner of its world
// bounds (unpadded) is integral.
void snapForBake(RigidBody& body) {
    const std::vector<voxel::quat>& rotations = axisAlignedRotations();
    size_t best = 0;
    float bestDot = -1.0f;
    for (size_t k = 0; k < rotations.size(); ++k) {
        const float d = std::fabs(quatDot(body.orientation, rotations[k]));
        if (d > bestDot) {
            bestDot = d;
            best = k;
        }
    }
    const float angle = 2.0f * std::acos(std::min(bestDot, 1.0f));
    if (!(angle < kBakeSnapAngle))
        return;
    body.orientation = rotations[best];
    const voxel::Mat3x4 m = voxel::objectToWorld(body.transform());
    vec3 mn{kInf, kInf, kInf};
    for (const vec3 c : cornersOf(body.localBounds))
        mn = min(mn, voxel::transformPoint(m, c));
    body.position = body.position + vec3{std::round(mn.x) - mn.x, std::round(mn.y) - mn.y,
                                         std::round(mn.z) - mn.z};
}

} // namespace

PhysicsScene::PhysicsScene(const PhysicsSettings& settings) : m_settings(settings) {}

uint32_t PhysicsScene::addBody(std::unique_ptr<voxel::VoxelTree> shape, vec3 origin,
                               vec3 linearVelocity, vec3 angularVelocity, float density) {
    assert(shape && shape->rootLevel() <= voxel::kMaxObjectRootLevel);
    RigidBody body;
    body.shape = std::move(shape);
    const voxel::TreeView view(*body.shape);
    ivec3 lo{}, hi{};
    voxel::shapeBounds(view, lo, hi);
    body.localBounds = voxel::Aabb{vec3(lo), vec3(hi)};
    body.massProps = computeMassProperties(view, density > 0.0f ? density : m_settings.density);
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
        if (!m_slots[i] && m_freedAtStep[i] + 2 <= m_stepCount &&
            m_freedAtFrame[i] + 2 <= m_frameCount) {
            id = i;
            break;
        }
    }
    if (id == m_slots.size()) {
        m_slots.emplace_back();
        m_freedAtStep.push_back(0);
        m_freedAtFrame.push_back(0);
    }
    m_slots[id] = std::move(body);
    return id;
}

void PhysicsScene::applyImpulse(uint32_t id, vec3 impulse, vec3 worldPoint) {
    RigidBody* b = body(id);
    if (!b || !b->awake || b->invMass == 0.0f)
        return;
    b->linearVelocity = b->linearVelocity + impulse * b->invMass;
    b->angularVelocity = b->angularVelocity + b->invInertiaWorld() * cross(worldPoint - b->position, impulse);
}

void PhysicsScene::applyAngularImpulse(uint32_t id, vec3 angularImpulse) {
    RigidBody* b = body(id);
    if (!b || !b->awake)
        return;
    b->angularVelocity = b->angularVelocity + b->invInertiaWorld() * angularImpulse;
}

void PhysicsScene::addForce(uint32_t id, vec3 force, vec3 worldPoint) {
    RigidBody* b = body(id);
    if (!b || !b->awake)
        return;
    b->force = b->force + force;
    b->torque = b->torque + cross(worldPoint - b->position, force);
}

void PhysicsScene::addTorque(uint32_t id, vec3 torque) {
    RigidBody* b = body(id);
    if (!b || !b->awake)
        return;
    b->torque = b->torque + torque;
}

void PhysicsScene::clearForceHook() {
    m_forceHook = nullptr;
}

void PhysicsScene::wake(uint32_t id) {
    RigidBody* b = body(id);
    if (!b || b->awake)
        return;
    b->awake = true;
    b->sleepTimer = 0.0f;
}

void PhysicsScene::removeBody(uint32_t id) {
    if (id >= m_slots.size() || !m_slots[id])
        return;
    if (m_slots[id]->shape)
        m_retired.push_back(std::move(m_slots[id]->shape));
    m_slots[id].reset();
    m_freedAtStep[id] = m_stepCount;
    m_freedAtFrame[id] = m_frameCount;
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

    m_active.assign(n, 0);
    m_bounds.resize(n);
    m_grown.resize(n);
    m_margin.assign(n, 0.0f);
    std::vector<Endpoint> endpoints(n);

    for (uint32_t sub = 0; sub < substeps; ++sub) {
        if (m_forceHook)
            m_forceHook(*this, h);
        // 1. Velocities: gravity, external forces (then cleared), damping, speed and spin caps
        // (reach per substep).
        for (auto& slot : m_slots) {
            if (!slot || !slot->awake)
                continue;
            RigidBody& b = *slot;
            b.linearVelocity = b.linearVelocity + cfg.gravity * h;
            if (b.force != vec3{} || b.torque != vec3{}) {
                b.linearVelocity = b.linearVelocity + b.force * (b.invMass * h);
                b.angularVelocity = b.angularVelocity + b.invInertiaWorld() * (b.torque * h);
                b.force = vec3{};
                b.torque = vec3{};
            }
            b.linearVelocity = b.linearVelocity * (1.0f / (1.0f + h * cfg.linearDamping));
            b.angularVelocity = b.angularVelocity * (1.0f / (1.0f + h * cfg.angularDamping));
            const float cap = cfg.maxCellsPerSubstep * float(b.collision.cellSize) / h;
            const float speed = length(b.linearVelocity);
            if (speed > cap)
                b.linearVelocity = b.linearVelocity * (cap / speed);
            // |w| * R <= cap: a spinning body's bounds sweep at most one reach per substep.
            const float R = boundsRadius(b);
            if (R > 0.0f) {
                const float spinCap = cap / R;
                const float spin = length(b.angularVelocity);
                if (spin > spinCap)
                    b.angularVelocity = b.angularVelocity * (spinCap / spin);
            }
        }

        // Bounds and margins (after the velocity step, as the contacts are found).
        m_sweep.clear();
        for (uint32_t i = 0; i < n; ++i) {
            const RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            m_active[i] = (b && worldBoundsOf(*b, m_bounds[i])) ? 1 : 0;
            m_margin[i] = 0.0f;
            if (!m_active[i])
                continue;
            if (b->awake) {
                const float reach = cfg.maxCellsPerSubstep * float(b->collision.cellSize);
                m_margin[i] = std::min(length(b->linearVelocity) * h, reach) +
                              length(b->angularVelocity) * boundsRadius(*b) * h;
            }
            m_grown[i] = grown(m_bounds[i], m_margin[i]);
            m_sweep.push_back(i);
        }

        // 2a. Candidate pairs: a sweep on x over the grown bounds, sorted by (minX, id). A
        // pair needs an awake body and overlapping grown bounds; the pairs end up sorted by
        // (a, b), a < b.
        std::sort(m_sweep.begin(), m_sweep.end(), [this](uint32_t p, uint32_t q) {
            const float xp = m_grown[p].min.x, xq = m_grown[q].min.x;
            return xp < xq || (xp == xq && p < q);
        });
        m_pairs.clear();
        for (size_t p = 0; p < m_sweep.size(); ++p) {
            const uint32_t i = m_sweep[p];
            for (size_t q = p + 1;
                 q < m_sweep.size() && m_grown[m_sweep[q]].min.x <= m_grown[i].max.x; ++q) {
                const uint32_t j = m_sweep[q];
                const uint32_t a = std::min(i, j), b = std::max(i, j);
                if (!m_slots[a]->awake && !m_slots[b]->awake)
                    continue;
                if (!overlaps(m_grown[i], m_grown[j]))
                    continue;
                m_pairs.emplace_back(a, b);
            }
        }
        std::sort(m_pairs.begin(), m_pairs.end());

        // 2b. Body pairs, before any world manifold: a sleeping body in a pair with an awake
        // body wakes when a contact is deeper than -0.5 * slop (noise at rest stays above
        // it). A pair with a body woken by another pair is evaluated too, so the pass repeats
        // until no pair becomes eligible (each pair is evaluated once, at its first chance).
        m_pairDone.assign(m_pairs.size(), 0);
        m_pairManifolds.clear();
        const float wakeDepth = -0.5f * cfg.slop;
        for (bool progress = true; progress;) {
            progress = false;
            for (size_t k = 0; k < m_pairs.size(); ++k) {
                if (m_pairDone[k])
                    continue;
                const uint32_t a = m_pairs[k].first, b = m_pairs[k].second;
                RigidBody& A = *m_slots[a];
                RigidBody& B = *m_slots[b];
                if (!A.awake && !B.awake)
                    continue;
                m_pairDone[k] = 1;
                progress = true;
                m_scratch.clear();
                collideBodies(A, B, m_margin[a] + m_margin[b], m_scratch);
                if (m_scratch.empty())
                    continue;
                const uint32_t keep =
                    reduceContacts(std::span<Contact>(m_scratch), kMaxManifoldContacts);
                m_scratch.resize(keep);
                const bool deep = std::any_of(m_scratch.begin(), m_scratch.end(),
                                              [&](const Contact& c) { return c.separation < wakeDepth; });
                if (deep) {
                    for (RigidBody* sleeper : {&A, &B}) {
                        if (!sleeper->awake) {
                            sleeper->awake = true;
                            sleeper->sleepTimer = 0.0f;
                        }
                    }
                }
                m_pairManifolds.emplace_back();
                Manifold& m = m_pairManifolds.back();
                m.a = a;
                m.b = b;
                m.margin = m_margin[a] + m_margin[b];
                m.contacts.swap(m_scratch);
            }
        }
        std::sort(m_pairManifolds.begin(), m_pairManifolds.end(),
                  [](const Manifold& x, const Manifold& y) {
                      return x.a < y.a || (x.a == y.a && x.b < y.b);
                  });

        // 2c. World manifolds of the awake bodies (after the wake-ups), by body index. They
        // come first in the solver order, then the pairs.
        m_manifolds.clear();
        for (uint32_t i = 0; i < n; ++i) {
            RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            if (!b || !b->awake)
                continue;
            m_scratch.clear();
            collideWorld(*b, cells, m_margin[i], m_scratch);
            b->touchingWorld = !m_scratch.empty();
            if (m_scratch.empty())
                continue;
            const uint32_t keep =
                reduceContacts(std::span<Contact>(m_scratch), kMaxManifoldContacts);
            m_scratch.resize(keep);
            m_manifolds.emplace_back();
            Manifold& m = m_manifolds.back();
            m.a = i;
            m.b = kWorldBody;
            m.margin = m_margin[i];
            m.contacts.swap(m_scratch);
        }
        for (Manifold& m : m_pairManifolds)
            m_manifolds.push_back(std::move(m));
        m_pairManifolds.clear();

        // Endpoints of the solve (after any wake-ups): awake bodies move, others are static.
        for (uint32_t i = 0; i < n; ++i) {
            RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
            endpoints[i] = Endpoint{};
            if (b && b->awake)
                endpoints[i] = Endpoint{b, b->invMass, b->invInertiaWorld()};
        }

        // 3. Warm start. The previous substep's impulses are the source.
        auto previous = std::move(m_warm);
        m_warm.clear();
        for (Manifold& m : m_manifolds) {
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
                    m.lambdaT[k] = {dot(cc.tangentImpulse, t1), dot(cc.tangentImpulse, t2)};
                    break;
                }
                if (m.lambdaN[k] == 0.0f && m.lambdaT[k][0] == 0.0f && m.lambdaT[k][1] == 0.0f)
                    continue;
                const vec3 P = c.normal * m.lambdaN[k] + t1 * m.lambdaT[k][0] + t2 * m.lambdaT[k][1];
                applyContactImpulse(A, rA, P, 1.0f);
                applyContactImpulse(B, rB, P, -1.0f);
            }
        }

        // 4. Solve.
        for (uint32_t iter = 0; iter < cfg.velocityIterations; ++iter) {
            for (Manifold& m : m_manifolds) {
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
                        applyContactImpulse(A, rA, P, 1.0f);
                        applyContactImpulse(B, rB, P, -1.0f);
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
                        applyContactImpulse(A, rA, P, 1.0f);
                        applyContactImpulse(B, rB, P, -1.0f);
                    }
                }
            }
        }

        // Store this substep's impulses for the next substep's warm start (the tangential
        // one as a world vector).
        for (const Manifold& m : m_manifolds) {
            auto& cache = m_warm[pairKey(m.a, m.b)];
            cache.resize(m.contacts.size());
            for (size_t k = 0; k < m.contacts.size(); ++k) {
                cache[k].feature = m.contacts[k].feature;
                cache[k].normalImpulse = m.lambdaN[k];
                cache[k].tangentImpulse =
                    m.basis[k][0] * m.lambdaT[k][0] + m.basis[k][1] * m.lambdaT[k][1];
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

    stats.manifolds = uint32_t(m_manifolds.size());
    for (const Manifold& m : m_manifolds)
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
    for (const Manifold& m : m_manifolds) {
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

    // Kill plane: bodies whose centre of mass is below killY are removed (before baking).
    for (uint32_t i = 0; i < n; ++i) {
        const RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
        if (b && b->position.y < cfg.killY)
            stats.killed.push_back(i);
    }
    for (uint32_t id : stats.killed)
        removeBody(id);

    // Bake: resting bodies touching the world are written into it and removed.
    bool haveBox = false;
    for (uint32_t i = 0; cfg.bake && i < n; ++i) {
        RigidBody* b = m_slots[i] ? &*m_slots[i] : nullptr;
        if (!b || b->awake || !b->touchingWorld)
            continue;
        if (b->sleepTimer < cfg.sleepTime + cfg.bakeAfter)
            continue;
        snapForBake(*b);
        ivec3 lo{}, hi{};
        const uint64_t written = bakeInto(*b, world, lo, hi);
        if (written > 0) {
            if (!haveBox) {
                stats.bakedLo = lo;
                stats.bakedHi = hi;
                haveBox = true;
            } else {
                stats.bakedLo = min(stats.bakedLo, lo);
                stats.bakedHi = max(stats.bakedHi, hi);
            }
            // Bodies resting on or next to the baked voxels re-check their contacts.
            wakeInBox(lo, hi);
        }
        stats.baked.push_back(i);
        removeBody(i);
    }

    for (const auto& slot : m_slots)
        stats.awakeBodies += (slot && slot->awake) ? 1u : 0u;
    for (auto& slot : m_slots)
        if (slot) {
            slot->force = vec3{};
            slot->torque = vec3{};
        }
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
    ++m_frameCount;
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
