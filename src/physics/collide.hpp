#pragma once
// Voxel-native contacts (M9, docs/PLAN.md §6.3): sample spheres of one body against the solid
// cells of the world or of another body. Pure C++, library tv_physics.
//
// Sphere vs cells (the one rule every query uses). Inputs: sphere centre p and radius r in
// the grid's space, margin m >= 0 (speculative distance), cell size c (a power of two), and
// solid(i) for cell index i (cell i = [c * i, c * (i + 1))^3, closed boxes for the boundary
// tests below). A centre with a non-finite coordinate or |coordinate| > 1e9 gives no contact.
// Let B be the cells whose closed box contains p: per axis floor(p / c), plus floor(p / c) - 1
// when p is exactly on a low face of its cell (so 1, 2, 4 or 8 cells).
//   Deep: every cell of B is solid. k = the lowest of them (z, then y, then x). g = sum over the
//     26 neighbours o (offsets in {-1, 0, 1}^3 \ 0) with !solid(k + o) of vec3(o); normal =
//     g != 0 ? normalize(g) : fallback; separation = -(r + c / 2); point = p.
//   Otherwise: over every solid cell j whose index lies in [floor((p - r - m) / c),
//     floor((p + r + m) / c)] (clamped to the caller's index box), with q = clamp(p, c * j,
//     c * (j + 1)) (per axis) and d = |p - q|:
//     - d > 0 and d < r + m: normal (p - q) / d, separation d - r, point q.
//     - d == 0 (p in the closed box of j; needs r + m > 0): the normal is the sum over the
//       faces of j that p lies on, +e_a for a high face whose neighbour across it is empty and
//       -e_a for a low face likewise, normalized; no exposed face means no candidate. Separation
//       -r, point p.
//     The candidate with the smallest separation wins (ties: the first in z, y, x order of j).
//     No candidate: no contact.
// The normal points from the solid cells towards the sphere (it pushes the sphere's body).
// Separation < 0 is penetration; separation in [0, m) is a speculative contact.
#include <cstdint>
#include <span>
#include <unordered_map>
#include <vector>

#include "core/math.hpp"
#include "physics/body.hpp"
#include "voxel/world.hpp"

namespace tv::physics {

inline constexpr uint32_t kMaxManifoldContacts = 8;
inline constexpr uint32_t kWorldBody = ~0u; // "body index" of the static world

struct Contact {
    vec3 point{};        // world
    vec3 normal{};       // world, unit, from B towards A
    float separation = 0.0f;
    uint32_t feature = 0; // warm-start key: sample index | (1u << 31 if the sample was B's)
};

// Solid cells of the world at any power-of-two cell size: cell (i, c) is solid iff a voxel
// of the world in [c * i, c * (i + 1))^3 is solid (cells outside the world extent are empty).
// Reads the world's current voxels (World::readBrick: edits before commit included) and
// caches answers per (i, c); clear() drops the cache (call after editing the world). The
// cache holds at most 1 << 20 entries: it is cleared before an insert that would exceed that.
// NOT thread-safe: solid() mutates the cache, so use one WorldCells per thread (or none
// concurrently), and do not read the world while another thread edits it.
class WorldCells {
public:
    explicit WorldCells(const voxel::World& world);
    bool solid(ivec3 cell, uint32_t cellSize) const;
    void clear();

private:
    const voxel::World& m_world;
    // Key: x | y << 16 | z << 32 | log2(c) << 48 (cell indices, < 65536 / c each).
    mutable std::unordered_map<uint64_t, bool> m_cache;
};

// Contacts of `body` (transform body.transform()) against the world: each sample s (world
// centre p = transformPoint(objectToWorld(body.transform()), s)) through the rule above
// with r = body.collision.radius, c = body.collision.cellSize, m = margin, solid = world
// cells of size c, fallback (0, 1, 0). feature = sample index. Appended to `out`; returns
// the number appended (one per sample at most).
uint32_t collideWorld(const RigidBody& body, const WorldCells& world, float margin,
                      std::vector<Contact>& out);

// Contacts between bodies a and b (normals from b towards a): a's samples in b's space
// (p_b = transformPoint(worldToObject(b), transformPoint(objectToWorld(a), s))) against b's
// collision cells (r = a's radius, c = b's cellSize, fallback = direction from b's centre of
// mass to p_b in b's space, or (0, 1, 0) if zero), mapped back to world (point:
// objectToWorld(b) point; normal: objectToWorld(b) vector); feature = sample index; then
// b's samples against a's cells the same way with the normal negated (so still from b
// towards a) and feature = sample index | 1u << 31.
uint32_t collideBodies(const RigidBody& a, const RigidBody& b, float margin,
                       std::vector<Contact>& out);

// Reduces `contacts` to at most maxOut in place (order of the kept ones: selection order):
// the first kept is the one with the smallest separation (ties: lowest index); then
// repeatedly the one whose minimum distance to the kept points is largest (ties: lowest
// index). Returns the new count.
uint32_t reduceContacts(std::span<Contact> contacts, uint32_t maxOut = kMaxManifoldContacts);

} // namespace tv::physics
