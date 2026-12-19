// Tests for the hardware ray tracing box decomposition (voxel/hw_boxes.hpp, M11): HwBox packing,
// the hw hit order, raycastInBox (voxel/raycast.hpp) against raycast(), the box sets against a
// brute-force definition, and the World's chunk bookkeeping (CommitResult::chunksChanged and the
// fine boxes of a chunk of view()).
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/hw_boxes.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/world.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::buildLod;
using tv::voxel::CommitOptions;
using tv::voxel::CommitResult;
using tv::voxel::hwAllFineBoxes;
using tv::voxel::hwBetter;
using tv::voxel::hwChunkCoarseBoxes;
using tv::voxel::hwCoarseBoxes;
using tv::voxel::hwFineBoxes;
using tv::voxel::HwBox;
using tv::voxel::hwTopCoarseBoxes;
using tv::voxel::kChunkSize;
using tv::voxel::kHwBoxCell;
using tv::voxel::kHwBoxWalk;
using tv::voxel::LodData;
using tv::voxel::LodMaterial;
using tv::voxel::LodView;
using tv::voxel::raycast;
using tv::voxel::raycastBoxes;
using tv::voxel::raycastInBox;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::World;

constexpr float kInf = std::numeric_limits<float>::infinity();

// Deterministic generator for all random choices in this file.
class Rng {
public:
    explicit Rng(uint32_t seed) : m_gen(seed) {}

    float uniform(float lo, float hi) { return std::uniform_real_distribution<float>(lo, hi)(m_gen); }
    int32_t range(int32_t lo, int32_t hi) { return std::uniform_int_distribution<int32_t>(lo, hi)(m_gen); }
    bool chance(float p) { return uniform(0.0f, 1.0f) < p; }
    VoxelAttr attr() {
        VoxelAttr a;
        a.material = static_cast<uint16_t>(range(1, 7));
        a.normal = static_cast<uint16_t>(range(1, 0xFFFF));
        return a;
    }

private:
    std::mt19937 m_gen;
};

vec3 randomUnit(Rng& rng) {
    for (;;) {
        const vec3 d{rng.uniform(-1.0f, 1.0f), rng.uniform(-1.0f, 1.0f), rng.uniform(-1.0f, 1.0f)};
        const float len2 = dot(d, d);
        if (len2 > 1e-4f && len2 <= 1.0f)
            return d / std::sqrt(len2);
    }
}

// A scene: a tree and the solid voxel centres rays are aimed at (may be empty).
struct Scene {
    explicit Scene(uint32_t rootLevel) : tree(rootLevel) {}
    VoxelTree tree;
    std::vector<vec3> targets;
};

// Random voxels plus a few solid spheres.
Scene sparseScene(uint32_t rootLevel, uint32_t seed, int voxels, int blobs) {
    Scene s(rootLevel);
    Rng rng(seed);
    const int32_t n = s.tree.extent();
    for (int i = 0; i < voxels; ++i) {
        const ivec3 p{rng.range(0, n - 1), rng.range(0, n - 1), rng.range(0, n - 1)};
        s.tree.set(p, rng.attr());
        s.targets.push_back(vec3{float(p.x) + 0.5f, float(p.y) + 0.5f, float(p.z) + 0.5f});
    }
    for (int i = 0; i < blobs; ++i) {
        const vec3 c{rng.uniform(0.0f, float(n)), rng.uniform(0.0f, float(n)),
                     rng.uniform(0.0f, float(n))};
        s.tree.fillSphere(c, rng.uniform(2.0f, float(n) / 8.0f), rng.attr());
        s.targets.push_back(c);
    }
    return s;
}

// A heightfield: one solid column per 4 x 4 block, of varying height.
Scene terrainScene(uint32_t rootLevel) {
    Scene s(rootLevel);
    const int32_t n = s.tree.extent();
    for (int32_t bx = 0; bx < n; bx += 4) {
        for (int32_t bz = 0; bz < n; bz += 4) {
            const float hf = 0.25f * float(n) + 6.0f * std::sin(0.09f * float(bx)) +
                             5.0f * std::cos(0.13f * float(bz));
            const int32_t h = std::clamp(static_cast<int32_t>(hf), 1, n / 2);
            VoxelAttr a;
            a.material = static_cast<uint16_t>(1 + (bx / 4) % 3);
            a.normal = 0x1234;
            s.tree.fillBox(ivec3{bx, 0, bz}, ivec3{bx + 4, h, bz + 4}, a);
            s.targets.push_back(vec3{float(bx) + 2.0f, float(h) - 0.5f, float(bz) + 2.0f});
        }
    }
    return s;
}

Scene singleVoxelScene(uint32_t rootLevel) {
    Scene s(rootLevel);
    const int32_t n = s.tree.extent();
    const ivec3 p{n / 3, n / 2 + 1, n / 5};
    VoxelAttr a;
    a.material = 3;
    s.tree.set(p, a);
    s.targets.push_back(vec3{float(p.x) + 0.5f, float(p.y) + 0.5f, float(p.z) + 0.5f});
    return s;
}

Scene emptyScene(uint32_t rootLevel) { return Scene(rootLevel); }

// Mix of origins near a target, far from the box aimed at one, and anywhere around the box
// (inside or outside it); lattice origins; random, aimed, axis-aligned, zero-component and
// non-normalized directions.
Ray randomRayFor(Rng& rng, const Scene& s) {
    const float n = static_cast<float>(s.tree.extent());
    const bool aim = !s.targets.empty();
    vec3 origin;
    const float mode = rng.uniform(0.0f, 1.0f);
    if (aim && mode < 0.3f) {
        const vec3 t = s.targets[static_cast<size_t>(rng.range(0, int32_t(s.targets.size()) - 1))];
        origin = t + randomUnit(rng) * rng.uniform(0.0f, 4.0f);
    } else if (aim && mode < 0.6f) {
        const vec3 t = s.targets[static_cast<size_t>(rng.range(0, int32_t(s.targets.size()) - 1))];
        origin = t + randomUnit(rng) * rng.uniform(0.6f * n, 1.5f * n);
    } else {
        origin = vec3{rng.uniform(-0.3f * n, 1.3f * n), rng.uniform(-0.3f * n, 1.3f * n),
                      rng.uniform(-0.3f * n, 1.3f * n)};
    }
    if (rng.chance(0.15f))
        origin = vec3{std::floor(origin.x), std::floor(origin.y), std::floor(origin.z)};

    vec3 dir;
    if (aim && rng.chance(0.5f)) {
        const vec3 t = s.targets[static_cast<size_t>(rng.range(0, int32_t(s.targets.size()) - 1))];
        dir = t + randomUnit(rng) * rng.uniform(0.0f, 2.0f) - origin;
    } else {
        dir = randomUnit(rng);
    }
    if (rng.chance(0.2f)) {
        const int32_t a = rng.range(0, 2);
        dir[a] = 0.0f;
    }
    if (rng.chance(0.1f)) {
        dir = vec3{0.0f, 0.0f, 0.0f};
        dir[rng.range(0, 2)] = rng.chance(0.5f) ? 1.0f : -1.0f;
    }
    dir = dir * rng.uniform(0.2f, 2.0f);
    return Ray{origin, dir};
}

float randomTMax(Rng& rng, float n) { return rng.chance(0.5f) ? kInf : rng.uniform(0.5f * n, 3.0f * n); }

// Same hit in every field, t compared bitwise.
bool identicalHit(const RayHit& a, const RayHit& b) {
    return a.hit == b.hit && std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t) &&
           a.voxel == b.voxel && a.normal == b.normal && a.attr == b.attr && a.steps == b.steps &&
           a.lodLevel == b.lodLevel && a.lodRecord == b.lodRecord;
}

// Number of coordinates of p within 1e-3 (relative) of an integer: 2 or 3 means the point is
// on a cell edge or corner.
int latticeAxes(vec3 p) {
    int c = 0;
    for (int a = 0; a < 3; ++a) {
        const float r = std::round(p[a]);
        if (std::fabs(p[a] - r) <= 1e-3f * std::max(1.0f, std::fabs(p[a])))
            ++c;
    }
    return c;
}

// A grazing hit (raycast.hpp): the hit point lies on a cell edge or corner.
bool grazingHit(const Ray& ray, const RayHit& h) {
    return h.hit && latticeAxes(ray.origin + ray.direction * h.t) >= 2;
}

// Brute-force coarse boxes of the definition in hw_boxes.hpp, sorted by (e, z, y, x).
std::vector<HwBox> expectedCoarse(const VoxelTree& tree) {
    std::vector<HwBox> out;
    const uint32_t root = tree.rootLevel();
    const int32_t n = tree.extent();
    for (uint32_t L = 3; L <= root; ++L) {
        const int32_t cell = tv::voxel::levelSize(L);
        const int32_t child = tv::voxel::levelSize(L - 1);
        for (int32_t z = 0; z < n; z += cell) {
            for (int32_t y = 0; y < n; y += cell) {
                for (int32_t x = 0; x < n; x += cell) {
                    const ivec3 c{x, y, z};
                    if (!TreeView(tree).nodeAt(c, L))
                        continue;
                    if (L < root)
                        out.push_back(HwBox{c, 2 * L, kHwBoxCell});
                    for (uint32_t g = 0; g < 8; ++g) {
                        const ivec3 gMin{x + int32_t(g & 1u) * 2 * child,
                                         y + int32_t((g >> 1) & 1u) * 2 * child,
                                         z + int32_t(g >> 2) * 2 * child};
                        bool any = false;
                        for (uint32_t k = 0; k < 8; ++k) {
                            const ivec3 cc{gMin.x + int32_t(k & 1u) * child,
                                           gMin.y + int32_t((k >> 1) & 1u) * child,
                                           gMin.z + int32_t(k >> 2) * child};
                            any = any || TreeView(tree).nodeAt(cc, L - 1).has_value();
                        }
                        if (any)
                            out.push_back(HwBox{gMin, 2 * L - 1, kHwBoxCell});
                    }
                }
            }
        }
    }
    std::sort(out.begin(), out.end(), [](const HwBox& a, const HwBox& b) {
        if (a.e != b.e)
            return a.e < b.e;
        if (a.min.z != b.min.z)
            return a.min.z < b.min.z;
        if (a.min.y != b.min.y)
            return a.min.y < b.min.y;
        return a.min.x < b.min.x;
    });
    return out;
}

// Brute-force fine boxes: every level-2 origin whose node is non-empty, sorted by z, y, x.
std::vector<HwBox> expectedFine(const VoxelTree& tree) {
    std::vector<HwBox> out;
    const int32_t n = tree.extent();
    for (int32_t z = 0; z < n; z += 16)
        for (int32_t y = 0; y < n; y += 16)
            for (int32_t x = 0; x < n; x += 16)
                if (TreeView(tree).nodeAt(ivec3{x, y, z}, 2))
                    out.push_back(HwBox{ivec3{x, y, z}, 4, kHwBoxWalk});
    return out;
}

// LOD configurations for a tree of extent n: off, and three cameras with scales k / n (a cell
// of size s is a leaf when its distance times k / n >= s, so k sets which sizes appear).
struct LodConfig {
    bool on;
    vec3 camera;
    float scale;
};
std::vector<LodConfig> lodConfigs(float n) {
    return {
        {false, vec3{0.0f, 0.0f, 0.0f}, 0.0f},
        {true, vec3{-0.5f * n, 1.5f * n, 0.5f * n}, 8.0f / n},
        {true, vec3{0.5f * n, 0.5f * n, 0.5f * n}, 32.0f / n},
        {true, vec3{1.4f * n, -0.2f * n, 0.3f * n}, 2.0f / n},
    };
}

// Decomposition statistics over many rays.
struct Tally {
    int rays = 0;
    int hits = 0;
    int lodHits = 0; // hits on LOD cells (lodLevel > 0): coarse boxes take part
    int exact = 0;   // same hit bit for bit (misses included)
    int closeT = 0;  // same cell and normal, t within 1e-4 relative
    int grazing = 0; // allowed: a hit point on a cell edge or corner (raycast.hpp)
    int bad = 0;
    std::string firstBad;
};

void tallyRay(Tally& tl, const Ray& ray, const RayHit& a, const RayHit& b, const char* what) {
    ++tl.rays;
    if (a.hit)
        ++tl.hits;
    if (a.hit && a.lodLevel > 0)
        ++tl.lodHits;
    if (!a.hit && !b.hit) {
        ++tl.exact;
        return;
    }
    // Identical hit: t bit for bit, voxel, normal, lodLevel, attr and record (steps are the
    // cost metric, a sum over boxes, and are not compared).
    if (a.hit && b.hit && std::bit_cast<uint32_t>(a.t) == std::bit_cast<uint32_t>(b.t) &&
        a.voxel == b.voxel && a.normal == b.normal && a.lodLevel == b.lodLevel &&
        a.attr == b.attr && a.lodRecord == b.lodRecord) {
        ++tl.exact;
        return;
    }
    const bool sameCell = a.hit == b.hit && a.voxel == b.voxel && a.lodLevel == b.lodLevel &&
                          a.normal == b.normal;
    if (sameCell && std::fabs(a.t - b.t) <= 1e-4f * std::max(1.0f, std::fabs(a.t))) {
        ++tl.closeT;
        return;
    }
    if (grazingHit(ray, a) || grazingHit(ray, b)) {
        ++tl.grazing;
        return;
    }
    ++tl.bad;
    if (tl.firstBad.empty()) {
        char buf[320];
        std::snprintf(buf, sizeof buf,
                      "[%s] hit %d/%d t %.7g/%.7g voxel (%d,%d,%d)/(%d,%d,%d) lod %u/%u", what,
                      int(a.hit), int(b.hit), a.t, b.t, a.voxel.x, a.voxel.y, a.voxel.z,
                      b.voxel.x, b.voxel.y, b.voxel.z, a.lodLevel, b.lodLevel);
        tl.firstBad = buf;
    }
}

// Chunk corners of a tree of the given extent: every multiple of kChunkSize inside it. A tree
// of extent <= kChunkSize is one chunk at 0 (hw_boxes.hpp).
std::vector<ivec3> chunkCorners(int32_t extent) {
    std::vector<ivec3> out;
    const int32_t n = std::max<int32_t>(1, extent / kChunkSize);
    for (int32_t z = 0; z < n; ++z)
        for (int32_t y = 0; y < n; ++y)
            for (int32_t x = 0; x < n; ++x)
                out.push_back(ivec3{x * kChunkSize, y * kChunkSize, z * kChunkSize});
    return out;
}

// Sort orders: chunk corners by z, y, x; fine boxes by min z, y, x; coarse boxes by e, then
// min z, y, x (hw_boxes.hpp).
bool zyxBefore(ivec3 p, ivec3 q) {
    if (p.z != q.z)
        return p.z < q.z;
    if (p.y != q.y)
        return p.y < q.y;
    return p.x < q.x;
}
bool fineBefore(const HwBox& a, const HwBox& b) { return zyxBefore(a.min, b.min); }
bool coarseBefore(const HwBox& a, const HwBox& b) {
    if (a.e != b.e)
        return a.e < b.e;
    return zyxBefore(a.min, b.min);
}
std::vector<ivec3> zyxSorted(std::vector<ivec3> v) {
    std::sort(v.begin(), v.end(), zyxBefore);
    return v;
}

// The chunk split of a tree (hw_boxes.hpp): the coarse boxes of every chunk plus the top's,
// sorted, equal hwCoarseBoxes; chunk boxes lie inside their chunk; top boxes have e >= 9.
// Returns the number of coarse boxes.
size_t checkCoarseSplit(TreeView tree) {
    std::vector<HwBox> whole;
    hwCoarseBoxes(tree, whole);
    std::vector<HwBox> split;
    std::vector<HwBox> part;
    for (const ivec3 m : chunkCorners(tree.extent())) {
        hwChunkCoarseBoxes(tree, m, part);
        for (const HwBox& b : part) {
            const int32_t s = b.size();
            TV_CHECK(b.min.x >= m.x && b.min.y >= m.y && b.min.z >= m.z);
            TV_CHECK(b.min.x + s <= m.x + kChunkSize && b.min.y + s <= m.y + kChunkSize &&
                     b.min.z + s <= m.z + kChunkSize);
            TV_CHECK(b.e <= 8 && b.kind == kHwBoxCell);
        }
        split.insert(split.end(), part.begin(), part.end());
    }
    hwTopCoarseBoxes(tree, part);
    for (const HwBox& b : part)
        TV_CHECK(b.e >= 9 && b.kind == kHwBoxCell);
    split.insert(split.end(), part.begin(), part.end());
    std::sort(split.begin(), split.end(), coarseBefore);
    TV_CHECK(split == whole);
    return whole.size();
}

// A rootLevel-5 scene (4 x 4 x 4 chunks) with content in several chunks: random voxels, a
// floor patch and a block across chunk faces (the corner of eight chunks) and a sphere.
Scene chunkedScene(uint32_t seed) {
    Scene s(5);
    Rng rng(seed);
    const int32_t n = s.tree.extent();
    for (int i = 0; i < 150; ++i) {
        const ivec3 p{rng.range(0, n - 1), rng.range(0, n - 1), rng.range(0, n - 1)};
        s.tree.set(p, rng.attr());
        s.targets.push_back(vec3{float(p.x) + 0.5f, float(p.y) + 0.5f, float(p.z) + 0.5f});
    }
    // The floor patch and the block are solid: many aim targets inside them.
    s.tree.fillBox(ivec3{520, 0, 520}, ivec3{712, 20, 712}, VoxelAttr{3, 0x1234});
    for (int i = 0; i < 40; ++i)
        s.targets.push_back(vec3{rng.uniform(520.0f, 712.0f), rng.uniform(0.0f, 20.0f),
                                 rng.uniform(520.0f, 712.0f)});
    s.tree.fillBox(ivec3{230, 230, 230}, ivec3{270, 270, 270}, VoxelAttr{4, 0x5555});
    for (int i = 0; i < 40; ++i)
        s.targets.push_back(vec3{rng.uniform(230.0f, 270.0f), rng.uniform(230.0f, 270.0f),
                                 rng.uniform(230.0f, 270.0f)});
    s.tree.fillSphere(vec3{700.0f, 300.0f, 600.0f}, 24.0f, rng.attr());
    s.targets.push_back(vec3{700.0f, 300.0f, 600.0f});
    return s;
}

// The coarse-box bookkeeping an incremental consumer keeps (hw_boxes.hpp): the fine and
// coarse boxes of every chunk, and the top boxes. A commit's chunksChanged updates the chunks
// it lists; the top boxes are recomputed on every commit.
class BoxConsumer {
public:
    // Builds every chunk and the top (the first state, or a full rebuild).
    void applyAll(TreeView tree) {
        for (const ivec3 m : chunkCorners(tree.extent()))
            update(tree, m);
        hwTopCoarseBoxes(tree, m_top);
    }
    // One commit: the chunks it changed, then the top.
    void apply(TreeView tree, const std::vector<ivec3>& changed) {
        for (const ivec3 m : changed)
            update(tree, m);
        hwTopCoarseBoxes(tree, m_top);
    }
    // Compares with a fresh full rebuild: every chunk's boxes, the top, and the unions.
    void check(TreeView tree) const {
        std::vector<HwBox> fine;
        std::vector<HwBox> coarse;
        for (const ivec3 m : chunkCorners(tree.extent())) {
            std::vector<HwBox> wantFine;
            std::vector<HwBox> wantCoarse;
            hwFineBoxes(tree, m, wantFine);
            hwChunkCoarseBoxes(tree, m, wantCoarse);
            const auto it = m_chunks.find(keyOf(m));
            TV_CHECK(it != m_chunks.end());
            if (it == m_chunks.end())
                continue;
            TV_CHECK(it->second.fine == wantFine);
            TV_CHECK(it->second.coarse == wantCoarse);
            fine.insert(fine.end(), it->second.fine.begin(), it->second.fine.end());
            coarse.insert(coarse.end(), it->second.coarse.begin(), it->second.coarse.end());
        }
        std::vector<HwBox> wantTop;
        hwTopCoarseBoxes(tree, wantTop);
        TV_CHECK(m_top == wantTop);
        coarse.insert(coarse.end(), m_top.begin(), m_top.end());

        std::vector<HwBox> wantFine;
        std::vector<HwBox> wantCoarse;
        hwAllFineBoxes(tree, wantFine);
        hwCoarseBoxes(tree, wantCoarse);
        std::sort(fine.begin(), fine.end(), fineBefore);
        std::sort(coarse.begin(), coarse.end(), coarseBefore);
        TV_CHECK(fine == wantFine);
        TV_CHECK(coarse == wantCoarse);
    }

private:
    struct Boxes {
        std::vector<HwBox> fine;
        std::vector<HwBox> coarse;
    };
    static std::array<int32_t, 3> keyOf(ivec3 m) { return {m.x, m.y, m.z}; }
    void update(TreeView tree, ivec3 m) {
        Boxes& b = m_chunks[keyOf(m)];
        hwFineBoxes(tree, m, b.fine);
        hwChunkCoarseBoxes(tree, m, b.coarse);
    }

    std::map<std::array<int32_t, 3>, Boxes> m_chunks;
    std::vector<HwBox> m_top;
};

} // namespace

TV_TEST(HwBoxPackRoundTrip) {
    const HwBox cases[] = {
        HwBox{ivec3{0, 0, 0}, 4, kHwBoxWalk},
        HwBox{ivec3{65535, 65535, 65535}, 15, kHwBoxCell},
        HwBox{ivec3{256, 512, 768}, 15, kHwBoxCell},
        HwBox{ivec3{16, 32, 48}, 6, kHwBoxCell},
        HwBox{ivec3{1, 2, 3}, 5, kHwBoxWalk},
        HwBox{ivec3{40000, 7, 60000}, 13, kHwBoxWalk},
        // Extremes: the largest 16-aligned and 256-aligned min components, and e = 15 at the
        // middle of the 16-bit range.
        HwBox{ivec3{65520, 65520, 65520}, 4, kHwBoxWalk},
        HwBox{ivec3{65280, 256, 65280}, 8, kHwBoxCell},
        HwBox{ivec3{32768, 0, 32768}, 15, kHwBoxCell},
        HwBox{ivec3{0, 32768, 0}, 15, kHwBoxWalk},
    };
    for (const HwBox& box : cases) {
        uint32_t w[2] = {};
        box.pack(w);
        TV_CHECK(HwBox::unpack(w) == box);
    }
    // The documented layout: x = min.x | min.y << 16; y = min.z | e << 16 | kind << 24.
    const HwBox known{ivec3{3, 5, 7}, 4, kHwBoxWalk};
    uint32_t w[2] = {};
    known.pack(w);
    TV_CHECK(w[0] == 0x00050003u);
    TV_CHECK(w[1] == 0x00040007u);
    const HwBox cell{ivec3{0, 0, 0}, 6, kHwBoxCell};
    cell.pack(w);
    TV_CHECK(w[1] == 0x01060000u);
}

TV_TEST(HwBetterOrdering) {
    RayHit a;
    RayHit b;
    a.hit = b.hit = true;
    a.t = 1.0f;
    b.t = 2.0f;
    TV_CHECK(hwBetter(a, b));
    TV_CHECK(!hwBetter(b, a));

    // Equal t: smaller voxel z, then y, then x.
    b.t = 1.0f;
    a.voxel = ivec3{1, 0, 0};
    b.voxel = ivec3{0, 5, 0};
    TV_CHECK(hwBetter(a, b));
    a.voxel = ivec3{9, 9, 1};
    b.voxel = ivec3{0, 0, 2};
    TV_CHECK(hwBetter(a, b));
    a.voxel = ivec3{0, 5, 2};
    b.voxel = ivec3{3, 5, 2};
    TV_CHECK(hwBetter(a, b));
    TV_CHECK(!hwBetter(b, a));

    // Equal voxel: smaller lodLevel. Equal everything: neither is better.
    a.voxel = b.voxel;
    a.lodLevel = 1;
    b.lodLevel = 2;
    TV_CHECK(hwBetter(a, b));
    b.lodLevel = 1;
    TV_CHECK(!hwBetter(a, b) && !hwBetter(b, a));
}

TV_TEST(HwRaycastInBoxWholeTreeIsRaycast) {
    // The whole tree as the box, walk kind: bit-identical to raycast(), LOD off and on.
    for (uint32_t root : {2u, 3u, 4u}) {
        Scene s = root == 4 ? sparseScene(4, 0x4B01, 1500, 4) : sparseScene(root, 0x4B02 + root, 120, 3);
        const LodData lodData = buildLod(s.tree);
        const float n = static_cast<float>(s.tree.extent());
        Rng rng(0x4B10 + root);
        int mismatches = 0;
        for (const LodConfig& cfg : lodConfigs(n)) {
            const LodView view{lodData.nodes, cfg.camera, cfg.scale, 0, lodData.records};
            const LodView* lod = cfg.on ? &view : nullptr;
            for (int i = 0; i < 1500; ++i) {
                const Ray ray = randomRayFor(rng, s);
                const float tMax = randomTMax(rng, n);
                const RayHit a = raycast(s.tree, ray, tMax, lod);
                const RayHit b = raycastInBox(s.tree, ray, tMax, ivec3{}, 2 * root, kHwBoxWalk, lod);
                if (!identicalHit(a, b))
                    ++mismatches;
            }
        }
        std::printf("    [root %u] whole-tree raycastInBox vs raycast: %d mismatches\n", root,
                    mismatches);
        TV_CHECK_EQ(mismatches, 0);
    }
}

TV_TEST(HwBoxSetsMatchDefinition) {
    const Scene sparse = sparseScene(4, 0x5E7, 400, 3);
    const Scene terrain = terrainScene(4);
    const Scene single = singleVoxelScene(3);
    const Scene empty = emptyScene(3);
    const Scene tiny = singleVoxelScene(2);
    for (const Scene* s : {&sparse, &terrain, &single, &empty, &tiny}) {
        std::vector<HwBox> fine;
        std::vector<HwBox> coarse;
        hwAllFineBoxes(s->tree, fine);
        hwCoarseBoxes(s->tree, coarse);
        const std::vector<HwBox> wantFine = expectedFine(s->tree);
        const std::vector<HwBox> wantCoarse = expectedCoarse(s->tree);
        TV_CHECK(fine == wantFine);
        TV_CHECK(coarse == wantCoarse);
        for (const HwBox& b : fine) {
            TV_CHECK(b.e == 4 && b.kind == kHwBoxWalk);
            TV_CHECK(TreeView(s->tree).nodeAt(b.min, 2).has_value());
        }
        for (const HwBox& b : coarse)
            TV_CHECK(b.kind == kHwBoxCell && b.e >= 5);
    }
    // Per chunk: a tree of rootLevel <= 4 is one chunk; the chunk call equals the whole set.
    std::vector<HwBox> chunk;
    hwFineBoxes(sparse.tree, ivec3{}, chunk);
    std::vector<HwBox> all;
    hwAllFineBoxes(sparse.tree, all);
    TV_CHECK(chunk == all);
}

TV_TEST(HwRaycastDecompositionAgreesWithRaycast) {
    // raycastBoxes over the fine boxes (and coarse boxes when LOD is on) agrees with raycast().
    struct Named {
        const char* name;
        Scene scene;
    };
    std::vector<Named> scenes;
    scenes.push_back({"sparse64", sparseScene(3, 0xD0C1, 150, 3)});
    scenes.push_back({"sparse256", sparseScene(4, 0xD0C2, 1200, 4)});
    scenes.push_back({"terrain256", terrainScene(4)});
    scenes.push_back({"single64", singleVoxelScene(3)});
    scenes.push_back({"empty64", emptyScene(3)});

    Tally total;
    uint32_t seed = 0xD0D0;
    for (const Named& nm : scenes) {
        std::vector<HwBox> fine;
        std::vector<HwBox> coarse;
        hwAllFineBoxes(nm.scene.tree, fine);
        hwCoarseBoxes(nm.scene.tree, coarse);
        const LodData lodData = buildLod(nm.scene.tree);
        const float n = static_cast<float>(nm.scene.tree.extent());
        Tally tl;
        for (const LodConfig& cfg : lodConfigs(n)) {
            const LodView view{lodData.nodes, cfg.camera, cfg.scale, 0, lodData.records};
            const LodView* lod = cfg.on ? &view : nullptr;
            Rng rng(++seed);
            for (int i = 0; i < 700; ++i) {
                const Ray ray = randomRayFor(rng, nm.scene);
                const float tMax = randomTMax(rng, n);
                const RayHit a = raycast(nm.scene.tree, ray, tMax, lod);
                const RayHit b = raycastBoxes(nm.scene.tree, fine, coarse, ray, tMax, lod);
                tallyRay(tl, ray, a, b, nm.name);
            }
        }
        std::printf("    [%s] %d rays, %d hits: %d exact, %d close-t, %d grazing, %d bad\n", nm.name,
                    tl.rays, tl.hits, tl.exact, tl.closeT, tl.grazing, tl.bad);
        if (!tl.firstBad.empty())
            std::printf("      first bad: %s\n", tl.firstBad.c_str());
        total.rays += tl.rays;
        total.hits += tl.hits;
        total.lodHits += tl.lodHits;
        total.exact += tl.exact;
        total.closeT += tl.closeT;
        total.grazing += tl.grazing;
        total.bad += tl.bad;
        if (total.firstBad.empty())
            total.firstBad = tl.firstBad;
    }
    std::printf("    decomposition total: %d rays, %d hits (%d on LOD cells), %d exact, %d close-t, %d grazing (%.3f%%), "
                "%d bad\n",
                total.rays, total.hits, total.lodHits, total.exact, total.closeT, total.grazing,
                100.0 * total.grazing / std::max(1, total.rays), total.bad);
    TV_CHECK_EQ(total.bad, 0);
    TV_CHECK(total.grazing * 200 <= total.rays); // at most 0.5% grazing cases
    TV_CHECK(total.hits > total.rays / 10);
    TV_CHECK(total.lodHits > 0);
}

// M13c detail floor (LodView::minCell, --detail 3 and 4): raycastBoxes over the fine and coarse boxes agrees with
// raycast() when every cell of m voxels or less is a leaf at any distance. The floor is on with LOD distance off
// (scale 0) and with it on (every LodConfig), at m = 8 and 16.
TV_TEST(HwRaycastDecompositionDetailFloor) {
    struct Named {
        const char* name;
        Scene scene;
    };
    std::vector<Named> scenes;
    scenes.push_back({"sparse256", sparseScene(4, 0xD1F1, 1200, 4)});
    scenes.push_back({"terrain256", terrainScene(4)});

    Tally total;
    uint32_t seed = 0xD1F0;
    for (const int32_t minCell : {8, 16}) {
        for (const Named& nm : scenes) {
            std::vector<HwBox> fine;
            std::vector<HwBox> coarse;
            hwAllFineBoxes(nm.scene.tree, fine);
            hwCoarseBoxes(nm.scene.tree, coarse);
            const LodData lodData = buildLod(nm.scene.tree);
            const float n = static_cast<float>(nm.scene.tree.extent());
            Tally tl;
            for (const LodConfig& cfg : lodConfigs(n)) {
                LodView view{lodData.nodes, cfg.camera, cfg.on ? cfg.scale : 0.0f, minCell, lodData.records};
                Rng rng(++seed);
                for (int i = 0; i < 400; ++i) {
                    const Ray ray = randomRayFor(rng, nm.scene);
                    const float tMax = randomTMax(rng, n);
                    const RayHit a = raycast(nm.scene.tree, ray, tMax, &view);
                    const RayHit b = raycastBoxes(nm.scene.tree, fine, coarse, ray, tMax, &view);
                    tallyRay(tl, ray, a, b, nm.name);
                }
            }
            std::printf("    [%s, floor %d] %d rays, %d hits (%d on LOD cells): %d exact, %d close-t, %d grazing, %d bad\n",
                        nm.name, minCell, tl.rays, tl.hits, tl.lodHits, tl.exact, tl.closeT, tl.grazing, tl.bad);
            if (!tl.firstBad.empty())
                std::printf("      first bad: %s\n", tl.firstBad.c_str());
            total.rays += tl.rays;
            total.hits += tl.hits;
            total.lodHits += tl.lodHits;
            total.exact += tl.exact;
            total.closeT += tl.closeT;
            total.grazing += tl.grazing;
            total.bad += tl.bad;
            if (total.firstBad.empty())
                total.firstBad = tl.firstBad;
        }
    }
    TV_CHECK_EQ(total.bad, 0);
    TV_CHECK(total.grazing * 200 <= total.rays);
    TV_CHECK(total.hits > total.rays / 10);
    TV_CHECK(total.lodHits > 0); // the floor makes LOD cells of 8 and 16 voxels
}

TV_TEST(HwWorldChunksChangedAndChunkFineBoxes) {
    // A world of 4 x 4 x 4 chunks, with edits that touch known chunks and a commit each time.
    World world(5, std::span<const LodMaterial>{}, 1);
    VoxelTree ref(5); // the equivalent plain tree
    CommitOptions opt;
    opt.wait = true;
    const VoxelAttr a{1, 0x2222};
    const VoxelAttr b{2, 0x3333};
    auto cmin = [](ivec3 c) { return ivec3{c.x * 256, c.y * 256, c.z * 256}; };
    auto zyx = [](ivec3 p, ivec3 q) {
        if (p.z != q.z)
            return p.z < q.z;
        if (p.y != q.y)
            return p.y < q.y;
        return p.x < q.x;
    };
    auto setBoth = [&](ivec3 p, VoxelAttr v) {
        world.set(p, v);
        ref.set(p, v);
    };

    // 1. Three chunks edited: expected chunksChanged are their min corners, sorted z, y, x.
    setBoth(ivec3{10, 10, 10}, a);
    setBoth(ivec3{300, 600, 800}, a);
    setBoth(ivec3{773, 5, 263}, b);
    tv::voxel::CommitResult r = world.commit(opt);
    std::vector<ivec3> want = {cmin(ivec3{0, 0, 0}), cmin(ivec3{1, 2, 3}), cmin(ivec3{3, 0, 1})};
    std::sort(want.begin(), want.end(), zyx);
    TV_CHECK(r.chunksChanged == want);

    // 2. An edit next to a chunk face: the neighbour is only LOD-dirty, not in chunksChanged.
    setBoth(ivec3{261, 10, 10}, a); // chunk (1, 0, 0)
    world.commit(opt);
    setBoth(ivec3{255, 10, 10}, b); // chunk (0, 0, 0), next to chunk (1, 0, 0)
    r = world.commit(opt);
    TV_CHECK(r.chunksChanged == std::vector<ivec3>{cmin(ivec3{0, 0, 0})});

    // 3. No edits: nothing changed.
    r = world.commit(opt);
    TV_CHECK(r.chunksChanged.empty());

    // 4. An emptied chunk is listed too.
    world.eraseBox(ivec3{256, 512, 768}, ivec3{512, 768, 1024});
    ref.eraseBox(ivec3{256, 512, 768}, ivec3{512, 768, 1024});
    r = world.commit(opt);
    TV_CHECK(r.chunksChanged == std::vector<ivec3>{cmin(ivec3{1, 2, 3})});

    // 5. The fine boxes of every chunk of view() equal those of the plain tree; so do the
    //    whole-tree sets.
    const TreeView view = world.view();
    for (int32_t cz = 0; cz < 4; ++cz)
        for (int32_t cy = 0; cy < 4; ++cy)
            for (int32_t cx = 0; cx < 4; ++cx) {
                const ivec3 m = cmin(ivec3{cx, cy, cz});
                std::vector<HwBox> fromWorld;
                std::vector<HwBox> fromRef;
                hwFineBoxes(view, m, fromWorld);
                hwFineBoxes(ref, m, fromRef);
                TV_CHECK(fromWorld == fromRef);
            }
    std::vector<HwBox> allWorld;
    std::vector<HwBox> allRef;
    std::vector<HwBox> coarseWorld;
    std::vector<HwBox> coarseRef;
    hwAllFineBoxes(view, allWorld);
    hwAllFineBoxes(ref, allRef);
    hwCoarseBoxes(view, coarseWorld);
    hwCoarseBoxes(ref, coarseRef);
    TV_CHECK(allWorld == allRef);
    TV_CHECK(coarseWorld == coarseRef);
    TV_CHECK(!allWorld.empty());
}

TV_TEST(HwCoarseSplitMatchesWhole) {
    // For several trees (one-chunk trees, a rootLevel-5 tree and a world of the same content):
    // the chunks' coarse boxes plus the top's, sorted, are hwCoarseBoxes.
    const Scene chunked = chunkedScene(0xC5A1);
    const Scene sparse = sparseScene(4, 0xC5A2, 400, 3);
    const Scene terrain = terrainScene(4);
    const Scene single = singleVoxelScene(5);
    const Scene empty = emptyScene(5);
    size_t boxes = 0;
    boxes += checkCoarseSplit(chunked.tree);
    boxes += checkCoarseSplit(sparse.tree);
    boxes += checkCoarseSplit(terrain.tree);
    boxes += checkCoarseSplit(single.tree);
    boxes += checkCoarseSplit(empty.tree);
    const World world = World::fromTree(chunked.tree, std::span<const LodMaterial>{}, 1);
    boxes += checkCoarseSplit(world.view());
    std::vector<HwBox> fromWorld;
    std::vector<HwBox> fromTree;
    hwCoarseBoxes(world.view(), fromWorld);
    hwCoarseBoxes(chunked.tree, fromTree);
    TV_CHECK(fromWorld == fromTree);
    std::vector<HwBox> top;
    hwTopCoarseBoxes(chunked.tree, top);
    std::printf("    coarse split: %zu boxes in total, %zu top boxes in the chunked tree\n", boxes,
                top.size());
    TV_CHECK(!top.empty()); // the block and the sphere reach levels >= 5 (e >= 9)
    TV_CHECK(!fromTree.empty());
}

TV_TEST(HwWorldDecompositionAgreesWithRaycast) {
    // A rootLevel-5 world (chunks with content, LOD on and off): raycastBoxes over the fine
    // boxes of every chunk and hwCoarseBoxes agrees with raycast() on the world's view.
    const Scene s = chunkedScene(0xB0B0);
    const World world = World::fromTree(s.tree, std::span<const LodMaterial>{}, 1);
    const TreeView view = world.view();
    std::vector<HwBox> fine;
    std::vector<HwBox> chunkFine;
    for (const ivec3 m : chunkCorners(view.extent())) {
        hwFineBoxes(view, m, chunkFine);
        fine.insert(fine.end(), chunkFine.begin(), chunkFine.end());
    }
    std::sort(fine.begin(), fine.end(), fineBefore);
    std::vector<HwBox> allFine;
    std::vector<HwBox> coarse;
    hwAllFineBoxes(view, allFine);
    hwCoarseBoxes(view, coarse);
    TV_CHECK(fine == allFine);
    TV_CHECK(!fine.empty());

    const float n = static_cast<float>(view.extent());
    Tally tl;
    const std::vector<LodConfig> configs = lodConfigs(n);
    for (size_t c = 0; c < configs.size(); ++c) {
        const LodConfig& cfg = configs[c];
        const LodView lodView{world.lodNodes(), cfg.camera, cfg.scale, 0, world.lodRecords()};
        const LodView* lod = cfg.on ? &lodView : nullptr;
        Rng rng(0xB100 + uint32_t(c));
        for (int i = 0; i < 750; ++i) {
            const Ray ray = randomRayFor(rng, s);
            const float tMax = randomTMax(rng, n);
            const RayHit a = raycast(view, ray, tMax, lod);
            const RayHit b = raycastBoxes(view, fine, coarse, ray, tMax, lod);
            tallyRay(tl, ray, a, b, "world");
        }
    }
    std::printf("    [world256] %d rays, %d hits (%d on LOD cells): %d exact, %d close-t, "
                "%d grazing (%.3f%%), %d bad\n",
                tl.rays, tl.hits, tl.lodHits, tl.exact, tl.closeT, tl.grazing,
                100.0 * tl.grazing / std::max(1, tl.rays), tl.bad);
    if (!tl.firstBad.empty())
        std::printf("      first bad: %s\n", tl.firstBad.c_str());
    TV_CHECK_EQ(tl.bad, 0);
    TV_CHECK(tl.grazing * 200 <= tl.rays); // at most 0.5% grazing cases
    TV_CHECK(tl.hits > tl.rays / 10);
    TV_CHECK(tl.lodHits > 0);
}

TV_TEST(HwIncrementalChunksChanged) {
    // A consumer that updates only the chunks in CommitResult::chunksChanged (and the top)
    // matches a fresh full rebuild after every commit, through a sequence of edits.
    World world(5, std::span<const LodMaterial>{}, 1);
    CommitOptions wait;
    wait.wait = true;
    const VoxelAttr a{1, 0x2222};
    const VoxelAttr b{2, 0x3333};
    auto corner = [](int32_t x, int32_t y, int32_t z) {
        return ivec3{x * kChunkSize, y * kChunkSize, z * kChunkSize};
    };
    BoxConsumer consumer;
    auto sync = [&](const CommitResult& r, std::vector<ivec3> want, const char* step) {
        TV_CHECK(r.chunksChanged == zyxSorted(want));
        consumer.apply(world.view(), r.chunksChanged);
        consumer.check(world.view());
        std::printf("    [%s] chunks changed: %zu\n", step, r.chunksChanged.size());
    };

    // Step 0: three chunks, the first state.
    world.set(ivec3{10, 10, 10}, a);
    world.set(ivec3{300, 600, 800}, a);
    world.fillBox(ivec3{700, 40, 30}, ivec3{760, 80, 90}, b);
    CommitResult r = world.commit(wait);
    TV_CHECK(r.chunksChanged == zyxSorted({corner(0, 0, 0), corner(2, 0, 0), corner(1, 2, 3)}));
    consumer.applyAll(world.view());
    consumer.check(world.view());

    // Step 1: several edits to one chunk in one commit, and one edit in another chunk.
    for (int32_t i = 0; i < 5; ++i)
        world.set(ivec3{1000 + i, 1020, 1000}, a); // chunk (3, 3, 3)
    world.set(ivec3{300, 601, 800}, b);            // chunk (1, 2, 3), already non-empty
    r = world.commit(wait);
    sync(r, {corner(3, 3, 3), corner(1, 2, 3)}, "several edits");

    // Step 2: a chunk emptied by its last voxel's erase.
    world.erase(ivec3{10, 10, 10});
    r = world.commit(wait);
    sync(r, {corner(0, 0, 0)}, "emptied chunk");

    // Step 3: a chunk filled from empty, and a chunk filled across its face from empty.
    world.fillSphere(vec3{100.0f, 800.0f, 100.0f}, 20.0f, a); // chunk (0, 3, 0)
    world.set(ivec3{256, 10, 10}, a);                         // chunk (1, 0, 0)
    r = world.commit(wait);
    sync(r, {corner(0, 3, 0), corner(1, 0, 0)}, "filled chunks");

    // Step 4: an edit next to a chunk face. Only its own chunk is listed; the neighbour is
    // LOD-dirty and its boxes do not change.
    world.set(ivec3{255, 10, 10}, b); // chunk (0, 0, 0), neighbour (1, 0, 0)
    r = world.commit(wait);
    sync(r, {corner(0, 0, 0)}, "face neighbour");

    // Step 5: setMaterials rebuilds the LOD only: no voxel changed, so nothing is listed.
    LodMaterial materials[2]{};
    world.setMaterials(materials);
    r = world.commit(wait);
    sync(r, {}, "setMaterials");

    // Step 6: lazy commits (no wait): the chunk is listed by the commit that integrates it;
    // the consumer stays consistent with the committed view at every commit.
    world.set(ivec3{600, 600, 600}, a); // chunk (2, 2, 2)
    CommitOptions lazy;
    std::vector<ivec3> seen;
    for (int k = 0; k < 500 && (k == 0 || world.dirty()); ++k) {
        r = world.commit(lazy);
        seen.insert(seen.end(), r.chunksChanged.begin(), r.chunksChanged.end());
        consumer.apply(world.view(), r.chunksChanged);
        consumer.check(world.view());
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    TV_CHECK(!world.dirty());
    TV_CHECK(zyxSorted(seen) == zyxSorted({corner(2, 2, 2)}));

    // Step 7: an edit across two chunk faces (two chunks) and a sphere in one more chunk.
    world.fillBox(ivec3{250, 20, 20}, ivec3{262, 30, 30}, b); // chunks (0, 0, 0) and (1, 0, 0)
    world.fillSphere(vec3{100.0f, 700.0f, 100.0f}, 10.0f, a); // chunk (0, 2, 0)
    r = world.commit(wait);
    sync(r, {corner(0, 0, 0), corner(1, 0, 0), corner(0, 2, 0)}, "two faces and a sphere");

    // Step 8: nothing edited.
    r = world.commit(wait);
    sync(r, {}, "no edits");

    // Step 9: erase the whole world: every non-empty chunk is listed, then the top is empty.
    std::vector<ivec3> nonEmpty;
    for (const ivec3 m : chunkCorners(world.view().extent()))
        if (world.view().nodeAt(m, tv::voxel::kChunkLevel))
            nonEmpty.push_back(m);
    world.eraseBox(ivec3{0, 0, 0}, ivec3{world.extent(), world.extent(), world.extent()});
    r = world.commit(wait);
    sync(r, nonEmpty, "erase all");
    std::vector<HwBox> top;
    hwTopCoarseBoxes(world.view(), top);
    TV_CHECK(top.empty());
    TV_CHECK(world.chunkCount() == 0);
    TV_CHECK(!nonEmpty.empty());
}
