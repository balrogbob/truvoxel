// Tests for the truncated (coarse) copies of a tree (voxel/truncate.hpp, M12, lod.hpp
// "Truncation"): the layout of truncateTree, exact agreement with the full tree wherever every
// group of a kept node is a LOD leaf, the forced stop at groups with LOD off, and the hw box
// decomposition of a truncated tree against raycast().
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/hw_boxes.hpp"
#include "voxel/lod.hpp"
#include "voxel/raycast.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"
#include "voxel/truncate.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::buildLod;
using tv::voxel::childCoord;
using tv::voxel::childGroup;
using tv::voxel::childIndex;
using tv::voxel::hwAllFineBoxes;
using tv::voxel::hwCoarseBoxes;
using tv::voxel::HwBox;
using tv::voxel::isTruncated;
using tv::voxel::LodData;
using tv::voxel::LodRecord;
using tv::voxel::LodView;
using tv::voxel::lodGroupRecord;
using tv::voxel::lodIsLeaf;
using tv::voxel::levelSize;
using tv::voxel::NodeLod;
using tv::voxel::Node;
using tv::voxel::raycast;
using tv::voxel::raycastBoxes;
using tv::voxel::raycastReference;
using tv::voxel::Ray;
using tv::voxel::RayHit;
using tv::voxel::truncatedCellSize;
using tv::voxel::truncateTree;
using tv::voxel::TruncatedTree;
using tv::voxel::TreeView;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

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

// A tree and the solid voxel centres rays are aimed at.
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
        // Radii up to n / 16 keep the fill cheap (a radius-n/8 sphere is ~9 M voxels at 1024).
        s.tree.fillSphere(c, rng.uniform(2.0f, std::max(3.0f, float(n) / 16.0f)), rng.attr());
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

// Origins near a target, far from it, or anywhere around the tree; random, aimed, axis-aligned
// and zero-component directions (as hw_boxes_test.cpp).
Ray randomRay(Rng& rng, const Scene& s) {
    const float n = static_cast<float>(s.tree.extent());
    const vec3 t = s.targets[static_cast<size_t>(rng.range(0, int32_t(s.targets.size()) - 1))];
    vec3 origin;
    const float mode = rng.uniform(0.0f, 1.0f);
    if (mode < 0.3f)
        origin = t + randomUnit(rng) * rng.uniform(0.0f, 4.0f);
    else if (mode < 0.6f)
        origin = t + randomUnit(rng) * rng.uniform(0.6f * n, 1.5f * n);
    else
        origin = vec3{rng.uniform(-0.3f * n, 1.3f * n), rng.uniform(-0.3f * n, 1.3f * n),
                      rng.uniform(-0.3f * n, 1.3f * n)};
    if (rng.chance(0.15f))
        origin = vec3{std::floor(origin.x), std::floor(origin.y), std::floor(origin.z)};
    vec3 dir;
    if (rng.chance(0.5f))
        dir = t + randomUnit(rng) * rng.uniform(0.0f, 2.0f) - origin;
    else
        dir = randomUnit(rng);
    if (rng.chance(0.2f))
        dir[rng.range(0, 2)] = 0.0f;
    if (rng.chance(0.1f)) {
        dir = vec3{0.0f, 0.0f, 0.0f};
        dir[rng.range(0, 2)] = rng.chance(0.5f) ? 1.0f : -1.0f;
    }
    dir = dir * rng.uniform(0.2f, 2.0f);
    return Ray{origin, dir};
}

float randomTMax(Rng& rng, float n) { return rng.chance(0.5f) ? kInf : rng.uniform(0.5f * n, 3.0f * n); }

bool sameRecord(const LodRecord& a, const LodRecord& b) {
    return a.albedo == b.albedo && a.emission == b.emission &&
           a.normalMaterial == b.normalMaterial && a.reserved == b.reserved;
}

// Same hit: t bit for bit, cell, normal, lodLevel, attr, and for LOD hits the record's content
// (indices into different arrays). steps are not compared.
bool sameHit(const RayHit& a, const RayHit& b, std::span<const LodRecord> ra,
             std::span<const LodRecord> rb) {
    if (a.hit != b.hit)
        return false;
    if (!a.hit)
        return true;
    if (std::bit_cast<uint32_t>(a.t) != std::bit_cast<uint32_t>(b.t) || a.voxel != b.voxel ||
        a.normal != b.normal || a.lodLevel != b.lodLevel || a.attr != b.attr)
        return false;
    if (a.lodLevel > 0)
        return sameRecord(ra[a.lodRecord], rb[b.lodRecord]);
    return true;
}

// Visits the non-empty nodes at level `keep` (min corner in `min`), descending from `node`.
template <typename F>
void forEachKeepNode(TreeView t, uint32_t node, uint32_t level, ivec3 min, uint32_t keep, F& f) {
    if (level == keep) {
        f(min);
        return;
    }
    const Node& n = t.nodes[node];
    const uint64_t mask = n.mask();
    const int32_t sc = levelSize(level - 1);
    uint32_t j = 0;
    for (uint64_t m = mask; m != 0; m &= m - 1, ++j) {
        const auto i = static_cast<uint32_t>(std::countr_zero(m));
        const ivec3 c = childCoord(i);
        forEachKeepNode(t, n.childBase + j, level - 1,
                        ivec3{min.x + c.x * sc, min.y + c.y * sc, min.z + c.z * sc}, keep, f);
    }
}

// Min corner of group g of the keep-cell at `min`.
ivec3 groupMin(ivec3 min, uint32_t keep, uint32_t g) {
    const int32_t s = truncatedCellSize(keep);
    return ivec3{min.x + int32_t(g & 1u) * s, min.y + int32_t((g >> 1) & 1u) * s,
                 min.z + int32_t(g >> 2) * s};
}

// A scale for which every group of every non-empty node at level `keep` is a LOD leaf from
// `camera` (lodIsLeaf: distance * scale >= group size), with a small margin. Camera positions
// used below are a fraction away from every group centre, so the distance is positive.
float leafScale(TreeView tree, uint32_t keep, vec3 camera) {
    float dmin = kInf;
    const int32_t s = truncatedCellSize(keep);
    auto visit = [&](ivec3 min) {
        for (uint32_t g = 0; g < 8; ++g) {
            const ivec3 gm = groupMin(min, keep, g);
            const vec3 centre{float(gm.x) + 0.5f * float(s), float(gm.y) + 0.5f * float(s),
                              float(gm.z) + 0.5f * float(s)};
            dmin = std::min(dmin, length(centre - camera));
        }
    };
    forEachKeepNode(tree, 0, tree.rootLevel, ivec3{}, keep, visit);
    if (!(dmin < kInf) || dmin <= 0.0f)
        return 1.0f;
    return float(s) / dmin * 1.01f;
}

// Scenes and keep levels used by the traversal tests.
struct Case {
    const char* name;
    Scene scene;
    std::vector<uint32_t> keeps;
};
std::vector<Case> truncationCases() {
    std::vector<Case> cases;
    cases.push_back({"terrain256", terrainScene(4), {2, 3}});
    // Two solid slabs make some groups of the keep-4 nodes majority-solid (a group is solid when
    // at least half its children are), so the forced stop is hit at every keep level.
    Scene mixed = sparseScene(5, 0x7C01, 300, 6);
    VoxelAttr slab{2, 0x2222};
    mixed.tree.fillBox(ivec3{256, 0, 256}, ivec3{384, 64, 384}, slab);
    mixed.tree.fillBox(ivec3{640, 0, 640}, ivec3{768, 64, 768}, slab);
    mixed.targets.push_back(vec3{320.0f, 30.0f, 320.0f});
    mixed.targets.push_back(vec3{700.0f, 30.0f, 700.0f});
    cases.push_back({"blobs1024", std::move(mixed), {2, 3, 4}});
    return cases;
}

// Three cameras, each a fraction away from the tree and from every group centre.
std::vector<vec3> truncationCameras(float n) {
    return {vec3{-0.6f * n + 0.37f, 0.45f * n + 0.61f, 0.41f * n + 0.23f},
            vec3{0.5f * n + 0.37f, 1.7f * n + 0.61f, 0.5f * n + 0.23f},
            vec3{1.3f * n + 0.37f, -0.2f * n + 0.61f, 0.2f * n + 0.23f}};
}

// Parallel walk of the full tree and its truncated copy, checking the layout: masks kept,
// truncation flags exactly at level keep, NodeLods equal (recordBase rebased), records equal
// by content, and the compact order (a node's run placed when the node is visited, children in
// bit order). `next` is the count of slots placed so far.
struct LayoutCheck {
    TreeView src;
    const LodData* srcLod = nullptr;
    const TruncatedTree* dst = nullptr;
    uint32_t keep = 0;
    uint32_t next = 1;
};

void checkLayout(LayoutCheck& c, uint32_t s, uint32_t d, uint32_t level) {
    const Node& sn = c.src.nodes[s];
    const Node& dn = c.dst->nodes[d];
    const NodeLod& sl = c.srcLod->nodes[s];
    const NodeLod& dl = c.dst->lod[d];
    const uint64_t mask = sn.mask();
    const auto k = static_cast<uint32_t>(std::popcount(mask));
    TV_CHECK(dn.mask() == mask);
    TV_CHECK(dn.maskLo == sn.maskLo && dn.maskHi == sn.maskHi);
    TV_CHECK(dl.collapsed() == sl.collapsed() && dl.exposed() == sl.exposed());
    TV_CHECK(dl.groups == sl.groups);
    TV_CHECK(dl.reserved[0] == sl.reserved[0] && dl.reserved[1] == sl.reserved[1]);
    // Records: own cell, then the set groups, by content (recordBase rebased).
    const uint32_t count = 1u + static_cast<uint32_t>(std::popcount(sl.groups));
    TV_REQUIRE(uint64_t{dl.recordBase} + count <= c.dst->records.size());
    for (uint32_t r = 0; r < count; ++r)
        TV_CHECK(sameRecord(c.dst->records[dl.recordBase + r], c.srcLod->records[sl.recordBase + r]));
    if (k == 0) {
        TV_CHECK(!isTruncated(dn));
        return;
    }
    if (level == c.keep) {
        TV_CHECK(isTruncated(dn));
        TV_CHECK(dn.childBase == 0);
        return;
    }
    TV_CHECK(!isTruncated(dn));
    TV_CHECK(dn.childBase == c.next);
    const uint32_t base = c.next;
    c.next += k;
    for (uint32_t j = 0; j < k; ++j)
        checkLayout(c, sn.childBase + j, base + j, level - 1);
}

uint32_t countAtLeast(TreeView t, uint32_t node, uint32_t level, uint32_t keep) {
    uint32_t n = 1;
    if (level > keep) {
        const uint64_t mask = t.nodes[node].mask();
        uint32_t j = 0;
        for (uint64_t m = mask; m != 0; m &= m - 1, ++j)
            n += countAtLeast(t, t.nodes[node].childBase + j, level - 1, keep);
    }
    return n;
}

// Checks the hw box result against raycast() as the hw test does: the same hit, or the same
// cell and normal with t close, or a grazing hit (a hit point on a cell edge or corner).
int latticeAxes(vec3 p) {
    int c = 0;
    for (int a = 0; a < 3; ++a) {
        const float r = std::round(p[a]);
        if (std::fabs(p[a] - r) <= 1e-3f * std::max(1.0f, std::fabs(p[a])))
            ++c;
    }
    return c;
}
bool grazingHit(const Ray& ray, const RayHit& h) {
    return h.hit && latticeAxes(ray.origin + ray.direction * h.t) >= 2;
}
bool agreeHw(const Ray& ray, const RayHit& a, const RayHit& b, std::span<const LodRecord> rec) {
    if (sameHit(a, b, rec, rec))
        return true;
    if (a.hit != b.hit)
        return grazingHit(ray, a) || grazingHit(ray, b);
    const bool sameCell = a.voxel == b.voxel && a.lodLevel == b.lodLevel && a.normal == b.normal;
    if (a.hit && sameCell && std::fabs(a.t - b.t) <= 1e-4f * std::max(1.0f, std::fabs(a.t)))
        return true;
    return grazingHit(ray, a) || grazingHit(ray, b);
}

} // namespace

TV_TEST(TruncateLayout) {
    std::vector<Case> cases;
    cases.push_back({"terrain16", terrainScene(2), {2}});
    cases.push_back({"terrain256", terrainScene(4), {2, 3, 4}});
    cases.push_back({"sparse64", sparseScene(3, 0x7A01, 150, 3), {2, 3}});
    cases.push_back({"blobs1024", sparseScene(5, 0x7A02, 300, 6), {2, 3, 4, 5}});
    cases.push_back({"empty256", Scene(4), {2, 3, 4}});
    cases.push_back({"single64", Scene(3), {2, 3}});
    cases.back().scene.tree.set(ivec3{5, 9, 3}, VoxelAttr{3, 0x1234}); // its one voxel

    for (const Case& cs : cases) {
        const VoxelTree& tree = cs.scene.tree;
        const TreeView src(tree);
        const LodData full = buildLod(tree);
        for (uint32_t keep = 2; keep <= tree.rootLevel(); ++keep) {
            const TruncatedTree tt = truncateTree(src, full, keep);
            const std::string what = std::string(cs.name) + " keep " + std::to_string(keep);
            std::printf("    %s: %zu nodes, %zu records\n", what.c_str(), tt.nodes.size(),
                        tt.records.size());
            TV_CHECK_EQ(tt.rootLevel, tree.rootLevel());
            TV_CHECK(tt.view().attrs.empty());
            TV_CHECK(!tt.records.empty());
            TV_CHECK(tt.lod.size() == tt.nodes.size());
            // Node count: nodes of level >= keep (the root of an empty tree included).
            const uint32_t expectNodes = countAtLeast(src, 0, tree.rootLevel(), keep);
            TV_CHECK_EQ(tt.nodes.size(), size_t{expectNodes});
            // Parallel walk: masks, flags, NodeLods, records, compact order.
            LayoutCheck c{src, &full, &tt, keep, 1};
            checkLayout(c, 0, 0, tree.rootLevel());
            TV_CHECK_EQ(size_t{c.next}, tt.nodes.size());
            // Records in node order: each node's block starts where the previous one ended.
            uint32_t running = 0;
            for (size_t i = 0; i < tt.nodes.size(); ++i) {
                TV_CHECK_EQ(tt.lod[i].recordBase, running);
                running += 1u + static_cast<uint32_t>(std::popcount(tt.lod[i].groups));
            }
            TV_CHECK_EQ(running, uint32_t(tt.records.size()));
        }
    }
}

TV_TEST(TruncateExactWhereLeaves) {
    // Every group of every kept node is a LOD leaf from the camera (leafScale), so the full
    // tree's traversal stops at the same cells as the truncated tree's: the hits are identical
    // (t bit for bit, cell, normal, lodLevel, attr and record content).
    std::vector<Case> cases = truncationCases();
    Rng rng(0xE4AC7);
    for (Case& cs : cases) {
        const VoxelTree& tree = cs.scene.tree;
        const TreeView src(tree);
        const LodData full = buildLod(tree);
        const float n = static_cast<float>(tree.extent());
        for (uint32_t keep : cs.keeps) {
            const TruncatedTree tt = truncateTree(src, full, keep);
            int hits = 0;
            int bad = 0;
            std::string firstBad;
            for (const vec3& camera : truncationCameras(n)) {
                const float scale = leafScale(src, keep, camera);
                const LodView fullView{full.nodes, camera, scale, 0, full.records};
                const LodView truncView{tt.lod, camera, scale, 0, tt.records};
                // Check the premise: every group of every kept node is a leaf.
                int notLeaf = 0;
                auto visit = [&](ivec3 min) {
                    for (uint32_t g = 0; g < 8; ++g)
                        if (!lodIsLeaf(truncView, groupMin(min, keep, g), truncatedCellSize(keep)))
                            ++notLeaf;
                };
                forEachKeepNode(src, 0, tree.rootLevel(), ivec3{}, keep, visit);
                TV_CHECK_EQ(notLeaf, 0);
                for (int i = 0; i < 1000; ++i) {
                    const Ray ray = randomRay(rng, cs.scene);
                    const float tMax = randomTMax(rng, n);
                    const RayHit a = raycast(src, ray, tMax, &fullView);
                    const RayHit b = raycast(tt.view(), ray, tMax, &truncView);
                    if (a.hit)
                        ++hits;
                    if (!sameHit(a, b, full.records, tt.records)) {
                        ++bad;
                        if (firstBad.empty()) {
                            char buf[256];
                            std::snprintf(buf, sizeof buf,
                                          "hit %d/%d t %.9g/%.9g lod %u/%u", int(a.hit),
                                          int(b.hit), a.t, b.t, a.lodLevel, b.lodLevel);
                            firstBad = buf;
                        }
                    }
                }
            }
            std::printf("    [%s keep %u] %d hits, %d mismatches\n", cs.name, keep, hits, bad);
            TV_CHECK(hits > 0);
            TV_CHECK_EQ(bad, 0);
            if (bad != 0)
                std::printf("      first mismatch: %s\n", firstBad.c_str());
        }
    }
}

TV_TEST(TruncateForcedWithLodOff) {
    // LOD off (scale 0) but the nodes given: a truncated node is still a stop at its groups,
    // so every hit is a group cell of size 2 * 4^(keep - 1) with e = 2 * keep - 1, and its
    // record is the source group's record.
    std::vector<Case> cases = truncationCases();
    Rng rng(0xF0C5);
    for (Case& cs : cases) {
        const VoxelTree& tree = cs.scene.tree;
        const TreeView src(tree);
        const LodData full = buildLod(tree);
        const float n = static_cast<float>(tree.extent());
        for (uint32_t keep : cs.keeps) {
            const TruncatedTree tt = truncateTree(src, full, keep);
            const LodView off{tt.lod, vec3{0.0f, 0.0f, 0.0f}, 0.0f, 0, tt.records};
            const int32_t size = truncatedCellSize(keep);
            int hits = 0;
            int badCell = 0;
            int badRecord = 0;
            int badReference = 0;
            for (int i = 0; i < 800; ++i) {
                const Ray ray = randomRay(rng, cs.scene);
                const float tMax = randomTMax(rng, n);
                const RayHit b = raycast(tt.view(), ray, tMax, &off);
                const RayHit ref = raycastReference(tt.view(), ray, tMax, &off);
                if (b.hit != ref.hit || (b.hit && (b.voxel != ref.voxel || b.lodLevel != ref.lodLevel)))
                    if (!grazingHit(ray, b) && !grazingHit(ray, ref))
                        ++badReference;
                if (!b.hit)
                    continue;
                ++hits;
                // A group cell of the truncated level: e = 2 keep - 1, aligned to its size.
                if (b.lodLevel != 2 * keep - 1 || (b.voxel.x & (size - 1)) != 0 ||
                    (b.voxel.y & (size - 1)) != 0 || (b.voxel.z & (size - 1)) != 0) {
                    ++badCell;
                    continue;
                }
                // Its record is the record of the source's group (same node, same group bit).
                const uint32_t k = *TreeView(tree).nodeAt(b.voxel, keep);
                const uint32_t g = childGroup(childIndex(ivec3{(b.voxel.x / levelSize(keep - 1)) & 3,
                                                              (b.voxel.y / levelSize(keep - 1)) & 3,
                                                              (b.voxel.z / levelSize(keep - 1)) & 3}));
                const LodRecord& want = full.records[lodGroupRecord(full.nodes[k], g)];
                if (!sameRecord(tt.records[b.lodRecord], want))
                    ++badRecord;
            }
            std::printf("    [%s keep %u] %d group hits, %d bad cells, %d bad records, %d reference "
                        "mismatches\n",
                        cs.name, keep, hits, badCell, badRecord, badReference);
            TV_CHECK(hits > 0);
            TV_CHECK_EQ(badCell, 0);
            TV_CHECK_EQ(badRecord, 0);
            TV_CHECK_EQ(badReference, 0);
        }
    }
}

TV_TEST(TruncateHwBoxesAgree) {
    // The hw box decomposition of a truncated tree (fine boxes, and coarse boxes for its group
    // boxes) agrees with raycast() on the same truncated tree with LOD on.
    std::vector<Case> cases = truncationCases();
    Rng rng(0x7B0C);
    for (Case& cs : cases) {
        const VoxelTree& tree = cs.scene.tree;
        const TreeView src(tree);
        const LodData full = buildLod(tree);
        const float n = static_cast<float>(tree.extent());
        for (uint32_t keep : cs.keeps) {
            // The 1024 scene at keep 2 has ~1600 nodes; the brute-force raycastBoxes over its
            // boxes is slow in Debug. Keep 2 is covered on the 256 terrain.
            if (tree.rootLevel() >= 5 && keep == 2)
                continue;
            const TruncatedTree tt = truncateTree(src, full, keep);
            const TreeView view = tt.view();
            std::vector<HwBox> fine;
            std::vector<HwBox> coarse;
            hwAllFineBoxes(view, fine);
            hwCoarseBoxes(view, coarse);
            const float scales[3] = {8.0f / n, 32.0f / n, 2.0f / n};
            int rays = 0;
            int lodHits = 0;
            int bad = 0;
            std::string firstBad;
            for (int c = 0; c < 3; ++c) {
                const vec3 camera = truncationCameras(n)[static_cast<size_t>(c)];
                const LodView lod{tt.lod, camera, scales[c], 0, tt.records};
                for (int i = 0; i < 200; ++i) {
                    const Ray ray = randomRay(rng, cs.scene);
                    const float tMax = randomTMax(rng, n);
                    const RayHit a = raycast(view, ray, tMax, &lod);
                    const RayHit b = raycastBoxes(view, fine, coarse, ray, tMax, &lod);
                    ++rays;
                    if (a.hit && a.lodLevel > 0)
                        ++lodHits;
                    if (!agreeHw(ray, a, b, tt.records)) {
                        ++bad;
                        if (firstBad.empty()) {
                            char buf[256];
                            std::snprintf(buf, sizeof buf, "hit %d/%d t %.9g/%.9g lod %u/%u",
                                          int(a.hit), int(b.hit), a.t, b.t, a.lodLevel,
                                          b.lodLevel);
                            firstBad = buf;
                        }
                    }
                }
            }
            std::printf("    [%s keep %u] %d rays, %d LOD hits, %d bad\n", cs.name, keep, rays,
                        lodHits, bad);
            TV_CHECK(lodHits > 0);
            TV_CHECK_EQ(bad, 0);
            if (bad != 0)
                std::printf("      first bad: %s\n", firstBad.c_str());
        }
    }
}
