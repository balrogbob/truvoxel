// Tests for the view-dependent LOD data and descent (voxel/lod.hpp): buildLod, the leaf rule,
// lodScale, lodQuery and the appearance records (blend, packing, layout).
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <thread>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::buildLod;
using tv::voxel::childCoord;
using tv::voxel::childGroup;
using tv::voxel::childIndex;
using tv::voxel::decodeNormal;
using tv::voxel::encodeNormal;
using tv::voxel::groupChildMask;
using tv::voxel::LodCell;
using tv::voxel::LodData;
using tv::voxel::LodMaterial;
using tv::voxel::LodRecord;
using tv::voxel::LodView;
using tv::voxel::levelSize;
using tv::voxel::LodBorder;
using tv::voxel::LodBuilder;
using tv::voxel::LodSums;
using tv::voxel::lodGroupRecord;
using tv::voxel::lodIsLeaf;
using tv::voxel::lodQuery;
using tv::voxel::lodRecordAttr;
using tv::voxel::lodScale;
using tv::voxel::Node;
using tv::voxel::TreeView;
using tv::voxel::NodeLod;
using tv::voxel::packLodAlbedo;
using tv::voxel::packRgb9e5;
using tv::voxel::rankBelow;
using tv::voxel::unpackLodAlbedo;
using tv::voxel::unpackRgb9e5;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

// Child slot of child i of node `node` (node array or attribute array, by level).
uint32_t childSlot(const VoxelTree& tree, uint32_t node, uint32_t i) {
    const Node& n = tree.nodes()[node];
    return n.childBase + rankBelow(n.mask(), i);
}

// Index of the child of node `node` at local coordinates (x, y, z).
uint32_t localIndex(int32_t x, int32_t y, int32_t z) {
    return static_cast<uint32_t>(x + 4 * y + 16 * z);
}

// Marks every node reachable from `node` at `level`.
void markReachable(const VoxelTree& tree, uint32_t node, uint32_t level, std::vector<bool>& seen) {
    seen[node] = true;
    if (level <= 1)
        return;
    const Node& n = tree.nodes()[node];
    const uint64_t mask = n.mask();
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) != 0)
            markReachable(tree, childSlot(tree, node, i), level - 1, seen);
    }
}

// Fills the whole level-1 block at block coordinates (bx, by, bz) of a 16^3 tree (rootLevel 2).
void fillBlock(VoxelTree& tree, int32_t bx, int32_t by, int32_t bz) {
    tree.fillBox(ivec3{4 * bx, 4 * by, 4 * bz}, ivec3{4 * bx + 4, 4 * by + 4, 4 * bz + 4},
                 VoxelAttr{7, 0});
}

// Surface voxel by definition (lod.hpp, "exposed"): solid, and a face neighbour is empty or
// outside the tree.
bool bruteExposed(const VoxelTree& tree, ivec3 v) {
    if (!tree.get(v))
        return false;
    const ivec3 steps[6] = {ivec3{1, 0, 0},  ivec3{-1, 0, 0}, ivec3{0, 1, 0},
                            ivec3{0, -1, 0}, ivec3{0, 0, 1},  ivec3{0, 0, -1}};
    for (const ivec3& s : steps) {
        const ivec3 p = v + s;
        if (!tree.contains(p) || !tree.get(p))
            return true;
    }
    return false;
}

// Checks the exposed mask of every level-1 node of a 16^3 tree (rootLevel 2) against bruteExposed.
void checkExposureAll(const VoxelTree& tree, const std::vector<NodeLod>& lod) {
    const Node& root = tree.nodes()[0];
    for (uint32_t i = 0; i < 64; ++i) {
        if (((root.mask() >> i) & 1u) == 0)
            continue;
        const uint32_t leaf = childSlot(tree, 0, i);
        const ivec3 origin = childCoord(i) * 4;
        uint64_t expected = 0;
        for (uint32_t j = 0; j < 64; ++j) {
            if (bruteExposed(tree, origin + childCoord(j)))
                expected |= uint64_t(1) << j;
        }
        TV_CHECK(lod[leaf].exposed() == expected);
    }
}

// ---- Brute-force appearance (lod.hpp, "Appearance"), from tree queries only ----

// Blend sums of a cell, as the spec defines them, in plain doubles.
struct RefBlend {
    double w = 0.0; // W
    double n = 0.0; // solid voxels
    double wAlbedo[3] = {}, uAlbedo[3] = {};
    double wEmission[3] = {}, uEmission[3] = {};
    double wNormal[3] = {}, uNormal[3] = {};
    uint32_t material = 0; // dominant material
};

void addRef(RefBlend& a, const RefBlend& b) {
    a.w += b.w;
    a.n += b.n;
    for (int k = 0; k < 3; ++k) {
        a.wAlbedo[k] += b.wAlbedo[k];
        a.uAlbedo[k] += b.uAlbedo[k];
        a.wEmission[k] += b.wEmission[k];
        a.uEmission[k] += b.uEmission[k];
        a.wNormal[k] += b.wNormal[k];
        a.uNormal[k] += b.uNormal[k];
    }
}

// The blend of the single voxel v: its face weight is the number of empty face neighbours.
RefBlend refVoxel(const VoxelTree& tree, std::span<const LodMaterial> mats, ivec3 v) {
    RefBlend r;
    const std::optional<VoxelAttr> a = tree.get(v);
    if (!a)
        return r;
    const ivec3 steps[6] = {ivec3{1, 0, 0},  ivec3{-1, 0, 0}, ivec3{0, 1, 0},
                            ivec3{0, -1, 0}, ivec3{0, 0, 1},  ivec3{0, 0, -1}};
    int empty = 0;
    for (const ivec3& s : steps) {
        const ivec3 p = v + s;
        if (!tree.contains(p) || !tree.get(p))
            ++empty;
    }
    const LodMaterial m = a->material < mats.size() ? mats[a->material] : LodMaterial{};
    r.w = empty;
    r.n = 1.0;
    r.material = a->material;
    for (int k = 0; k < 3; ++k) {
        r.wAlbedo[k] = empty * double(m.albedo[k]);
        r.uAlbedo[k] = double(m.albedo[k]);
        r.wEmission[k] = empty * double(m.emission[k]);
        r.uEmission[k] = double(m.emission[k]);
    }
    if (a->normal != 0) {
        const vec3 d = decodeNormal(a->normal);
        for (int k = 0; k < 3; ++k) {
            r.wNormal[k] = empty * double(d[k]);
            r.uNormal[k] = double(d[k]);
        }
    }
    return r;
}

// The blend of the cell [origin, origin + size)^3. Sub-cells are the 8 halves in index order
// k = x + 2y + 4z; the dominant sub-cell has the largest U (U = W when the cell's W > 0, else
// the solid count), ties to the lowest k.
RefBlend refCell(const VoxelTree& tree, std::span<const LodMaterial> mats, ivec3 origin,
                 int32_t size) {
    if (size == 1)
        return refVoxel(tree, mats, origin);
    const int32_t h = size / 2;
    std::array<RefBlend, 8> sub;
    RefBlend total;
    for (int k = 0; k < 8; ++k) {
        const ivec3 o = origin + ivec3{(k & 1) * h, ((k >> 1) & 1) * h, ((k >> 2) & 1) * h};
        sub[k] = refCell(tree, mats, o, h);
        addRef(total, sub[k]);
    }
    if (total.n > 0.0) {
        const bool weighted = total.w > 0.0;
        double best = -1.0;
        for (int k = 0; k < 8; ++k) {
            const double u = weighted ? sub[k].w : sub[k].n;
            if (u > best) {
                best = u;
                total.material = sub[k].material;
            }
        }
    }
    return total;
}

// Checks one record against the brute-force blend of its cell. Albedo and emission are within
// the quantisation (albedo: 1/1023 per channel; emission: RGB9E5's 2^-9 of the largest channel).
void checkRecord(const LodRecord& rec, const RefBlend& ref) {
    if (ref.n == 0.0) {
        TV_CHECK(rec.albedo == 0 && rec.emission == 0 && rec.normalMaterial == 0);
        return;
    }
    const bool weighted = ref.w > 0.0;
    const double total = weighted ? ref.w : ref.n;
    const vec3 alb = unpackLodAlbedo(rec.albedo);
    const vec3 em = unpackRgb9e5(rec.emission);
    double maxEm = 1.0;
    for (int k = 0; k < 3; ++k)
        maxEm = std::max(maxEm, std::fabs(weighted ? ref.wEmission[k] / total
                                                   : ref.uEmission[k] / total));
    for (int k = 0; k < 3; ++k) {
        const double expAlbedo = (weighted ? ref.wAlbedo[k] : ref.uAlbedo[k]) / total;
        TV_CHECK(std::fabs(double(alb[k]) - expAlbedo) <= 1e-3);
        const double expEmission = (weighted ? ref.wEmission[k] : ref.uEmission[k]) / total;
        TV_CHECK(std::fabs(double(em[k]) - expEmission) <= 0.002 * maxEm + 1e-6);
    }
    const double nx = weighted ? ref.wNormal[0] : ref.uNormal[0];
    const double ny = weighted ? ref.wNormal[1] : ref.uNormal[1];
    const double nz = weighted ? ref.wNormal[2] : ref.uNormal[2];
    const double len = std::sqrt(nx * nx + ny * ny + nz * nz);
    const uint16_t enc = static_cast<uint16_t>(rec.normalMaterial & 0xFFFFu);
    if (len >= 1e-3) {
        TV_CHECK(enc != 0);
        const vec3 want = normalize(vec3{static_cast<float>(nx), static_cast<float>(ny),
                                         static_cast<float>(nz)});
        TV_CHECK(dot(decodeNormal(enc), want) > 0.99f);
    }
    TV_CHECK_EQ(lodRecordAttr(rec).material, static_cast<uint16_t>(ref.material));
}

// Checks every record of every reachable node of `tree` (node cell and group cells) against
// the brute-force blend, walking the tree with the cell origins.
void checkAllRecords(const VoxelTree& tree, const LodData& lod, std::span<const LodMaterial> mats,
                     uint32_t node, uint32_t level, ivec3 origin) {
    const NodeLod& nl = lod.nodes[node];
    TV_REQUIRE(nl.recordBase < lod.records.size());
    checkRecord(lod.records[nl.recordBase], refCell(tree, mats, origin, tv::voxel::levelSize(level)));
    const int32_t sc = tv::voxel::levelSize(level - 1);
    const int32_t gSize = 2 * sc;
    for (uint32_t g = 0; g < 8; ++g) {
        if (((nl.groups >> g) & 1u) == 0)
            continue;
        const ivec3 gOrigin = origin + ivec3{static_cast<int32_t>(g & 1) * gSize,
                                             static_cast<int32_t>((g >> 1) & 1) * gSize,
                                             static_cast<int32_t>(g >> 2) * gSize};
        const uint32_t record = lodGroupRecord(nl, g);
        TV_REQUIRE(record < lod.records.size());
        checkRecord(lod.records[record], refCell(tree, mats, gOrigin, gSize));
    }
    if (level <= 1)
        return;
    const Node& n = tree.nodes()[node];
    for (uint32_t i = 0; i < 64; ++i) {
        if (((n.mask() >> i) & 1u) != 0)
            checkAllRecords(tree, lod, mats, childSlot(tree, node, i), level - 1,
                            origin + childCoord(i) * sc);
    }
}

// Materials 1..count-1 with random albedo and emission (index 0 unused).
std::vector<LodMaterial> randomMaterials(std::mt19937& gen, int count) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    std::vector<LodMaterial> mats(static_cast<size_t>(count));
    for (LodMaterial& m : mats) {
        m.albedo = vec3{u(gen), u(gen), u(gen)};
        m.emission = u(gen) < 0.3f ? vec3{2.0f * u(gen), u(gen), 0.5f * u(gen)} : vec3{};
    }
    return mats;
}

// Random solids of materials 1..6, some with stored normals, plus a buried box. `extent` is the
// tree's side (16 or 64) and `count` the number of random sets.
void fillRandomScene(VoxelTree& tree, std::mt19937& gen, int32_t extent = 16, int count = 1200) {
    std::uniform_int_distribution<int32_t> pos(0, extent - 1);
    std::uniform_int_distribution<int> mat(1, 6);
    std::uniform_int_distribution<int> withNormal(0, 2);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int i = 0; i < count; ++i) {
        uint16_t normal = 0;
        if (withNormal(gen) != 0)
            normal = encodeNormal(normalize(vec3{u(gen) - 0.5f, u(gen) - 0.5f, u(gen) + 0.3f}));
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)},
                 VoxelAttr{static_cast<uint16_t>(mat(gen)), normal});
    }
    tree.fillBox(ivec3{extent / 4, extent / 4, extent / 4},
                 ivec3{3 * extent / 4, 3 * extent / 4, 3 * extent / 4},
                 VoxelAttr{3, encodeNormal(vec3{0, 1, 0})});
}

// Terrain-like scene of side `extent` (16 or 64): a surface at y = extent/2 for x < extent/2
// that steps down to y = extent/4 for x >= extent/2 (for 16: y = 8, then 4).
// Grass (material 1, normal up) is the top voxel of each column, dirt (material 2) below it.
void fillTerrain(VoxelTree& tree, int32_t extent = 16) {
    const uint16_t up = encodeNormal(vec3{0.0f, 1.0f, 0.0f});
    for (int32_t z = 0; z < extent; ++z)
        for (int32_t x = 0; x < extent; ++x) {
            const int32_t top = x < extent / 2 ? extent / 2 : extent / 4;
            for (int32_t y = 0; y < top; ++y) {
                const VoxelAttr a = y == top - 1 ? VoxelAttr{1, up} : VoxelAttr{2, 0};
                tree.set(ivec3{x, y, z}, a);
            }
        }
}

// Materials of fillTerrain: grass (green) and dirt (brown).
std::vector<LodMaterial> terrainMaterials() {
    std::vector<LodMaterial> mats(3);
    mats[1].albedo = vec3{0.2f, 0.6f, 0.1f};
    mats[2].albedo = vec3{0.45f, 0.3f, 0.15f};
    return mats;
}

} // namespace

TV_TEST(LodGroupChildMasks) {
    uint64_t all = 0;
    for (uint32_t g = 0; g < 8; ++g) {
        const uint64_t m = groupChildMask(g);
        TV_CHECK_EQ(std::popcount(m), 8);
        TV_CHECK((all & m) == 0); // disjoint
        all |= m;
        for (uint32_t i = 0; i < 64; ++i) {
            const bool inMask = ((m >> i) & 1u) != 0;
            TV_CHECK(inMask == (childGroup(i) == g));
        }
    }
    TV_CHECK(all == ~uint64_t(0)); // partition
}

TV_TEST(LodScaleFormula) {
    const float bias = 3.0f;
    const float tanHalf = 0.4142135f;
    const uint32_t height = 1080;
    const float expected = (bias * (2.0f * tanHalf)) / static_cast<float>(height);
    TV_CHECK_EQ(lodScale(bias, tanHalf, height), expected);
    TV_CHECK_EQ(lodScale(0.0f, tanHalf, height), 0.0f);
}

TV_TEST(LodIsLeafOffWhenDisabled) {
    std::vector<NodeLod> lodNodes(1);
    const LodView noNodes{std::span<const NodeLod>{}, vec3{0.0f, 0.0f, 0.0f}, 1.0f, 0, {}};
    TV_CHECK(!lodIsLeaf(noNodes, ivec3{0, 0, 0}, 1 << 20));
    const LodView zeroScale{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.0f, 0, {}};
    TV_CHECK(!lodIsLeaf(zeroScale, ivec3{1000, 0, 0}, 1));
    const LodView on{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f, 0, {}};
    TV_CHECK(lodIsLeaf(on, ivec3{100000, 0, 0}, 16));
}

TV_TEST(LodIsLeafThreshold) {
    std::vector<NodeLod> lodNodes(1);
    const LodView view{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f, 0, {}};
    // Cell of size 16 at (x, 0, 0): centre (x + 8, 8, 8); leaf iff dist2 * 0.01 >= 256,
    // i.e. dist2 >= 25600. Values chosen well away from the boundary.
    // x = 100: dist2 = 108^2 + 8^2 + 8^2 = 11792 (not a leaf).
    TV_CHECK(!lodIsLeaf(view, ivec3{100, 0, 0}, 16));
    // x = 200: dist2 = 208^2 + 128 = 43392 (leaf).
    TV_CHECK(lodIsLeaf(view, ivec3{200, 0, 0}, 16));
    // Same cell size moved to a slightly closer distance flips it: x = 150 gives
    // dist2 = 158^2 + 128 = 25092 (not a leaf), x = 160 gives 168^2 + 128 = 28352 (leaf).
    TV_CHECK(!lodIsLeaf(view, ivec3{150, 0, 0}, 16));
    TV_CHECK(lodIsLeaf(view, ivec3{160, 0, 0}, 16));
}

TV_TEST(LodBuildLevel1CollapsedIsMask) {
    VoxelTree tree(2); // 16^3
    tree.set(ivec3{0, 0, 0}, VoxelAttr{3, 1});
    tree.set(ivec3{3, 2, 1}, VoxelAttr{4, 2});
    tree.set(ivec3{2, 3, 3}, VoxelAttr{5, 3});
    const std::vector<NodeLod> lod = buildLod(tree).nodes;
    TV_REQUIRE(lod.size() == tree.nodes().size());
    const uint32_t leaf = childSlot(tree, 0, 0);
    TV_CHECK(tree.nodes()[leaf].mask() == lod[leaf].collapsed());
    TV_CHECK(lod[leaf].collapsed() == tree.nodes()[leaf].mask());
    // Root has a single child block; it is not collapsed (one group only).
    TV_CHECK(lod[0].collapsed() == 0);
}

TV_TEST(LodBuildGroupThresholds) {
    // Level-1 groups: exactly 3 solid of a group's 8 voxels is not a group, 4 is.
    VoxelTree tree(2);
    // Group 0 of block (0,0,0): voxels (0,0,0),(1,0,0),(0,1,0) and (1,1,0).
    tree.set(ivec3{0, 0, 0}, VoxelAttr{3, 1});
    tree.set(ivec3{1, 0, 0}, VoxelAttr{3, 1});
    tree.set(ivec3{0, 1, 0}, VoxelAttr{3, 1});
    std::vector<NodeLod> lod = buildLod(tree).nodes;
    const uint32_t leaf = childSlot(tree, 0, 0);
    TV_CHECK_EQ(lod[leaf].groups & 1u, 0u);
    tree.set(ivec3{1, 1, 0}, VoxelAttr{3, 1});
    lod = buildLod(tree).nodes;
    TV_CHECK_EQ(lod[leaf].groups & 1u, 1u);
    TV_CHECK_EQ(lod[leaf].groups, 1u);
}

TV_TEST(LodBuildLevel2Collapsed) {
    // Blocks (0,0,0), (1,0,0), (0,1,0) fully solid, block (1,1,0) only groups 0..2 solid.
    VoxelTree tree(2);
    fillBlock(tree, 0, 0, 0);
    fillBlock(tree, 1, 0, 0);
    fillBlock(tree, 0, 1, 0);
    // Groups of block (1,1,0): group g covers local lx>>1 etc. Fill groups 0,1,2 only.
    for (int32_t g = 0; g < 3; ++g) {
        const int32_t gx = g & 1, gy = (g >> 1) & 1, gz = g >> 2;
        for (int32_t z = 0; z < 2; ++z)
            for (int32_t y = 0; y < 2; ++y)
                for (int32_t x = 0; x < 2; ++x)
                    tree.set(ivec3{4 + 2 * gx + x, 4 + 2 * gy + y, 2 * gz + z}, VoxelAttr{7, 0});
    }
    std::vector<NodeLod> lod = buildLod(tree).nodes;
    const uint32_t blockA = childSlot(tree, 0, localIndex(0, 0, 0));
    const uint32_t blockD = childSlot(tree, 0, localIndex(1, 1, 0));
    TV_CHECK_EQ(lod[blockA].groups, 0xFFu);
    TV_CHECK_EQ(lod[blockD].groups, 0x07u);
    // Root collapsed: children with >= 4 solid groups (A, B, C), not D (3 groups).
    TV_CHECK_EQ(lod[0].collapsed(), uint64_t(1) | (uint64_t(1) << 1) | (uint64_t(1) << 4));
    // Root groups: all three collapsed children are in group 0 (coords 0..1 share group 0):
    // 3 < 4 so the root group is empty.
    TV_CHECK_EQ(lod[0].groups, 0u);

    // A fourth collapsed child in the same root group makes the root group solid.
    fillBlock(tree, 1, 1, 0); // block D fully solid (its groups become 0xFF)
    lod = buildLod(tree).nodes;
    TV_CHECK_EQ(lod[blockD].groups, 0xFFu);
    TV_CHECK_EQ(lod[0].collapsed(), uint64_t(1) | (uint64_t(1) << 1) | (uint64_t(1) << 4) |
                                        (uint64_t(1) << 5));
    TV_CHECK_EQ(lod[0].groups, 1u);
}

TV_TEST(LodBuildUnusedSlotsZero) {
    // Erase most voxels so that node and attribute slots are freed, then check that every
    // node slot that is not reachable from the root has a zero entry.
    VoxelTree tree(3);
    std::mt19937 gen(99);
    std::uniform_int_distribution<int32_t> pos(0, 63);
    for (int i = 0; i < 2000; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)}, VoxelAttr{static_cast<uint16_t>(1 + i % 9), 5});
    tree.eraseBox(ivec3{0, 0, 0}, ivec3{40, 64, 64});
    TV_REQUIRE(tree.validate());
    const std::vector<NodeLod> lod = buildLod(tree).nodes;
    std::vector<bool> seen(tree.nodes().size(), false);
    markReachable(tree, 0, tree.rootLevel(), seen);
    int freeSlots = 0;
    for (size_t i = 0; i < lod.size(); ++i) {
        if (seen[i])
            continue;
        ++freeSlots;
        TV_CHECK_EQ(lod[i].collapsedLo, 0u);
        TV_CHECK_EQ(lod[i].collapsedHi, 0u);
        TV_CHECK_EQ(lod[i].groups, 0u);
        TV_CHECK_EQ(lod[i].recordBase, 0u);
    }
    TV_CHECK(freeSlots > 0);
}

TV_TEST(LodRecordLayout) {
    // Every record belongs to exactly one live node: its own cell, then one per set group bit.
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(12);
    std::uniform_int_distribution<int32_t> pos(0, 63);
    for (int i = 0; i < 3000; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)}, VoxelAttr{static_cast<uint16_t>(1 + i % 5), 0});
    tree.fillBox(ivec3{8, 8, 8}, ivec3{40, 40, 40}, VoxelAttr{7, 0});
    const LodData lod = buildLod(tree);
    TV_REQUIRE(lod.nodes.size() == tree.nodes().size());
    std::vector<int> owners(lod.records.size(), 0);
    std::vector<bool> seen(tree.nodes().size(), false);
    markReachable(tree, 0, tree.rootLevel(), seen);
    for (size_t node = 0; node < lod.nodes.size(); ++node) {
        if (!seen[node])
            continue;
        const NodeLod& n = lod.nodes[node];
        TV_REQUIRE(n.recordBase < lod.records.size());
        ++owners[n.recordBase];
        for (uint32_t g = 0; g < 8; ++g) {
            if (((n.groups >> g) & 1u) == 0)
                continue;
            const uint32_t r = lodGroupRecord(n, g);
            TV_REQUIRE(r < lod.records.size());
            ++owners[r];
        }
    }
    for (const int count : owners)
        TV_CHECK_EQ(count, 1);
}

TV_TEST(LodRecordsNeverEmpty) {
    VoxelTree tree(2); // 16^3, no voxels
    const LodData lod = buildLod(tree);
    TV_CHECK(!lod.records.empty());
    TV_CHECK_EQ(lod.records[0].albedo, 0u);
    TV_CHECK_EQ(lod.records[0].normalMaterial, 0u);
}

TV_TEST(LodQueryDisabledMatchesTree) {
    VoxelTree tree(2); // 16^3
    std::mt19937 gen(5);
    std::uniform_int_distribution<int32_t> pos(0, 15);
    for (int i = 0; i < 400; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)}, VoxelAttr{static_cast<uint16_t>(1 + i % 5), 9});
    fillBlock(tree, 2, 2, 2);
    const LodData data = buildLod(tree);
    const LodView disabled{data.nodes, vec3{0.0f, 0.0f, 0.0f}, 0.0f, 0, data.records};
    for (int32_t z = 0; z < 16; ++z)
        for (int32_t y = 0; y < 16; ++y)
            for (int32_t x = 0; x < 16; ++x) {
                const ivec3 v{x, y, z};
                const std::optional<VoxelAttr> stored = tree.get(v);
                for (const LodView* view : {static_cast<const LodView*>(nullptr), &disabled}) {
                    const LodCell c = lodQuery(tree, view, v);
                    TV_CHECK(c.solid == stored.has_value());
                    if (stored) {
                        TV_CHECK(c.cellMin == v);
                        TV_CHECK_EQ(c.level, 0u);
                        TV_CHECK(c.attr == *stored);
                    } else {
                        // The coarsest empty cell containing v: v lies inside it, and it is
                        // empty as a whole.
                        const int32_t size = tv::voxel::levelSize(c.level);
                        TV_CHECK(v.x >= c.cellMin.x && v.x < c.cellMin.x + size);
                        TV_CHECK(v.y >= c.cellMin.y && v.y < c.cellMin.y + size);
                        TV_CHECK(v.z >= c.cellMin.z && v.z < c.cellMin.z + size);
                        bool allEmpty = true;
                        for (int32_t dz = 0; dz < size; ++dz)
                            for (int32_t dy = 0; dy < size; ++dy)
                                for (int32_t dx = 0; dx < size; ++dx)
                                    allEmpty = allEmpty && !tree.get(ivec3{c.cellMin.x + dx, c.cellMin.y + dy, c.cellMin.z + dz});
                        TV_CHECK(allEmpty);
                    }
                }
            }
}

TV_TEST(LodQueryFarCameraGroupsAreLeaves) {
    VoxelTree tree(2); // 16^3
    std::mt19937 gen(8);
    std::uniform_int_distribution<int32_t> pos(0, 15);
    for (int i = 0; i < 300; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)}, VoxelAttr{static_cast<uint16_t>(1 + i % 4), 3});
    fillBlock(tree, 0, 0, 0);
    fillBlock(tree, 1, 0, 0);
    fillBlock(tree, 1, 0, 1);
    fillBlock(tree, 1, 1, 1);
    const LodData data = buildLod(tree);
    // Far away and a large scale: at the root every group (size 8) is a leaf, so each voxel
    // answers with its group: level 2 * 2 - 1 = 3, min corner v & ~7.
    const LodView view{data.nodes, vec3{-1.0e5f, -1.0e5f, -1.0e5f}, 1.0f, 0, data.records};
    const uint32_t rootGroups = data.nodes[0].groups;
    TV_CHECK(rootGroups != 0); // the far root groups are not all empty in this scene
    for (int32_t z = 0; z < 16; ++z)
        for (int32_t y = 0; y < 16; ++y)
            for (int32_t x = 0; x < 16; ++x) {
                const ivec3 v{x, y, z};
                const LodCell c = lodQuery(tree, &view, v);
                TV_CHECK_EQ(c.level, 3u);
                TV_CHECK(c.cellMin == (ivec3{x & ~7, y & ~7, z & ~7}));
                const uint32_t rootG = childGroup(localIndex((x >> 2) & 3, (y >> 2) & 3, (z >> 2) & 3));
                TV_CHECK(c.solid == (((rootGroups >> rootG) & 1u) != 0));
            }
}

TV_TEST(LodExposureCubeInTree) {
    VoxelTree tree(2); // 16^3
    tree.fillBox(ivec3{4, 4, 4}, ivec3{12, 12, 12}, VoxelAttr{7, 0}); // 8^3 cube, blocks 1..2
    const std::vector<NodeLod> lod = buildLod(tree).nodes;
    const uint32_t inner = childSlot(tree, 0, localIndex(1, 1, 1));
    auto exposedAt = [&](int32_t x, int32_t y, int32_t z) {
        return ((lod[inner].exposed() >> localIndex(x, y, z)) & 1u) != 0;
    };
    // All six neighbours solid: not exposed (global (5,5,5), (6,6,6), (7,5,5) with +x in block 2).
    TV_CHECK(!exposedAt(1, 1, 1));
    TV_CHECK(!exposedAt(2, 2, 2));
    TV_CHECK(!exposedAt(3, 1, 1));
    // The -x neighbour (3,5,5) lies in the empty block (0,1,1): exposed across the node boundary.
    TV_CHECK(exposedAt(0, 1, 1));
    // The -z neighbour (5,5,3) lies in the empty block (1,1,0).
    TV_CHECK(exposedAt(1, 1, 0));
    checkExposureAll(tree, lod);
}

TV_TEST(LodExposureTreeBoundary) {
    VoxelTree tree(2); // 16^3, fully solid
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{7, 0});
    const std::vector<NodeLod> lod = buildLod(tree).nodes;
    // The outside of the tree is empty: voxels on the tree faces are exposed, the rest is not.
    const uint32_t corner = childSlot(tree, 0, localIndex(0, 0, 0));
    const uint32_t inner = childSlot(tree, 0, localIndex(1, 1, 1));
    uint64_t cornerExpected = 0;
    for (uint32_t j = 0; j < 64; ++j) {
        const ivec3 c = childCoord(j);
        if (c.x == 0 || c.y == 0 || c.z == 0)
            cornerExpected |= uint64_t(1) << j;
    }
    TV_CHECK(lod[corner].exposed() == cornerExpected);
    TV_CHECK(lod[inner].exposed() == 0);
    checkExposureAll(tree, lod);
}

TV_TEST(LodExposureMatchesBruteForce) {
    VoxelTree tree(2); // 16^3
    std::mt19937 gen(21);
    std::uniform_int_distribution<int32_t> pos(0, 15);
    for (int i = 0; i < 1500; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)},
                 VoxelAttr{static_cast<uint16_t>(1 + i % 7), 4});
    tree.fillBox(ivec3{4, 4, 4}, ivec3{12, 12, 12}, VoxelAttr{7, 0});
    const std::vector<NodeLod> lod = buildLod(tree).nodes;
    checkExposureAll(tree, lod);
}

TV_TEST(LodDominantPrefersSurface) {
    VoxelTree tree(2); // 16^3
    // Solid below y = 8 (material 1); the top layer of block (1,1,1), y = 7, has material 2.
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 8, 16}, VoxelAttr{1, 0});
    tree.fillBox(ivec3{4, 7, 4}, ivec3{8, 8, 8}, VoxelAttr{2, 0});
    const LodData data = buildLod(tree);
    const std::vector<NodeLod>& lod = data.nodes;
    const uint32_t node = childSlot(tree, 0, localIndex(1, 1, 1));
    // Sides and bottom are surrounded by solid; only the top layer (local y = 3) is exposed.
    TV_CHECK(lod[node].exposed() == 0xF000F000F000F000ull);
    TV_CHECK_EQ(lod[node].groups, 0xFFu);
    checkExposureAll(tree, lod);

    // The block's cell takes material 2: its top layer carries all the weight (W > 0), and
    // group gy = 1 (the top layer) takes it. Group gy = 0 has W = 0, so it takes the unweighted
    // dominant material 1.
    const LodRecord& cell = data.records[lod[node].recordBase];
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(cell).material, 2);
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(data.records[lodGroupRecord(lod[node], 0)]).material, 1);
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(data.records[lodGroupRecord(lod[node], 2)]).material, 2);

    // Far camera, scale chosen so that 2-voxel groups are leaves and 4- and 8-cells are not.
    // Each group of the node answers with its surface voxel: material 2 for gy = 1, else 1.
    const LodView view{lod, vec3{-1000.0f, 5.5f, 5.5f}, 0.003f, 0, data.records};
    for (int32_t z = 4; z < 8; ++z)
        for (int32_t y = 4; y < 8; ++y)
            for (int32_t x = 4; x < 8; ++x) {
                const LodCell c = lodQuery(tree, &view, ivec3{x, y, z});
                TV_CHECK(c.solid);
                TV_CHECK_EQ(c.level, 1u);
                const uint16_t material = (y - 4) >= 2 ? 2 : 1;
                TV_CHECK(c.attr == (VoxelAttr{material, 0}));
            }
}

TV_TEST(LodGroupRecordMatchesQuery) {
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(31);
    std::uniform_int_distribution<int32_t> pos(0, 63);
    for (int i = 0; i < 400; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)},
                 VoxelAttr{static_cast<uint16_t>(1 + i % 6), static_cast<uint16_t>(i)});
    tree.fillBox(ivec3{8, 8, 8}, ivec3{40, 40, 40}, VoxelAttr{7, 0});
    tree.fillBox(ivec3{48, 0, 16}, ivec3{64, 24, 64}, VoxelAttr{8, 0});
    const LodData data = buildLod(tree);
    // A far camera (every group a leaf) and a near one (a mix of leaf sizes).
    const LodView views[2] = {LodView{data.nodes, vec3{-1.0e5f, -1.0e5f, -1.0e5f}, 1.0f, 0, data.records},
                              LodView{data.nodes, vec3{20.0f, 20.0f, -30.0f}, 0.05f, 0, data.records}};
    for (const LodView& view : views) {
        int checked = 0;
        for (int32_t z = 0; z < 64; ++z)
            for (int32_t y = 0; y < 64; ++y)
                for (int32_t x = 0; x < 64; ++x) {
                    const LodCell c = lodQuery(tree, &view, ivec3{x, y, z});
                    if (!c.solid || (c.level & 1u) == 0)
                        continue;
                    // A solid group cell has level e = 2L - 1: its node is at level L, and its
                    // group is the group of the voxel's child at that level.
                    const uint32_t L = (c.level + 1) / 2;
                    uint32_t node = 0;
                    for (uint32_t level = tree.rootLevel(); level > L; --level) {
                        const int sh = 2 * (static_cast<int>(level) - 1);
                        const uint32_t i = childIndex(
                            ivec3{(x >> sh) & 3, (y >> sh) & 3, (z >> sh) & 3});
                        TV_REQUIRE(((tree.nodes()[node].mask() >> i) & 1u) != 0);
                        node = childSlot(tree, node, i);
                    }
                    const int shL = 2 * (static_cast<int>(L) - 1);
                    const uint32_t i = childIndex(
                        ivec3{(x >> shL) & 3, (y >> shL) & 3, (z >> shL) & 3});
                    const uint32_t g = childGroup(i);
                    TV_CHECK_EQ(c.record, lodGroupRecord(data.nodes[node], g));
                    TV_CHECK(c.attr == lodRecordAttr(data.records[c.record]));
                    ++checked;
                }
        TV_CHECK(checked > 0);
    }
}

TV_TEST(LodAlbedoRoundTrip) {
    // Quantisation step 1/1023: the decode is within half a step of the input.
    const float tol = 1.0f / 2046.0f + 1e-6f;
    for (int i = 0; i <= 100; ++i) {
        const float c = static_cast<float>(i) / 100.0f;
        const vec3 back = unpackLodAlbedo(packLodAlbedo(vec3{c, 1.0f - c, c}));
        TV_CHECK(std::fabs(back.x - c) <= tol);
        TV_CHECK(std::fabs(back.y - (1.0f - c)) <= tol);
        TV_CHECK(std::fabs(back.z - c) <= tol);
    }
    const vec3 zero = unpackLodAlbedo(packLodAlbedo(vec3{0.0f, 0.0f, 0.0f}));
    TV_CHECK(zero == vec3{});
    const vec3 one = unpackLodAlbedo(packLodAlbedo(vec3{1.0f, 1.0f, 1.0f}));
    TV_CHECK(std::fabs(one.x - 1.0f) <= tol && std::fabs(one.y - 1.0f) <= tol);
    // Out-of-range input clamps to [0, 1].
    TV_CHECK(packLodAlbedo(vec3{2.0f, -1.0f, 0.0f}) == 1023u);
    // Half: 0.5 * 1023 = 511.5 rounds up to 512; the decode is within 1/2046 of 0.5.
    const vec3 half = unpackLodAlbedo(packLodAlbedo(vec3{0.5f, 0.5f, 0.5f}));
    TV_CHECK(std::fabs(half.x - 0.5f) <= tol);
}

TV_TEST(LodRgb9e5RoundTrip) {
    // Zero and one are exact.
    TV_CHECK_EQ(packRgb9e5(vec3{}), 0u);
    TV_CHECK((unpackRgb9e5(0) == vec3{}));
    TV_CHECK((unpackRgb9e5(packRgb9e5(vec3{1.0f, 1.0f, 1.0f})) == vec3{1.0f, 1.0f, 1.0f}));
    // (12, 0.5, 0) is exactly representable: 384 * 2^-5 and 16 * 2^-5.
    TV_CHECK((unpackRgb9e5(packRgb9e5(vec3{12.0f, 0.5f, 0.0f})) == vec3{12.0f, 0.5f, 0.0f}));
    // The top of the range is exact: 511 * 2^7 = 65408.
    TV_CHECK(unpackRgb9e5(packRgb9e5(vec3{65408.0f, 0.0f, 0.0f})).x == 65408.0f);
    // Out-of-range input clamps.
    TV_CHECK(unpackRgb9e5(packRgb9e5(vec3{1.0e6f, 0.0f, 0.0f})).x == 65408.0f);

    // Random values: each channel within half an ulp of the largest channel's scale (2^-9).
    std::mt19937 gen(77);
    std::uniform_real_distribution<float> u(0.0f, 100.0f);
    for (int i = 0; i < 500; ++i) {
        const vec3 c{u(gen), u(gen) * 0.01f, u(gen) * 0.5f};
        const vec3 back = unpackRgb9e5(packRgb9e5(c));
        const float maxc = std::max({c.x, c.y, c.z});
        const float tol = maxc * (1.0f / 512.0f) + 1e-6f;
        for (int k = 0; k < 3; ++k)
            TV_CHECK(std::fabs(back[k] - c[k]) <= tol);
    }

    // A handcrafted word: e = 16 (scale 2^-8), mantissas (256, 384, 0) decode to (1, 1.5, 0).
    const uint32_t word = 256u | (384u << 9) | (16u << 27);
    TV_CHECK((unpackRgb9e5(word) == vec3{1.0f, 1.5f, 0.0f}));
}

TV_TEST(LodRgb9e5EdgeCases) {
    // 1.9999999 rounds its mantissa up to 512 at e = 16, so the exponent is bumped: the
    // result is 256 * 2^-7 = 2 exactly.
    TV_CHECK(unpackRgb9e5(packRgb9e5(vec3{1.9999999f, 0.0f, 0.0f})).x == 2.0f);
    TV_CHECK_EQ(packRgb9e5(vec3{1.9999999f, 0.0f, 0.0f}) & 511u, 256u);

    // Below 2^-25 every channel rounds to mantissa 0 (the smallest scale is 2^-24 at e = 0).
    const uint32_t tiny = packRgb9e5(vec3{1.0e-9f, 1.0e-9f, 1.0e-9f});
    TV_CHECK_EQ(tiny & 0x7FFFFFFu, 0u); // all three 9-bit mantissas
    TV_CHECK(unpackRgb9e5(tiny) == vec3{});

    // NaN and negative channels encode as 0 (clamped), without disturbing the other channels.
    const float nan = std::numeric_limits<float>::quiet_NaN();
    TV_CHECK_EQ(packRgb9e5(vec3{nan, nan, nan}), 0u);
    TV_CHECK((unpackRgb9e5(packRgb9e5(vec3{-1.0f, -5.0f, -1.0e9f})) == vec3{}));
    TV_CHECK((unpackRgb9e5(packRgb9e5(vec3{-3.0f, 0.5f, nan})) == vec3{0.0f, 0.5f, 0.0f}));

    // At and above the top of the range every channel clamps to exactly 65408.
    for (const float big : {65408.0f, 65409.0f, 70000.0f, 1.0e30f,
                            std::numeric_limits<float>::infinity()}) {
        TV_CHECK(unpackRgb9e5(packRgb9e5(vec3{big, 0.0f, 0.0f})).x == 65408.0f);
        TV_CHECK((unpackRgb9e5(packRgb9e5(vec3{0.0f, big, big})) == vec3{0.0f, 65408.0f, 65408.0f}));
    }
}

TV_TEST(LodRecordAttrUnpacks) {
    const uint16_t enc = encodeNormal(vec3{0.0f, 0.0f, 1.0f});
    const LodRecord r{0, 0, uint32_t(enc) | (uint32_t(7) << 16), 0};
    TV_CHECK(lodRecordAttr(r) == (VoxelAttr{7, enc}));
}

TV_TEST(LodBlendMatchesBruteForceRandom) {
    VoxelTree tree(2); // 16^3
    std::mt19937 gen(0xB1E0);
    fillRandomScene(tree, gen);
    const std::vector<LodMaterial> mats = randomMaterials(gen, 7);
    const LodData data = buildLod(tree, mats);
    TV_REQUIRE(tree.validate());
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

TV_TEST(LodBlendMatchesBruteForceTerrain) {
    VoxelTree tree(2); // 16^3
    fillTerrain(tree);
    const std::vector<LodMaterial> mats = terrainMaterials();
    const LodData data = buildLod(tree, mats);
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});

    // The step: the level-1 group at x 6..7, y 6..7, z 4..5 of block (1,1,1) holds dirt at
    // y = 6 and grass at y = 7. Face weights: grass (6,7,4) 1, (7,7,4) 2, (6,7,5) 1, (7,7,5) 2;
    // dirt (7,6,4) 1, (7,6,5) 1 (the step's +x side), (6,6,4) and (6,6,5) 0. W = 8, so the blend
    // is 0.75 grass + 0.25 dirt, not the plain half and half.
    const uint32_t block = childSlot(tree, 0, localIndex(1, 1, 1));
    TV_REQUIRE(((data.nodes[block].groups >> 3) & 1u) != 0);
    const LodRecord& group = data.records[lodGroupRecord(data.nodes[block], 3)];
    const vec3 alb = unpackLodAlbedo(group.albedo);
    TV_CHECK(std::fabs(alb.x - 0.2625f) <= 1e-3f);
    TV_CHECK(std::fabs(alb.y - 0.525f) <= 1e-3f);
    TV_CHECK(std::fabs(alb.z - 0.1125f) <= 1e-3f);
    // Dominant voxel: the first of the two weight-2 grass voxels, (7,7,4), material 1 (grass).
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(group).material, 1);
    // The normal of the group is up (only grass carries one).
    const vec3 n = decodeNormal(static_cast<uint16_t>(group.normalMaterial & 0xFFFFu));
    TV_CHECK(dot(n, vec3{0.0f, 1.0f, 0.0f}) > 0.99f);
}

TV_TEST(LodBuriedCellUsesUnweightedAverage) {
    // A solid 16^3 box of material 1 with one voxel of material 2 inside block (1,1,1). Every
    // voxel of that block (and of its group 0) is buried, so W = 0 and the blend is unweighted.
    VoxelTree tree(2);
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{1, 0});
    tree.set(ivec3{4, 4, 4}, VoxelAttr{2, 0});
    const std::vector<LodMaterial> mats = {LodMaterial{}, LodMaterial{vec3{0.2f, 0.4f, 0.6f}, vec3{}},
                                           LodMaterial{vec3{1.0f, 0.0f, 0.5f}, vec3{}}};
    const LodData data = buildLod(tree, mats);
    const uint32_t block = childSlot(tree, 0, localIndex(1, 1, 1));
    // Block: 63 voxels of material 1 and one of material 2, plain average.
    const vec3 cell = unpackLodAlbedo(data.records[data.nodes[block].recordBase].albedo);
    TV_CHECK(std::fabs(cell.x - (63.0f * 0.2f + 1.0f) / 64.0f) <= 1e-3f);
    TV_CHECK(std::fabs(cell.y - (63.0f * 0.4f) / 64.0f) <= 1e-3f);
    TV_CHECK(std::fabs(cell.z - (63.0f * 0.6f + 0.5f) / 64.0f) <= 1e-3f);
    // Group 0 holds 7 of material 1 and the material-2 voxel: plain average over 8.
    const vec3 group = unpackLodAlbedo(data.records[lodGroupRecord(data.nodes[block], 0)].albedo);
    TV_CHECK(std::fabs(group.x - (7.0f * 0.2f + 1.0f) / 8.0f) <= 1e-3f);
    TV_CHECK(std::fabs(group.y - (7.0f * 0.4f) / 8.0f) <= 1e-3f);
    // Unweighted ties go to the lowest index: the material-2 voxel (local index 0) wins.
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(data.records[lodGroupRecord(data.nodes[block], 0)]).material, 2);
    TV_CHECK_EQ(tv::voxel::lodRecordAttr(data.records[data.nodes[block].recordBase]).material, 2);
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

TV_TEST(LodBlendNormalCancelsToZero) {
    // Two isolated voxels with opposite stored normals. Both have all six face neighbours empty,
    // so their face weights are equal (6) and the weighted normal sum is exactly zero.
    VoxelTree tree(2); // 16^3
    const uint16_t plusX = encodeNormal(vec3{1.0f, 0.0f, 0.0f});
    const uint16_t minusX = encodeNormal(vec3{-1.0f, 0.0f, 0.0f});
    tree.set(ivec3{2, 2, 2}, VoxelAttr{1, plusX});
    tree.set(ivec3{9, 9, 9}, VoxelAttr{1, minusX});
    const std::vector<LodMaterial> mats = {LodMaterial{}, LodMaterial{vec3{0.5f, 0.5f, 0.5f}, vec3{}}};
    const LodData data = buildLod(tree, mats);
    // The root cell covers both voxels: its normal is 0, not an arbitrary direction.
    const LodRecord& root = data.records[data.nodes[0].recordBase];
    TV_CHECK_EQ(root.normalMaterial & 0xFFFFu, 0u);
    // Sanity: a cell holding just one of the voxels keeps its normal, so the zero above comes
    // from the cancellation and not from the normals being dropped.
    const uint32_t block = childSlot(tree, 0, localIndex(0, 0, 0)); // holds (2,2,2)
    // (A single voxel is no solid group, so the block's own cell record is the one to read.)
    const LodRecord& single = data.records[data.nodes[block].recordBase];
    TV_CHECK(dot(decodeNormal(static_cast<uint16_t>(single.normalMaterial & 0xFFFFu)),
                 vec3{1.0f, 0.0f, 0.0f}) > 0.99f);
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

TV_TEST(LodBlendNormalAbsentIsZero) {
    // Solid voxels with no stored normal anywhere: every record's normal is 0.
    VoxelTree tree(2); // 16^3
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{1, 0});
    tree.set(ivec3{5, 5, 5}, VoxelAttr{2, 0});
    tree.eraseBox(ivec3{10, 0, 0}, ivec3{11, 16, 16});
    const std::vector<LodMaterial> mats = {LodMaterial{}, LodMaterial{vec3{0.5f, 0.5f, 0.5f}, vec3{}},
                                           LodMaterial{vec3{0.2f, 0.2f, 0.2f}, vec3{}}};
    const LodData data = buildLod(tree, mats);
    for (const LodRecord& r : data.records)
        TV_CHECK_EQ(r.normalMaterial & 0xFFFFu, 0u);
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

TV_TEST(LodBlendMatchesBruteForceRandom64) {
    // 64^3 (root level 3): group and node records at level >= 3 are content-checked too.
    VoxelTree tree(3);
    std::mt19937 gen(0x64B1);
    fillRandomScene(tree, gen, 64, 3000);
    const std::vector<LodMaterial> mats = randomMaterials(gen, 7);
    const LodData data = buildLod(tree, mats);
    TV_REQUIRE(tree.validate());
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

TV_TEST(LodBlendMatchesBruteForceTerrain64) {
    VoxelTree tree(3); // 64^3 (root level 3)
    fillTerrain(tree, 64);
    const std::vector<LodMaterial> mats = terrainMaterials();
    const LodData data = buildLod(tree, mats);
    checkAllRecords(tree, data, mats, 0, tree.rootLevel(), ivec3{0, 0, 0});
}

namespace {

bool sameRecord(const LodRecord& a, const LodRecord& b) {
    return a.albedo == b.albedo && a.emission == b.emission &&
           a.normalMaterial == b.normalMaterial && a.reserved == b.reserved;
}

bool same3(const double* a, const double* b) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
}

bool sameSums(const LodSums& a, const LodSums& b) {
    return a.weight == b.weight && a.count == b.count && same3(a.albedoW, b.albedoW) &&
           same3(a.emissionW, b.emissionW) && same3(a.normalW, b.normalW) &&
           same3(a.albedo, b.albedo) && same3(a.emission, b.emission) &&
           same3(a.normal, b.normal) && a.material == b.material;
}

// Checks the subtree at (node, level) of `tree`: the lod entries of `got` (a LodBuilder run
// into its own records) against `ref` (buildLod). Records are compared by content, since the
// builder's record indices start at 0. Adds the number of records the subtree owns to count.
void checkSubtreeLod(const VoxelTree& tree, const LodData& ref, std::span<const NodeLod> got,
                     std::span<const LodRecord> gotRecords, uint32_t node, uint32_t level,
                     size_t& count) {
    const NodeLod& a = ref.nodes[node];
    const NodeLod& b = got[node];
    TV_CHECK_EQ(a.collapsed(), b.collapsed());
    TV_CHECK_EQ(a.exposed(), b.exposed());
    TV_CHECK_EQ(a.groups, b.groups);
    TV_REQUIRE(b.recordBase < gotRecords.size());
    TV_CHECK(sameRecord(ref.records[a.recordBase], gotRecords[b.recordBase]));
    count += 1 + static_cast<size_t>(std::popcount(b.groups));
    for (uint32_t g = 0; g < 8; ++g) {
        if (((a.groups >> g) & 1u) != 0)
            TV_CHECK(sameRecord(ref.records[lodGroupRecord(a, g)],
                                gotRecords[lodGroupRecord(b, g)]));
    }
    if (level <= 1)
        return;
    const uint64_t mask = tree.nodes()[node].mask();
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) != 0)
            checkSubtreeLod(tree, ref, got, gotRecords, childSlot(tree, node, i), level - 1,
                            count);
    }
}

// Builds the whole tree through the incremental API, children first: subtree() on level-1
// nodes, node() above them. Returns the sums of the node.
LodSums buildUp(const LodBuilder& builder, TreeView view, uint32_t node, uint32_t level,
                ivec3 origin, std::span<NodeLod> lod, std::vector<LodRecord>& records) {
    if (level == 1)
        return builder.subtree(view, node, 1, origin, lod, records);
    const Node& n = view.nodes[node];
    const uint64_t mask = n.mask();
    const int32_t sc = levelSize(level - 1);
    std::vector<LodSums> kids;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) == 0)
            continue;
        const uint32_t slot = n.childBase + rankBelow(mask, i);
        kids.push_back(buildUp(builder, view, slot, level - 1, origin + childCoord(i) * sc, lod,
                               records));
    }
    return builder.node(view, node, level, kids, lod, records);
}

// subtree() on each level-2 subtree of `tree` (rootLevel 3) and on the whole tree.
void checkSubtreesMatchFullBuild(const VoxelTree& tree, std::span<const LodMaterial> mats) {
    const LodData ref = buildLod(tree, mats);
    const TreeView view(tree);
    const LodBuilder builder(mats);
    {
        std::vector<NodeLod> lod(tree.nodes().size());
        std::vector<LodRecord> records;
        builder.subtree(view, 0, tree.rootLevel(), ivec3{0, 0, 0}, lod, records);
        size_t count = 0;
        checkSubtreeLod(tree, ref, lod, records, 0, tree.rootLevel(), count);
        TV_CHECK_EQ(records.size(), count);
    }
    const Node& root = tree.nodes()[0];
    for (uint32_t i = 0; i < 64; ++i) {
        if (((root.mask() >> i) & 1u) == 0)
            continue;
        const uint32_t slot = childSlot(tree, 0, i);
        std::vector<NodeLod> lod(tree.nodes().size());
        std::vector<LodRecord> records;
        builder.subtree(view, slot, 2, childCoord(i) * levelSize(2), lod, records);
        size_t count = 0;
        checkSubtreeLod(tree, ref, lod, records, slot, 2, count);
        TV_CHECK_EQ(records.size(), count);
    }
}

// node() on every node at level >= 2, children first, from subtree() sums of level-1 nodes;
// the whole build and each level-2 node's sums are compared with the full build and subtree().
void checkNodeMatchesFullBuild(const VoxelTree& tree, std::span<const LodMaterial> mats) {
    const LodData ref = buildLod(tree, mats);
    const TreeView view(tree);
    const LodBuilder builder(mats);
    std::vector<NodeLod> lod(tree.nodes().size());
    std::vector<LodRecord> records;
    buildUp(builder, view, 0, tree.rootLevel(), ivec3{0, 0, 0}, lod, records);
    size_t count = 0;
    checkSubtreeLod(tree, ref, lod, records, 0, tree.rootLevel(), count);
    TV_CHECK_EQ(records.size(), count);

    const Node& root = tree.nodes()[0];
    for (uint32_t i = 0; i < 64; ++i) {
        if (((root.mask() >> i) & 1u) == 0)
            continue;
        const uint32_t slot = childSlot(tree, 0, i);
        const ivec3 origin = childCoord(i) * levelSize(2);
        std::vector<NodeLod> lod2(tree.nodes().size());
        std::vector<LodRecord> records2;
        const LodSums viaSubtree = builder.subtree(view, slot, 2, origin, lod2, records2);
        std::vector<NodeLod> lod3(tree.nodes().size());
        std::vector<LodRecord> records3;
        const LodSums viaNode = buildUp(builder, view, slot, 2, origin, lod3, records3);
        TV_CHECK(sameSums(viaSubtree, viaNode));
    }
}

} // namespace

TV_TEST(TreeViewMatchesTreeGet) {
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(0x7E17);
    fillRandomScene(tree, gen, 64, 3000);
    const TreeView view(tree);
    TV_CHECK_EQ(view.rootLevel, tree.rootLevel());
    TV_CHECK_EQ(view.extent(), tree.extent());
    std::uniform_int_distribution<int32_t> pos(-8, 71); // includes points outside the tree
    int solid = 0;
    for (int k = 0; k < 20000; ++k) {
        const ivec3 p{pos(gen), pos(gen), pos(gen)};
        const auto want = tree.get(p);
        TV_CHECK(view.get(p) == want);
        TV_CHECK(view.contains(p) == tree.contains(p));
        TV_CHECK(view.isSolid(p) == tree.isSolid(p));
        if (want)
            ++solid;
    }
    TV_CHECK(solid > 100);

    // nodeAt(p, level): present iff the level-`level` cell of p holds a solid voxel (checked by
    // brute force for levels 1 and 2), and the node is then a live node of that cell.
    for (int k = 0; k < 1500; ++k) {
        const ivec3 p{pos(gen), pos(gen), pos(gen)};
        for (uint32_t level = 1; level <= 2; ++level) {
            const int32_t s = levelSize(level);
            const ivec3 lo{p.x & ~(s - 1), p.y & ~(s - 1), p.z & ~(s - 1)};
            bool any = false;
            for (int32_t z = lo.z; z < lo.z + s && !any; ++z)
                for (int32_t y = lo.y; y < lo.y + s && !any; ++y)
                    for (int32_t x = lo.x; x < lo.x + s && !any; ++x)
                        any = tree.isSolid(ivec3{x, y, z});
            const auto idx = view.nodeAt(p, level);
            TV_CHECK(idx.has_value() == any);
            if (idx)
                TV_CHECK(*idx < tree.nodes().size() && tree.nodes()[*idx].mask() != 0);
        }
        TV_CHECK(view.nodeAt(p, tree.rootLevel()).has_value() ==
                (tree.contains(p) && tree.stats().voxelCount > 0));
    }
    TV_CHECK(!view.nodeAt(ivec3{-1, 0, 0}, 1).has_value());
    TV_CHECK(!view.nodeAt(ivec3{0, 0, 0}, 0).has_value());

    const VoxelTree empty(3);
    const TreeView emptyView(empty);
    TV_CHECK(!emptyView.get(ivec3{5, 5, 5}).has_value());
    TV_CHECK(!emptyView.nodeAt(ivec3{5, 5, 5}, 3).has_value());
}

TV_TEST(LodBuilderSubtreesMatchFullBuild) {
    VoxelTree random(3); // 64^3
    std::mt19937 gen(0x5B7E);
    fillRandomScene(random, gen, 64, 3000);
    checkSubtreesMatchFullBuild(random, randomMaterials(gen, 7));

    VoxelTree terrain(3);
    fillTerrain(terrain, 64);
    checkSubtreesMatchFullBuild(terrain, terrainMaterials());
}

TV_TEST(LodBuilderNodeMatchesFullBuild) {
    VoxelTree random(3); // 64^3
    std::mt19937 gen(0x40DE);
    fillRandomScene(random, gen, 64, 3000);
    checkNodeMatchesFullBuild(random, randomMaterials(gen, 7));

    VoxelTree terrain(3);
    fillTerrain(terrain, 64);
    checkNodeMatchesFullBuild(terrain, terrainMaterials());
}

namespace {

// A 1024^3 world (rootLevel 5): a terrain slab of x, z in [0, 512) and y < 64 whose surface
// crosses the chunk borders at x = 256 and z = 256, a sphere across the corner at (512, 256,
// 512), a box across x = 256, and sparse random voxels over the whole world.
void fillWorldScene(VoxelTree& world, std::mt19937& gen) {
    const uint16_t up = encodeNormal(vec3{0.0f, 1.0f, 0.0f});
    const auto height = [](int32_t x, int32_t z) {
        return 24 + static_cast<int32_t>((x / 7 + z / 5 + (x * z) / 97) % 17);
    };
    world.buildRegion(ivec3{0, 0, 0}, ivec3{512, 64, 512},
                      [&](ivec3 origin, uint64_t& mask, VoxelAttr* attrs) {
                          mask = 0;
                          int k = 0;
                          for (uint32_t i = 0; i < 64; ++i) {
                              const ivec3 p = origin + childCoord(i);
                              if (p.y >= height(p.x, p.z))
                                  continue;
                              mask |= uint64_t(1) << i;
                              attrs[k++] = p.y == height(p.x, p.z) - 1 ? VoxelAttr{1, up}
                                                                       : VoxelAttr{2, 0};
                          }
                      });
    world.fillSphere(vec3{512.0f, 256.0f, 512.0f}, 40.0f,
                     VoxelAttr{4, encodeNormal(vec3{1, 0, 0})});
    world.fillBox(ivec3{200, 100, 200}, ivec3{330, 140, 300}, VoxelAttr{3, 0});
    std::uniform_int_distribution<int32_t> pos(0, 1023);
    std::uniform_int_distribution<int> mat(3, 6);
    for (int i = 0; i < 1500; ++i)
        world.set(ivec3{pos(gen), pos(gen), pos(gen)},
                  VoxelAttr{static_cast<uint16_t>(mat(gen)), 0});
}

// Materials 1..6 for fillWorldScene: grass, dirt and four random ones.
std::vector<LodMaterial> worldMaterials(std::mt19937& gen) {
    std::vector<LodMaterial> mats = randomMaterials(gen, 7);
    mats[1].albedo = vec3{0.2f, 0.6f, 0.1f};
    mats[2].albedo = vec3{0.45f, 0.3f, 0.15f};
    return mats;
}

// Copies the level-1 nodes below `node` (level `level`, cell min `origin`) of `world` into
// `chunk` at origin - chunkMin, one brick per level-1 node (only existing bricks are visited).
void copyBricks(const VoxelTree& world, uint32_t node, uint32_t level, ivec3 origin,
                ivec3 chunkMin, VoxelTree& chunk) {
    const Node& n = world.nodes()[node];
    const uint64_t mask = n.mask();
    if (level == 1) {
        chunk.writeBrick(origin - chunkMin, mask, world.attrs().data() + n.childBase);
        return;
    }
    const int32_t sc = levelSize(level - 1);
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) != 0)
            copyBricks(world, childSlot(world, node, i), level - 1, origin + childCoord(i) * sc,
                       chunkMin, chunk);
    }
}

// The 256^3 chunk at chunkMin (a multiple of 256) of `world` as a VoxelTree of its own.
std::unique_ptr<VoxelTree> copyChunk(const VoxelTree& world, ivec3 chunkMin) {
    auto chunk = std::make_unique<VoxelTree>(4);
    const std::optional<uint32_t> node = TreeView(world).nodeAt(chunkMin, 4);
    if (node)
        copyBricks(world, *node, 4, chunkMin, chunkMin, *chunk);
    return chunk;
}

// Border of the chunk at chunkMin: the level-1 masks of the world around it.
LodBorder worldBorder(const VoxelTree& world, ivec3 chunkMin) {
    return LodBorder{[&world, chunkMin](ivec3 cellMin) -> uint64_t {
        const std::optional<uint32_t> idx = TreeView(world).nodeAt(chunkMin + cellMin, 1);
        return idx ? world.nodes()[*idx].mask() : 0;
    }};
}

// Compares the chunk's subtree at (cn, level) with the world's full build at wn. Records are
// compared by content; count adds the records the chunk's subtree owns.
void checkChunkNode(const VoxelTree& world, const LodData& ref, const VoxelTree& chunk,
                    std::span<const NodeLod> got, std::span<const LodRecord> gotRecords,
                    uint32_t wn, uint32_t cn, uint32_t level, size_t& count) {
    const NodeLod& a = ref.nodes[wn];
    const NodeLod& b = got[cn];
    TV_CHECK_EQ(a.collapsed(), b.collapsed());
    TV_CHECK_EQ(a.exposed(), b.exposed());
    TV_CHECK_EQ(a.groups, b.groups);
    TV_REQUIRE(b.recordBase < gotRecords.size());
    TV_CHECK(sameRecord(ref.records[a.recordBase], gotRecords[b.recordBase]));
    count += 1 + static_cast<size_t>(std::popcount(b.groups));
    for (uint32_t g = 0; g < 8; ++g) {
        if (((a.groups >> g) & 1u) != 0)
            TV_CHECK(sameRecord(ref.records[lodGroupRecord(a, g)],
                                gotRecords[lodGroupRecord(b, g)]));
    }
    if (level <= 1)
        return;
    const uint64_t mask = world.nodes()[wn].mask();
    TV_CHECK(mask == chunk.nodes()[cn].mask());
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) != 0)
            checkChunkNode(world, ref, chunk, got, gotRecords, childSlot(world, wn, i),
                           childSlot(chunk, cn, i), level - 1, count);
    }
}

// The chunks (chunkMin multiples of 256 in the 1024^3 world) that hold any voxel.
std::vector<ivec3> nonEmptyChunks(const VoxelTree& world) {
    std::vector<ivec3> out;
    for (int32_t z = 0; z < 1024; z += 256)
        for (int32_t y = 0; y < 1024; y += 256)
            for (int32_t x = 0; x < 1024; x += 256) {
                if (TreeView(world).nodeAt(ivec3{x, y, z}, 4))
                    out.push_back(ivec3{x, y, z});
            }
    return out;
}

// A chunk's own build: subtree() of the chunk's root with the world border.
struct ChunkBuild {
    std::vector<NodeLod> lod;
    std::vector<LodRecord> records;
    LodSums sums;
};

ChunkBuild buildChunk(const LodBuilder& builder, const VoxelTree& chunk, const LodBorder* border) {
    ChunkBuild out;
    out.lod.resize(chunk.nodes().size());
    out.sums = builder.subtree(TreeView(chunk), 0, chunk.rootLevel(), ivec3{0, 0, 0}, out.lod,
                               out.records, border);
    return out;
}

bool sameChunkBuild(const ChunkBuild& a, const ChunkBuild& b) {
    if (a.lod.size() != b.lod.size() || a.records.size() != b.records.size())
        return false;
    if (!sameSums(a.sums, b.sums))
        return false;
    for (size_t i = 0; i < a.lod.size(); ++i) {
        const NodeLod& x = a.lod[i];
        const NodeLod& y = b.lod[i];
        if (x.collapsed() != y.collapsed() || x.exposed() != y.exposed() ||
            x.groups != y.groups || x.recordBase != y.recordBase)
            return false;
    }
    for (size_t i = 0; i < a.records.size(); ++i) {
        if (!sameRecord(a.records[i], b.records[i]))
            return false;
    }
    return true;
}

} // namespace

TV_TEST(LodBorderChunksMatchFullBuild) {
    std::mt19937 gen(0xB0D3);
    VoxelTree world(5); // 1024^3
    fillWorldScene(world, gen);
    const std::vector<LodMaterial> mats = worldMaterials(gen);
    const LodData ref = buildLod(world, mats);
    const LodBuilder builder(mats);

    const std::vector<ivec3> chunks = nonEmptyChunks(world);
    TV_REQUIRE(chunks.size() >= 8);
    int checkedChunks = 0;
    int borderMatters = 0;
    for (const ivec3 chunkMin : chunks) {
        const std::unique_ptr<VoxelTree> chunk = copyChunk(world, chunkMin);
        const LodBorder border = worldBorder(world, chunkMin);
        const ChunkBuild got = buildChunk(builder, *chunk, &border);

        const uint32_t wn = *TreeView(world).nodeAt(chunkMin, 4);
        size_t count = 0;
        checkChunkNode(world, ref, *chunk, got.lod, got.records, wn, 0, 4, count);
        TV_CHECK_EQ(got.records.size(), count);
        ++checkedChunks;

        // Without the border the chunk's boundary exposure differs from the world's.
        const ChunkBuild noBorder = buildChunk(builder, *chunk, nullptr);
        if (!sameChunkBuild(got, noBorder))
            ++borderMatters;
    }
    TV_CHECK_EQ(checkedChunks, static_cast<int>(chunks.size()));
    TV_CHECK(borderMatters > 0);
}

TV_TEST(LodBorderNullIsEmptyAtWorldEdge) {
    // A chunk that is a whole world (its neighbours all outside): nullptr is the same as a
    // border that returns 0, and both equal the plain full build.
    std::mt19937 gen(0xED6E);
    VoxelTree tree(4);
    fillRandomScene(tree, gen, 256, 4000);
    const std::vector<LodMaterial> mats = randomMaterials(gen, 7);
    const LodBuilder builder(mats);
    const LodBorder zero{[](ivec3) -> uint64_t { return 0; }};
    const ChunkBuild none = buildChunk(builder, tree, nullptr);
    const ChunkBuild zeroed = buildChunk(builder, tree, &zero);
    TV_CHECK(sameChunkBuild(none, zeroed));
    const LodData full = buildLod(tree, mats);
    TV_CHECK_EQ(full.nodes.size(), none.lod.size());
    size_t count = 0;
    checkChunkNode(tree, full, tree, none.lod, none.records, 0, 0, 4, count);
    TV_CHECK_EQ(none.records.size(), count);

    // Edge chunks of a 1024^3 world: with nullptr they equal a border returning 0.
    VoxelTree world(5);
    fillWorldScene(world, gen);
    const LodBuilder worldBuilder(mats);
    for (const ivec3 chunkMin : nonEmptyChunks(world)) {
        const bool onEdge = chunkMin.x == 0 || chunkMin.x == 768 || chunkMin.y == 0 ||
                            chunkMin.y == 768 || chunkMin.z == 0 || chunkMin.z == 768;
        if (!onEdge)
            continue;
        const std::unique_ptr<VoxelTree> chunk = copyChunk(world, chunkMin);
        const LodBorder zeroWorld{[](ivec3) -> uint64_t { return 0; }};
        TV_CHECK(sameChunkBuild(buildChunk(worldBuilder, *chunk, nullptr),
                                buildChunk(worldBuilder, *chunk, &zeroWorld)));
    }
}

TV_TEST(LodBuilderConcurrentChunks) {
    std::mt19937 gen(0xC0C0);
    VoxelTree world(5);
    fillWorldScene(world, gen);
    const std::vector<LodMaterial> mats = worldMaterials(gen);
    const LodBuilder builder(mats);

    // Eight chunks (the first eight non-empty ones), built serially and on four threads.
    std::vector<ivec3> chunks = nonEmptyChunks(world);
    TV_REQUIRE(chunks.size() >= 8);
    chunks.resize(8);
    std::vector<std::unique_ptr<VoxelTree>> copies;
    std::vector<LodBorder> borders;
    for (const ivec3 c : chunks) {
        copies.push_back(copyChunk(world, c));
        borders.push_back(worldBorder(world, c));
    }
    std::vector<ChunkBuild> serial;
    for (size_t k = 0; k < chunks.size(); ++k)
        serial.push_back(buildChunk(builder, *copies[k], &borders[k]));

    std::vector<ChunkBuild> parallel(chunks.size());
    std::vector<std::thread> threads;
    for (size_t t = 0; t < 4; ++t) {
        threads.emplace_back([&, t] {
            for (size_t k = t; k < chunks.size(); k += 4)
                parallel[k] = buildChunk(builder, *copies[k], &borders[k]);
        });
    }
    for (std::thread& th : threads)
        th.join();

    for (size_t k = 0; k < chunks.size(); ++k)
        TV_CHECK(sameChunkBuild(serial[k], parallel[k]));
}

// ---- Detail floor (M13c, LodView::minCell) ----------------------------------------------------

TV_TEST(LodIsLeafDetailFloor) {
    std::vector<NodeLod> lodNodes(1);
    const vec3 cams[] = {vec3{0.0f, 0.0f, 0.0f}, vec3{1.0e5f, -1.0e5f, 3.0e4f}, vec3{100.0f, 100.0f, 100.0f}};
    // scale 0: the floor alone decides, at any distance: cells of at most minCell are leaves.
    for (int32_t m : {2, 8, 32, 128})
        for (const vec3& cam : cams) {
            const LodView view{lodNodes, cam, 0.0f, m, {}};
            for (int32_t s : {1, 2, 4, 8, 16, 32, 64, 128, 256})
                TV_CHECK_EQ(lodIsLeaf(view, ivec3{0, 0, 0}, s), s <= m);
        }
    // No floor (0 or 1) and scale 0: no leaves at all.
    for (int32_t m : {0, 1}) {
        const LodView view{lodNodes, cams[0], 0.0f, m, {}};
        TV_CHECK(!lodIsLeaf(view, ivec3{0, 0, 0}, 1));
        TV_CHECK(!lodIsLeaf(view, ivec3{0, 0, 0}, 256));
    }
    // Floor 8 with distance: a size-16 cell at the origin (centre (8,8,8), dist2 192, 192 * 0.01
    // < 256) is not a leaf; a size-8 cell is one by the floor, and so is a size-4 one.
    const LodView nearCamera{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f, 8, {}};
    TV_CHECK(!lodIsLeaf(nearCamera, ivec3{0, 0, 0}, 16));
    TV_CHECK(lodIsLeaf(nearCamera, ivec3{0, 0, 0}, 8));
    TV_CHECK(lodIsLeaf(nearCamera, ivec3{0, 0, 0}, 4));
    // Above the floor the distance rule still decides: size 16 at x = 200 is a leaf (the
    // threshold test above, scale 0.1, camera at the origin), at x = 100 it is not.
    const LodView floor8{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f, 8, {}};
    TV_CHECK(lodIsLeaf(floor8, ivec3{200, 0, 0}, 16));
    TV_CHECK(!lodIsLeaf(floor8, ivec3{100, 0, 0}, 16));
    // A floor of 128 leaves every cell of at most 128 at any distance, and a 256 cell far away.
    const LodView floor128{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f, 128, {}};
    TV_CHECK(lodIsLeaf(floor128, ivec3{100, 0, 0}, 16));
    TV_CHECK(!lodIsLeaf(floor128, ivec3{0, 0, 0}, 256));
    TV_CHECK(lodIsLeaf(floor128, ivec3{0, 0, 0}, 128));
    // scale <= 0 never makes a leaf by distance, negative scales included: a size-16 cell at
    // x = 1000 would be one by the distance rule for scale -0.1 (dist2 * 0.01 >= 256), but not
    // now; the floor still applies to cells of at most 8.
    const LodView negative{lodNodes, vec3{0.0f, 0.0f, 0.0f}, -0.1f, 8, {}};
    TV_CHECK(!lodIsLeaf(negative, ivec3{1000, 0, 0}, 16));
    TV_CHECK(lodIsLeaf(negative, ivec3{1000, 0, 0}, 8));
    // No nodes: LodView::enabled() is false, so the floor does nothing.
    const LodView noNodes{std::span<const NodeLod>{}, vec3{0.0f, 0.0f, 0.0f}, 0.0f, 128, {}};
    TV_CHECK(!noNodes.enabled());
    TV_CHECK(!lodIsLeaf(noNodes, ivec3{0, 0, 0}, 1));
}

namespace {

// Brute-force reference of lodQuery (lod.hpp), by coarsening the tree densely. Level e is the
// grid of cells of size 2^e (extent >> e per axis). solid[e]: the LOD solidity of the cell: a voxel
// is solid as itself; an odd-e cell (a group) is solid when at least 4 of its 8 children (node
// cells of size 2^(e-1)) are; an even-e cell (a node) is solid when it holds a solid voxel and at
// least 4 of its 8 groups are solid. occ[e]: the cell holds a solid voxel.
struct Coarsened {
    std::vector<std::vector<uint8_t>> solid;
    std::vector<std::vector<uint8_t>> occ;
};

size_t cellIndex(ivec3 c, int32_t dim) {
    return (static_cast<size_t>(c.z) * static_cast<size_t>(dim) + static_cast<size_t>(c.y)) *
               static_cast<size_t>(dim) +
           static_cast<size_t>(c.x);
}

ivec3 shiftRight(ivec3 a, int32_t s) { return ivec3{a.x >> s, a.y >> s, a.z >> s}; }

Coarsened coarsenTree(const VoxelTree& tree) {
    const int32_t n = tree.extent();
    int32_t top = 0;
    while ((1 << top) < n)
        ++top;
    Coarsened c;
    c.solid.resize(static_cast<size_t>(top) + 1);
    c.occ.resize(static_cast<size_t>(top) + 1);
    const size_t voxels = static_cast<size_t>(n) * static_cast<size_t>(n) * static_cast<size_t>(n);
    c.solid[0].assign(voxels, 0);
    c.occ[0].assign(voxels, 0);
    for (int32_t z = 0; z < n; ++z)
        for (int32_t y = 0; y < n; ++y)
            for (int32_t x = 0; x < n; ++x)
                if (tree.get(ivec3{x, y, z})) {
                    c.solid[0][cellIndex(ivec3{x, y, z}, n)] = 1;
                    c.occ[0][cellIndex(ivec3{x, y, z}, n)] = 1;
                }
    for (int32_t e = 1; e <= top; ++e) {
        const int32_t dim = n >> e;
        const int32_t prev = dim * 2;
        const size_t cells = static_cast<size_t>(dim) * static_cast<size_t>(dim) * static_cast<size_t>(dim);
        c.solid[static_cast<size_t>(e)].assign(cells, 0);
        c.occ[static_cast<size_t>(e)].assign(cells, 0);
        for (int32_t z = 0; z < dim; ++z)
            for (int32_t y = 0; y < dim; ++y)
                for (int32_t x = 0; x < dim; ++x) {
                    int32_t count = 0;
                    bool any = false;
                    for (int32_t dz = 0; dz < 2; ++dz)
                        for (int32_t dy = 0; dy < 2; ++dy)
                            for (int32_t dx = 0; dx < 2; ++dx) {
                                const size_t k = cellIndex(ivec3{2 * x + dx, 2 * y + dy, 2 * z + dz}, prev);
                                count += c.solid[static_cast<size_t>(e) - 1][k];
                                any = any || c.occ[static_cast<size_t>(e) - 1][k] != 0;
                            }
                    const bool group = e % 2 == 1;
                    const size_t idx = cellIndex(ivec3{x, y, z}, dim);
                    c.solid[static_cast<size_t>(e)][idx] = (count >= 4 && (group || any)) ? 1 : 0;
                    c.occ[static_cast<size_t>(e)][idx] = any ? 1 : 0;
                }
    }
    return c;
}

// The leaf rule (lod.hpp) written out again, independently of lodIsLeaf.
bool refIsLeaf(const LodView& view, ivec3 cellMin, int32_t size) {
    if (view.nodes.empty() || !(view.scale > 0.0f || view.minCell > 1))
        return false;
    if (view.minCell > 1 && size <= view.minCell)
        return true;
    if (!(view.scale > 0.0f))
        return false;
    const float s = static_cast<float>(size);
    const float dx = (static_cast<float>(cellMin.x) + 0.5f * s) - view.camera.x;
    const float dy = (static_cast<float>(cellMin.y) + 0.5f * s) - view.camera.y;
    const float dz = (static_cast<float>(cellMin.z) + 0.5f * s) - view.camera.z;
    const float dist2 = (dx * dx + dy * dy) + dz * dz;
    return dist2 * (view.scale * view.scale) >= s * s;
}

struct RefCell {
    bool solid = false;
    ivec3 cellMin{};
    uint32_t level = 0;
};

// The descent of lod.hpp, step by step, on the dense coarsening. At each node level L (root
// first): the group of v (level 2L-1), then the child (level 2L-2; for L == 1 the voxel itself),
// then the next node unless the child is empty.
RefCell refQuery(const Coarsened& c, int32_t n, uint32_t rootLevel, const LodView& view, ivec3 v) {
    for (uint32_t L = rootLevel; L >= 1; --L) {
        const int32_t eg = 2 * static_cast<int32_t>(L) - 1;
        const int32_t ec = 2 * static_cast<int32_t>(L) - 2;
        const ivec3 gMin{v.x & ~((1 << eg) - 1), v.y & ~((1 << eg) - 1), v.z & ~((1 << eg) - 1)};
        if (refIsLeaf(view, gMin, 1 << eg))
            return RefCell{c.solid[static_cast<size_t>(eg)][cellIndex(shiftRight(gMin, eg), n >> eg)] != 0,
                           gMin, static_cast<uint32_t>(eg)};
        if (L == 1)
            return RefCell{c.solid[0][cellIndex(v, n)] != 0, v, 0};
        const ivec3 cMin{v.x & ~((1 << ec) - 1), v.y & ~((1 << ec) - 1), v.z & ~((1 << ec) - 1)};
        const size_t k = cellIndex(shiftRight(cMin, ec), n >> ec);
        if (refIsLeaf(view, cMin, 1 << ec))
            return RefCell{c.solid[static_cast<size_t>(ec)][k] != 0, cMin, static_cast<uint32_t>(ec)};
        if (c.occ[static_cast<size_t>(ec)][k] == 0)
            return RefCell{false, cMin, static_cast<uint32_t>(ec)};
    }
    return RefCell{};
}

} // namespace

TV_TEST(LodQueryDetailFloorMatchesCoarsening) {
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(0xF100);
    std::uniform_int_distribution<int32_t> pos(0, 63);
    for (int i = 0; i < 500; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)},
                 VoxelAttr{static_cast<uint16_t>(1 + i % 7), static_cast<uint16_t>(i)});
    tree.fillBox(ivec3{8, 8, 8}, ivec3{40, 40, 40}, VoxelAttr{7, 0});
    tree.fillBox(ivec3{48, 0, 16}, ivec3{64, 24, 64}, VoxelAttr{8, 0});
    const LodData data = buildLod(tree);
    const Coarsened ref = coarsenTree(tree);
    const int32_t n = tree.extent();

    struct Case {
        int32_t minCell;
        float scale;
        vec3 camera;
    };
    const Case cases[] = {
        {0, 0.0f, vec3{32.0f, 32.0f, -200.0f}}, // plain descent (no floor, no distance leaves)
        {0, 0.1f, vec3{20.0f, 20.0f, -30.0f}},  // distance only
        {2, 0.0f, vec3{32.0f, 32.0f, -200.0f}}, // floor only
        {8, 0.0f, vec3{32.0f, 32.0f, -200.0f}},
        {8, 0.1f, vec3{20.0f, 20.0f, -30.0f}}, // floor and distance
        {32, 0.0f, vec3{32.0f, 32.0f, -200.0f}},
        {32, 0.1f, vec3{20.0f, 20.0f, -30.0f}},
        {32, 1.0f, vec3{-1.0e5f, -1.0e5f, -1.0e5f}},
    };
    for (const Case& cs : cases) {
        const LodView view{data.nodes, cs.camera, cs.scale, cs.minCell, data.records};
        int mismatches = 0;
        int floorViolations = 0;
        int floorSized = 0;
        int solidCells = 0;
        for (int32_t z = 0; z < n; ++z)
            for (int32_t y = 0; y < n; ++y)
                for (int32_t x = 0; x < n; ++x) {
                    const ivec3 v{x, y, z};
                    const LodCell c = lodQuery(tree, &view, v);
                    const RefCell r = refQuery(ref, n, tree.rootLevel(), view, v);
                    if (c.solid != r.solid || !(c.cellMin == r.cellMin) || c.level != r.level)
                        ++mismatches;
                    if (c.solid)
                        ++solidCells;
                    // Nothing finer than the floor is drawn: every answer is a cell of at least
                    // minCell voxels (the descent stops at the first cell of minCell or less,
                    // so a floor-sized cell is the finest answer).
                    if (cs.minCell > 1 && (1 << c.level) < cs.minCell)
                        ++floorViolations;
                    if (cs.minCell > 1 && (1 << c.level) == cs.minCell)
                        ++floorSized;
                }
        TV_CHECK_EQ(mismatches, 0);
        TV_CHECK_EQ(floorViolations, 0);
        // Non-trivial: many voxels answer with a solid cell, and with a floor the answers are
        // mostly floor-sized leaves.
        TV_CHECK(solidCells >= 1000);
        if (cs.minCell > 1)
            TV_CHECK(floorSized >= 1000);
    }
}
