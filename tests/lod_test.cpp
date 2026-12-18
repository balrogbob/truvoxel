// Tests for the view-dependent LOD data and descent (voxel/lod.hpp): buildLod, the leaf rule,
// lodScale and lodQuery.
#include <bit>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/tree.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::buildLod;
using tv::voxel::childCoord;
using tv::voxel::childGroup;
using tv::voxel::groupChildMask;
using tv::voxel::LodCell;
using tv::voxel::LodView;
using tv::voxel::childIndex;
using tv::voxel::lodGroupRep;
using tv::voxel::lodIsLeaf;
using tv::voxel::lodQuery;
using tv::voxel::lodScale;
using tv::voxel::NodeLod;
using tv::voxel::Node;
using tv::voxel::packAttr;
using tv::voxel::unpackAttr;
using tv::voxel::rankBelow;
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

// Solid voxel with a distinct attribute per position.
VoxelAttr distinctAttr(int32_t x, int32_t y, int32_t z) {
    return VoxelAttr{static_cast<uint16_t>(1 + (x + 3 * y + 5 * z) % 200),
                     static_cast<uint16_t>(0x100 + x + 16 * y + 256 * z)};
}

// Fills the whole level-1 block at block coordinates (bx, by, bz) of a 16^3 tree (rootLevel 2).
void fillBlock(VoxelTree& tree, int32_t bx, int32_t by, int32_t bz) {
    tree.fillBox(ivec3{4 * bx, 4 * by, 4 * bz}, ivec3{4 * bx + 4, 4 * by + 4, 4 * bz + 4},
                 VoxelAttr{7, 0});
}

// Same as fillBlock with material `material`.
void fillBlockWith(VoxelTree& tree, int32_t bx, int32_t by, int32_t bz, uint16_t material) {
    tree.fillBox(ivec3{4 * bx, 4 * by, 4 * bz}, ivec3{4 * bx + 4, 4 * by + 4, 4 * bz + 4},
                 VoxelAttr{material, 0});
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
    const LodView noNodes{std::span<const NodeLod>{}, vec3{0.0f, 0.0f, 0.0f}, 1.0f};
    TV_CHECK(!lodIsLeaf(noNodes, ivec3{0, 0, 0}, 1 << 20));
    const LodView zeroScale{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.0f};
    TV_CHECK(!lodIsLeaf(zeroScale, ivec3{1000, 0, 0}, 1));
    const LodView on{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f};
    TV_CHECK(lodIsLeaf(on, ivec3{100000, 0, 0}, 16));
}

TV_TEST(LodIsLeafThreshold) {
    std::vector<NodeLod> lodNodes(1);
    const LodView view{lodNodes, vec3{0.0f, 0.0f, 0.0f}, 0.1f};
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
    const std::vector<NodeLod> lod = buildLod(tree);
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
    std::vector<NodeLod> lod = buildLod(tree);
    const uint32_t leaf = childSlot(tree, 0, 0);
    TV_CHECK_EQ(lod[leaf].groups & 1u, 0u);
    tree.set(ivec3{1, 1, 0}, VoxelAttr{3, 1});
    lod = buildLod(tree);
    TV_CHECK_EQ(lod[leaf].groups & 1u, 1u);
    TV_CHECK_EQ(lod[leaf].groups, 1u);
}

TV_TEST(LodBuildRepAttrFirstSolidInBitOrder) {
    // Group 1 of block (0,0,0) holds exactly four solid voxels: local (2,0,0), (3,0,0), (2,1,0),
    // (3,1,0). Their lowest bit is child 2 (local (2,0,0)), so repAttr is that voxel's attribute.
    VoxelTree tree(2);
    tree.set(ivec3{3, 1, 0}, distinctAttr(3, 1, 0));
    tree.set(ivec3{2, 0, 0}, distinctAttr(2, 0, 0));
    tree.set(ivec3{3, 0, 0}, distinctAttr(3, 0, 0));
    tree.set(ivec3{2, 1, 0}, distinctAttr(2, 1, 0));
    const std::vector<NodeLod> lod = buildLod(tree);
    const uint32_t leaf = childSlot(tree, 0, 0);
    TV_CHECK_EQ(lod[leaf].groups, 2u);
    TV_CHECK_EQ(lod[leaf].repAttr, packAttr(distinctAttr(2, 0, 0)));
    // Root: one collapsed child at most, so no group and a zero repAttr.
    TV_CHECK_EQ(lod[0].groups, 0u);
    TV_CHECK_EQ(lod[0].repAttr, 0u);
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
    std::vector<NodeLod> lod = buildLod(tree);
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
    lod = buildLod(tree);
    TV_CHECK_EQ(lod[blockD].groups, 0xFFu);
    TV_CHECK_EQ(lod[0].collapsed(), uint64_t(1) | (uint64_t(1) << 1) | (uint64_t(1) << 4) |
                                        (uint64_t(1) << 5));
    TV_CHECK_EQ(lod[0].groups, 1u);
    // Group 0 of the root takes the attribute of the first collapsed child (block A), whose
    // group 0 takes its first voxel (0,0,0), which is material 7 from fillBlock.
    TV_CHECK_EQ(lod[0].repAttr, packAttr(VoxelAttr{7, 0}));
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
    const std::vector<NodeLod> lod = buildLod(tree);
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
        TV_CHECK_EQ(lod[i].repAttr, 0u);
    }
    TV_CHECK(freeSlots > 0);
}

TV_TEST(LodQueryDisabledMatchesTree) {
    VoxelTree tree(2); // 16^3
    std::mt19937 gen(5);
    std::uniform_int_distribution<int32_t> pos(0, 15);
    for (int i = 0; i < 400; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)}, VoxelAttr{static_cast<uint16_t>(1 + i % 5), 9});
    fillBlock(tree, 2, 2, 2);
    const std::vector<NodeLod> lod = buildLod(tree);
    const LodView disabled{lod, vec3{0.0f, 0.0f, 0.0f}, 0.0f};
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
    const std::vector<NodeLod> lod = buildLod(tree);
    // Far away and a large scale: at the root every group (size 8) is a leaf, so each voxel
    // answers with its group: level 2 * 2 - 1 = 3, min corner v & ~7.
    const LodView view{lod, vec3{-1.0e5f, -1.0e5f, -1.0e5f}, 1.0f};
    const uint32_t rootGroups = lod[0].groups;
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
    const std::vector<NodeLod> lod = buildLod(tree);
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
    const std::vector<NodeLod> lod = buildLod(tree);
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
    const std::vector<NodeLod> lod = buildLod(tree);
    checkExposureAll(tree, lod);
}

TV_TEST(LodRepPrefersSurface) {
    VoxelTree tree(2); // 16^3
    // Solid below y = 8 (material 1); the top layer of block (1,1,1), y = 7, has material 2.
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 8, 16}, VoxelAttr{1, 0});
    tree.fillBox(ivec3{4, 7, 4}, ivec3{8, 8, 8}, VoxelAttr{2, 0});
    const std::vector<NodeLod> lod = buildLod(tree);
    const uint32_t node = childSlot(tree, 0, localIndex(1, 1, 1));
    // Sides and bottom are surrounded by solid; only the top layer (local y = 3) is exposed.
    TV_CHECK(lod[node].exposed() == 0xF000F000F000F000ull);
    TV_CHECK_EQ(lod[node].groups, 0xFFu);
    // Group 2 is the lowest group with a surface voxel (gy = 1), so the node takes material 2.
    TV_CHECK_EQ(lod[node].repAttr, packAttr(VoxelAttr{2, 0}));
    checkExposureAll(tree, lod);

    // Far camera, scale chosen so that 2-voxel groups are leaves and 4- and 8-cells are not.
    // Each group of the node answers with its surface voxel: material 2 for gy = 1, else 1.
    const LodView view{lod, vec3{-1000.0f, 5.5f, 5.5f}, 0.003f};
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

TV_TEST(LodRepFromSurfaceChild) {
    VoxelTree tree(2); // 16^3, fully solid
    tree.fillBox(ivec3{0, 0, 0}, ivec3{16, 16, 16}, VoxelAttr{1, 0});
    fillBlockWith(tree, 2, 2, 2, 5); // block 42: interior, no surface voxels
    fillBlockWith(tree, 3, 2, 2, 9); // block 43: on the +x tree face, surface voxels
    const std::vector<NodeLod> lod = buildLod(tree);
    const uint32_t interior = childSlot(tree, 0, localIndex(2, 2, 2));
    const uint32_t face = childSlot(tree, 0, localIndex(3, 2, 2));
    TV_CHECK(lod[interior].exposed() == 0);
    TV_CHECK(lod[face].exposed() != 0);
    // Root group 7 holds blocks {2,3}^3. Its first collapsed child (42) has no surface, so the
    // group takes the first surface child, 43: material 9, not the interior material 5.
    TV_CHECK_EQ(lod[0].repAttr, packAttr(VoxelAttr{1, 0})); // group 0 (block 0 is on the faces)

    const LodView view{lod, vec3{-1.0e5f, -1.0e5f, -1.0e5f}, 1.0f};
    for (int32_t z = 8; z < 16; ++z)
        for (int32_t y = 8; y < 16; ++y)
            for (int32_t x = 8; x < 16; ++x) {
                const LodCell c = lodQuery(tree, &view, ivec3{x, y, z});
                TV_CHECK(c.solid);
                TV_CHECK_EQ(c.level, 3u);
                TV_CHECK(c.attr == (VoxelAttr{9, 0}));
            }
}

TV_TEST(LodGroupRepMatchesQuery) {
    VoxelTree tree(3); // 64^3
    std::mt19937 gen(31);
    std::uniform_int_distribution<int32_t> pos(0, 63);
    for (int i = 0; i < 400; ++i)
        tree.set(ivec3{pos(gen), pos(gen), pos(gen)},
                 VoxelAttr{static_cast<uint16_t>(1 + i % 6), static_cast<uint16_t>(i)});
    tree.fillBox(ivec3{8, 8, 8}, ivec3{40, 40, 40}, VoxelAttr{7, 0});
    tree.fillBox(ivec3{48, 0, 16}, ivec3{64, 24, 64}, VoxelAttr{8, 0});
    const std::vector<NodeLod> lod = buildLod(tree);
    // A far camera (every group a leaf) and a near one (a mix of leaf sizes).
    const LodView views[2] = {LodView{lod, vec3{-1.0e5f, -1.0e5f, -1.0e5f}, 1.0f},
                              LodView{lod, vec3{20.0f, 20.0f, -30.0f}, 0.05f}};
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
                    TV_CHECK(c.attr == unpackAttr(lodGroupRep(tree, view.nodes, node, L, g)));
                    ++checked;
                }
        TV_CHECK(checked > 0);
    }
}
