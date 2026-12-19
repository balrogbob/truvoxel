// Tests for the CPU sparse 64-tree (voxel/tree.hpp), checked against a dense reference model.
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace {

using tv::ivec3;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;
using tv::voxel::childCoord;
using tv::voxel::levelSize;

using Cell = std::optional<VoxelAttr>;
constexpr int32_t kBrick = 4;

// Dense reference model; cells indexed x + n*(y + n*z).
class Model {
public:
    explicit Model(uint32_t rootLevel) : m_n(levelSize(rootLevel)), m_cells(cellCount(m_n)) {}

    int32_t n() const { return m_n; }
    uint64_t count() const { return m_count; }
    bool inside(ivec3 p) const {
        return p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < m_n && p.y < m_n && p.z < m_n;
    }
    const Cell& at(ivec3 p) const { return m_cells[index(p)]; }
    // Writes an inside cell; returns true if its value changed.
    bool set(ivec3 p, const Cell& value) {
        Cell& cell = m_cells[index(p)];
        if (cell == value)
            return false;
        if (cell)
            --m_count;
        if (value)
            ++m_count;
        cell = value;
        return true;
    }

private:
    static size_t cellCount(int32_t n) {
        const size_t s = static_cast<size_t>(n);
        return s * s * s;
    }
    size_t index(ivec3 p) const { return static_cast<size_t>(p.x + m_n * (p.y + m_n * p.z)); }

    int32_t m_n;
    std::vector<Cell> m_cells;
    uint64_t m_count = 0;
};

// Deterministic generator for all random choices in this file.
class Rng {
public:
    explicit Rng(uint32_t seed) : m_gen(seed) {}

    uint32_t u32() { return static_cast<uint32_t>(m_gen()); }
    uint64_t u64() {
        const uint64_t hi = u32();
        const uint64_t lo = u32();
        return (hi << 32) | lo;
    }
    // Uniform integer in [lo, hi].
    int32_t range(int32_t lo, int32_t hi) {
        return std::uniform_int_distribution<int32_t>(lo, hi)(m_gen);
    }
    // Each component uniform in [lo, hi].
    ivec3 point(int32_t lo, int32_t hi) {
        const int32_t x = range(lo, hi);
        const int32_t y = range(lo, hi);
        const int32_t z = range(lo, hi);
        return ivec3{x, y, z};
    }
    // Non-zero material, arbitrary normal code.
    VoxelAttr attr() {
        VoxelAttr a;
        a.material = static_cast<uint16_t>(range(1, 7));
        a.normal = static_cast<uint16_t>(u32() & 0xFFFFu);
        return a;
    }
    // Brick occupancy with a mix of empty, full, sparse and dense masks.
    uint64_t mask() {
        switch (range(0, 9)) {
        case 0:
            return uint64_t{0};
        case 1:
            return ~uint64_t{0};
        case 2:
        case 3:
        case 4: {
            const uint64_t a = u64();
            const uint64_t b = u64();
            const uint64_t c = u64();
            return a & b & c;
        }
        default:
            return u64();
        }
    }

private:
    std::mt19937 m_gen;
};

// Calls fn(p) for every voxel of [lo, hi) that lies inside an n^3 tree.
template <typename Fn>
void forEachInBox(int32_t n, ivec3 lo, ivec3 hi, Fn&& fn) {
    for (int32_t z = std::max(lo.z, 0); z < std::min(hi.z, n); ++z)
        for (int32_t y = std::max(lo.y, 0); y < std::min(hi.y, n); ++y)
            for (int32_t x = std::max(lo.x, 0); x < std::min(hi.x, n); ++x)
                fn(ivec3{x, y, z});
}

// Brick helpers: origin is a multiple of 4 inside the model.
uint64_t modelBrick(const Model& m, ivec3 origin, std::vector<VoxelAttr>* attrs) {
    uint64_t mask = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        const Cell& cell = m.at(origin + childCoord(i));
        if (!cell)
            continue;
        mask |= uint64_t{1} << i;
        if (attrs)
            attrs->push_back(*cell);
    }
    return mask;
}

void applyBrick(Model& m, ivec3 origin, uint64_t mask, const std::vector<VoxelAttr>& attrs) {
    size_t rank = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        const ivec3 p = origin + childCoord(i);
        if (((mask >> i) & 1u) != 0)
            m.set(p, attrs[rank++]);
        else
            m.set(p, std::nullopt);
    }
}

// Floor and ceiling division by 4 (for brick-aligned rounding of negative coordinates too).
int32_t floorDiv4(int32_t v) { return (v - ((v % 4) + 4) % 4) / 4; }
int32_t ceilDiv4(int32_t v) { return -floorDiv4(-v); }

// Full comparison of every voxel plus the solid-voxel count.
void expectSameContents(const VoxelTree& tree, const Model& model) {
    const int32_t n = model.n();
    uint64_t mismatches = 0;
    for (int32_t z = 0; z < n; ++z)
        for (int32_t y = 0; y < n; ++y)
            for (int32_t x = 0; x < n; ++x) {
                const ivec3 p{x, y, z};
                if (tree.get(p) != model.at(p)) {
                    if (mismatches == 0)
                        std::printf("    first mismatch at (%d, %d, %d)\n", x, y, z);
                    ++mismatches;
                }
            }
    TV_CHECK_EQ(mismatches, uint64_t{0});
    TV_CHECK_EQ(tree.stats().voxelCount, model.count());
}

// Stats must be self-consistent: bytes follow the slot counts, slots cover live counts.
void expectAccounting(const VoxelTree& tree) {
    const tv::voxel::TreeStats s = tree.stats();
    TV_CHECK_EQ(s.bytes, s.nodeSlots * uint64_t{16} + s.attrSlots * uint64_t{4});
    TV_CHECK(s.nodeCount >= 1);
    TV_CHECK(s.nodeSlots >= s.nodeCount);
    TV_CHECK(s.attrSlots >= s.voxelCount);
    TV_CHECK(s.leafCount <= s.nodeCount);
}

// Random operation driver. Keeps the tree and model in lockstep and stops at the first
// mismatch so the log shows one useful failure.
class Fuzzer {
public:
    Fuzzer(VoxelTree& tree, Model& model, Rng& rng) : m_tree(tree), m_model(model), m_rng(rng) {}

    bool failed() const { return m_failed; }

    void run(int ops) {
        for (int i = 0; i < ops && !m_failed; ++i) {
            step();
            if (m_ops % 500 == 0 && !m_failed)
                checkInvariants();
        }
    }

private:
    void fail(const char* what, ivec3 p) {
        m_failed = true;
        ::tvtest::reportFailure(__FILE__, __LINE__,
                                "fuzz op " + std::to_string(m_ops) + " (" + what + ") at (" +
                                    std::to_string(p.x) + ", " + std::to_string(p.y) + ", " +
                                    std::to_string(p.z) + ") disagrees with model");
    }

    // Applies to the model if p is inside; returns true if the model changed.
    bool applyModel(ivec3 p, const Cell& value) { return m_model.inside(p) && m_model.set(p, value); }

    ivec3 brickOrigin(int32_t n) {
        const int32_t bricks = n / kBrick;
        const int32_t x = kBrick * m_rng.range(0, bricks - 1);
        const int32_t y = kBrick * m_rng.range(0, bricks - 1);
        const int32_t z = kBrick * m_rng.range(0, bricks - 1);
        return ivec3{x, y, z};
    }

    void step() {
        ++m_ops;
        const int32_t n = m_model.n();
        const int32_t op = m_rng.range(0, 99);
        if (op < 20)
            setPoint(n);
        else if (op < 35)
            erasePoint(n);
        else if (op < 40)
            setSameValue(n);
        else if (op < 50)
            writeBrick(n);
        else if (op < 55)
            readBrick(n);
        else if (op < 63)
            fillBox(n);
        else if (op < 70)
            eraseBox(n);
        else if (op < 78)
            sphere(n, true);
        else if (op < 86)
            sphere(n, false);
        // Every step also queries a point (sometimes outside the tree).
        if (!m_failed)
            checkPoint(m_rng.point(-1, n));
    }

    void setPoint(int32_t n) {
        const ivec3 p = m_rng.point(-2, n + 1);
        const VoxelAttr a = m_rng.attr();
        const bool expected = applyModel(p, Cell(a));
        if (m_tree.set(p, a) != expected)
            fail("set", p);
    }

    void erasePoint(int32_t n) {
        const ivec3 p = m_rng.point(-2, n + 1);
        const bool expected = applyModel(p, std::nullopt);
        if (m_tree.erase(p) != expected)
            fail("erase", p);
    }

    // Setting an identical attribute must report no change; a new one must report a change.
    void setSameValue(int32_t n) {
        const ivec3 p = m_rng.point(0, n - 1);
        const Cell existing = m_model.at(p);
        if (existing) {
            if (m_tree.set(p, *existing))
                fail("set of identical attr reported a change", p);
        } else {
            const VoxelAttr a = m_rng.attr();
            if (!m_tree.set(p, a))
                fail("set of new voxel reported no change", p);
            applyModel(p, Cell(a));
        }
    }

    void writeBrick(int32_t n) {
        const ivec3 origin = brickOrigin(n);
        const uint64_t mask = m_rng.mask();
        std::vector<VoxelAttr> attrs(static_cast<size_t>(std::popcount(mask)));
        for (VoxelAttr& a : attrs)
            a = m_rng.attr();
        m_tree.writeBrick(origin, mask, attrs.empty() ? nullptr : attrs.data());
        applyBrick(m_model, origin, mask, attrs);
    }

    void readBrick(int32_t n) {
        const ivec3 origin = brickOrigin(n);
        const VoxelAttr sentinel{1, 0};
        std::vector<VoxelAttr> got{sentinel};
        const uint64_t mask = m_tree.readBrick(origin, &got);
        std::vector<VoxelAttr> expected;
        const uint64_t expectedMask = modelBrick(m_model, origin, &expected);
        if (mask != expectedMask) {
            fail("readBrick mask", origin);
            return;
        }
        // readBrick appends: the sentinel must survive and the brick follows it.
        if (got.empty() || got[0] != sentinel) {
            fail("readBrick overwrote existing contents", origin);
            return;
        }
        const std::vector<VoxelAttr> tail(got.begin() + 1, got.end());
        if (tail != expected)
            fail("readBrick attributes", origin);
    }

    void fillBox(int32_t n) {
        const ivec3 lo = m_rng.point(-2, n - 1);
        const ivec3 hi = lo + m_rng.point(1, 8);
        const VoxelAttr a = m_rng.attr();
        m_tree.fillBox(lo, hi, a);
        forEachInBox(n, lo, hi, [&](ivec3 p) { m_model.set(p, Cell(a)); });
    }

    void eraseBox(int32_t n) {
        const ivec3 lo = m_rng.point(-2, n - 1);
        const ivec3 hi = lo + m_rng.point(1, 8);
        m_tree.eraseBox(lo, hi);
        forEachInBox(n, lo, hi, [&](ivec3 p) { m_model.set(p, std::nullopt); });
    }

    // Centres and radii are multiples of 0.5, so (p + 0.5) - centre and radius^2 are exact in
    // float and double; the inside test has no rounding ambiguity.
    void sphere(int32_t n, bool fill) {
        const vec3 c{0.5f * static_cast<float>(m_rng.range(-2 * n, 2 * n)),
                     0.5f * static_cast<float>(m_rng.range(-2 * n, 2 * n)),
                     0.5f * static_cast<float>(m_rng.range(-2 * n, 2 * n))};
        const float r = 0.5f * static_cast<float>(m_rng.range(1, 24));
        if (fill) {
            const VoxelAttr a = m_rng.attr();
            m_tree.fillSphere(c, r, a);
            applySphere(c, r, Cell(a));
        } else {
            m_tree.eraseSphere(c, r);
            applySphere(c, r, std::nullopt);
        }
    }

    void applySphere(vec3 c, float r, const Cell& value) {
        const int32_t n = m_model.n();
        const double radius2 = static_cast<double>(r) * static_cast<double>(r);
        const ivec3 lo{static_cast<int32_t>(std::floor(c.x - r)) - 1,
                       static_cast<int32_t>(std::floor(c.y - r)) - 1,
                       static_cast<int32_t>(std::floor(c.z - r)) - 1};
        const ivec3 hi{static_cast<int32_t>(std::ceil(c.x + r)) + 2,
                       static_cast<int32_t>(std::ceil(c.y + r)) + 2,
                       static_cast<int32_t>(std::ceil(c.z + r)) + 2};
        forEachInBox(n, lo, hi, [&](ivec3 p) {
            const double dx = (static_cast<double>(p.x) + 0.5) - static_cast<double>(c.x);
            const double dy = (static_cast<double>(p.y) + 0.5) - static_cast<double>(c.y);
            const double dz = (static_cast<double>(p.z) + 0.5) - static_cast<double>(c.z);
            if (dx * dx + dy * dy + dz * dz <= radius2)
                m_model.set(p, value);
        });
    }

    void checkPoint(ivec3 p) {
        if (m_model.inside(p)) {
            if (m_tree.get(p) != m_model.at(p))
                fail("get", p);
        } else if (m_tree.get(p).has_value()) {
            fail("get outside the tree", p);
        }
    }

    void checkInvariants() {
        TV_CHECK(m_tree.validate());
        TV_CHECK_EQ(m_tree.stats().voxelCount, m_model.count());
        expectAccounting(m_tree);
    }

    VoxelTree& m_tree;
    Model& m_model;
    Rng& m_rng;
    int m_ops = 0;
    bool m_failed = false;
};

// Runs a seeded fuzz session on a fresh tree and checks everything at the end.
void runFuzz(uint32_t level, uint32_t seed, int ops) {
    Rng rng(seed);
    VoxelTree tree(level);
    Model model(level);
    Fuzzer fuzzer(tree, model, rng);
    fuzzer.run(ops);
    TV_CHECK(!fuzzer.failed());
    TV_CHECK(tree.validate());
    expectSameContents(tree, model);
    expectAccounting(tree);
}

} // namespace

TV_TEST(TreeEmpty) {
    for (const uint32_t level : {1u, 2u, 3u}) {
        VoxelTree tree(level);
        const int32_t n = tree.extent();
        TV_CHECK_EQ(tree.rootLevel(), level);
        TV_CHECK_EQ(n, levelSize(level));

        const tv::voxel::TreeStats s = tree.stats();
        TV_CHECK_EQ(s.voxelCount, uint64_t{0});
        TV_CHECK_EQ(s.nodeCount, uint64_t{1});
        TV_CHECK(tree.validate());
        expectAccounting(tree);

        const std::array<ivec3, 3> points{ivec3{0, 0, 0}, ivec3{n - 1, n - 1, n - 1},
                                          ivec3{n / 2, 0, n - 1}};
        for (const ivec3& p : points) {
            TV_CHECK(!tree.get(p).has_value());
            TV_CHECK(!tree.isSolid(p));
        }
        TV_CHECK(tree.contains(ivec3{0, 0, 0}));
        TV_CHECK(tree.contains(ivec3{n - 1, n - 1, n - 1}));
        TV_CHECK(!tree.contains(ivec3{n, 0, 0}));
        TV_CHECK(!tree.contains(ivec3{0, -1, 0}));
    }
}

TV_TEST(TreeSingleVoxelCorners) {
    for (const uint32_t level : {1u, 2u, 3u}) {
        VoxelTree tree(level);
        const int32_t n = tree.extent();
        const std::array<ivec3, 8> corners{ivec3{0, 0, 0},         ivec3{n - 1, 0, 0},
                                           ivec3{0, n - 1, 0},     ivec3{0, 0, n - 1},
                                           ivec3{n - 1, n - 1, 0}, ivec3{n - 1, 0, n - 1},
                                           ivec3{0, n - 1, n - 1}, ivec3{n - 1, n - 1, n - 1}};
        uint64_t expectedCount = 0;
        for (const ivec3& c : corners) {
            const VoxelAttr a{3, 42};
            TV_CHECK(tree.set(c, a));
            ++expectedCount;
            TV_CHECK(tree.get(c) == Cell(a));
            TV_CHECK(tree.isSolid(c));
            TV_CHECK_EQ(tree.stats().voxelCount, expectedCount);
            TV_CHECK(tree.validate());
            TV_CHECK(tree.erase(c));
            --expectedCount;
            TV_CHECK(!tree.get(c).has_value());
            TV_CHECK(!tree.erase(c));
            TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
            TV_CHECK(tree.validate());
        }
    }
}

TV_TEST(TreeOutOfRangeIgnored) {
    VoxelTree tree(2); // extent 16
    const int32_t n = tree.extent();
    const VoxelAttr a{2, 5};
    TV_CHECK(tree.set(ivec3{7, 7, 7}, a));
    const tv::voxel::TreeStats before = tree.stats();

    const std::array<ivec3, 8> outside{ivec3{-1, 0, 0},  ivec3{0, -1, 0},  ivec3{0, 0, -1},
                                       ivec3{n, 0, 0},   ivec3{0, n, 0},   ivec3{0, 0, n},
                                       ivec3{n, n, n},   ivec3{-5, 20, 3}};
    for (const ivec3& p : outside) {
        TV_CHECK(!tree.contains(p));
        TV_CHECK(!tree.set(p, a));
        TV_CHECK(!tree.erase(p));
        TV_CHECK(!tree.get(p).has_value());
    }
    const tv::voxel::TreeStats after = tree.stats();
    TV_CHECK_EQ(after.voxelCount, before.voxelCount);
    TV_CHECK_EQ(after.nodeCount, before.nodeCount);
    TV_CHECK_EQ(after.nodeSlots, before.nodeSlots);
    TV_CHECK_EQ(after.attrSlots, before.attrSlots);
    TV_CHECK(tree.get(ivec3{7, 7, 7}) == Cell(a));
    TV_CHECK(tree.validate());
}

TV_TEST(TreeSetEraseReturnValues) {
    VoxelTree tree(3);
    const ivec3 p{10, 20, 30};
    const VoxelAttr a{1, 0};
    const VoxelAttr b{1, 9};   // same material, different normal code
    const VoxelAttr c{4, 0};

    TV_CHECK(!tree.erase(p));  // erase of empty
    TV_CHECK(tree.set(p, a));  // new voxel
    TV_CHECK(!tree.set(p, a)); // identical attribute: unchanged
    TV_CHECK(tree.set(p, b));  // attribute change
    TV_CHECK(tree.set(p, c));
    TV_CHECK(tree.get(p) == Cell(c));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{1});
    TV_CHECK(tree.erase(p));
    TV_CHECK(!tree.erase(p));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK(tree.validate());
}

TV_TEST(TreePruneToRoot) {
    for (uint32_t level = 1; level <= 8; ++level) {
        VoxelTree tree(level);
        const int32_t n = tree.extent();
        const ivec3 p{n / 2 + 1, n / 3, n / 5};
        TV_CHECK(tree.set(p, VoxelAttr{1, 0}));
        // One voxel spans one node per level, root included.
        TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{level});
        TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{1});
        TV_CHECK(tree.validate());
        TV_CHECK(tree.erase(p));
        TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
        TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
        TV_CHECK(tree.validate());
    }
}

TV_TEST(TreeSharedNodes) {
    for (uint32_t level = 2; level <= 8; ++level) {
        VoxelTree tree(level);
        // Same 4-voxel leaf: the whole path is shared.
        TV_CHECK(tree.set(ivec3{0, 0, 0}, VoxelAttr{1, 0}));
        TV_CHECK(tree.set(ivec3{1, 0, 0}, VoxelAttr{1, 0}));
        TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{level});
        TV_CHECK_EQ(tree.stats().leafCount, uint64_t{1});
        TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{2});
        // Adjacent leaf under the same level-2 node: one more leaf.
        TV_CHECK(tree.set(ivec3{4, 0, 0}, VoxelAttr{1, 0}));
        TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{level + 1});
        TV_CHECK_EQ(tree.stats().leafCount, uint64_t{2});
        TV_CHECK(tree.validate());
    }
}

TV_TEST(TreeWriteBrickRoundTrip) {
    VoxelTree tree(3); // extent 64
    Rng rng(0xB21C);
    const ivec3 origin{8, 12, 16};

    const uint64_t maskA = 0x8001'0000'00FF'0F0Fu;
    std::vector<VoxelAttr> attrsA(static_cast<size_t>(std::popcount(maskA)));
    for (VoxelAttr& a : attrsA)
        a = rng.attr();
    tree.writeBrick(origin, maskA, attrsA.data());
    TV_CHECK(tree.validate());

    std::vector<VoxelAttr> readBack;
    TV_CHECK_EQ(tree.readBrick(origin, &readBack), maskA);
    TV_CHECK(readBack == attrsA);
    TV_CHECK_EQ(tree.stats().voxelCount, static_cast<uint64_t>(attrsA.size()));
    // Per-voxel view agrees with the brick view.
    size_t rank = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        const bool solid = ((maskA >> i) & 1u) != 0;
        const ivec3 p = origin + childCoord(i);
        if (solid) {
            TV_CHECK(tree.get(p) == Cell(attrsA[rank]));
            ++rank;
        } else {
            TV_CHECK(!tree.get(p).has_value());
        }
    }

    // Overwrite the brick with a different mask: the old contents must disappear.
    const uint64_t maskB = 0x0000'FFFF'0000'0003u;
    std::vector<VoxelAttr> attrsB(static_cast<size_t>(std::popcount(maskB)));
    for (VoxelAttr& a : attrsB)
        a = rng.attr();
    tree.writeBrick(origin, maskB, attrsB.data());
    readBack.clear();
    TV_CHECK_EQ(tree.readBrick(origin, &readBack), maskB);
    TV_CHECK(readBack == attrsB);
    TV_CHECK_EQ(tree.stats().voxelCount, static_cast<uint64_t>(attrsB.size()));
    TV_CHECK(tree.validate());

    // Zero mask erases the brick, and readBrick appends nothing for it.
    tree.writeBrick(origin, 0, nullptr);
    readBack.assign(1, VoxelAttr{1, 0});
    TV_CHECK_EQ(tree.readBrick(origin, &readBack), uint64_t{0});
    TV_CHECK_EQ(readBack.size(), size_t{1});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
    TV_CHECK(tree.validate());

    // A full brick at the far corner round-trips all 64 attributes.
    const ivec3 corner{60, 60, 60};
    std::vector<VoxelAttr> full(64);
    for (VoxelAttr& a : full)
        a = rng.attr();
    tree.writeBrick(corner, ~uint64_t{0}, full.data());
    readBack.clear();
    TV_CHECK_EQ(tree.readBrick(corner, &readBack), ~uint64_t{0});
    TV_CHECK(readBack == full);
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{64});
    TV_CHECK(tree.validate());
}

TV_TEST(TreeFuzzRoot3) { runFuzz(3, 0x3001, 20000); }
TV_TEST(TreeFuzzRoot3Alt) { runFuzz(3, 0x3002, 20000); }
TV_TEST(TreeFuzzRoot2) { runFuzz(2, 0x2001, 20000); }
TV_TEST(TreeFuzzRoot1) { runFuzz(1, 0x1001, 20000); }

namespace {

// Calls the sampler over a region and checks that exactly the rounded-out, clipped bricks are
// visited once each, and that the result matches the model.
void buildRegionCase(uint32_t level, uint32_t seed, int rounds) {
    Rng rng(seed);
    VoxelTree tree(level);
    Model model(level);
    Fuzzer pre(tree, model, rng);
    pre.run(1500);
    TV_CHECK(!pre.failed());

    const int32_t n = model.n();
    const int32_t bricks = n / kBrick;
    const size_t brickCount = static_cast<size_t>(bricks) * bricks * bricks;
    for (int round = 0; round < rounds; ++round) {
        const ivec3 lo = rng.point(-6, n + 2);
        const ivec3 hi = lo + rng.point(1, n + 6);

        std::vector<int32_t> calls(brickCount, 0);
        int32_t badCalls = 0;
        tree.buildRegion(lo, hi, [&](ivec3 origin, uint64_t& mask, VoxelAttr* attrs) {
            const bool aligned = origin.x % kBrick == 0 && origin.y % kBrick == 0 &&
                                 origin.z % kBrick == 0;
            const bool inside = model.inside(origin) && model.inside(origin + ivec3{3, 3, 3});
            if (!aligned || !inside) {
                ++badCalls;
                mask = 0;
                return;
            }
            const size_t idx = static_cast<size_t>(origin.x / kBrick) +
                               static_cast<size_t>(bricks) *
                                   (static_cast<size_t>(origin.y / kBrick) +
                                    static_cast<size_t>(bricks) *
                                        static_cast<size_t>(origin.z / kBrick));
            ++calls[idx];
            mask = rng.mask();
            std::vector<VoxelAttr> vals(static_cast<size_t>(std::popcount(mask)));
            for (size_t i = 0; i < vals.size(); ++i) {
                vals[i] = rng.attr();
                attrs[i] = vals[i];
            }
            applyBrick(model, origin, mask, vals);
        });

        TV_CHECK_EQ(badCalls, 0);
        // Expected visits: brick indices in [floor(lo/4), ceil(hi/4)) clipped to the tree.
        uint64_t mismatches = 0;
        for (int32_t bz = 0; bz < bricks; ++bz)
            for (int32_t by = 0; by < bricks; ++by)
                for (int32_t bx = 0; bx < bricks; ++bx) {
                    const bool expected =
                        bx >= floorDiv4(lo.x) && bx < ceilDiv4(hi.x) &&
                        by >= floorDiv4(lo.y) && by < ceilDiv4(hi.y) &&
                        bz >= floorDiv4(lo.z) && bz < ceilDiv4(hi.z);
                    const size_t idx = static_cast<size_t>(bx) +
                                       static_cast<size_t>(bricks) *
                                           (static_cast<size_t>(by) +
                                            static_cast<size_t>(bricks) * static_cast<size_t>(bz));
                    if (calls[idx] != (expected ? 1 : 0))
                        ++mismatches;
                }
        TV_CHECK_EQ(mismatches, uint64_t{0});
        TV_CHECK(tree.validate());
        expectSameContents(tree, model);
    }
}

} // namespace

TV_TEST(TreeBuildRegionMatchesModel) {
    buildRegionCase(1, 0xA001, 6);
    buildRegionCase(2, 0xA002, 6);
    buildRegionCase(3, 0xA003, 6);
}

TV_TEST(TreeBuildRegionWholeTreeAndOutside) {
    VoxelTree tree(3);
    const int32_t n = tree.extent();
    const int32_t bricks = n / kBrick;

    int32_t calls = 0;
    tree.buildRegion(ivec3{0, 0, 0}, ivec3{n, n, n}, [&](ivec3, uint64_t& mask, VoxelAttr*) {
        ++calls;
        mask = 0;
    });
    TV_CHECK_EQ(calls, bricks * bricks * bricks);

    calls = 0;
    tree.buildRegion(ivec3{n + 4, 0, 0}, ivec3{n + 20, n, n},
                     [&](ivec3, uint64_t& mask, VoxelAttr*) {
                         ++calls;
                         mask = 0;
                     });
    tree.buildRegion(ivec3{-20, -20, -20}, ivec3{-1, -1, -1},
                     [&](ivec3, uint64_t& mask, VoxelAttr*) {
                         ++calls;
                         mask = 0;
                     });
    TV_CHECK_EQ(calls, 0);
    TV_CHECK(tree.validate());
}

TV_TEST(TreeCompact) {
    Rng rng(0xC0DE);
    VoxelTree tree(3);
    Model model(3);
    Fuzzer fuzzer(tree, model, rng);
    fuzzer.run(20000);
    TV_REQUIRE(!fuzzer.failed());

    // Heavy fuzz frees many slots; this only confirms the scenario actually produced frees.
    const tv::voxel::TreeStats before = tree.stats();
    TV_CHECK(before.nodeSlots > before.nodeCount);

    tree.compact();
    const tv::voxel::TreeStats after = tree.stats();
    TV_CHECK_EQ(after.nodeSlots, after.nodeCount);
    TV_CHECK_EQ(after.attrSlots, after.voxelCount);
    TV_CHECK_EQ(after.nodeCount, before.nodeCount);
    TV_CHECK_EQ(after.voxelCount, before.voxelCount);
    TV_CHECK(tree.validate());
    expectAccounting(tree);
    expectSameContents(tree, model);

    // A second compact on a dense tree changes nothing.
    tree.compact();
    TV_CHECK_EQ(tree.stats().nodeSlots, after.nodeSlots);
    TV_CHECK_EQ(tree.stats().attrSlots, after.attrSlots);
    TV_CHECK(tree.validate());

    // Editing continues to work after compaction.
    fuzzer.run(5000);
    TV_CHECK(!fuzzer.failed());
    TV_CHECK(tree.validate());
    expectSameContents(tree, model);
    expectAccounting(tree);
}

TV_TEST(TreeClear) {
    Rng rng(0xC1EA);
    VoxelTree tree(3);
    Model model(3);
    Fuzzer fuzzer(tree, model, rng);
    fuzzer.run(3000);
    TV_REQUIRE(!fuzzer.failed());
    TV_REQUIRE(tree.stats().voxelCount > 0);

    tree.clear();
    model = Model(3);
    const tv::voxel::TreeStats s = tree.stats();
    TV_CHECK_EQ(s.voxelCount, uint64_t{0});
    TV_CHECK_EQ(s.nodeCount, uint64_t{1});
    TV_CHECK_EQ(s.leafCount, uint64_t{0});
    TV_CHECK(tree.validate());
    expectSameContents(tree, model);
    expectAccounting(tree);

    // The cleared tree behaves like a new one.
    TV_CHECK(tree.set(ivec3{63, 63, 63}, VoxelAttr{5, 0}));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{1});
    TV_CHECK(tree.validate());
}

TV_TEST(TreeRootLevel8) {
    VoxelTree tree(8);
    const int32_t n = tree.extent();
    TV_CHECK_EQ(n, 65536);

    const std::array<ivec3, 8> corners{ivec3{0, 0, 0},         ivec3{n - 1, 0, 0},
                                       ivec3{0, n - 1, 0},     ivec3{0, 0, n - 1},
                                       ivec3{n - 1, n - 1, 0}, ivec3{n - 1, 0, n - 1},
                                       ivec3{0, n - 1, n - 1}, ivec3{n - 1, n - 1, n - 1}};
    uint16_t material = 1;
    for (const ivec3& c : corners)
        TV_CHECK(tree.set(c, VoxelAttr{material++, 0}));
    material = 1;
    for (const ivec3& c : corners)
        TV_CHECK(tree.get(c) == Cell(VoxelAttr{material++, 0}));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{8});
    TV_CHECK(tree.validate());
    expectAccounting(tree);

    // Two voxels in opposite corners share only the root: 1 + 7 + 7 nodes.
    VoxelTree pair(8);
    TV_CHECK(pair.set(ivec3{0, 0, 0}, VoxelAttr{1, 0}));
    TV_CHECK(pair.set(ivec3{n - 1, n - 1, n - 1}, VoxelAttr{1, 0}));
    TV_CHECK_EQ(pair.stats().nodeCount, uint64_t{15});
    TV_CHECK(pair.validate());

    // Erasing every corner prunes back to just the root.
    for (const ivec3& c : corners)
        TV_CHECK(tree.erase(c));
    TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK(tree.validate());

    // Random sparse set/erase across the full 65536^3 extent, against a map model.
    Rng rng(0x8888);
    std::map<int64_t, VoxelAttr> expected;
    const auto key = [n](ivec3 p) {
        return (static_cast<int64_t>(p.x) * n + p.y) * n + p.z;
    };
    for (int i = 0; i < 400; ++i) {
        const ivec3 p = rng.point(0, n - 1);
        const VoxelAttr a = rng.attr();
        const bool had = expected.count(key(p)) != 0;
        TV_CHECK_EQ(tree.set(p, a), !had || !(expected[key(p)] == a));
        expected[key(p)] = a;
    }
    TV_CHECK_EQ(tree.stats().voxelCount, static_cast<uint64_t>(expected.size()));
    TV_CHECK(tree.validate());
    for (const auto& [k, a] : expected) {
        const int64_t z = k % n;
        const int64_t y = (k / n) % n;
        const int64_t x = k / n / n;
        TV_CHECK(tree.get(ivec3{static_cast<int32_t>(x), static_cast<int32_t>(y),
                                static_cast<int32_t>(z)}) == Cell(a));
    }
    expectAccounting(tree);
}

TV_TEST(TreeBulkOpsExtremeCorners) {
    constexpr int32_t kIntMin = std::numeric_limits<int32_t>::min();
    constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();
    VoxelTree tree(2);
    const int32_t n = tree.extent(); // 16
    const ivec3 lo{kIntMin, kIntMin, kIntMin};
    const ivec3 hi{kIntMax, kIntMax, kIntMax};

    // buildRegion over the whole int32 range visits every brick of the tree exactly once.
    int32_t calls = 0;
    tree.buildRegion(lo, hi, [&](ivec3, uint64_t& mask, VoxelAttr* attrs) {
        ++calls;
        mask = ~uint64_t{0};
        for (uint32_t i = 0; i < 64; ++i)
            attrs[i] = VoxelAttr{1, 0};
    });
    TV_CHECK_EQ(calls, (n / 4) * (n / 4) * (n / 4));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    TV_CHECK(tree.validate());

    // A corner outside the tree on the far side: nothing is visited.
    calls = 0;
    tree.buildRegion(ivec3{kIntMax - 1, kIntMax - 1, kIntMax - 1}, hi,
                     [&](ivec3, uint64_t& mask, VoxelAttr*) {
                         ++calls;
                         mask = 0;
                     });
    tree.buildRegion(ivec3{kIntMin, kIntMin, kIntMin}, ivec3{kIntMin + 1, kIntMin + 1, kIntMin + 1},
                     [&](ivec3, uint64_t& mask, VoxelAttr*) {
                         ++calls;
                         mask = 0;
                     });
    TV_CHECK_EQ(calls, 0);

    tree.fillBox(lo, hi, VoxelAttr{2, 0});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    TV_CHECK(tree.get(ivec3{n - 1, n - 1, n - 1}) == Cell(VoxelAttr{2, 0}));
    TV_CHECK(tree.validate());

    // Mixed corners: a slab of the tree, with one side at INT_MIN and the other at INT_MAX.
    tree.fillBox(ivec3{-7, -7, kIntMin}, ivec3{kIntMax, kIntMax, 3}, VoxelAttr{3, 0});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    TV_CHECK(tree.get(ivec3{0, 0, 2}) == Cell(VoxelAttr{3, 0}));
    TV_CHECK(tree.get(ivec3{0, 0, 3}) == Cell(VoxelAttr{2, 0}));
    TV_CHECK(tree.validate());

    // Empty and out-of-range boxes change nothing.
    tree.fillBox(ivec3{kIntMax - 1, kIntMax - 1, kIntMax - 1}, hi, VoxelAttr{4, 0});
    tree.eraseBox(ivec3{kIntMin, kIntMin, kIntMin}, ivec3{kIntMin + 1, kIntMin + 1, kIntMin + 1});
    tree.eraseBox(ivec3{5, 5, 5}, ivec3{5, 9, 9});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    TV_CHECK(tree.validate());

    // Spheres far outside, and spheres covering the whole cube, with huge finite values.
    tree.fillSphere(vec3{-1e9f, -1e9f, -1e9f}, 1e9f, VoxelAttr{5, 0});
    tree.fillSphere(vec3{2.1e9f, 2.1e9f, 2.1e9f}, 5.0f, VoxelAttr{5, 0});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    tree.fillSphere(vec3{1e9f, 1e9f, 1e9f}, 2e9f, VoxelAttr{6, 0});
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{4096});
    TV_CHECK(tree.get(ivec3{0, 0, 0}) == Cell(VoxelAttr{6, 0}));
    TV_CHECK(tree.validate());

    tree.eraseSphere(vec3{1e9f, 1e9f, 1e9f}, 2e9f);
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK(tree.validate());

    tree.fillBox(lo, hi, VoxelAttr{2, 0});
    tree.eraseBox(lo, hi);
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
    TV_CHECK(tree.validate());
}

TV_TEST(TreeWriteBrickAliasesStorage) {
    VoxelTree tree(2);
    Rng rng(0xA11A5);
    std::vector<VoxelAttr> attrs(16);
    for (VoxelAttr& a : attrs)
        a = rng.attr();
    const uint64_t maskA = 0xFFFFu; // 16 voxels
    tree.writeBrick(ivec3{0, 0, 0}, maskA, attrs.data());
    TV_REQUIRE(tree.attrs().size() == 16);

    // Copy taken before any aliasing write. The source pointer points into the tree's own
    // storage, which the next write reallocates; the result must still match the copy.
    const std::vector<VoxelAttr> snapshot = tree.attrs();
    tree.writeBrick(ivec3{8, 0, 0}, maskA, tree.attrs().data());
    std::vector<VoxelAttr> got;
    TV_CHECK_EQ(tree.readBrick(ivec3{8, 0, 0}, &got), maskA);
    TV_CHECK(got == snapshot);
    TV_CHECK(tree.validate());

    // Source offset into the storage (brick B's attributes), writing a third brick.
    TV_REQUIRE(tree.attrs().size() >= 32);
    const std::vector<VoxelAttr> snapshotB(tree.attrs().begin() + 16, tree.attrs().begin() + 32);
    TV_CHECK(snapshotB == snapshot);
    tree.writeBrick(ivec3{0, 4, 0}, maskA, tree.attrs().data() + 16);
    got.clear();
    TV_CHECK_EQ(tree.readBrick(ivec3{0, 4, 0}, &got), maskA);
    TV_CHECK(got == snapshotB);

    // Rewriting brick A from its own storage keeps its contents.
    tree.writeBrick(ivec3{0, 0, 0}, maskA, tree.attrs().data());
    got.clear();
    TV_CHECK_EQ(tree.readBrick(ivec3{0, 0, 0}, &got), maskA);
    TV_CHECK(got == snapshot);
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{48});
    TV_CHECK(tree.validate());
    expectAccounting(tree);
}

TV_TEST(TreeEraseHugeRegionsFast) {
    constexpr int32_t kIntMin = std::numeric_limits<int32_t>::min();
    constexpr int32_t kIntMax = std::numeric_limits<int32_t>::max();
    using Clock = std::chrono::steady_clock;
    const auto budget = std::chrono::seconds(1);

    VoxelTree tree(8);
    const int32_t n = tree.extent();
    Rng rng(0xE8A5);
    for (int i = 0; i < 40; ++i) {
        const ivec3 p = rng.point(0, n - 1);
        const VoxelAttr attr = rng.attr();
        tree.set(p, attr);
    }
    TV_REQUIRE(tree.stats().voxelCount > 0);

    const auto t0 = Clock::now();
    tree.eraseBox(ivec3{kIntMin, kIntMin, kIntMin}, ivec3{kIntMax, kIntMax, kIntMax});
    TV_CHECK(Clock::now() - t0 < budget);
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t{0});
    TV_CHECK_EQ(tree.stats().nodeCount, uint64_t{1});
    TV_CHECK(tree.validate());
    expectAccounting(tree);

    // A huge sphere over an empty tree selects nothing and costs nothing.
    VoxelTree empty(8);
    const auto t1 = Clock::now();
    empty.eraseSphere(vec3{0.0f, 0.0f, 0.0f}, 1e30f);
    empty.eraseSphere(vec3{1e6f, -3e5f, 2e6f}, 3.0e38f);
    TV_CHECK(Clock::now() - t1 < budget);
    TV_CHECK_EQ(empty.stats().voxelCount, uint64_t{0});
    TV_CHECK_EQ(empty.stats().nodeCount, uint64_t{1});
    TV_CHECK(empty.validate());

    // A sphere that covers the whole tree clears a populated tree.
    for (int i = 0; i < 40; ++i) {
        const ivec3 p = rng.point(0, n - 1);
        const VoxelAttr attr = rng.attr();
        empty.set(p, attr);
    }
    const auto t2 = Clock::now();
    empty.eraseSphere(vec3{static_cast<float>(n) / 2.0f}, 1e6f);
    TV_CHECK(Clock::now() - t2 < budget);
    TV_CHECK_EQ(empty.stats().voxelCount, uint64_t{0});
    TV_CHECK(empty.validate());
}

TV_TEST(TreeEraseLargeRegionsMatchModel) {
    Rng rng(0xB16E);
    VoxelTree tree(3);
    Model model(3);
    Fuzzer fuzzer(tree, model, rng);
    fuzzer.run(4000);
    TV_REQUIRE(!fuzzer.failed());
    const int32_t n = model.n();

    // Erases of regions spanning several levels of the tree, checked against the model.
    for (int round = 0; round < 12; ++round) {
        if (round % 2 == 0) {
            const ivec3 lo = rng.point(-8, n);
            const ivec3 hi = lo + rng.point(1, n);
            tree.eraseBox(lo, hi);
            forEachInBox(n, lo, hi, [&](ivec3 p) { model.set(p, std::nullopt); });
        } else {
            // Centres and radii in half units keep the reference arithmetic exact.
            const vec3 c{0.5f * static_cast<float>(rng.range(-2 * n, 2 * n)),
                         0.5f * static_cast<float>(rng.range(-2 * n, 2 * n)),
                         0.5f * static_cast<float>(rng.range(-2 * n, 2 * n))};
            const float r = 0.5f * static_cast<float>(rng.range(1, 4 * n));
            tree.eraseSphere(c, r);
            const double r2 = static_cast<double>(r) * static_cast<double>(r);
            const ivec3 lo{static_cast<int32_t>(std::floor(c.x - r)) - 1,
                           static_cast<int32_t>(std::floor(c.y - r)) - 1,
                           static_cast<int32_t>(std::floor(c.z - r)) - 1};
            const ivec3 hi{static_cast<int32_t>(std::ceil(c.x + r)) + 1,
                           static_cast<int32_t>(std::ceil(c.y + r)) + 1,
                           static_cast<int32_t>(std::ceil(c.z + r)) + 1};
            forEachInBox(n, lo, hi, [&](ivec3 p) {
                const double dx = (static_cast<double>(p.x) + 0.5) - static_cast<double>(c.x);
                const double dy = (static_cast<double>(p.y) + 0.5) - static_cast<double>(c.y);
                const double dz = (static_cast<double>(p.z) + 0.5) - static_cast<double>(c.z);
                if (dx * dx + dy * dy + dz * dz <= r2)
                    model.set(p, std::nullopt);
            });
        }
        TV_REQUIRE(tree.validate());
    }
    expectSameContents(tree, model);
    expectAccounting(tree);
}
