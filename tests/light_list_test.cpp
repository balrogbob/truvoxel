// Tests for the emissive light list (render/light_list): exposed-face filter, DFS order.
#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"
#include "render/light_list.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace {

using tv::GpuMaterial;
using tv::kMaxMaterials;
using tv::LightList;
using tv::ivec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

constexpr uint16_t kStone = 1;  // not emissive
constexpr uint16_t kLamp = 2;   // emissive (luminance 1)
constexpr uint16_t kLampRed = 3; // emissive, a different power

std::array<GpuMaterial, kMaxMaterials> makeMaterials() {
    std::array<GpuMaterial, kMaxMaterials> m{};
    m[kStone].albedo = tv::vec3(0.5f);
    m[kLamp].emission = tv::vec3(1.0f);
    m[kLampRed].emission = tv::vec3(2.0f, 0.0f, 0.0f);
    return m;
}

LightList build(const VoxelTree& tree) {
    const auto materials = makeMaterials();
    return tv::buildLightList(tree, std::span<const GpuMaterial, kMaxMaterials>(materials));
}

VoxelAttr attr(uint16_t material) {
    VoxelAttr a;
    a.material = material;
    return a;
}

// Decoded light entry: voxel coordinates and material.
struct Entry {
    int32_t x, y, z;
    uint32_t material;
    bool operator==(const Entry&) const = default;
};

Entry decode(const tv::GpuLight& l) {
    Entry e;
    e.x = static_cast<int32_t>(l.voxelXY & 0xffffu);
    e.y = static_cast<int32_t>(l.voxelXY >> 16);
    e.z = static_cast<int32_t>(l.voxelZMat & 0xffffu);
    e.material = l.voxelZMat >> 16;
    return e;
}

// Child index of voxel p at the node of size 4^k (digits base 4, bit order x + 4y + 16z).
uint64_t childDigit(ivec3 p, uint32_t k) {
    const int32_t shift = static_cast<int32_t>(2 * (k - 1));
    const uint64_t dx = static_cast<uint64_t>((p.x >> shift) & 3);
    const uint64_t dy = static_cast<uint64_t>((p.y >> shift) & 3);
    const uint64_t dz = static_cast<uint64_t>((p.z >> shift) & 3);
    return dx + 4 * dy + 16 * dz;
}

// Sort key of voxel p: its child indices from the root down. Ordering by this key is the
// depth-first order of the tree.
uint64_t dfsKey(ivec3 p, uint32_t rootLevel) {
    uint64_t key = 0;
    for (uint32_t k = rootLevel; k >= 1; --k)
        key = key * 64 + childDigit(p, k);
    return key;
}

TV_TEST(LightListSolidBlockKeepsSurface) {
    VoxelTree tree(1); // extent 4
    tree.fillBox(ivec3(0), ivec3(4), attr(kLamp));
    const LightList list = build(tree);
    TV_CHECK_EQ(list.lights.size(), size_t{56});
    TV_CHECK(list.totalPower == 56.0f);
    // The interior voxel (1,1,1) has all six neighbours solid; it must not be listed.
    for (const tv::GpuLight& l : list.lights) {
        const Entry e = decode(l);
        TV_CHECK(e.x == 0 || e.x == 3 || e.y == 0 || e.y == 3 || e.z == 0 || e.z == 3);
    }
}

TV_TEST(LightListBoundaryCountsAsExposed) {
    // A lone emitter at the tree's corner: every neighbour inside the tree is empty, and the
    // outside neighbours count as exposed too.
    VoxelTree tree(2); // extent 16
    tree.set(ivec3(0, 0, 0), attr(kLamp));
    TV_CHECK_EQ(build(tree).lights.size(), size_t{1});

    // Emitter on the boundary face x = 0 of a stone block.
    VoxelTree wall(2);
    wall.fillBox(ivec3(0, 4, 4), ivec3(4, 8, 8), attr(kStone));
    wall.set(ivec3(0, 5, 5), attr(kLamp)); // on the x = 0 face, stone on its other five sides
    const LightList list = build(wall);
    TV_CHECK_EQ(list.lights.size(), size_t{1});
    if (!list.lights.empty()) {
        const Entry e = decode(list.lights[0]);
        TV_CHECK(e.x == 0 && e.y == 5 && e.z == 5);
    }
}

TV_TEST(LightListEnclosedEmitterExcluded) {
    // Emitter at (5,5,5) with stone on all six face neighbours: buried, not listed.
    VoxelTree tree(2);
    tree.fillBox(ivec3(4, 4, 4), ivec3(7, 7, 7), attr(kStone));
    tree.set(ivec3(5, 5, 5), attr(kLamp));
    const LightList list = build(tree);
    TV_CHECK(list.lights.empty());
    TV_CHECK(list.totalPower == 0.0f);

    // One neighbour removed: the emitter is exposed again.
    tree.erase(ivec3(6, 5, 5));
    const LightList openList = build(tree);
    TV_CHECK_EQ(openList.lights.size(), size_t{1});
}

TV_TEST(LightListDfsOrderMatchesBruteForce) {
    constexpr uint32_t kRoot = 3; // extent 64
    constexpr int32_t kExtent = 64;
    VoxelTree tree(kRoot);
    std::mt19937 rng(12345u);
    std::uniform_int_distribution<int32_t> coord(0, kExtent - 1);
    std::uniform_int_distribution<int> pick(0, 9);
    // Random solids, about 40% of the cube, with materials stone, lamp and red lamp.
    for (int i = 0; i < 120000; ++i) {
        const ivec3 p(coord(rng), coord(rng), coord(rng));
        const int m = pick(rng);
        if (m < 4)
            tree.set(p, attr(kStone));
        else if (m < 8)
            tree.set(p, attr(kLamp));
        else
            tree.set(p, attr(kLampRed));
    }

    // Independent expectation: brute-force scan, exposure by six neighbour probes, sorted by
    // the child-index key.
    struct Expect {
        uint64_t key;
        Entry entry;
    };
    std::vector<Expect> expect;
    const auto materials = makeMaterials();
    for (int32_t z = 0; z < kExtent; ++z)
        for (int32_t y = 0; y < kExtent; ++y)
            for (int32_t x = 0; x < kExtent; ++x) {
                const ivec3 p(x, y, z);
                const auto a = tree.get(p);
                if (!a || materials[a->material].emission.x + materials[a->material].emission.y +
                                  materials[a->material].emission.z <= 0.0f)
                    continue;
                bool exposed = false;
                const ivec3 dirs[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                                       {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
                for (const ivec3& d : dirs) {
                    const ivec3 q = p + d;
                    if (!tree.contains(q) || !tree.get(q))
                        exposed = true;
                }
                if (!exposed)
                    continue;
                expect.push_back(Expect{dfsKey(p, kRoot), Entry{x, y, z, a->material}});
            }
    std::sort(expect.begin(), expect.end(),
              [](const Expect& a, const Expect& b) { return a.key < b.key; });

    const LightList list = build(tree);
    TV_CHECK_EQ(list.lights.size(), expect.size());
    TV_CHECK(!expect.empty());
    const size_t n = std::min(list.lights.size(), expect.size());
    for (size_t i = 0; i < n; ++i) {
        const Entry got = decode(list.lights[i]);
        if (!(got == expect[i].entry)) {
            TV_CHECK(got == expect[i].entry);
            break;
        }
        // Alias table entries are valid.
        TV_CHECK(list.lights[i].aliasProb >= 0.0f && list.lights[i].aliasProb <= 1.0f);
        TV_CHECK(list.lights[i].aliasIndex < list.lights.size());
    }
}

} // namespace
