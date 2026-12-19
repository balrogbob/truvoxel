#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "core/math.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"
#include "world/noise.hpp"

namespace {

namespace tw = tv::world;
using tv::ivec3;
using tv::vec2;
using tv::vec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

bool inUnit(float v) {
    return v >= -1.0f && v <= 1.0f; // false for NaN
}

// Points spread over several lattice cells, away from integer coordinates.
vec2 sample2(int i, int j) {
    return vec2(static_cast<float>(i) * 0.37f - 30.0f, static_cast<float>(j) * 0.41f - 30.0f);
}

vec3 sample3(int i, int j, int k) {
    return vec3(static_cast<float>(i) * 0.37f - 30.0f, static_cast<float>(j) * 0.41f - 30.0f,
                static_cast<float>(k) * 0.29f - 30.0f);
}

bool isSurfaceMaterial(uint16_t m) {
    return m == static_cast<uint16_t>(tw::kGrass) || m == static_cast<uint16_t>(tw::kSnow) ||
           m == static_cast<uint16_t>(tw::kSand);
}

// Surface height of column (x, z) in voxels above minCorner.y, sampled at absolute (x, z)
// exactly as the generator does.
float expectedHeight(const tw::TerrainDesc& d, int x, int z) {
    const float inv = 1.0f / d.wavelength;
    const vec2 p = vec2(static_cast<float>(x), static_cast<float>(z)) * inv;
    return d.baseHeight + d.amplitude * tw::fbm2(p, d.octaves, d.seed);
}

// Normal the generator stores for column (x, z), before octahedral encoding.
vec3 expectedNormal(const tw::TerrainDesc& d, int x, int z) {
    const float dhdx = 0.5f * (expectedHeight(d, x + 1, z) - expectedHeight(d, x - 1, z));
    const float dhdz = 0.5f * (expectedHeight(d, x, z + 1) - expectedHeight(d, x, z - 1));
    return tv::normalize(vec3(-dhdx, 1.0f, -dhdz));
}

// Local y of the stored voxels of column (x, z): [lo, top], empty when lo > top. `surface`
// is the true top solid voxel (depth 0), which may lie above the region top.
struct StoredRange {
    int lo;
    int top;
    int surface;
};

StoredRange expectedRange(const tw::TerrainDesc& d, int x, int z) {
    const int regionTop = d.maxExclusive.y - d.minCorner.y - 1;
    const int surface = static_cast<int>(std::ceil(expectedHeight(d, x, z))) - 1;
    const int top = std::min(surface, regionTop);
    const int lo = d.shell == 0 ? 0 : std::max(0, top + 1 - static_cast<int>(d.shell));
    return StoredRange{lo, top, surface};
}

// Material of a stored voxel `depth` below the surface of a column of height h.
uint16_t expectedMaterial(const tw::TerrainDesc& d, float h, int depth) {
    if (h >= d.snowLine)
        return static_cast<uint16_t>(depth < 3 ? tw::kSnow : tw::kStone);
    if (h < d.sandLine)
        return static_cast<uint16_t>(depth < 3 ? tw::kSand : tw::kStone);
    if (depth == 0)
        return static_cast<uint16_t>(tw::kGrass);
    return static_cast<uint16_t>(depth < 3 ? tw::kDirt : tw::kStone);
}

} // namespace

TV_TEST(NoiseHash32Avalanche) {
    // Flipping one input bit should flip about half of the 32 output bits on average.
    uint64_t total = 0;
    uint64_t samples = 0;
    for (uint32_t i = 0; i < 4096; ++i) {
        const uint32_t base = i * 0x9e3779b9u;
        for (uint32_t bit = 0; bit < 32; ++bit) {
            const uint32_t flipped = base ^ (uint32_t{1} << bit);
            total += static_cast<uint64_t>(std::popcount(tw::hash32(base) ^ tw::hash32(flipped)));
            ++samples;
        }
    }
    const double average = static_cast<double>(total) / static_cast<double>(samples);
    TV_CHECK(average >= 12.0 && average <= 20.0);
    TV_CHECK(tw::hash32(0) != tw::hash32(1));
}

TV_TEST(NoiseGoldenValues) {
    // Bit-exact integer hashes, near-exact floats: catches any change of the noise definition and,
    // on a platform that contracts to FMA, a divergence from the reference platform.
    TV_CHECK_EQ(tw::hash32(1u), 0x688990c0u);
    TV_CHECK_EQ(tw::hash32(0xdeadbeefu), 0xe628c683u);
    TV_CHECK_EQ(tw::hash3(1, 2, 3, 4u), 0x5028aab9u);
    TV_CHECK_EQ(tw::hash3(-1, -2, -3, 0u), 0x60ab64e9u);
    const vec2 p(1.3f, -2.7f);
    const vec3 q(1.3f, -2.7f, 0.6f);
    TV_CHECK(std::fabs(tw::valueNoise2(p, 42) - (-0.423811316f)) < 1e-5f);
    TV_CHECK(std::fabs(tw::gradientNoise2(p, 42) - 0.227242276f) < 1e-5f);
    TV_CHECK(std::fabs(tw::gradientNoise3(q, 42) - 0.221589148f) < 1e-5f);
    // Octave i uses seed ^ hash32(i): these goldens pin that per-octave seeding.
    TV_CHECK(std::fabs(tw::fbm2(p, 5, 42) - 0.00873888936f) < 1e-6f);
    TV_CHECK(std::fabs(tw::fbm3(q, 4, 42) - 0.169576868f) < 1e-6f);
}

TV_TEST(NoiseDeterministic) {
    const vec2 p(1.3f, -2.7f);
    const vec3 q(1.3f, -2.7f, 0.6f);
    TV_CHECK_EQ(tw::valueNoise2(p, 42), tw::valueNoise2(p, 42));
    TV_CHECK_EQ(tw::gradientNoise2(p, 42), tw::gradientNoise2(p, 42));
    TV_CHECK_EQ(tw::gradientNoise3(q, 42), tw::gradientNoise3(q, 42));
    TV_CHECK_EQ(tw::fbm2(p, 5, 42), tw::fbm2(p, 5, 42));
    TV_CHECK_EQ(tw::fbm3(q, 4, 42), tw::fbm3(q, 4, 42));
    TV_CHECK_EQ(tw::hash3(3, -4, 5, 9u), tw::hash3(3, -4, 5, 9u));
}

TV_TEST(NoiseSeedsDiffer) {
    int valueDiff = 0;
    int gradientDiff = 0;
    int gradient3Diff = 0;
    int fbmDiff = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            const vec2 p = sample2(i, j);
            const vec3 q = sample3(i, j, i + j);
            valueDiff += tw::valueNoise2(p, 1) != tw::valueNoise2(p, 2) ? 1 : 0;
            gradientDiff += tw::gradientNoise2(p, 1) != tw::gradientNoise2(p, 2) ? 1 : 0;
            gradient3Diff += tw::gradientNoise3(q, 1) != tw::gradientNoise3(q, 2) ? 1 : 0;
            fbmDiff += tw::fbm2(p, 4, 1) != tw::fbm2(p, 4, 2) ? 1 : 0;
        }
    }
    TV_CHECK(valueDiff > 200);
    TV_CHECK(gradientDiff > 200);
    TV_CHECK(gradient3Diff > 200);
    TV_CHECK(fbmDiff > 200);
    TV_CHECK(tw::hash3(1, 2, 3, 4u) != tw::hash3(1, 2, 3, 5u));
}

TV_TEST(NoiseRanges) {
    const uint32_t seeds[] = {0u, 1u, 7u, 12345u, 0xffffffffu};
    int bad = 0;
    for (const uint32_t seed : seeds) {
        for (int i = 0; i < 200; ++i) {
            for (int j = 0; j < 200; ++j) {
                const vec2 p = sample2(i, j);
                bad += inUnit(tw::valueNoise2(p, seed)) ? 0 : 1;
                bad += inUnit(tw::gradientNoise2(p, seed)) ? 0 : 1;
                bad += inUnit(tw::fbm2(p, 6, seed)) ? 0 : 1;
                bad += inUnit(tw::fbm2(p * 1000.0f, 3, seed, 2.5f, 0.6f)) ? 0 : 1;
            }
        }
        for (int i = 0; i < 40; ++i) {
            for (int j = 0; j < 40; ++j) {
                for (int k = 0; k < 10; ++k) {
                    const vec3 q = sample3(i, j, k);
                    bad += inUnit(tw::gradientNoise3(q, seed)) ? 0 : 1;
                    bad += inUnit(tw::fbm3(q, 4, seed)) ? 0 : 1;
                }
            }
        }
    }
    TV_CHECK_EQ(bad, 0);
    // Zero octaves has no contribution.
    TV_CHECK_EQ(tw::fbm2(vec2(1.0f, 2.0f), 0, 3u), 0.0f);
    TV_CHECK_EQ(tw::fbm3(vec3(1.0f, 2.0f, 3.0f), 0, 3u), 0.0f);
}

TV_TEST(NoiseInputsAreClamped) {
    // Huge and non-finite inputs are clamped to +-2^30 per component (NaN to 0): results stay
    // finite and in range, NaN behaves like the origin, and beyond 2^30 the input is saturated.
    const float big = 3.0e38f;
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    TV_CHECK(inUnit(tw::valueNoise2(vec2(big, -big), 3)));
    TV_CHECK(inUnit(tw::gradientNoise2(vec2(inf, -inf), 3)));
    TV_CHECK(inUnit(tw::gradientNoise3(vec3(big, inf, -big), 3)));
    TV_CHECK(inUnit(tw::fbm2(vec2(big, big), 5, 3)));
    TV_CHECK(inUnit(tw::fbm3(vec3(nan, inf, 0.0f), 4, 3)));
    TV_CHECK_EQ(tw::gradientNoise2(vec2(nan, nan), 3), tw::gradientNoise2(vec2(0.0f, 0.0f), 3));
    TV_CHECK_EQ(tw::fbm2(vec2(nan, 1.0f), 5, 3), tw::fbm2(vec2(0.0f, 1.0f), 5, 3));
    TV_CHECK_EQ(tw::gradientNoise2(vec2(big, 0.0f), 3), tw::gradientNoise2(vec2(2.0e9f, 0.0f), 3));
}

TV_TEST(NoiseContinuity) {
    // A small step in the input gives a small change in the output.
    const float eps = 1e-4f;
    int bad = 0;
    for (int i = 0; i < 120; ++i) {
        for (int j = 0; j < 120; ++j) {
            const vec2 p = sample2(i, j);
            const vec2 pe(p.x + eps, p.y + eps);
            bad += std::fabs(tw::valueNoise2(pe, 5) - tw::valueNoise2(p, 5)) < 0.01f ? 0 : 1;
            bad += std::fabs(tw::gradientNoise2(pe, 5) - tw::gradientNoise2(p, 5)) < 0.01f ? 0 : 1;
            bad += std::fabs(tw::fbm2(pe, 5, 5) - tw::fbm2(p, 5, 5)) < 0.01f ? 0 : 1;
        }
    }
    for (int i = 0; i < 30; ++i) {
        for (int j = 0; j < 30; ++j) {
            for (int k = 0; k < 10; ++k) {
                const vec3 q = sample3(i, j, k);
                const vec3 qe(q.x + eps, q.y - eps, q.z + eps);
                bad += std::fabs(tw::gradientNoise3(qe, 5) - tw::gradientNoise3(q, 5)) < 0.01f ? 0 : 1;
                bad += std::fabs(tw::fbm3(qe, 4, 5) - tw::fbm3(q, 4, 5)) < 0.01f ? 0 : 1;
            }
        }
    }
    TV_CHECK_EQ(bad, 0);
}

TV_TEST(GenRandomDensity) {
    VoxelTree tree(3); // extent 64
    tw::generateRandom(tree, ivec3(0, 0, 0), ivec3(64, 64, 64), 0.3f, 7u);
    TV_CHECK(tree.validate());
    const double expected = 0.3 * 64.0 * 64.0 * 64.0;
    const double count = static_cast<double>(tree.stats().voxelCount);
    TV_CHECK(std::fabs(count - expected) <= 0.05 * expected);

    // Materials are in 1..6.
    bool materialsOk = true;
    for (int x = 0; x < 64; x += 3) {
        for (int y = 0; y < 64; y += 3) {
            const auto a = tree.get(ivec3(x, y, 17));
            if (a && (a->material < 1 || a->material > 6))
                materialsOk = false;
        }
    }
    TV_CHECK(materialsOk);
}

TV_TEST(GenRandomStaysInRegion) {
    VoxelTree tree(4); // extent 256
    tw::generateRandom(tree, ivec3(16, 16, 16), ivec3(48, 48, 48), 0.5f, 3u);
    TV_CHECK(tree.validate());
    TV_CHECK(tree.stats().voxelCount > 0);
    TV_CHECK(tree.stats().voxelCount <= 32u * 32u * 32u);
    bool outsideEmpty = true;
    for (int x = 0; x < 256; x += 5) {
        for (int y = 0; y < 256; y += 5) {
            for (int z = 0; z < 256; z += 5) {
                const bool inside = x >= 16 && x < 48 && y >= 16 && y < 48 && z >= 16 && z < 48;
                if (!inside && tree.get(ivec3(x, y, z)).has_value())
                    outsideEmpty = false;
            }
        }
    }
    TV_CHECK(outsideEmpty);
}

TV_TEST(GenRandomPreservesVoxelsOutsideRegion) {
    // The region is not brick aligned, so bricks straddle its border.
    VoxelTree tree(3); // extent 64
    tree.fillBox(ivec3(0, 0, 0), ivec3(64, 64, 64), VoxelAttr{static_cast<uint16_t>(tw::kStone), 0});
    tw::generateRandom(tree, ivec3(6, 6, 6), ivec3(22, 22, 22), 0.0f, 1u);
    TV_CHECK(tree.validate());
    const uint64_t expected = 64u * 64u * 64u - 16u * 16u * 16u;
    TV_CHECK_EQ(tree.stats().voxelCount, expected);
    TV_CHECK(tree.get(ivec3(5, 5, 5)).has_value());
    TV_CHECK(tree.get(ivec3(22, 30, 30)).has_value());
    TV_CHECK(!tree.get(ivec3(10, 10, 10)).has_value());
}

TV_TEST(GenSpheresCreatesVoxels) {
    VoxelTree tree(3); // extent 64
    tw::generateSpheres(tree, ivec3(0, 0, 0), ivec3(64, 64, 64), 10, 2.0f, 4.0f, 11u);
    TV_CHECK(tree.validate());
    TV_CHECK(tree.stats().voxelCount > 0);
    TV_CHECK(tree.stats().voxelCount < 10u * 300u);
}

TV_TEST(GenSpheresVolumeAndMaterials) {
    // Equal radii: the voxel count matches the sphere volume.
    VoxelTree tree(5);
    tw::generateSpheres(tree, ivec3(256, 256, 256), ivec3(768, 768, 768), 1, 6.0f, 6.0f, 3u);
    const double expected = 4.0 / 3.0 * 3.14159265 * 216.0;
    TV_CHECK(std::fabs(static_cast<double>(tree.stats().voxelCount) - expected) < 0.05 * expected);

    // Radii drawn from [5, 7]: the voxel count lies between the smallest and largest volume.
    VoxelTree ranged(5);
    tw::generateSpheres(ranged, ivec3(256, 256, 256), ivec3(768, 768, 768), 1, 5.0f, 7.0f, 3u);
    const double volume5 = 4.0 / 3.0 * 3.14159265 * 125.0;
    const double volume7 = 4.0 / 3.0 * 3.14159265 * 343.0;
    const double count = static_cast<double>(ranged.stats().voxelCount);
    TV_CHECK(count >= 0.95 * volume5 && count <= 1.05 * volume7);

    // Three spheres with radii in [4, 8] centred in [256, 288)^3 (sphere centres are known to
    // lie there, so the scan below covers them): materials cycle stone, dirt, sand.
    VoxelTree three(5);
    tw::generateSpheres(three, ivec3(256, 256, 256), ivec3(288, 288, 288), 3, 4.0f, 8.0f, 3u);
    bool stone = false;
    bool dirt = false;
    bool sand = false;
    for (int x = 240; x < 304; ++x)
        for (int y = 240; y < 304; ++y)
            for (int z = 240; z < 304; ++z)
                if (const auto a = three.get(ivec3(x, y, z))) {
                    stone |= a->material == static_cast<uint16_t>(tw::kStone);
                    dirt |= a->material == static_cast<uint16_t>(tw::kDirt);
                    sand |= a->material == static_cast<uint16_t>(tw::kSand);
                }
    TV_CHECK(stone && dirt && sand);
}

TV_TEST(GenBlobsMatchesNoiseFormula) {
    VoxelTree tree(3);
    tw::generateBlobs(tree, ivec3(0, 0, 0), ivec3(64, 64, 64), 16.0f, 0.2f, 9u);
    int bad = 0;
    int solidSamples = 0;
    ivec3 firstSolid(-1, -1, -1);
    for (int x = 0; x < 64; x += 3)
        for (int y = 0; y < 64; y += 3)
            for (int z = 0; z < 64; z += 3) {
                const vec3 q = (vec3(ivec3(x, y, z)) + vec3(0.5f)) / 16.0f;
                const bool solid = tw::fbm3(q, 4, 9u) > 0.2f;
                const auto a = tree.get(ivec3(x, y, z));
                if (solid != a.has_value())
                    ++bad;
                if (solid) {
                    ++solidSamples;
                    if (firstSolid.x < 0)
                        firstSolid = ivec3(x, y, z);
                }
            }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK(solidSamples > 0);

    // A point known to be solid must hold stone with no stored normal.
    TV_REQUIRE(firstSolid.x >= 0);
    const auto a = tree.get(firstSolid);
    TV_REQUIRE(a.has_value());
    TV_CHECK_EQ(a->material, static_cast<uint16_t>(tw::kStone));
    TV_CHECK_EQ(a->normal, uint16_t{0});
}

TV_TEST(GenBlobsFractionBetweenEmptyAndFull) {
    VoxelTree tree(3); // extent 64
    tw::generateBlobs(tree, ivec3(0, 0, 0), ivec3(32, 32, 32), 8.0f, 0.1f, 9u);
    TV_CHECK(tree.validate());
    const uint64_t count = tree.stats().voxelCount;
    TV_CHECK(count > 0);
    TV_CHECK(count < 32u * 32u * 32u);
    const auto a = tree.get(ivec3(3, 4, 5));
    if (a)
        TV_CHECK_EQ(a->material, static_cast<uint16_t>(tw::kStone));
}

TV_TEST(GenTerrainColumnsAreSolidFromBottom) {
    tw::TerrainDesc desc;
    desc.minCorner = ivec3(0, 0, 0);
    desc.maxExclusive = ivec3(64, 112, 64);
    desc.shell = 0;
    VoxelTree tree(4); // extent 256
    tw::generateTerrain(tree, desc);
    TV_CHECK(tree.validate());

    int gaps = 0;
    int badSurface = 0;
    int missingNormals = 0;
    for (int x = 0; x < 64; ++x) {
        for (int z = 0; z < 64; ++z) {
            int top = -1;
            bool seenAir = false;
            for (int y = 0; y < 112; ++y) {
                const auto a = tree.get(ivec3(x, y, z));
                if (a) {
                    if (seenAir)
                        ++gaps;
                    top = y;
                } else {
                    seenAir = true;
                }
            }
            TV_CHECK(top >= 0);
            if (top < 0)
                continue;
            const auto surface = tree.get(ivec3(x, top, z));
            if (!surface || !isSurfaceMaterial(surface->material))
                ++badSurface;
            else if (surface->normal == 0)
                ++missingNormals;
        }
    }
    TV_CHECK_EQ(gaps, 0);
    TV_CHECK_EQ(badSurface, 0);
    TV_CHECK_EQ(missingNormals, 0);
}

TV_TEST(GenTerrainShellStoresOnlySurface) {
    tw::TerrainDesc desc;
    desc.minCorner = ivec3(0, 0, 0);
    desc.maxExclusive = ivec3(64, 112, 64);
    desc.shell = 4;
    VoxelTree tree(4);
    tw::generateTerrain(tree, desc);
    TV_CHECK(tree.validate());

    // Each column keeps exactly min(shell, top + 1) voxels, the ones just below the surface.
    int wrongCounts = 0;
    for (int x = 0; x < 64; ++x) {
        for (int z = 0; z < 64; ++z) {
            int top = -1;
            int count = 0;
            for (int y = 0; y < 112; ++y) {
                if (tree.get(ivec3(x, y, z))) {
                    top = y;
                    ++count;
                }
            }
            if (count != std::min(4, top + 1))
                ++wrongCounts;
        }
    }
    TV_CHECK_EQ(wrongCounts, 0);
}

TV_TEST(GenTerrainMatchesNoiseFormulaAndNormals) {
    // Non-cube region: minCorner.y = 40, so heights are relative to y = 40.
    tw::TerrainDesc d;
    d.minCorner = ivec3(0, 40, 0);
    d.maxExclusive = ivec3(64, 200, 64);
    d.seed = 5;
    d.shell = 4;
    VoxelTree tree(4);
    tw::generateTerrain(tree, d);
    TV_CHECK(tree.validate());
    int bad = 0;
    int badNormal = 0;
    int badMaterial = 0;
    for (int x = 1; x < 63; x += 3) {
        for (int z = 1; z < 63; z += 3) {
            const float h = expectedHeight(d, x, z);
            const int top = d.minCorner.y + static_cast<int>(std::ceil(h)) - 1;
            if (!tree.isSolid(ivec3(x, top, z)) || tree.isSolid(ivec3(x, top + 1, z)) ||
                tree.isSolid(ivec3(x, top - 4, z)))
                ++bad;
            const auto s = tree.get(ivec3(x, top, z));
            if (!s)
                continue;
            const vec3 n = expectedNormal(d, x, z);
            if (tv::length(tv::voxel::decodeNormal(s->normal) - n) > 0.03f)
                ++badNormal;
            // Top four voxels: snow/sand/grass/dirt/stone by band and depth.
            for (int depth = 0; depth < 4; ++depth) {
                const auto a = tree.get(ivec3(x, top - depth, z));
                if (!a || a->material != expectedMaterial(d, h, depth))
                    ++badMaterial;
            }
        }
    }
    TV_CHECK_EQ(bad, 0);
    TV_CHECK_EQ(badNormal, 0);
    TV_CHECK_EQ(badMaterial, 0);
}

TV_TEST(GenTerrainSnowAndSand) {
    // Default description: heights 8..88 with snowLine 60 and sandLine 36, so all three
    // surface kinds appear over 256 x 256 columns.
    tw::TerrainDesc d;
    d.maxExclusive = ivec3(256, 128, 256);
    VoxelTree tree(4);
    tw::generateTerrain(tree, d);
    int grass = 0;
    int snow = 0;
    int sand = 0;
    for (int x = 0; x < 256; ++x)
        for (int z = 0; z < 256; ++z)
            for (int y = 127; y >= 0; --y)
                if (const auto a = tree.get(ivec3(x, y, z))) {
                    grass += a->material == static_cast<uint16_t>(tw::kGrass) ? 1 : 0;
                    snow += a->material == static_cast<uint16_t>(tw::kSnow) ? 1 : 0;
                    sand += a->material == static_cast<uint16_t>(tw::kSand) ? 1 : 0;
                    break;
                }
    TV_CHECK(grass > 0);
    TV_CHECK(snow > 0);
    TV_CHECK(sand > 0);
}

TV_TEST(GenTerrainShellCutAtRegionTop) {
    // Heights 70..90 all reach past the 64-voxel region top, so every column is cut there and
    // stores exactly its top `shell` voxels inside the region: local y 60..63.
    tw::TerrainDesc d;
    d.maxExclusive = ivec3(64, 64, 64);
    d.baseHeight = 80.0f;
    d.amplitude = 10.0f;
    d.shell = 4;
    VoxelTree tree(4);
    tw::generateTerrain(tree, d);
    TV_CHECK(tree.validate());
    int wrong = 0;
    for (int x = 0; x < 64; ++x) {
        for (int z = 0; z < 64; ++z) {
            int count = 0;
            for (int y = 0; y < 64; ++y)
                count += tree.get(ivec3(x, y, z)) ? 1 : 0;
            bool topFour = true;
            for (int y = 60; y < 64; ++y)
                topFour = topFour && tree.isSolid(ivec3(x, y, z));
            if (count != 4 || !topFour)
                ++wrong;
        }
    }
    TV_CHECK_EQ(wrong, 0);
}

TV_TEST(GenTerrainReplacesOnlyItsRegion) {
    // Inside the region the terrain replaces whatever was there (above the terrain included);
    // outside the region the old voxels stay.
    VoxelTree tree(4); // extent 256
    tree.fillBox(ivec3(0, 0, 0), ivec3(128, 128, 128), VoxelAttr{static_cast<uint16_t>(tw::kStone), 0});
    tw::TerrainDesc d;
    d.maxExclusive = ivec3(64, 64, 64);
    d.baseHeight = 10.0f;
    d.amplitude = 4.0f; // heights 6..14
    d.shell = 2;
    tw::generateTerrain(tree, d);
    // 2 voxels per column inside the region, and the untouched 128^3 minus the region outside.
    const uint64_t expected = (128u * 128u * 128u - 64u * 64u * 64u) + 64u * 64u * 2u;
    TV_CHECK_EQ(tree.stats().voxelCount, expected);
    TV_CHECK(!tree.isSolid(ivec3(10, 40, 10)));
    TV_CHECK(tree.isSolid(ivec3(100, 5, 100)));
}

TV_TEST(GenTerrainTiledMatchesFormula) {
    // 600 x 64 x 300 spans several 256-column tiles; the minimum corner is not brick aligned,
    // and columns near the top of the region are cut there.
    tw::TerrainDesc d;
    d.minCorner = ivec3(5, 7, 3);
    d.maxExclusive = ivec3(605, 71, 303);
    d.baseHeight = 40.0f;
    d.amplitude = 30.0f;
    d.seed = 21u;
    d.shell = 4;
    VoxelTree tree(5); // extent 1024
    tw::generateTerrain(tree, d);
    TV_CHECK(tree.validate());

    uint64_t expectedCount = 0;
    for (int x = 5; x < 605; ++x) {
        for (int z = 3; z < 303; ++z) {
            const StoredRange r = expectedRange(d, x, z);
            if (r.top >= r.lo)
                expectedCount += static_cast<uint64_t>(r.top - r.lo + 1);
        }
    }
    TV_CHECK_EQ(tree.stats().voxelCount, expectedCount);

    int badSurface = 0;
    int badMaterial = 0;
    int badNormal = 0;
    const auto checkColumn = [&](int x, int z) {
        const float h = expectedHeight(d, x, z);
        const StoredRange r = expectedRange(d, x, z);
        for (int local = r.lo; local <= r.top; ++local) {
            const auto a = tree.get(ivec3(x, d.minCorner.y + local, z));
            if (!a) {
                ++badMaterial;
                continue;
            }
            if (a->material != expectedMaterial(d, h, r.surface - local))
                ++badMaterial;
            if (local == r.top) {
                if (tv::length(tv::voxel::decodeNormal(a->normal) - expectedNormal(d, x, z)) > 0.03f)
                    ++badNormal;
                if (!isSurfaceMaterial(a->material))
                    ++badSurface;
            }
        }
        if (tree.isSolid(ivec3(x, d.minCorner.y + r.top + 1, z)))
            ++badSurface;
    };
    // Columns on both sides of the tile seams (absolute x, z at multiples of 256) and a sweep.
    const int seamX[] = {5, 6, 254, 255, 256, 257, 258, 511, 512, 513, 604};
    const int seamZ[] = {3, 4, 254, 255, 256, 257, 302};
    for (const int x : seamX)
        for (const int z : seamZ)
            checkColumn(x, z);
    for (int x = 5; x < 605; x += 29)
        for (int z = 3; z < 303; z += 31)
            checkColumn(x, z);
    TV_CHECK_EQ(badSurface, 0);
    TV_CHECK_EQ(badMaterial, 0);
    TV_CHECK_EQ(badNormal, 0);
}

TV_TEST(GenTerrainLargeIsBounded) {
    // A 1024 x 128 x 1024 region (16 tiles) in a rootLevel 6 tree. Sized for -O0 runtime (about
    // 2 s here; 2048^2 takes about 7 s at -O0, since each column costs one fbm2 call). Every
    // column stores 1 or 2 voxels (shell 2, heights 8..88).
    tw::TerrainDesc d;
    d.maxExclusive = ivec3(1024, 128, 1024);
    d.shell = 2;
    VoxelTree tree(6);
    // No wall-clock assertion (flaky on loaded CI runners); ctest's timeout catches hangs.
    tw::generateTerrain(tree, d);
    const uint64_t columns = 1024u * 1024u;
    const uint64_t count = tree.stats().voxelCount;
    TV_CHECK(count >= columns);
    TV_CHECK(count <= 2u * columns);
}

TV_TEST(GenTerrainDeterministic) {
    tw::TerrainDesc desc;
    desc.minCorner = ivec3(0, 0, 0);
    desc.maxExclusive = ivec3(96, 112, 96);
    desc.seed = 77;
    VoxelTree a(4);
    VoxelTree b(4);
    tw::generateTerrain(a, desc);
    tw::generateTerrain(b, desc);
    TV_CHECK(a.validate());
    TV_CHECK(b.validate());
    TV_CHECK_EQ(a.stats().voxelCount, b.stats().voxelCount);
    bool same = true;
    for (int x = 0; x < 96; x += 5) {
        for (int y = 0; y < 112; y += 3) {
            for (int z = 0; z < 96; z += 5) {
                if (a.get(ivec3(x, y, z)) != b.get(ivec3(x, y, z)))
                    same = false;
            }
        }
    }
    TV_CHECK(same);
}
