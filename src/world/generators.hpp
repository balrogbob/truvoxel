#pragma once
// Procedural content for tests, benchmarks and the M3 demo scene. All generators are
// deterministic (bit-identical across platforms, see noise.hpp) and write brick by brick
// through VoxelTree::buildRegion / writeBrick / fillSphere. Regions are clipped to the tree;
// voxels outside the requested region (but inside a boundary brick) keep their contents.
#include <cstdint>

#include "core/math.hpp"
#include "voxel/format.hpp"

namespace tv::voxel {
class VoxelTree;
}

namespace tv::world {

enum Material : uint16_t { kGrass = 1, kDirt = 2, kStone = 3, kSand = 4, kSnow = 5, kWater = 6, kLamp = 7,
                          kRed = 8, kGreen = 9, kWhite = 10, kFurnace = 11,
                          kLampBlue = 12, kLampDim = 13 };

struct TerrainDesc {
    ivec3 minCorner{0, 0, 0};     // region in voxels (y is up)
    ivec3 maxExclusive{256, 128, 256};
    float baseHeight = 48.0f;     // voxels above minCorner.y
    float amplitude = 40.0f;      // voxels; height = baseHeight + amplitude * fbm2(...). With 5
                                  // octaves fbm2 rarely leaves [-0.6, 0.6], so this is nominal.
    float wavelength = 256.0f;    // voxels per base noise period
    uint32_t octaves = 5;
    uint32_t seed = 1;
    // Only the top `shell` voxels of each column are stored (depth 0..shell-1; surface-only
    // storage, docs/PLAN.md §2.2); 0 = fill solid down to minCorner.y. Columns whose surface
    // lies above the region top are cut at the region top (the top `shell` voxels inside the
    // region are stored).
    uint32_t shell = 4;
    // Material bands by height relative to the region: a column whose height h satisfies
    // h >= snowLine gets snow, h < sandLine gets sand, in its top 3 voxels; otherwise depth 0
    // is grass, depth 1-2 dirt, deeper stone. Heights in voxels above minCorner.y.
    float snowLine = 60.0f;
    float sandLine = 36.0f;
    bool storeNormals = true;     // heightfield-gradient normal normalize(-dh/dx, 1, -dh/dz),
                                  // octahedral-encoded, same for every voxel of a column
    // M12: the tree holds the world shifted by -origin: world voxel p is written at tree
    // position p - origin (clipped to the tree). minCorner/maxExclusive, heights, noise and
    // material bands are all in world coordinates, so generating a region chunk by chunk
    // (origin = chunkMin, region clipped to the chunk) writes exactly the voxels a single
    // generation of the whole region writes.
    ivec3 origin{0, 0, 0};
    // M12: steep slopes: a column also stores the voxels down to (and including) the
    // surface height of its lowest 4-neighbour (columns outside the region count as their
    // own height), so the side walls of steep steps have no holes. false = `shell` only.
    bool watertight = false;
};
// Heightfield terrain: column (x,z) is solid for y - minCorner.y < height(x,z). Replaces the
// region's previous contents (voxels in the region that are not terrain are erased). Material
// depth is measured from the true surface, so a column cut at the region top shows its
// deeper material there. Memory is
// bounded independent of region size: heights are cached per tile of columns, and bricks of
// a tile that lie entirely above the tile's maximum height (or below its minimum - shell) are
// skipped without evaluating voxels.
void generateTerrain(voxel::VoxelTree& tree, const TerrainDesc& desc);
// M12 (streaming): generateTerrain restricted to writing the world voxels inside
// [windowMin, windowMax) (world coordinates; the region, watertight neighbours and heights are
// still the whole desc's, so windows of a region together write what one generateTerrain does).
void generateTerrainWindow(voxel::VoxelTree& tree, const TerrainDesc& desc, ivec3 windowMin,
                           ivec3 windowMax);
// M12: the y range [lowY, highY] (world voxels) of every voxel the columns x in [x0, x1),
// z in [z0, z1) of the region can store; false if those columns store nothing.
bool terrainStoredRange(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                        int32_t& lowY, int32_t& highY);

// `count` solid spheres with radii in [minRadius, maxRadius], centres uniformly inside the
// region; materials cycle through kStone, kDirt, kSand. Spheres are written with fillSphere
// and may extend past the region (clipped only by the tree).
void generateSpheres(voxel::VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, uint32_t count,
                     float minRadius, float maxRadius, uint32_t seed);

// Each voxel of the region is solid with probability `density` (independent, hashed), with a
// random material in 1..6. For tests.
void generateRandom(voxel::VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, float density,
                    uint32_t seed);

// 3D-noise caves/blobs: voxel p is solid (kStone, normal 0) where
// fbm3((p + 0.5) / wavelength, 4, seed) > threshold. fbm3 rarely exceeds 0.5; threshold 0.2
// gives roughly 12% solid. For tests and visuals.
void generateBlobs(voxel::VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, float wavelength,
                   float threshold, uint32_t seed);

} // namespace tv::world
