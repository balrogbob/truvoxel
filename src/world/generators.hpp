#pragma once
// Procedural content for tests, benchmarks and the M3 demo scene. All generators are
// deterministic (bit-identical across platforms, see noise.hpp) and write brick by brick
// through VoxelTree::buildRegion / writeBrick / fillSphere. Regions are clipped to the tree;
// voxels outside the requested region (but inside a boundary brick) keep their contents.
#include <cstdint>
#include <vector>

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
// M12: the surface heights of the columns [x0, x1) x [z0, z1) and of their one-column border
// (what generateTerrainWindow reads for those columns). Heights depend only on baseHeight,
// amplitude, wavelength, octaves and seed, so one field serves every y-chunk of a column. Built
// once, never changed: safe to share between threads.
class TerrainHeights {
public:
    TerrainHeights(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1);
    // True if the columns [x0, x1) x [z0, z1) and their border are inside this field.
    bool covers(int32_t x0, int32_t z0, int32_t x1, int32_t z1) const;
    // Height of column (x, z), which must lie inside the field (border included).
    float at(int32_t x, int32_t z) const;

private:
    int32_t m_x0;
    int32_t m_z0;
    int32_t m_x1; // exclusive
    int32_t m_z1; // exclusive
    std::vector<float> m_heights;
};

// M12 (streaming): generateTerrain restricted to writing the world voxels inside
// [windowMin, windowMax) (world coordinates; the region, watertight neighbours and heights are
// still the whole desc's, so windows of a region together write what one generateTerrain does).
// `heights` (optional) supplies the heights of the window's columns, which must be covered by
// it; the output is the same with or without it.
void generateTerrainWindow(voxel::VoxelTree& tree, const TerrainDesc& desc, ivec3 windowMin,
                           ivec3 windowMax, const TerrainHeights* heights = nullptr);
// M14d: coarse generation of the terrain (docs/PLAN.md §6.5 "Coarse generation"). A coarse voxel
// (4^levels voxels across) is solid iff the LOD collapse of its cube (lod.hpp: recursive half-up
// majority over 2x2x2, 2 * levels times) is solid for the voxels generateTerrainWindow stores,
// computed from the column heights alone: a column stores one y range, and the majority of a
// block of columns at each halving is a short list of y runs (no voxel is enumerated). The
// material is the terrain material of the face-weighted mix of the block's exposed voxel faces
// (top, bottom and sides, as the LOD records blend them), spread over the block's coarse
// voxels by a 2 x 2 ordered dither; the normal is the mean of the block's column normals.
// One chunk column (256 x 256 columns, every y) is computed at once, so the y-chunks of a column
// share it (TerrainSource caches it).
struct YRun {
    int32_t a;
    int32_t b;
};
struct TerrainCoarseColumn {
    uint32_t levels = 0;
    int32_t blocks = 0;          // 256 >> (2 * levels) per axis; 0: empty
    int32_t cellY0 = 0;          // the world coarse y (y / 4^levels) of run coordinate 0
    std::vector<uint32_t> start; // blocks * blocks + 1 offsets into `runs`, block index z * blocks + x
    std::vector<YRun> runs;      // solid y runs [a, b) in coarse cells relative to cellY0, per block
    std::vector<uint16_t> material; // per block
    std::vector<uint16_t> normal;   // per block (0: none)
};
// The chunk column with min corner (columnX, columnZ) (multiples of 256), desc.origin ignored.
TerrainCoarseColumn buildTerrainCoarseColumn(const TerrainDesc& desc, int32_t columnX, int32_t columnZ,
                                             uint32_t levels);
// Writes the coarse voxels of the chunk with min corner chunkMin inside [localMin, localMax)
// (coarse units, the ChunkSource::generateCoarse contract; chunk-local coordinates in `coarse`, a
// VoxelTree of rootLevel kChunkLevel - levels) from the column product.
void writeTerrainCoarse(voxel::VoxelTree& coarse, const TerrainCoarseColumn& column, ivec3 chunkMin,
                        ivec3 localMin, ivec3 localMax);
// Both steps for one chunk.
void generateTerrainCoarse(voxel::VoxelTree& coarse, const TerrainDesc& desc, ivec3 chunkMin,
                           uint32_t levels, ivec3 localMin, ivec3 localMax);
// M12: true only if generateTerrainWindow(tree, desc, windowMin, windowMax, &field) would store no
// voxel (a cheap bound on the heights of the window's columns; false when it cannot tell, e.g.
// when the field does not cover the window). Lets the source skip the work of an empty chunk.
bool terrainWindowEmpty(const TerrainDesc& desc, ivec3 windowMin, ivec3 windowMax,
                        const TerrainHeights& field);
// M12: the y range [lowY, highY] (world voxels, inclusive) of every voxel the columns x in
// [x0, x1), z in [z0, z1) of the region store; false if those columns store nothing. Exact but
// costs a height per column (and normals): not for the main thread.
bool terrainStoredRange(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                        int32_t& lowY, int32_t& highY);
// M12: a cheap superset of terrainStoredRange for the columns [x0, x1) x [z0, z1): heights on a
// coarse grid plus an analytic Lipschitz margin (noise.cpp: |grad| of each octave <= 13). Never
// narrower than the exact range; false only if the columns certainly store nothing. Cost: about
// 20 x 20 heights per 256-column box, independent of the terrain's size.
bool terrainContentBound(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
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
