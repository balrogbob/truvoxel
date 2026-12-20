#pragma once
// Named demo/benchmark scenes for the app (CPU). Every scene lives in a rootLevel 8 tree
// (65536^3 voxels = 163.84 m per axis at 2.5 mm). Full-resolution content is a patch of the
// tree until streaming arrives (docs/PLAN.md M9).
#include <cstdint>
#include <string>

#include <memory>

#include "render/camera.hpp"

namespace tv::voxel {
class VoxelTree;
class ChunkSource;
}

namespace tv::world {

enum class SceneKind : uint32_t {
    Terrain, // heightfield terrain patch, size x size columns, shell 3
    Blobs,   // 3D noise blobs in a size x size/2 x size box
    Spheres, // 64 spheres in a size^3 box
    Box,     // closed room (M4 reference scene): see buildScene
    Furnace, // closed box, every wall albedo 0.5 and emission 1 (analytic path-tracer check)
    Lights,  // open court under sun and sky with emitters of very different power (M4 check)
    Occluder, // floor under a floating slab whose position is the variant (M6 shadow check)
    Lamps,    // open court with size^2/16 scattered single-voxel emitters (M14c many-light check)
};
bool parseSceneKind(const char* name, SceneKind& out); // "terrain", "blobs", "spheres", "box", "furnace", "lights", "occluder", "lamps"
const char* sceneKindName(SceneKind kind);

struct SceneInfo {
    std::string description;  // one line for the overlay, e.g. "terrain 2048x2048 columns (5.12 m)"
    // A view that fills the frame with content. Terrain: (centre x, minCorner.y + 0.44 * size,
    // minCorner.z + 0.117 * size), yaw 0, pitch -60 degrees (~98% of pixels hit; at size 4096
    // and 3840x2160 this view shows ~4.7 M unique voxels, the M3 acceptance view). Blobs and
    // spheres: from above and in front of the box looking at its centre (~30-35 degrees down).
    // Box and furnace: inside, at the interior centre in x and y, a quarter of the interior
    // depth from the front (-z) wall, yaw 0, pitch 0. Lights: (centre x, floor top + 0.45 *
    // size, minCorner.z - 0.15 * size), yaw 0, pitch -35 degrees.
    Camera defaultCamera;
    double buildSeconds = 0.0;
};

// M12: the terrain scene of `size` as a streamed chunk source: its content is exactly what
// buildScene(tree, Terrain, size) writes into a rootLevel-8 tree, with TerrainDesc::watertight
// set to `watertight` (buildScene's terrain uses false). `size` 64..65536, multiple of 64
// (beyond 16384 the tree is not built whole; only streamed). info receives the description
// and default camera buildScene would give (buildSeconds 0).
std::shared_ptr<voxel::ChunkSource> terrainSource(uint32_t size, bool watertight, SceneInfo* info = nullptr);
// Same terrain built into a tree (for comparisons with the streamed world): equal to
// buildScene(tree, Terrain, size) when watertight is false.
SceneInfo buildTerrain(voxel::VoxelTree& tree, uint32_t size, bool watertight);

// Clears `tree` (must be rootLevel 8) and builds the scene. `size` is in voxels (columns per
// side for terrain), 64..16384, multiple of 64 (asserted). Terrain: placed at the centre of
// the tree in x/z (so the camera can move around it), y from 30000; baseHeight size/8,
// amplitude size/6, wavelength size/2, octaves 6, shell 3, region height size/2; material
// bands relative to the surface range: sand below baseHeight - amplitude/4, snow above
// baseHeight + amplitude/4.
// Box and furnace: a size^3 interior (voxels [c, c + size) per axis, with c = (32768 -
// size/2, 30000, 32768 - size/2)) enclosed by walls 2 voxels thick on all six sides, no
// stored normals. Box: -x wall red, +x wall green, the others white; a lamp panel
// (size/4 x size/4, centred) replaces the inner layer of the ceiling; two white blocks stand
// on the floor: a cube of side 0.3*size at interior (0.15, 0, 0.55)*size and a box 0.3 x 0.6 x
// 0.3 *size at interior (0.55, 0, 0.4)*size (lower corners; all products rounded down), both
// hollow shells 2 voxels thick (the inside is never visible). Furnace:
// every wall voxel is world::kFurnace. The walls are written as six slabs (work and memory
// proportional to the wall area, not the volume).
// Lights: x/z [32768 - size/2, 32768 + size/2), floor slab y [30000, 30002) of kWhite whose
// voxels store the normal normalize(0.35 sin(2 pi x / 64), 1, 0.35 cos(2 pi z / 64)) (x, z
// in voxels relative to the corner; tilted shading normals next to lamps); on it: a pillar of
// kStone, size/16 square and 0.4 size tall, at (0.5, 0.5) of the floor (casts a sun penumbra
// and blocks lamps); floating emissive cubes, each 4 voxels on a side, lower corner at
// height 0.12 size above the floor top: kLamp at floor fractions (0.25, 0.3), kLampBlue at
// (0.7, 0.35), kLampDim at (0.3, 0.7) and (0.75, 0.75) (seen from above and from the sides,
// so 2-3 faces face most points; powers differ by ~20x). Calls
// tree.compact() at the end.
// Occluder (variant 0 or 1): floor slab of kWhite, x/z [32768 - size/2, 32768 + size/2),
// y [30000, 30002), no stored normals; a kStone slab 2 voxels thick, size/4 x size/4 in x/z,
// lower face at floor top + size/4, z range centred, x lower corner at
// 32768 - size/2 + size/8 + variant * (size/2) (variant 0 left half, 1 right half: the two
// shadows do not overlap for a sun within 30 degrees of the zenith in x). Default camera:
// (centre x, floor top + 0.75 * size, 32768 - 0.45 * size), yaw 0, pitch -55 degrees (the
// floor fills the view and both shadow positions are in it). Calls tree.compact().
// Lamps: the Lights floor (x/z [32768 - size/2, 32768 + size/2), y [30000, 30002), kWhite, no stored
// normals) with four kStone blocks (size/8 square, size/4 tall, at floor fractions (0.3, 0.3),
// (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)) and size^2/16 single-voxel emitters (1024 at size 128), each at
// x, z uniform over the floor and y uniform in [floor top + 3, floor top + 3 + size/4), from a fixed
// LCG (state = 12345; state = state * 1664525 + 1013904223 per number, number = state >> 8): kLamp for
// every 8th, kLampBlue for the 4th of every 8, kLampDim for the others. Default camera as Lights.
// Calls tree.compact().
// `variant` is ignored by the other scenes.
SceneInfo buildScene(voxel::VoxelTree& tree, SceneKind kind, uint32_t size, uint32_t variant = 0);

} // namespace tv::world
