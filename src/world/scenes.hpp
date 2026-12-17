#pragma once
// Named demo/benchmark scenes for the app (CPU). Every scene lives in a rootLevel 8 tree
// (65536^3 voxels = 163.84 m per axis at 2.5 mm). Full-resolution content is a patch of the
// tree until streaming/LOD arrive (docs/PLAN.md M8).
#include <cstdint>
#include <string>

#include "render/camera.hpp"

namespace tv::voxel {
class VoxelTree;
}

namespace tv::world {

enum class SceneKind : uint32_t {
    Terrain, // heightfield terrain patch, size x size columns, shell 3
    Blobs,   // 3D noise blobs in a size x size/2 x size box
    Spheres, // 64 spheres in a size^3 box
};
bool parseSceneKind(const char* name, SceneKind& out); // "terrain", "blobs", "spheres"
const char* sceneKindName(SceneKind kind);

struct SceneInfo {
    std::string description;  // one line for the overlay, e.g. "terrain 2048x2048 columns (5.12 m)"
    // A view that fills the frame with content. Terrain: (centre x, minCorner.y + 0.44 * size,
    // minCorner.z + 0.117 * size), yaw 0, pitch -60 degrees (~98% of pixels hit; at size 4096
    // and 3840x2160 this view shows ~4.7 M unique voxels, the M3 acceptance view). Blobs and
    // spheres: from above and in front of the box looking at its centre (~30-35 degrees down).
    Camera defaultCamera;
    double buildSeconds = 0.0;
};

// Clears `tree` (must be rootLevel 8) and builds the scene. `size` is in voxels (columns per
// side for terrain), 64..16384, multiple of 64 (asserted). Terrain: placed at the centre of
// the tree in x/z (so the camera can move around it), y from 30000; baseHeight size/8,
// amplitude size/6, wavelength size/2, octaves 6, shell 3, region height size/2; material
// bands relative to the surface range: sand below baseHeight - amplitude/4, snow above
// baseHeight + amplitude/4. Calls
// tree.compact() at the end.
SceneInfo buildScene(voxel::VoxelTree& tree, SceneKind kind, uint32_t size);

} // namespace tv::world
