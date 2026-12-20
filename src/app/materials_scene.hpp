#pragma once
// M13b --scene materials: a row of eight objects on a checkered ground, one per specular material kind
// (docs/PLAN.md §6.5). Not a world::SceneKind: its materials are interned into the app's MaterialTable
// (content/materials.hpp; the built-in ids stay as they are), so the scene is built by the app after the table
// is loaded. The --furnace variant has no ground and no lamp, every albedo is 1 (the white furnace check).
//
// Layout (size S = --scene-size, a multiple of 64; u = S / 8, D = 3u / 4; the row is centred at x = z = 32768):
//   ground  : kWhite and kStone tiles of S / 16 voxels, x [32768 - S, 32768 + S), z [32768 - 3S/4, 32768 + S),
//             y [30000, 30004) (not in the furnace variant). The objects stand on y = 30004.
//   object i: centre x = 32768 + S/2 - u (i + 1/2) (the camera's right is -x, so i = 0 is on the left), z = 32768; a sphere of diameter D (stored smooth normals,
//             fully inside its brick-aligned box) for i = 0..4, a block for 5..7:
//     0 smooth gold  : albedo (1, 0.77, 0.34), metallic 1, roughness 0.05
//     1 rough gold   : the same, roughness 0.5
//     2 very rough   : the same, roughness 1
//     3 glossy red   : albedo (0.85, 0.12, 0.08), metallic 0, roughness 0.3
//     4 smooth blue  : albedo (0.1, 0.3, 0.85), metallic 0, roughness 0.05
//     5 clear glass  : D^3 block, transmission 1, ior 1.5, albedo 0.95, roughness 0
//     6 tinted pane  : D x D x 3 slab, albedo (0.25, 0.8, 0.35), transmission 1, ior 1.5
//     7 lit glass    : the glass of 5, with a kLamp cube of D/4 behind it (z from the block's back + D/4)
//   Furnace variant: the same materials with albedo 1 (glass 1), no lamp.
//   Camera: (32768, 30004 + 0.22 S, 32768 - 0.62 S) looking at (32768, 30004 + 0.05 S, 32768).
#include <array>
#include <cstdint>

#include "core/math.hpp"
#include "voxel/tree.hpp"
#include "world/scenes.hpp"

namespace tv::content {
class MaterialTable;
}

namespace tv {

inline constexpr uint32_t kMaterialsObjectCount = 8;

struct MaterialsObject {
    vec3 centre;       // centre of the sphere or block (the voxel grid's coordinates)
    float radius = 0;  // sphere radius, or half the block's side
    uint16_t material = 0;
};

struct MaterialsLayout {
    std::array<MaterialsObject, kMaterialsObjectCount> objects;
    Camera camera;
};

// Interns the eight objects' materials into `table` (the furnace variant's have albedo 1); objects[i].material.
// Call once per run, before the renderer uploads the table.
MaterialsLayout internMaterialsScene(content::MaterialTable& table, uint32_t size, bool furnace);

// Clears `tree` (rootLevel 8) and builds the scene of `layout`. Returns the description and default camera.
world::SceneInfo buildMaterialsScene(voxel::VoxelTree& tree, const MaterialsLayout& layout, uint32_t size,
                                     bool furnace);

} // namespace tv
