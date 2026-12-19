#pragma once
// Voxel models from glTF (M13): load a .glb/.gltf, build its palettes into the material table,
// and voxelize it at 2.5 mm, either into the world (ModelSceneSource, streamed by chunk) or as
// one moving voxel object per part (VoxelModel::buildParts, animated by its clips).
//
// Space. glTF model space is metres, +Y up (Procibattle: models face +Z, stand on y = 0).
// A Placement maps it to world voxels: world = position + R(rotation) * (voxelsPerMetre *
// model point), in double. Node transforms come from gltf.hpp (evaluatePose/worldTransforms).
//
// Groups and palettes (load): group g < materials.size() is glTF material g; group
// materials.size() is the default material (white, roughness 1, metallic 0) for primitives
// without one. Every group gets its palette from a palette pass at load:
//   soup = the rest-pose soup with the identity placement (buildSoup(-1, 0, {}));
//   sampleColours(soup, spacing = 0.4 * voxelsPerMetre / min(voxelsPerMetre,
//                 paletteVoxelsPerMetre)) -> the group's samples;
//   palette colours = medianCut(the group's base colours, maxColoursPerGroup); a group with no
//   samples (unused, or fully see-through) gets the single colour
//   linearToSrgb8(baseColorFactor.rgb);
//   each palette colour c becomes the material: albedo = srgbToLinear(c) (per channel),
//   roughness / metallic = the glTF material's factors, emission = emissionScale * the mean
//   emission (component-wise, float sums in sample order) of the group's samples whose
//   nearestColour is c (none: emissionScale * the group's emissiveFactor), info =
//   {transmission, ior}; interned into the MaterialTable (PaletteEntry::material).
// The same model loaded twice into one table gets the same ids (intern dedups).
//
// Soup (buildSoup): every node with a mesh that is in the scene's trees contributes all its
// primitives' triangles, vertices mapped by placement(vpm * world_N(p)) for the pose; uv and
// vertex colours copied; group = the primitive's material (or the default group). Triangles
// are appended in (node index, primitive, triangle) order. markClosed is applied.
//
// Parts (buildParts): one part per node with a mesh in the scene, in node order. A part's
// shape is its node's own mesh voxelized in the node's frame: vertices mapped by
// (vpm / objectScale) * S(p), where S is the scale of the node's rest-pose world transform (the lengths of
// its 3x3 columns, applied per axis; rigid content has S = 1; if the 3x3 has a negative
// determinant, S's x scale is negated so the rest is a proper rotation and mirrored parts
// stay mirrored), with the model's settings;
// shape voxel = voxel - lo, lo = the Voxelizer's boundsMin; the shape tree's rootLevel is the
// smallest with 4^level >= every extent (an extent beyond 4^kMaxObjectRootLevel is an error).
// pivot = vec3(-lo): the node's origin in shape space.
// partTransforms: for part k of node N at the pose, W = world_N; q_N = the rotation of W's
// 3x3 with S divided out (S as above, sign included; normalized quaternion from the matrix,
// double);
// rotation = q_place * q_N; position = placement.position + R(q_place) * (vpm * W's
// translation) (vpm = voxelsPerMetre, the world density, whatever objectScale);
// scale = objectScale; pivot = the part's pivot (computed once at load; partTransforms does no work
// proportional to triangles, it is called every frame). (Animated scale is ignored.)
//
// Material values from glTF are sanitized before interning: non-finite factors take their
// defaults; roughness and metallic clamped to [0, 1]; emission to [0, 1e4] per channel;
// transmission to [0, 1]; ior to [1, 4]. Bounds (boundsMetres, layout) use the vertices of
// non-degenerate triangles only.
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "content/gltf.hpp"
#include "content/materials.hpp"
#include "content/voxelize.hpp"
#include "voxel/object.hpp"
#include "voxel/stream.hpp"
#include "world/scenes.hpp"

namespace tv::content {

struct Placement {
    double position[3] = {0.0, 0.0, 0.0}; // world voxels
    double rotation[4] = {0.0, 0.0, 0.0, 1.0}; // unit quaternion (x, y, z, w)
};

struct ModelSettings {
    double voxelsPerMetre = 400.0;       // 2.5 mm voxels
    float emissionScale = 4.0f;          // glTF emissive (0..1) to radiance
    uint32_t maxColoursPerGroup = 224;
    double paletteVoxelsPerMetre = 64.0; // density of the palette pass
    // Parts only (M13c): 1, 2, 4 or 8. buildParts voxelizes the parts at voxelsPerMetre /
    // objectScale and partTransforms returns scale = objectScale, so the parts keep their
    // size in the world with voxels objectScale world voxels across. ModelSceneSource and
    // buildSoup ignore it.
    uint32_t objectScale = 1;
    VoxelizeSettings voxelize;
};

class VoxelModel {
public:
    VoxelModel() = default;
    // Not copyable or movable: groups point into this model's images.
    VoxelModel(const VoxelModel&) = delete;
    VoxelModel& operator=(const VoxelModel&) = delete;

    // Loads the file and builds the palettes into `table`. On failure returns false and sets
    // *error. Warnings from the glTF loader are kept in gltf().warnings.
    bool load(const std::filesystem::path& path, MaterialTable& table, const ModelSettings& settings,
              std::string* error = nullptr);

    const GltfModel& gltf() const { return m_gltf; }
    const ModelSettings& settings() const { return m_settings; }
    const std::vector<SoupGroup>& groups() const { return m_groups; }
    // Index of the animation named `name`, or -1.
    int32_t animation(std::string_view name) const;

    void buildSoup(int32_t animation, double time, const Placement& placement, TriangleSoup& out) const;

    // Rest-pose bounds of the model in metres (vertex min/max over the scene's meshes).
    void boundsMetres(double min[3], double max[3]) const;

    struct Part {
        int32_t node = -1;
        std::shared_ptr<voxel::VoxelTree> shape;
        vec3 pivot{};
    };
    bool buildParts(std::vector<Part>& out, std::string* error = nullptr) const;
    void partTransforms(int32_t animation, double time, const Placement& placement,
                        std::vector<voxel::RigidTransform>& out) const;

private:
    // Part list, rest scales and pivots, built by load() (nullptr until a load succeeds).
    struct PartCache;
    GltfModel m_gltf;
    ModelSettings m_settings;
    std::vector<SoupGroup> m_groups; // images point into m_gltf.images
    std::shared_ptr<const PartCache> m_parts;
};

// A model placed in the world (static: posed once, at `time` of `animation`, -1 = rest).
struct ModelInstance {
    std::shared_ptr<const VoxelModel> model;
    int32_t animation = -1;
    double time = 0.0;
    Placement placement;
};

// Flat ground: the box [min, max) of solid `material` (no stored normals).
class FlatGroundSource : public voxel::ChunkSource {
public:
    FlatGroundSource(ivec3 min, ivec3 max, uint16_t material);
    ivec3 boundsMin() const override { return m_min; }
    ivec3 boundsMax() const override { return m_max; }
    bool mayHaveContent(ivec3 chunkMin) const override;
    bool contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const override;
    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, voxel::VoxelTree& chunk) const override;
    // Coarse generation (M13e): coarseLevels(k) = k - 1; a coarse voxel is solid iff the LOD
    // collapse (lod.hpp, 2f recursive 2x2x2 majorities, at least 4 of 8) of its 4^f cube is, evaluated
    // exactly for the box [min, max): a ground thinner than half a cube survives wherever the
    // collapse of the full chunk keeps it, as the full chunk's truncated tree does.
    uint32_t coarseLevels(uint32_t keepLevel) const override;
    void generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                        voxel::VoxelTree& coarse) const override;

private:
    ivec3 m_min{}, m_max{};
    uint16_t m_material = 0;
};

// Ground (optional) plus placed models, generated chunk by chunk. generate() writes the
// ground's voxels for the box, then each instance whose voxel bounds meet the box, in
// instance order, voxelized over exactly that box (Voxelizer::voxelize; later writes replace
// earlier ones voxel by voxel). Bounds and contentRange are the union of the ground's and the
// instances' Voxelizer bounds (an instance's contentRange is its bounds' y range over the
// columns its x/z bounds touch). mayHaveContent: the ground's, or any instance bounds meeting
// the chunk. Soups and Voxelizers are built in the constructor; generate() is thread-safe.
class ModelSceneSource : public voxel::ChunkSource {
public:
    ModelSceneSource(std::shared_ptr<const voxel::ChunkSource> ground, std::vector<ModelInstance> instances);
    // Coarse generation (M13e, stream.hpp): coarseLevels(k) = k - 1. generateCoarse: the
    // ground by the exact LOD collapse of the box (FlatGroundSource), and each model voxelized
    // from its soup scaled by 1 / 4^f about the world origin (coarse voxel space = world / 4^f;
    // one extra Voxelizer per placed model and f, built on first use, thread-safe), same
    // settings with shellDepth divided by 4^f (a shell of a few voxels is only the surface
    // voxels at that size). Memory: each placed
    // model keeps a scaled copy of its soup plus a Voxelizer per f used (up to 3 x the soup),
    // never freed while the source lives.
    // mayHaveContent / contentRange / generate skip a model in a chunk when its Voxelizer's
    // mayHaveVoxels says the chunk is certainly empty of it (M13d; results unchanged).
    ivec3 boundsMin() const override;
    ivec3 boundsMax() const override;
    bool mayHaveContent(ivec3 chunkMin) const override;
    bool contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const override;
    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, voxel::VoxelTree& chunk) const override;
    uint32_t coarseLevels(uint32_t keepLevel) const override;
    void generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                        voxel::VoxelTree& coarse) const override;
    // Diagnostics (tests): number of coarse voxelizers built so far, over all models and levels.
    size_t coarseBuilds() const;

    size_t instanceCount() const;
    // The instance's voxel bounds [min, max).
    void instanceBounds(size_t i, ivec3& min, ivec3& max) const;
    // The instance as given (its model, animation, time and placement).
    const ModelInstance& instance(size_t i) const;

private:
    struct Placed;
    std::shared_ptr<const voxel::ChunkSource> m_ground;
    std::vector<std::shared_ptr<const Placed>> m_placed;
    ivec3 m_min{}, m_max{};
    mutable std::atomic<size_t> m_coarseBuilds{0};
};

// The `models` demo/benchmark scene: the models in `files` (loaded with `settings`, palettes
// into `table`) in a row on a flat ground of world::kStone. Ground: x [32768 - gx/2,
// 32768 + gx/2), z [32768 - gz/2, 32768 + gz/2), y [30000 - 4, 30000) (4 voxels thick; its top
// at y = 30000), with gx = max(size, totalWidth + 4 m) and gz = max(size, the deepest model's
// z extent + 4 m) (rounded up to even). If the ground or any model's bounds leave
// [0, 65536)^3, modelScene fails. Models stand on it at their rest pose, unrotated (y offset
// by a bias of 1e-3 voxel so a model whose lowest point is exactly on a voxel boundary stays
// above the ground): model k's x-min at cursor_k, its y-min at 30000, its
// z centred on 32768; cursor_0 = 32768 - totalWidth / 2, cursor_k+1 = cursor_k + width_k +
// 2 m (all in voxels, rounded down to integers), totalWidth = sum of widths + 2 m * (n - 1).
// Default camera: (32768, 30000 + 1.7 m, 32768 + max(4 m, 0.6 * totalWidth)), yaw pi (looking
// at -z, towards the models' fronts), pitch -10 degrees. info->description:
// "models: <n> files, <voxelsPerMetre> voxels/m, ground <size> voxels".
// Returns nullptr (and sets *error) if a file fails to load or size is not 1024..65536.
std::shared_ptr<ModelSceneSource> modelScene(const std::vector<std::filesystem::path>& files, uint32_t size,
                                             const ModelSettings& settings, MaterialTable& table,
                                             world::SceneInfo* info, std::string* error = nullptr);

} // namespace tv::content
