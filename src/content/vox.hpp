#pragma once
// MagicaVoxel .vox reader and importer (M13). Versions 150 and 200, with the scene graph.
// Spec: https://github.com/ephtracy/voxel-model (MagicaVoxel-file-format-vox.txt and
// -extension.txt). Procibattle (balrogbob/Procibattle voxel.py) writes version 200 files whose
// models are split into pieces of at most 256 voxels a side, placed by nTRN translations, with
// MATL _emit / _glass entries; those must reassemble exactly.
//
// Parsing rules:
//   - "VOX " magic, int32 version (any value accepted), then chunk MAIN; chunks are
//     id (4 bytes), int32 content size, int32 children size (little-endian); every size is
//     bounds-checked (a chunk that runs past its parent is an error). Unknown chunks are
//     skipped (rOBJ, rCAM, NOTE, IMAP, LAYR content other than _hidden, ...).
//   - Models: each SIZE (int32 x, y, z; 1..2048 each, else error) is followed by an XYZI
//     (int32 count, then count * (x, y, z, colourIndex) bytes); a voxel outside SIZE or with
//     colour index 0 is skipped (counted in VoxFile::skipped). Models are numbered in order.
//   - Palette: RGBA chunk (256 * 4 bytes): file entry k (0..254) is colour index k + 1; entry
//     255 is unused. Without RGBA, the spec's default_palette table is used; that table is
//     already indexed by colour index (entry i is colour index i, entry 0 is 0), and each
//     uint32 holds R in its low byte (0xAABBGGRR). palette[0] stays (0, 0, 0, 0).
//   - MATL: int32 id, DICT. id (1..255) is the colour index it describes. Keys: _type
//     (_diffuse, _metal, _glass, _emit, _blend, _media; anything else: diffuse), _rough,
//     _metal, _ior (stored as ior - 1, as MagicaVoxel writes it: ior = 1 + value), _trans,
//     _emit, _flux. Numbers parse with std::from_chars (invalid: the default). Defaults:
//     rough 1, metal 0, ior 1.5, trans 0, emit 0, flux 0.
//   - Scene graph (nTRN, nGRP, nSHP; node ids are int32 >= 0, unique, else error): nTRN =
//     node id, DICT attributes (_name, _hidden), child node id, reserved id, layer id, frame
//     count (>= 1), per frame a DICT (_r rotation byte as decimal text, _t "x y z" integers);
//     only frame 0 is used. nGRP = node id, DICT, child count, child ids. nSHP = node id, DICT,
//     model count (>= 1), per model (model id, DICT); only the first model is used. The root
//     is node 0 (an nTRN). Cycles and missing nodes are errors. LAYR: layer id, DICT
//     (_hidden "1" hides the layer), reserved. Hidden transforms and hidden layers drop their
//     subtrees.
//   - Rotation byte _r: bits 0-1 = column of the non-zero entry of row 0, bits 2-3 = that of
//     row 1 (row 2 takes the remaining column; equal columns or a value 3 are errors), bit 4/5/6
//     = row 0/1/2 entry is -1 (else +1). Default (no _r): identity.
//   - Instances: walking from the root with (R, t) composed as R = R_parent * R_child,
//     t = R_parent * t_child + t_parent (integers), every shape node gives one VoxInstance with
//     its model and accumulated (R, t). A voxel v of the model is at
//     R * (v - floor(size / 2)) + t (integer arithmetic, size / 2 rounded down per axis) in
//     .vox scene coordinates.
//   - Limits (hostile files): at most kVoxMaxSceneVisits node visits in the walk (shared
//     subtrees count once per visit, so a DAG of repeated groups cannot blow up), at most
//     kVoxMaxInstances instances, the sum over instances of their model's voxel count at most
//     kVoxMaxInstanceVoxels, every _t component and every accumulated translation within
//     +-kVoxMaxTranslation (checked per level, so nothing overflows), names at most 256 bytes
//     (longer ones are cut). Exceeding a limit is an error.
//   - Material values are sanitized: non-finite values take the default; rough, metal and
//     trans are clamped to [0, 1], ior to [1, 4], emit to [0, 1000], flux to [-8, 8].
//   - Without any nTRN (version 150 files): each model is one instance with R = identity and
//     t = floor(size / 2) (so its voxels keep their own coordinates).
#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "content/materials.hpp"
#include "core/math.hpp"

namespace tv::voxel {
class VoxelTree;
}

namespace tv::content {

inline constexpr uint64_t kVoxMaxSceneVisits = uint64_t(1) << 20;
inline constexpr uint64_t kVoxMaxInstances = uint64_t(1) << 16;
inline constexpr uint64_t kVoxMaxInstanceVoxels = uint64_t(1) << 28;
inline constexpr int64_t kVoxMaxTranslation = int64_t(1) << 24;

struct VoxModel {
    ivec3 size{};
    std::vector<std::array<uint8_t, 4>> voxels; // (x, y, z, colour index 1..255)
};

enum class VoxMaterialType : uint8_t { Diffuse, Metal, Glass, Emit, Blend, Media };

struct VoxMaterial {
    VoxMaterialType type = VoxMaterialType::Diffuse;
    float rough = 1.0f, metal = 0.0f, ior = 1.5f, trans = 0.0f, emit = 0.0f, flux = 0.0f;
};

struct VoxInstance {
    int32_t model = 0;
    int32_t rotation[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; // row-major, entries -1/0/1
    ivec3 translation{};
    std::string name; // the nearest enclosing nTRN _name, or empty
};

struct VoxFile {
    int32_t version = 0;
    std::vector<VoxModel> models;
    std::array<std::array<uint8_t, 4>, 256> palette{}; // RGBA by colour index; [0] unused
    std::array<VoxMaterial, 256> materials{};
    std::vector<VoxInstance> instances;
    uint64_t skipped = 0;
};

bool parseVox(std::span<const uint8_t> bytes, VoxFile& out, std::string* error = nullptr);
bool loadVox(const std::filesystem::path& path, VoxFile& out, std::string* error = nullptr);

struct VoxImportSettings {
    int32_t scale = 1;          // each .vox voxel becomes scale^3 voxels (1..64)
    float emissionScale = 4.0f; // _emit materials: emission = albedo * emit * emissionScale
};

struct VoxImportResult {
    ivec3 min{}, max{};         // bounds of the written voxels [min, max) in tree coordinates
    uint64_t voxels = 0;        // voxels written (a voxel written by two instances counts twice)
    uint32_t materials = 0;     // distinct material ids used
};

// .vox scene voxel (X, Y, Z) (Z up) -> TruVoxel (Y up): (X, Z, -Y - 1), the inverse of
// Procibattle's model-to-.vox mapping (x, -z - 1, y).
ivec3 voxToTruVoxel(ivec3 v);

// Bounds [min, max) of every instance's voxels after voxToTruVoxel (before scale/offset).
// Empty file: min = max = 0. Returns false if there are no voxels.
bool voxBounds(const VoxFile& file, ivec3& min, ivec3& max);

// Writes every instance voxel into `tree`: the voxel c = voxToTruVoxel(scene position) fills
// the box offset + scale * c + [0, scale)^3 (clipped to the tree). Later instances overwrite
// earlier ones where they overlap. Materials, one per used colour index, interned into
// `table`: albedo = srgbToLinear(palette rgb); roughness = rough; metallic = metal for Metal
// (else 0); emission = albedo * emit * emissionScale for Emit (else 0); info.transmission =
// max(trans, 1 for Glass else 0) and info.ior = ior for Glass. Writes use whole bricks where a
// brick is fully covered (VoxelTree::fillBox), so scale 25 imports stay fast.
VoxImportResult importVox(const VoxFile& file, MaterialTable& table, const VoxImportSettings& settings,
                          ivec3 offset, voxel::VoxelTree& tree);

} // namespace tv::content
