#pragma once
// glTF 2.0 reader (M13): .glb (binary) and .gltf (JSON) files, reduced to what the voxelizer
// needs: node hierarchy and transforms, triangle meshes with positions, texture coordinates
// and vertex colours, materials (base colour, emissive, alpha mode, metallic/roughness,
// transmission) with their PNG images, and node animations (translation, rotation, scale).
// No third-party code. Procibattle (balrogbob/Procibattle) exports are the reference content:
// metres, +Y up, models facing +Z, one mesh per part node, an "atlas" material and an
// "atlas_emissive" one (emissiveFactor 1, emissiveTexture = the atlas), rigid clips.
//
// Loading rules:
//   - .glb: header "glTF", version 2, length == file size; chunk 0 JSON (padded with spaces),
//     optional chunk 1 BIN (buffer 0 when buffers[0] has no uri). Other chunks are skipped.
//   - .gltf: the file is the JSON. Buffer and image uris: "data:<mime>;base64,<data>" (base64
//     decoded, standard alphabet, '=' padding optional) or a relative path (percent-escapes
//     %XX decoded) resolved against the file's directory. Absolute paths and paths with a
//     ".." component, or with a decoded NUL, are rejected (error), so content cannot read
//     outside its folder (symlinks inside the folder are followed).
//   - Accessors: componentType FLOAT (5126), UNSIGNED_BYTE (5121), UNSIGNED_SHORT (5123),
//     UNSIGNED_INT (5125, indices only), BYTE (5120) and SHORT (5122) (normalized only); integer
//     attributes must be normalized (u: v / (2^n - 1); signed: max(v / (2^(n-1) - 1), -1)).
//     byteStride honoured (default: tightly packed); byteOffset of view + accessor; every read
//     must fit inside its bufferView (byteOffset + (count - 1) * stride + element size <=
//     view length, computed without overflow; byteStride, when given, is 4..252 and a multiple
//     of 4 as the spec requires) and the view inside its buffer, all checked before anything
//     is allocated. Sparse accessors are an error. A missing bufferView means all zeros
//     (allowed by the spec). count <= kGltfMaxAccessorCount; all accessors, images and
//     buffers of one file together decode to at most kGltfMaxDecodedBytes (else error), and
//     files above kGltfMaxFileBytes are rejected unread (the budget also counts the float /
//     uint32 expansions and each PNG's RGBA size, charged before allocating). POSITION, TRS,
//     matrix and animation values must be finite.
//   - Indices: optional references (node.mesh, primitive material/indices/TEXCOORD_0/COLOR_0,
//     texture index/source/sampler, accessor bufferView, channel target node, scene) are -1
//     (absent) or in range; required ones (POSITION, channel sampler, bufferView.buffer,
//     children, scene nodes) must be in range. Anything else is an error. A channel whose
//     target node is -1 is skipped; scene -1 means every parentless node is a root.
//   - Primitives: mode 4 (triangles, default), 5 (strip: triangle i = (i, i+1, i+2) for even i,
//     (i+1, i, i+2) for odd i) and 6 (fan: (0, i+1, i+2)) become triangle lists; modes 0-3
//     (points/lines) are skipped with a warning. Without indices, vertex i is index i.
//     Index values >= the vertex count are an error. Attributes used: POSITION (required,
//     VEC3 float), TEXCOORD_0 (VEC2), COLOR_0 (VEC3 or VEC4; VEC3 gets alpha 1). Others are
//     ignored. Degenerate triangles are kept (the voxelizer skips them).
//   - Materials: pbrMetallicRoughness.baseColorFactor (default 1,1,1,1, linear),
//     baseColorTexture, metallicFactor (default 1), roughnessFactor (default 1);
//     emissiveFactor (default 0), emissiveTexture, KHR_materials_emissive_strength
//     (emissiveStrength multiplies emissiveFactor); alphaMode OPAQUE/MASK/BLEND, alphaCutoff
//     (default 0.5); KHR_materials_transmission.transmissionFactor (default 0);
//     KHR_materials_ior.ior (default 1.5). Texture references resolve texture.source to an
//     image index; texCoord other than 0 gets a warning and is treated as 0. The sampler's
//     wrapS/wrapT (default REPEAT 10497; CLAMP 33071, MIRRORED 33648) are kept per texture
//     reference.
//   - Images: PNG (by mimeType "image/png", or by the PNG signature when mimeType is absent).
//     Any other format (JPEG, KTX2, ...) loads as an empty Image with a warning; materials
//     using it then use their factors only.
//   - Nodes: translation/rotation/scale (defaults 0 / identity / 1) or matrix (column-major
//     4x4, kept as given: hasMatrix). A node with more than one parent, or a cycle, is an
//     error. Scene: `scene` (default 0) of `scenes`; without scenes, every parentless node is a
//     root. Cameras, lights, skins and morph targets are ignored (skins: warning).
//   - Animations: channels targeting a node's translation, rotation or scale (weights are
//     ignored); sampler input = key times (float, strictly increasing, else error), output =
//     values (VEC3 or VEC4 float; normalized integer rotations allowed), interpolation STEP,
//     LINEAR (default) or CUBICSPLINE (stored as given: 3 values per key, in-tangent, value,
//     out-tangent).
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <vector>

#include "content/png.hpp"

namespace tv::content {

inline constexpr uint64_t kGltfMaxAccessorCount = uint64_t(1) << 24;
inline constexpr uint64_t kGltfMaxDecodedBytes = uint64_t(1) << 30;
inline constexpr uint64_t kGltfMaxFileBytes = uint64_t(1) << 30;

enum class GltfWrap : uint8_t { Repeat, Clamp, Mirror };

struct GltfTextureRef {
    int32_t image = -1;          // index into GltfModel::images; -1 = none
    GltfWrap wrapS = GltfWrap::Repeat;
    GltfWrap wrapT = GltfWrap::Repeat;
};

enum class GltfAlphaMode : uint8_t { Opaque, Mask, Blend };

struct GltfMaterial {
    std::string name;
    float baseColorFactor[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    GltfTextureRef baseColorTexture;
    float metallic = 1.0f;
    float roughness = 1.0f;
    float emissiveFactor[3] = {0.0f, 0.0f, 0.0f}; // already multiplied by emissiveStrength
    GltfTextureRef emissiveTexture;
    GltfAlphaMode alphaMode = GltfAlphaMode::Opaque;
    float alphaCutoff = 0.5f;
    float transmission = 0.0f;
    float ior = 1.5f;
};

struct GltfPrimitive {
    std::vector<float> positions;   // 3 per vertex
    std::vector<float> uvs;         // 2 per vertex, or empty
    std::vector<float> colors;      // 4 per vertex (linear RGBA), or empty
    std::vector<uint32_t> indices;  // 3 per triangle (always filled)
    int32_t material = -1;          // index into materials; -1 = default material
};

struct GltfMesh {
    std::string name;
    std::vector<GltfPrimitive> primitives;
};

// Translation, rotation (unit quaternion x, y, z, w) and scale, in double.
struct Trs {
    double t[3] = {0.0, 0.0, 0.0};
    double r[4] = {0.0, 0.0, 0.0, 1.0};
    double s[3] = {1.0, 1.0, 1.0};
};

// Affine map, 3 rows of (a, b, c, d): out_i = a * x + b * y + c * z + d (points; vectors
// without d). Row-major, double.
struct Affine {
    double m[3][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}};
};
Affine affineFromTrs(const Trs& trs);          // T * R * S (glTF order); r normalized inside
Affine affineMultiply(const Affine& a, const Affine& b); // a after b: (a * b)(p) = a(b(p))
void affineApply(const Affine& a, const double p[3], double out[3]);       // point
void affineApplyVector(const Affine& a, const double v[3], double out[3]); // vector

struct GltfNode {
    std::string name;
    int32_t parent = -1;
    std::vector<int32_t> children;
    int32_t mesh = -1;
    Trs trs;                  // rest pose (when !hasMatrix)
    bool hasMatrix = false;
    Affine matrix;            // the node's matrix (when hasMatrix; rows of the column-major data)
};

enum class GltfPath : uint8_t { Translation, Rotation, Scale };
enum class GltfInterp : uint8_t { Step, Linear, CubicSpline };

struct GltfChannel {
    int32_t node = -1;
    GltfPath path = GltfPath::Translation;
    GltfInterp interpolation = GltfInterp::Linear;
    std::vector<float> times;   // strictly increasing
    std::vector<float> values;  // per key: 3 (T, S) or 4 (R) floats; CubicSpline: 3 times that
};

struct GltfAnimation {
    std::string name;
    std::vector<GltfChannel> channels;
    float duration = 0.0f;      // the largest key time of any channel
};

struct GltfModel {
    std::vector<GltfNode> nodes;
    std::vector<GltfMesh> meshes;
    std::vector<GltfMaterial> materials;
    std::vector<Image> images;  // decoded; empty Image for unsupported formats
    std::vector<GltfAnimation> animations;
    std::vector<int32_t> roots; // root nodes of the scene used
    std::vector<std::string> warnings;
};

// Loads `path` (.glb or .gltf by content: "glTF" magic means binary). On failure returns
// false and sets *error to "gltf: <path>: <what>".
bool loadGltf(const std::filesystem::path& path, GltfModel& out, std::string* error = nullptr);
// The same from bytes; relative uris resolve against baseDir (empty: relative uris are an
// error).
bool parseGltf(std::span<const uint8_t> bytes, const std::filesystem::path& baseDir, GltfModel& out,
               std::string* error = nullptr);

// Local transform of every node at time `time` (seconds) of animation `animation`
// (-1: the rest pose). Nodes without a channel for a path keep their rest value; a node with
// hasMatrix ignores channels (its matrix is its transform). Sampling a channel at time t:
// t is clamped to [times.front(), times.back()]; key k = the last with times[k] <= t;
// STEP: value k; LINEAR: lerp to k + 1 by (t - t_k) / (t_k+1 - t_k) for T and S, and for R a
// normalized lerp after flipping key k+1's sign when dot(q_k, q_k+1) < 0 (nlerp, not slerp);
// CUBICSPLINE: the glTF Hermite formula with tangents scaled by (t_k+1 - t_k), rotations
// normalized after. Results in `local` (one Affine per node, resized).
void evaluatePose(const GltfModel& model, int32_t animation, double time, std::vector<Affine>& local);
// Model-space (world) transform of every node: parent's world * local, roots = local.
// Nodes outside the scene's trees keep their local transform.
void worldTransforms(const GltfModel& model, const std::vector<Affine>& local, std::vector<Affine>& world);

// The rest-pose (no animation) world transforms: evaluatePose(-1) then worldTransforms.
std::vector<Affine> restPose(const GltfModel& model);

} // namespace tv::content
