#include "content/model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/log.hpp"
#include "render/camera.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace tv::content {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int32_t kChunkSize = 256;      // voxels per chunk side (kChunkLevel 4)
constexpr int32_t kGroundTop = 30000;    // the models' ground: top face at this y
constexpr int32_t kSceneCentre = 32768;  // x and z centre of the models' scene
constexpr double kDegenerateArea = 1e-12;
// Models stand a hair above the ground top: a model's lowest vertex at exactly y = 30000 can
// round to 29999.999... and sample into the ground's voxel row. 1e-3 voxel is invisible.
constexpr double kGroundBias = 1e-3;
// Coarse generation (M13e): the largest f (coarse cube side 4^f) a source is asked for; tiers
// L2..L4 keep f = 1..3, and a chunk is 4^4 voxels, so f = 4 is the one-cell limit.
constexpr uint32_t kMaxCoarseLevels = 4;

// Coarse level f as a keepLevel rule: coarseLevels(k) = k - 1 when 1 <= k - 1 <= kMaxCoarseLevels.
uint32_t coarseLevelsFor(uint32_t keepLevel) {
    if (keepLevel < 2 || keepLevel - 1 > kMaxCoarseLevels) return 0;
    return keepLevel - 1;
}

// The rest-pose / animated world matrix of a node, and the mesh nodes inside the scene's
// trees (node index order).
std::vector<uint8_t> sceneNodes(const GltfModel& m) {
    std::vector<uint8_t> in(m.nodes.size(), 0);
    std::vector<int32_t> stack;
    for (int32_t root : m.roots) {
        if (root < 0 || static_cast<size_t>(root) >= m.nodes.size()) continue;
        if (in[static_cast<size_t>(root)]) continue;
        in[static_cast<size_t>(root)] = 1;
        stack.push_back(root);
        while (!stack.empty()) {
            const size_t n = static_cast<size_t>(stack.back());
            stack.pop_back();
            for (int32_t c : m.nodes[n].children) {
                if (c < 0 || static_cast<size_t>(c) >= m.nodes.size() || in[static_cast<size_t>(c)]) continue;
                in[static_cast<size_t>(c)] = 1;
                stack.push_back(c);
            }
        }
    }
    return in;
}

// Mesh nodes in the scene, in node order: these are the parts.
std::vector<int32_t> partNodes(const GltfModel& m) {
    const std::vector<uint8_t> in = sceneNodes(m);
    std::vector<int32_t> out;
    for (size_t i = 0; i < m.nodes.size(); ++i) {
        if (in[i] && m.nodes[i].mesh >= 0) out.push_back(static_cast<int32_t>(i));
    }
    return out;
}

// Per-axis scale S of a rest-pose world matrix: the lengths of its 3x3 columns (1 for rigid
// content). A negative determinant negates S.x, so the rest rotation W3 * diag(1 / S) stays a
// proper rotation and a mirrored node's shape is mirrored (model.hpp, parts).
void restScale(const Affine& w, double s[3]) {
    for (int c = 0; c < 3; ++c) {
        s[c] = std::sqrt(w.m[0][c] * w.m[0][c] + w.m[1][c] * w.m[1][c] + w.m[2][c] * w.m[2][c]);
    }
    const double det = w.m[0][0] * (w.m[1][1] * w.m[2][2] - w.m[1][2] * w.m[2][1]) -
                       w.m[0][1] * (w.m[1][0] * w.m[2][2] - w.m[1][2] * w.m[2][0]) +
                       w.m[0][2] * (w.m[1][0] * w.m[2][1] - w.m[1][1] * w.m[2][0]);
    if (det < 0.0) s[0] = -s[0];
}

// Twice the area of triangle (p0, p1, p2) squared: |cross|; degenerate when not above kDegenerateArea.
bool nonDegenerate(const double p0[3], const double p1[3], const double p2[3]) {
    const double e1[3] = {p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    const double e2[3] = {p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]};
    const double cx = e1[1] * e2[2] - e1[2] * e2[1];
    const double cy = e1[2] * e2[0] - e1[0] * e2[2];
    const double cz = e1[0] * e2[1] - e1[1] * e2[0];
    return std::sqrt(cx * cx + cy * cy + cz * cz) > kDegenerateArea;
}

// ModelSettings::objectScale (M13c): 1, 2, 4 or 8.
bool validObjectScale(uint32_t k) { return k == 1 || k == 2 || k == 4 || k == 8; }
// The density parts are voxelized at: the world's voxels per metre divided by the object scale.
double partVoxelsPerMetre(const ModelSettings& settings) {
    return settings.voxelsPerMetre / static_cast<double>(settings.objectScale);
}
// Per part, computed once at load: the node, its rest scale S (sign included) and its pivot.
struct PartRest {
    int32_t node = -1;
    double scale[3] = {1.0, 1.0, 1.0};
    vec3 pivot{};
};

// glTF material values (model.hpp): non-finite takes the fallback, the rest is clamped.
float sanitizeFactor(float v, float lo, float hi, float fallback) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

// Part vertex in voxel units for a shape: vpm * (S ⊙ p), per axis.
void shapeVertex(const double p[3], const double s[3], double vpm, double out[3]) {
    for (int c = 0; c < 3; ++c) out[c] = vpm * (s[c] * p[c]);
}

// Triangle of a mesh primitive: calls f(group, triangle index in primitive, vertex index k,
// vertex position in glTF metres) for every corner; the soup builders use these.
template <typename Map>
void appendMesh(const GltfModel& m, uint32_t materialCount, int32_t node, const Map& map, TriangleSoup& out) {
    const GltfMesh& mesh = m.meshes[static_cast<size_t>(m.nodes[static_cast<size_t>(node)].mesh)];
    for (const GltfPrimitive& prim : mesh.primitives) {
        const uint32_t group = prim.material >= 0 ? static_cast<uint32_t>(prim.material) : materialCount;
        const size_t triangles = prim.indices.size() / 3;
        for (size_t t = 0; t < triangles; ++t) {
            SoupTriangle tri;
            tri.group = group;
            for (size_t k = 0; k < 3; ++k) {
                const size_t v = prim.indices[3 * t + k];
                const double p[3] = {prim.positions[3 * v], prim.positions[3 * v + 1], prim.positions[3 * v + 2]};
                map(p, tri.p[k]);
                if (!prim.uvs.empty()) {
                    tri.uv[k][0] = prim.uvs[2 * v];
                    tri.uv[k][1] = prim.uvs[2 * v + 1];
                }
                if (!prim.colors.empty()) {
                    for (size_t c = 0; c < 4; ++c) tri.colour[k][c] = prim.colors[4 * v + c];
                }
            }
            out.triangles.push_back(tri);
        }
    }
}

// floor(min) - 1 over the non-degenerate triangles of a node's shape (the Voxelizer's
// boundsMin for the same soup), computed without building the soup.
ivec3 shapeLow(const GltfModel& m, int32_t node, const double s[3], double vpm) {
    const GltfMesh& mesh = m.meshes[static_cast<size_t>(m.nodes[static_cast<size_t>(node)].mesh)];
    double mn[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    bool any = false;
    for (const GltfPrimitive& prim : mesh.primitives) {
        const size_t triangles = prim.indices.size() / 3;
        for (size_t t = 0; t < triangles; ++t) {
            double p[3][3];
            for (size_t k = 0; k < 3; ++k) {
                const size_t v = prim.indices[3 * t + k];
                const double raw[3] = {prim.positions[3 * v], prim.positions[3 * v + 1], prim.positions[3 * v + 2]};
                shapeVertex(raw, s, vpm, p[k]);
            }
            const double e1[3] = {p[1][0] - p[0][0], p[1][1] - p[0][1], p[1][2] - p[0][2]};
            const double e2[3] = {p[2][0] - p[0][0], p[2][1] - p[0][1], p[2][2] - p[0][2]};
            const double cx = e1[1] * e2[2] - e1[2] * e2[1];
            const double cy = e1[2] * e2[0] - e1[0] * e2[2];
            const double cz = e1[0] * e2[1] - e1[1] * e2[0];
            if (!(std::sqrt(cx * cx + cy * cy + cz * cz) > kDegenerateArea)) continue;
            any = true;
            for (size_t k = 0; k < 3; ++k)
                for (int c = 0; c < 3; ++c) mn[c] = std::min(mn[c], p[k][c]);
        }
    }
    if (!any) return ivec3(0, 0, 0);
    return ivec3(static_cast<int32_t>(std::floor(mn[0])) - 1, static_cast<int32_t>(std::floor(mn[1])) - 1,
                 static_cast<int32_t>(std::floor(mn[2])) - 1);
}

// Rotation matrix (row-major, unit columns) to a unit quaternion (x, y, z, w), double.
void quatFromMatrix(const double r[3][3], double q[4]) {
    const double trace = r[0][0] + r[1][1] + r[2][2];
    if (trace > 0.0) {
        const double s = std::sqrt(trace + 1.0) * 2.0;
        q[3] = 0.25 * s;
        q[0] = (r[2][1] - r[1][2]) / s;
        q[1] = (r[0][2] - r[2][0]) / s;
        q[2] = (r[1][0] - r[0][1]) / s;
    } else if (r[0][0] > r[1][1] && r[0][0] > r[2][2]) {
        const double s = std::sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0;
        q[3] = (r[2][1] - r[1][2]) / s;
        q[0] = 0.25 * s;
        q[1] = (r[0][1] + r[1][0]) / s;
        q[2] = (r[0][2] + r[2][0]) / s;
    } else if (r[1][1] > r[2][2]) {
        const double s = std::sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0;
        q[3] = (r[0][2] - r[2][0]) / s;
        q[0] = (r[0][1] + r[1][0]) / s;
        q[1] = 0.25 * s;
        q[2] = (r[1][2] + r[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0;
        q[3] = (r[1][0] - r[0][1]) / s;
        q[0] = (r[0][2] + r[2][0]) / s;
        q[1] = (r[1][2] + r[2][1]) / s;
        q[2] = 0.25 * s;
    }
    const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (int c = 0; c < 4; ++c) q[c] /= len;
}

// Placement rotation as an affine (rotation only) for applying R(q_place) to vectors.
Affine rotationOf(const double q[4]) {
    Trs t;
    for (int c = 0; c < 4; ++c) t.r[c] = q[c];
    return affineFromTrs(t);
}

// The parts of a loaded model (partNodes order) with their rest scales and pivots.
void partRests(const GltfModel& m, double vpm, std::vector<PartRest>& out) {
    out.clear();
    const std::vector<Affine> rest = restPose(m);
    for (int32_t node : partNodes(m)) {
        PartRest part;
        part.node = node;
        restScale(rest[static_cast<size_t>(node)], part.scale);
        const ivec3 lo = shapeLow(m, node, part.scale, vpm);
        part.pivot = vec3(static_cast<float>(-lo.x), static_cast<float>(-lo.y), static_cast<float>(-lo.z));
        out.push_back(part);
    }
}

} // namespace

// The load-time part cache (declared in model.hpp as VoxelModel::PartCache).
struct VoxelModel::PartCache {
    size_t nodeCount = 0;      // the model's node count at load (a guard against misuse)
    double voxelsPerMetre = 0.0;
    std::vector<PartRest> parts;
};

// ---------------------------------------------------------------------------------------------
// VoxelModel
// ---------------------------------------------------------------------------------------------

bool VoxelModel::load(const std::filesystem::path& path, MaterialTable& table, const ModelSettings& settings,
                      std::string* error) {
    if (!(settings.voxelsPerMetre > 0.0) || !(settings.paletteVoxelsPerMetre > 0.0)) {
        if (error) *error = "model: voxels per metre must be positive";
        return false;
    }
    if (!validObjectScale(settings.objectScale)) {
        if (error) *error = "model: objectScale must be 1, 2, 4 or 8";
        return false;
    }
    m_groups.clear();
    m_parts.reset();
    if (!loadGltf(path, m_gltf, error)) return false;
    m_settings = settings;

    const size_t nm = m_gltf.materials.size();
    m_groups.assign(nm + 1, SoupGroup{});
    std::vector<float> roughness(nm + 1, 1.0f), metallic(nm + 1, 0.0f);
    std::vector<MaterialInfo> infos(nm + 1, MaterialInfo{});
    for (size_t g = 0; g < nm; ++g) {
        const GltfMaterial& gm = m_gltf.materials[g];
        SoupGroup& sg = m_groups[g];
        const GltfTextureRef& bt = gm.baseColorTexture;
        if (bt.image >= 0 && static_cast<size_t>(bt.image) < m_gltf.images.size() &&
            !m_gltf.images[static_cast<size_t>(bt.image)].empty()) {
            sg.baseColor = &m_gltf.images[static_cast<size_t>(bt.image)];
        }
        sg.wrapS = bt.wrapS;
        sg.wrapT = bt.wrapT;
        // Material values are sanitized before anything uses them (model.hpp): non-finite
        // factors take the glTF defaults, the rest are clamped to their ranges.
        for (int c = 0; c < 4; ++c) sg.baseColorFactor[c] = sanitizeFactor(gm.baseColorFactor[c], -1e30f, 1e30f, 1.0f);
        const GltfTextureRef& et = gm.emissiveTexture;
        if (et.image >= 0 && static_cast<size_t>(et.image) < m_gltf.images.size() &&
            !m_gltf.images[static_cast<size_t>(et.image)].empty()) {
            sg.emissive = &m_gltf.images[static_cast<size_t>(et.image)];
        }
        sg.emissiveWrapS = et.wrapS;
        sg.emissiveWrapT = et.wrapT;
        for (int c = 0; c < 3; ++c) sg.emissiveFactor[c] = sanitizeFactor(gm.emissiveFactor[c], 0.0f, 1e4f, 0.0f);
        sg.cutout = gm.alphaMode != GltfAlphaMode::Opaque;
        sg.alphaCutoff = sanitizeFactor(gm.alphaCutoff, -1e30f, 1e30f, 0.5f);
        roughness[g] = sanitizeFactor(gm.roughness, 0.0f, 1.0f, 1.0f);
        metallic[g] = sanitizeFactor(gm.metallic, 0.0f, 1.0f, 1.0f);
        infos[g].transmission = sanitizeFactor(gm.transmission, 0.0f, 1.0f, 0.0f);
        infos[g].ior = sanitizeFactor(gm.ior, 1.0f, 4.0f, 1.5f);
    }

    // Palette pass: sample the rest-pose soup, median-cut each group's base colours.
    TriangleSoup soup;
    buildSoup(-1, 0.0, Placement{}, soup);
    const double vpm = m_settings.voxelsPerMetre;
    const double spacing = 0.4 * vpm / std::min(vpm, m_settings.paletteVoxelsPerMetre);
    std::vector<ColourSample> samples;
    sampleColours(soup, spacing, samples);
    // The samples of each group, in sample order (one pass over the samples, not one per group).
    std::vector<std::vector<size_t>> byGroup(nm + 1);
    for (size_t i = 0; i < samples.size(); ++i) {
        if (samples[i].group < byGroup.size()) byGroup[samples[i].group].push_back(i);
    }

    const uint32_t maxColours = std::max<uint32_t>(1, m_settings.maxColoursPerGroup);
    for (size_t g = 0; g <= nm; ++g) {
        std::vector<Rgb8> base;
        for (size_t i : byGroup[g]) base.push_back(samples[i].base);
        SoupGroup& sg = m_groups[g];
        std::vector<Rgb8> colours;
        if (base.empty()) {
            const Rgb8 c{linearToSrgb8(sg.baseColorFactor[0]), linearToSrgb8(sg.baseColorFactor[1]),
                         linearToSrgb8(sg.baseColorFactor[2])};
            colours.push_back(c);
        } else {
            colours = medianCut(base, maxColours);
        }
        // Emission per palette colour: the mean of the samples nearest to it.
        std::vector<float> sum(colours.size() * 3, 0.0f);
        std::vector<uint32_t> count(colours.size(), 0);
        // nearestColour depends only on the colour: each distinct sample colour is searched once.
        std::unordered_map<uint32_t, uint32_t> nearest;
        for (size_t i : byGroup[g]) {
            const ColourSample& s = samples[i];
            const uint32_t key = (uint32_t(s.base.r) << 16) | (uint32_t(s.base.g) << 8) | uint32_t(s.base.b);
            auto found = nearest.find(key);
            if (found == nearest.end()) found = nearest.emplace(key, nearestColour(colours, s.base)).first;
            const uint32_t j = found->second;
            for (int c = 0; c < 3; ++c) sum[size_t(j) * 3 + size_t(c)] += s.emission[c];
            ++count[j];
        }
        sg.palette.clear();
        for (size_t j = 0; j < colours.size(); ++j) {
            float emission[3];
            for (int c = 0; c < 3; ++c) {
                if (count[j] > 0) {
                    emission[c] = static_cast<float>(m_settings.emissionScale) *
                                  (sum[j * 3 + size_t(c)] / static_cast<float>(count[j]));
                } else {
                    emission[c] = static_cast<float>(m_settings.emissionScale) * sg.emissiveFactor[c];
                }
            }
            const Rgb8 c = colours[j];
            GpuMaterial gm{};
            gm.albedo = vec3(srgbToLinear(c.r), srgbToLinear(c.g), srgbToLinear(c.b));
            gm.roughness = roughness[g];
            gm.emission = vec3(emission[0], emission[1], emission[2]);
            gm.metallic = metallic[g];
            PaletteEntry entry;
            entry.colour = c;
            entry.material = table.intern(gm, infos[g]);
            sg.palette.push_back(entry);
        }
    }
    auto cache = std::make_shared<PartCache>();
    cache->nodeCount = m_gltf.nodes.size();
    cache->voxelsPerMetre = vpm;
    // The pivots are in the parts' own voxels: the parts are voxelized at vpm / objectScale.
    partRests(m_gltf, partVoxelsPerMetre(m_settings), cache->parts);
    m_parts = std::move(cache);
    return true;
}

int32_t VoxelModel::animation(std::string_view name) const {
    for (size_t i = 0; i < m_gltf.animations.size(); ++i) {
        if (m_gltf.animations[i].name == name) return static_cast<int32_t>(i);
    }
    return -1;
}

void VoxelModel::buildSoup(int32_t animation, double time, const Placement& placement, TriangleSoup& out) const {
    out.groups = m_groups;
    out.triangles.clear();
    std::vector<Affine> local, world;
    evaluatePose(m_gltf, animation, time, local);
    worldTransforms(m_gltf, local, world);
    const Affine rot = rotationOf(placement.rotation);
    const double vpm = m_settings.voxelsPerMetre;
    const uint32_t materialCount = static_cast<uint32_t>(m_gltf.materials.size());
    const std::vector<uint8_t> in = sceneNodes(m_gltf);
    for (size_t n = 0; n < m_gltf.nodes.size(); ++n) {
        if (!in[n] || m_gltf.nodes[n].mesh < 0) continue;
        const Affine& w = world[n];
        appendMesh(m_gltf, materialCount, static_cast<int32_t>(n),
                   [&](const double p[3], double dst[3]) {
                       double q[3];
                       affineApply(w, p, q);
                       for (double& v : q) v *= vpm;
                       double r[3];
                       affineApplyVector(rot, q, r);
                       for (int c = 0; c < 3; ++c) dst[c] = placement.position[c] + r[c];
                   },
                   out);
    }
    markClosed(out);
}

void VoxelModel::boundsMetres(double min[3], double max[3]) const {
    const std::vector<Affine> rest = restPose(m_gltf);
    const std::vector<uint8_t> in = sceneNodes(m_gltf);
    double mn[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity()};
    double mx[3] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                    -std::numeric_limits<double>::infinity()};
    bool any = false;
    for (size_t n = 0; n < m_gltf.nodes.size(); ++n) {
        if (!in[n] || m_gltf.nodes[n].mesh < 0) continue;
        const GltfMesh& mesh = m_gltf.meshes[static_cast<size_t>(m_gltf.nodes[n].mesh)];
        for (const GltfPrimitive& prim : mesh.primitives) {
            // Only the corners of non-degenerate triangles count (as the voxelizer's bounds do).
            for (size_t t = 0; t + 2 < prim.indices.size(); t += 3) {
                double q[3][3];
                for (size_t k = 0; k < 3; ++k) {
                    const size_t v = prim.indices[t + k];
                    const double p[3] = {prim.positions[3 * v], prim.positions[3 * v + 1], prim.positions[3 * v + 2]};
                    affineApply(rest[n], p, q[k]);
                }
                if (!nonDegenerate(q[0], q[1], q[2])) continue;
                for (const auto& corner : q)
                    for (int c = 0; c < 3; ++c) {
                        mn[c] = std::min(mn[c], corner[c]);
                        mx[c] = std::max(mx[c], corner[c]);
                    }
                any = true;
            }
        }
    }
    for (int c = 0; c < 3; ++c) {
        min[c] = any ? mn[c] : 0.0;
        max[c] = any ? mx[c] : 0.0;
    }
}

bool VoxelModel::buildParts(std::vector<Part>& out, std::string* error) const {
    out.clear();
    const std::vector<Affine> rest = restPose(m_gltf);
    // M13c: the parts are voxelized at vpm / objectScale (their voxels are objectScale world voxels
    // across; partTransforms scales them back up by the same factor).
    const double vpm = partVoxelsPerMetre(m_settings);
    const uint32_t materialCount = static_cast<uint32_t>(m_gltf.materials.size());
    for (int32_t node : partNodes(m_gltf)) {
        const Affine& w = rest[static_cast<size_t>(node)];
        double s[3];
        restScale(w, s);
        TriangleSoup shape;
        shape.groups = m_groups;
        appendMesh(m_gltf, materialCount, node,
                   [&](const double p[3], double dst[3]) { shapeVertex(p, s, vpm, dst); }, shape);
        markClosed(shape);
        Voxelizer vox(shape, m_settings.voxelize);
        const ivec3 lo = vox.empty() ? ivec3(0, 0, 0) : vox.boundsMin();
        const ivec3 hi = vox.empty() ? ivec3(0, 0, 0) : vox.boundsMax();
        const int32_t extent = std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
        uint32_t level = 1;
        while (level < 16 && voxel::levelSize(level) < extent) ++level;
        if (level > voxel::kMaxObjectRootLevel) {
            if (error) {
                *error = "model: part '" + m_gltf.nodes[static_cast<size_t>(node)].name + "' is larger than " +
                         std::to_string(voxel::levelSize(voxel::kMaxObjectRootLevel)) + " voxels";
            }
            return false;
        }
        Part part;
        part.node = node;
        part.shape = std::make_shared<voxel::VoxelTree>(level);
        if (!vox.empty()) {
            // The whole part, threaded (Voxelizer::voxelize, the same voxels as voxelizeInto), in z
            // slabs so that the temporary list holds one slab at a time. The slab edges are multiples
            // of kSlab (itself a multiple of the voxelizer's 64-voxel blocks), so no block lies on two
            // slabs and none is computed twice: the first slab is the part of the first kSlab-aligned
            // range that the bounds cover.
            constexpr int32_t kSlab = 256;
            std::vector<VoxelOut> slab;
            for (int32_t z = lo.z; z < hi.z;) {
                const int32_t aligned = z - (((z % kSlab) + kSlab) % kSlab); // the slab's aligned start
                const int32_t zEnd = std::min(hi.z, aligned + kSlab);
                slab.clear();
                vox.voxelize(ivec3(lo.x, lo.y, z), ivec3(hi.x, hi.y, zEnd), slab, 0);
                z = zEnd;
                for (const VoxelOut& v : slab) {
                    const ivec3 q = v.p - lo;
                    if (part.shape->contains(q)) part.shape->set(q, v.attr);
                }
            }
        }
        part.pivot = vec3(static_cast<float>(-lo.x), static_cast<float>(-lo.y), static_cast<float>(-lo.z));
        out.push_back(std::move(part));
    }
    return true;
}

void VoxelModel::partTransforms(int32_t animation, double time, const Placement& placement,
                                std::vector<voxel::RigidTransform>& out) const {
    out.clear();
    // Parts, rest scales and pivots come from the load-time cache: this is O(parts) plus the
    // pose evaluation (no triangles, no rest pose). Nothing without a loaded model.
    const std::shared_ptr<const PartCache> cache = m_parts;
    if (!cache || cache->nodeCount != m_gltf.nodes.size() || cache->voxelsPerMetre != m_settings.voxelsPerMetre) {
        return;
    }
    std::vector<Affine> local, world;
    evaluatePose(m_gltf, animation, time, local);
    worldTransforms(m_gltf, local, world);
    const double vpm = m_settings.voxelsPerMetre;
    const Affine placeRot = rotationOf(placement.rotation);
    const double qp[4] = {placement.rotation[0], placement.rotation[1], placement.rotation[2], placement.rotation[3]};
    const voxel::quat qPlace{static_cast<float>(qp[0]), static_cast<float>(qp[1]), static_cast<float>(qp[2]),
                             static_cast<float>(qp[3])};
    out.reserve(cache->parts.size());
    for (const PartRest& part : cache->parts) {
        const Affine& w = world[static_cast<size_t>(part.node)];
        // The node's rotation: its 3x3 with the rest scale (sign included) divided out.
        double r[3][3];
        for (int row = 0; row < 3; ++row) {
            for (int c = 0; c < 3; ++c) {
                r[row][c] = part.scale[c] != 0.0 ? w.m[row][c] / part.scale[c] : (row == c ? 1.0 : 0.0);
            }
        }
        double qn[4];
        quatFromMatrix(r, qn);
        const voxel::quat qNode{static_cast<float>(qn[0]), static_cast<float>(qn[1]), static_cast<float>(qn[2]),
                                static_cast<float>(qn[3])};
        // Position: placement + R(q_place) * (vpm * the node's translation).
        const double t[3] = {vpm * w.m[0][3], vpm * w.m[1][3], vpm * w.m[2][3]};
        double rt[3];
        affineApplyVector(placeRot, t, rt);
        voxel::RigidTransform tr;
        tr.rotation = voxel::quatMultiply(qPlace, qNode);
        tr.position = vec3(static_cast<float>(placement.position[0] + rt[0]),
                           static_cast<float>(placement.position[1] + rt[1]),
                           static_cast<float>(placement.position[2] + rt[2]));
        tr.pivot = part.pivot;
        // M13c: each part voxel is objectScale world voxels across (the parts were voxelized at
        // vpm / objectScale, so their size in the world is unchanged).
        tr.scale = static_cast<float>(m_settings.objectScale);
        out.push_back(tr);
    }
}

// ---------------------------------------------------------------------------------------------
// FlatGroundSource
// ---------------------------------------------------------------------------------------------

FlatGroundSource::FlatGroundSource(ivec3 min, ivec3 max, uint16_t material)
    : m_min(min), m_max(max), m_material(material) {}

bool FlatGroundSource::mayHaveContent(ivec3 chunkMin) const {
    const ivec3 cMax = chunkMin + ivec3(kChunkSize);
    return chunkMin.x < m_max.x && cMax.x > m_min.x && chunkMin.y < m_max.y && cMax.y > m_min.y &&
           chunkMin.z < m_max.z && cMax.z > m_min.z;
}

bool FlatGroundSource::contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const {
    if (!(x < m_max.x && x + kChunkSize > m_min.x && z < m_max.z && z + kChunkSize > m_min.z)) return false;
    yMin = m_min.y;
    yMax = m_max.y;
    return true;
}

void FlatGroundSource::generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, voxel::VoxelTree& chunk) const {
    const ivec3 wMin = max(m_min, chunkMin + localMin);
    const ivec3 wMax = min(m_max, chunkMin + localMax);
    if (wMin.x >= wMax.x || wMin.y >= wMax.y || wMin.z >= wMax.z) return;
    chunk.fillBox(wMin - chunkMin, wMax - chunkMin, voxel::VoxelAttr{m_material, 0});
}

uint32_t FlatGroundSource::coarseLevels(uint32_t keepLevel) const { return coarseLevelsFor(keepLevel); }


namespace {
// The exact recursive majority of an axis-aligned box. A cube of side 2^halvings holds the box
// [lo, hi) (cube-local voxel coordinates; clipped to the cube); the cube's value is its 8
// octants' values, solid iff at least 4 of them are (the LOD collapse rule, lod.hpp), down to a
// voxel (solid iff inside the box). Empty and full cubes answer at once; octants with the same
// box relative to their own cube (the usual case, a box edge crosses at most a few of them) are
// evaluated once, so a slab costs O(2^halvings) calls.
bool boxMajority(uint32_t halvings, const int64_t lo[3], const int64_t hi[3]) {
    const int64_t side = int64_t(1) << halvings;
    int64_t l[3], h[3];
    int64_t vol = 1;
    for (int a = 0; a < 3; ++a) {
        l[a] = std::max<int64_t>(lo[a], 0);
        h[a] = std::min<int64_t>(hi[a], side);
        if (l[a] >= h[a]) return false;
        vol *= h[a] - l[a];
    }
    if (halvings == 0 || vol == side * side * side) return true;
    const int64_t half = side / 2;
    int64_t rel[2][3][2]; // [child index along the axis][axis][lo, hi], relative to the child cube
    for (int a = 0; a < 3; ++a)
        for (int c = 0; c < 2; ++c) {
            rel[c][a][0] = l[a] - c * half;
            rel[c][a][1] = h[a] - c * half;
        }
    bool value[8];
    int solid = 0;
    for (int k = 0; k < 8; ++k) {
        int64_t cLo[3], cHi[3];
        for (int a = 0; a < 3; ++a) {
            const int c = (k >> a) & 1;
            cLo[a] = rel[c][a][0];
            cHi[a] = rel[c][a][1];
        }
        int same = -1;
        for (int j = 0; j < k && same < 0; ++j) {
            bool eq = true;
            for (int a = 0; a < 3; ++a) {
                const int c = (j >> a) & 1;
                if (rel[c][a][0] != cLo[a] || rel[c][a][1] != cHi[a]) eq = false;
            }
            if (eq) same = j;
        }
        value[k] = same >= 0 ? value[same] : boxMajority(halvings - 1, cLo, cHi);
        solid += value[k] ? 1 : 0;
    }
    return solid >= 4;
}
} // namespace

namespace {
// Length of the overlap of [c, c + s) with [a, b).
int64_t overlapLength(int64_t c, int64_t s, int64_t a, int64_t b) {
    return std::max<int64_t>(0, std::min(c + s, b) - std::max(c, a));
}
} // namespace

void FlatGroundSource::generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                                      voxel::VoxelTree& coarse) const {
    TV_ASSERT(levels >= 1 && levels <= kMaxCoarseLevels, "levels=%u", levels);
    const int64_t s = int64_t(1) << (2 * levels);      // cube side in voxels
    // Coarse world voxel = world / s (chunkMin is a multiple of 256, so of s); the tree's voxel =
    // coarse world - base.
    const int64_t bx = chunkMin.x / s, by = chunkMin.y / s, bz = chunkMin.z / s;
    const int64_t x0 = bx + localMin.x, x1 = bx + localMax.x;
    const int64_t y0 = by + localMin.y, y1 = by + localMax.y;
    const int64_t z0 = bz + localMin.z, z1 = bz + localMax.z;
    const voxel::VoxelAttr attr{m_material, 0};
    // A coarse voxel is solid iff the exact LOD collapse of its cube is (boxMajority over 2f
    // halvings), so the coarse tree's groups equal those of the full chunk's truncated tree: a
    // ground thinner than half a cube survives wherever the collapse keeps it. Per row (fixed y, z)
    // the solid cells form runs in x, each written as one box. A cell fully inside the x range
    // has the value of the row's interior cell (cached); only the (at most two) edge cells and the
    // cells with a partial y or z extent need their own evaluation.
    const uint32_t halvings = 2 * levels;
    for (int64_t cz = z0; cz < z1; ++cz) {
        const int64_t oz = overlapLength(cz * s, s, m_min.z, m_max.z);
        if (oz == 0) continue;
        for (int64_t cy = y0; cy < y1; ++cy) {
            if (overlapLength(cy * s, s, m_min.y, m_max.y) == 0) continue;
            int8_t interior = -1; // value of a cell inside the x range (-1: not evaluated yet)
            int64_t runStart = -1;
            for (int64_t cx = x0; cx <= x1; ++cx) {
                bool solid = false;
                if (cx < x1 && overlapLength(cx * s, s, m_min.x, m_max.x) > 0) {
                    const bool inside = cx * s >= m_min.x && (cx + 1) * s <= m_max.x;
                    if (inside && interior >= 0) {
                        solid = interior != 0;
                    } else {
                        const int64_t lo[3] = {m_min.x - cx * s, m_min.y - cy * s, m_min.z - cz * s};
                        const int64_t hi[3] = {m_max.x - cx * s, m_max.y - cy * s, m_max.z - cz * s};
                        solid = boxMajority(halvings, lo, hi);
                        if (inside) interior = solid ? 1 : 0;
                    }
                }
                if (solid && runStart < 0) runStart = cx;
                if (!solid && runStart >= 0) {
                    coarse.fillBox(ivec3(static_cast<int32_t>(runStart - bx), static_cast<int32_t>(cy - by),
                                         static_cast<int32_t>(cz - bz)),
                                   ivec3(static_cast<int32_t>(cx - bx), static_cast<int32_t>(cy - by + 1),
                                         static_cast<int32_t>(cz - bz + 1)),
                                   attr);
                    runStart = -1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// ModelSceneSource
// ---------------------------------------------------------------------------------------------

struct ModelSceneSource::Placed {
    // One coarse voxelizer (M13e): the soup scaled by 1 / 4^f with the model's settings. The
    // soup is declared before the voxelizer, which keeps a reference to it (destroyed after).
    struct Coarse {
        TriangleSoup soup;
        std::unique_ptr<Voxelizer> vox;
        ivec3 min{};
        ivec3 max{};
        bool active = false;
    };
    // Keeps the model alive: the soup's group colours point into its images.
    ModelInstance instance;
    TriangleSoup soup;
    std::unique_ptr<Voxelizer> vox;
    ivec3 min{};
    ivec3 max{};
    bool active = false;
    // Coarse voxelizers per level f (index f, 1..kMaxCoarseLevels), built on first use.
    mutable std::array<std::once_flag, kMaxCoarseLevels + 1> coarseOnce;
    mutable std::array<std::unique_ptr<Coarse>, kMaxCoarseLevels + 1> coarseSlots;

    // The coarse voxelizer for level f (1 <= f <= kMaxCoarseLevels); built once (call_once), so
    // concurrent callers share it. Requires active.
    const Coarse& coarseOf(uint32_t f, std::atomic<size_t>& builds) const {
        std::call_once(coarseOnce[f], [&] {
            auto c = std::make_unique<Coarse>();
            const double side = static_cast<double>(voxel::levelSize(f)); // 4^f, exact in double
            c->soup.groups = soup.groups;
            c->soup.triangles = soup.triangles;
            for (SoupTriangle& tri : c->soup.triangles)
                for (auto& corner : tri.p)
                    for (double& v : corner) v /= side;
            VoxelizeSettings settings = instance.model->settings().voxelize;
            // The shell depth is in voxels of the grid: a coarse voxel is `side` voxels, so the
            // kept depth shrinks with it (below half a voxel only the surface voxels stay: the
            // shell of the full density is a few voxels, far less than a coarse voxel). A depth of
            // 0 (every interior voxel kept) stays 0.
            if (settings.fill == Fill::Solid && settings.shellDepth > 0.0)
                settings.shellDepth /= side;
            c->vox = std::make_unique<Voxelizer>(c->soup, settings);
            if (!c->vox->empty()) {
                c->active = true;
                c->min = c->vox->boundsMin();
                c->max = c->vox->boundsMax();
            }
            coarseSlots[f] = std::move(c);
            builds.fetch_add(1, std::memory_order_relaxed);
        });
        return *coarseSlots[f];
    }
};

ModelSceneSource::ModelSceneSource(std::shared_ptr<const voxel::ChunkSource> ground,
                                   std::vector<ModelInstance> instances)
    : m_ground(std::move(ground)) {
    bool any = false;
    auto grow = [&](ivec3 lo, ivec3 hi) {
        if (!any) {
            m_min = lo;
            m_max = hi;
            any = true;
        } else {
            m_min = min(m_min, lo);
            m_max = max(m_max, hi);
        }
    };
    if (m_ground) {
        grow(m_ground->boundsMin(), m_ground->boundsMax());
    }
    for (const ModelInstance& inst : instances) {
        auto p = std::make_shared<Placed>();
        p->instance = inst;
        if (inst.model) {
            inst.model->buildSoup(inst.animation, inst.time, inst.placement, p->soup);
            p->vox = std::make_unique<Voxelizer>(p->soup, inst.model->settings().voxelize);
            if (!p->vox->empty()) {
                p->active = true;
                p->min = p->vox->boundsMin();
                p->max = p->vox->boundsMax();
                grow(p->min, p->max);
            }
        }
        m_placed.push_back(std::move(p));
    }
}

ivec3 ModelSceneSource::boundsMin() const { return m_min; }
ivec3 ModelSceneSource::boundsMax() const { return m_max; }

static int32_t floorDivInt(int32_t a, int32_t b) { // b > 0
    int32_t q = a / b;
    return (a % b != 0 && a < 0) ? q - 1 : q;
}

// Does instance p possibly have voxels in the world box [lo, hi)? Its bounds first, then the
// Voxelizer's triangle test (M13d).
template <class P>
static bool placedMayHave(const P& p, ivec3 lo, ivec3 hi) {
    if (!p.active) return false;
    if (!(lo.x < p.max.x && hi.x > p.min.x && lo.y < p.max.y && hi.y > p.min.y && lo.z < p.max.z &&
          hi.z > p.min.z))
        return false;
    return p.vox->mayHaveVoxels(lo, hi);
}

bool ModelSceneSource::mayHaveContent(ivec3 chunkMin) const {
    if (m_ground && m_ground->mayHaveContent(chunkMin)) return true;
    const ivec3 cMax = chunkMin + ivec3(kChunkSize);
    for (const auto& p : m_placed)
        if (placedMayHave(*p, chunkMin, cMax)) return true;
    return false;
}

bool ModelSceneSource::contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const {
    bool any = false;
    int32_t lo = 0, hi = 0;
    auto take = [&](int32_t a, int32_t b) {
        if (!any) {
            lo = a;
            hi = b;
            any = true;
        } else {
            lo = std::min(lo, a);
            hi = std::max(hi, b);
        }
    };
    if (m_ground) {
        int32_t a = 0, b = 0;
        if (m_ground->contentRange(x, z, a, b)) take(a, b);
    }
    for (const auto& p : m_placed) {
        if (!p->active) continue;
        if (!(x < p->max.x && x + kChunkSize > p->min.x && z < p->max.z && z + kChunkSize > p->min.z))
            continue;
        // The y range of the chunks of this column where the instance may have voxels (chunk
        // rows are multiples of kChunkSize; the range is rounded to whole chunks, inside the
        // instance's bounds).
        const int32_t y0 = floorDivInt(p->min.y, kChunkSize) * kChunkSize;
        int32_t first = 0, last = 0;
        bool have = false;
        for (int32_t y = y0; y < p->max.y; y += kChunkSize) {
            if (!placedMayHave(*p, ivec3(x, y, z), ivec3(x + kChunkSize, y + kChunkSize, z + kChunkSize)))
                continue;
            if (!have) first = y;
            last = y + kChunkSize;
            have = true;
        }
        if (have) take(std::max(first, p->min.y), std::min(last, p->max.y));
    }
    if (!any) return false;
    yMin = lo;
    yMax = hi;
    return true;
}

void ModelSceneSource::generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, voxel::VoxelTree& chunk) const {
    if (m_ground) m_ground->generate(chunkMin, localMin, localMax, chunk);
    const ivec3 wMin = chunkMin + localMin;
    const ivec3 wMax = chunkMin + localMax;
    const ivec3 offset = ivec3(0, 0, 0) - chunkMin;
    for (const auto& p : m_placed) {
        if (!placedMayHave(*p, wMin, wMax)) continue;
        p->vox->voxelizeInto(wMin, wMax, offset, chunk);
    }
}

uint32_t ModelSceneSource::coarseLevels(uint32_t keepLevel) const {
    const uint32_t f = coarseLevelsFor(keepLevel);
    // The ground's coarse generation is part of this one: without it, no coarse generation.
    if (f == 0 || (m_ground && m_ground->coarseLevels(keepLevel) != f)) return 0;
    return f;
}

void ModelSceneSource::generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                                      voxel::VoxelTree& coarse) const {
    TV_ASSERT(levels >= 1 && levels <= kMaxCoarseLevels, "levels=%u", levels);
    TV_ASSERT(!m_ground || m_ground->coarseLevels(levels + 1) == levels, "levels=%u", levels);
    if (m_ground) m_ground->generateCoarse(chunkMin, levels, localMin, localMax, coarse);
    // Coarse world voxel = world / 4^f (chunkMin is a multiple of 256, so of 4^f); the tree's
    // voxel = coarse world - base, as generate's offset.
    const int32_t side = voxel::levelSize(levels);
    const ivec3 base(chunkMin.x / side, chunkMin.y / side, chunkMin.z / side);
    const ivec3 wMin = base + localMin;
    const ivec3 wMax = base + localMax;
    const ivec3 offset = ivec3(0, 0, 0) - base;
    for (const auto& p : m_placed) {
        if (!p->active) continue;
        // Conservative coarse bounds of the model (its coarse voxelizer's bounds lie inside them):
        // a model whose box misses the window never builds its coarse voxelizer.
        const ivec3 cLo(floorDivInt(p->min.x, side) - 2, floorDivInt(p->min.y, side) - 2,
                        floorDivInt(p->min.z, side) - 2);
        const ivec3 cHi(floorDivInt(p->max.x, side) + 3, floorDivInt(p->max.y, side) + 3,
                        floorDivInt(p->max.z, side) + 3);
        if (!(wMin.x < cHi.x && wMax.x > cLo.x && wMin.y < cHi.y && wMax.y > cLo.y && wMin.z < cHi.z &&
              wMax.z > cLo.z))
            continue;
        const Placed::Coarse& c = p->coarseOf(levels, m_coarseBuilds);
        if (!c.active || !c.vox->mayHaveVoxels(wMin, wMax)) continue;
        c.vox->voxelizeInto(wMin, wMax, offset, coarse);
    }
}

size_t ModelSceneSource::coarseBuilds() const { return m_coarseBuilds.load(std::memory_order_relaxed); }

size_t ModelSceneSource::instanceCount() const { return m_placed.size(); }

const ModelInstance& ModelSceneSource::instance(size_t i) const { return m_placed.at(i)->instance; }

void ModelSceneSource::instanceBounds(size_t i, ivec3& min, ivec3& max) const {
    const Placed& p = *m_placed.at(i);
    min = p.min;
    max = p.max;
}

// ---------------------------------------------------------------------------------------------
// modelScene
// ---------------------------------------------------------------------------------------------

std::shared_ptr<ModelSceneSource> modelScene(const std::vector<std::filesystem::path>& files, uint32_t size,
                                             const ModelSettings& settings, MaterialTable& table,
                                             world::SceneInfo* info, std::string* error) {
    if (size < 1024 || size > 65536) {
        if (error) *error = "models: ground size must be 1024..65536 voxels";
        return nullptr;
    }
    const double vpm = settings.voxelsPerMetre;
    std::vector<std::shared_ptr<VoxelModel>> models;
    for (const auto& file : files) {
        auto model = std::make_shared<VoxelModel>();
        if (!model->load(file, table, settings, error)) return nullptr;
        models.push_back(std::move(model));
    }

    // Widths and depths (voxels, rounded down) of the metric bounds; 2 m between models, 4 m of
    // ground margin.
    const int64_t gap = static_cast<int64_t>(std::floor(2.0 * vpm));
    const int64_t margin = static_cast<int64_t>(std::floor(4.0 * vpm));
    std::vector<int64_t> width(models.size(), 0);
    std::vector<int64_t> depth(models.size(), 0);
    std::vector<std::array<double, 3>> mn(models.size()), mx(models.size());
    for (size_t k = 0; k < models.size(); ++k) {
        models[k]->boundsMetres(mn[k].data(), mx[k].data());
        width[k] = std::max<int64_t>(0, static_cast<int64_t>(std::floor(vpm * (mx[k][0] - mn[k][0]))));
        depth[k] = std::max<int64_t>(0, static_cast<int64_t>(std::floor(vpm * (mx[k][2] - mn[k][2]))));
    }
    int64_t totalWidth = 0;
    int64_t deepest = 0;
    for (size_t k = 0; k < models.size(); ++k) {
        totalWidth += width[k];
        deepest = std::max(deepest, depth[k]);
    }
    if (!models.empty()) totalWidth += gap * static_cast<int64_t>(models.size() - 1);

    // Ground: covers the row (plus margin) in x and the deepest model (plus margin) in z,
    // rounded up to even, never smaller than `size`.
    auto evenUp = [](int64_t v) { return v + (v & 1); };
    const int64_t gx = evenUp(std::max<int64_t>(size, totalWidth + margin));
    const int64_t gz = evenUp(std::max<int64_t>(size, deepest + margin));
    const int64_t worldSize = 65536;
    if (gx > worldSize || gz > worldSize) {
        if (error) *error = "models: the row does not fit in the 65536-voxel world";
        return nullptr;
    }

    // Placements and the bounds check (before any voxelizing): every model's voxel bounds, as
    // the voxelizer computes them (floor(min) - 1 .. floor(max) + 2 per axis), inside [0, 65536).
    std::vector<ModelInstance> instances;
    int64_t cursor = int64_t(kSceneCentre) - totalWidth / 2;
    for (size_t k = 0; k < models.size(); ++k) {
        ModelInstance inst;
        inst.model = models[k];
        inst.animation = -1;
        inst.time = 0.0;
        inst.placement.position[0] = static_cast<double>(cursor) - vpm * mn[k][0];
        inst.placement.position[1] = static_cast<double>(kGroundTop) - vpm * mn[k][1] + kGroundBias;
        inst.placement.position[2] = static_cast<double>(kSceneCentre) - vpm * 0.5 * (mn[k][2] + mx[k][2]);
        for (int c = 0; c < 3; ++c) {
            const double lo = std::floor(inst.placement.position[c] + vpm * mn[k][c]) - 1.0;
            const double hi = std::floor(inst.placement.position[c] + vpm * mx[k][c]) + 2.0;
            if (lo < 0.0 || hi > static_cast<double>(worldSize)) {
                if (error) *error = "models: a model leaves the 65536-voxel world";
                return nullptr;
            }
        }
        instances.push_back(inst);
        cursor += width[k] + gap;
    }

    const int32_t halfX = static_cast<int32_t>(gx / 2);
    const int32_t halfZ = static_cast<int32_t>(gz / 2);
    const ivec3 gMin(kSceneCentre - halfX, kGroundTop - 4, kSceneCentre - halfZ);
    const ivec3 gMax(kSceneCentre + halfX, kGroundTop, kSceneCentre + halfZ);
    auto ground = std::make_shared<FlatGroundSource>(gMin, gMax, static_cast<uint16_t>(world::kStone));

    auto scene = std::make_shared<ModelSceneSource>(ground, std::move(instances));
    if (!(scene->boundsMin().x >= 0 && scene->boundsMin().y >= 0 && scene->boundsMin().z >= 0 &&
          scene->boundsMax().x <= worldSize && scene->boundsMax().y <= worldSize &&
          scene->boundsMax().z <= worldSize)) {
        if (error) *error = "models: the scene leaves the 65536-voxel world";
        return nullptr;
    }

    if (info) {
        std::ostringstream text;
        text << "models: " << files.size() << " files, " << vpm << " voxels/m, ground " << size << " voxels";
        info->description = text.str();
        const double cameraZ = kSceneCentre + std::max(4.0 * vpm, 0.6 * static_cast<double>(totalWidth));
        info->defaultCamera.position = vec3(static_cast<float>(kSceneCentre),
                                            static_cast<float>(kGroundTop + 1.7 * vpm),
                                            static_cast<float>(cameraZ));
        info->defaultCamera.yaw = static_cast<float>(kPi);
        info->defaultCamera.pitch = static_cast<float>(-10.0 * kPi / 180.0);
    }
    return scene;
}

} // namespace tv::content
