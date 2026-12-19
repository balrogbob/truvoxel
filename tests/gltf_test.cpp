// M13: glTF reader tests (content/gltf.hpp): the Procibattle test assets, hand-built documents
// (data: uris) for the interpolation, strip/fan and normalized-integer rules, and the error cases.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <vector>

#include "content/gltf.hpp"
#include "test.hpp"

namespace {

using tv::content::Affine;
using tv::content::GltfModel;

std::filesystem::path dataPath(const char* name) {
    return std::filesystem::path(TV_TEST_DATA_DIR) / "content" / name;
}

std::span<const uint8_t> bytesOf(const std::string& s) {
    return {reinterpret_cast<const uint8_t*>(s.data()), s.size()};
}

// Little-endian byte builder for hand-made buffers.
struct Buf {
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u16(uint16_t v) {
        b.push_back(uint8_t(v & 0xFF));
        b.push_back(uint8_t(v >> 8));
    }
    void u32(uint32_t v) {
        for (int k = 0; k < 4; ++k) b.push_back(uint8_t((v >> (8 * k)) & 0xFF));
    }
    void f32(float v) { u32(std::bit_cast<uint32_t>(v)); }
};

std::string base64(const std::vector<uint8_t>& in) {
    static const char* const alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    for (; i + 2 < in.size(); i += 3) {
        const uint32_t v = (uint32_t(in[i]) << 16) | (uint32_t(in[i + 1]) << 8) | in[i + 2];
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += alphabet[v & 63];
    }
    if (i + 1 == in.size()) {
        const uint32_t v = uint32_t(in[i]) << 16;
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += "==";
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t(in[i]) << 16) | (uint32_t(in[i + 1]) << 8);
        out += alphabet[(v >> 18) & 63];
        out += alphabet[(v >> 12) & 63];
        out += alphabet[(v >> 6) & 63];
        out += '=';
    }
    return out;
}

// Replaces every "@DATA@" in `json` with a base64 data uri of `buf`.
std::string withData(std::string json, const std::vector<uint8_t>& buf) {
    const std::string key = "@DATA@";
    const std::string uri = "data:application/octet-stream;base64," + base64(buf);
    for (size_t p = json.find(key); p != std::string::npos; p = json.find(key, p + uri.size())) {
        json.replace(p, key.size(), uri);
    }
    return json;
}

// Parses a JSON document (no base directory); the error text is left in `error`.
bool parseText(const std::string& json, GltfModel& out, std::string& error) {
    return tv::content::parseGltf(bytesOf(json), {}, out, &error);
}

// A GLB container: header, JSON chunk (space padded to 4) and optional BIN chunk.
std::vector<uint8_t> makeGlb(const std::string& json, const std::vector<uint8_t>* bin) {
    std::string j = json;
    while (j.size() % 4 != 0) j += ' ';
    const size_t padded = bin ? (bin->size() + 3) & ~size_t(3) : 0;
    Buf out;
    out.u32(0x46546C67u);
    out.u32(2);
    out.u32(static_cast<uint32_t>(12 + 8 + j.size() + (bin ? 8 + padded : 0)));
    out.u32(static_cast<uint32_t>(j.size()));
    out.u32(0x4E4F534Au);
    for (char c : j) out.u8(static_cast<uint8_t>(c));
    if (bin) {
        out.u32(static_cast<uint32_t>(padded));
        out.u32(0x004E4942u);
        for (uint8_t v : *bin) out.u8(v);
        for (size_t k = bin->size(); k < padded; ++k) out.u8(0);
    }
    return out.b;
}

// One node with one mesh over a buffer whose bytes 0..35 are three VEC3 float positions
// (0,0,0), (1,0,0), (0,1,0); `extraViews` and `extraAccessors` are appended to the lists.
std::string triangleDoc(const std::string& extraViews, const std::string& extraAccessors,
                        const std::string& primitive, size_t bufferLength) {
    return R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":)" + std::to_string(bufferLength) + R"(,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36})" + extraViews + R"(],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]})" +
           extraAccessors + R"(],
"meshes":[{"primitives":[)" + primitive + R"(]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}],"scene":0})";
}

std::vector<uint8_t> trianglePositions() {
    Buf b;
    b.f32(0.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(1.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(0.0f); b.f32(1.0f); b.f32(0.0f);
    return b.b;
}

bool nearly(double a, double b, double tol = 1e-5) {
    return std::fabs(a - b) <= tol;
}

const tv::content::GltfPrimitive& firstPrimitive(const GltfModel& m) {
    return m.meshes.at(0).primitives.at(0);
}

// Parses `json` as a .gltf file in directory `dir` (relative uris resolve there).
bool parseIn(const std::filesystem::path& dir, const std::string& json, GltfModel& out, std::string& error) {
    return tv::content::parseGltf(bytesOf(json), dir, out, &error);
}

// Rotation matrix entries of a node's local transform.
Affine restOf(const GltfModel& m, int32_t node) {
    std::vector<Affine> local;
    tv::content::evaluatePose(m, -1, 0.0, local);
    return local.at(static_cast<size_t>(node));
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Procibattle assets
// ---------------------------------------------------------------------------------------------

TV_TEST(gltf_load_car_sedan) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("car_sedan.glb"), m, &error));
    TV_CHECK_EQ(m.nodes.size(), size_t(5));
    TV_CHECK_EQ(m.meshes.size(), size_t(5));
    TV_CHECK_EQ(m.materials.size(), size_t(2));
    TV_REQUIRE(m.roots.size() == 1);
    TV_CHECK_EQ(m.roots[0], 0);
    TV_CHECK_EQ(m.nodes[0].name, std::string("body"));
    TV_CHECK_EQ(m.nodes[0].children.size(), size_t(4));
    TV_CHECK_EQ(m.nodes[1].name, std::string("wheel_fl"));
    TV_CHECK_EQ(m.nodes[1].parent, 0);
    TV_CHECK_EQ(m.nodes[4].parent, 0);
    TV_CHECK_EQ(m.nodes[0].parent, -1);
    TV_CHECK(!m.nodes[1].hasMatrix);
    TV_CHECK(nearly(m.nodes[1].trs.t[0], 0.72));
    TV_CHECK(nearly(m.nodes[1].trs.t[1], 0.34));
    TV_CHECK(nearly(m.nodes[1].trs.t[2], 1.35));
    TV_CHECK(m.animations.empty());
    TV_CHECK(m.warnings.empty());
    // Body: two primitives (76 + 8 triangles); each wheel one primitive (36 triangles).
    size_t triangles = 0;
    for (const auto& mesh : m.meshes) {
        for (const auto& p : mesh.primitives) triangles += p.indices.size() / 3;
    }
    TV_CHECK_EQ(triangles, size_t(228));
    TV_CHECK_EQ(m.meshes[0].primitives.size(), size_t(2));
    TV_CHECK_EQ(m.meshes[0].primitives[0].positions.size(), size_t(228 * 3));
    TV_CHECK_EQ(m.meshes[0].primitives[0].uvs.size(), size_t(228 * 2));
    TV_CHECK_EQ(m.meshes[0].primitives[0].material, 0);
    TV_CHECK_EQ(m.meshes[0].primitives[1].material, 1);
    TV_CHECK_EQ(m.meshes[0].primitives[1].indices.size(), size_t(24));
}

TV_TEST(gltf_car_sedan_bounds_and_image) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("car_sedan.glb"), m, &error));
    // Body POSITION bounds are the accessor min/max written by Procibattle.
    const auto& pos = m.meshes[0].primitives[0].positions;
    float lo[3] = {1e9f, 1e9f, 1e9f}, hi[3] = {-1e9f, -1e9f, -1e9f};
    for (size_t i = 0; i + 2 < pos.size(); i += 3) {
        for (size_t c = 0; c < 3; ++c) {
            lo[c] = std::min(lo[c], pos[i + c]);
            hi[c] = std::max(hi[c], pos[i + c]);
        }
    }
    TV_CHECK(nearly(lo[0], -0.92));
    TV_CHECK(nearly(hi[0], 0.92));
    TV_CHECK(nearly(lo[1], 0.306));
    TV_CHECK(nearly(hi[1], 1.736));
    TV_CHECK(nearly(lo[2], -2.32));
    TV_CHECK(nearly(hi[2], 2.32));
    // The embedded PNG atlas decodes to 256 x 512, wrapped clamp (sampler 33071).
    TV_REQUIRE(m.images.size() == 1);
    TV_CHECK_EQ(m.images[0].width, 256u);
    TV_CHECK_EQ(m.images[0].height, 512u);
    TV_CHECK_EQ(m.images[0].rgba.size(), size_t(256) * 512 * 4);
    TV_CHECK_EQ(m.materials[0].baseColorTexture.image, 0);
    TV_CHECK(m.materials[0].baseColorTexture.wrapS == tv::content::GltfWrap::Clamp);
    TV_CHECK(m.materials[0].baseColorTexture.wrapT == tv::content::GltfWrap::Clamp);
}

TV_TEST(gltf_materials_atlas_and_emissive) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("car_sedan.glb"), m, &error));
    const auto& atlas = m.materials[0];
    const auto& emissive = m.materials[1];
    TV_CHECK_EQ(atlas.name, std::string("atlas"));
    TV_CHECK_EQ(emissive.name, std::string("atlas_emissive"));
    TV_CHECK(nearly(atlas.roughness, 0.85));
    TV_CHECK(nearly(atlas.metallic, 0.0));
    TV_CHECK(atlas.emissiveFactor[0] == 0.0f && atlas.emissiveFactor[1] == 0.0f && atlas.emissiveFactor[2] == 0.0f);
    TV_CHECK(emissive.emissiveFactor[0] == 1.0f && emissive.emissiveFactor[1] == 1.0f &&
             emissive.emissiveFactor[2] == 1.0f);
    TV_CHECK_EQ(emissive.emissiveTexture.image, 0);
    TV_CHECK(atlas.alphaMode == tv::content::GltfAlphaMode::Opaque);
    TV_CHECK(atlas.transmission == 0.0f);
    TV_CHECK(atlas.ior == 1.5f);
    TV_CHECK(atlas.baseColorFactor[0] == 1.0f && atlas.baseColorFactor[3] == 1.0f);
}

TV_TEST(gltf_load_excavator_hierarchy_and_clips) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("excavator.glb"), m, &error));
    TV_CHECK_EQ(m.nodes.size(), size_t(17));
    TV_CHECK_EQ(m.meshes.size(), size_t(17));
    TV_REQUIRE(m.roots.size() == 1);
    TV_CHECK_EQ(m.roots[0], 0);
    TV_CHECK_EQ(m.nodes[0].children.size(), size_t(13));
    TV_CHECK_EQ(m.nodes[13].name, std::string("house"));
    TV_CHECK_EQ(m.nodes[14].parent, 13);
    TV_CHECK_EQ(m.nodes[16].parent, 15);
    TV_CHECK_EQ(m.nodes[16].name, std::string("bucket"));
    TV_CHECK(nearly(m.nodes[14].trs.r[0], -0.06994284733753277));
    TV_CHECK(nearly(m.nodes[14].trs.r[3], 0.9975510002532796));
    // 1740 triangles in all; the house has a second (emissive) primitive of 20 triangles.
    size_t triangles = 0;
    for (const auto& mesh : m.meshes) {
        for (const auto& p : mesh.primitives) triangles += p.indices.size() / 3;
    }
    TV_CHECK_EQ(triangles, size_t(1740));
    TV_CHECK_EQ(m.meshes[13].primitives.size(), size_t(2));
    TV_CHECK_EQ(m.meshes[13].primitives[1].indices.size() / 3, size_t(20));
    TV_CHECK_EQ(m.meshes[13].primitives[1].material, 1);
    // Clips in file order: idle, work, drive. Durations are the largest key times.
    TV_REQUIRE(m.animations.size() == 3);
    TV_CHECK(m.animations[0].name == "idle");
    TV_CHECK(m.animations[1].name == "work");
    TV_CHECK(m.animations[2].name == "drive");
    TV_CHECK(nearly(m.animations[0].duration, 0.5, 1e-6));
    TV_CHECK(nearly(m.animations[1].duration, 1.3333333, 1e-5));
    TV_CHECK(nearly(m.animations[2].duration, 0.3333333, 1e-5));
    TV_CHECK_EQ(m.animations[1].channels.size(), size_t(34)); // translation + rotation x 17 nodes
    const auto& ch = m.animations[1].channels[0];
    TV_CHECK_EQ(ch.node, 0);
    TV_CHECK(ch.path == tv::content::GltfPath::Translation);
    TV_CHECK_EQ(ch.times.size(), size_t(9));
    TV_CHECK_EQ(ch.values.size(), size_t(9 * 3));
    TV_CHECK(m.animations[1].channels[1].path == tv::content::GltfPath::Rotation);
    TV_CHECK_EQ(m.animations[1].channels[1].values.size(), size_t(9 * 4));
}

TV_TEST(gltf_load_tree_oak_external_image) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("tree_oak.glb"), m, &error));
    TV_CHECK_EQ(m.nodes.size(), size_t(2));
    size_t triangles = 0;
    for (const auto& mesh : m.meshes) {
        for (const auto& p : mesh.primitives) triangles += p.indices.size() / 3;
    }
    TV_CHECK_EQ(triangles, size_t(422));
    // atlas_wilds.png sits next to the file: it is an external uri, decoded like the others.
    TV_REQUIRE(m.images.size() == 1);
    TV_CHECK_EQ(m.images[0].width, 256u);
    TV_CHECK_EQ(m.images[0].height, 512u);
    TV_CHECK(m.warnings.empty());
}

TV_TEST(gltf_load_building_and_street_light) {
    GltfModel shop, lamp;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("building_shop.glb"), shop, &error));
    TV_REQUIRE(tv::content::loadGltf(dataPath("street_light.glb"), lamp, &error));
    TV_CHECK_EQ(shop.nodes.size(), size_t(1));
    TV_CHECK_EQ(shop.meshes[0].primitives[0].indices.size() / 3, size_t(208));
    TV_CHECK_EQ(lamp.nodes.size(), size_t(1));
    TV_CHECK_EQ(lamp.meshes[0].primitives.size(), size_t(2));
    TV_CHECK_EQ(lamp.meshes[0].primitives[0].indices.size() / 3, size_t(86));
    TV_CHECK_EQ(lamp.meshes[0].primitives[1].indices.size() / 3, size_t(2));
    // The lamp's second material is the emissive atlas.
    TV_REQUIRE(lamp.materials.size() == 2);
    TV_CHECK(lamp.materials[1].emissiveFactor[0] > 0.0f);
    TV_CHECK(lamp.materials[1].emissiveFactor[1] > 0.0f);
    TV_CHECK(lamp.materials[1].emissiveFactor[2] > 0.0f);
    TV_CHECK(lamp.materials[0].emissiveFactor[0] == 0.0f);
}

TV_TEST(gltf_rest_pose_matches_node_trs) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("car_sedan.glb"), m, &error));
    const auto local = restOf(m, 1);
    // Wheel 1 is a translation-only node under the identity body: its local = its TRS.
    TV_CHECK(nearly(local.m[0][0], 1.0));
    TV_CHECK(nearly(local.m[1][1], 1.0));
    TV_CHECK(nearly(local.m[2][2], 1.0));
    TV_CHECK(nearly(local.m[0][3], 0.72));
    TV_CHECK(nearly(local.m[1][3], 0.34));
    TV_CHECK(nearly(local.m[2][3], 1.35));
    const auto world = tv::content::restPose(m);
    TV_REQUIRE(world.size() == 5);
    TV_CHECK(nearly(world[1].m[0][3], 0.72));
    TV_CHECK(nearly(world[4].m[2][3], -1.35));
}

TV_TEST(gltf_excavator_rest_pose) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("excavator.glb"), m, &error));
    // The rest pose is the node TRS; the clip "work" starts from the same values (house
    // translation is constant over the clip).
    std::vector<Affine> rest, atZero;
    tv::content::evaluatePose(m, -1, 0.0, rest);
    tv::content::evaluatePose(m, 1, 0.0, atZero);
    TV_CHECK(nearly(atZero[13].m[1][3], 1.015));
    TV_CHECK(nearly(rest[13].m[1][3], 1.015));
    // The house's rest rotation is the identity, so its matrix is the identity at rest.
    TV_CHECK(nearly(rest[13].m[0][0], 1.0));
    TV_CHECK(nearly(rest[13].m[0][2], 0.0));
    // Node 14 (boom) at rest: translation (0.35, 0.9, 0.9) and its quaternion's matrix.
    TV_CHECK(nearly(rest[14].m[0][3], 0.35));
    TV_CHECK(nearly(rest[14].m[2][3], 0.9));
}

TV_TEST(gltf_linear_mid_key_nlerp) {
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dataPath("excavator.glb"), m, &error));
    // "work", node 13 (house) rotation: keys 1 and 2 (t = 1/6 and 1/3 s) hold the quaternions
    // (0, 0.2449687, 0, 0.9695310) and (0, 0.3428978, 0, 0.9393727). At t = 0.25 the sample is
    // nlerp (u = 0.5 up to float rounding of the key times) normalized: (0, 0.2943198, 0,
    // 0.9557070) from Python on the file's float values; its matrix has m00 = m22 = 0.8267518
    // and m02 = 0.5625669.
    std::vector<Affine> local;
    tv::content::evaluatePose(m, 1, 0.25, local);
    TV_CHECK(nearly(local[13].m[0][0], 0.82675175, 1e-5));
    TV_CHECK(nearly(local[13].m[2][2], 0.82675175, 1e-5));
    TV_CHECK(nearly(local[13].m[0][2], 0.56256692, 1e-5));
    TV_CHECK(nearly(local[13].m[1][1], 1.0, 1e-5));
    // Translation is constant for the house: unchanged.
    TV_CHECK(nearly(local[13].m[1][3], 1.015));
    // Times outside the keys clamp: before the first key is the rest value, after the last
    // the last key's value.
    tv::content::evaluatePose(m, 1, -5.0, local);
    TV_CHECK(nearly(local[13].m[0][0], 1.0));
    // Past the end of the clip: the last key's value (found by its channel, node 13 rotation).
    const tv::content::GltfChannel* house = nullptr;
    for (const auto& ch : m.animations[1].channels) {
        if (ch.node == 13 && ch.path == tv::content::GltfPath::Rotation) house = &ch;
    }
    TV_REQUIRE(house != nullptr);
    const double last = house->times.back();
    tv::content::evaluatePose(m, 1, last, local);
    const double atLast = local[13].m[0][0];
    tv::content::evaluatePose(m, 1, 99.0, local);
    TV_CHECK(nearly(local[13].m[0][0], atLast, 1e-12));
    // Key 2 (t = 1/3) is the unit quaternion (0, 0.3428978, 0, 0.9393727): m00 = 1 - 2 y^2.
    tv::content::evaluatePose(m, 1, 0.3333333432674408, local);
    TV_CHECK(nearly(local[13].m[0][0], 1.0 - 2.0 * 0.3428978 * 0.3428978, 1e-5));
}

// ---------------------------------------------------------------------------------------------
// Hand-built documents
// ---------------------------------------------------------------------------------------------

TV_TEST(gltf_data_uri_and_glb_bin_chunk) {
    // The same triangle loaded from a .gltf data: uri and from a GLB's BIN chunk.
    const auto positions = trianglePositions();
    const std::string json = triangleDoc("", "", R"({"attributes":{"POSITION":0}})", 36);
    GltfModel fromJson;
    std::string error;
    TV_REQUIRE(parseText(withData(json, positions), fromJson, error));
    TV_REQUIRE(fromJson.meshes.size() == 1);
    TV_CHECK_EQ(firstPrimitive(fromJson).positions.size(), size_t(9));
    TV_CHECK_EQ(firstPrimitive(fromJson).indices.size(), size_t(3)); // identity, no triangle
    TV_CHECK_EQ(firstPrimitive(fromJson).indices[0], 0u);
    TV_CHECK_EQ(firstPrimitive(fromJson).indices[2], 2u);
    TV_CHECK(firstPrimitive(fromJson).positions[3] == 1.0f);

    // GLB: buffer 0 has no uri and reads the BIN chunk.
    const std::string noUri = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    const auto glb = makeGlb(noUri, &positions);
    GltfModel fromGlb;
    TV_REQUIRE(tv::content::parseGltf(std::span<const uint8_t>(glb), {}, fromGlb, &error));
    TV_CHECK_EQ(firstPrimitive(fromGlb).positions.size(), size_t(9));
    TV_CHECK(firstPrimitive(fromGlb).positions[3] == 1.0f);
}

TV_TEST(gltf_strip_and_fan_conversion) {
    // Five vertices on a line-free fan of positions; strip 5: (0,1,2) (2,1,3) (2,3,4).
    Buf b;
    for (int v = 0; v < 5; ++v) {
        b.f32(float(v)); b.f32(0.0f); b.f32(0.0f);
    }
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":60,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":60}],
"accessors":[{"bufferView":0,"componentType":5126,"count":5,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0},"mode":5},{"attributes":{"POSITION":0},"mode":6}]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(withData(doc, b.b), m, error));
    TV_REQUIRE(m.meshes[0].primitives.size() == 2);
    const std::vector<uint32_t> strip = {0, 1, 2, 2, 1, 3, 2, 3, 4};
    TV_CHECK(m.meshes[0].primitives[0].indices == strip);
    // Fan of five vertices: (0,1,2) (0,2,3) (0,3,4).
    const std::vector<uint32_t> fan = {0, 1, 2, 0, 2, 3, 0, 3, 4};
    TV_CHECK(m.meshes[0].primitives[1].indices == fan);
}

TV_TEST(gltf_normalized_integer_attributes) {
    // COLOR_0 as normalized UNSIGNED_BYTE VEC4 (255 -> 1, 128 -> 128/255) and TEXCOORD_0 as
    // normalized UNSIGNED_SHORT (65535 -> 1); VEC3 colours get alpha 1.
    Buf b;
    b.f32(0.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(1.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(0.0f); b.f32(1.0f); b.f32(0.0f);
    const size_t colourOffset = b.b.size();
    b.u8(255); b.u8(0); b.u8(128); b.u8(255);
    b.u8(0); b.u8(0); b.u8(0); b.u8(0);
    b.u8(255); b.u8(255); b.u8(255); b.u8(255);
    const size_t uvOffset = b.b.size();
    b.u16(65535); b.u16(0);
    b.u16(0); b.u16(65535);
    b.u16(32768); b.u16(0);
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":)" + std::to_string(b.b.size()) + R"(,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
{"buffer":0,"byteOffset":)" + std::to_string(colourOffset) + R"(,"byteLength":12},
{"buffer":0,"byteOffset":)" + std::to_string(uvOffset) + R"(,"byteLength":12}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
{"bufferView":1,"componentType":5121,"normalized":true,"count":3,"type":"VEC4"},
{"bufferView":2,"componentType":5123,"normalized":true,"count":3,"type":"VEC2"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1,"TEXCOORD_0":2}}]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(withData(doc, b.b), m, error));
    const auto& p = firstPrimitive(m);
    TV_REQUIRE(p.colors.size() == 12);
    TV_CHECK(nearly(p.colors[0], 1.0));
    TV_CHECK(nearly(p.colors[1], 0.0));
    TV_CHECK(nearly(p.colors[2], 128.0 / 255.0));
    TV_CHECK(nearly(p.colors[3], 1.0));
    TV_CHECK(nearly(p.colors[7], 0.0));
    TV_CHECK(nearly(p.colors[11], 1.0));
    TV_REQUIRE(p.uvs.size() == 6);
    TV_CHECK(nearly(p.uvs[0], 1.0));
    TV_CHECK(nearly(p.uvs[3], 1.0));
    TV_CHECK(nearly(p.uvs[4], 32768.0 / 65535.0));
}

TV_TEST(gltf_vec3_colour_gets_alpha_one) {
    Buf b;
    b.f32(0.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(1.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(0.0f); b.f32(1.0f); b.f32(0.0f);
    const size_t colourOffset = b.b.size();
    b.f32(0.25f); b.f32(0.5f); b.f32(0.75f);
    b.f32(1.0f); b.f32(0.0f); b.f32(0.0f);
    b.f32(0.0f); b.f32(1.0f); b.f32(0.0f);
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":)" + std::to_string(b.b.size()) + R"(,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
{"buffer":0,"byteOffset":)" + std::to_string(colourOffset) + R"(,"byteLength":36}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
{"bufferView":1,"componentType":5126,"count":3,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"COLOR_0":1}}]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(withData(doc, b.b), m, error));
    const auto& p = firstPrimitive(m);
    TV_REQUIRE(p.colors.size() == 12);
    TV_CHECK(p.colors[0] == 0.25f);
    TV_CHECK(p.colors[2] == 0.75f);
    TV_CHECK(p.colors[3] == 1.0f);
}

namespace {

// One channel animation over a node with a rest translation of (0,0,0) (the node is the
// root); `interp` and the times/values are given as JSON text and binary data.
// One channel on a root node. The buffer holds `keys` float times followed by the values;
// the output accessor (`valuesCount` elements of `type`) starts right after the times.
std::string animDoc(const char* interp, const std::vector<uint8_t>& data, size_t keys, const char* path,
                    size_t valuesCount, const char* type) {
    return R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":)" + std::to_string(data.size()) + R"(,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":)" + std::to_string(data.size()) + R"(}],
"accessors":[{"bufferView":0,"componentType":5126,"count":)" + std::to_string(keys) + R"(,"type":"SCALAR"},
{"bufferView":0,"byteOffset":)" + std::to_string(keys * 4) + R"(,"componentType":5126,"count":)" +
           std::to_string(valuesCount) + R"(,"type":")" + type + R"("}],
"nodes":[{"name":"n"}],
"scenes":[{"nodes":[0]}],
"animations":[{"samplers":[{"input":0,"output":1,"interpolation":")" + interp + R"("}],
"channels":[{"sampler":0,"target":{"node":0,"path":")" + path + R"("}}]}]})";
}

} // namespace

TV_TEST(gltf_animation_step_and_cubic_and_sign_flip) {
    // STEP: translation x = 0, 1, 2 at t = 0, 1, 2.
    {
        Buf b;
        for (float t : {0.0f, 1.0f, 2.0f}) b.f32(t);
        for (float x : {0.0f, 1.0f, 2.0f}) {
            b.f32(x); b.f32(0.0f); b.f32(0.0f);
        }
        const std::string json = animDoc("STEP", b.b, 3, "translation", 3, "VEC3");
        GltfModel m;
        std::string error;
        TV_REQUIRE(parseText(withData(json, b.b), m, error));
        TV_REQUIRE(m.animations.size() == 1);
        TV_CHECK(nearly(m.animations[0].duration, 2.0, 1e-6));
        std::vector<Affine> local;
        tv::content::evaluatePose(m, 0, 1.5, local);
        TV_CHECK(nearly(local[0].m[0][3], 1.0)); // holds key 1 until key 2
        tv::content::evaluatePose(m, 0, 0.999, local);
        TV_CHECK(nearly(local[0].m[0][3], 0.0));
        tv::content::evaluatePose(m, 0, 2.0, local);
        TV_CHECK(nearly(local[0].m[0][3], 2.0));
    }
    // CUBICSPLINE: keys at t = 0, 1 with x values 0 and 1; out-tangent 2 at key 0 and in-tangent 0
    // at key 1, so at s = 0.5: h00 p0 + h10 m0 + h01 p1 + h11 m1 = 0.125 * 2 + 0.5 = 0.75.
    {
        Buf b;
        for (float t : {0.0f, 1.0f}) b.f32(t);
        // [in0, value0, out0, in1, value1, out1], each a vec3 of x, y, z.
        const float xs[6] = {0.0f, 0.0f, 2.0f, 0.0f, 1.0f, 0.0f};
        for (float x : xs) {
            b.f32(x); b.f32(0.0f); b.f32(0.0f);
        }
        const std::string json = animDoc("CUBICSPLINE", b.b, 2, "translation", 6, "VEC3");
        GltfModel m;
        std::string error;
        TV_REQUIRE(parseText(withData(json, b.b), m, error));
        TV_REQUIRE(m.animations.size() == 1);
        TV_CHECK_EQ(m.animations[0].channels[0].values.size(), size_t(18));
        std::vector<Affine> local;
        tv::content::evaluatePose(m, 0, 0.5, local);
        TV_CHECK(nearly(local[0].m[0][3], 0.75));
        tv::content::evaluatePose(m, 0, 1.0, local);
        TV_CHECK(nearly(local[0].m[0][3], 1.0));
    }
    // Rotation sign flip: key 0 identity, key 1 the same rotation with negated quaternion
    // (0, 0, 0, -1). Without the flip nlerp would give zero; with it the sample is identity.
    {
        Buf b;
        b.f32(0.0f); b.f32(1.0f);
        const float q[8] = {0, 0, 0, 1, 0, 0, 0, -1};
        for (float v : q) b.f32(v);
        const std::string json = animDoc("LINEAR", b.b, 2, "rotation", 2, "VEC4");
        GltfModel m;
        std::string error;
        TV_REQUIRE(parseText(withData(json, b.b), m, error));
        std::vector<Affine> local;
        tv::content::evaluatePose(m, 0, 0.5, local);
        TV_CHECK(nearly(local[0].m[0][0], 1.0));
        TV_CHECK(nearly(local[0].m[1][1], 1.0));
        TV_CHECK(nearly(local[0].m[2][2], 1.0));
        TV_CHECK(nearly(local[0].m[0][1], 0.0));
    }
}

TV_TEST(gltf_error_glb_container) {
    GltfModel m;
    std::string error;
    const std::string json = R"({"asset":{"version":"2.0"},"nodes":[]})";
    const auto good = makeGlb(json, nullptr);
    TV_CHECK(tv::content::parseGltf(std::span<const uint8_t>(good), {}, m, &error));

    auto badMagic = good;
    badMagic[0] = 'X';
    // Not "glTF": parsed as JSON, which fails.
    TV_CHECK(!tv::content::parseGltf(std::span<const uint8_t>(badMagic), {}, m, &error));
    TV_CHECK(error.rfind("gltf: ", 0) == 0);

    auto badVersion = good;
    badVersion[4] = 1;
    TV_CHECK(!tv::content::parseGltf(std::span<const uint8_t>(badVersion), {}, m, &error));

    auto badLength = good;
    badLength[8] = static_cast<uint8_t>(badLength[8] + 1);
    TV_CHECK(!tv::content::parseGltf(std::span<const uint8_t>(badLength), {}, m, &error));

    auto truncated = good;
    truncated.resize(good.size() - 4);
    TV_CHECK(!tv::content::parseGltf(std::span<const uint8_t>(truncated), {}, m, &error));
}

TV_TEST(gltf_error_accessor_and_index_rules) {
    std::string error;
    GltfModel m;
    const auto positions = trianglePositions();
    // Sparse accessor: unsupported.
    {
        const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
"accessors":[{"count":1,"componentType":5126,"type":"VEC3","sparse":{"count":1,
  "indices":{"bufferView":0,"componentType":5121},"values":{"bufferView":0}}}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}]})";
        TV_CHECK(!parseText(withData(doc, positions), m, error));
    }
    // An accessor reading past its buffer (9 VEC3 from a 36-byte buffer).
    {
        const std::string doc = triangleDoc("", R"(,{"bufferView":0,"componentType":5126,"count":9,"type":"VEC3"})",
                                            R"({"attributes":{"POSITION":1}})", 36);
        TV_CHECK(!parseText(withData(doc, positions), m, error));
    }
    // Index 3 with three vertices: past the vertex count. Indices are at byte 36.
    {
        Buf all = Buf{positions};
        all.u16(0); all.u16(1); all.u16(3);
        const std::string doc = triangleDoc(R"(,{"buffer":0,"byteOffset":36,"byteLength":6})",
                                            R"(,{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"})",
                                            R"({"attributes":{"POSITION":0},"indices":1})", 42);
        TV_CHECK(!parseText(withData(doc, all.b), m, error));
        // The same with index 2 is fine.
        Buf ok = Buf{positions};
        ok.u16(0); ok.u16(1); ok.u16(2);
        TV_CHECK(parseText(withData(doc, ok.b), m, error));
    }
    // POSITION must be float: unnormalized bytes are an error.
    {
        const std::string doc = triangleDoc(R"(,{"buffer":0,"byteOffset":0,"byteLength":9})",
                                            R"(,{"bufferView":1,"componentType":5121,"count":3,"type":"VEC3"})",
                                            R"({"attributes":{"POSITION":1}})", 36);
        TV_CHECK(!parseText(withData(doc, positions), m, error));
    }
}

TV_TEST(gltf_error_hierarchy_rules) {
    std::string error;
    GltfModel m;
    // Node with two parents.
    const std::string twoParents = R"({"asset":{"version":"2.0"},
"nodes":[{"children":[2]},{"children":[2]},{}],"scenes":[{"nodes":[0,1]}]})";
    TV_CHECK(!parseText(twoParents, m, error));
    // A cycle 0 -> 1 -> 0 (no scene root reaches it).
    const std::string cycle = R"({"asset":{"version":"2.0"},
"nodes":[{"children":[1]},{"children":[0]}],"scenes":[{"nodes":[]}]})";
    TV_CHECK(!parseText(cycle, m, error));
    // A node that is its own child.
    const std::string self = R"({"asset":{"version":"2.0"},
"nodes":[{"children":[0]}]})";
    TV_CHECK(!parseText(self, m, error));
    // Tree with no cycle parses; roots are the parentless nodes without scenes.
    const std::string ok = R"({"asset":{"version":"2.0"},
"nodes":[{"children":[1]},{}, {"translation":[1,2,3]}]})";
    TV_REQUIRE(parseText(ok, m, error));
    TV_CHECK_EQ(m.roots.size(), size_t(2));
    TV_CHECK_EQ(m.roots[0], 0);
    TV_CHECK_EQ(m.roots[1], 2);
}

TV_TEST(gltf_error_animation_key_times) {
    std::string error;
    GltfModel m;
    Buf b;
    for (float t : {0.0f, 1.0f, 0.5f}) b.f32(t);
    for (int k = 0; k < 3; ++k) { b.f32(0.0f); b.f32(0.0f); b.f32(0.0f); }
    const std::string json = animDoc("LINEAR", b.b, 3, "translation", 3, "VEC3");
    TV_CHECK(!parseText(withData(json, b.b), m, error));
}

TV_TEST(gltf_error_bad_uris) {
    std::string error;
    GltfModel m;
    const auto dir = std::filesystem::temp_directory_path() / "tv_gltf_test_uris";
    std::filesystem::create_directories(dir);
    const std::string head = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36,"uri":")";
    const std::string tail = R"("}],"nodes":[]})";
    // ".." component, raw and percent-escaped (decoded before the check).
    TV_CHECK(!parseIn(dir, head + "../secret.bin" + tail, m, error));
    TV_CHECK(error.find("'..'") != std::string::npos);
    TV_CHECK(!parseIn(dir, head + "sub/../../secret.bin" + tail, m, error));
    TV_CHECK(!parseIn(dir, head + "%2e%2e/secret.bin" + tail, m, error));
    // Absolute path and a scheme.
    TV_CHECK(!parseIn(dir, head + "/etc/passwd" + tail, m, error));
    TV_CHECK(error.find("absolute") != std::string::npos);
    TV_CHECK(!parseIn(dir, head + "https://example.com/a.bin" + tail, m, error));
    // Relative with no base directory (parseGltf with an empty base).
    TV_CHECK(!parseText(head + "buffer.bin" + tail, m, error));
    // A valid data uri still works.
    TV_CHECK(parseText(withData(head + "@DATA@" + tail, std::vector<uint8_t>(36, 0)), m, error));
    std::filesystem::remove_all(dir);
}

TV_TEST(gltf_relative_uri_percent_escape_from_directory) {
    // A relative uri with a percent escape, resolved against a directory holding the file.
    const auto dir = std::filesystem::temp_directory_path() / "tv_gltf_test_dir";
    std::filesystem::create_directories(dir);
    const auto file = dir / "buf fer.bin";
    const auto positions = trianglePositions();
    {
        std::ofstream f(file, std::ios::binary);
        f.write(reinterpret_cast<const char*>(positions.data()), std::streamsize(positions.size()));
    }
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36,"uri":"buf%20fer.bin"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    {
        std::ofstream f(dir / "doc.gltf");
        f << doc;
    }
    GltfModel m;
    std::string error;
    TV_REQUIRE(tv::content::loadGltf(dir / "doc.gltf", m, &error));
    TV_CHECK(firstPrimitive(m).positions[3] == 1.0f);
    std::filesystem::remove_all(dir);
}

TV_TEST(gltf_unsupported_image_warns_and_is_empty) {
    // A JPEG (by mimeType) loads as an empty image with a warning; the material keeps its
    // factors. An unknown container with no mimeType is the same.
    const std::vector<uint8_t> jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0, 16, 'J', 'F', 'I', 'F', 0};
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":11,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":11}],
"images":[{"bufferView":0,"mimeType":"image/jpeg"}],
"textures":[{"source":0}],
"materials":[{"pbrMetallicRoughness":{"baseColorFactor":[0.5,0.25,0.125,1],"baseColorTexture":{"index":0}}}],
"nodes":[]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(withData(doc, jpeg), m, error));
    TV_REQUIRE(m.images.size() == 1);
    TV_CHECK(m.images[0].empty());
    TV_CHECK(!m.warnings.empty());
    TV_REQUIRE(m.materials.size() == 1);
    TV_CHECK(nearly(m.materials[0].baseColorFactor[0], 0.5));
    TV_CHECK(nearly(m.materials[0].baseColorFactor[2], 0.125));
}

TV_TEST(gltf_error_unknown_required_extension_and_missing_file) {
    std::string error;
    GltfModel m;
    TV_CHECK(!parseText(R"({"asset":{"version":"2.0"},"extensionsRequired":["KHR_draco_mesh_compression"],"nodes":[]})",
                        m, error));
    TV_CHECK(!tv::content::loadGltf(dataPath("no_such_file.glb"), m, &error));
    TV_CHECK(error.rfind("gltf: ", 0) == 0);
}

// ---- Reader hardening (overflow, budgets, index fields, non-finite values, uris) ---------------

// PNG big-endian helpers for the image budget test (a header-only PNG: IHDR then IEND).
std::vector<uint8_t> pngChunk(const char* type, const std::vector<uint8_t>& data) {
    std::vector<uint8_t> out;
    const uint32_t n = static_cast<uint32_t>(data.size());
    for (int sh = 24; sh >= 0; sh -= 8) out.push_back(static_cast<uint8_t>(n >> sh));
    std::vector<uint8_t> td(type, type + 4);
    td.insert(td.end(), data.begin(), data.end());
    out.insert(out.end(), td.begin(), td.end());
    const uint32_t crc = tv::content::crc32(td);
    for (int sh = 24; sh >= 0; sh -= 8) out.push_back(static_cast<uint8_t>(crc >> sh));
    return out;
}

std::vector<uint8_t> pngHeaderOnly(uint32_t w, uint32_t h) {
    std::vector<uint8_t> file = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    std::vector<uint8_t> ihdr;
    for (int sh = 24; sh >= 0; sh -= 8) ihdr.push_back(static_cast<uint8_t>(w >> sh));
    for (int sh = 24; sh >= 0; sh -= 8) ihdr.push_back(static_cast<uint8_t>(h >> sh));
    ihdr.insert(ihdr.end(), {8, 6, 0, 0, 0});
    const auto a = pngChunk("IHDR", ihdr);
    const auto e = pngChunk("IEND", {});
    file.insert(file.end(), a.begin(), a.end());
    file.insert(file.end(), e.begin(), e.end());
    return file;
}

// A one-view document: `view` and `accessor` are the single bufferView and accessor objects.
std::string oneAccessorDoc(const std::string& view, const std::string& accessor) {
    return R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36,"uri":"@DATA@"}],
"bufferViews":[)" + view + R"(],
"accessors":[)" + accessor + R"(],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
}

TV_TEST(gltf_hostile_stride_and_count_fail_before_reading) {
    std::string error;
    GltfModel m;
    const auto positions = trianglePositions(); // 36 bytes
    const std::string view36 = R"({"buffer":0,"byteOffset":0,"byteLength":36)";
    // Stride 2^52 with 4097 elements: the old end computation (count - 1) * stride + elem wrapped.
    TV_CHECK(!parseText(withData(oneAccessorDoc(view36 + R"(,"byteStride":4503599627370496})",
                                                R"({"bufferView":0,"componentType":5126,"count":4097,"type":"VEC3"})"),
                                 positions),
                        m, error));
    // Strides outside 4..252 or not a multiple of 4, and a stride below the element size.
    for (const char* stride : {"256", "6", "2", "8"}) {
        const std::string count3 = R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"})";
        const std::string doc = oneAccessorDoc(view36 + R"(,"byteStride":)" + stride + "}", count3);
        TV_CHECK(!parseText(withData(doc, positions), m, error));
    }
    // A stride of 252 with three elements needs 516 bytes: past the 36-byte view.
    TV_CHECK(!parseText(withData(oneAccessorDoc(view36 + R"(,"byteStride":252})",
                                                R"({"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"})"),
                                 positions),
                        m, error));
    // Count amplification: 2^24 VEC4 floats (256 MiB) over a 36-byte view. Rejected on the
    // extent check, before any allocation.
    TV_CHECK(!parseText(withData(oneAccessorDoc(view36 + "}",
                                                R"({"bufferView":0,"componentType":5126,"count":16777216,"type":"VEC4"})"),
                                 positions),
                        m, error));
    TV_CHECK(error.find("reads past its bufferView") != std::string::npos);
    // Counts above the cap (2^24) fail at once, with or without a bufferView.
    TV_CHECK(!parseText(withData(oneAccessorDoc(view36 + "}",
                                                R"({"bufferView":0,"componentType":5126,"count":16777217,"type":"VEC4"})"),
                                 positions),
                        m, error));
    TV_CHECK(error.find("count out of range") != std::string::npos);
    TV_CHECK(!parseText(withData(oneAccessorDoc("", R"({"componentType":5126,"count":67108864,"type":"VEC4"})"),
                                 positions),
                        m, error));
    // An accessor byteOffset past the view end.
    TV_CHECK(!parseText(withData(oneAccessorDoc(view36 + "}",
                                                R"({"bufferView":0,"byteOffset":9007199254740992,"componentType":5126,"count":1,"type":"VEC3"})"),
                                 positions),
                        m, error));
}

TV_TEST(gltf_interleaved_position_and_normal_stride_24) {
    Buf b;
    for (int i = 0; i < 3; ++i) {
        const float fi = static_cast<float>(i);
        b.f32(fi); b.f32(2.0f * fi); b.f32(3.0f * fi); // POSITION
        b.f32(0.0f); b.f32(0.0f); b.f32(1.0f);         // NORMAL
    }
    const std::string doc = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":72,"uri":"@DATA@"}],
"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":72,"byteStride":24}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"},
{"bufferView":0,"byteOffset":12,"componentType":5126,"count":3,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":1}}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(withData(doc, b.b), m, error));
    const auto& p = firstPrimitive(m);
    TV_REQUIRE(p.positions.size() == 9);
    for (int i = 0; i < 3; ++i) {
        TV_CHECK(nearly(p.positions[size_t(3 * i)], i));
        TV_CHECK(nearly(p.positions[size_t(3 * i + 1)], 2 * i));
        TV_CHECK(nearly(p.positions[size_t(3 * i + 2)], 3 * i));
    }
    TV_REQUIRE(p.indices.size() == 3);
    TV_CHECK(p.indices[2] == 2);
}

TV_TEST(gltf_accessor_without_view_is_zeros_within_budget) {
    const std::string doc = R"({"asset":{"version":"2.0"},
"accessors":[{"componentType":5126,"count":1000,"type":"VEC3"}],
"meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],"nodes":[{"mesh":0}],"scenes":[{"nodes":[0]}]})";
    GltfModel m;
    std::string error;
    TV_REQUIRE(parseText(doc, m, error));
    const auto& p = firstPrimitive(m);
    TV_REQUIRE(p.positions.size() == 3000);
    for (float f : p.positions) TV_CHECK(f == 0.0f);
}

TV_TEST(gltf_decoded_budget_counts_image_pixels) {
    // Each 8192 x 8192 RGBA image is 256 MiB decoded: four fit the 1 GiB per-file budget, a
    // fifth does not. (The PNGs carry only IHDR and IEND, so nothing is actually inflated.)
    auto docWith = [](int n) {
        std::string images;
        for (int i = 0; i < n; ++i) {
            if (i) images += ",";
            images += R"({"uri":"data:image/png;base64,)" + base64(pngHeaderOnly(8192, 8192)) + R"("})";
        }
        return R"({"asset":{"version":"2.0"},"images":[)" + images + R"(],"nodes":[]})";
    };
    GltfModel m;
    std::string error;
    TV_CHECK(parseText(docWith(4), m, error));
    TV_CHECK(!parseText(docWith(5), m, error));
    TV_CHECK(error.find("decoded-data limit") != std::string::npos);
}

TV_TEST(gltf_index_fields_minus_one_absent_others_checked) {
    std::string error;
    GltfModel m;
    const std::string head = R"({"asset":{"version":"2.0"},)";
    // node.mesh: -1 is absent, -5 is an error.
    TV_CHECK(parseText(head + R"("nodes":[{"mesh":-1}]})", m, error));
    TV_CHECK(!parseText(head + R"("nodes":[{"mesh":-5}]})", m, error));
    TV_CHECK(error.find("mesh index out of range") != std::string::npos);
    // Texture reference index: -1 absent; source and sampler -1 absent, below -1 an error.
    TV_CHECK(parseText(head + R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":-1}}}],"nodes":[]})",
                       m, error));
    TV_CHECK(!parseText(head + R"("materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":-2}}}],"nodes":[]})",
                        m, error));
    TV_CHECK(!parseText(head + R"("textures":[{"source":-5}],"materials":[{"pbrMetallicRoughness":)"
                              R"({"baseColorTexture":{"index":0}}}],"nodes":[]})",
                        m, error));
    TV_CHECK(parseText(head + R"("textures":[{"source":-1,"sampler":-1}],"materials":[{"pbrMetallicRoughness":)"
                              R"({"baseColorTexture":{"index":0}}}],"nodes":[]})",
                       m, error));
    // Primitive material: -1 absent, -2 an error.
    TV_CHECK(parseText(withData(triangleDoc("", "", R"({"attributes":{"POSITION":0},"material":-1})", 36),
                                trianglePositions()),
                       m, error));
    TV_CHECK(!parseText(withData(triangleDoc("", "", R"({"attributes":{"POSITION":0},"material":-2})", 36),
                                 trianglePositions()),
                        m, error));
    // Child index -1 is never a node.
    TV_CHECK(!parseText(head + R"("nodes":[{"children":[-1]}]})", m, error));
}

TV_TEST(gltf_nonfinite_positions_rejected) {
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        Buf b;
        b.f32(0.0f); b.f32(0.0f); b.f32(0.0f);
        b.f32(bad);  b.f32(0.0f); b.f32(0.0f);
        b.f32(0.0f); b.f32(1.0f); b.f32(0.0f);
        GltfModel m;
        std::string error;
        TV_CHECK(!parseText(withData(triangleDoc("", "", R"({"attributes":{"POSITION":0}})", 36), b.b), m, error));
        TV_CHECK(error.find("non-finite") != std::string::npos);
    }
}

TV_TEST(gltf_error_uri_decoded_nul_and_encoded_dotdot) {
    std::string error;
    GltfModel m;
    const auto dir = std::filesystem::temp_directory_path() / "tv_gltf_test_uris_nul";
    std::filesystem::create_directories(dir);
    const std::string head = R"({"asset":{"version":"2.0"},
"buffers":[{"byteLength":36,"uri":")";
    const std::string tail = R"("}],"nodes":[]})";
    // A decoded NUL byte in a relative uri.
    TV_CHECK(!parseIn(dir, head + "buf%00.bin" + tail, m, error));
    TV_CHECK(error.find("NUL") != std::string::npos);
    // Encoded separators and dot components are decoded before the component check.
    TV_CHECK(!parseIn(dir, head + "%2E%2E%2Fsecret.bin" + tail, m, error));
    TV_CHECK(error.find("'..'") != std::string::npos);
    TV_CHECK(!parseIn(dir, head + "sub%2F%2E%2E%2F%2E%2E%2Fsecret.bin" + tail, m, error));
    TV_CHECK(!parseIn(dir, head + "%2F%2Fetc%2Fpasswd" + tail, m, error));
    std::filesystem::remove_all(dir);
}
