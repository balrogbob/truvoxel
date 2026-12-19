// M13: MagicaVoxel .vox reader and importer (src/content/vox.cpp).
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "content/materials.hpp"
#include "content/vox.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace {

namespace tc = tv::content;
using tv::ivec3;
using tv::voxel::VoxelTree;
using Bytes = std::vector<uint8_t>;
using Rgba = std::array<uint8_t, 4>;
using KV = std::vector<std::pair<std::string, std::string>>;

// ---------------------------------------------------------------- byte writer

void put32(Bytes& b, int32_t v) {
    const uint32_t u = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(u >> (8 * i)));
}

void append(Bytes& dst, const Bytes& src) { dst.insert(dst.end(), src.begin(), src.end()); }

Bytes cat(std::initializer_list<Bytes> parts) {
    Bytes b;
    for (const Bytes& p : parts) append(b, p);
    return b;
}

Bytes ints(std::initializer_list<int32_t> values) {
    Bytes b;
    for (int32_t v : values) put32(b, v);
    return b;
}

void putString(Bytes& b, const std::string& s) {
    put32(b, static_cast<int32_t>(s.size()));
    b.insert(b.end(), s.begin(), s.end());
}

Bytes dict(const KV& kv = {}) {
    Bytes b;
    put32(b, static_cast<int32_t>(kv.size()));
    for (const auto& [k, v] : kv) {
        putString(b, k);
        putString(b, v);
    }
    return b;
}

Bytes chunk(const char* id, const Bytes& content = {}, const Bytes& children = {}) {
    Bytes b(id, id + 4);
    put32(b, static_cast<int32_t>(content.size()));
    put32(b, static_cast<int32_t>(children.size()));
    append(b, content);
    append(b, children);
    return b;
}

// "VOX " + version + MAIN with the given children.
Bytes file(int32_t version, const Bytes& children) {
    Bytes b{'V', 'O', 'X', ' '};
    put32(b, version);
    append(b, chunk("MAIN", {}, children));
    return b;
}

Bytes sizeChunk(int32_t x, int32_t y, int32_t z) { return chunk("SIZE", ints({x, y, z})); }

Bytes xyzi(const std::vector<Rgba>& voxels) {
    Bytes c;
    put32(c, static_cast<int32_t>(voxels.size()));
    for (const Rgba& v : voxels) c.insert(c.end(), v.begin(), v.end());
    return chunk("XYZI", c);
}

Bytes rgbaChunk(const std::vector<Rgba>& entries) {
    Bytes c;
    for (const Rgba& e : entries) c.insert(c.end(), e.begin(), e.end());
    return chunk("RGBA", c);
}

Bytes matl(int32_t id, const KV& kv) {
    Bytes c;
    put32(c, id);
    append(c, dict(kv));
    return chunk("MATL", c);
}

Bytes layr(int32_t id, const KV& kv) {
    Bytes c;
    put32(c, id);
    append(c, dict(kv));
    put32(c, -1);
    return chunk("LAYR", c);
}

// nTRN: node id, attributes, child, reserved (-1), layer, frames (one DICT each).
Bytes ntrn(int32_t id, const KV& attrs, int32_t child, int32_t layer, const std::vector<KV>& frames) {
    Bytes c;
    put32(c, id);
    append(c, dict(attrs));
    put32(c, child);
    put32(c, -1);
    put32(c, layer);
    put32(c, static_cast<int32_t>(frames.size()));
    for (const KV& f : frames) append(c, dict(f));
    return chunk("nTRN", c);
}

Bytes ngrp(int32_t id, const std::vector<int32_t>& children) {
    Bytes c;
    put32(c, id);
    append(c, dict());
    put32(c, static_cast<int32_t>(children.size()));
    for (int32_t k : children) put32(c, k);
    return chunk("nGRP", c);
}

// nSHP: node id, attributes, models (model id, DICT).
Bytes nshp(int32_t id, const std::vector<int32_t>& models) {
    Bytes c;
    put32(c, id);
    append(c, dict());
    put32(c, static_cast<int32_t>(models.size()));
    for (int32_t m : models) {
        put32(c, m);
        append(c, dict());
    }
    return chunk("nSHP", c);
}

// parseVox with a cleared error string; returns its result.
bool parseOk(const Bytes& bytes, tc::VoxFile& f, std::string& err) {
    err.clear();
    return tc::parseVox(bytes, f, &err);
}

bool near(float a, float b, float eps = 1e-6f) { return std::fabs(a - b) <= eps; }

bool sameIvec(ivec3 a, ivec3 b) { return a == b; }

// Expected by hand: the .vox axes (x, -z - 1, y) of a model voxel map back to (x, y, z).
TV_TEST(vox_axis_mapping_round_trips_procibattle) {
    const int32_t pts[][3] = {{0, 0, 0}, {1, 2, 3}, {-15, 0, -38}, {14, 27, 37}, {5, -4, 9}};
    for (const auto& p : pts) {
        const ivec3 vox{p[0], -p[2] - 1, p[1]};
        TV_CHECK(sameIvec(tc::voxToTruVoxel(vox), ivec3(p[0], p[1], p[2])));
    }
    TV_CHECK(sameIvec(tc::voxToTruVoxel(ivec3(1, 2, 3)), ivec3(1, 3, -3)));
}

TV_TEST(vox_v150_without_scene_graph_uses_own_coordinates) {
    const Bytes bytes = file(150, cat({sizeChunk(4, 4, 4), xyzi({{0, 0, 0, 1}, {3, 3, 3, 2}}),
                                       sizeChunk(3, 2, 5), xyzi({{2, 1, 4, 7}})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK_EQ(f.version, 150);
    TV_CHECK_EQ(f.models.size(), size_t(2));
    TV_CHECK_EQ(f.skipped, uint64_t(0));
    TV_REQUIRE(f.instances.size() == 2);
    TV_CHECK_EQ(f.instances[0].model, 0);
    TV_CHECK_EQ(f.instances[1].model, 1);
    TV_CHECK(sameIvec(f.instances[0].translation, ivec3(2, 2, 2)));  // floor(4 / 2)
    TV_CHECK(sameIvec(f.instances[1].translation, ivec3(1, 1, 2)));  // floor(3/2), floor(2/2), floor(5/2)
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) TV_CHECK_EQ(f.instances[1].rotation[i][j], i == j ? 1 : 0);
    TV_CHECK(f.instances[0].name.empty());
    TV_REQUIRE(f.models[1].voxels.size() == 1);
    TV_CHECK(f.models[1].voxels[0] == (Rgba{2, 1, 4, 7}));
    // Instance 0 voxels are scene (0,0,0) and (3,3,3); instance 1 is scene (2,1,4).
    // voxToTruVoxel: (0,0,-1), (3,3,-4), (2,4,-2): bounds [(0,0,-4), (4,5,0)).
    ivec3 lo, hi;
    TV_REQUIRE(tc::voxBounds(f, lo, hi));
    TV_CHECK(sameIvec(lo, ivec3(0, 0, -4)));
    TV_CHECK(sameIvec(hi, ivec3(4, 5, 0)));
}

TV_TEST(vox_rgba_palette_shifts_by_one) {
    std::vector<Rgba> entries;
    for (int k = 0; k < 256; ++k) entries.push_back({uint8_t(k), 0x80, 0x40, 0xff});
    entries[255] = {9, 9, 9, 9}; // unused by the spec: must not appear anywhere
    const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 255}}), rgbaChunk(entries)}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK(f.palette[0] == (Rgba{0, 0, 0, 0}));
    TV_CHECK(f.palette[1] == (Rgba{0, 0x80, 0x40, 0xff}));    // file entry 0
    TV_CHECK(f.palette[2] == (Rgba{1, 0x80, 0x40, 0xff}));    // file entry 1
    TV_CHECK(f.palette[255] == (Rgba{254, 0x80, 0x40, 0xff})); // file entry 254
    for (size_t i = 1; i < 256; ++i) TV_CHECK(f.palette[i] != (Rgba{9, 9, 9, 9}));
    TV_CHECK_EQ(f.models[0].voxels.size(), size_t(1));
    TV_CHECK_EQ(f.models[0].voxels[0][3], uint8_t(255));
}

TV_TEST(vox_default_palette_without_rgba) {
    // The spec table is indexed by colour index: palette[i] = default_palette[i].
    // Words are little-endian RGBA (low byte = R): 0xffffffff = white, 0xff99ffff = (255, 255, 153),
    // 0xff111111 = (17, 17, 17) at index 255.
    const Bytes bytes = file(150, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK(f.palette[0] == (Rgba{0, 0, 0, 0}));
    TV_CHECK(f.palette[1] == (Rgba{255, 255, 255, 255}));
    TV_CHECK(f.palette[2] == (Rgba{255, 255, 204, 255}));
    TV_CHECK(f.palette[3] == (Rgba{255, 255, 153, 255}));
    TV_CHECK(f.palette[255] == (Rgba{0x11, 0x11, 0x11, 0xff}));
}

TV_TEST(vox_matl_parsing_and_defaults) {
    const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
        matl(5, {{"_type", "_emit"}, {"_emit", "1"}, {"_flux", "2"}}),
        matl(6, {{"_type", "_glass"}, {"_ior", "0.5"}, {"_trans", "0.5"}, {"_rough", "0.05"}}),
        matl(7, {{"_type", "_metal"}, {"_metal", "0.8"}, {"_rough", "0.2"}}),
        matl(8, {{"_rough", "abc"}, {"_metal", "nan"}}),   // invalid numbers: defaults
        matl(9, {{"_type", "_plastic"}, {"_ior", "1"}}),    // unknown type: diffuse
        matl(10, {{"_type", "_blend"}, {"_media", "1"}}),
        matl(0, {{"_type", "_metal"}}),                     // id 0: ignored
        matl(256, {{"_type", "_metal"}})}));                // id out of range: ignored
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    const tc::VoxMaterial& def = f.materials[1];
    TV_CHECK(def.type == tc::VoxMaterialType::Diffuse);
    TV_CHECK(near(def.rough, 1.0f) && near(def.metal, 0.0f) && near(def.ior, 1.5f));
    TV_CHECK(near(def.trans, 0.0f) && near(def.emit, 0.0f) && near(def.flux, 0.0f));

    const tc::VoxMaterial& emit = f.materials[5];
    TV_CHECK(emit.type == tc::VoxMaterialType::Emit);
    TV_CHECK(near(emit.emit, 1.0f) && near(emit.flux, 2.0f));

    const tc::VoxMaterial& glass = f.materials[6];
    TV_CHECK(glass.type == tc::VoxMaterialType::Glass);
    TV_CHECK(near(glass.ior, 1.5f));      // _ior 0.5 is stored as ior - 1
    TV_CHECK(near(glass.trans, 0.5f));
    TV_CHECK(near(glass.rough, 0.05f));

    const tc::VoxMaterial& metal = f.materials[7];
    TV_CHECK(metal.type == tc::VoxMaterialType::Metal);
    TV_CHECK(near(metal.metal, 0.8f) && near(metal.rough, 0.2f));

    const tc::VoxMaterial& bad = f.materials[8];
    TV_CHECK(near(bad.rough, 1.0f) && near(bad.metal, 0.0f));

    TV_CHECK(f.materials[9].type == tc::VoxMaterialType::Diffuse);
    TV_CHECK(f.materials[10].type == tc::VoxMaterialType::Blend);
    TV_CHECK(f.materials[0].type == tc::VoxMaterialType::Diffuse);
}

TV_TEST(vox_scene_graph_nested_rotation_and_translation) {
    // Rotation byte 105 = the spec's example R = [[0,1,0],[0,0,-1],[-1,0,0]].
    const KV rot{{"_r", "105"}, {"_t", "10 0 0"}};
    const Bytes bytes = file(200, cat({
        sizeChunk(4, 4, 4), xyzi({{0, 0, 0, 1}, {1, 0, 0, 1}}),   // model 0
        sizeChunk(2, 2, 2), xyzi({{0, 0, 0, 2}}),                 // model 1
        ntrn(0, {}, 1, 0, {{}}),
        ngrp(1, {2, 4}),
        ntrn(2, {{"_name", "a"}}, 3, 0, {rot}),
        nshp(3, {0}),
        ntrn(4, {{"_name", "b"}}, 8, 0, {{{"_r", "105"}, {"_t", "0 5 0"}}}),
        ntrn(8, {}, 6, 0, {{{"_t", "1 2 3"}}}),
        nshp(6, {1}),
        layr(0, {}),
    }));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_REQUIRE(f.instances.size() == 2);
    const tc::VoxInstance& a = f.instances[0];
    const tc::VoxInstance& b = f.instances[1];
    TV_CHECK_EQ(a.model, 0);
    TV_CHECK_EQ(b.model, 1);
    TV_CHECK(a.name == "a");
    TV_CHECK(b.name == "b"); // the unnamed nTRN 8 inherits "b"
    const int32_t expect[3][3] = {{0, 1, 0}, {0, 0, -1}, {-1, 0, 0}};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            TV_CHECK_EQ(a.rotation[i][j], expect[i][j]);
            TV_CHECK_EQ(b.rotation[i][j], expect[i][j]); // R_parent * identity
        }
    TV_CHECK(sameIvec(a.translation, ivec3(10, 0, 0)));
    // t = R_parent * (1, 2, 3) + (0, 5, 0) = (2, -3, -1) + (0, 5, 0).
    TV_CHECK(sameIvec(b.translation, ivec3(2, 2, -1)));

    // Hand check: model 0 voxel (0,0,0), local (0,0,0) - (2,2,2) = (-2,-2,-2), R * local =
    // (-2, 2, 2), plus (10, 0, 0) = scene (8, 2, 2): TruVoxel (8, 2, -3).
    // Model 1 voxel (0,0,0), local (-1,-1,-1), R * local = (-1, 1, 1), plus (2, 2, -1) =
    // scene (1, 3, 0): TruVoxel (1, 0, -4).
    VoxelTree tree(4);
    tc::MaterialTable table(16);
    tc::importVox(f, table, tc::VoxImportSettings{}, ivec3(16, 0, 16), tree);
    TV_CHECK(tree.isSolid(ivec3(24, 2, 13)));
    TV_CHECK(tree.isSolid(ivec3(17, 0, 12)));
    TV_CHECK(!tree.isSolid(ivec3(24, 2, 12)));
}

TV_TEST(vox_hidden_node_and_hidden_layer_drop_subtrees) {
    const Bytes bytes = file(200, cat({
        sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
        sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 2}}),
        sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 3}}),
        ntrn(0, {}, 1, 0, {{}}),
        ngrp(1, {2, 4, 6}),
        ntrn(2, {}, 3, 0, {{}}),
        nshp(3, {0}),
        ntrn(4, {{"_hidden", "1"}}, 5, 0, {{}}),
        nshp(5, {1}),
        ntrn(6, {}, 7, 1, {{}}),
        nshp(7, {2}),
        layr(0, {}),
        layr(1, {{"_hidden", "1"}}),
    }));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_REQUIRE(f.instances.size() == 1);
    TV_CHECK_EQ(f.instances[0].model, 0);
}

TV_TEST(vox_voxels_outside_size_and_colour_zero_are_skipped) {
    const Bytes bytes = file(150, cat({sizeChunk(2, 2, 2),
                                       xyzi({{0, 0, 0, 1}, {2, 0, 0, 1}, {1, 1, 1, 3}, {0, 1, 0, 0}, {0, 0, 2, 4}})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK_EQ(f.models[0].voxels.size(), size_t(2));
    TV_CHECK_EQ(f.skipped, uint64_t(3));
}

TV_TEST(vox_size_limits_and_accepted_maximum) {
    tc::VoxFile f;
    std::string err;
    TV_CHECK(!parseOk(file(150, cat({sizeChunk(0, 1, 1), xyzi({})})), f, err));
    TV_CHECK(!err.empty());
    TV_CHECK(!parseOk(file(150, cat({sizeChunk(2049, 1, 1), xyzi({})})), f, err));
    TV_CHECK(!err.empty());
    TV_CHECK(!parseOk(file(150, cat({sizeChunk(1, 1, -1), xyzi({})})), f, err));
    TV_CHECK(parseOk(file(150, cat({sizeChunk(2048, 1, 1), xyzi({})})), f, err));
    TV_CHECK_EQ(f.models.size(), size_t(1));
    TV_CHECK(f.models[0].size == ivec3(2048, 1, 1));
}

TV_TEST(vox_error_bad_magic_and_truncation) {
    tc::VoxFile f;
    std::string err;
    Bytes bad = file(150, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})}));
    bad[3] = 'X';
    TV_CHECK(!parseOk(bad, f, err));
    TV_CHECK(!err.empty());
    TV_CHECK(!parseOk(Bytes{'V', 'O', 'X'}, f, err));
    Bytes cut = file(150, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})}));
    cut.resize(cut.size() - 3);
    TV_CHECK(!parseOk(cut, f, err));
    TV_CHECK(!err.empty());
    TV_CHECK(f.models.empty()); // a failed parse leaves nothing behind
}

TV_TEST(vox_error_chunk_overruns_parent) {
    tc::VoxFile f;
    std::string err;
    // MAIN children area is 12 bytes, but the chunk inside claims 100 content bytes.
    Bytes raw{'V', 'O', 'X', ' '};
    put32(raw, 150);
    raw.insert(raw.end(), {'M', 'A', 'I', 'N'});
    put32(raw, 0);
    put32(raw, 12);
    raw.insert(raw.end(), {'S', 'I', 'Z', 'E'});
    put32(raw, 100);
    put32(raw, 0);
    TV_CHECK(!parseOk(raw, f, err));
    TV_CHECK(!err.empty());
}

TV_TEST(vox_error_xyzi_and_size_pairing) {
    tc::VoxFile f;
    std::string err;
    TV_CHECK(!parseOk(file(150, cat({xyzi({{0, 0, 0, 1}})})), f, err)); // XYZI without SIZE
    TV_CHECK(!parseOk(file(150, cat({sizeChunk(1, 1, 1), sizeChunk(1, 1, 1), xyzi({})})), f, err));
    TV_CHECK(!parseOk(file(150, cat({sizeChunk(1, 1, 1)})), f, err)); // SIZE without XYZI
}

TV_TEST(vox_error_bad_rotation_byte) {
    const char* bad[] = {"0", "3", "256", "-1", "x"};
    for (const char* r : bad) {
        const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                           ntrn(0, {}, 1, 0, {{{"_r", r}}}), nshp(1, {0})}));
        tc::VoxFile f;
        std::string err;
        TV_CHECK(!parseOk(bytes, f, err));
    }
    // Equal columns in rows 0 and 1 (value 0) are invalid; 4 (columns 0 and 1) is valid.
    tc::VoxFile f;
    std::string err;
    const Bytes ok = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                    ntrn(0, {}, 1, 0, {{{"_r", "4"}}}), nshp(1, {0})}));
    TV_CHECK(parseOk(ok, f, err));
}

TV_TEST(vox_error_bad_translation) {
    tc::VoxFile f;
    std::string err;
    const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                       ntrn(0, {}, 1, 0, {{{"_t", "1 2"}}}), nshp(1, {0})}));
    TV_CHECK(!parseOk(bytes, f, err));
}

TV_TEST(vox_error_scene_graph_cycle_missing_and_root) {
    tc::VoxFile f;
    std::string err;
    const Bytes model = cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})});
    // Cycle: 0 -> 1 (group) -> 0.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(0, {}, 1, 0, {{}}), ngrp(1, {0})})), f, err));
    TV_CHECK(!err.empty());
    // Missing child node 5.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(0, {}, 5, 0, {{}}), nshp(1, {0})})), f, err));
    // Missing root node 0 (only node 1 exists).
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(1, {}, 2, 0, {{}}), nshp(2, {0})})), f, err));
    // Root node 0 is not a transform.
    TV_CHECK(!parseOk(file(200, cat({model, ngrp(0, {1}), nshp(1, {0}), ntrn(2, {}, 1, 0, {{}})})), f, err));
    // Duplicate node id.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(0, {}, 1, 0, {{}}), nshp(1, {0}), nshp(1, {0})})), f, err));
    // Negative node id.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(-1, {}, 1, 0, {{}}), nshp(1, {0})})), f, err));
    // Shape referring to a model that does not exist.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(0, {}, 1, 0, {{}}), nshp(1, {5})})), f, err));
    // Shape with no models.
    TV_CHECK(!parseOk(file(200, cat({model, ntrn(0, {}, 1, 0, {{}}), nshp(1, {})})), f, err));
}

TV_TEST(vox_hidden_subtree_is_not_walked) {
    // A cycle under a hidden transform is never reached, so it is not an error.
    tc::VoxFile f;
    std::string err;
    const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                       ntrn(0, {}, 1, 0, {{}}), ngrp(1, {2}),
                                       ntrn(2, {{"_hidden", "1"}}, 3, 0, {{}}), ngrp(3, {2})}));
    TV_CHECK(parseOk(bytes, f, err));
    TV_CHECK(f.instances.empty());
}

TV_TEST(vox_unknown_chunks_are_skipped) {
    tc::VoxFile f;
    std::string err;
    const Bytes bytes = file(150, cat({chunk("PACK", ints({1})), sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                       chunk("rOBJ", dict({{"a", "b"}})), chunk("NOTE", ints({0}))}));
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK_EQ(f.models.size(), size_t(1));
    TV_CHECK_EQ(f.instances.size(), size_t(1));
}

TV_TEST(vox_import_scale_one_tree_placement_and_material_rules) {
    // Two models at the same spot: the later instance overwrites the earlier one.
    std::vector<Rgba> e(256, Rgba{0, 0, 0, 255});
    e[0] = {10, 20, 30, 255};
    e[1] = {200, 100, 50, 255};
    const Bytes bytes = file(150, cat({
        sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
        sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 2}}),
        rgbaChunk(e),
        matl(2, {{"_type", "_metal"}, {"_metal", "0.8"}, {"_rough", "0.2"}}),
    }));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    VoxelTree tree(2);
    tc::MaterialTable table(16);
    const tc::VoxImportResult r = tc::importVox(f, table, tc::VoxImportSettings{}, ivec3(0, 0, 1), tree);
    TV_CHECK(tree.validate());
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t(1));
    TV_REQUIRE(tree.get(ivec3(0, 0, 0)).has_value());
    const uint16_t id = tree.get(ivec3(0, 0, 0))->material;
    TV_CHECK_EQ(id, uint16_t(17)); // colour 2 (the later model), interned after colour 1
    TV_CHECK(r.min == ivec3(0, 0, 0));
    TV_CHECK(r.max == ivec3(1, 1, 1));
    TV_CHECK_EQ(r.materials, uint32_t(2));
    TV_CHECK_EQ(table.size(), uint32_t(18));
    TV_CHECK(near(table.entries()[id].metallic, 0.8f));
    TV_CHECK(near(table.entries()[id].roughness, 0.2f));
    TV_CHECK(table.entries()[id].albedo == tv::vec3(tc::srgbToLinear(200), tc::srgbToLinear(100), tc::srgbToLinear(50)));
}

TV_TEST(vox_import_emission_metal_glass_values) {
    std::vector<Rgba> e(256, Rgba{0, 0, 0, 255});
    e[0] = {128, 128, 128, 255};
    e[1] = {255, 0, 0, 255};
    e[2] = {0, 255, 0, 255};
    const Bytes bytes = file(200, cat({
        sizeChunk(3, 1, 1), xyzi({{0, 0, 0, 1}, {1, 0, 0, 2}, {2, 0, 0, 3}}), rgbaChunk(e),
        matl(1, {{"_type", "_emit"}, {"_emit", "1"}}),
        matl(2, {{"_type", "_metal"}, {"_metal", "0.8"}, {"_rough", "0.2"}}),
        matl(3, {{"_type", "_glass"}, {"_ior", "0.5"}, {"_trans", "0.25"}}),
    }));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    // Scene voxel (x, 0, 0) -> TruVoxel (x, 0, -1): with offset (0, 0, 1) the voxels sit at
    // (x, 1, 0)? No: tree = offset + (x, 0, -1) = (x, 0, 0) for offset (0, 0, 1).
    VoxelTree tree(2);
    tc::MaterialTable table(16);
    tc::VoxImportSettings settings;
    settings.emissionScale = 4.0f;
    const tc::VoxImportResult r = tc::importVox(f, table, settings, ivec3(0, 0, 1), tree);
    TV_CHECK_EQ(r.voxels, uint64_t(3));
    TV_CHECK_EQ(r.materials, uint32_t(3));
    TV_REQUIRE(tree.get(ivec3(0, 0, 0)).has_value());
    TV_REQUIRE(tree.get(ivec3(1, 0, 0)).has_value());
    TV_REQUIRE(tree.get(ivec3(2, 0, 0)).has_value());
    const uint16_t idEmit = tree.get(ivec3(0, 0, 0))->material;
    const uint16_t idMetal = tree.get(ivec3(1, 0, 0))->material;
    const uint16_t idGlass = tree.get(ivec3(2, 0, 0))->material;
    const tv::GpuMaterial& em = table.entries()[idEmit];
    const float albedo128 = tc::srgbToLinear(128);
    TV_CHECK(em.emission.x == albedo128 * 1.0f * 4.0f);
    TV_CHECK(em.emission.y == albedo128 * 1.0f * 4.0f);
    TV_CHECK(em.emission.z == albedo128 * 1.0f * 4.0f);
    TV_CHECK(em.albedo.x == albedo128);

    const tv::GpuMaterial& mt = table.entries()[idMetal];
    TV_CHECK(near(mt.metallic, 0.8f));
    TV_CHECK(near(mt.roughness, 0.2f));
    TV_CHECK(near(mt.emission.x, 0.0f) && near(mt.emission.y, 0.0f) && near(mt.emission.z, 0.0f));
    TV_CHECK(near(table.info(idMetal).transmission, 0.0f));
    TV_CHECK(near(table.info(idMetal).ior, 1.5f));

    const tv::GpuMaterial& gl = table.entries()[idGlass];
    TV_CHECK(near(gl.metallic, 0.0f));
    TV_CHECK(near(table.info(idGlass).transmission, 1.0f));
    TV_CHECK(near(table.info(idGlass).ior, 1.5f));
}

TV_TEST(vox_import_scale_25_counts_and_interning) {
    // Three voxels in a row: colour 1 (emissive), colours 2, 2 (diffuse).
    std::vector<Rgba> e(256, Rgba{0, 0, 0, 255});
    e[0] = {128, 128, 128, 255};
    e[1] = {255, 0, 0, 255};
    const Bytes bytes = file(150, cat({sizeChunk(3, 1, 1), xyzi({{0, 0, 0, 1}, {1, 0, 0, 2}, {2, 0, 0, 2}}),
                                       rgbaChunk(e), matl(1, {{"_type", "_emit"}, {"_emit", "1"}})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    tc::MaterialTable table(16);
    VoxelTree tree(4); // extent 256
    tc::VoxImportSettings settings;
    settings.scale = 25;
    // Voxel (x, 0, 0) -> TruVoxel (x, 0, -1); box at offset + 25 * c = (25x, 0, 25 - 25) for
    // offset (0, 0, 25).
    const tc::VoxImportResult r = tc::importVox(f, table, settings, ivec3(0, 0, 25), tree);
    TV_CHECK_EQ(r.voxels, uint64_t(3 * 25 * 25 * 25));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t(3 * 25 * 25 * 25));
    TV_CHECK_EQ(r.materials, uint32_t(2));
    TV_CHECK_EQ(table.size(), uint32_t(18)); // 16 reserved + 2 interned, not 3
    TV_CHECK(r.min == ivec3(0, 0, 0));
    TV_CHECK(r.max == ivec3(75, 25, 25));
    TV_REQUIRE(tree.get(ivec3(12, 10, 10)).has_value());
    TV_REQUIRE(tree.get(ivec3(30, 10, 10)).has_value());
    TV_REQUIRE(tree.get(ivec3(60, 10, 10)).has_value());
    TV_CHECK(tree.get(ivec3(12, 10, 10))->material != tree.get(ivec3(30, 10, 10))->material);
    TV_CHECK(tree.get(ivec3(30, 10, 10))->material == tree.get(ivec3(60, 10, 10))->material);
    TV_CHECK(!tree.get(ivec3(75, 10, 10)).has_value());
    TV_CHECK(!tree.get(ivec3(12, 25, 10)).has_value());
    TV_CHECK(tree.validate());
    TV_CHECK(table.entries()[tree.get(ivec3(12, 10, 10))->material].emission.x > 0.0f);
    TV_CHECK(table.entries()[tree.get(ivec3(30, 10, 10))->material].emission.x == 0.0f);
}

TV_TEST(vox_import_bad_scale_writes_nothing) {
    const Bytes bytes = file(150, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    VoxelTree empty(2);
    tc::MaterialTable table(16);
    tc::VoxImportSettings bad;
    bad.scale = 0;
    TV_CHECK_EQ(tc::importVox(f, table, bad, ivec3(0), empty).voxels, uint64_t(0));
    bad.scale = 65;
    TV_CHECK_EQ(tc::importVox(f, table, bad, ivec3(0), empty).voxels, uint64_t(0));
    TV_CHECK_EQ(empty.stats().voxelCount, uint64_t(0));
    TV_CHECK_EQ(table.size(), uint32_t(16));
}

// The real Procibattle export (tests/data/content/car_sedan_16.vox): 14341 voxels, one model
// (30 x 76 x 28), instance translation (0, 0, 14), colours 1..255 used by 117 colour indices.
// Values come from Procibattle's own reader and voxelizer (see the report for the commands):
//   model ijk bounds: x [-15, 14], y [0, 27], z [-38, 37]; checksum over ijk of
//   (x * 73856093) ^ (y * 19349663) ^ (z * 83492791), summed mod 2^32: 1794848415.
//   Emissive colour indices used: 16 (72 voxels); glass indices: 16; MATL entries: 32.
constexpr const char* kCarPath = TV_TEST_DATA_DIR "/content/car_sedan_16.vox";

TV_TEST(vox_car_sedan_16_file_parses_to_expected_counts) {
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(tc::loadVox(kCarPath, f, &err));
    TV_CHECK_EQ(f.version, 200);
    TV_REQUIRE(f.models.size() == 1);
    TV_CHECK(f.models[0].size == ivec3(30, 76, 28));
    TV_CHECK_EQ(f.models[0].voxels.size(), size_t(14341));
    TV_CHECK_EQ(f.skipped, uint64_t(0));
    TV_REQUIRE(f.instances.size() == 1);
    TV_CHECK(f.instances[0].translation == ivec3(0, 0, 14));
    TV_CHECK(f.instances[0].name == "car_sedan_0");
    ivec3 lo, hi;
    TV_REQUIRE(tc::voxBounds(f, lo, hi));
    TV_CHECK(lo == ivec3(-15, 0, -38));
    TV_CHECK(hi == ivec3(15, 28, 38));
    TV_CHECK_EQ(f.materials[224].type, tc::VoxMaterialType::Emit);
    TV_CHECK_EQ(f.materials[240].type, tc::VoxMaterialType::Glass);
    TV_CHECK(near(f.materials[240].ior, 1.5f));
    TV_CHECK(near(f.materials[240].trans, 0.5f));
}

TV_TEST(vox_car_sedan_16_import_reproduces_model_voxels) {
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(tc::loadVox(kCarPath, f, &err));
    ivec3 lo, hi;
    TV_REQUIRE(tc::voxBounds(f, lo, hi));
    const ivec3 offset = ivec3(0) - lo; // the global offset: model ijk + offset is the tree
    VoxelTree tree(4);                  // extent 256 >= 76
    tc::MaterialTable table(16);
    const tc::VoxImportResult r = tc::importVox(f, table, tc::VoxImportSettings{}, offset, tree);
    TV_CHECK_EQ(r.voxels, uint64_t(14341));
    TV_CHECK_EQ(tree.stats().voxelCount, uint64_t(14341));
    TV_CHECK(r.min == ivec3(0, 0, 0));
    TV_CHECK(r.max == ivec3(30, 28, 76));
    TV_CHECK_EQ(r.materials, uint32_t(117));
    TV_CHECK_EQ(table.size(), uint32_t(16 + 117));
    TV_CHECK(tree.validate());

    uint64_t hits = 0, checksum = 0, emissive = 0;
    for (int32_t x = 0; x < 30; ++x)
        for (int32_t y = 0; y < 28; ++y)
            for (int32_t z = 0; z < 76; ++z) {
                const auto a = tree.get(ivec3(x, y, z));
                if (!a) continue;
                ++hits;
                const int64_t i = int64_t(x) - offset.x, j = int64_t(y) - offset.y, k = int64_t(z) - offset.z;
                const uint32_t h = static_cast<uint32_t>(i) * 73856093u ^ static_cast<uint32_t>(j) * 19349663u ^
                                   static_cast<uint32_t>(k) * 83492791u;
                checksum += h;
                if (table.entries()[a->material].emission.x > 0.0f) ++emissive;
            }
    TV_CHECK_EQ(hits, uint64_t(14341));
    TV_CHECK_EQ(checksum & 0xffffffffu, uint64_t(1794848415u));
    TV_CHECK_EQ(emissive, uint64_t(72));
}

// ---------------------------------------------------------------- hostile scene graphs and MATL

// A 1-voxel model under a chain of nested transforms: node 1 has translation ts[0], ..., the
// shape is the last node.
Bytes transformChain(const std::vector<std::string>& ts) {
    const int32_t n = static_cast<int32_t>(ts.size());
    Bytes children = cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})});
    append(children, ntrn(0, {}, 1, 0, {{}}));
    for (int32_t i = 0; i < n; ++i) append(children, ntrn(i + 1, {}, i + 2, 0, {{{"_t", ts[size_t(i)]}}}));
    append(children, nshp(n + 1, {0}));
    return file(200, children);
}

TV_TEST(vox_scene_dag_fan_out_fails_fast) {
    // Node i (1..39) is an nGRP listing node i + 1 twice: 2^39 walks, no shapes. The walk has to
    // stop at kVoxMaxSceneVisits.
    Bytes children = cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})});
    append(children, ntrn(0, {}, 1, 0, {{}}));
    for (int32_t i = 1; i <= 39; ++i) append(children, ngrp(i, {i + 1, i + 1}));
    append(children, ngrp(40, {}));
    const Bytes bytes = file(200, children);
    tc::VoxFile f;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = parseOk(bytes, f, err);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    TV_CHECK(!ok);
    TV_CHECK(!err.empty());
    TV_CHECK(ms.count() < 5000);
}

TV_TEST(vox_scene_instance_limits) {
    // 2^17 paths to shapes: the instance limit (2^16) stops the walk.
    Bytes children = cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}})});
    append(children, ntrn(0, {}, 1, 0, {{}}));
    for (int32_t i = 1; i <= 17; ++i) append(children, ngrp(i, {i + 1, i + 1}));
    append(children, nshp(18, {0}));
    tc::VoxFile f;
    std::string err;
    TV_CHECK(!parseOk(file(200, children), f, err));

    // Instance voxels: a 1048576-voxel model (128 x 128 x 64) placed 256 times is 2^28 voxels
    // (allowed); the 257th instance goes over kVoxMaxInstanceVoxels.
    std::vector<Rgba> big;
    big.reserve(128 * 128 * 64);
    for (int z = 0; z < 64; ++z)
        for (int y = 0; y < 128; ++y)
            for (int x = 0; x < 128; ++x) big.push_back({uint8_t(x), uint8_t(y), uint8_t(z), 1});
    auto manyInstances = [&](int count) {
        Bytes c = cat({sizeChunk(128, 128, 64), xyzi(big)});
        std::vector<int32_t> ids;
        for (int32_t i = 0; i < count; ++i) ids.push_back(i + 2);
        append(c, ntrn(0, {}, 1, 0, {{}}));
        append(c, ngrp(1, ids));
        for (int32_t i = 0; i < count; ++i) append(c, nshp(i + 2, {0}));
        return file(200, c);
    };
    TV_CHECK(parseOk(manyInstances(256), f, err));
    TV_CHECK_EQ(f.instances.size(), size_t(256));
    TV_CHECK(!parseOk(manyInstances(257), f, err));
}

TV_TEST(vox_nested_translation_overflow_rejected) {
    tc::VoxFile f;
    std::string err;
    // One component beyond the bound (int64 max and min parse, then must be rejected).
    TV_CHECK(!parseOk(transformChain({"9223372036854775807 0 0"}), f, err));
    TV_CHECK(!parseOk(transformChain({"-9223372036854775808 0 0"}), f, err));
    TV_CHECK(!parseOk(transformChain({"9223372036854775807 9223372036854775807 0"}), f, err));
    // Four nested 2^62: each is out of range; the sum would wrap to 0 without the check.
    const std::string big = "4611686018427387904 0 0";
    TV_CHECK(!parseOk(transformChain({big, big, big, big}), f, err));
    // Nested sums: 16000000 alone is in range, two levels make 32000000 > 2^24 = 16777216.
    TV_CHECK(parseOk(transformChain({"16000000 0 0"}), f, err));
    TV_CHECK(!parseOk(transformChain({"16000000 0 0", "16000000 0 0"}), f, err));
    // The bound itself is allowed.
    TV_CHECK(parseOk(transformChain({"16777216 0 0"}), f, err));
    TV_CHECK(sameIvec(f.instances[0].translation, ivec3(16777216, 0, 0)));
}

TV_TEST(vox_huge_name_is_capped) {
    const std::string longName(100000, 'n');
    const Bytes bytes = file(200, cat({sizeChunk(1, 1, 1), xyzi({{0, 0, 0, 1}}),
                                       ntrn(0, {{"_name", longName}}, 1, 0, {{}}), nshp(1, {0})}));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_REQUIRE(f.instances.size() == 1);
    TV_CHECK_EQ(f.instances[0].name.size(), size_t(256));
    TV_CHECK(f.instances[0].name == longName.substr(0, 256));
}

TV_TEST(vox_matl_values_are_sanitized_before_import) {
    std::vector<Rgba> e(256, Rgba{255, 255, 255, 255}); // white: albedo 1 in every channel
    const Bytes bytes = file(200, cat({
        sizeChunk(6, 1, 1),
        xyzi({{0, 0, 0, 1}, {1, 0, 0, 2}, {2, 0, 0, 3}, {3, 0, 0, 4}, {4, 0, 0, 5}, {5, 0, 0, 6}}),
        rgbaChunk(e),
        matl(1, {{"_type", "_emit"}, {"_emit", "3e38"}}),              // huge: clamped to 1000
        matl(2, {{"_type", "_emit"}, {"_emit", "-5"}}),                // negative: 0
        matl(3, {{"_type", "_emit"}, {"_emit", "inf"}}),               // non-finite: default 0
        matl(4, {{"_type", "_emit"}, {"_emit", "nan"}}),               // non-finite: default 0
        matl(5, {{"_type", "_metal"}, {"_metal", "1e30"}, {"_rough", "-3"}}), // metal 1, rough 0
        matl(6, {{"_type", "_glass"}, {"_ior", "1e30"}, {"_trans", "9e9"}}),  // ior 4, trans 1
    }));
    tc::VoxFile f;
    std::string err;
    TV_REQUIRE(parseOk(bytes, f, err));
    TV_CHECK(f.materials[1].emit == 1000.0f);
    TV_CHECK(f.materials[2].emit == 0.0f);
    TV_CHECK(f.materials[3].emit == 0.0f);
    TV_CHECK(f.materials[4].emit == 0.0f);
    TV_CHECK(f.materials[5].metal == 1.0f && f.materials[5].rough == 0.0f);
    TV_CHECK(f.materials[6].ior == 4.0f && f.materials[6].trans == 1.0f);

    // The default model placement keeps voxel x (no nTRN): voxels at (x, 0, 0) -> (x, 0, -1).
    tc::MaterialTable table(tc::kFirstImportedMaterial);
    VoxelTree tree(4);
    tc::importVox(f, table, tc::VoxImportSettings{}, ivec3(0, 1, 8), tree);
    uint16_t ids[6] = {};
    for (int32_t x = 0; x < 6; ++x) {
        const auto a = tree.get(ivec3(x, 1, 7));
        TV_REQUIRE(a.has_value());
        ids[x] = a->material;
    }
    for (uint16_t id : ids) {
        const tv::GpuMaterial& m = table.entries()[id];
        for (const float v : {m.albedo.x, m.albedo.y, m.albedo.z, m.emission.x, m.emission.y, m.emission.z,
                              m.roughness, m.metallic})
            TV_CHECK(std::isfinite(v));
    }
    // albedo 1 * emit * emissionScale 4.
    TV_CHECK(near(table.entries()[ids[0]].emission.x, 4000.0f, 1e-2f));
    TV_CHECK(near(table.entries()[ids[0]].emission.z, 4000.0f, 1e-2f));
    TV_CHECK(table.entries()[ids[1]].emission == tv::vec3(0.0f));
    TV_CHECK(table.entries()[ids[2]].emission == tv::vec3(0.0f));
    TV_CHECK(table.entries()[ids[3]].emission == tv::vec3(0.0f));
    TV_CHECK(near(table.entries()[ids[4]].metallic, 1.0f) && near(table.entries()[ids[4]].roughness, 0.0f));
    TV_CHECK(near(table.info(ids[5]).ior, 4.0f) && near(table.info(ids[5]).transmission, 1.0f));
}

} // namespace
