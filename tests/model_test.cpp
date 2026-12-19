// M13: model tests (content/model.hpp): palettes and material ids, the soup, the voxelized car
// against Procibattle's count, parts and their transforms, the streamed model scene (exact
// sub-box generation, ground contact, layout), the flat ground source and coarse generation
// (M13e: generateCoarse against the majority of the full generation, threads). Low densities keep
// every test fast; the 400 voxels/m numbers are measured outside the tests.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include "content/gltf.hpp"
#include "content/materials.hpp"
#include "content/model.hpp"
#include "content/voxelize.hpp"
#include "test.hpp"
#include "voxel/format.hpp"
#include "voxel/tree.hpp"
#include "voxel/world.hpp"
#include "world/generators.hpp"

namespace {

using tv::content::FlatGroundSource;
using tv::content::kFirstImportedMaterial;
using tv::content::MaterialTable;
using tv::content::ModelInstance;
using tv::content::ModelSceneSource;
using tv::content::ModelSettings;
using tv::content::Placement;
using tv::content::VoxelModel;
using tv::content::Voxelizer;
using tv::content::TriangleSoup;
using tv::ivec3;
using tv::voxel::VoxelAttr;
using tv::voxel::VoxelTree;

bool near(float a, float b, float eps = 1e-6f) { return std::fabs(a - b) <= eps; }

std::filesystem::path dataPath(const char* name) {
    return std::filesystem::path(TV_TEST_DATA_DIR) / "content" / name;
}

// Low-density settings for speed: 32 voxels/m. The palette pass samples at 0.4 / 4 metres
// here (the spec's 32 costs seconds per model: medianCut is linear in the samples), which
// still gives every group a palette; the palette-quality checks do not depend on the density.
ModelSettings lowSettings() {
    ModelSettings s;
    s.voxelsPerMetre = 32.0;
    s.paletteVoxelsPerMetre = 4.0;
    return s;
}

bool nearly(double a, double b, double tol = 1e-4) {
    return std::fabs(a - b) <= tol;
}

// Ground contact of instance `i`: whether an imported voxel lies in the row below the ground
// top (y = 29999) and whether one lies in the row at y = 30000. Only the rows near the ground
// are generated (a sub-box of the chunks), so this stays cheap.
struct Contact {
    bool below = false;
    bool atTop = false;
};
Contact groundContact(const ModelSceneSource& scene, size_t i) {
    ivec3 bMin, bMax;
    scene.instanceBounds(i, bMin, bMax);
    Contact c;
    for (int32_t cz = (bMin.z / 256) * 256; cz < bMax.z; cz += 256) {
        for (int32_t cx = (bMin.x / 256) * 256; cx < bMax.x; cx += 256) {
            const ivec3 chunkMin(cx, (bMin.y / 256) * 256, cz);
            const ivec3 lo = max(bMin, chunkMin) - chunkMin;
            const ivec3 hi = min(bMax, chunkMin + ivec3(256)) - chunkMin;
            if (lo.x >= hi.x || lo.z >= hi.z) continue;
            // Local rows 44..51 (world 29996..30003) as the sub-box; bricks of 4 rows.
            const int32_t y0 = 44, y1 = 52;
            VoxelTree chunk(tv::voxel::kChunkLevel);
            scene.generate(chunkMin, ivec3(lo.x, y0, lo.z), ivec3(hi.x, y1, hi.z), chunk);
            std::vector<VoxelAttr> attrs;
            for (int32_t z = (lo.z / 4) * 4; z < hi.z; z += 4) {
                for (int32_t y = y0; y < y1; y += 4) {
                    for (int32_t x = (lo.x / 4) * 4; x < hi.x; x += 4) {
                        attrs.clear();
                        const uint64_t mask = chunk.readBrick(ivec3(x, y, z), &attrs);
                        size_t rank = 0;
                        for (uint32_t bit = 0; bit < 64; ++bit) {
                            if (!((mask >> bit) & 1)) continue;
                            const VoxelAttr a = attrs[rank++];
                            const ivec3 p = chunkMin + ivec3(x, y, z) + tv::voxel::childCoord(bit);
                            if (a.material < kFirstImportedMaterial) continue;
                            if (p.x < bMin.x || p.x >= bMax.x || p.z < bMin.z || p.z >= bMax.z) continue;
                            if (p.y == 29999) c.below = true;
                            if (p.y == 30000) c.atTop = true;
                        }
                    }
                }
            }
        }
    }
    return c;
}

} // namespace

// ---------------------------------------------------------------------------------------------
// Palettes and the soup
// ---------------------------------------------------------------------------------------------

TV_TEST(model_palettes_and_material_ids) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("car_sedan.glb"), table, lowSettings(), &error));
    // Two glTF materials plus the default group.
    TV_REQUIRE(model.groups().size() == 3);
    std::vector<std::vector<uint16_t>> first;
    for (const auto& g : model.groups()) {
        TV_CHECK(!g.palette.empty());
        std::vector<uint16_t> ids;
        for (const auto& e : g.palette) {
            TV_CHECK(e.material >= kFirstImportedMaterial);
            ids.push_back(e.material);
        }
        first.push_back(ids);
    }
    const uint32_t sizeAfterFirst = table.size();
    TV_CHECK(sizeAfterFirst > kFirstImportedMaterial);

    // The same model loaded again into the same table gets the same ids, and adds none.
    VoxelModel again;
    TV_REQUIRE(again.load(dataPath("car_sedan.glb"), table, lowSettings(), &error));
    TV_CHECK_EQ(table.size(), sizeAfterFirst);
    TV_REQUIRE(again.groups().size() == first.size());
    for (size_t g = 0; g < first.size(); ++g) {
        TV_REQUIRE(again.groups()[g].palette.size() == first[g].size());
        for (size_t j = 0; j < first[g].size(); ++j) {
            TV_CHECK_EQ(again.groups()[g].palette[j].material, first[g][j]);
        }
    }
    // Every palette entry's material is a real entry of the table (albedo in [0, 1]).
    const auto entries = table.entries();
    for (const auto& g : model.groups()) {
        for (const auto& e : g.palette) {
            const auto& gm = entries[e.material];
            TV_CHECK(gm.albedo.x >= 0.0f && gm.albedo.x <= 1.0f);
            TV_CHECK(gm.albedo.y >= 0.0f && gm.albedo.y <= 1.0f);
            TV_CHECK(gm.albedo.z >= 0.0f && gm.albedo.z <= 1.0f);
        }
    }
}

TV_TEST(model_soup_triangle_count) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("car_sedan.glb"), table, lowSettings(), &error));
    size_t expected = 0;
    for (const auto& mesh : model.gltf().meshes) {
        for (const auto& p : mesh.primitives) expected += p.indices.size() / 3;
    }
    TriangleSoup soup;
    model.buildSoup(-1, 0.0, Placement{}, soup);
    TV_CHECK_EQ(soup.triangles.size(), expected);
    TV_CHECK_EQ(expected, size_t(228));
    TV_CHECK_EQ(soup.groups.size(), size_t(3));
    // Triangles are in node order: the body's first triangles use the atlas group (0).
    TV_CHECK_EQ(soup.triangles[0].group, 0u);
    TV_CHECK_EQ(soup.triangles.back().group, 0u); // wheels are on the atlas material
}

TV_TEST(model_voxel_count_near_procibattle) {
    // Procibattle voxelizes this car at 32 voxels/m: fill="shell" gives 43023 voxels and
    // fill="solid" 279231. Our shell surface is the same set of voxels (43023). Our solid fill
    // with shellDepth 0 (the solid interior, no shell limit) gives exactly 279231 as well.
    // With the default shellDepth of 3 the interior deeper than 3 voxels is left empty, which
    // gives fewer voxels (126475 here), so that case is only checked to lie between the two.
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("car_sedan.glb"), table, lowSettings(), &error));
    TriangleSoup soup;
    model.buildSoup(-1, 0.0, Placement{}, soup);

    tv::content::VoxelizeSettings shellSettings = lowSettings().voxelize;
    shellSettings.fill = tv::content::Fill::Shell;
    std::vector<tv::content::VoxelOut> shell;
    Voxelizer shellVox(soup, shellSettings);
    shellVox.voxelize(shellVox.boundsMin(), shellVox.boundsMax(), shell);
    TV_CHECK_EQ(shell.size(), size_t(43023));

    tv::content::VoxelizeSettings deepSettings = lowSettings().voxelize;
    deepSettings.shellDepth = 0.0;
    std::vector<tv::content::VoxelOut> solid;
    Voxelizer solidVox(soup, deepSettings);
    TV_REQUIRE(!solidVox.empty());
    solidVox.voxelize(solidVox.boundsMin(), solidVox.boundsMax(), solid);
    TV_CHECK_EQ(solid.size(), size_t(279231));

    std::vector<tv::content::VoxelOut> defaultSolid;
    Voxelizer defaultVox(soup, lowSettings().voxelize);
    defaultVox.voxelize(defaultVox.boundsMin(), defaultVox.boundsMax(), defaultSolid);
    TV_CHECK(defaultSolid.size() > shell.size());
    TV_CHECK(defaultSolid.size() < solid.size());
}

TV_TEST(model_street_light_emissive_palettes) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("street_light.glb"), table, lowSettings(), &error));
    TV_REQUIRE(model.groups().size() == 3);
    // Group 1 is atlas_emissive (emissiveFactor 1): some of its palette entries emit.
    const auto entries = table.entries();
    bool emits = false;
    for (const auto& e : model.groups()[1].palette) {
        const auto& gm = entries[e.material];
        if (gm.emission.x > 0.0f || gm.emission.y > 0.0f || gm.emission.z > 0.0f) emits = true;
    }
    TV_CHECK(emits);
    // Group 0 (plain atlas) does not emit.
    for (const auto& e : model.groups()[0].palette) {
        const auto& gm = entries[e.material];
        TV_CHECK(gm.emission.x == 0.0f && gm.emission.y == 0.0f && gm.emission.z == 0.0f);
    }
}

TV_TEST(model_load_missing_file_fails) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_CHECK(!model.load(dataPath("no_such_model.glb"), table, lowSettings(), &error));
    TV_CHECK(!error.empty());
    TV_CHECK_EQ(table.size(), kFirstImportedMaterial);
}

// ---------------------------------------------------------------------------------------------
// Parts
// ---------------------------------------------------------------------------------------------

TV_TEST(model_excavator_parts_and_rest_transforms) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    ModelSettings settings = lowSettings();
    settings.voxelsPerMetre = 16.0; // 17 part shapes: kept small for the Debug budget
    TV_REQUIRE(model.load(dataPath("excavator.glb"), table, settings, &error));
    std::vector<VoxelModel::Part> parts;
    TV_REQUIRE(model.buildParts(parts, &error));
    TV_REQUIRE(parts.size() == 17);
    for (size_t k = 0; k < parts.size(); ++k) {
        TV_CHECK_EQ(parts[k].node, static_cast<int32_t>(k));
        TV_REQUIRE(parts[k].shape != nullptr);
        TV_CHECK(parts[k].shape->rootLevel() >= 1);
        TV_CHECK(parts[k].shape->rootLevel() <= tv::voxel::kMaxObjectRootLevel);
    }
    // The house has a second, emissive, primitive: its shape is non-empty.
    TV_CHECK(parts[13].shape->stats().voxelCount > 0);

    // At rest, each part's pivot sits at vpm * the node's rest world translation (+ placement).
    const double vpm = model.settings().voxelsPerMetre;
    const auto rest = tv::content::restPose(model.gltf());
    std::vector<tv::voxel::RigidTransform> tr;
    model.partTransforms(-1, 0.0, Placement{}, tr);
    TV_REQUIRE(tr.size() == parts.size());
    for (size_t k = 0; k < parts.size(); ++k) {
        const auto& w = rest[static_cast<size_t>(parts[k].node)];
        TV_CHECK(nearly(tr[k].position.x, vpm * w.m[0][3], 1e-3));
        TV_CHECK(nearly(tr[k].position.y, vpm * w.m[1][3], 1e-3));
        TV_CHECK(nearly(tr[k].position.z, vpm * w.m[2][3], 1e-3));
        TV_CHECK(tr[k].pivot == parts[k].pivot);
        // The part's rotation is its node's world rest rotation (columns normalized).
        const auto& W = rest[static_cast<size_t>(parts[k].node)];
        const double M[3][3] = {
            {1.0 - 2.0 * (tr[k].rotation.y * tr[k].rotation.y + tr[k].rotation.z * tr[k].rotation.z),
             2.0 * (tr[k].rotation.x * tr[k].rotation.y - tr[k].rotation.z * tr[k].rotation.w),
             2.0 * (tr[k].rotation.x * tr[k].rotation.z + tr[k].rotation.y * tr[k].rotation.w)},
            {2.0 * (tr[k].rotation.x * tr[k].rotation.y + tr[k].rotation.z * tr[k].rotation.w),
             1.0 - 2.0 * (tr[k].rotation.x * tr[k].rotation.x + tr[k].rotation.z * tr[k].rotation.z),
             2.0 * (tr[k].rotation.y * tr[k].rotation.z - tr[k].rotation.x * tr[k].rotation.w)},
            {2.0 * (tr[k].rotation.x * tr[k].rotation.z - tr[k].rotation.y * tr[k].rotation.w),
             2.0 * (tr[k].rotation.y * tr[k].rotation.z + tr[k].rotation.x * tr[k].rotation.w),
             1.0 - 2.0 * (tr[k].rotation.x * tr[k].rotation.x + tr[k].rotation.y * tr[k].rotation.y)}};
        for (int c = 0; c < 3; ++c) {
            const double len = std::sqrt(W.m[0][c] * W.m[0][c] + W.m[1][c] * W.m[1][c] + W.m[2][c] * W.m[2][c]);
            for (int row = 0; row < 3; ++row) TV_CHECK(nearly(M[row][c], W.m[row][c] / len, 1e-5));
        }
    }
    // With a placement: position = placement + R(q) * (vpm * translation); identity rotation.
    Placement p;
    p.position[0] = 100.0;
    p.position[1] = 200.0;
    p.position[2] = 300.0;
    model.partTransforms(-1, 0.0, p, tr);
    TV_REQUIRE(tr.size() == parts.size());
    const auto& w13 = rest[13];
    TV_CHECK(nearly(tr[13].position.x, 100.0 + vpm * w13.m[0][3], 1e-3));
    TV_CHECK(nearly(tr[13].position.y, 200.0 + vpm * w13.m[1][3], 1e-3));
    TV_CHECK(nearly(tr[13].position.z, 300.0 + vpm * w13.m[2][3], 1e-3));
}

TV_TEST(model_excavator_work_moves_the_house) {
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("excavator.glb"), table, lowSettings(), &error));
    const int32_t work = model.animation("work");
    TV_REQUIRE(work >= 0);
    TV_CHECK_EQ(model.animation("nope"), -1);
    std::vector<tv::voxel::RigidTransform> rest, moving;
    model.partTransforms(-1, 0.0, Placement{}, rest);
    model.partTransforms(work, 0.25, Placement{}, moving);
    TV_REQUIRE(rest.size() == moving.size());
    // The house (part 13) turns about y during "work"; its rest rotation is the identity.
    TV_CHECK(std::fabs(rest[13].rotation.y) < 1e-6f);
    TV_CHECK(std::fabs(moving[13].rotation.y) > 0.1f);
    TV_CHECK(std::fabs(moving[13].rotation.x - rest[13].rotation.x) < 1e-3f);
    // Parts that do not move in the clip (the body keeps its rest translation) differ at most
    // by their rotation keys; the boom (14) differs from rest too.
    TV_CHECK(std::fabs(moving[14].rotation.w - rest[14].rotation.w) > 1e-4f ||
             std::fabs(moving[14].rotation.x - rest[14].rotation.x) > 1e-4f ||
             std::fabs(moving[14].position.y - rest[14].position.y) > 1e-4f);
}

// ---------------------------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------------------------

TV_TEST(model_flat_ground_source_basics) {
    const FlatGroundSource ground(ivec3(0, -4, 0), ivec3(512, 0, 512), tv::world::kStone);
    TV_CHECK(ground.boundsMin() == ivec3(0, -4, 0));
    TV_CHECK(ground.boundsMax() == ivec3(512, 0, 512));
    TV_CHECK(ground.mayHaveContent(ivec3(0, -256, 0)));
    TV_CHECK(!ground.mayHaveContent(ivec3(0, 0, 0)));   // above the top
    TV_CHECK(!ground.mayHaveContent(ivec3(512, -256, 0))); // beyond x
    int32_t yMin = 0, yMax = 0;
    TV_REQUIRE(ground.contentRange(0, 256, yMin, yMax));
    TV_CHECK_EQ(yMin, -4);
    TV_CHECK_EQ(yMax, 0);
    TV_CHECK(!ground.contentRange(512, 0, yMin, yMax));

    VoxelTree chunk(tv::voxel::kChunkLevel);
    ground.generate(ivec3(0, -256, 0), ivec3(0, 0, 0), ivec3(256, 256, 256), chunk);
    const auto top = chunk.get(ivec3(10, 255, 10));
    TV_REQUIRE(top.has_value());
    TV_CHECK_EQ(top->material, static_cast<uint16_t>(tv::world::kStone));
    TV_CHECK(!chunk.get(ivec3(10, 251, 10)).has_value());
    // Writing only a sub-box leaves the rest alone.
    VoxelTree part(tv::voxel::kChunkLevel);
    ground.generate(ivec3(0, -256, 0), ivec3(0, 0, 0), ivec3(10, 256, 256), part);
    TV_CHECK(part.get(ivec3(5, 255, 5)).has_value());
    TV_CHECK(!part.get(ivec3(50, 255, 5)).has_value());
}

TV_TEST(model_scene_sub_boxes_match_whole_box) {
    // One car, generated over a chunk as one box and as several sub-boxes: identical voxels.
    MaterialTable table(kFirstImportedMaterial);
    auto car = std::make_shared<VoxelModel>();
    std::string error;
    TV_REQUIRE(car->load(dataPath("car_sedan.glb"), table, lowSettings(), &error));
    ModelInstance inst;
    inst.model = car;
    inst.placement.position[0] = 600.0;
    inst.placement.position[1] = 500.0;
    inst.placement.position[2] = 600.0;
    std::vector<ModelInstance> instances{inst};
    ModelSceneSource scene(nullptr, instances);
    TV_REQUIRE(scene.instanceCount() == 1);
    ivec3 bMin, bMax;
    scene.instanceBounds(0, bMin, bMax);
    const ivec3 chunkMin((bMin.x / 256) * 256, (bMin.y / 256) * 256, (bMin.z / 256) * 256);

    VoxelTree whole(tv::voxel::kChunkLevel);
    scene.generate(chunkMin, ivec3(0, 0, 0), ivec3(256, 256, 256), whole);
    VoxelTree split(tv::voxel::kChunkLevel);
    // Eight octant-ish sub-boxes with uneven cuts.
    const int32_t cutsX[] = {0, 100, 256}, cutsY[] = {0, 37, 256}, cutsZ[] = {0, 128, 256};
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c)
                scene.generate(chunkMin, ivec3(cutsX[a], cutsY[b], cutsZ[c]),
                               ivec3(cutsX[a + 1], cutsY[b + 1], cutsZ[c + 1]), split);

    size_t solid = 0;
    std::vector<VoxelAttr> wa, sa;
    for (int32_t z = 0; z < 256; z += 4) {
        for (int32_t y = 0; y < 256; y += 4) {
            for (int32_t x = 0; x < 256; x += 4) {
                wa.clear();
                sa.clear();
                const uint64_t wm = whole.readBrick(ivec3(x, y, z), &wa);
                const uint64_t sm = split.readBrick(ivec3(x, y, z), &sa);
                TV_CHECK(wm == sm);
                TV_CHECK(wa == sa);
                solid += static_cast<size_t>(std::popcount(wm));
            }
        }
    }
    TV_CHECK(solid > 0);
}

TV_TEST(model_scene_layout_ground_contact_and_camera) {
    const std::vector<std::filesystem::path> files = {
        dataPath("car_sedan.glb"),   dataPath("excavator.glb"), dataPath("tree_oak.glb"),
        dataPath("building_shop.glb"), dataPath("street_light.glb"),
    };
    MaterialTable table(kFirstImportedMaterial);
    tv::world::SceneInfo info;
    std::string error;
    ModelSettings settings = lowSettings();
    settings.paletteVoxelsPerMetre = 2.0; // five palette passes: the coarsest palette density
    auto scene = tv::content::modelScene(files, 1024, settings, table, &info, &error);
    TV_REQUIRE(scene != nullptr);
    TV_CHECK_EQ(scene->instanceCount(), size_t(5));
    TV_CHECK(info.description == "models: 5 files, 32 voxels/m, ground 1024 voxels");

    // Ground: x/z [32768 - 512, 32768 + 512), y [29996, 30000); the union bounds include it.
    TV_CHECK(scene->boundsMin().x <= 32768 - 512);
    TV_CHECK(scene->boundsMax().x >= 32768 + 512);
    TV_CHECK_EQ(scene->boundsMin().y, 29996);
    TV_CHECK(scene->mayHaveContent(ivec3(32768 - 256, 29952, 32768 - 256)));

    // Each model stands on the ground: its lowest imported voxel is at y == 30000.
    int32_t prevMaxX = 0;
    for (size_t i = 0; i < scene->instanceCount(); ++i) {
        const Contact contact = groundContact(*scene, i);
        TV_CHECK(!contact.below);
        TV_CHECK(contact.atTop);
        ivec3 bMin, bMax;
        scene->instanceBounds(i, bMin, bMax);
        TV_CHECK(bMin.x < bMax.x && bMin.z < bMax.z);
        if (i > 0) {
            // Consecutive models are separated by about 2 m (64 voxels at 32/m).
            const int32_t gap = bMin.x - prevMaxX;
            TV_CHECK(gap >= 60 && gap <= 70);
        }
        prevMaxX = bMax.x;
        // The row is centred on 32768 in z (bounds within 2 voxels of symmetric about it).
        const int32_t zc = (bMin.z + bMax.z) / 2;
        TV_CHECK(zc >= 32768 - 4 && zc <= 32768 + 4);
    }

    // Default camera: centred in x, 1.7 m above the ground top, looking at -z, pitch -10 deg.
    TV_CHECK(nearly(info.defaultCamera.position.x, 32768.0, 1e-3));
    TV_CHECK(nearly(info.defaultCamera.position.y, 30000.0 + 1.7 * 32.0, 1e-2));
    TV_CHECK(info.defaultCamera.position.z >= 32768.0f + 128.0f - 1e-3f);
    TV_CHECK(nearly(info.defaultCamera.yaw, 3.14159265358979, 1e-5));
    TV_CHECK(nearly(info.defaultCamera.pitch, -10.0 * 3.14159265358979 / 180.0, 1e-5));

    // Bad sizes fail.
    TV_CHECK(tv::content::modelScene(files, 512, settings, table, nullptr, &error) == nullptr);
}

TV_TEST(model_scene_missing_file_fails) {
    MaterialTable table(kFirstImportedMaterial);
    std::string error;
    const std::vector<std::filesystem::path> files = {dataPath("car_sedan.glb"), dataPath("missing.glb")};
    TV_CHECK(tv::content::modelScene(files, 1024, lowSettings(), table, nullptr, &error) == nullptr);
    TV_CHECK(!error.empty());
}

// ---------------------------------------------------------------------------------------------
// Parts against the soup, hand-built glTF, timing and the layout limits
// ---------------------------------------------------------------------------------------------

namespace {

using tv::content::Fill;
using tv::content::TriangleSoup;
using tv::content::VoxelOut;
using tv::voxel::Mat3x4;

// Shell fill at 32 voxels/m: the surface agreement checks (and fast enough for the Debug budget).
ModelSettings shellSettings() {
    ModelSettings s = lowSettings();
    s.voxelize.fill = Fill::Shell;
    return s;
}

// Centres of the solid voxels of a part shape (object space), found brick by brick.
std::vector<tv::vec3> partCentres(const VoxelTree& tree) {
    std::vector<tv::vec3> out;
    ivec3 lo{}, hi{};
    tv::voxel::shapeBounds(tree, lo, hi);
    if (lo == hi) return out;
    auto floor4 = [](int32_t v) { return v & ~3; };
    std::vector<tv::voxel::VoxelAttr> attrs;
    for (int32_t z = floor4(lo.z); z < hi.z; z += 4)
        for (int32_t y = floor4(lo.y); y < hi.y; y += 4)
            for (int32_t x = floor4(lo.x); x < hi.x; x += 4) {
                attrs.clear();
                if (tree.readBrick(ivec3(x, y, z), &attrs) == 0) continue;
                for (int32_t dz = 0; dz < 4; ++dz)
                    for (int32_t dy = 0; dy < 4; ++dy)
                        for (int32_t dx = 0; dx < 4; ++dx) {
                            const ivec3 p(x + dx, y + dy, z + dz);
                            if (tree.isSolid(p))
                                out.push_back(tv::vec3(float(p.x) + 0.5f, float(p.y) + 0.5f, float(p.z) + 0.5f));
                        }
            }
    return out;
}

uint64_t voxelKey(int64_t x, int64_t y, int64_t z) {
    constexpr int64_t kOff = int64_t(1) << 20;
    return (uint64_t(x + kOff) << 42) | (uint64_t(y + kOff) << 21) | uint64_t(z + kOff);
}

// Every part's shape voxels, mapped by objectToWorld(partTransform) at the pose, against the
// soup voxels of the same pose: worst fraction over the parts of voxels with a soup voxel within
// 2 voxels (Chebyshev). Returns false if the model cannot be built.
bool partAgreement(const VoxelModel& model, int32_t anim, double time, const Placement& p, double& worst,
                   uint64_t& voxels) {
    std::string error;
    std::vector<VoxelModel::Part> parts;
    if (!model.buildParts(parts, &error)) return false;
    std::vector<tv::voxel::RigidTransform> tr;
    model.partTransforms(anim, time, p, tr);
    if (tr.size() != parts.size()) return false;
    TriangleSoup soup;
    model.buildSoup(anim, time, p, soup);
    Voxelizer vox(soup, model.settings().voxelize);
    if (vox.empty()) return false;
    std::vector<VoxelOut> surface;
    vox.voxelize(vox.boundsMin(), vox.boundsMax(), surface);
    std::unordered_set<uint64_t> soupVoxels;
    for (const VoxelOut& v : surface) soupVoxels.insert(voxelKey(v.p.x, v.p.y, v.p.z));

    worst = 1.0;
    voxels = 0;
    for (size_t k = 0; k < parts.size(); ++k) {
        const Mat3x4 m = tv::voxel::objectToWorld(tr[k]);
        size_t total = 0, near = 0;
        for (const tv::vec3 c : partCentres(*parts[k].shape)) {
            const tv::vec3 w = tv::voxel::transformPoint(m, c);
            const int64_t wx = static_cast<int64_t>(std::floor(w.x));
            const int64_t wy = static_cast<int64_t>(std::floor(w.y));
            const int64_t wz = static_cast<int64_t>(std::floor(w.z));
            bool hit = false;
            for (int64_t dz = -2; dz <= 2 && !hit; ++dz)
                for (int64_t dy = -2; dy <= 2 && !hit; ++dy)
                    for (int64_t dx = -2; dx <= 2 && !hit; ++dx)
                        hit = soupVoxels.count(voxelKey(wx + dx, wy + dy, wz + dz)) != 0;
            ++total;
            if (hit) ++near;
        }
        voxels += total;
        if (total > 0) worst = std::min(worst, double(near) / double(total));
    }
    return true;
}

// Writes a .gltf with a data: uri: one mesh (positions, triangle indices), one node (JSON
// `nodeJson`), optional one material (JSON). Returns the path (in the temp directory).
std::filesystem::path writeGltf(const std::string& name, const std::vector<float>& positions,
                                const std::vector<uint32_t>& indices, const std::string& nodeJson,
                                const std::string& materialJson = "") {
    std::vector<uint8_t> bin;
    for (float f : positions) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        for (int i = 0; i < 4; ++i) bin.push_back(static_cast<uint8_t>(u >> (8 * i)));
    }
    const size_t posBytes = bin.size();
    for (uint32_t v : indices)
        for (int i = 0; i < 4; ++i) bin.push_back(static_cast<uint8_t>(v >> (8 * i)));
    const size_t idxBytes = bin.size() - posBytes;

    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string b64;
    for (size_t i = 0; i < bin.size(); i += 3) {
        const uint32_t n = (uint32_t(bin[i]) << 16) | (i + 1 < bin.size() ? uint32_t(bin[i + 1]) << 8 : 0u) |
                           (i + 2 < bin.size() ? uint32_t(bin[i + 2]) : 0u);
        b64 += kB64[(n >> 18) & 63];
        b64 += kB64[(n >> 12) & 63];
        b64 += i + 1 < bin.size() ? kB64[(n >> 6) & 63] : '=';
        b64 += i + 2 < bin.size() ? kB64[n & 63] : '=';
    }

    std::string json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],";
    json += "\"nodes\":[" + nodeJson + "],";
    if (!materialJson.empty()) json += "\"materials\":[" + materialJson + "],";
    json += "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0},\"indices\":1";
    if (!materialJson.empty()) json += ",\"material\":0";
    json += "}]}],";
    json += "\"accessors\":[{\"bufferView\":0,\"componentType\":5126,\"count\":" + std::to_string(positions.size() / 3) +
            ",\"type\":\"VEC3\"},{\"bufferView\":1,\"componentType\":5125,\"count\":" +
            std::to_string(indices.size()) + ",\"type\":\"SCALAR\"}],";
    json += "\"bufferViews\":[{\"buffer\":0,\"byteOffset\":0,\"byteLength\":" + std::to_string(posBytes) +
            "},{\"buffer\":0,\"byteOffset\":" + std::to_string(posBytes) + ",\"byteLength\":" +
            std::to_string(idxBytes) + "}],";
    json += "\"buffers\":[{\"byteLength\":" + std::to_string(bin.size()) +
            ",\"uri\":\"data:application/octet-stream;base64," + b64 + "\"}]}";

    const std::filesystem::path path = std::filesystem::temp_directory_path() / (name + ".gltf");
    std::ofstream out(path, std::ios::binary);
    out << json;
    return path;
}

// Two boxes with different shapes (an L-like arrangement), so a mirror cannot hide in symmetry.
void asymmetricBoxes(std::vector<float>& pos, std::vector<uint32_t>& idx) {
    auto box = [&](const float lo[3], const float hi[3]) {
        const uint32_t base = static_cast<uint32_t>(pos.size() / 3);
        for (int c = 0; c < 8; ++c) {
            pos.push_back((c & 1) ? hi[0] : lo[0]);
            pos.push_back((c & 2) ? hi[1] : lo[1]);
            pos.push_back((c & 4) ? hi[2] : lo[2]);
        }
        static const uint32_t tris[12][3] = {{0, 2, 1}, {1, 2, 3}, {4, 5, 6}, {5, 7, 6}, {0, 1, 4}, {1, 5, 4},
                                             {2, 6, 3}, {3, 6, 7}, {0, 4, 2}, {2, 4, 6}, {1, 3, 5}, {3, 7, 5}};
        for (const auto& t : tris)
            for (uint32_t k : t) idx.push_back(base + k);
    };
    const float lo1[3] = {0.20f, 0.0f, 0.0f}, hi1[3] = {0.60f, 0.40f, 0.20f};
    const float lo2[3] = {0.60f, 0.0f, 0.0f}, hi2[3] = {0.90f, 0.10f, 0.10f};
    box(lo1, hi1);
    box(lo2, hi2);
}

} // namespace

TV_TEST(model_part_transforms_follow_the_soup_at_a_pose) {
    // The excavator's "work" clip at t = 0.3, placed rotated 30 degrees about y: every part's
    // voxels, mapped by objectToWorld(partTransform), sit within 2 voxels of the soup surface.
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("excavator.glb"), table, shellSettings(), &error));
    const int32_t work = model.animation("work");
    TV_REQUIRE(work >= 0);
    Placement p;
    const double half = 15.0 * 3.14159265358979323846 / 180.0; // 30 degrees about y
    p.rotation[0] = 0.0;
    p.rotation[1] = std::sin(half);
    p.rotation[2] = 0.0;
    p.rotation[3] = std::cos(half);
    p.position[0] = 100.0;
    p.position[1] = 200.0;
    p.position[2] = 300.0;
    double worst = 0.0;
    uint64_t voxels = 0;
    TV_REQUIRE(partAgreement(model, work, 0.3, p, worst, voxels));
    TV_CHECK(voxels > 500);
    TV_CHECK(worst >= 0.95);
}

// M13c object scale: objectScale K voxelizes the parts at vpm / K and their transforms carry scale K, so a
// part keeps its size and pose. At the pose of model_part_transforms_follow_the_soup_at_a_pose, the scale-K
// parts' voxel centres (objectToWorld) lie on the scale-1 soup, and they have about K^2..K^3 times fewer voxels.
TV_TEST(model_object_scale_parts_keep_their_size_and_pose) {
    Placement p;
    const double half = 15.0 * 3.14159265358979323846 / 180.0; // 30 degrees about y
    p.rotation[1] = std::sin(half);
    p.rotation[3] = std::cos(half);
    p.position[0] = 100.0;
    p.position[1] = 200.0;
    p.position[2] = 300.0;

    ModelSettings base = shellSettings();
    MaterialTable table1(kFirstImportedMaterial);
    VoxelModel model1;
    std::string error;
    TV_REQUIRE(model1.load(dataPath("excavator.glb"), table1, base, &error));
    const int32_t work = model1.animation("work");
    TV_REQUIRE(work >= 0);
    double worst1 = 0.0;
    uint64_t voxels1 = 0;
    TV_REQUIRE(partAgreement(model1, work, 0.3, p, worst1, voxels1));
    std::vector<VoxelModel::Part> parts1;
    TV_REQUIRE(model1.buildParts(parts1, &error));
    std::vector<tv::voxel::RigidTransform> tr1;
    model1.partTransforms(work, 0.3, p, tr1);
    for (const auto& t : tr1) TV_CHECK(t.scale == 1.0f);

    for (uint32_t k : {2u, 4u}) {
        ModelSettings s = base;
        s.objectScale = k;
        MaterialTable table(kFirstImportedMaterial);
        VoxelModel model;
        TV_REQUIRE(model.load(dataPath("excavator.glb"), table, s, &error));
        double worst = 0.0;
        uint64_t voxels = 0;
        TV_REQUIRE(partAgreement(model, work, 0.3, p, worst, voxels));
        TV_CHECK(voxels > 100);
        TV_CHECK(worst >= 0.9);

        std::vector<VoxelModel::Part> parts;
        TV_REQUIRE(model.buildParts(parts, &error));
        TV_REQUIRE(parts.size() == parts1.size());
        uint64_t count1 = 0;
        uint64_t countK = 0;
        for (size_t i = 0; i < parts.size(); ++i) {
            count1 += parts1[i].shape->stats().voxelCount;
            countK += parts[i].shape->stats().voxelCount;
        }
        // Surfaces thin by K^2, solids by K^3: a factor of K^2 .. K^3 fewer voxels (roughly).
        TV_CHECK(countK * k * k * 3 / 4 <= count1);
        TV_CHECK(count1 <= countK * k * k * k * 2);

        // Same pose: the transforms are the scale-1 ones with scale K (the position and rotation do not change).
        std::vector<tv::voxel::RigidTransform> tr;
        model.partTransforms(work, 0.3, p, tr);
        TV_REQUIRE(tr.size() == tr1.size());
        for (size_t i = 0; i < tr.size(); ++i) {
            TV_CHECK(tr[i].scale == static_cast<float>(k));
            TV_CHECK(nearly(tr[i].position.x, tr1[i].position.x, 1e-3));
            TV_CHECK(nearly(tr[i].position.y, tr1[i].position.y, 1e-3));
            TV_CHECK(nearly(tr[i].position.z, tr1[i].position.z, 1e-3));
            TV_CHECK(nearly(tr[i].rotation.x, tr1[i].rotation.x, 1e-6));
            TV_CHECK(nearly(tr[i].rotation.w, tr1[i].rotation.w, 1e-6));
        }
    }
}

TV_TEST(model_object_scale_must_be_1_2_4_or_8) {
    for (uint32_t k : {0u, 3u, 5u, 6u, 7u, 16u}) {
        MaterialTable table(kFirstImportedMaterial);
        VoxelModel model;
        std::string error;
        ModelSettings s = lowSettings();
        s.objectScale = k;
        TV_CHECK(!model.load(dataPath("excavator.glb"), table, s, &error));
        TV_CHECK(!error.empty());
    }
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    ModelSettings s = lowSettings();
    s.objectScale = 8;
    TV_REQUIRE(model.load(dataPath("excavator.glb"), table, s, &error));
    std::vector<tv::voxel::RigidTransform> tr;
    model.partTransforms(-1, 0.0, Placement{}, tr);
    TV_REQUIRE(!tr.empty());
    for (const auto& t : tr) TV_CHECK(t.scale == 8.0f);
}

TV_TEST(model_mirrored_node_gives_a_mirrored_part) {
    // A node with scale (-1, 1, 1): its shape is mirrored, its rotation proper. The part's voxels
    // must land on the mirrored soup (the soup applies the same mirror).
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    asymmetricBoxes(pos, idx);
    const std::filesystem::path mirrored = writeGltf(
        "truvoxel_mirror", pos, idx, R"({"mesh":0,"scale":[-1,1,1],"translation":[0.5,0.1,0.2]})");
    const std::filesystem::path plain = writeGltf(
        "truvoxel_plain", pos, idx, R"({"mesh":0,"translation":[0.5,0.1,0.2]})");
    for (const auto& path : {mirrored, plain}) {
        MaterialTable table(kFirstImportedMaterial);
        VoxelModel model;
        std::string error;
        TV_REQUIRE(model.load(path, table, shellSettings(), &error));
        Placement p;
        p.rotation[3] = 1.0;
        p.position[0] = 50.0;
        p.position[1] = 60.0;
        p.position[2] = 70.0;
        double worst = 0.0;
        uint64_t voxels = 0;
        TV_REQUIRE(partAgreement(model, -1, 0.0, p, worst, voxels));
        TV_CHECK(voxels > 50);
        TV_CHECK(worst >= 0.95);
        std::vector<tv::voxel::RigidTransform> tr;
        model.partTransforms(-1, 0.0, p, tr);
        TV_REQUIRE(tr.size() == 1);
        const auto& q = tr[0].rotation;
        TV_CHECK(near(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w, 1.0f, 1e-5f));
    }
    std::filesystem::remove(mirrored);
    std::filesystem::remove(plain);
}

TV_TEST(model_bounds_ignore_degenerate_triangles) {
    // Two valid boxes (x in [0.2, 0.9] m) plus a zero-area triangle at x = 50: the bounds stay at the boxes.
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    asymmetricBoxes(pos, idx);
    const size_t base = pos.size() / 3;
    for (float v : {50.0f, 0.0f, 0.0f, 50.0f, 0.0f, 0.0f, 51.0f, 0.0f, 0.0f}) pos.push_back(v);
    for (uint32_t k = 0; k < 3; ++k) idx.push_back(static_cast<uint32_t>(base + k));
    const std::filesystem::path path = writeGltf("truvoxel_degenerate", pos, idx, R"({"mesh":0})");
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(path, table, shellSettings(), &error));
    double mn[3], mx[3];
    model.boundsMetres(mn, mx);
    TV_CHECK(mx[0] < 1.0);
    TV_CHECK(nearly(mn[0], 0.2, 1e-6));
    std::filesystem::remove(path);
}

TV_TEST(model_gltf_material_values_are_sanitized) {
    // roughness -2 -> 0, metallic 5 -> 1, emissive (1e38, -1, 0.5) -> (1e4, 0, 0.5); the palette's
    // emission is emissionScale (4) times that.
    std::vector<float> pos;
    std::vector<uint32_t> idx;
    asymmetricBoxes(pos, idx);
    const std::filesystem::path path = writeGltf(
        "truvoxel_materials", pos, idx, R"({"mesh":0})",
        R"({"pbrMetallicRoughness":{"baseColorFactor":[1,1,1,1],"metallicFactor":5,"roughnessFactor":-2},)"
        R"("emissiveFactor":[1e38,-1,0.5]})");
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(path, table, shellSettings(), &error));
    TV_REQUIRE(!model.groups().empty());
    TV_REQUIRE(!model.groups()[0].palette.empty());
    for (const auto& entry : model.groups()[0].palette) {
        const tv::GpuMaterial& m = table.entries()[entry.material];
        TV_CHECK(near(m.roughness, 0.0f));
        TV_CHECK(near(m.metallic, 1.0f));
        TV_CHECK(near(m.emission.x, 40000.0f, 1.0f));
        TV_CHECK(near(m.emission.y, 0.0f));
        TV_CHECK(near(m.emission.z, 2.0f, 1e-3f));
        TV_CHECK(std::isfinite(m.emission.x));
    }
    std::filesystem::remove(path);
}

TV_TEST(model_part_transforms_cost_is_per_part) {
    // 1000 calls on the excavator (17 parts) take < 500 ms (a guard against per-triangle work, which
    // costs seconds; the pose evaluation alone is the bulk of a call under sanitizers).
    MaterialTable table(kFirstImportedMaterial);
    VoxelModel model;
    std::string error;
    TV_REQUIRE(model.load(dataPath("excavator.glb"), table, lowSettings(), &error));
    const int32_t work = model.animation("work");
    std::vector<tv::voxel::RigidTransform> out;
    model.partTransforms(work, 0.0, Placement{}, out);
    TV_REQUIRE(out.size() == 17);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 1000; ++i) model.partTransforms(work, 0.001 * i, Placement{}, out);
    const auto ms = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0);
    TV_CHECK(out.size() == 17);
    TV_CHECK(ms.count() < 500000); // microseconds
}

TV_TEST(model_voxel_model_is_not_copyable) {
    static_assert(!std::is_copy_constructible_v<VoxelModel>);
    static_assert(!std::is_copy_assignable_v<VoxelModel>);
    TV_CHECK(true);
}

TV_TEST(model_scene_ground_covers_the_row_and_depth) {
    const std::vector<std::filesystem::path> files = {
        dataPath("car_sedan.glb"),   dataPath("excavator.glb"), dataPath("tree_oak.glb"),
        dataPath("building_shop.glb"), dataPath("street_light.glb"),
    };
    MaterialTable table(kFirstImportedMaterial);
    std::string error;
    ModelSettings settings = lowSettings();
    settings.paletteVoxelsPerMetre = 2.0;
    auto scene = tv::content::modelScene(files, 1024, settings, table, nullptr, &error);
    TV_REQUIRE(scene != nullptr);
    int32_t minX = std::numeric_limits<int32_t>::max(), maxX = std::numeric_limits<int32_t>::min();
    int32_t deepest = 0;
    for (size_t i = 0; i < scene->instanceCount(); ++i) {
        ivec3 bMin, bMax;
        scene->instanceBounds(i, bMin, bMax);
        minX = std::min(minX, bMin.x);
        maxX = std::max(maxX, bMax.x);
        deepest = std::max(deepest, bMax.z - bMin.z);
    }
    // The ground is the widest part of the scene: its x and z extents are the scene's bounds.
    const int32_t gx = scene->boundsMax().x - scene->boundsMin().x;
    const int32_t gz = scene->boundsMax().z - scene->boundsMin().z;
    // The row plus 4 m (128 voxels at 32/m), up to the voxelizer's bounds slack.
    TV_CHECK(gx >= (maxX - minX) + 128 - 8);
    TV_CHECK(gz >= deepest + 128 - 8);
    TV_CHECK(gx >= 1024 && gz >= 1024);
    TV_CHECK(gx % 2 == 0 && gz % 2 == 0);
}

TV_TEST(model_scene_full_world_and_row_outside_the_world_fails) {
    const std::vector<std::filesystem::path> files = {
        dataPath("car_sedan.glb"),   dataPath("excavator.glb"), dataPath("tree_oak.glb"),
        dataPath("building_shop.glb"), dataPath("street_light.glb"),
    };
    MaterialTable table(kFirstImportedMaterial);
    std::string error;
    ModelSettings settings = lowSettings();
    settings.paletteVoxelsPerMetre = 2.0;
    // A 65536 ground: the whole world width, centred.
    auto scene = tv::content::modelScene(files, 65536, settings, table, nullptr, &error);
    TV_REQUIRE(scene != nullptr);
    TV_CHECK_EQ(scene->boundsMin().x, 0);
    TV_CHECK_EQ(scene->boundsMax().x, 65536);
    TV_CHECK_EQ(scene->boundsMin().z, 0);
    TV_CHECK_EQ(scene->boundsMax().z, 65536);

    // At 1e5 voxels/m the row is far larger than the world: fails (before any voxelizing).
    ModelSettings huge = settings;
    huge.voxelsPerMetre = 1.0e5;
    MaterialTable table2(kFirstImportedMaterial);
    std::string error2;
    TV_CHECK(tv::content::modelScene(files, 65536, huge, table2, nullptr, &error2) == nullptr);
    TV_CHECK(!error2.empty());
}

// ---------------------------------------------------------------------------------------------
// M13d: the model source's content queries use the Voxelizer's emptiness test
// ---------------------------------------------------------------------------------------------

namespace {

struct SceneChunks {
    size_t aabb = 0;  // chunks the bounds-only rule (ground box or an instance's box) would visit
    size_t may = 0;   // chunks with mayHaveContent
    size_t ranged = 0; // chunks inside their column's contentRange and with mayHaveContent
};

// The ground box of modelScene: y [29996, 30000), x/z the scene's bounds.
bool bboxMeets(ivec3 lo, ivec3 hi, ivec3 cMin) {
    const ivec3 cMax = cMin + ivec3(256);
    return cMin.x < hi.x && cMax.x > lo.x && cMin.y < hi.y && cMax.y > lo.y && cMin.z < hi.z && cMax.z > lo.z;
}

SceneChunks countChunks(const ModelSceneSource& scene) {
    SceneChunks r;
    const ivec3 bmin = scene.boundsMin(), bmax = scene.boundsMax();
    for (int32_t z = (bmin.z / 256) * 256; z < bmax.z; z += 256)
        for (int32_t x = (bmin.x / 256) * 256; x < bmax.x; x += 256) {
            int32_t yMin = 0, yMax = 0;
            const bool haveRange = scene.contentRange(x, z, yMin, yMax);
            for (int32_t y = (bmin.y / 256) * 256; y < bmax.y; y += 256) {
                const ivec3 c(x, y, z);
                bool aabb = bboxMeets(ivec3(bmin.x, 29996, bmin.z), ivec3(bmax.x, 30000, bmax.z), c);
                for (size_t i = 0; i < scene.instanceCount(); ++i) {
                    ivec3 a, b;
                    scene.instanceBounds(i, a, b);
                    aabb = aabb || bboxMeets(a, b, c);
                }
                const bool may = scene.mayHaveContent(c);
                r.aabb += aabb ? 1 : 0;
                r.may += may ? 1 : 0;
                if (may && haveRange && y < yMax && y + 256 > yMin) ++r.ranged;
            }
        }
    return r;
}

std::shared_ptr<ModelSceneSource> twoModelScene(double vpm) {
    static MaterialTable table(kFirstImportedMaterial);
    ModelSettings settings = lowSettings();
    settings.voxelsPerMetre = vpm;
    settings.paletteVoxelsPerMetre = 4.0;
    std::string error;
    return tv::content::modelScene({dataPath("tree_oak.glb"), dataPath("street_light.glb")}, 2048, settings,
                                   table, nullptr, &error);
}

} // namespace

TV_TEST(model_scene_content_queries_cover_every_generated_chunk) {
    auto scene = twoModelScene(32.0);
    TV_REQUIRE(scene != nullptr);
    const ivec3 bmin = scene->boundsMin(), bmax = scene->boundsMax();
    size_t withContent = 0, bad = 0;
    for (int32_t z = (bmin.z / 256) * 256; z < bmax.z; z += 256)
        for (int32_t x = (bmin.x / 256) * 256; x < bmax.x; x += 256) {
            int32_t yMin = 0, yMax = 0;
            const bool haveRange = scene->contentRange(x, z, yMin, yMax);
            for (int32_t y = (bmin.y / 256) * 256; y < bmax.y; y += 256) {
                const ivec3 c(x, y, z);
                VoxelTree chunk(tv::voxel::kChunkLevel);
                scene->generate(c, ivec3(0), ivec3(256), chunk);
                if (chunk.stats().voxelCount == 0) continue;
                ++withContent;
                if (!scene->mayHaveContent(c)) ++bad;
                // Every solid voxel's y lies in the column's range.
                std::vector<VoxelAttr> attrs;
                for (int32_t bz = 0; bz < 256; bz += 4)
                    for (int32_t by = 0; by < 256; by += 4)
                        for (int32_t bx = 0; bx < 256; bx += 4) {
                            attrs.clear();
                            if (chunk.readBrick(ivec3(bx, by, bz), &attrs) == 0) continue;
                            if (!haveRange || y + by + 3 < yMin || y + by >= yMax) ++bad;
                        }
            }
        }
    TV_CHECK(withContent > 4);
    TV_CHECK_EQ(bad, size_t(0));
}

TV_TEST(model_scene_content_queries_visit_fewer_chunks_than_the_boxes) {
    // At 128 voxels/m the oak's crown holds chunks inside its box that the surface never reaches.
    auto scene = twoModelScene(128.0);
    TV_REQUIRE(scene != nullptr);
    const SceneChunks r = countChunks(*scene);
    TV_CHECK(r.may <= r.aabb);
    TV_CHECK(r.ranged == r.may); // contentRange never hides a chunk mayHaveContent reports
    TV_CHECK(r.may < r.aabb);
    // Results are unchanged: a chunk that mayHaveContent says is empty generates nothing.
    const ivec3 bmin = scene->boundsMin(), bmax = scene->boundsMax();
    size_t checkedEmpty = 0, bad = 0;
    for (int32_t z = (bmin.z / 256) * 256; z < bmax.z && checkedEmpty < 6; z += 256)
        for (int32_t x = (bmin.x / 256) * 256; x < bmax.x && checkedEmpty < 6; x += 256)
            for (int32_t y = (bmin.y / 256) * 256; y < bmax.y && checkedEmpty < 6; y += 256) {
                const ivec3 c(x, y, z);
                if (scene->mayHaveContent(c)) continue;
                bool inBox = false;
                for (size_t i = 0; i < scene->instanceCount(); ++i) {
                    ivec3 a, b;
                    scene->instanceBounds(i, a, b);
                    inBox = inBox || bboxMeets(a, b, c);
                }
                if (!inBox) continue;
                VoxelTree chunk(tv::voxel::kChunkLevel);
                scene->generate(c, ivec3(0), ivec3(256), chunk);
                if (chunk.stats().voxelCount != 0) ++bad;
                ++checkedEmpty;
            }
    TV_CHECK(checkedEmpty > 0);
    TV_CHECK_EQ(bad, size_t(0));
}

// ---------------------------------------------------------------------------------------------
// Coarse generation (M13e, generateCoarse)
// ---------------------------------------------------------------------------------------------

namespace {

// Solid voxels of a chunk-local full tree per coarse cell of side 4^f (f >= 1: a brick of 4
// lies inside one cell), indexed (z * n + y) * n + x with n = 256 / 4^f.
std::vector<int32_t> fullCounts(const VoxelTree& full, uint32_t f) {
    const int32_t side = tv::voxel::levelSize(f);
    const int32_t n = 256 / side;
    std::vector<int32_t> counts(static_cast<size_t>(n) * n * n, 0);
    std::vector<VoxelAttr> attrs;
    for (int32_t z = 0; z < 256; z += 4)
        for (int32_t y = 0; y < 256; y += 4)
            for (int32_t x = 0; x < 256; x += 4) {
                attrs.clear();
                const uint64_t mask = full.readBrick(ivec3(x, y, z), &attrs);
                if (mask == 0) continue;
                const size_t idx = (static_cast<size_t>(z / side) * n + static_cast<size_t>(y / side)) * n +
                                   static_cast<size_t>(x / side);
                counts[idx] += std::popcount(mask);
            }
    return counts;
}

// The LOD collapse of the full chunk (lod.hpp): a coarse cell (side 4^f) is solid iff, halving 2f
// times, at least 4 of the 8 sub-cells of each level are (a voxel is solid as itself). Returned
// as (z * n + y) * n + x, n = 256 / 4^f.
std::vector<uint8_t> collapsedCells(const VoxelTree& full, uint32_t f) {
    int32_t n = 256;
    std::vector<uint8_t> cur(static_cast<size_t>(n) * n * n, 0);
    std::vector<VoxelAttr> attrs;
    for (int32_t z = 0; z < 256; z += 4)
        for (int32_t y = 0; y < 256; y += 4)
            for (int32_t x = 0; x < 256; x += 4) {
                attrs.clear();
                const uint64_t mask = full.readBrick(ivec3(x, y, z), &attrs);
                for (int i = 0; i < 64; ++i)
                    if (mask >> i & 1)
                        cur[(static_cast<size_t>(z + (i >> 4)) * n + static_cast<size_t>(y + ((i >> 2) & 3))) * n +
                            static_cast<size_t>(x + (i & 3))] = 1;
            }
    for (uint32_t h = 0; h < 2 * f; ++h) {
        const int32_t m = n / 2;
        std::vector<uint8_t> next(static_cast<size_t>(m) * m * m, 0);
        for (int32_t z = 0; z < m; ++z)
            for (int32_t y = 0; y < m; ++y)
                for (int32_t x = 0; x < m; ++x) {
                    int c = 0;
                    for (int k = 0; k < 8; ++k)
                        c += cur[(static_cast<size_t>(2 * z + (k >> 2)) * n + static_cast<size_t>(2 * y + ((k >> 1) & 1))) *
                                     n + static_cast<size_t>(2 * x + (k & 1))];
                    next[(static_cast<size_t>(z) * m + y) * m + x] = c >= 4 ? 1 : 0;
                }
        cur = std::move(next);
        n = m;
    }
    return cur;
}

// Every chunk-local cell of a coarse tree as its material (0 = empty), in index order.
std::vector<VoxelAttr> coarseCells(const VoxelTree& coarse, int32_t n) {
    std::vector<VoxelAttr> out;
    out.reserve(static_cast<size_t>(n) * n * n);
    for (int32_t z = 0; z < n; ++z)
        for (int32_t y = 0; y < n; ++y)
            for (int32_t x = 0; x < n; ++x) {
                const auto a = coarse.get(ivec3(x, y, z));
                out.push_back(a ? *a : VoxelAttr{});
            }
    return out;
}

// Chunks of the scene (chunk grid, z then y then x) whose generation holds voxels, first `want`.
std::vector<ivec3> contentChunks(const ModelSceneSource& scene, size_t want) {
    std::vector<ivec3> out;
    const ivec3 bmin = scene.boundsMin(), bmax = scene.boundsMax();
    for (int32_t z = (bmin.z / 256) * 256; z < bmax.z; z += 256)
        for (int32_t y = (bmin.y / 256) * 256; y < bmax.y; y += 256)
            for (int32_t x = (bmin.x / 256) * 256; x < bmax.x; x += 256) {
                const ivec3 c(x, y, z);
                bool inBox = false;
                for (size_t i = 0; i < scene.instanceCount(); ++i) {
                    ivec3 a, b;
                    scene.instanceBounds(i, a, b);
                    inBox = inBox || bboxMeets(a, b, c);
                }
                if (!inBox) continue;
                // Model voxels (not only the ground's slab) in the chunk.
                VoxelTree t(tv::voxel::kChunkLevel);
                scene.generate(c, ivec3(0), ivec3(256), t);
                bool imported = false;
                std::vector<VoxelAttr> attrs;
                for (int32_t bz = 0; bz < 256 && !imported; bz += 4)
                    for (int32_t by = 0; by < 256 && !imported; by += 4)
                        for (int32_t bx = 0; bx < 256 && !imported; bx += 4) {
                            attrs.clear();
                            t.readBrick(ivec3(bx, by, bz), &attrs);
                            for (const VoxelAttr& a : attrs) imported = imported || a.material >= kFirstImportedMaterial;
                        }
                if (!imported) continue;
                out.push_back(c);
                if (out.size() >= want) return out;
            }
    return out;
}

// A source without coarse generation (the default): the scene must not claim it.
class NoCoarseGround : public tv::voxel::ChunkSource {
public:
    ivec3 boundsMin() const override { return ivec3(0, 0, 0); }
    ivec3 boundsMax() const override { return ivec3(256, 256, 256); }
    bool mayHaveContent(ivec3) const override { return false; }
    void generate(ivec3, ivec3, ivec3, VoxelTree&) const override {}
};

} // namespace

TV_TEST(model_coarse_levels_follow_the_keep_level) {
    const FlatGroundSource ground(ivec3(0, 0, 0), ivec3(512, 8, 512), tv::world::kStone);
    TV_CHECK_EQ(ground.coarseLevels(2), 1u);
    TV_CHECK_EQ(ground.coarseLevels(3), 2u);
    TV_CHECK_EQ(ground.coarseLevels(4), 3u);
    TV_CHECK_EQ(ground.coarseLevels(1), 0u);

    auto groundPtr = std::make_shared<FlatGroundSource>(ivec3(0, 0, 0), ivec3(512, 8, 512), tv::world::kStone);
    ModelSceneSource withGround(groundPtr, {});
    TV_CHECK_EQ(withGround.coarseLevels(2), 1u);
    TV_CHECK_EQ(withGround.coarseLevels(4), 3u);
    // A ground without coarse generation makes the scene without it too (0 = not supported).
    ModelSceneSource noCoarse(std::make_shared<NoCoarseGround>(), {});
    TV_CHECK_EQ(noCoarse.coarseLevels(4), 0u);
    ModelSceneSource noGround(nullptr, {});
    TV_CHECK_EQ(noGround.coarseLevels(3), 2u);
}

TV_TEST(model_coarse_flat_ground_is_the_lod_collapse) {
    // An odd box (edges inside cells, a thin top, negative y) against the LOD collapse (recursive
    // majority) of the full generation, for f = 1, 2, 3 and a sub-box of the chunk. The box is 47
    // thick, so for f = 3 the 64-voxel cells it fills only partly are decided by the collapse
    // (a plain "half the cube" rule would drop most of them).
    const ivec3 gMin(3, -10, 5), gMax(700, 37, 301);
    auto ground = std::make_shared<FlatGroundSource>(gMin, gMax, static_cast<uint16_t>(tv::world::kStone));
    ModelSceneSource scene(ground, {});
    const ivec3 chunks[] = {ivec3(0, -256, 0), ivec3(0, 0, 0), ivec3(256, 0, 0), ivec3(256, -256, 256),
                            ivec3(512, 0, 256)};
    size_t solidCells = 0;
    for (uint32_t f : {1u, 2u, 3u}) {
        const int32_t n = 256 / tv::voxel::levelSize(f);
        for (const ivec3& c : chunks) {
            VoxelTree full(tv::voxel::kChunkLevel);
            ground->generate(c, ivec3(0), ivec3(256), full);
            const std::vector<uint8_t> collapsed = collapsedCells(full, f);
            VoxelTree coarse(tv::voxel::kChunkLevel - f);
            ground->generateCoarse(c, f, ivec3(0), ivec3(n), coarse);
            VoxelTree viaScene(tv::voxel::kChunkLevel - f);
            scene.generateCoarse(c, f, ivec3(0), ivec3(n), viaScene);
            size_t bad = 0;
            for (int32_t z = 0; z < n; ++z)
                for (int32_t y = 0; y < n; ++y)
                    for (int32_t x = 0; x < n; ++x) {
                        const bool want = collapsed[(static_cast<size_t>(z) * n + y) * n + x] != 0;
                        const auto got = coarse.get(ivec3(x, y, z));
                        const auto gotScene = viaScene.get(ivec3(x, y, z));
                        if (want) ++solidCells;
                        if (got.has_value() != want || gotScene.has_value() != want) ++bad;
                        if (got && got->material != static_cast<uint16_t>(tv::world::kStone)) ++bad;
                    }
            TV_CHECK_EQ(bad, size_t(0));

            // A sub-box writes exactly the whole box's cells inside it and nothing else.
            VoxelTree sub(tv::voxel::kChunkLevel - f);
            const ivec3 lo(n / 4, 0, n / 3), hi(n - 1, n / 2, n);
            ground->generateCoarse(c, f, lo, hi, sub);
            size_t subBad = 0;
            for (int32_t z = 0; z < n; ++z)
                for (int32_t y = 0; y < n; ++y)
                    for (int32_t x = 0; x < n; ++x) {
                        const bool inside = x >= lo.x && x < hi.x && y >= lo.y && y < hi.y && z >= lo.z && z < hi.z;
                        const auto got = sub.get(ivec3(x, y, z));
                        const auto whole = coarse.get(ivec3(x, y, z));
                        if (inside ? got != whole : got.has_value()) ++subBad;
                    }
            TV_CHECK_EQ(subBad, size_t(0));
        }
    }
    TV_CHECK(solidCells > 0);
}

TV_TEST(model_coarse_scene_agrees_with_full_generation) {
    // Two models at 64 voxels/m. Per coarse cell (chunk-local, inside the chunk): the LOD collapse
    // (recursive majority) of its cube from generate(); the coarse occupancy from generateCoarse()
    // (the ground is exact, the models are voxelized at 1/4^f density).
    //  - Near-surface cells of the mixed kind (the 3x3x3 collapse neighbourhood has solid and
    //    empty cells): f = 1 must agree on >= 85%. At f = 2 this set is empty here: a 3-voxel
    //    shell never reaches half of a 16^3 cube.
    //  - Surface-adjacent cells (a full solid voxel in the 3x3x3 neighbourhood): agreement >= 85%
    //    for both levels. At f = 2 those agreements are mostly empty-empty; the coarse model
    //    solids there are where the collapse is empty (the voxelizer's surface is kept thicker
    //    than the collapse, as docs/PLAN.md §6.5 describes).
    //  - No spurious content: every coarse solid cell (inside the chunk) has a full solid voxel
    //    in its 3x3x3 neighbourhood.
    auto scene = twoModelScene(64.0);
    TV_REQUIRE(scene != nullptr);
    TV_CHECK_EQ(scene->coarseLevels(2), 1u);
    TV_CHECK_EQ(scene->coarseLevels(3), 2u);
    TV_CHECK_EQ(scene->coarseLevels(4), 3u);
    const std::vector<ivec3> chunks = contentChunks(*scene, 4);
    TV_REQUIRE(!chunks.empty());
    for (uint32_t f : {1u, 2u}) {
        const int32_t n = 256 / tv::voxel::levelSize(f);
        size_t mixedCells = 0, mixedAgree = 0, nearCells = 0, nearAgree = 0, spurious = 0, solidCells = 0;
        for (const ivec3& c : chunks) {
            VoxelTree full(tv::voxel::kChunkLevel);
            scene->generate(c, ivec3(0), ivec3(256), full);
            const std::vector<int32_t> counts = fullCounts(full, f);
            const std::vector<uint8_t> collapsed = collapsedCells(full, f);
            VoxelTree coarse(tv::voxel::kChunkLevel - f);
            scene->generateCoarse(c, f, ivec3(0), ivec3(n), coarse);
            for (int32_t z = 0; z < n; ++z)
                for (int32_t y = 0; y < n; ++y)
                    for (int32_t x = 0; x < n; ++x) {
                        const bool occupied = coarse.isSolid(ivec3(x, y, z));
                        const bool want = collapsed[(static_cast<size_t>(z) * n + y) * n + x] != 0;
                        bool inside = true, anyMajSolid = false, anyMajEmpty = false, anyFull = false;
                        for (int32_t dz = -1; dz <= 1; ++dz)
                            for (int32_t dy = -1; dy <= 1; ++dy)
                                for (int32_t dx = -1; dx <= 1; ++dx) {
                                    const int32_t X = x + dx, Y = y + dy, Z = z + dz;
                                    if (X < 0 || Y < 0 || Z < 0 || X >= n || Y >= n || Z >= n) {
                                        inside = false;
                                        continue;
                                    }
                                    const bool m = collapsed[(static_cast<size_t>(Z) * n + Y) * n + X] != 0;
                                    anyMajSolid = anyMajSolid || m;
                                    anyMajEmpty = anyMajEmpty || !m;
                                    anyFull = anyFull || counts[(static_cast<size_t>(Z) * n + Y) * n + X] > 0;
                                }
                        if (occupied) ++solidCells;
                        if (!inside) continue;
                        if (anyMajSolid && anyMajEmpty) {
                            ++mixedCells;
                            if (occupied == want) ++mixedAgree;
                        }
                        if (anyFull) {
                            ++nearCells;
                            if (occupied == want) ++nearAgree;
                        }
                        if (occupied && !anyFull) ++spurious;
                    }
        }
        TV_CHECK(solidCells > 0);
        TV_CHECK_EQ(spurious, size_t(0));
        TV_REQUIRE(nearCells > 0);
        TV_CHECK(nearAgree * 100 >= nearCells * 85);
        if (f == 1) {
            TV_REQUIRE(mixedCells > 0);
            TV_CHECK(mixedAgree * 100 >= mixedCells * 85);
        }
    }
}

TV_TEST(model_coarse_thread_safe_and_builds_once) {
    // Serial reference on one scene, then four threads on a fresh scene, each walking every
    // chunk (in its own rotation) so the first use of each model's coarse voxelizer is raced.
    const std::vector<ivec3> chunkList = contentChunks(*twoModelScene(64.0), 6);
    TV_REQUIRE(!chunkList.empty());
    const uint32_t levels[] = {1u, 2u};

    auto serialScene = twoModelScene(64.0);
    TV_REQUIRE(serialScene != nullptr);
    std::vector<std::vector<VoxelAttr>> serial; // (level, chunk) order
    for (uint32_t f : levels) {
        const int32_t n = 256 / tv::voxel::levelSize(f);
        for (const ivec3& c : chunkList) {
            VoxelTree coarse(tv::voxel::kChunkLevel - f);
            serialScene->generateCoarse(c, f, ivec3(0), ivec3(n), coarse);
            serial.push_back(coarseCells(coarse, n));
        }
    }
    const size_t serialBuilds = serialScene->coarseBuilds();
    TV_CHECK(serialBuilds > 0);
    TV_CHECK(serialBuilds <= 2 * serialScene->instanceCount());

    auto scene = twoModelScene(64.0);
    TV_REQUIRE(scene != nullptr);
    const size_t total = serial.size();
    constexpr size_t kThreads = 4;
    std::vector<std::vector<std::vector<VoxelAttr>>> got(kThreads, std::vector<std::vector<VoxelAttr>>(total));
    std::vector<std::thread> threads;
    for (size_t t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t] {
            const size_t per = chunkList.size();
            for (size_t li = 0; li < 2; ++li) {
                const uint32_t f = levels[li];
                const int32_t n = 256 / tv::voxel::levelSize(f);
                for (size_t k = 0; k < per; ++k) {
                    const size_t i = (k + t * 3) % per; // a different starting chunk per thread
                    const ivec3& c = chunkList[i];
                    VoxelTree coarse(tv::voxel::kChunkLevel - f);
                    scene->generateCoarse(c, f, ivec3(0), ivec3(n), coarse);
                    got[t][li * per + i] = coarseCells(coarse, n);
                }
            }
        });
    }
    for (std::thread& th : threads) th.join();

    for (size_t t = 0; t < kThreads; ++t) {
        bool same = true;
        for (size_t i = 0; i < total; ++i) same = same && got[t][i] == serial[i];
        TV_CHECK(same);
    }
    // The build of each model's coarse voxelizer happened exactly once per (model, level).
    TV_CHECK_EQ(scene->coarseBuilds(), serialBuilds);
    // Later calls build nothing.
    VoxelTree again(tv::voxel::kChunkLevel - 1);
    scene->generateCoarse(chunkList[0], 1, ivec3(0), ivec3(64), again);
    TV_CHECK_EQ(scene->coarseBuilds(), serialBuilds);
}
