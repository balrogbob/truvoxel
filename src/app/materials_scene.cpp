#include "app/materials_scene.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "content/materials.hpp"
#include "voxel/format.hpp"
#include "world/generators.hpp"

namespace tv {
namespace {

constexpr int32_t kCentre = 32768;
constexpr int32_t kGroundBase = 30000;
constexpr int32_t kGroundTop = 30004; // brick aligned: the objects' bricks never hold ground voxels

GpuMaterial makeMaterial(vec3 albedo, float roughness, float metallic, float transmission) {
    GpuMaterial m{};
    m.albedo = albedo;
    m.roughness = roughness;
    m.emission = vec3(0.0f);
    m.metallic = metallic;
    m.transmission = transmission;
    m.ior = 1.5f;
    return m;
}

// A sphere of kind `material` with stored smooth normals (voxel p is inside iff |p + 0.5 - c| <= r, as
// VoxelTree::fillSphere). The box of the sphere starts at a brick boundary in y (the ground top) and
// holds nothing else.
void fillSmoothSphere(voxel::VoxelTree& tree, vec3 centre, float radius, uint16_t material) {
    const ivec3 lo(static_cast<int32_t>(std::floor(centre.x - radius)) - 1, kGroundTop,
                   static_cast<int32_t>(std::floor(centre.z - radius)) - 1);
    const ivec3 hi(static_cast<int32_t>(std::ceil(centre.x + radius)) + 1,
                   static_cast<int32_t>(std::ceil(centre.y + radius)) + 1,
                   static_cast<int32_t>(std::ceil(centre.z + radius)) + 1);
    tree.buildRegion(lo, hi, [&](ivec3 origin, uint64_t& mask, voxel::VoxelAttr* attrs) {
        mask = 0;
        uint32_t n = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            const ivec3 p = origin + voxel::childCoord(i);
            if (p.x < lo.x || p.y < lo.y || p.z < lo.z || p.x >= hi.x || p.y >= hi.y || p.z >= hi.z) continue;
            const double dx = static_cast<double>(p.x) + 0.5 - static_cast<double>(centre.x);
            const double dy = static_cast<double>(p.y) + 0.5 - static_cast<double>(centre.y);
            const double dz = static_cast<double>(p.z) + 0.5 - static_cast<double>(centre.z);
            const double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > static_cast<double>(radius) * static_cast<double>(radius)) continue;
            const double inv = 1.0 / std::sqrt(std::max(d2, 1e-12));
            mask |= uint64_t(1) << i;
            attrs[n].material = material;
            attrs[n].normal = voxel::encodeNormal(vec3(static_cast<float>(dx * inv), static_cast<float>(dy * inv),
                                                       static_cast<float>(dz * inv)));
            ++n;
        }
    });
}

Camera lookAt(vec3 position, vec3 target) {
    const vec3 d = target - position;
    Camera camera;
    camera.position = position;
    camera.yaw = std::atan2(d.x, d.z);
    camera.pitch = std::atan2(d.y, std::sqrt(d.x * d.x + d.z * d.z));
    return camera;
}

struct Dims {
    int32_t size, unit, diameter, radius;
};
Dims dimsOf(uint32_t size) {
    Dims d;
    d.size = static_cast<int32_t>(size);
    d.unit = d.size / 8;
    d.diameter = (d.unit * 3 / 4) & ~1; // even
    d.radius = d.diameter / 2;
    return d;
}

} // namespace

MaterialsLayout internMaterialsScene(content::MaterialTable& table, uint32_t size, bool furnace) {
    const Dims d = dimsOf(size);
    const vec3 white(1.0f);
    const auto tint = [&](vec3 colour) { return furnace ? white : colour; };
    content::MaterialInfo glassInfo;
    glassInfo.transmission = 1.0f;
    glassInfo.ior = 1.5f;
    const uint16_t gold0 = table.intern(makeMaterial(tint(vec3(1.0f, 0.77f, 0.34f)), 0.05f, 1.0f, 0.0f));
    const uint16_t gold5 = table.intern(makeMaterial(tint(vec3(1.0f, 0.77f, 0.34f)), 0.5f, 1.0f, 0.0f));
    const uint16_t gold10 = table.intern(makeMaterial(tint(vec3(1.0f, 0.77f, 0.34f)), 1.0f, 1.0f, 0.0f));
    const uint16_t glossy = table.intern(makeMaterial(tint(vec3(0.85f, 0.12f, 0.08f)), 0.3f, 0.0f, 0.0f));
    const uint16_t smooth = table.intern(makeMaterial(tint(vec3(0.1f, 0.3f, 0.85f)), 0.05f, 0.0f, 0.0f));
    GpuMaterial clear = makeMaterial(furnace ? white : vec3(0.95f), 0.0f, 0.0f, 1.0f);
    GpuMaterial pane = makeMaterial(tint(vec3(0.25f, 0.8f, 0.35f)), 0.0f, 0.0f, 1.0f);
    const uint16_t glass = table.intern(clear, glassInfo);
    const uint16_t tinted = table.intern(pane, glassInfo);

    MaterialsLayout layout;
    const uint16_t ids[kMaterialsObjectCount] = {gold0, gold5, gold10, glossy, smooth, glass, tinted, glass};
    const float y0 = static_cast<float>(kGroundTop);
    for (uint32_t i = 0; i < kMaterialsObjectCount; ++i) {
        MaterialsObject& o = layout.objects[i];
        o.centre = vec3(static_cast<float>(kCentre + d.size / 2 - d.unit * static_cast<int32_t>(i) - d.unit / 2),
                        y0 + static_cast<float>(d.radius), static_cast<float>(kCentre));
        o.radius = static_cast<float>(d.radius);
        o.material = ids[i];
    }
    const float s = static_cast<float>(size);
    layout.camera = lookAt(vec3(static_cast<float>(kCentre), y0 + 0.22f * s,
                                             static_cast<float>(kCentre) - 0.62f * s),
                                        vec3(static_cast<float>(kCentre), y0 + 0.05f * s,
                                             static_cast<float>(kCentre)));
    return layout;
}

world::SceneInfo buildMaterialsScene(voxel::VoxelTree& tree, const MaterialsLayout& layout, uint32_t size,
                                     bool furnace) {
    const auto start = std::chrono::steady_clock::now();
    tree.clear();
    const Dims d = dimsOf(size);
    if (!furnace) {
        const int32_t tile = d.size / 16;
        const int32_t x0 = kCentre - d.size, x1 = kCentre + d.size;
        const int32_t z0 = kCentre - 3 * d.size / 4, z1 = kCentre + d.size;
        tree.fillBox(ivec3(x0, kGroundBase, z0), ivec3(x1, kGroundTop, z1), {world::kWhite, 0});
        for (int32_t tz = 0; z0 + tz * tile < z1; ++tz)
            for (int32_t tx = 0; x0 + tx * tile < x1; ++tx)
                if (((tx + tz) & 1) != 0)
                    tree.fillBox(ivec3(x0 + tx * tile, kGroundBase, z0 + tz * tile),
                                 ivec3(x0 + (tx + 1) * tile, kGroundTop, z0 + (tz + 1) * tile),
                                 {world::kStone, 0});
    }
    for (uint32_t i = 0; i < kMaterialsObjectCount; ++i) {
        const MaterialsObject& o = layout.objects[i];
        const ivec3 c(static_cast<int32_t>(o.centre.x), static_cast<int32_t>(o.centre.y),
                      static_cast<int32_t>(o.centre.z));
        const int32_t r = d.radius;
        if (i < 5) {
            fillSmoothSphere(tree, o.centre, o.radius, o.material);
        } else if (i == 6) { // the pane: D x D x 3
            tree.fillBox(ivec3(c.x - r, kGroundTop, c.z - 1), ivec3(c.x + r, kGroundTop + d.diameter, c.z + 2),
                         {o.material, 0});
        } else { // a block (5, 7)
            tree.fillBox(ivec3(c.x - r, kGroundTop, c.z - r),
                         ivec3(c.x + r, kGroundTop + d.diameter, c.z + r), {o.material, 0});
            if (i == 7 && !furnace) {
                const int32_t lamp = std::max(d.diameter / 4, 4);
                const int32_t zl = c.z + r + d.diameter / 4;
                tree.fillBox(ivec3(c.x - lamp / 2, c.y - lamp / 2, zl),
                             ivec3(c.x - lamp / 2 + lamp, c.y - lamp / 2 + lamp, zl + lamp),
                             {world::kLamp, 0});
            }
        }
    }
    tree.compact();
    world::SceneInfo info;
    char text[160];
    std::snprintf(text, sizeof text, "materials%s: 8 objects of %d voxels on %d (%.2f m)",
                  furnace ? " (furnace)" : "", d.diameter, d.size,
                  static_cast<double>(d.size) * 0.0025);
    info.description = text;
    info.defaultCamera = layout.camera;
    info.buildSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return info;
}

} // namespace tv
