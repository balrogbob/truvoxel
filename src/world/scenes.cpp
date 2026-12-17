// Named demo/benchmark scenes. All scenes are built in a rootLevel 8 tree, centred on the
// tree's x/z centre (32768) so the default camera looks at them from the -z side.
#include "world/scenes.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "core/log.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace tv::world {

namespace {

constexpr int32_t kCentre = 32768;           // half of the rootLevel 8 extent (65536)
constexpr int32_t kTerrainBaseY = 30000;     // bottom of the terrain region
constexpr float kVoxelMeters = 0.0025f;
constexpr uint32_t kSphereCount = 64;
constexpr float kTerrainCameraPitch = -1.04719755f; // -60 degrees

// Camera looking at `target` from `position`: yaw/pitch are taken from the vector between them
// (forward = (cos p sin y, sin p, cos p cos y), see render/camera.hpp).
Camera lookAt(vec3 position, vec3 target) {
    const vec3 d = target - position;
    Camera camera;
    camera.position = position;
    camera.yaw = std::atan2(d.x, d.z);
    camera.pitch = std::atan2(d.y, std::sqrt(d.x * d.x + d.z * d.z));
    return camera;
}

// Terrain default view (see scenes.hpp): centre x, 0.44 * size above the base of the terrain
// region, 0.117 * size in front of its -z face, yaw 0, pitch -60 degrees.
Camera terrainCamera(ivec3 minCorner, uint32_t size) {
    const float s = static_cast<float>(size);
    Camera camera;
    camera.position = vec3(static_cast<float>(kCentre), static_cast<float>(minCorner.y) + 0.44f * s,
                           static_cast<float>(minCorner.z) + 0.117f * s);
    camera.yaw = 0.0f;
    camera.pitch = kTerrainCameraPitch;
    return camera;
}

// Blob and sphere default view: above and in front of the box (-z side), looking at its centre
// about 33 degrees down.
Camera boxCamera(ivec3 minCorner, ivec3 maxExclusive) {
    const vec3 centre = (vec3(minCorner) + vec3(maxExclusive)) * 0.5f;
    const float s = static_cast<float>(maxExclusive.z - minCorner.z);
    const vec3 position = centre + vec3(0.0f, 0.78f * s, -1.2f * s);
    return lookAt(position, centre);
}

} // namespace

bool parseSceneKind(const char* name, SceneKind& out) {
    if (name == nullptr)
        return false;
    if (std::strcmp(name, "terrain") == 0) {
        out = SceneKind::Terrain;
        return true;
    }
    if (std::strcmp(name, "blobs") == 0) {
        out = SceneKind::Blobs;
        return true;
    }
    if (std::strcmp(name, "spheres") == 0) {
        out = SceneKind::Spheres;
        return true;
    }
    return false;
}

const char* sceneKindName(SceneKind kind) {
    switch (kind) {
    case SceneKind::Terrain: return "terrain";
    case SceneKind::Blobs: return "blobs";
    case SceneKind::Spheres: return "spheres";
    }
    return "unknown";
}

SceneInfo buildScene(voxel::VoxelTree& tree, SceneKind kind, uint32_t size) {
    TV_ASSERT(tree.rootLevel() == 8, "rootLevel=%u", tree.rootLevel());
    TV_ASSERT(size >= 64 && size <= 16384 && size % 64 == 0, "scene size=%u", size);

    const auto start = std::chrono::steady_clock::now();
    tree.clear();

    const int32_t half = static_cast<int32_t>(size / 2);
    const int32_t s = static_cast<int32_t>(size);
    const int32_t h = static_cast<int32_t>(size / 2);
    const float fs = static_cast<float>(size);
    const float meters = static_cast<float>(size) * kVoxelMeters;

    SceneInfo info;
    char text[160];
    switch (kind) {
    case SceneKind::Terrain: {
        const ivec3 minCorner(kCentre - half, kTerrainBaseY, kCentre - half);
        const ivec3 maxExclusive = minCorner + ivec3(s, h, s);
        TerrainDesc desc;
        desc.minCorner = minCorner;
        desc.maxExclusive = maxExclusive;
        desc.baseHeight = fs / 8.0f;
        desc.amplitude = fs / 6.0f;
        desc.wavelength = fs / 2.0f;
        desc.octaves = 6;
        desc.seed = 1;
        desc.shell = 3;
        // Band lines are relative to the terrain's own height range (the defaults are absolute
        // voxel heights that would make every column snow at this size).
        desc.sandLine = desc.baseHeight - desc.amplitude * 0.25f;
        desc.snowLine = desc.baseHeight + desc.amplitude * 0.25f;
        generateTerrain(tree, desc);
        std::snprintf(text, sizeof text, "terrain %ux%u columns (%.2f m)", size, size,
                      static_cast<double>(meters));
        info.defaultCamera = terrainCamera(minCorner, size);
        break;
    }
    case SceneKind::Blobs: {
        const ivec3 minCorner(kCentre - half, kCentre - static_cast<int32_t>(size / 4),
                              kCentre - half);
        const ivec3 maxExclusive = minCorner + ivec3(s, h, s);
        generateBlobs(tree, minCorner, maxExclusive, fs / 6.0f, 0.15f, 1u);
        std::snprintf(text, sizeof text, "blobs %ux%ux%u (%.2f m)", size, size / 2, size,
                      static_cast<double>(meters));
        info.defaultCamera = boxCamera(minCorner, maxExclusive);
        break;
    }
    case SceneKind::Spheres: {
        const ivec3 minCorner(kCentre - half, kCentre - half, kCentre - half);
        const ivec3 maxExclusive = minCorner + ivec3(s);
        generateSpheres(tree, minCorner, maxExclusive, kSphereCount, fs / 32.0f, fs / 10.0f, 1u);
        std::snprintf(text, sizeof text, "spheres %u^3, %u spheres (%.2f m)", size, kSphereCount,
                      static_cast<double>(meters));
        info.defaultCamera = boxCamera(minCorner, maxExclusive);
        break;
    }
    }

    tree.compact();
    info.description = text;
    const auto end = std::chrono::steady_clock::now();
    info.buildSeconds = std::chrono::duration<double>(end - start).count();
    return info;
}

} // namespace tv::world
