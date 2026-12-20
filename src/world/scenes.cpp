// Named demo/benchmark scenes. All scenes are built in a rootLevel 8 tree, centred on the
// tree's x/z centre (32768) so the default camera looks at them from the -z side.
#include "world/scenes.hpp"

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/log.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "world/generators.hpp"

namespace tv::world {

namespace {

constexpr int32_t kCentre = 32768;           // half of the rootLevel 8 extent (65536)
constexpr int32_t kTerrainBaseY = 30000;     // bottom of the terrain region
constexpr float kVoxelMeters = 0.0025f;
constexpr uint32_t kSphereCount = 64;
constexpr int32_t kRoomBaseY = 30000;        // bottom of the box and furnace interior
constexpr int32_t kWallThickness = 2;        // box and furnace walls
constexpr float kTerrainCameraPitch = -1.04719755f; // -60 degrees
constexpr int32_t kFloorBaseY = 30000;       // lights scene: floor slab bottom
constexpr int32_t kFloorThickness = 2;
constexpr float kLightsCameraPitch = -0.61086524f; // -35 degrees
constexpr float kOccluderCameraPitch = -0.95993109f; // -55 degrees

// The terrain scene's descriptor (see buildScene): size columns per side, centred in x/z.
TerrainDesc terrainDesc(uint32_t size, bool watertight) {
    const int32_t half = static_cast<int32_t>(size / 2);
    const int32_t s = static_cast<int32_t>(size);
    const int32_t h = static_cast<int32_t>(size / 2);
    const float fs = static_cast<float>(size);
    const ivec3 minCorner(kCentre - half, kTerrainBaseY, kCentre - half);
    TerrainDesc desc;
    desc.minCorner = minCorner;
    desc.maxExclusive = minCorner + ivec3(s, h, s);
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
    desc.watertight = watertight;
    return desc;
}

std::string terrainDescription(uint32_t size) {
    const float meters = static_cast<float>(size) * kVoxelMeters;
    char text[160];
    std::snprintf(text, sizeof text, "terrain %ux%u columns (%.2f m)", size, size,
                  static_cast<double>(meters));
    return text;
}

// Terrain as a streamed source: each chunk is generated from the descriptor with origin = the
// chunk's min corner, so it holds exactly the voxels the whole-region generation writes there.
// Two caches, both per chunk column (256 x 256 columns) and guarded by mutexes (the World calls
// generate() on its worker threads):
//  - the content range (terrainContentBound, cheap) for contentRange / mayHaveContent, computed
//    once per column;
//  - the heights of recent columns (TerrainHeights, an LRU of kHeightCapacity columns), so the
//    y-chunks of one column do not each recompute its heights.
class TerrainSource final : public voxel::ChunkSource {
public:
    explicit TerrainSource(const TerrainDesc& desc) : m_desc(desc) {}

    ivec3 boundsMin() const override { return m_desc.minCorner; }
    ivec3 boundsMax() const override { return m_desc.maxExclusive; }

    bool contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const override {
        const Extent e = columnExtent(x, z);
        if (!e.any)
            return false;
        yMin = e.low;
        yMax = e.high + 1;
        return true;
    }

    bool mayHaveContent(ivec3 chunkMin) const override {
        int32_t yMin = 0;
        int32_t yMax = 0;
        if (!contentRange(chunkMin.x, chunkMin.z, yMin, yMax))
            return false;
        return chunkMin.y < yMax && chunkMin.y + kChunk > yMin;
    }

    void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, voxel::VoxelTree& chunk) const override {
        TerrainDesc desc = m_desc;
        desc.origin = chunkMin;
        const ivec3 windowMin = chunkMin + localMin;
        const ivec3 windowMax = chunkMin + localMax;
        // A window that is not whole columns (a border layer of a neighbour) takes the heights of
        // its own tiles: the cached column field would cost a whole column for a few columns, and
        // evict the columns the chunks of a column group still need. Same heights either way.
        if (localMin.x != 0 || localMin.z != 0 || localMax.x != kChunk || localMax.z != kChunk) {
            generateTerrainWindow(chunk, desc, windowMin, windowMax, nullptr);
            return;
        }
        const std::shared_ptr<const TerrainHeights> heights = heightsOf(chunkMin.x, chunkMin.z);
        // An empty window stores nothing: skip the tiles (the chunk stays empty either way).
        if (terrainWindowEmpty(desc, windowMin, windowMax, *heights))
            return;
        generateTerrainWindow(chunk, desc, windowMin, windowMax, heights.get());
    }

    // M14d: coarse tiers from the column heights alone (generateTerrainCoarse): a coarse voxel is the
    // exact LOD collapse of its cube. f = keepLevel - 1 for the tiers L2..L4.
    uint32_t coarseLevels(uint32_t keepLevel) const override {
        return keepLevel >= 2 && keepLevel <= 4 ? keepLevel - 1 : 0;
    }

    void generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                        voxel::VoxelTree& coarse) const override {
        const std::shared_ptr<const TerrainCoarseColumn> column = coarseColumnOf(chunkMin.x, chunkMin.z, levels);
        writeTerrainCoarse(coarse, *column, chunkMin, localMin, localMax);
    }

private:
    static constexpr int32_t kChunk = 256;
    static constexpr std::size_t kHeightCapacity = 64;
    // Coarse columns are small (about 1 KiB at f = 3, 4 KiB at f = 2, 64 KiB at f = 1 per chunk column): the
    // cache holds a whole 82 m world's L4 and L3 columns, so a chunk's border reads (4 neighbouring columns)
    // and the y-chunks of a column share one build.
    static constexpr std::size_t kCoarseCacheBytes = std::size_t(256) << 20;
    static std::size_t coarseBytes(const TerrainCoarseColumn& c) {
        return sizeof(c) + c.start.capacity() * sizeof(uint32_t) + c.runs.capacity() * sizeof(YRun) +
               (c.material.capacity() + c.normal.capacity()) * sizeof(uint16_t);
    }

    // Key of a coarse column: the chunk column's corner (x << 32 | z) and the level count (a struct: packing the
    // level into the corner's bits would overlap x).
    struct CoarseKey {
        uint64_t column = 0;
        uint32_t levels = 0;
        bool operator==(const CoarseKey& o) const { return column == o.column && levels == o.levels; }
    };
    struct CoarseKeyHash {
        std::size_t operator()(const CoarseKey& k) const {
            return std::hash<uint64_t>{}(k.column ^ (uint64_t{k.levels} * 0x9E3779B97F4A7C15ull));
        }
    };
    using CoarseEntry = std::pair<CoarseKey, std::shared_ptr<const TerrainCoarseColumn>>;

    struct Extent {
        bool any = false;
        int32_t low = 0;  // world y of the lowest possibly stored voxel of the chunk column
        int32_t high = 0; // world y of the highest possibly stored voxel (inclusive)
    };

    // Chunk-column min corner containing (x, z) (multiples of kChunk).
    static int32_t alignDown(int32_t v) { return v - (((v % kChunk) + kChunk) % kChunk); }

    Extent columnExtent(int32_t x, int32_t z) const {
        const int32_t bx = alignDown(x);
        const int32_t bz = alignDown(z);
        const uint64_t key = (uint64_t{static_cast<uint32_t>(bx)} << 32) | static_cast<uint32_t>(bz);
        {
            std::lock_guard<std::mutex> lock(m_mutex);
            const auto it = m_cache.find(key);
            if (it != m_cache.end())
                return it->second;
        }
        Extent e;
        int32_t low = 0;
        int32_t high = 0;
        e.any = terrainContentBound(m_desc, bx, bz, bx + kChunk, bz + kChunk, low, high);
        e.low = low;
        e.high = high;
        std::lock_guard<std::mutex> lock(m_mutex);
        m_cache.emplace(key, e);
        return e;
    }

    // Heights of the chunk column at (bx, bz): from the LRU, or built outside the lock. A column
    // being built by one thread is waited for by the others (the workers ask for the same
    // column at once when its chunks are submitted together), so each column is built once while
    // it stays in the LRU.
    std::shared_ptr<const TerrainHeights> heightsOf(int32_t bx, int32_t bz) const {
        bx = alignDown(bx);
        bz = alignDown(bz);
        const uint64_t key = (uint64_t{static_cast<uint32_t>(bx)} << 32) | static_cast<uint32_t>(bz);
        std::unique_lock<std::mutex> lock(m_heightMutex);
        for (;;) {
            const auto it = m_heightIndex.find(key);
            if (it != m_heightIndex.end()) {
                m_heightLru.splice(m_heightLru.begin(), m_heightLru, it->second);
                return it->second->second;
            }
            if (m_heightBuilding.insert(key).second)
                break; // this thread builds it
            m_heightBuilt.wait(lock);
        }
        lock.unlock();
        std::shared_ptr<const TerrainHeights> built;
        try {
            built = std::make_shared<const TerrainHeights>(m_desc, bx, bz, bx + kChunk, bz + kChunk);
        } catch (...) {
            // Do not leave the key in the building set: the waiters would block forever.
            lock.lock();
            m_heightBuilding.erase(key);
            lock.unlock();
            m_heightBuilt.notify_all();
            throw;
        }
        lock.lock();
        m_heightBuilding.erase(key);
        m_heightLru.emplace_front(key, built);
        m_heightIndex[key] = m_heightLru.begin();
        if (m_heightLru.size() > kHeightCapacity) {
            m_heightIndex.erase(m_heightLru.back().first);
            m_heightLru.pop_back();
        }
        lock.unlock();
        m_heightBuilt.notify_all();
        return built;
    }

    // The coarse product of the chunk column at (bx, bz) for level f: from an LRU (small entries: a
    // column's y-chunks, its tiers' border layers and its neighbours' all read the same one), or built
    // outside the lock; built once while it stays in the cache (the workers ask together).
    std::shared_ptr<const TerrainCoarseColumn> coarseColumnOf(int32_t bx, int32_t bz, uint32_t levels) const {
        bx = alignDown(bx);
        bz = alignDown(bz);
        const CoarseKey key{(uint64_t{static_cast<uint32_t>(bx)} << 32) | static_cast<uint32_t>(bz), levels};
        std::unique_lock<std::mutex> lock(m_coarseMutex);
        for (;;) {
            const auto it = m_coarseIndex.find(key);
            if (it != m_coarseIndex.end()) {
                m_coarseLru.splice(m_coarseLru.begin(), m_coarseLru, it->second);
                return it->second->second;
            }
            if (m_coarseBuilding.insert(key).second)
                break;
            m_coarseBuilt.wait(lock);
        }
        lock.unlock();
        std::shared_ptr<const TerrainCoarseColumn> built;
        try {
            built = std::make_shared<const TerrainCoarseColumn>(buildTerrainCoarseColumn(m_desc, bx, bz, levels));
        } catch (...) {
            // Do not leave the key in the building set: the waiters would block forever.
            lock.lock();
            m_coarseBuilding.erase(key);
            lock.unlock();
            m_coarseBuilt.notify_all();
            throw;
        }
        lock.lock();
        m_coarseBuilding.erase(key);
        m_coarseLru.emplace_front(key, built);
        m_coarseIndex[key] = m_coarseLru.begin();
        m_coarseBytes += coarseBytes(*built);
        while (m_coarseBytes > kCoarseCacheBytes && m_coarseLru.size() > 1) {
            m_coarseBytes -= coarseBytes(*m_coarseLru.back().second);
            m_coarseIndex.erase(m_coarseLru.back().first);
            m_coarseLru.pop_back();
        }
        lock.unlock();
        m_coarseBuilt.notify_all();
        return built;
    }

    TerrainDesc m_desc;
    mutable std::mutex m_mutex;
    mutable std::unordered_map<uint64_t, Extent> m_cache;
    mutable std::mutex m_heightMutex;
    using HeightEntry = std::pair<uint64_t, std::shared_ptr<const TerrainHeights>>;
    mutable std::list<HeightEntry> m_heightLru; // most recently used first
    mutable std::unordered_map<uint64_t, std::list<HeightEntry>::iterator> m_heightIndex;
    mutable std::unordered_set<uint64_t> m_heightBuilding; // columns being built (m_heightMutex)
    mutable std::condition_variable m_heightBuilt;
    mutable std::mutex m_coarseMutex;
    mutable std::list<CoarseEntry> m_coarseLru;
    mutable std::unordered_map<CoarseKey, std::list<CoarseEntry>::iterator, CoarseKeyHash> m_coarseIndex;
    mutable std::unordered_set<CoarseKey, CoarseKeyHash> m_coarseBuilding;
    mutable std::size_t m_coarseBytes = 0;
    mutable std::condition_variable m_coarseBuilt;
};

// Writes `material` (no stored normal) over [minCorner, maxExclusive).
void fillRegion(voxel::VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, uint16_t material) {
    voxel::VoxelAttr attr;
    attr.material = material;
    tree.fillBox(minCorner, maxExclusive, attr);
}

// Writes a closed shell `thickness` voxels thick around [minCorner, maxExclusive) (the box's
// outer boundary) as six disjoint slabs; the inside stays empty. It renders exactly like a
// solid box (the inside can never be seen) at a cost proportional to the surface.
void fillShell(voxel::VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, int32_t thickness,
               uint16_t material) {
    const ivec3 innerMin = minCorner + ivec3(thickness);
    const ivec3 innerMax = maxExclusive - ivec3(thickness);
    if (innerMin.x >= innerMax.x || innerMin.y >= innerMax.y || innerMin.z >= innerMax.z) {
        fillRegion(tree, minCorner, maxExclusive, material); // too thin to hollow
        return;
    }
    fillRegion(tree, minCorner, ivec3(innerMin.x, maxExclusive.y, maxExclusive.z), material);
    fillRegion(tree, ivec3(innerMax.x, minCorner.y, minCorner.z), maxExclusive, material);
    fillRegion(tree, ivec3(innerMin.x, minCorner.y, minCorner.z),
               ivec3(innerMax.x, innerMin.y, maxExclusive.z), material);
    fillRegion(tree, ivec3(innerMin.x, innerMax.y, minCorner.z),
               ivec3(innerMax.x, maxExclusive.y, maxExclusive.z), material);
    fillRegion(tree, ivec3(innerMin.x, innerMin.y, minCorner.z),
               ivec3(innerMax.x, innerMax.y, innerMin.z), material);
    fillRegion(tree, ivec3(innerMin.x, innerMin.y, innerMax.z),
               ivec3(innerMax.x, innerMax.y, maxExclusive.z), material);
}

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

// Box and furnace default view (see scenes.hpp): interior centre in x and y, a quarter of the
// interior depth in front of the -z wall, looking along +z.
Camera roomCamera(ivec3 interiorMin, uint32_t size) {
    const float s = static_cast<float>(size);
    Camera camera;
    camera.position = vec3(static_cast<float>(interiorMin.x) + 0.5f * s,
                           static_cast<float>(interiorMin.y) + 0.5f * s,
                           static_cast<float>(interiorMin.z) + 0.25f * s);
    camera.yaw = 0.0f;
    camera.pitch = 0.0f;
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

// Lights default view (see scenes.hpp): centre x, 0.45 * size above the floor top, 0.15 * size
// in front of its -z edge, yaw 0, pitch -35 degrees.
// Occluder default view (see scenes.hpp): centre x, 0.75 * size above the floor top, 0.45 * size
// in front of its -z edge, yaw 0, pitch -55 degrees.
Camera occluderCamera(ivec3 floorMin, uint32_t size) {
    const float s = static_cast<float>(size);
    Camera camera;
    camera.position = vec3(static_cast<float>(kCentre),
                           static_cast<float>(floorMin.y + kFloorThickness) + 0.75f * s,
                           static_cast<float>(floorMin.z) - 0.45f * s);
    camera.yaw = 0.0f;
    camera.pitch = kOccluderCameraPitch;
    return camera;
}

Camera lightsCamera(ivec3 floorMin, uint32_t size) {
    const float s = static_cast<float>(size);
    Camera camera;
    camera.position = vec3(static_cast<float>(kCentre),
                           static_cast<float>(floorMin.y + kFloorThickness) + 0.45f * s,
                           static_cast<float>(floorMin.z) - 0.15f * s);
    camera.yaw = 0.0f;
    camera.pitch = kLightsCameraPitch;
    return camera;
}

// Stored normal of the lights floor at (x, z) voxels from its corner:
// normalize(0.35 sin(2 pi x / 64), 1, 0.35 cos(2 pi z / 64)).
uint16_t lightsFloorNormal(int32_t x, int32_t z) {
    const double tau = 6.28318530717958647692;
    const vec3 n(static_cast<float>(0.35 * std::sin(tau * x / 64.0)), 1.0f,
                 static_cast<float>(0.35 * std::cos(tau * z / 64.0)));
    return voxel::encodeNormal(normalize(n));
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
    if (std::strcmp(name, "box") == 0) {
        out = SceneKind::Box;
        return true;
    }
    if (std::strcmp(name, "furnace") == 0) {
        out = SceneKind::Furnace;
        return true;
    }
    if (std::strcmp(name, "lights") == 0) {
        out = SceneKind::Lights;
        return true;
    }
    if (std::strcmp(name, "occluder") == 0) {
        out = SceneKind::Occluder;
        return true;
    }
    if (std::strcmp(name, "lamps") == 0) {
        out = SceneKind::Lamps;
        return true;
    }
    return false;
}

const char* sceneKindName(SceneKind kind) {
    switch (kind) {
    case SceneKind::Terrain: return "terrain";
    case SceneKind::Blobs: return "blobs";
    case SceneKind::Spheres: return "spheres";
    case SceneKind::Box: return "box";
    case SceneKind::Furnace: return "furnace";
    case SceneKind::Lights: return "lights";
    case SceneKind::Occluder: return "occluder";
    case SceneKind::Lamps: return "lamps";
    }
    return "unknown";
}

SceneInfo buildScene(voxel::VoxelTree& tree, SceneKind kind, uint32_t size, uint32_t variant) {
    TV_ASSERT(tree.rootLevel() == 8, "rootLevel=%u", tree.rootLevel());
    TV_ASSERT(size >= 64 && size <= 16384 && size % 64 == 0, "scene size=%u", size);
    TV_ASSERT(kind != SceneKind::Occluder || variant <= 1, "occluder variant=%u", variant);

    const auto start = std::chrono::steady_clock::now();
    if (kind == SceneKind::Terrain)
        return buildTerrain(tree, size, false);
    tree.clear();

    const int32_t half = static_cast<int32_t>(size / 2);
    const int32_t s = static_cast<int32_t>(size);
    const int32_t h = static_cast<int32_t>(size / 2);
    const float fs = static_cast<float>(size);
    const float meters = static_cast<float>(size) * kVoxelMeters;

    SceneInfo info;
    char text[160];
    switch (kind) {
    case SceneKind::Terrain:
        break; // built by buildTerrain (returned above)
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
    case SceneKind::Box:
    case SceneKind::Furnace: {
        // Interior size^3 with walls 2 voxels thick on all six sides (see scenes.hpp). All
        // products are integer (floor of the fractions in the header).
        const ivec3 interiorMin(kCentre - half, kRoomBaseY, kCentre - half);
        const ivec3 interiorMax = interiorMin + ivec3(s);
        const ivec3 outerMin = interiorMin - ivec3(kWallThickness);
        const ivec3 outerMax = interiorMax + ivec3(kWallThickness);
        const bool furnace = kind == SceneKind::Furnace;

        // Walls as six disjoint slabs covering the shell (work and memory proportional to the
        // wall area). The -x and +x walls are red and green in the box, furnace everywhere in
        // the furnace.
        const uint16_t wall = furnace ? kFurnace : kWhite;
        fillRegion(tree, ivec3(outerMin.x, outerMin.y, outerMin.z),
                   ivec3(interiorMin.x, outerMax.y, outerMax.z), furnace ? kFurnace : kRed);
        fillRegion(tree, ivec3(interiorMax.x, outerMin.y, outerMin.z), outerMax,
                   furnace ? kFurnace : kGreen);
        fillRegion(tree, ivec3(interiorMin.x, outerMin.y, outerMin.z),
                   ivec3(interiorMax.x, interiorMin.y, outerMax.z), wall); // floor
        fillRegion(tree, ivec3(interiorMin.x, interiorMax.y, outerMin.z),
                   ivec3(interiorMax.x, outerMax.y, outerMax.z), wall);    // ceiling
        fillRegion(tree, ivec3(interiorMin.x, interiorMin.y, outerMin.z),
                   ivec3(interiorMax.x, interiorMax.y, interiorMin.z), wall); // -z wall
        fillRegion(tree, ivec3(interiorMin.x, interiorMin.y, interiorMax.z),
                   ivec3(interiorMax.x, interiorMax.y, outerMax.z), wall);    // +z wall

        if (!furnace) {
            // Lamp panel: size/4 square, centred in x and z, in the inner layer of the ceiling.
            const int32_t panel = s / 4;
            const int32_t offset = (s - panel) / 2;
            const int32_t lampY = interiorMax.y;
            fillRegion(tree, ivec3(interiorMin.x + offset, lampY, interiorMin.z + offset),
                       ivec3(interiorMin.x + offset + panel, lampY + 1,
                             interiorMin.z + offset + panel),
                       kLamp);

            // Two white blocks on the floor, as hollow shells (2 thick, like the walls).
            const int32_t cube = (s * 3) / 10;   // 0.3 * size
            const int32_t cubeX = (s * 3) / 20;  // 0.15 * size
            const int32_t cubeZ = (s * 11) / 20; // 0.55 * size
            fillShell(tree, ivec3(interiorMin.x + cubeX, interiorMin.y, interiorMin.z + cubeZ),
                      ivec3(interiorMin.x + cubeX + cube, interiorMin.y + cube,
                            interiorMin.z + cubeZ + cube),
                      kWallThickness, kWhite);
            const int32_t boxX = (s * 11) / 20; // 0.55 * size
            const int32_t boxZ = (s * 2) / 5;   // 0.4 * size
            fillShell(tree, ivec3(interiorMin.x + boxX, interiorMin.y, interiorMin.z + boxZ),
                      ivec3(interiorMin.x + boxX + cube, interiorMin.y + (s * 3) / 5,
                            interiorMin.z + boxZ + cube),
                      kWallThickness, kWhite);
        }
        if (furnace) {
            std::snprintf(text, sizeof text, "furnace %u^3 interior, albedo 0.5 (%.2f m)", size,
                          static_cast<double>(meters));
        } else {
            std::snprintf(text, sizeof text, "box %u^3 room, lamp ceiling (%.2f m)", size,
                          static_cast<double>(meters));
        }
        info.defaultCamera = roomCamera(interiorMin, size);
        break;
    }
    case SceneKind::Lights: {
        // Floor slab of kWhite with stored tilted normals, written brick by brick.
        const ivec3 floorMin(kCentre - half, kFloorBaseY, kCentre - half);
        const ivec3 floorMax(floorMin.x + s, kFloorBaseY + kFloorThickness, floorMin.z + s);
        tree.buildRegion(floorMin, floorMax, [&](ivec3 origin, uint64_t& mask,
                                                 voxel::VoxelAttr* attrs) {
            mask = 0;
            uint32_t n = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                const ivec3 p = origin + voxel::childCoord(i);
                if (p.x < floorMin.x || p.x >= floorMax.x || p.y < floorMin.y ||
                    p.y >= floorMax.y || p.z < floorMin.z || p.z >= floorMax.z)
                    continue;
                mask |= uint64_t{1} << i;
                attrs[n++] = voxel::VoxelAttr{kWhite, lightsFloorNormal(p.x - floorMin.x,
                                                                        p.z - floorMin.z)};
            }
        });

        // Pillar on the floor centre: size/16 square, 0.4 * size tall (stone).
        const int32_t floorTop = floorMax.y;
        const int32_t pillar = s / 16;
        const int32_t pillarX = floorMin.x + (s - pillar) / 2;
        const int32_t pillarZ = floorMin.z + (s - pillar) / 2;
        fillRegion(tree, ivec3(pillarX, floorTop, pillarZ),
                   ivec3(pillarX + pillar, floorTop + (s * 2) / 5, pillarZ + pillar), kStone);

        // Floating 4-voxel emitters, lower corner 0.12 * size above the floor top. Fractions
        // of the floor are floor(size * num / den) from the corner.
        const int32_t emitterY = floorTop + (s * 3) / 25;
        const auto emitter = [&](int32_t numX, int32_t numZ, uint16_t material) {
            const int32_t x = floorMin.x + (s * numX) / 100;
            const int32_t z = floorMin.z + (s * numZ) / 100;
            fillRegion(tree, ivec3(x, emitterY, z), ivec3(x + 4, emitterY + 4, z + 4), material);
        };
        emitter(25, 30, kLamp);
        emitter(70, 35, kLampBlue);
        emitter(30, 70, kLampDim);
        emitter(75, 75, kLampDim);

        std::snprintf(text, sizeof text, "lights %ux%u floor, pillar, 4 emitters (%.2f m)", size,
                      size, static_cast<double>(meters));
        info.defaultCamera = lightsCamera(floorMin, size);
        break;
    }
    case SceneKind::Occluder: {
        // Floor slab of kWhite (no stored normals), 2 voxels thick.
        const ivec3 floorMin(kCentre - half, kFloorBaseY, kCentre - half);
        const ivec3 floorMax(floorMin.x + s, kFloorBaseY + kFloorThickness, floorMin.z + s);
        fillRegion(tree, floorMin, floorMax, kWhite);

        // Stone slab, size/4 square and 2 voxels thick, its lower face at size/4 above the
        // floor top. Its x corner is offset by size/8 from the floor's -x edge and by the
        // variant (0 = left half, 1 = right half); z is centred.
        const int32_t slab = s / 4;
        const int32_t slabY = floorMax.y + slab;
        const int32_t slabX = floorMin.x + s / 8 + static_cast<int32_t>(variant) * half;
        const int32_t slabZ = kCentre - slab / 2;
        fillRegion(tree, ivec3(slabX, slabY, slabZ),
                   ivec3(slabX + slab, slabY + kFloorThickness, slabZ + slab), kStone);

        std::snprintf(text, sizeof text, "occluder %u floor, stone slab variant %u (%.2f m)", size,
                      variant, static_cast<double>(meters));
        info.defaultCamera = occluderCamera(floorMin, size);
        break;
    }
    case SceneKind::Lamps: {
        const ivec3 floorMin(kCentre - half, kFloorBaseY, kCentre - half);
        const ivec3 floorMax(floorMin.x + s, kFloorBaseY + kFloorThickness, floorMin.z + s);
        fillRegion(tree, floorMin, floorMax, kWhite);
        const int32_t floorTop = floorMax.y;
        const int32_t block = s / 8;
        for (const int32_t fx : {30, 70}) {
            for (const int32_t fz : {30, 70}) {
                const int32_t x = floorMin.x + (s * fx) / 100 - block / 2;
                const int32_t z = floorMin.z + (s * fz) / 100 - block / 2;
                fillRegion(tree, ivec3(x, floorTop, z), ivec3(x + block, floorTop + s / 4, z + block),
                           kStone);
            }
        }
        uint32_t state = 12345u;
        const auto next = [&state]() {
            state = state * 1664525u + 1013904223u;
            return state >> 8;
        };
        const uint32_t count = size * size / 16;
        const uint32_t height = size / 4;
        for (uint32_t k = 0; k < count; ++k) {
            const int32_t x = floorMin.x + static_cast<int32_t>(next() % size);
            const int32_t z = floorMin.z + static_cast<int32_t>(next() % size);
            const int32_t y = floorTop + 3 + static_cast<int32_t>(next() % height);
            const uint16_t material = k % 8 == 0 ? kLamp : (k % 8 == 4 ? kLampBlue : kLampDim);
            fillRegion(tree, ivec3(x, y, z), ivec3(x + 1, y + 1, z + 1), material);
        }
        std::snprintf(text, sizeof text, "lamps %ux%u floor, %u single-voxel emitters (%.2f m)", size,
                      size, count, static_cast<double>(meters));
        info.defaultCamera = lightsCamera(floorMin, size);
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

SceneInfo buildTerrain(voxel::VoxelTree& tree, uint32_t size, bool watertight) {
    TV_ASSERT(tree.rootLevel() == 8, "rootLevel=%u", tree.rootLevel());
    TV_ASSERT(size >= 64 && size <= 16384 && size % 64 == 0, "terrain size=%u", size);
    const auto start = std::chrono::steady_clock::now();
    tree.clear();
    const TerrainDesc desc = terrainDesc(size, watertight);
    generateTerrain(tree, desc);
    tree.compact();
    const auto end = std::chrono::steady_clock::now();
    SceneInfo info;
    info.description = terrainDescription(size);
    info.defaultCamera = terrainCamera(desc.minCorner, size);
    info.buildSeconds = std::chrono::duration<double>(end - start).count();
    return info;
}

std::shared_ptr<voxel::ChunkSource> terrainSource(uint32_t size, bool watertight, SceneInfo* info) {
    TV_ASSERT(size >= 64 && size <= 65536 && size % 64 == 0, "terrain size=%u", size);
    const TerrainDesc desc = terrainDesc(size, watertight);
    if (info != nullptr) {
        info->description = terrainDescription(size);
        info->defaultCamera = terrainCamera(desc.minCorner, size);
        info->buildSeconds = 0.0;
    }
    return std::make_shared<TerrainSource>(desc);
}

} // namespace tv::world
