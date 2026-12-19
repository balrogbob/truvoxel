#include "world/generators.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "voxel/tree.hpp"
#include "world/noise.hpp"

namespace tv::world {

namespace {

using voxel::childCoord;
using voxel::VoxelAttr;
using voxel::VoxelTree;

// Terrain tiles are kTileColumns wide. Their edges are multiples of kTileColumns in absolute
// coordinates, so interior tile edges are also brick aligned.
constexpr int32_t kTileColumns = 256;
constexpr float kHeightLimit = 1073741824.0f; // 2^30

uint16_t materialId(Material m) {
    return static_cast<uint16_t>(m);
}

// Clamps a height so that the float->int cast below is defined (NaN -> 0).
float clampHeight(float v) {
    if (std::isnan(v))
        return 0.0f;
    return std::clamp(v, -kHeightLimit, kHeightLimit);
}

// Half-open voxel box [lo, hi).
struct Box {
    ivec3 lo;
    ivec3 hi;

    bool empty() const { return lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z; }
    bool contains(ivec3 p) const {
        return p.x >= lo.x && p.x < hi.x && p.y >= lo.y && p.y < hi.y && p.z >= lo.z && p.z < hi.z;
    }
    bool containsBrick(ivec3 origin) const {
        return origin.x >= lo.x && origin.x + 4 <= hi.x && origin.y >= lo.y && origin.y + 4 <= hi.y &&
               origin.z >= lo.z && origin.z + 4 <= hi.z;
    }
};

Box intersect(const Box& a, const Box& b) {
    return Box{max(a.lo, b.lo), min(a.hi, b.hi)};
}

// Packs one brick from per-voxel attributes (material 0 = empty) into the sampler outputs.
// buildRegion rounds the region out to whole bricks, so voxels of the brick outside `box`
// keep whatever the tree already holds. `box` and `origin` are in tree coordinates.
void commitBrick(const VoxelTree& tree, ivec3 origin, const Box& box,
                 std::array<VoxelAttr, 64>& cell, uint64_t& mask, VoxelAttr* attrs) {
    if (!box.containsBrick(origin)) {
        std::vector<VoxelAttr> old;
        const uint64_t oldMask = tree.readBrick(origin, &old);
        std::size_t k = 0;
        for (uint32_t i = 0; i < 64; ++i) {
            const bool wasSolid = ((oldMask >> i) & 1u) != 0;
            const VoxelAttr previous = wasSolid ? old[k++] : VoxelAttr{};
            if (!box.contains(origin + childCoord(i)))
                cell[i] = previous;
        }
    }
    mask = 0;
    uint32_t n = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (cell[i].material != 0) {
            mask |= uint64_t{1} << i;
            attrs[n++] = cell[i];
        }
    }
}

// Fills the world box (voxels p with p in `worldBox`, tree position p - origin) voxel by voxel:
// fn(p) returns the attribute of world voxel p (material 0 = empty) and is only called for
// voxels inside the box.
template <typename VoxelFn>
void buildBoxed(VoxelTree& tree, const Box& worldBox, ivec3 origin, VoxelFn&& fn) {
    const Box box{worldBox.lo - origin, worldBox.hi - origin};
    if (box.empty())
        return;
    tree.buildRegion(box.lo, box.hi, [&](ivec3 treeOrigin, uint64_t& mask, VoxelAttr* attrs) {
        std::array<VoxelAttr, 64> cell{};
        for (uint32_t i = 0; i < 64; ++i) {
            const ivec3 p = treeOrigin + childCoord(i);
            if (box.contains(p))
                cell[i] = fn(p + origin);
        }
        commitBrick(tree, treeOrigin, box, cell, mask, attrs);
    });
}

// Surface height of column (x, z) in voxels above minCorner.y.
float terrainHeight(const TerrainDesc& desc, int32_t x, int32_t z) {
    const float inv = 1.0f / desc.wavelength;
    const vec2 p = vec2(static_cast<float>(x), static_cast<float>(z)) * inv;
    return desc.baseHeight + desc.amplitude * fbm2(p, desc.octaves, desc.seed);
}

// Heights of the columns [x0, x1) x [z0, z1) plus a one-column border, so that normals and
// the watertight neighbour rule can use the columns next to the edges.
class Heightfield {
public:
    Heightfield(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1)
        : m_x0(x0 - 1), m_z0(z0 - 1), m_width(x1 - x0 + 2),
          m_heights(static_cast<std::size_t>(x1 - x0 + 2) * static_cast<std::size_t>(z1 - z0 + 2)) {
        const int32_t rows = z1 - z0 + 2;
        for (int32_t dz = 0; dz < rows; ++dz) {
            for (int32_t dx = 0; dx < m_width; ++dx)
                m_heights[index(dx, dz)] = terrainHeight(desc, m_x0 + dx, m_z0 + dz);
        }
    }

    float at(int32_t x, int32_t z) const { return m_heights[index(x - m_x0, z - m_z0)]; }

private:
    std::size_t index(int32_t dx, int32_t dz) const {
        return static_cast<std::size_t>(dx) + static_cast<std::size_t>(dz) * static_cast<std::size_t>(m_width);
    }

    int32_t m_x0;
    int32_t m_z0;
    int32_t m_width;
    std::vector<float> m_heights;
};

// Material band of a column, from its height relative to TerrainDesc::snowLine / sandLine.
enum class Band : uint8_t { Grass, Sand, Snow };

// Local y of the true top solid voxel of a column with height h: ceil(h) - 1.
int32_t surfaceOf(float h) {
    return static_cast<int32_t>(std::ceil(clampHeight(h))) - 1;
}

// Terrain data of one column, derived from the cached heights.
struct Column {
    int32_t surface = -1; // local y of the true top solid voxel: ceil(height) - 1
    int32_t top = -1;     // local y of the highest stored voxel: min(surface, regionTop)
    int32_t low = 0;      // local y of the lowest stored voxel (0 when unshelled)
    uint16_t normal = 0;
    Band band = Band::Grass;
};

// `region` is the whole terrain region (TerrainDesc::minCorner/maxExclusive), which decides
// which neighbours count for the watertight rule, whatever window is being written.
Column describeColumn(const TerrainDesc& desc, const Heightfield& field, int32_t x, int32_t z,
                      const Box& region) {
    const float h = field.at(x, z);
    const int32_t regionTop = region.hi.y - region.lo.y - 1;
    Column c;
    c.surface = surfaceOf(h);
    c.top = std::min(c.surface, regionTop);
    if (h >= desc.snowLine)
        c.band = Band::Snow;
    else if (h < desc.sandLine)
        c.band = Band::Sand;
    if (desc.shell != 0) {
        const int32_t shell = static_cast<int32_t>(desc.shell);
        int32_t low = c.top + 1 - shell;
        if (desc.watertight) {
            // Lowest of the 4-neighbour heights; a neighbour outside the region counts as h.
            float lowest = clampHeight(h);
            const int32_t nx[4] = {x - 1, x + 1, x, x};
            const int32_t nz[4] = {z, z, z - 1, z + 1};
            for (int k = 0; k < 4; ++k) {
                if (nx[k] >= region.lo.x && nx[k] < region.hi.x && nz[k] >= region.lo.z &&
                    nz[k] < region.hi.z)
                    lowest = std::min(lowest, clampHeight(field.at(nx[k], nz[k])));
            }
            low = std::min(low, surfaceOf(lowest));
        }
        c.low = std::max(low, 0);
    }
    if (desc.storeNormals) {
        const float dhdx = 0.5f * (field.at(x + 1, z) - field.at(x - 1, z));
        const float dhdz = 0.5f * (field.at(x, z + 1) - field.at(x, z - 1));
        c.normal = voxel::encodeNormal(normalize(vec3(-dhdx, 1.0f, -dhdz)));
    }
    return c;
}

// Material of a stored voxel `depth` voxels below its column's true surface.
uint16_t terrainMaterial(Band band, int32_t depth) {
    if (band == Band::Snow)
        return materialId(depth < 3 ? kSnow : kStone);
    if (band == Band::Sand)
        return materialId(depth < 3 ? kSand : kStone);
    if (depth == 0)
        return materialId(kGrass);
    return materialId(depth < 3 ? kDirt : kStone);
}

// Next tile edge after c (absolute coordinates, multiples of kTileColumns), capped at limit.
int32_t nextTileEdge(int32_t c, int32_t limit) {
    const int64_t v = c;
    const int64_t offset = ((v % kTileColumns) + kTileColumns) % kTileColumns;
    return static_cast<int32_t>(std::min<int64_t>(limit, v - offset + kTileColumns));
}

// Writes the terrain of the columns [x0, x1) x [z0, z1) inside `win` (a window of world
// voxels, already intersected with the region). Voxels of the window outside the stored band
// of each column are erased; the rest is written.
void generateTile(VoxelTree& tree, const TerrainDesc& desc, const Box& region, const Box& win,
                  int32_t x0, int32_t z0, int32_t x1, int32_t z1) {
    const Heightfield field(desc, x0, z0, x1, z1);
    const int32_t spanX = x1 - x0;
    const int32_t spanZ = z1 - z0;
    std::vector<Column> columns(static_cast<std::size_t>(spanX) * static_cast<std::size_t>(spanZ));
    int32_t lowestLow = std::numeric_limits<int32_t>::max();
    int32_t highestTop = std::numeric_limits<int32_t>::min();
    for (int32_t dz = 0; dz < spanZ; ++dz) {
        for (int32_t dx = 0; dx < spanX; ++dx) {
            const Column c = describeColumn(desc, field, x0 + dx, z0 + dz, region);
            columns[static_cast<std::size_t>(dx) + static_cast<std::size_t>(dz) * static_cast<std::size_t>(spanX)] = c;
            lowestLow = std::min(lowestLow, c.low);
            highestTop = std::max(highestTop, c.top);
        }
    }

    // Stored voxels of the tile lie in local y [lowestLow, highestTop]. Bricks outside that band
    // hold no voxels and are not visited; the slabs above and below are erased instead, so the
    // region ends up empty there. The band's bottom is brick aligned in tree coordinates.
    int64_t yLo = int64_t{region.lo.y} + lowestLow;
    int64_t aligned = yLo - desc.origin.y;
    aligned -= ((aligned % 4) + 4) % 4;
    yLo = aligned + desc.origin.y;
    yLo = std::max<int64_t>(yLo, region.lo.y);
    int64_t yHi = int64_t{region.lo.y} + int64_t{highestTop} + 1;
    yHi = std::clamp<int64_t>(yHi, region.lo.y, region.hi.y);
    yLo = std::min(yLo, yHi);
    const int32_t y0 = static_cast<int32_t>(yLo);
    const int32_t y1 = static_cast<int32_t>(yHi);

    // Window parts outside the band are erased (the window's own y range only).
    const ivec3 colLo(x0, 0, z0);
    const ivec3 colHi(x1, 0, z1);
    const int32_t below = std::min(y0, win.hi.y);
    if (win.lo.y < below)
        tree.eraseBox(ivec3(colLo.x, win.lo.y, colLo.z) - desc.origin,
                      ivec3(colHi.x, below, colHi.z) - desc.origin);
    const int32_t above = std::max(y1, win.lo.y);
    if (above < win.hi.y)
        tree.eraseBox(ivec3(colLo.x, above, colLo.z) - desc.origin,
                      ivec3(colHi.x, win.hi.y, colHi.z) - desc.origin);

    const Box stored{ivec3(x0, std::max(y0, win.lo.y), z0), ivec3(x1, std::min(y1, win.hi.y), z1)};
    buildBoxed(tree, stored, desc.origin, [&](ivec3 p) -> VoxelAttr {
        const std::size_t index = static_cast<std::size_t>(p.x - x0) +
                                  static_cast<std::size_t>(p.z - z0) * static_cast<std::size_t>(spanX);
        const Column& c = columns[index];
        const int32_t localY = p.y - desc.minCorner.y;
        if (localY > c.top)
            return {};
        if (localY < c.low)
            return {};
        return VoxelAttr{terrainMaterial(c.band, c.surface - localY), c.normal};
    });
}

// splitmix64, seeded from hash32 so that every seed gives an unrelated stream.
class SplitMix {
public:
    explicit SplitMix(uint32_t seed)
        : m_state((uint64_t{hash32(seed)} << 32) | hash32(seed ^ 0x9e3779b9u)) {}

    uint64_t next() {
        m_state += 0x9e3779b97f4a7c15ull;
        uint64_t z = m_state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    // Uniform in [0, 1) with 24 bits of precision.
    float uniform() {
        return static_cast<float>(next() >> 40) * (1.0f / 16777216.0f);
    }

private:
    uint64_t m_state;
};

} // namespace

void generateTerrainWindow(VoxelTree& tree, const TerrainDesc& desc, ivec3 windowMin,
                           ivec3 windowMax) {
    const Box region{desc.minCorner, desc.maxExclusive};
    const Box win = intersect(region, Box{windowMin, windowMax});
    if (win.empty())
        return;
    for (int32_t x0 = win.lo.x; x0 < win.hi.x;) {
        const int32_t x1 = nextTileEdge(x0, win.hi.x);
        for (int32_t z0 = win.lo.z; z0 < win.hi.z;) {
            const int32_t z1 = nextTileEdge(z0, win.hi.z);
            generateTile(tree, desc, region, win, x0, z0, x1, z1);
            z0 = z1;
        }
        x0 = x1;
    }
}

bool terrainStoredRange(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                        int32_t& lowY, int32_t& highY) {
    const Box region{desc.minCorner, desc.maxExclusive};
    if (region.empty())
        return false;
    const Box cols = intersect(region, Box{ivec3(x0, region.lo.y, z0), ivec3(x1, region.hi.y, z1)});
    if (cols.lo.x >= cols.hi.x || cols.lo.z >= cols.hi.z)
        return false;
    const Heightfield field(desc, cols.lo.x, cols.lo.z, cols.hi.x, cols.hi.z);
    int32_t low = std::numeric_limits<int32_t>::max();
    int32_t high = std::numeric_limits<int32_t>::min();
    for (int32_t z = cols.lo.z; z < cols.hi.z; ++z) {
        for (int32_t x = cols.lo.x; x < cols.hi.x; ++x) {
            const Column c = describeColumn(desc, field, x, z, region);
            low = std::min(low, region.lo.y + c.low);
            high = std::max(high, region.lo.y + c.top);
        }
    }
    lowY = low;
    highY = high;
    return true;
}

void generateTerrain(VoxelTree& tree, const TerrainDesc& desc) {
    generateTerrainWindow(tree, desc, desc.minCorner, desc.maxExclusive);
}

void generateSpheres(VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, uint32_t count,
                     float minRadius, float maxRadius, uint32_t seed) {
    SplitMix rng(seed);
    const vec3 lo(minCorner);
    const vec3 extent = vec3(maxExclusive) - lo;
    const float radiusSpan = std::max(maxRadius - minRadius, 0.0f);
    const std::array<Material, 3> materials{kStone, kDirt, kSand};

    for (uint32_t i = 0; i < count; ++i) {
        // Sequenced draws: the order of argument evaluation is unspecified in C++.
        const float ux = rng.uniform();
        const float uy = rng.uniform();
        const float uz = rng.uniform();
        const float ur = rng.uniform();
        const vec3 center = lo + vec3(ux * extent.x, uy * extent.y, uz * extent.z);
        const float radius = minRadius + ur * radiusSpan;
        const uint16_t material = materialId(materials[i % materials.size()]);
        tree.fillSphere(center, radius, VoxelAttr{material, 0});
    }
}

void generateRandom(VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, float density,
                    uint32_t seed) {
    const Box box{minCorner, maxExclusive};
    const double threshold = static_cast<double>(density);
    buildBoxed(tree, box, ivec3{}, [&](ivec3 p) -> VoxelAttr {
        const double u = static_cast<double>(hash3(p.x, p.y, p.z, seed)) / 4294967296.0;
        if (!(u < threshold))
            return {};
        const uint32_t pick = hash3(p.x, p.y, p.z, seed + 1u) % 6u;
        return VoxelAttr{static_cast<uint16_t>(1u + pick), 0};
    });
}

void generateBlobs(VoxelTree& tree, ivec3 minCorner, ivec3 maxExclusive, float wavelength,
                   float threshold, uint32_t seed) {
    const Box box{minCorner, maxExclusive};
    buildBoxed(tree, box, ivec3{}, [&](ivec3 p) -> VoxelAttr {
        // Sample at voxel centres, in units of the wavelength.
        const vec3 q = (vec3(p) + vec3(0.5f)) / wavelength;
        if (fbm3(q, 4, seed) > threshold)
            return VoxelAttr{materialId(kStone), 0};
        return {};
    });
}

} // namespace tv::world
