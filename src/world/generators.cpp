#include "world/generators.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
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
// fbm2 parameters of the terrain (the noise.hpp defaults, passed explicitly so the bound below
// uses the same numbers).
constexpr float kFbmLacunarity = 2.0f;
constexpr float kFbmGain = 0.5f;
// Bound on the Euclidean gradient of one octave of gradientNoise2 (noise.cpp): per axis
// kGradScale2 * (2 * max|fade'| * sqrt(2) + 1) = 1.4142 * (2 * 1.875 * 1.4142 + 1) = 8.92,
// so sqrt(2) * 8.92 = 12.6 < 13.
constexpr float kNoiseGradientBound = 13.0f;
// Spacing of the height samples that bound a column box (terrainContentBound).
constexpr int32_t kBoundStep = 16;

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
    return desc.baseHeight + desc.amplitude * fbm2(p, desc.octaves, desc.seed, kFbmLacunarity, kFbmGain);
}

// Lipschitz constant of fbm2 (per unit of its argument, Euclidean): octave i contributes
// gain^i * lacunarity^i * kNoiseGradientBound, normalised by the sum of gain^i (fbm2's norm).
float fbmLipschitz(uint32_t octaves) {
    float num = 0.0f;
    float den = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    for (uint32_t i = 0; i < octaves; ++i) {
        num += amplitude * frequency;
        den += amplitude;
        amplitude *= kFbmGain;
        frequency *= kFbmLacunarity;
    }
    return den > 0.0f ? kNoiseGradientBound * num / den : 0.0f;
}

} // namespace

TerrainHeights::TerrainHeights(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1)
    : m_x0(x0 - 1), m_z0(z0 - 1), m_x1(x1 + 1), m_z1(z1 + 1),
      m_heights(static_cast<std::size_t>(x1 - x0 + 2) * static_cast<std::size_t>(z1 - z0 + 2)) {
    const int32_t width = m_x1 - m_x0;
    const int32_t rows = m_z1 - m_z0;
    for (int32_t dz = 0; dz < rows; ++dz) {
        for (int32_t dx = 0; dx < width; ++dx)
            m_heights[static_cast<std::size_t>(dx) + static_cast<std::size_t>(dz) * static_cast<std::size_t>(width)] =
                terrainHeight(desc, m_x0 + dx, m_z0 + dz);
    }
}

bool TerrainHeights::covers(int32_t x0, int32_t z0, int32_t x1, int32_t z1) const {
    return x0 - 1 >= m_x0 && z0 - 1 >= m_z0 && x1 + 1 <= m_x1 && z1 + 1 <= m_z1;
}

float TerrainHeights::at(int32_t x, int32_t z) const {
    const int32_t width = m_x1 - m_x0;
    return m_heights[static_cast<std::size_t>(x - m_x0) + static_cast<std::size_t>(z - m_z0) * static_cast<std::size_t>(width)];
}

namespace {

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
Column describeColumn(const TerrainDesc& desc, const TerrainHeights& field, int32_t x, int32_t z,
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
                  const TerrainHeights& field, int32_t x0, int32_t z0, int32_t x1, int32_t z1) {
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
                           ivec3 windowMax, const TerrainHeights* heights) {
    const Box region{desc.minCorner, desc.maxExclusive};
    const Box win = intersect(region, Box{windowMin, windowMax});
    if (win.empty())
        return;
    for (int32_t x0 = win.lo.x; x0 < win.hi.x;) {
        const int32_t x1 = nextTileEdge(x0, win.hi.x);
        for (int32_t z0 = win.lo.z; z0 < win.hi.z;) {
            const int32_t z1 = nextTileEdge(z0, win.hi.z);
            if (heights != nullptr && heights->covers(x0, z0, x1, z1)) {
                generateTile(tree, desc, region, win, *heights, x0, z0, x1, z1);
            } else {
                const TerrainHeights own(desc, x0, z0, x1, z1);
                generateTile(tree, desc, region, win, own, x0, z0, x1, z1);
            }
            z0 = z1;
        }
        x0 = x1;
    }
}

namespace {

// M14d: occupancy of a column block as sorted, disjoint y intervals [a, b) in the block's own
// cell units (2^l voxels at halving level l). A level is a grid of blocks, row-major (z, x).
using YInterval = YRun;

struct IntervalLevel {
    int32_t nx = 0;
    int32_t nz = 0;
    std::vector<uint32_t> start; // nx * nz + 1 offsets into `iv`
    std::vector<YInterval> iv;
};

// One halving of the LOD collapse (lod.hpp: a cell is solid iff at least 4 of its 8 children
// are): the parent block (2 x 2 child blocks) at y cell j is solid iff the number of solid
// child cells at y in {2j, 2j + 1} over the 4 columns' blocks is >= 4. That count is the sum of
// the overlaps of the child intervals with [2j, 2j + 2); it only changes at the cells that hold
// an interval's first or last y cell, so it is evaluated at those cells and once between.
void halveIntervals(const IntervalLevel& in, IntervalLevel& out) {
    out.nx = in.nx / 2;
    out.nz = in.nz / 2;
    out.start.assign(static_cast<std::size_t>(out.nx) * static_cast<std::size_t>(out.nz) + 1, 0);
    out.iv.clear();
    std::vector<YInterval> gather;
    std::vector<int32_t> special;
    for (int32_t pz = 0; pz < out.nz; ++pz) {
        for (int32_t px = 0; px < out.nx; ++px) {
            out.start[static_cast<std::size_t>(pz) * static_cast<std::size_t>(out.nx) + static_cast<std::size_t>(px)] =
                static_cast<uint32_t>(out.iv.size());
            gather.clear();
            for (int32_t d = 0; d < 4; ++d) {
                const std::size_t idx = static_cast<std::size_t>(2 * pz + (d >> 1)) * static_cast<std::size_t>(in.nx) +
                                        static_cast<std::size_t>(2 * px + (d & 1));
                for (uint32_t k = in.start[idx]; k < in.start[idx + 1]; ++k)
                    gather.push_back(in.iv[k]);
            }
            if (gather.size() < 2)
                continue; // one interval gives at most 2 per cell
            special.clear();
            for (const YInterval& v : gather) {
                special.push_back(v.a >> 1);
                special.push_back((v.b - 1) >> 1);
            }
            std::sort(special.begin(), special.end());
            special.erase(std::unique(special.begin(), special.end()), special.end());
            const auto solid = [&](int32_t j) {
                int32_t count = 0;
                for (const YInterval& v : gather)
                    count += std::max(0, std::min(v.b, 2 * j + 2) - std::max(v.a, 2 * j));
                return count >= 4;
            };
            int32_t runStart = -1;
            int32_t runEnd = -1;
            const auto add = [&](int32_t j0, int32_t j1) {
                if (runStart >= 0 && runEnd == j0) {
                    runEnd = j1;
                    return;
                }
                if (runStart >= 0)
                    out.iv.push_back(YInterval{runStart, runEnd});
                runStart = j0;
                runEnd = j1;
            };
            for (std::size_t i = 0; i < special.size(); ++i) {
                const int32_t j = special[i];
                if (solid(j))
                    add(j, j + 1);
                const int32_t next = i + 1 < special.size() ? special[i + 1] : j + 1;
                if (next > j + 1 && solid(j + 1))
                    add(j + 1, next);
            }
            if (runStart >= 0)
                out.iv.push_back(YInterval{runStart, runEnd});
        }
    }
    out.start.back() = static_cast<uint32_t>(out.iv.size());
}

// What a block of columns looks like to the LOD records (lod.hpp "Appearance": a cell's colour is
// the blend of its voxels weighted by their empty face neighbours): per band the count of columns,
// per depth class of the stored voxel (0: the surface voxel, 1: depth 1-2, 2: deeper) the number of
// exposed voxel faces (top, bottom and the four sides, from the neighbouring columns' ranges), and
// the sum of the column normals.
struct BlockAccum {
    uint32_t band[3] = {0, 0, 0};
    uint32_t faces[3] = {0, 0, 0};
    float nx = 0.0f;
    float ny = 0.0f;
    float nz = 0.0f;
};

// The stored y range of a column (local y, inclusive) as the coarse generator sees it.
struct StoredColumn {
    int32_t low = 0;
    int32_t top = -1;
    int32_t surface = -1;
    Band band = Band::Grass;
    enum class State : uint8_t { Empty, Stored } state = State::Empty;
};

// Adds to out[k] the number of y in [p, q] of depth class k below the surface S.
void addClassCounts(int32_t p, int32_t q, int32_t surface, uint32_t out[3]) {
    if (p > q)
        return;
    const auto overlap = [&](int32_t a, int32_t b) { return std::max(0, std::min(q, b) - std::max(p, a) + 1); };
    out[0] += static_cast<uint32_t>(overlap(surface, surface));
    out[1] += static_cast<uint32_t>(overlap(surface - 2, surface - 1));
    out[2] += static_cast<uint32_t>(std::max(0, std::min(q, surface - 3) - p + 1));
}

} // namespace

TerrainCoarseColumn buildTerrainCoarseColumn(const TerrainDesc& desc, int32_t columnX, int32_t columnZ,
                                             uint32_t levels) {
    constexpr int32_t kChunkColumns = 256;
    const int32_t s = int32_t{1} << (2 * levels); // voxels per coarse voxel
    const int32_t blocksPerAxis = kChunkColumns / s;
    const Box region{desc.minCorner, desc.maxExclusive};
    // y of cell 0: the region's bottom rounded down to a chunk boundary (a multiple of every cell size).
    const int32_t yBase = region.lo.y - (((region.lo.y % kChunkColumns) + kChunkColumns) % kChunkColumns);

    TerrainCoarseColumn out;
    out.levels = levels;
    out.blocks = blocksPerAxis;
    out.cellY0 = yBase / s;
    out.start.assign(static_cast<std::size_t>(blocksPerAxis) * static_cast<std::size_t>(blocksPerAxis) + 1, 0);
    out.material.assign(static_cast<std::size_t>(blocksPerAxis) * static_cast<std::size_t>(blocksPerAxis), 0);
    out.normal.assign(out.material.size(), 0);

    const ivec3 wMin(columnX, 0, columnZ);
    const Box win = intersect(region, Box{ivec3(columnX, region.lo.y, columnZ),
                                          ivec3(columnX + kChunkColumns, region.hi.y, columnZ + kChunkColumns)});
    if (win.empty())
        return out;
    TerrainDesc d = desc;
    d.storeNormals = false; // the normal sums below come straight from the heights
    // Heights of the window and of the neighbours of its ring (watertight rule, normals).
    const TerrainHeights heights(desc, win.lo.x - 1, win.lo.z - 1, win.hi.x + 1, win.hi.z + 1);
    std::vector<BlockAccum> accum(out.material.size());

    // The columns of the chunk column and their one-column ring (the exposure of a side face needs
    // the neighbour's range). A ring column outside the region stores nothing.
    const int32_t width = kChunkColumns;
    const int32_t gridX = width + 2;
    std::vector<StoredColumn> grid(static_cast<std::size_t>(gridX) * static_cast<std::size_t>(gridX));
    const auto cell = [&](int32_t x, int32_t z) -> StoredColumn& {
        return grid[static_cast<std::size_t>(z - wMin.z + 1) * static_cast<std::size_t>(gridX) +
                    static_cast<std::size_t>(x - wMin.x + 1)];
    };
    for (int32_t z = std::max(wMin.z - 1, win.lo.z - 1); z <= std::min(wMin.z + width, win.hi.z); ++z) {
        for (int32_t x = std::max(wMin.x - 1, win.lo.x - 1); x <= std::min(wMin.x + width, win.hi.x); ++x) {
            if (x < region.lo.x || x >= region.hi.x || z < region.lo.z || z >= region.hi.z)
                continue; // Empty
            const Column c = describeColumn(d, heights, x, z, region);
            if (c.top < c.low)
                continue;
            StoredColumn& sc = cell(x, z);
            sc.state = StoredColumn::State::Stored;
            sc.low = c.low;
            sc.top = c.top;
            sc.surface = c.surface;
            sc.band = c.band;
        }
    }

    IntervalLevel level;
    level.nx = width;
    level.nz = width;
    level.start.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(width) + 1, 0);
    for (int32_t z = wMin.z; z < wMin.z + width; ++z) {
        for (int32_t x = wMin.x; x < wMin.x + width; ++x) {
            const std::size_t idx = static_cast<std::size_t>(z - wMin.z) * static_cast<std::size_t>(width) +
                                    static_cast<std::size_t>(x - wMin.x);
            level.start[idx] = static_cast<uint32_t>(level.iv.size());
            const StoredColumn& c = cell(x, z);
            if (c.state != StoredColumn::State::Stored)
                continue;
            const int32_t a = region.lo.y + c.low - yBase;
            const int32_t b = region.lo.y + c.top + 1 - yBase;
            level.iv.push_back(YInterval{a, b});
            BlockAccum& acc = accum[static_cast<std::size_t>((z - wMin.z) / s) * static_cast<std::size_t>(blocksPerAxis) +
                                    static_cast<std::size_t>((x - wMin.x) / s)];
            ++acc.band[static_cast<int>(c.band)];
            addClassCounts(c.top, c.top, c.surface, acc.faces); // top face of the top voxel
            addClassCounts(c.low, c.low, c.surface, acc.faces); // bottom face of the lowest
            const int32_t nxs[4] = {x - 1, x + 1, x, x};
            const int32_t nzs[4] = {z, z, z - 1, z + 1};
            for (int k = 0; k < 4; ++k) {
                const StoredColumn& n = cell(nxs[k], nzs[k]);
                if (n.state == StoredColumn::State::Empty) {
                    addClassCounts(c.low, c.top, c.surface, acc.faces);
                } else {
                    addClassCounts(c.low, std::min(c.top, n.low - 1), c.surface, acc.faces);
                    addClassCounts(std::max(c.low, n.top + 1), c.top, c.surface, acc.faces);
                }
            }
            if (desc.storeNormals) {
                const float dhdx = 0.5f * (heights.at(x + 1, z) - heights.at(x - 1, z));
                const float dhdz = 0.5f * (heights.at(x, z + 1) - heights.at(x, z - 1));
                const vec3 n = normalize(vec3(-dhdx, 1.0f, -dhdz));
                acc.nx += n.x;
                acc.ny += n.y;
                acc.nz += n.z;
            }
        }
    }
    level.start.back() = static_cast<uint32_t>(level.iv.size());

    IntervalLevel next;
    for (uint32_t i = 0; i < 2 * levels; ++i) {
        halveIntervals(level, next);
        std::swap(level, next);
    }
    // Exact-size copies: the level vectors were reused from the 65536-column level (their capacity is
    // large) and a product stays in the source's cache.
    out.start.assign(level.start.begin(), level.start.end());
    out.runs.assign(level.iv.begin(), level.iv.end());

    // A coarse voxel holds one material, so the blend of the block's classes is spread over its
    // coarse voxels by an ordered dither (2 x 2 Bayer in x, z): each LOD group (2 x 2 x 2 coarse
    // voxels) then blends to the block's face-weighted mix, as the exact cell does.
    static constexpr float kBayer[4] = {0.125f, 0.625f, 0.875f, 0.375f};
    for (int32_t bz = 0; bz < blocksPerAxis; ++bz) {
        for (int32_t bx = 0; bx < blocksPerAxis; ++bx) {
            const std::size_t idx = static_cast<std::size_t>(bz) * static_cast<std::size_t>(blocksPerAxis) + static_cast<std::size_t>(bx);
            if (out.start[idx] == out.start[idx + 1])
                continue;
            const BlockAccum& acc = accum[idx];
            // The band most columns of the block are in (ties: grass, sand, snow order).
            int band = 0;
            for (int k = 1; k < 3; ++k)
                if (acc.band[k] > acc.band[band])
                    band = k;
            const uint16_t mats[3] = {terrainMaterial(static_cast<Band>(band), 0),
                                      terrainMaterial(static_cast<Band>(band), 1),
                                      terrainMaterial(static_cast<Band>(band), 3)};
            const float total = static_cast<float>(acc.faces[0] + acc.faces[1] + acc.faces[2]);
            const float cut0 = total > 0.0f ? static_cast<float>(acc.faces[0]) / total : 1.0f;
            const float cut1 = total > 0.0f ? cut0 + static_cast<float>(acc.faces[1]) / total : 1.0f;
            const vec3 sum(acc.nx, acc.ny, acc.nz);
            if (desc.storeNormals && dot(sum, sum) > 1e-12f)
                out.normal[idx] = voxel::encodeNormal(normalize(sum));
            // The column origin is a multiple of 256, so block parity is the chunk-local coarse parity.
            const float u = kBayer[(bx & 1) | ((bz & 1) << 1)];
            out.material[idx] = u < cut0 ? mats[0] : (u < cut1 ? mats[1] : mats[2]);
        }
    }
    return out;
}

void writeTerrainCoarse(VoxelTree& coarse, const TerrainCoarseColumn& column, ivec3 chunkMin, ivec3 localMin,
                        ivec3 localMax) {
    const int32_t blocks = column.blocks;
    if (blocks == 0)
        return;
    const int32_t s = int32_t{1} << (2 * column.levels);
    const int32_t chunkCellY = chunkMin.y / s;
    for (int32_t bz = std::max(localMin.z, 0); bz < std::min(localMax.z, blocks); ++bz) {
        for (int32_t bx = std::max(localMin.x, 0); bx < std::min(localMax.x, blocks); ++bx) {
            const std::size_t idx = static_cast<std::size_t>(bz) * static_cast<std::size_t>(blocks) + static_cast<std::size_t>(bx);
            for (uint32_t k = column.start[idx]; k < column.start[idx + 1]; ++k) {
                const int32_t y0 = std::max(column.cellY0 + column.runs[k].a - chunkCellY, localMin.y);
                const int32_t y1 = std::min(column.cellY0 + column.runs[k].b - chunkCellY, localMax.y);
                if (y0 >= y1)
                    continue;
                coarse.fillBox(ivec3(bx, y0, bz), ivec3(bx + 1, y1, bz + 1),
                               VoxelAttr{column.material[idx], column.normal[idx]});
            }
        }
    }
}

void generateTerrainCoarse(VoxelTree& coarse, const TerrainDesc& desc, ivec3 chunkMin, uint32_t levels,
                           ivec3 localMin, ivec3 localMax) {
    const TerrainCoarseColumn column = buildTerrainCoarseColumn(desc, chunkMin.x, chunkMin.z, levels);
    writeTerrainCoarse(coarse, column, chunkMin, localMin, localMax);
}

bool terrainWindowEmpty(const TerrainDesc& desc, ivec3 windowMin, ivec3 windowMax, const TerrainHeights& field) {
    const Box region{desc.minCorner, desc.maxExclusive};
    const Box win = intersect(region, Box{windowMin, windowMax});
    if (win.empty())
        return true;
    // The columns of the window and their one-column border (watertight neighbours) must be in
    // the field; a window it does not cover is not judged.
    if (!field.covers(win.lo.x, win.lo.z, win.hi.x, win.hi.z))
        return false;
    // Largest height of the window's columns, smallest of them with their border. Both bounds are
    // monotone in the heights (surfaceOf, describeColumn), so they bound every stored voxel.
    float hMax = std::numeric_limits<float>::lowest();
    float hMinBorder = std::numeric_limits<float>::max();
    for (int32_t z = win.lo.z - 1; z <= win.hi.z; ++z)
        for (int32_t x = win.lo.x - 1; x <= win.hi.x; ++x) {
            const float h = clampHeight(field.at(x, z));
            hMinBorder = std::min(hMinBorder, h);
            if (x >= win.lo.x && x < win.hi.x && z >= win.lo.z && z < win.hi.z)
                hMax = std::max(hMax, h);
        }
    const int32_t regionTop = region.hi.y - region.lo.y - 1;
    // Local y (region.lo.y = minCorner.y) of the highest and the lowest voxel any column stores.
    const int32_t topMax = std::min(surfaceOf(hMax), regionTop);
    int32_t lowMin = 0;
    if (desc.shell != 0) {
        const int32_t shell = static_cast<int32_t>(desc.shell);
        lowMin = std::max(0, std::min(surfaceOf(hMinBorder), regionTop) + 1 - shell);
    }
    if (lowMin > topMax)
        return true;
    const int32_t wLo = win.lo.y - region.lo.y;
    const int32_t wHi = win.hi.y - region.lo.y;
    return topMax < wLo || lowMin >= wHi;
}

bool terrainStoredRange(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                        int32_t& lowY, int32_t& highY) {
    const Box region{desc.minCorner, desc.maxExclusive};
    if (region.empty())
        return false;
    const Box cols = intersect(region, Box{ivec3(x0, region.lo.y, z0), ivec3(x1, region.hi.y, z1)});
    if (cols.lo.x >= cols.hi.x || cols.lo.z >= cols.hi.z)
        return false;
    const TerrainHeights field(desc, cols.lo.x, cols.lo.z, cols.hi.x, cols.hi.z);
    int32_t low = std::numeric_limits<int32_t>::max();
    int32_t high = std::numeric_limits<int32_t>::min();
    bool any = false;
    for (int32_t z = cols.lo.z; z < cols.hi.z; ++z) {
        for (int32_t x = cols.lo.x; x < cols.hi.x; ++x) {
            const Column c = describeColumn(desc, field, x, z, region);
            if (c.top < c.low)
                continue; // stores nothing
            any = true;
            low = std::min(low, region.lo.y + c.low);
            high = std::max(high, region.lo.y + c.top);
        }
    }
    if (!any)
        return false;
    lowY = low;
    highY = high;
    return true;
}

bool terrainContentBound(const TerrainDesc& desc, int32_t x0, int32_t z0, int32_t x1, int32_t z1,
                         int32_t& lowY, int32_t& highY) {
    const Box region{desc.minCorner, desc.maxExclusive};
    if (region.empty())
        return false;
    const int32_t cx0 = std::max(x0, region.lo.x);
    const int32_t cx1 = std::min(x1, region.hi.x);
    const int32_t cz0 = std::max(z0, region.lo.z);
    const int32_t cz1 = std::min(z1, region.hi.z);
    if (cx0 >= cx1 || cz0 >= cz1)
        return false;
    const int32_t regionTop = region.hi.y - region.lo.y - 1;
    if (!(desc.wavelength > 0.0f)) { // no usable bound: the whole region
        lowY = region.lo.y;
        highY = region.hi.y - 1;
        return true;
    }

    // Heights are sampled on a grid of step kBoundStep over the box grown by one column (the
    // watertight neighbours). Every column of the box lies within kBoundStep / sqrt(2) of a
    // sample, so the true clamped height is within Lipschitz * kBoundStep / sqrt(2) of the
    // nearest sample. The +1 voxel covers float rounding of the evaluation.
    const float lipschitz = std::fabs(desc.amplitude) * fbmLipschitz(desc.octaves) / desc.wavelength;
    const int32_t ax = cx0 - 1;
    const int32_t az = cz0 - 1;
    const int32_t nx = (cx1 + 1 - ax + kBoundStep - 1) / kBoundStep + 1;
    const int32_t nz = (cz1 + 1 - az + kBoundStep - 1) / kBoundStep + 1;
    float minSample = std::numeric_limits<float>::max();
    float maxSample = std::numeric_limits<float>::lowest();
    for (int32_t iz = 0; iz < nz; ++iz) {
        for (int32_t ix = 0; ix < nx; ++ix) {
            const float h = clampHeight(terrainHeight(desc, ax + ix * kBoundStep, az + iz * kBoundStep));
            minSample = std::min(minSample, h);
            maxSample = std::max(maxSample, h);
        }
    }
    const float margin = lipschitz * (static_cast<float>(kBoundStep) * 0.70710678f) + 1.0f;
    const float hLow = minSample - margin;
    const float hHigh = maxSample + margin;

    // Stored voxels lie at or below the top, and at or above the lowest column's shell bottom
    // (or 0; see describeColumn). Both bounds are monotone in the heights, so the box's
    // lowest / highest heights give conservative ends.
    const int32_t topBound = std::min(surfaceOf(hHigh), regionTop);
    if (topBound < 0)
        return false;
    int32_t lowBound = 0;
    if (desc.shell != 0) {
        const int32_t shell = static_cast<int32_t>(desc.shell);
        lowBound = std::max(0, std::min(surfaceOf(hLow), regionTop) + 1 - shell);
    }
    lowY = region.lo.y + std::min(lowBound, topBound);
    highY = region.lo.y + topBound;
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
