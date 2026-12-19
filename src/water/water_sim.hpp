#pragma once
// Water simulation (M10, docs/PLAN.md §6.4). Library tv_water (links tv_voxel). Units: voxels,
// seconds, volumes in voxel^3.
//
// A virtual-pipe shallow-water model (Mei, Decaudin and Hu 2007) on a grid of square cells of
// side c = 1 << cellLog2 voxels, run on the CPU. Cell (i, k) covers world x in [originX + i*c,
// ...), z in [originZ + k*c, ...) (as voxel::WaterSurface). Per cell:
//   ground b     absolute y of the bed (float; sampleGround / setGround)
//   depth  h     water column height above b (>= 0)
//   load   s     thickness of floating bodies pressing on the column (>= 0; clearLoads /
//                addLoad, set each frame from the bodies, water/buoyancy.hpp)
//   level  eta = b + h + s (the pressure head; "the water level" for buoyancy and display)
//   flux   fL, fR, fD, fU  outflow to the -x, +x, -z, +z neighbours (voxel^3 / s, >= 0)
// Substep of length dt (step() splits its dt into n equal substeps, n = clamp(ceil(dt *
// maxWaveSpeed / (maxCfl * c)), 1, maxSubsteps), maxWaveSpeed = sqrt(gravity * max h)):
//   1. Flux, for each cell and each of its 4 neighbours (none across the grid edge: closed
//      walls, flux 0): f = max(0, f * max(0, 1 - damping * dt) + dt * c * gravity * (eta -
//      eta_neighbour)) (pipe cross-section c^2 over length c).
//   2. Scale: K = min(1, h * c^2 / ((fL + fR + fD + fU) * dt)) (K = 1 if the sum is 0); every
//      outflow of the cell *= K (no cell gives more water than it has).
//   3. Depth: h += dt * (sum of inflows from the neighbours' matching outflows - sum of own
//      outflows) / c^2, then h = max(h, 0) (only rounding can make it negative).
// Every flux leaves one cell and enters another, so the total volume sum(h) * c^2 changes only
// by float rounding (tests: relative drift < 1e-4 over 1000 steps). Cells are processed in
// order k, then i (deterministic).
//
// Display (surface()): cell (i, k) holds water iff h >= minDisplayDepth; then bottom =
// floor(b) and top = floor(b + h + s + 0.5) (the bed's voxel row up to the rounded level
// eta, so a body's load does not dent the drawn surface: under a floating or sunk body the
// water is drawn at the surrounding level and the body itself occludes it), relative to baseY =
// floor(min finite b over the grid) (0 if none); else empty. A cell whose ground, depth or load
// is not finite holds no water (no NaN reaches an integer conversion). The values are clamped
// to [0, 65535] before packing. material = settings.material. updateSummary() is called on the
// result.
#include <cstdint>
#include <vector>

#include "core/math.hpp"
#include "voxel/water_surface.hpp"
#include "voxel/world.hpp"

namespace tv::water {

struct WaterSettings {
    uint32_t cellLog2 = 2;           // cell side 4 voxels (1 cm)
    float gravity = 3924.0f;         // voxels / s^2 (9.81 m/s^2 at 2.5 mm), as physics::kGravity
    float damping = 0.5f;            // flux damping, 1 / s
    float maxCfl = 0.5f;             // substep wave-speed bound (fraction of a cell per substep)
    uint32_t maxSubsteps = 16;
    float minDisplayDepth = 0.5f;    // voxels
    uint16_t material = 6;           // world::kWater
};

class WaterSim {
public:
    // A grid of width x depth cells (each >= 1, <= 1024) at origin (x, z) (a multiple of the
    // cell size), all ground 0, depth 0, load 0, flux 0.
    WaterSim(ivec2 originXZ, uint32_t width, uint32_t depth, const WaterSettings& settings = {});

    uint32_t width() const;
    uint32_t depth() const;
    uint32_t cellSize() const;
    ivec2 origin() const;
    const WaterSettings& settings() const;

    // Ground of every cell from the world: b = 1 + the y of the highest solid voxel of the
    // column through the cell's centre voxel (x = originX + i*c + c/2, z likewise) with y in
    // [floorY, ceilingY); none: b = floorY. Reads the current state (World::readBrick / get).
    void sampleGround(const voxel::World& world, int32_t floorY, int32_t ceilingY);
    // Re-samples (as sampleGround, same floor and ceiling as the last call) the cells whose
    // footprint meets the world box [lo, hi) (after an edit); depths are kept.
    void resampleGround(const voxel::World& world, ivec3 lo, ivec3 hi);
    void setGround(uint32_t i, uint32_t k, float b);

    float ground(uint32_t i, uint32_t k) const;
    float depthAt(uint32_t i, uint32_t k) const;   // h
    float load(uint32_t i, uint32_t k) const;
    float level(uint32_t i, uint32_t k) const;     // b + h + s
    // Stores h, or 0 when h is NaN or negative (h >= 0 afterwards).
    void setDepth(uint32_t i, uint32_t k, float h);
    // h = max(0, level - b) for every cell (s ignored).
    void fillToLevel(float level);
    // The cell containing world (x, z); false outside the grid.
    bool cellAt(float x, float z, uint32_t& i, uint32_t& k) const;

    void clearLoads();
    // Adds a load of `thickness` to the cell. A non-finite thickness is ignored; a negative one
    // adds nothing (the load stays >= 0).
    void addLoad(uint32_t i, uint32_t k, float thickness);

    // Advances by dt (> 0) in substeps (above). Returns the substep count.
    uint32_t step(float dt);

    double totalVolume() const;            // sum(h) * c^2, accumulated in double
    float maxDepth() const;
    // Largest |level - restLevel| over the cells with h >= minDisplayDepth (wave height).
    float maxDeviation(float restLevel) const;

    // Fills the displayed grid (see the top of this file); `out` gets a fresh summary.
    void surface(voxel::WaterSurface& out) const;

private:
    std::vector<float> m_ground, m_depth, m_load, m_fluxL, m_fluxR, m_fluxD, m_fluxU, m_scratch;
    ivec2 m_origin{};
    uint32_t m_width = 0, m_depthCells = 0;
    int32_t m_floorY = 0, m_ceilingY = 0;
    WaterSettings m_settings;
};

} // namespace tv::water
