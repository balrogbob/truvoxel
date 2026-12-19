#pragma once
// Water surface (M10, docs/PLAN.md §6.4): the displayed form of the water simulation, a grid of
// voxel columns outside the tree. Library tv_voxel; the GPU mirror is
// shaders/common/water_traverse.glsl (operation for operation, `precise`, as object.cpp's
// transforms are), fed by FrameUniforms::water* (render/gpu_types.hpp).
//
// Grid. Cell (i, k), 0 <= i < width, 0 <= k < depth, covers world x in
// [originX + i*c, originX + (i+1)*c) and z in [originZ + k*c, originZ + (k+1)*c), c = 1 <<
// cellLog2. cells[i + width * k] packs bottom (bits 0..15) and top (bits 16..31), both
// relative to baseY: the cell's water is the voxel column y in [baseY + bottom, baseY + top)
// (every voxel of it is water, material `material`, stored normal 0). top <= bottom: no water.
// Water voxels are not in the tree; a solid world voxel in front of water hides it (the scene
// trace takes the nearest hit, the world winning ties).
//
// Ray cast (raycastWater; tvTraceWater on the GPU). Only surfaces seen from the air are hit:
//   - Slab: the box [originX, originX + width*c] x [minY, maxY] x [originZ, originZ + depth*c]
//     (minY/maxY: minY()/maxY() below) is met with the slab test of object.cpp (inclusive,
//     tMax), giving [tEntry, tExit]; no meet: miss.
//   - A 2D DDA (x, z) walks the cells the segment [tEntry, tExit] crosses, in order of t; a cell
//     is entered at t0 (tEntry for the first) and left at t1. Ties between an x and a z
//     boundary step x first.
//   - Side face: entering cell C at t0 through an x (or z) face, with y0 = origin.y + dir.y*t0:
//     a hit if C has water with bottom <= y0 <= top (absolute) and the previous cell (or the
//     outside, for the first cell when the slab was entered through that face with tEntry > 0)
//     does not hold water at y0 (prev empty, or y0 < prevBottom or y0 >= prevTop). The normal
//     is the crossed face's outward normal (-step along that axis).
//   - Top face: when dir.y < 0 and C has water: tTop = (top - origin.y) / dir.y; a hit if
//     t0 <= tTop <= t1 (and not already hit on a side face of C at t0). Above the top at entry
//     (y0 >= top, y0 = origin.y + dir.y * t0, or the first cell entered through the slab's top
//     plane) the top is crossed at t0 or later, so a tTop that rounds below t0 is taken as t0.
//     So a ray that the side test rejects above the top cannot also be rejected by the top
//     test through rounding.
//   - Bottom faces are never hit; a ray starting inside a column (under water) hits nothing
//     in that column and only air-to-water faces after it.
//   - The first hit with 0 <= t <= tMax ends the walk. Hit voxel: the water voxel the hit
//     point lies on, clamped into the column: x, z = floor of the point's coordinate clamped
//     to the cell's range (on an x side face: the cell's first or last voxel x, by the side),
//     y = floor(y) clamped to [bottom, top - 1] (top face: top - 1). attr = {material, 0},
//     lodLevel 0, steps = cells visited.
// Degenerate input: a ray whose origin or direction has a component that is not finite (NaN
// or +-inf) misses; a cells vector shorter than width * depth misses (CPU; the GPU buffer is
// trusted to be sized by its writer). Non-finite tMax gives a miss through the slab test.
// The exact float operations are listed in water_surface.cpp and water_traverse.glsl
// (identical); the traversal check allows its usual epsilon (grazing cases).
//
// Optics (render/pt_common.hpp, "Water"): absorption kWaterAbsorption per voxel of path
// below the surface; transmittance over a segment from p is waterTransmittance below.
#include <cassert>
#include <cstdint>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/raycast.hpp"

namespace tv::voxel {

// Absorption coefficient of water per voxel of path (RGB): about (1.8, 0.7, 0.4) per metre.
inline constexpr float kWaterAbsorptionR = 0.0045f;
inline constexpr float kWaterAbsorptionG = 0.0018f;
inline constexpr float kWaterAbsorptionB = 0.0010f;
inline constexpr float kWaterIor = 1.33f;

struct WaterSurface {
    int32_t originX = 0;
    int32_t originZ = 0;
    uint32_t width = 0;      // 0 = no water
    uint32_t depth = 0;
    uint32_t cellLog2 = 2;
    int32_t baseY = 0;
    uint16_t material = 0;   // water material id (non-zero when width > 0)
    std::vector<uint32_t> cells;   // width * depth

    // bottom and top must be <= 65535 (checked in debug builds; a larger value would wrap).
    static uint32_t pack(uint32_t bottom, uint32_t top) {
        assert(bottom <= 0xFFFFu && top <= 0xFFFFu);
        return (bottom & 0xFFFFu) | (top << 16);
    }
    uint32_t bottom(uint32_t i, uint32_t k) const { return cells[i + width * k] & 0xFFFFu; }
    uint32_t top(uint32_t i, uint32_t k) const { return cells[i + width * k] >> 16; }
    bool empty() const;          // width == 0 or no cell holds water
    int32_t minY() const;        // lowest absolute bottom of a non-empty cell (baseY if empty)
    int32_t maxY() const;        // highest absolute top of a non-empty cell (baseY if empty)
    // Summary cache: updateSummary() scans the cells once and stores summaryEmpty (no wet
    // cell), summaryMinY and summaryMaxY (the values minY()/maxY() give; baseY when empty) and
    // sets summaryValid. While summaryValid, empty()/minY()/maxY() and raycastWater read the
    // cache in O(1); otherwise they scan (O(width * depth)). Whoever changes the cells or the
    // grid after updateSummary() must call it again or set summaryValid = false.
    // WaterSim::surface() calls it.
    void updateSummary();
    bool summaryValid = false;
    bool summaryEmpty = true;
    int32_t summaryMinY = 0;
    int32_t summaryMaxY = 0;
    // The cell containing world (x, z); false outside the grid.
    bool cellAt(float x, float z, uint32_t& i, uint32_t& k) const;
    // Absolute top of the water at world (x, z); false if outside the grid or no water there.
    bool levelAt(float x, float z, float& level) const;
};

// The nearest air-to-water surface hit along the ray with 0 <= t <= tMax (rules above).
RayHit raycastWater(const WaterSurface& water, const Ray& ray, float tMax);

// Transmittance of the segment origin + dir * [0, t] (dir unit) through the water under the
// column at origin: if origin lies in a cell with water and origin.y < its top, the length
// under the surface is L = dir.y > 0 ? min(t, (top - origin.y) / dir.y) : t (t may be
// infinite: then L = infinite for dir.y <= 0, giving 0); the result is exp(-kWaterAbsorption *
// L) per channel. Otherwise (1, 1, 1).
vec3 waterTransmittance(const WaterSurface& water, vec3 origin, vec3 dir, float t);

} // namespace tv::voxel
