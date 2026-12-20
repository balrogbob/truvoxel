#pragma once
// Material table and palettes for imported content (M13).
//
// The renderer's material table (render/gpu_types.hpp GpuMaterial, kMaxMaterials entries,
// indexed by VoxelAttr::material) is shared by the built-in materials (world::Material ids,
// render/voxel_scene.hpp defaultMaterials) and every imported model. MaterialTable owns it on
// the CPU: ids [0, reserved) are the built-in ones, set with set(); imports call intern(),
// which hands out ids from `reserved` upwards and reuses an id whose material is bitwise
// equal. When the table is full, intern() returns the closest interned material instead
// (see intern) and counts it in fullHits(), so imports degrade instead of failing.
// Not thread-safe. Intern everything before the renderer uploads entries() (and before a
// World copies its LOD materials): an id interned later is unknown to both until the table is
// uploaded again. Callers pass sanitized values (finite, emission >= 0, roughness and metallic
// in [0, 1]); the table stores what it is given.
//
// Material fields used by import (M13): albedo (linear), emission (linear radiance),
// roughness, metallic, transmission and ior (M13b: set() and intern() copy MaterialInfo's
// transmission and ior into the GpuMaterial entry, which the renderer reads; the entry's
// padding is zeroed).
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "render/gpu_types.hpp"

namespace tv::content {

// Ids below this are built-in (world::Material, render/voxel_scene.hpp defaultMaterials);
// imports start here. The app's MaterialTable uses it as `reserved`.
inline constexpr uint32_t kFirstImportedMaterial = 16;

struct Rgb8 {
    uint8_t r = 0, g = 0, b = 0;
    constexpr bool operator==(const Rgb8&) const = default;
};

// sRGB transfer (IEC 61966-2-1): c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055)^2.4 for
// c = v / 255, computed in double, rounded to float.
float srgbToLinear(uint8_t v);
// Inverse: clamp x to [0, 1], encode (x <= 0.0031308 ? 12.92 x : 1.055 x^(1/2.4) - 0.055),
// round(255 * e) (half away from zero), in double.
uint8_t linearToSrgb8(float x);

// Median-cut palette of at most maxColours (>= 1) colours. Deterministic:
//   boxes = [all colours] (duplicates count as weight; an empty input gives an empty result)
//   while boxes.size() < maxColours:
//     pick the box with the largest sum of squared distances to the box mean among boxes
//     holding at least 2 distinct colours (ties: the earliest box). The sum is computed in
//     double over distinct colours weighted by their counts, so exact ties are as that
//     double comparison sees them;
//     none: stop.
//     split it along the channel with the largest range (max - min; ties r, then g, then b):
//     sort its colours by (that channel, r, g, b), split at n / 2 (the lower half keeps
//     floor(n / 2) colours, at least 1, and the split never cuts a run of equal colours if
//     another cut point exists: move it to the nearest run boundary, preferring the lower
//     one); the halves replace the box (lower half in its place, upper half appended).
//   result = each box's mean, rounded per channel (half up), then sorted by (r, g, b) and
//   with duplicates removed.
std::vector<Rgb8> medianCut(std::span<const Rgb8> colours, uint32_t maxColours);

// Index of the colour in `palette` (non-empty) nearest to c: smallest squared distance over
// r, g, b as integers; ties: the lowest index.
uint32_t nearestColour(std::span<const Rgb8> palette, Rgb8 c);

struct MaterialInfo {
    float transmission = 0.0f; // glTF KHR_materials_transmission / .vox _glass; >= 0.5 is glass (M13b)
    float ior = 1.5f;
};

class MaterialTable {
public:
    // `reserved` (1 .. kMaxMaterials) ids are kept for built-in materials. Entry 0 is never
    // used by voxels (VoxelAttr::material 0 is reserved). All entries start zeroed.
    explicit MaterialTable(uint32_t reserved);

    // Sets a built-in entry (id < reserved, asserted).
    void set(uint16_t id, const GpuMaterial& m, const MaterialInfo& info = {});
    // Returns an id whose entry equals m bitwise (every float of GpuMaterial and both fields of
    // info compared by bits) among the interned ids [reserved, size()); otherwise appends m at
    // size() and returns it. When size() == kMaxMaterials: returns the interned id minimizing
    // |albedo - m.albedo|^2 + |emission - m.emission|^2 (sum of squares in float, in this
    // order: albedo x, y, z, then emission x, y, z; ties: the lowest id) and increments
    // fullHits(); with no interned id at all (reserved == kMaxMaterials) returns 1.
    uint16_t intern(const GpuMaterial& m, const MaterialInfo& info = {});

    uint32_t reserved() const { return m_reserved; }
    uint32_t size() const { return m_size; }        // next free id (reserved .. kMaxMaterials)
    uint64_t fullHits() const { return m_fullHits; }
    // All kMaxMaterials entries (unused ones zero): what the renderer uploads.
    std::span<const GpuMaterial, kMaxMaterials> entries() const;
    std::span<GpuMaterial, kMaxMaterials> entries();
    const MaterialInfo& info(uint16_t id) const;

private:
    uint32_t m_reserved = 1;
    uint32_t m_size = 1;
    uint64_t m_fullHits = 0;
    std::vector<GpuMaterial> m_entries; // kMaxMaterials
    std::vector<MaterialInfo> m_info;   // kMaxMaterials
};

} // namespace tv::content
