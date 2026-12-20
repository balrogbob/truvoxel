// Debug-view names and visibility texel packing declared in render/gpu_types.hpp. The bit
// layout must match the GLSL helpers in shaders/common/gpu_types.glsl.
#include "render/gpu_types.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>

#include "core/log.hpp"

namespace tv {

namespace {

constexpr uint32_t kMaxPackedSteps = 255;
constexpr uint32_t kHitBit = 0x80000000u;

// Object-local voxel coordinates occupy 14 bits (kMaxObjectRootLevel: 4^7 = 16384).
bool inObjectVoxelRange(int32_t c) { return c >= 0 && c < 16384; }

uint32_t floatBits(float value) { return std::bit_cast<uint32_t>(value); }
float bitsFloat(uint32_t bits) { return std::bit_cast<float>(bits); }

} // namespace

static_assert(offsetof(FrameUniforms, lodRecords) == 200);
static_assert(offsetof(FrameUniforms, lodMinCell) == 308);
static_assert(offsetof(FrameUniforms, hasGlass) == 312);
static_assert(offsetof(FrameUniforms, hasSpecular) == 316);
static_assert(offsetof(TaaPush, materials) == 48);
static_assert(offsetof(GpuMaterial, albedo) == 0);
static_assert(offsetof(GpuMaterial, roughness) == 12);
static_assert(offsetof(GpuMaterial, emission) == 16);
static_assert(offsetof(GpuMaterial, metallic) == 28);
static_assert(offsetof(GpuMaterial, transmission) == 32);
static_assert(offsetof(GpuMaterial, ior) == 36);

const char* debugViewName(DebugView view) {
    switch (view) {
    case DebugView::Shaded: return "shaded";
    case DebugView::Normal: return "normal";
    case DebugView::Depth: return "depth";
    case DebugView::Steps: return "steps";
    case DebugView::Material: return "material";
    case DebugView::VoxelId: return "voxel";
    case DebugView::Face: return "face";
    case DebugView::PathTraced: return "path";
    case DebugView::History: return "history";
    case DebugView::Cache: return "cache";
    }
    return "unknown";
}

bool parseDebugView(const char* name, DebugView& out) {
    if (name == nullptr)
        return false;
    for (uint32_t i = 0; i < kDebugViewCount; ++i) {
        const DebugView view = static_cast<DebugView>(i);
        if (std::strcmp(name, debugViewName(view)) == 0) {
            out = view;
            return true;
        }
    }
    return false;
}

uint32_t encodeFace(ivec3 normal) {
    if (normal.x > 0) return 1u;
    if (normal.x < 0) return 2u;
    if (normal.y > 0) return 3u;
    if (normal.y < 0) return 4u;
    if (normal.z > 0) return 5u;
    if (normal.z < 0) return 6u;
    return 0u;
}

ivec3 decodeFace(uint32_t face) {
    if (face == 0u || face > 6u)
        return ivec3(0);
    const int32_t s = (face & 1u) == 1u ? 1 : -1;
    const uint32_t axis = (face - 1u) >> 1;
    if (axis == 0u)
        return ivec3(s, 0, 0);
    if (axis == 1u)
        return ivec3(0, s, 0);
    return ivec3(0, 0, s);
}

VisibilityTexel packVisibility(const DecodedVisibility& v) {
    const uint32_t steps = std::min(v.steps, kMaxPackedSteps) << 23;
    if (!v.hit) {
        return VisibilityTexel{0u, steps, floatBits(std::numeric_limits<float>::infinity()), 0u};
    }
    if (v.instance != 0) {
        // Object hit (M8, gpu_types.hpp): the instance id is spread over the bits the world
        // uses for large coordinates; steps are not stored (tvPackObjectVisibility).
        const uint32_t i = v.instance;
        TV_ASSERT(i >= 1 && i <= kMaxObjectSlots, "instance=%u max=%u", i, kMaxObjectSlots);
        TV_ASSERT(inObjectVoxelRange(v.voxel.x) && inObjectVoxelRange(v.voxel.y) &&
                      inObjectVoxelRange(v.voxel.z),
                  "object voxel (%d,%d,%d) outside [0, 16384)", v.voxel.x, v.voxel.y, v.voxel.z);
        const uint32_t vx = static_cast<uint32_t>(v.voxel.x) & 0x3FFFu;
        const uint32_t vy = static_cast<uint32_t>(v.voxel.y) & 0x3FFFu;
        const uint32_t vz = static_cast<uint32_t>(v.voxel.z) & 0x3FFFu;
        VisibilityTexel texel{};
        texel.x = vx | (((i >> 8) & 3u) << 14) | (vy << 16) | (((i >> 10) & 3u) << 30);
        texel.y = vz | (((i >> 12) & 3u) << 14) | (kVisObjectFace << 16) |
                  (encodeFace(v.normal) << 19) | ((i & 255u) << 23) | kHitBit;
        texel.z = floatBits(v.t);
        texel.w = static_cast<uint32_t>(v.material) | (static_cast<uint32_t>(v.storedNormal) << 16);
        return texel;
    }
    const uint32_t lod = (v.lodLevel & 15u) << 19;
    const uint32_t vx = static_cast<uint32_t>(v.voxel.x) & 0xFFFFu;
    const uint32_t vy = static_cast<uint32_t>(v.voxel.y) & 0xFFFFu;
    const uint32_t vz = static_cast<uint32_t>(v.voxel.z) & 0xFFFFu;
    VisibilityTexel texel{};
    texel.x = vx | (vy << 16);
    texel.y = vz | (encodeFace(v.normal) << 16) | lod | steps | kHitBit;
    texel.z = floatBits(v.t);
    // Surface id (pt_common.hpp, Surface): the LodRecord index for a LOD cell, else the attr.
    texel.w = v.lodLevel > 0
                  ? v.lodRecord
                  : static_cast<uint32_t>(v.material) | (static_cast<uint32_t>(v.storedNormal) << 16);
    return texel;
}

DecodedVisibility unpackVisibility(const VisibilityTexel& texel) {
    DecodedVisibility v;
    v.hit = (texel.y & kHitBit) != 0u;
    if (v.hit && ((texel.y >> 16) & 7u) == kVisObjectFace) {
        // Object hit (tvVisIsObject): object-local voxel and face, instance spread over bits.
        v.instance = ((texel.y >> 23) & 255u) | (((texel.x >> 14) & 3u) << 8) |
                     (((texel.x >> 30) & 3u) << 10) | (((texel.y >> 14) & 3u) << 12);
        v.voxel = ivec3(static_cast<int32_t>(texel.x & 0x3FFFu),
                        static_cast<int32_t>((texel.x >> 16) & 0x3FFFu),
                        static_cast<int32_t>(texel.y & 0x3FFFu));
        v.normal = decodeFace((texel.y >> 19) & 7u);
        v.t = bitsFloat(texel.z);
        v.material = static_cast<uint16_t>(texel.w & 0xFFFFu);
        v.storedNormal = static_cast<uint16_t>(texel.w >> 16);
        return v;
    }
    v.voxel = ivec3(static_cast<int32_t>(texel.x & 0xFFFFu), static_cast<int32_t>(texel.x >> 16),
                    static_cast<int32_t>(texel.y & 0xFFFFu));
    v.normal = decodeFace((texel.y >> 16) & 7u);
    v.lodLevel = (texel.y >> 19) & 15u;
    v.steps = (texel.y >> 23) & 255u;
    v.t = bitsFloat(texel.z);
    if (v.lodLevel > 0) {
        v.lodRecord = texel.w;
    } else {
        v.material = static_cast<uint16_t>(texel.w & 0xFFFFu);
        v.storedNormal = static_cast<uint16_t>(texel.w >> 16);
    }
    return v;
}

} // namespace tv
