#include "world/noise.hpp"

#include <algorithm>
#include <cmath>

namespace tv::world {
namespace {

constexpr float kTwoToMinus32 = 1.0f / 4294967296.0f;
// Unit-length 2D gradients peak near 1/sqrt(2); this brings the typical range to [-1, 1].
constexpr float kGradScale2 = 1.4142135f;
constexpr float kDiagonal = 0.70710678f;

float clampUnit(float v) {
    return std::clamp(v, -1.0f, 1.0f);
}

// Keeps lattice coordinates within [-2^30, 2^30] so the float->int casts below are defined
// (and the lattice wraps well before int32 overflow). NaN maps to 0.
float clampCoord(float v) {
    if (std::isnan(v))
        return 0.0f;
    return std::clamp(v, -1073741824.0f, 1073741824.0f);
}

// Maps a 32-bit hash to [-1, 1].
float signedFromHash(uint32_t h) {
    return static_cast<float>(h) * (2.0f * kTwoToMinus32) - 1.0f;
}

// Quintic smoothstep: C2-continuous, zero first and second derivative at the lattice points.
float fade(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

float lerp(float a, float b, float t) {
    return a + (b - a) * t;
}

// Next lattice coordinate, wrapping on overflow so extreme inputs stay well defined.
int32_t succ(int32_t c) {
    return static_cast<int32_t>(static_cast<uint32_t>(c) + 1u);
}

// Eight unit directions in 2D.
vec2 gradient2(uint32_t h) {
    constexpr vec2 kDirs[8] = {{1.0f, 0.0f},          {-1.0f, 0.0f},
                               {0.0f, 1.0f},          {0.0f, -1.0f},
                               {kDiagonal, kDiagonal}, {-kDiagonal, kDiagonal},
                               {kDiagonal, -kDiagonal}, {-kDiagonal, -kDiagonal}};
    return kDirs[h & 7u];
}

// The twelve cube-edge directions in 3D (Perlin's gradient set).
vec3 gradient3(uint32_t h) {
    constexpr vec3 kEdges[12] = {{1.0f, 1.0f, 0.0f},  {-1.0f, 1.0f, 0.0f},  {1.0f, -1.0f, 0.0f},
                                 {-1.0f, -1.0f, 0.0f}, {1.0f, 0.0f, 1.0f},  {-1.0f, 0.0f, 1.0f},
                                 {1.0f, 0.0f, -1.0f},  {-1.0f, 0.0f, -1.0f}, {0.0f, 1.0f, 1.0f},
                                 {0.0f, -1.0f, 1.0f},  {0.0f, 1.0f, -1.0f}, {0.0f, -1.0f, -1.0f}};
    return kEdges[h % 12u];
}

} // namespace

uint32_t hash32(uint32_t x) {
    // lowbias32 integer avalanche (Chris Wellons' prospector search result).
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

uint32_t hash3(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    uint32_t h = hash32(seed ^ 0x9e3779b9u);
    h = hash32(h ^ static_cast<uint32_t>(x));
    h = hash32(h ^ static_cast<uint32_t>(y));
    h = hash32(h ^ static_cast<uint32_t>(z));
    return h;
}

float valueNoise2(vec2 p, uint32_t seed) {
    p.x = clampCoord(p.x);
    p.y = clampCoord(p.y);
    const float fx = std::floor(p.x);
    const float fy = std::floor(p.y);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iy = static_cast<int32_t>(fy);
    const float u = fade(p.x - fx);
    const float v = fade(p.y - fy);

    const float v00 = signedFromHash(hash3(ix, iy, 0, seed));
    const float v10 = signedFromHash(hash3(succ(ix), iy, 0, seed));
    const float v01 = signedFromHash(hash3(ix, succ(iy), 0, seed));
    const float v11 = signedFromHash(hash3(succ(ix), succ(iy), 0, seed));
    return clampUnit(lerp(lerp(v00, v10, u), lerp(v01, v11, u), v));
}

float gradientNoise2(vec2 p, uint32_t seed) {
    p.x = clampCoord(p.x);
    p.y = clampCoord(p.y);
    const float fx = std::floor(p.x);
    const float fy = std::floor(p.y);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iy = static_cast<int32_t>(fy);
    const float dx = p.x - fx;
    const float dy = p.y - fy;

    // Dot product of the lattice point's gradient with the offset from that lattice point.
    auto corner = [seed](int32_t cx, int32_t cy, float ox, float oy) {
        const vec2 g = gradient2(hash3(cx, cy, 0, seed));
        return g.x * ox + g.y * oy;
    };
    const float n00 = corner(ix, iy, dx, dy);
    const float n10 = corner(succ(ix), iy, dx - 1.0f, dy);
    const float n01 = corner(ix, succ(iy), dx, dy - 1.0f);
    const float n11 = corner(succ(ix), succ(iy), dx - 1.0f, dy - 1.0f);

    const float u = fade(dx);
    const float v = fade(dy);
    return clampUnit(kGradScale2 * lerp(lerp(n00, n10, u), lerp(n01, n11, u), v));
}

float gradientNoise3(vec3 p, uint32_t seed) {
    p.x = clampCoord(p.x);
    p.y = clampCoord(p.y);
    p.z = clampCoord(p.z);
    const float fx = std::floor(p.x);
    const float fy = std::floor(p.y);
    const float fz = std::floor(p.z);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iy = static_cast<int32_t>(fy);
    const int32_t iz = static_cast<int32_t>(fz);
    const float dx = p.x - fx;
    const float dy = p.y - fy;
    const float dz = p.z - fz;

    auto corner = [seed](int32_t cx, int32_t cy, int32_t cz, float ox, float oy, float oz) {
        const vec3 g = gradient3(hash3(cx, cy, cz, seed));
        return g.x * ox + g.y * oy + g.z * oz;
    };
    const int32_t ix1 = succ(ix);
    const int32_t iy1 = succ(iy);
    const int32_t iz1 = succ(iz);

    const float n000 = corner(ix, iy, iz, dx, dy, dz);
    const float n100 = corner(ix1, iy, iz, dx - 1.0f, dy, dz);
    const float n010 = corner(ix, iy1, iz, dx, dy - 1.0f, dz);
    const float n110 = corner(ix1, iy1, iz, dx - 1.0f, dy - 1.0f, dz);
    const float n001 = corner(ix, iy, iz1, dx, dy, dz - 1.0f);
    const float n101 = corner(ix1, iy, iz1, dx - 1.0f, dy, dz - 1.0f);
    const float n011 = corner(ix, iy1, iz1, dx, dy - 1.0f, dz - 1.0f);
    const float n111 = corner(ix1, iy1, iz1, dx - 1.0f, dy - 1.0f, dz - 1.0f);

    const float u = fade(dx);
    const float v = fade(dy);
    const float w = fade(dz);
    const float x00 = lerp(n000, n100, u);
    const float x10 = lerp(n010, n110, u);
    const float x01 = lerp(n001, n101, u);
    const float x11 = lerp(n011, n111, u);
    return clampUnit(lerp(lerp(x00, x10, v), lerp(x01, x11, v), w));
}

float fbm2(vec2 p, uint32_t octaves, uint32_t seed, float lacunarity, float gain) {
    float sum = 0.0f;
    float norm = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    for (uint32_t i = 0; i < octaves; ++i) {
        sum += amplitude * gradientNoise2(p * frequency, seed ^ hash32(i));
        norm += amplitude;
        amplitude *= gain;
        frequency *= lacunarity;
    }
    return norm > 0.0f ? clampUnit(sum / norm) : 0.0f;
}

float fbm3(vec3 p, uint32_t octaves, uint32_t seed, float lacunarity, float gain) {
    float sum = 0.0f;
    float norm = 0.0f;
    float amplitude = 1.0f;
    float frequency = 1.0f;
    for (uint32_t i = 0; i < octaves; ++i) {
        sum += amplitude * gradientNoise3(p * frequency, seed ^ hash32(i));
        norm += amplitude;
        amplitude *= gain;
        frequency *= lacunarity;
    }
    return norm > 0.0f ? clampUnit(sum / norm) : 0.0f;
}

} // namespace tv::world
