#pragma once
// Deterministic procedural noise written from scratch (no third-party tables). Output of the
// base noises is in [-1, 1]; same inputs and seed give bit-identical output on every
// platform: integer hashing, no transcendentals, and tv_voxel is built without FP
// contraction (-ffp-contract=off, /fp:precise). Inputs must be finite with |p| < 2^30 per
// component (larger values are clamped). tests/noise_test.cpp pins golden values.
#include <cstdint>

#include "core/math.hpp"

namespace tv::world {

uint32_t hash32(uint32_t x);                      // avalanche integer hash
uint32_t hash3(int32_t x, int32_t y, int32_t z, uint32_t seed);
float valueNoise2(vec2 p, uint32_t seed);          // smooth (quintic) interpolated lattice values
float gradientNoise2(vec2 p, uint32_t seed);       // Perlin-style gradient noise
float gradientNoise3(vec3 p, uint32_t seed);
// Fractal sum: sum_i gain^i * gradientNoise2(p * lacunarity^i, seed ^ hash32(i)), normalized
// by the sum of amplitudes so the result stays in [-1, 1].
float fbm2(vec2 p, uint32_t octaves, uint32_t seed, float lacunarity = 2.0f, float gain = 0.5f);
float fbm3(vec3 p, uint32_t octaves, uint32_t seed, float lacunarity = 2.0f, float gain = 0.5f);

} // namespace tv::world
