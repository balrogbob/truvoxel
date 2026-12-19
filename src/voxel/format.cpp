#include "voxel/format.hpp"

#include <cmath>
#include <cstdint>

namespace tv::voxel {

namespace {

// Returns +1 for v >= 0 (so sign(0) = +1), -1 otherwise.
float signNonNeg(float v) {
    return v >= 0.0f ? 1.0f : -1.0f;
}

float clampUnit(float v) {
    return v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
}

// Maps a component in [-1,1] to an 8-bit code in [1,255].
uint32_t quantize(float v) {
    const float scaled = std::round(clampUnit(v) * 127.0f);
    return static_cast<uint32_t>(static_cast<int32_t>(scaled) + 128);
}

float dequantize(uint32_t code) {
    return (static_cast<float>(code) - 128.0f) / 127.0f;
}

} // namespace

uint16_t encodeNormal(vec3 n) {
    const bool finite = std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z);
    const float largest = std::fmax(std::fabs(n.x), std::fmax(std::fabs(n.y), std::fabs(n.z)));
    if (!finite || !(largest > 0.0f)) {
        // Zero or non-finite input: encode the +Z axis instead.
        return encodeNormal(vec3(0.0f, 0.0f, 1.0f));
    }

    // Scale by the largest component first so the L1 norm cannot overflow.
    const vec3 s = n / largest;
    const float l1 = std::fabs(s.x) + std::fabs(s.y) + std::fabs(s.z);
    float x = s.x / l1;
    float y = s.y / l1;
    const float z = s.z / l1;

    if (z < 0.0f) {
        // Fold the lower hemisphere onto the corners of the square.
        const float fx = (1.0f - std::fabs(y)) * signNonNeg(x);
        const float fy = (1.0f - std::fabs(x)) * signNonNeg(y);
        x = fx;
        y = fy;
    }

    const uint32_t u = quantize(x);
    const uint32_t v = quantize(y);
    return static_cast<uint16_t>(u | (v << 8));
}

vec3 decodeNormal(uint16_t e) {
    if (e == 0)
        return vec3(0.0f, 0.0f, 0.0f);

    const uint32_t u = static_cast<uint32_t>(e) & 0xFFu;
    const uint32_t v = (static_cast<uint32_t>(e) >> 8) & 0xFFu;
    float x = clampUnit(dequantize(u));
    float y = clampUnit(dequantize(v));
    float z = 1.0f - std::fabs(x) - std::fabs(y);

    if (z < 0.0f) {
        // Unfold the lower hemisphere.
        const float ux = (1.0f - std::fabs(y)) * signNonNeg(x);
        const float uy = (1.0f - std::fabs(x)) * signNonNeg(y);
        x = ux;
        y = uy;
    }

    const vec3 n(x, y, z);
    const float len = length(n);
    if (!(len > 0.0f))
        return vec3(0.0f, 0.0f, 1.0f); // unreachable for valid codes; keep the result finite
    return n / len;
}

} // namespace tv::voxel
