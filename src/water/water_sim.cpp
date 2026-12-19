// Virtual-pipe shallow-water simulation (water/water_sim.hpp, docs/PLAN.md §6.4).
#include "water/water_sim.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>

namespace tv::water {
namespace {

// Floor of v to a multiple of 4 (brick origin).
int32_t floorToBrick(int32_t v) {
    int32_t r = v % 4;
    if (r < 0)
        r += 4;
    return v - r;
}

size_t cellIndex(uint32_t i, uint32_t k, uint32_t width) {
    return size_t(i) + size_t(width) * k;
}

// The highest solid voxel y in [lo, hi) of the column at world (x, z); lo - 1 if none.
// Reads one 4-voxel brick per step down the column.
int32_t highestSolid(const voxel::World& world, int32_t x, int32_t z, int32_t lo, int32_t hi) {
    if (hi <= lo)
        return lo - 1;
    const int32_t bx = floorToBrick(x);
    const int32_t bz = floorToBrick(z);
    const int32_t xb = x - bx;
    const int32_t zb = z - bz;
    const int32_t yTop = floorToBrick(hi - 1);
    const int32_t yBot = floorToBrick(lo);
    for (int32_t by = yTop; by >= yBot; by -= 4) {
        const uint64_t mask = world.readBrick(ivec3{bx, by, bz});
        if (mask == 0)
            continue;
        const int32_t lyHi = std::min(3, hi - 1 - by);
        const int32_t lyLo = std::max(0, lo - by);
        for (int32_t ly = lyHi; ly >= lyLo; --ly) {
            const uint32_t bit = uint32_t(xb + 4 * ly + 16 * zb);
            if (((mask >> bit) & 1u) != 0)
                return by + ly;
        }
    }
    return lo - 1;
}

} // namespace

WaterSim::WaterSim(ivec2 originXZ, uint32_t cellsX, uint32_t cellsZ, const WaterSettings& settings)
    : m_origin(originXZ), m_width(cellsX), m_depthCells(cellsZ), m_settings(settings) {
    assert(cellsX >= 1 && cellsX <= 1024 && cellsZ >= 1 && cellsZ <= 1024);
    const size_t n = size_t(cellsX) * cellsZ;
    m_ground.assign(n, 0.0f);
    m_depth.assign(n, 0.0f);
    m_load.assign(n, 0.0f);
    m_fluxL.assign(n, 0.0f);
    m_fluxR.assign(n, 0.0f);
    m_fluxD.assign(n, 0.0f);
    m_fluxU.assign(n, 0.0f);
    m_scratch.assign(n, 0.0f);
}

uint32_t WaterSim::width() const {
    return m_width;
}

uint32_t WaterSim::depth() const {
    return m_depthCells;
}

uint32_t WaterSim::cellSize() const {
    return 1u << m_settings.cellLog2;
}

ivec2 WaterSim::origin() const {
    return m_origin;
}

const WaterSettings& WaterSim::settings() const {
    return m_settings;
}

void WaterSim::sampleGround(const voxel::World& world, int32_t floorY, int32_t ceilingY) {
    m_floorY = floorY;
    m_ceilingY = ceilingY;
    const int32_t c = int32_t(cellSize());
    for (uint32_t k = 0; k < m_depthCells; ++k) {
        for (uint32_t i = 0; i < m_width; ++i) {
            const int32_t x = m_origin.x + int32_t(i) * c + c / 2;
            const int32_t z = m_origin.y + int32_t(k) * c + c / 2;
            const int32_t top = highestSolid(world, x, z, floorY, ceilingY);
            m_ground[cellIndex(i, k, m_width)] = float(top >= floorY ? top + 1 : floorY);
        }
    }
}

void WaterSim::resampleGround(const voxel::World& world, ivec3 lo, ivec3 hi) {
    const int64_t c = int64_t(cellSize());
    for (uint32_t k = 0; k < m_depthCells; ++k) {
        const int64_t z0 = int64_t(m_origin.y) + int64_t(k) * c;
        if (!(z0 < hi.z && z0 + c > lo.z))
            continue;
        for (uint32_t i = 0; i < m_width; ++i) {
            const int64_t x0 = int64_t(m_origin.x) + int64_t(i) * c;
            if (!(x0 < hi.x && x0 + c > lo.x))
                continue;
            const int32_t x = int32_t(x0) + int32_t(c / 2);
            const int32_t z = int32_t(z0) + int32_t(c / 2);
            const int32_t top = highestSolid(world, x, z, m_floorY, m_ceilingY);
            m_ground[cellIndex(i, k, m_width)] = float(top >= m_floorY ? top + 1 : m_floorY);
        }
    }
}

void WaterSim::setGround(uint32_t i, uint32_t k, float b) {
    m_ground[cellIndex(i, k, m_width)] = b;
}

float WaterSim::ground(uint32_t i, uint32_t k) const {
    return m_ground[cellIndex(i, k, m_width)];
}

float WaterSim::depthAt(uint32_t i, uint32_t k) const {
    return m_depth[cellIndex(i, k, m_width)];
}

float WaterSim::load(uint32_t i, uint32_t k) const {
    return m_load[cellIndex(i, k, m_width)];
}

float WaterSim::level(uint32_t i, uint32_t k) const {
    const size_t idx = cellIndex(i, k, m_width);
    return (m_ground[idx] + m_depth[idx]) + m_load[idx];
}

void WaterSim::setDepth(uint32_t i, uint32_t k, float h) {
    m_depth[cellIndex(i, k, m_width)] = h > 0.0f ? h : 0.0f; // NaN and negatives: 0
}

void WaterSim::fillToLevel(float lvl) {
    for (size_t idx = 0; idx < m_depth.size(); ++idx)
        m_depth[idx] = std::max(0.0f, lvl - m_ground[idx]);
}

bool WaterSim::cellAt(float x, float z, uint32_t& i, uint32_t& k) const {
    const double c = double(cellSize());
    const double fi = std::floor((double(x) - double(m_origin.x)) / c);
    const double fk = std::floor((double(z) - double(m_origin.y)) / c);
    if (!(fi >= 0.0 && fi < double(m_width) && fk >= 0.0 && fk < double(m_depthCells)))
        return false;
    i = uint32_t(fi);
    k = uint32_t(fk);
    return true;
}

void WaterSim::clearLoads() {
    std::fill(m_load.begin(), m_load.end(), 0.0f);
}

void WaterSim::addLoad(uint32_t i, uint32_t k, float thickness) {
    if (!std::isfinite(thickness))
        return;
    m_load[cellIndex(i, k, m_width)] += std::max(thickness, 0.0f);
}

uint32_t WaterSim::step(float dt) {
    assert(dt > 0.0f);
    const uint32_t W = m_width;
    const uint32_t D = m_depthCells;
    const size_t N = size_t(W) * D;
    const float c = float(cellSize());
    const float c2 = c * c;
    const float g = m_settings.gravity;
    const float damping = m_settings.damping;

    float* bed = m_ground.data();
    float* h = m_depth.data();
    const float* ld = m_load.data();
    float* fl = m_fluxL.data();
    float* fr = m_fluxR.data();
    float* fd = m_fluxD.data();
    float* fu = m_fluxU.data();
    float* eta = m_scratch.data();

    // One substep of length sub (the algorithm in water_sim.hpp).
    auto substep = [&](float sub) {
        const float decay = std::max(0.0f, 1.0f - damping * sub);
        const float push = sub * c * g;
        for (size_t idx = 0; idx < N; ++idx)
            eta[idx] = (bed[idx] + h[idx]) + ld[idx];

        // 1 and 2: fluxes of every cell to its four neighbours, then the K scale of its outflows.
        // Both depend only on this cell's own outflows and the start-of-substep levels.
        for (uint32_t k = 0; k < D; ++k) {
            for (uint32_t i = 0; i < W; ++i) {
                const size_t idx = cellIndex(i, k, W);
                const float e = eta[idx];
                if (i > 0)
                    fl[idx] = std::max(0.0f, fl[idx] * decay + push * (e - eta[idx - 1]));
                else
                    fl[idx] = 0.0f;
                if (i + 1 < W)
                    fr[idx] = std::max(0.0f, fr[idx] * decay + push * (e - eta[idx + 1]));
                else
                    fr[idx] = 0.0f;
                if (k > 0)
                    fd[idx] = std::max(0.0f, fd[idx] * decay + push * (e - eta[idx - W]));
                else
                    fd[idx] = 0.0f;
                if (k + 1 < D)
                    fu[idx] = std::max(0.0f, fu[idx] * decay + push * (e - eta[idx + W]));
                else
                    fu[idx] = 0.0f;

                const float sum = fl[idx] + fr[idx] + fd[idx] + fu[idx];
                if (sum > 0.0f) {
                    const float scale = std::min(1.0f, h[idx] * c2 / (sum * sub));
                    fl[idx] *= scale;
                    fr[idx] *= scale;
                    fd[idx] *= scale;
                    fu[idx] *= scale;
                }
            }
        }

        // 3: depths from the neighbours' matching outflows (k then i, closed walls).
        for (uint32_t k = 0; k < D; ++k) {
            for (uint32_t i = 0; i < W; ++i) {
                const size_t idx = cellIndex(i, k, W);
                float in = 0.0f;
                if (i > 0)
                    in += fr[idx - 1];
                if (i + 1 < W)
                    in += fl[idx + 1];
                if (k > 0)
                    in += fu[idx - W];
                if (k + 1 < D)
                    in += fd[idx + W];
                const float out = fl[idx] + fr[idx] + fd[idx] + fu[idx];
                h[idx] = std::max(0.0f, h[idx] + sub * (in - out) / c2);
            }
        }
    };

    // Substep count from the fastest wave (sqrt(g h) at the start of the step).
    const float waveSpeed = std::sqrt(g * maxDepth());
    float count = std::ceil(dt * waveSpeed / (m_settings.maxCfl * c));
    if (!(count >= 1.0f))
        count = 1.0f;
    const float maxSub = float(std::max<uint32_t>(1, m_settings.maxSubsteps));
    if (count > maxSub)
        count = maxSub;
    const uint32_t n = uint32_t(count);
    const float sub = dt / float(n);
    for (uint32_t s = 0; s < n; ++s)
        substep(sub);
    return n;
}

double WaterSim::totalVolume() const {
    double sum = 0.0;
    for (float h : m_depth)
        sum += double(h);
    const double c = double(cellSize());
    return sum * c * c;
}

float WaterSim::maxDepth() const {
    float best = 0.0f;
    for (float h : m_depth)
        best = std::max(best, h);
    return best;
}

float WaterSim::maxDeviation(float restLevel) const {
    float best = 0.0f;
    for (size_t idx = 0; idx < m_depth.size(); ++idx) {
        if (m_depth[idx] < m_settings.minDisplayDepth)
            continue;
        const float eta = (m_ground[idx] + m_depth[idx]) + m_load[idx];
        best = std::max(best, std::fabs(eta - restLevel));
    }
    return best;
}

void WaterSim::surface(voxel::WaterSurface& out) const {
    // The base: the lowest finite bed (0 if none), kept in int range.
    bool anyBed = false;
    float minBed = 0.0f;
    for (float b : m_ground) {
        if (!std::isfinite(b))
            continue;
        minBed = anyBed ? std::min(minBed, b) : b;
        anyBed = true;
    }
    const int32_t baseY = anyBed ? int32_t(std::clamp(std::floor(minBed), -1.0e9f, 1.0e9f)) : 0;

    out.originX = m_origin.x;
    out.originZ = m_origin.y;
    out.width = m_width;
    out.depth = m_depthCells;
    out.cellLog2 = m_settings.cellLog2;
    out.baseY = baseY;
    out.material = m_settings.material;
    out.cells.assign(m_depth.size(), 0u);

    // Clamped in float before the conversion (no overflow, no NaN).
    const auto clampU16 = [](float v) { return uint32_t(std::clamp(v, 0.0f, 65535.0f)); };
    const float base = float(baseY);
    for (size_t idx = 0; idx < m_depth.size(); ++idx) {
        const float h = m_depth[idx];
        const float b = m_ground[idx];
        const float s = m_load[idx];
        // pack(0, 0): no water (also for a NaN or non-finite cell, which is skipped).
        if (!(h >= m_settings.minDisplayDepth) || !std::isfinite(b) || !std::isfinite(h) ||
            !std::isfinite(s))
            continue;
        const float bottom = std::floor(b) - base;
        const float top = std::floor(b + h + s + 0.5f) - base;
        out.cells[idx] = voxel::WaterSurface::pack(clampU16(bottom), clampU16(top));
    }
    out.updateSummary();
}

} // namespace tv::water
