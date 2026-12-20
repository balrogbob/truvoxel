#include "content/materials.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>

namespace tv::content {

float srgbToLinear(uint8_t v) {
    const double c = double(v) / 255.0;
    const double l = c <= 0.04045 ? c / 12.92 : std::pow((c + 0.055) / 1.055, 2.4);
    return static_cast<float>(l);
}

uint8_t linearToSrgb8(float x) {
    double c = double(x);
    if (!(c > 0.0)) c = 0.0; // NaN and negatives
    if (c > 1.0) c = 1.0;
    const double e = c <= 0.0031308 ? 12.92 * c : 1.055 * std::pow(c, 1.0 / 2.4) - 0.055;
    const double v = std::floor(255.0 * e + 0.5);
    return static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
}

namespace {

uint8_t channel(Rgb8 c, int k) { return k == 0 ? c.r : (k == 1 ? c.g : c.b); }

// A box holds distinct colours with their counts (duplicates are weight). Splitting at the
// weighted median of a run-sorted list is the same as splitting the list with duplicates, since
// equal colours are always contiguous after sorting and the cut never falls inside a run unless
// no run boundary exists.
struct Entry {
    Rgb8 c;
    uint64_t n = 0;
};
struct Box {
    std::vector<Entry> e;
    uint64_t total = 0;
};

double sse(const Box& b) {
    if (b.total == 0) return 0.0;
    double mean[3] = {0, 0, 0};
    for (const Entry& x : b.e)
        for (int k = 0; k < 3; ++k) mean[k] += double(channel(x.c, k)) * double(x.n);
    for (double& m : mean) m /= double(b.total);
    double s = 0.0;
    for (const Entry& x : b.e)
        for (int k = 0; k < 3; ++k) {
            const double d = channel(x.c, k) - mean[k];
            s += d * d * double(x.n);
        }
    return s;
}

} // namespace

std::vector<Rgb8> medianCut(std::span<const Rgb8> colours, uint32_t maxColours) {
    assert(maxColours >= 1);
    std::vector<Rgb8> result;
    if (colours.empty()) return result;
    // Distinct colours with counts (a 2^24 histogram would be 128 MiB; sort instead).
    std::vector<uint32_t> keys(colours.size());
    for (size_t i = 0; i < colours.size(); ++i)
        keys[i] = (uint32_t(colours[i].r) << 16) | (uint32_t(colours[i].g) << 8) | colours[i].b;
    std::sort(keys.begin(), keys.end());
    std::vector<Box> boxes(1);
    for (size_t i = 0; i < keys.size();) {
        size_t j = i;
        while (j < keys.size() && keys[j] == keys[i]) ++j;
        boxes[0].e.push_back({Rgb8{uint8_t(keys[i] >> 16), uint8_t(keys[i] >> 8), uint8_t(keys[i])}, j - i});
        i = j;
    }
    boxes[0].total = colours.size();
    std::vector<double> boxSse{sse(boxes[0])};
    while (boxes.size() < maxColours) {
        size_t pick = boxes.size();
        double best = -1.0;
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (boxes[i].e.size() < 2) continue;
            if (boxSse[i] > best) {
                best = boxSse[i];
                pick = i;
            }
        }
        if (pick == boxes.size()) break;
        Box& box = boxes[pick];
        int axis = 0;
        int bestRange = -1;
        for (int k = 0; k < 3; ++k) {
            int lo = 255, hi = 0;
            for (const Entry& x : box.e) {
                lo = std::min<int>(lo, channel(x.c, k));
                hi = std::max<int>(hi, channel(x.c, k));
            }
            if (hi - lo > bestRange) {
                bestRange = hi - lo;
                axis = k;
            }
        }
        std::sort(box.e.begin(), box.e.end(), [axis](const Entry& a, const Entry& b) {
            const int ka = channel(a.c, axis), kb = channel(b.c, axis);
            if (ka != kb) return ka < kb;
            if (a.c.r != b.c.r) return a.c.r < b.c.r;
            if (a.c.g != b.c.g) return a.c.g < b.c.g;
            return a.c.b < b.c.b;
        });
        // Weighted positions: run r covers [start_r, start_r + n_r); boundaries are the starts.
        const uint64_t n = box.total;
        const uint64_t cut = std::max<uint64_t>(1, n / 2);
        // Run boundaries strictly inside (0, n) sit at entry indices 1..e.size()-1.
        size_t idx = 0;          // entry index whose start is the chosen boundary
        uint64_t pos = 0;
        size_t inside = 0;       // entry containing position `cut` (pos_inside <= cut < pos + n)
        {
            uint64_t p = 0;
            for (size_t i = 0; i < box.e.size(); ++i) {
                if (p <= cut && cut < p + box.e[i].n) {
                    inside = i;
                    pos = p;
                    break;
                }
                p += box.e[i].n;
            }
        }
        if (pos == cut) {
            idx = inside; // already a boundary (inside >= 1 since cut >= 1)
        } else {
            // Candidates: the start of `inside` (down) and the start of the next entry (up).
            const bool haveDown = inside >= 1;
            const bool haveUp = inside + 1 < box.e.size();
            const uint64_t down = pos, up = pos + box.e[inside].n;
            if (haveDown && haveUp)
                idx = (cut - down <= up - cut) ? inside : inside + 1;
            else if (haveDown)
                idx = inside;
            else
                idx = inside + 1; // haveUp must hold: the box has >= 2 entries
        }
        Box upper;
        upper.e.assign(box.e.begin() + static_cast<std::ptrdiff_t>(idx), box.e.end());
        box.e.resize(idx);
        box.total = 0;
        for (const Entry& x : box.e) box.total += x.n;
        for (const Entry& x : upper.e) upper.total += x.n;
        boxSse[pick] = sse(box);
        boxSse.push_back(sse(upper));
        boxes.push_back(std::move(upper));
    }
    for (const Box& b : boxes) {
        double sum[3] = {0, 0, 0};
        for (const Entry& x : b.e)
            for (int k = 0; k < 3; ++k) sum[k] += double(channel(x.c, k)) * double(x.n);
        const double n = double(b.total);
        auto mean = [&](int k) { return static_cast<uint8_t>(std::floor(sum[k] / n + 0.5)); };
        result.push_back({mean(0), mean(1), mean(2)});
    }
    std::sort(result.begin(), result.end(), [](Rgb8 a, Rgb8 b) {
        if (a.r != b.r) return a.r < b.r;
        if (a.g != b.g) return a.g < b.g;
        return a.b < b.b;
    });
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

uint32_t nearestColour(std::span<const Rgb8> palette, Rgb8 c) {
    assert(!palette.empty());
    uint32_t best = 0;
    int bestD = 1 << 30;
    for (uint32_t i = 0; i < palette.size(); ++i) {
        const int dr = int(palette[i].r) - c.r, dg = int(palette[i].g) - c.g, db = int(palette[i].b) - c.b;
        const int d = dr * dr + dg * dg + db * db;
        if (d < bestD) {
            bestD = d;
            best = i;
        }
    }
    return best;
}

MaterialTable::MaterialTable(uint32_t reserved)
    : m_reserved(reserved), m_size(reserved), m_entries(kMaxMaterials), m_info(kMaxMaterials) {
    assert(reserved >= 1 && reserved <= kMaxMaterials);
}

namespace {
// The entry stored for (m, info): m with transmission and ior taken from info (the GPU reads
// them from the entry, M13b) and the padding zeroed.
GpuMaterial withInfo(const GpuMaterial& m, const MaterialInfo& info) {
    GpuMaterial e = m;
    e.transmission = info.transmission;
    e.ior = info.ior;
    e.pad[0] = 0;
    e.pad[1] = 0;
    return e;
}
} // namespace

void MaterialTable::set(uint16_t id, const GpuMaterial& m, const MaterialInfo& info) {
    assert(id < m_reserved);
    m_entries[id] = withInfo(m, info);
    m_info[id] = info;
}

namespace {
bool sameBits(const GpuMaterial& a, const MaterialInfo& ai, const GpuMaterial& b, const MaterialInfo& bi) {
    return std::memcmp(&a, &b, sizeof(GpuMaterial)) == 0 &&
           std::bit_cast<uint32_t>(ai.transmission) == std::bit_cast<uint32_t>(bi.transmission) &&
           std::bit_cast<uint32_t>(ai.ior) == std::bit_cast<uint32_t>(bi.ior);
}
} // namespace

uint16_t MaterialTable::intern(const GpuMaterial& m0, const MaterialInfo& info) {
    const GpuMaterial m = withInfo(m0, info);
    for (uint32_t id = m_reserved; id < m_size; ++id)
        if (sameBits(m_entries[id], m_info[id], m, info)) return static_cast<uint16_t>(id);
    if (m_size < kMaxMaterials) {
        m_entries[m_size] = m;
        m_info[m_size] = info;
        return static_cast<uint16_t>(m_size++);
    }
    ++m_fullHits;
    if (m_reserved >= kMaxMaterials) return 1;
    uint32_t best = m_reserved;
    float bestD = 0.0f;
    for (uint32_t id = m_reserved; id < m_size; ++id) {
        const GpuMaterial& e = m_entries[id];
        float d = 0.0f;
        const float da[6] = {e.albedo.x - m.albedo.x,     e.albedo.y - m.albedo.y,     e.albedo.z - m.albedo.z,
                             e.emission.x - m.emission.x, e.emission.y - m.emission.y, e.emission.z - m.emission.z};
        for (float v : da) d += v * v;
        if (id == m_reserved || d < bestD) {
            bestD = d;
            best = id;
        }
    }
    return static_cast<uint16_t>(best);
}

std::span<const GpuMaterial, kMaxMaterials> MaterialTable::entries() const {
    return std::span<const GpuMaterial, kMaxMaterials>(m_entries.data(), kMaxMaterials);
}

std::span<GpuMaterial, kMaxMaterials> MaterialTable::entries() {
    return std::span<GpuMaterial, kMaxMaterials>(m_entries.data(), kMaxMaterials);
}

const MaterialInfo& MaterialTable::info(uint16_t id) const {
    assert(id < kMaxMaterials);
    return m_info[id];
}

} // namespace tv::content
