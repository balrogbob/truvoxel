#include "voxel/stream.hpp"

#include <algorithm>
#include <cmath>

#include "voxel/truncate.hpp"

namespace tv::voxel {
namespace {

constexpr int32_t kChunkExtent = 256; // kChunkLevel: a chunk is 256^3 voxels

// Coarseness order of the tiers: Full < L2 < L3 < L4 < Absent.
int coarseness(ChunkTier t) {
    switch (t) {
    case ChunkTier::Full: return 0;
    case ChunkTier::L2: return 1;
    case ChunkTier::L3: return 2;
    case ChunkTier::L4: return 3;
    case ChunkTier::Absent: return 4;
    }
    return 4;
}

// Distance from the camera to the box [chunkMin, chunkMin + kChunkExtent) (0 inside).
float chunkDistance(ivec3 chunkMin, vec3 camera) {
    const float lo[3] = {float(chunkMin.x), float(chunkMin.y), float(chunkMin.z)};
    const float cam[3] = {camera.x, camera.y, camera.z};
    float d2 = 0.0f;
    for (int a = 0; a < 3; ++a) {
        const float hi = lo[a] + float(kChunkExtent);
        const float gap = std::max({lo[a] - cam[a], cam[a] - hi, 0.0f});
        d2 += gap * gap;
    }
    return std::sqrt(d2);
}

// d minus the prefetch margin, clamped at 0.
float effectiveDistance(ivec3 chunkMin, vec3 camera, float prefetch) {
    return std::max(chunkDistance(chunkMin, camera) - prefetch, 0.0f);
}

// The coarsest tier (L4, L3, L2) whose groups are at most d * scale / (1 + safety) across,
// or Full. Ignores content and view distance.
ChunkTier tierForDistance(float d, float scale) {
    constexpr ChunkTier kCoarsestFirst[] = {ChunkTier::L4, ChunkTier::L3, ChunkTier::L2};
    for (ChunkTier t : kCoarsestFirst) {
        const float cell = static_cast<float>(truncatedCellSize(static_cast<uint32_t>(t)));
        if (d * scale >= cell * (1.0f + kStreamSafety))
            return t;
    }
    return ChunkTier::Full;
}

// The coarsest tier (L4, L3, L2) with truncatedCellSize(t) <= minCell, or Full when there is
// none (minCell <= 1: no detail floor). A chunk gets at least this tier whatever its distance
// (stream.hpp, the policy rule for a detail floor).
ChunkTier floorTier(int32_t minCell) {
    if (minCell <= 1)
        return ChunkTier::Full;
    constexpr ChunkTier kCoarsestFirst[] = {ChunkTier::L4, ChunkTier::L3, ChunkTier::L2};
    for (ChunkTier t : kCoarsestFirst) {
        if (truncatedCellSize(static_cast<uint32_t>(t)) <= minCell)
            return t;
    }
    return ChunkTier::Full;
}

// The policy for a distance d (after prefetch), with the view distance cut-off. The coarser of
// the distance tier and the detail-floor tier. The floor applies only at d >= floorNear: nearer
// chunks follow the distance rule alone (they can stay Full and editable). The hysteresis of
// update() applies to the distance part only.
ChunkTier policyTier(float d, float scale, const StreamSettings& s) {
    if (s.viewDistance > 0.0f && d > s.viewDistance)
        return ChunkTier::Absent;
    const ChunkTier byDistance = tierForDistance(d, scale);
    if (d < s.floorNear)
        return byDistance;
    const ChunkTier byFloor = floorTier(s.minCell);
    return coarseness(byFloor) > coarseness(byDistance) ? byFloor : byDistance;
}

} // namespace

ChunkTier StreamPolicy::desiredTier(ivec3 chunkMin, vec3 camera, float scale, const StreamSettings& s,
                                    bool hasContent) {
    if (!hasContent)
        return ChunkTier::Absent;
    return policyTier(effectiveDistance(chunkMin, camera, s.prefetch), scale, s);
}

double StreamBudget::meanBytes(ChunkTier t) const {
    const size_t i = static_cast<size_t>(t);
    if (i == 0 || i > 4)
        return 0.0;
    if (tierChunks[i] >= 4 && tierBytes[i] != 0)
        return static_cast<double>(tierBytes[i]) / static_cast<double>(tierChunks[i]);
    return static_cast<double>(defaultTierBytes[i]);
}

void StreamPolicy::applyBudget(std::vector<StreamBudgetItem>& items, StreamBudget& b) {
    b.coarsened = 0;
    b.dropped = 0;
    b.exceeded = false;
    // Projected bytes of an item at tier t: what it is when it stays; else the tier's mean, or, when its
    // committed bytes are known, those bytes scaled by the ratio of the tiers' means if that is more (a chunk
    // that is big at one tier is big at another; the mean alone under-estimates the heavy ones, so a chunk
    // demoted for being heavy looked light at the finer tier, was promoted back, measured heavy again, ...).
    const auto cost = [&](const StreamBudgetItem& it, ChunkTier t) -> double {
        if (t == ChunkTier::Absent)
            return 0.0;
        if (it.committed == t)
            return static_cast<double>(it.committedBytes);
        if (it.known[static_cast<size_t>(t)] != 0) // the chunk's own size when it was last at tier t
            return static_cast<double>(it.known[static_cast<size_t>(t)]);
        double est = b.meanBytes(t);
        if (it.committed != ChunkTier::Absent && it.committedBytes != 0) {
            const double from = b.meanBytes(it.committed);
            if (from > 0.0)
                est = std::max(est, static_cast<double>(it.committedBytes) * est / from);
        }
        return est;
    };
    double total = 0.0;
    for (const StreamBudgetItem& it : items)
        total += cost(it, it.target);
    b.wanted = static_cast<uint64_t>(total);
    b.projected = b.wanted;
    if (b.bytes == 0)
        return;
    const double high = static_cast<double>(b.bytes);
    const double low = high * kStreamBudgetLow;
    if (!b.limited) {
        if (total <= high)
            return;
        b.limited = true;
        b.limitedRuns = 0;
    } else {
        // Release only after a minimum dwell (policy updates) and when the conservative projection of what
        // the distance policy wants is under the low mark.
        ++b.limitedRuns;
        if (b.limitedRuns >= kStreamBudgetDwell && total <= low) {
            b.limited = false;
            b.limitedRuns = 0;
            return;
        }
    }
    // Farthest first (ties: the earlier index, stable_sort keeps the iteration order).
    std::vector<size_t> order(items.size());
    for (size_t i = 0; i < order.size(); ++i)
        order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t c) { return items[a].distance > items[c].distance; });
    const auto demote = [&](ChunkTier stage) {
        for (size_t i : order) {
            if (total <= low)
                return;
            StreamBudgetItem& it = items[i];
            if (it.protectedNear || it.target == ChunkTier::Absent || coarseness(it.target) >= coarseness(stage))
                continue;
            if (cost(it, stage) >= cost(it, it.target)) // would not reduce the total
                continue;
            total += cost(it, stage) - cost(it, it.target);
            it.target = stage;
            ++b.coarsened;
        }
    };
    demote(ChunkTier::L2);
    demote(ChunkTier::L3);
    demote(ChunkTier::L4);
    // Dropping chunks only helps while the protected ones leave room: when they alone fill the budget
    // nothing else is dropped for it (the budget is then reported exceeded).
    double protectedTotal = 0.0;
    for (const StreamBudgetItem& it : items)
        if (it.protectedNear)
            protectedTotal += cost(it, it.target);
    for (size_t i : order) {
        if (protectedTotal >= low)
            break;
        if (total <= low)
            break;
        StreamBudgetItem& it = items[i];
        if (it.protectedNear || it.target == ChunkTier::Absent)
            continue;
        total -= cost(it, it.target);
        it.target = ChunkTier::Absent;
        ++b.dropped;
    }
    b.exceeded = total > high;
    b.projected = static_cast<uint64_t>(std::max(total, 0.0));
}

std::vector<StreamRequest> StreamPolicy::update(const ChunkSource& source, vec3 camera, float scale,
                                                const StreamSettings& s,
                                                const std::function<ChunkTier(ivec3)>& current,
                                                StreamBudget* budget) {
    std::vector<StreamRequest> requests;
    std::vector<StreamBudgetItem> items;
    std::vector<ChunkTier> currents; // parallel to items: the requested tier now
    const bool budgeted = budget != nullptr && budget->bytes != 0;
    const ivec3 lo = source.boundsMin();
    const ivec3 hi = source.boundsMax();
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return requests;

    // First chunk min corner at or below each bound (chunk mins are multiples of kChunkExtent).
    const auto floorChunk = [](int32_t v) {
        return v - (((v % kChunkExtent) + kChunkExtent) % kChunkExtent);
    };
    const ivec3 first(floorChunk(lo.x), floorChunk(lo.y), floorChunk(lo.z));
    const float hysteresis = kStreamHysteresis;

    // Columns of chunks, then only the rows inside the column's content range: the chunks outside
    // it have no source content, so the policy never requests them (they may hold edits, which
    // the World keeps). A column without content is skipped without visiting its rows.
    for (int32_t z = first.z; z < hi.z; z += kChunkExtent) {
        for (int32_t x = first.x; x < hi.x; x += kChunkExtent) {
            int32_t yLo = 0;
            int32_t yHi = 0;
            if (!source.contentRange(x, z, yLo, yHi))
                continue;
            const int32_t yStart = floorChunk(std::max(yLo, lo.y));
            const int32_t yEnd = std::min(yHi, hi.y);
            for (int32_t y = yStart; y < yEnd; y += kChunkExtent) {
                const ivec3 chunk(x, y, z);
                if (!source.mayHaveContent(chunk))
                    continue;
                const ChunkTier cur = current(chunk);
                const float d = effectiveDistance(chunk, camera, s.prefetch);

                ChunkTier target = cur;
                if (s.viewDistance > 0.0f && d > s.viewDistance * hysteresis) {
                    // Absent under both d and d / hysteresis.
                    target = ChunkTier::Absent;
                } else {
                    const ChunkTier want = policyTier(d, scale, s);
                    if (coarseness(want) < coarseness(cur)) {
                        // Finer (or becoming resident): at once.
                        target = want;
                    } else if (coarseness(want) > coarseness(cur)) {
                        // Coarser: only when the policy still asks with d shrunk by the
                        // hysteresis factor.
                        const ChunkTier shrunk = policyTier(d / hysteresis, scale, s);
                        if (coarseness(shrunk) > coarseness(cur))
                            target = shrunk;
                    }
                }
                if (budgeted && target != ChunkTier::Absent) {
                    StreamBudgetItem it;
                    it.chunkMin = chunk;
                    it.distance = d;
                    it.committed = budget->committedTier(chunk);
                    it.committedBytes = budget->committedBytes(chunk);
                    const uint64_t key = StreamBudget::chunkKey(chunk);
                    if (it.committed != ChunkTier::Absent && it.committedBytes != 0)
                        budget->known[key][static_cast<size_t>(it.committed)] = it.committedBytes;
                    const auto known = budget->known.find(key);
                    if (known != budget->known.end())
                        std::copy(known->second.begin(), known->second.end(), it.known);
                    it.target = target;
                    it.protectedNear = d < s.floorNear;
                    items.push_back(it);
                    currents.push_back(cur);
                } else if (target != cur) {
                    requests.push_back(StreamRequest{chunk, target, d});
                }
            }
        }
    }
    if (budgeted) {
        applyBudget(items, *budget);
        for (size_t i = 0; i < items.size(); ++i)
            if (items[i].target != currents[i])
                requests.push_back(StreamRequest{items[i].chunkMin, items[i].target, items[i].distance});
    }

    std::sort(requests.begin(), requests.end(), [](const StreamRequest& a, const StreamRequest& b) {
        if (a.distance != b.distance)
            return a.distance < b.distance;
        if (a.chunkMin.z != b.chunkMin.z)
            return a.chunkMin.z < b.chunkMin.z;
        if (a.chunkMin.y != b.chunkMin.y)
            return a.chunkMin.y < b.chunkMin.y;
        return a.chunkMin.x < b.chunkMin.x;
    });
    return requests;
}

} // namespace tv::voxel
