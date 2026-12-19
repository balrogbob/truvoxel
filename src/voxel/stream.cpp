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

std::vector<StreamRequest> StreamPolicy::update(const ChunkSource& source, vec3 camera, float scale,
                                                const StreamSettings& s,
                                                const std::function<ChunkTier(ivec3)>& current) {
    std::vector<StreamRequest> requests;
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
                if (target != cur)
                    requests.push_back(StreamRequest{chunk, target, d});
            }
        }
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
