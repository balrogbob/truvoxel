// GLSL side of the M6 world-space light cache. Specification: src/render/light_cache.hpp (read
// it first; names here follow it with `tv` prefixes and `k` constants). Table operations take
// the GpuCacheParams reference (gpu_types.glsl) so every pass reaches the table the same way.
// entry.n carries the commit run state in its fraction (eighths; light_cache.hpp, "Commit"); the
// sample count is floor(n), and every threshold compares floor(n).
#ifndef TV_LIGHT_CACHE_GLSL
#define TV_LIGHT_CACHE_GLSL

#extension GL_EXT_shader_atomic_int64 : require

#include "common/gpu_types.glsl"
#include "common/pt_common.glsl"

const float kCacheShowSamples = 16.0;       // a pixel shows the entry from here on
const float kCacheReadSamples = 4.0;        // bounces end at the entry from here on
const uint kCacheYoungBoost = 4u;           // young entries (floor(n) < kCacheShowSamples): at least samples x this
const uint kCacheMaxSamplesPerEntry = 8u;   // refresh budget ceiling per entry (cache_args)
const float kCacheSeedSamples = 8.0;        // weight of a gather pixel's seed (cacheDisplayHistory)
const float kCacheShowWindow = 16.0;         // frames a shown pixel averages under TAA (TV_PT_JITTER)
const float kCacheDetectMinSamples = 16.0;  // change detection only on entries this old
const float kCacheDetectSigma = 2.0;
const uint kCacheDetectRuns = 3u;           // cut on this many disagreeing batches in a row, one direction
const float kCacheDetectRelative = 0.1;
const float kCacheDetectAbsolute = 1e-4;
const float kCacheResetSamples = 1.0;       // after a cut (the cutting batch was picked for disagreeing)
const float kCacheGrowth = 4.0;             // commit weight min(1, g * S / n')
const uint kCacheMaxProbe = 32u;
const uint kCacheSeedSalt = 0x9E3779B9u;

// splitmix64 finalizer (tvHash64 in primary.comp; cacheHash in light_cache.hpp).
uint64_t tvCacheHash(uint64_t key) {
    uint64_t z = key;
    z = (z ^ (z >> 30u)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27u)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31u);
}

// cacheKeyVoxel / cacheKeyFace (bits 0..47 voxel, bits 48..50 face code).
ivec3 tvCacheKeyVoxel(uint64_t key) {
    return ivec3(int(uint(key & 0xFFFFul)), int(uint((key >> 16) & 0xFFFFul)),
                 int(uint((key >> 32) & 0xFFFFul)));
}
uint tvCacheKeyFace(uint64_t key) {
    return uint((key >> 48) & 7ul);
}

// Level e of a cache key (bits 51..54): the entry's cell is (voxel, e), size 2^e (M7).
uint tvCacheKeyLevel(uint64_t key) {
    return uint((key >> 51) & 15ul);
}

// Point on face `face` (code 1..6) of the cell of `size` voxels at `voxel`, at (u, v) in
// [0, 1)^2 (facePoint in light_cache.hpp): the face axis a is the face plane
// voxel[a] + (normal[a] > 0 ? size : 0); the other two axes, lower-numbered first, are
// voxel + u * size and voxel + v * size. size 1 gives the M6 point exactly.
vec3 tvFacePoint(ivec3 voxel, uint face, float u, float v, int size) {
    const uint axis = (face - 1u) >> 1u;
    const bool positive = (face & 1u) == 1u;
    const uint o0 = axis == 0u ? 1u : 0u;
    const uint o1 = axis == 2u ? 1u : 2u;
    vec3 p;
    p[axis] = float(voxel[axis] + (positive ? size : 0));
    p[o0] = float(voxel[o0]) + u * float(size);
    p[o1] = float(voxel[o1]) + v * float(size);
    return p;
}

// lookup(key): slot holding key, or -1 (empty slot reached, or kCacheMaxProbe slots examined).
int tvCacheLookup(TvCacheParamsRef cp, uint64_t key) {
    TvCacheEntryRef entries = TvCacheEntryRef(cp.p.entries);
    const uint mask = cp.p.mask;
    const uint base = uint(tvCacheHash(key) & uint64_t(mask));
    for (uint k = 0u; k < kCacheMaxProbe; ++k) {
        const uint slot = (base + k) & mask;
        const uint64_t observed = entries.e[slot].key;
        if (observed == key) {
            return int(slot);
        }
        if (observed == 0ul) {
            return -1;
        }
    }
    return -1;
}

// lookupOrInsert(key, frameLo): as lookup; at an empty slot the key is claimed with
// atomicCompSwap. A claimed slot joins the live list and created is true; lastSeen is left
// to the caller (set with atomicExchange, so exactly one thread sees it change per frame). A
// lost race returns the other key at that slot: the same key means the slot is ours to share
// (not created), another key moves on to the next slot. All slots taken by other keys counts
// insertFailed and returns -1.
int tvCacheLookupOrInsert(TvCacheParamsRef cp, uint64_t key, out bool created) {
    created = false;
    TvCacheEntryRef entries = TvCacheEntryRef(cp.p.entries);
    const uint mask = cp.p.mask;
    const uint base = uint(tvCacheHash(key) & uint64_t(mask));
    for (uint k = 0u; k < kCacheMaxProbe; ++k) {
        const uint slot = (base + k) & mask;
        const uint64_t observed = entries.e[slot].key;
        if (observed == key) {
            return int(slot);
        }
        if (observed != 0ul) {
            continue;
        }
        const uint64_t prev = atomicCompSwap(entries.e[slot].key, 0ul, key);
        if (prev == 0ul) {
            TvCacheCountersRef counters = TvCacheCountersRef(cp.p.counters);
            const uint idx = atomicAdd(counters.liveCount, 1u);
            TvUintListRef(cp.p.liveList).v[idx] = slot;
            created = true;
            return int(slot);
        }
        if (prev == key) {
            return int(slot);
        }
        // Another key took the slot first: next slot.
    }
    TvCacheCountersRef counters = TvCacheCountersRef(cp.p.counters);
    atomicAdd(counters.insertFailed, 1u);
    return -1;
}

// Visible list (Pixels and bounce reads): the entry is used this frame. Only the thread whose
// exchange changes lastSeen appends, so each entry is listed once per frame. wh = width * height
// (the list holds wh items). A list that is full restores the tag and counts visibleDropped.
void tvCacheUseVisible(TvCacheParamsRef cp, uint slot, uint wh) {
    TvCacheEntryRef entries = TvCacheEntryRef(cp.p.entries);
    const uint prevSeen = atomicExchange(entries.e[slot].lastSeen, cp.p.frameLo);
    if (prevSeen != cp.p.frameLo) {
        TvCacheCountersRef counters = TvCacheCountersRef(cp.p.counters);
        const uint at = atomicAdd(counters.visibleCount, 1u);
        if (at < wh) {
            TvUintListRef(cp.p.visibleList).v[at] = slot;
        } else {
            atomicCompSwap(entries.e[slot].lastSeen, cp.p.frameLo, prevSeen);
            atomicAdd(counters.visibleDropped, 1u);
        }
    }
}

// Carry list (refresh bounce hits, read-driven refresh): the entry is refreshed next frame.
// Tagged with the next frame's number, so it stays out of next frame's visible list and is
// listed once. wh = width * height; the carry list holds 4 * wh items. A full list restores the
// tag and counts carryDropped (the background window still reaches the entry).
void tvCacheQueueCarry(TvCacheParamsRef cp, uint slot, uint wh) {
    TvCacheEntryRef entries = TvCacheEntryRef(cp.p.entries);
    const uint nextTag = cp.p.frameLo + 1u;
    const uint prevTag = atomicExchange(entries.e[slot].lastSeen, nextTag);
    if (prevTag != nextTag) {
        TvCacheCountersRef counters = TvCacheCountersRef(cp.p.counters);
        const uint at = atomicAdd(counters.carryNext, 1u);
        if (at < 4u * wh) {
            TvUintListRef(cp.p.carryOut).v[at] = slot;
        } else {
            atomicCompSwap(entries.e[slot].lastSeen, nextTag, prevTag);
            atomicAdd(counters.carryDropped, 1u);
        }
    }
}

// GpuHistory a pixel shows from an entry with emission Le (light_cache.hpp, "Pixels"): mean =
// Le + entry.mean; lum2 = (lum(Le) + lum(mean))^2 + var; n = floor(entry.n) capped.
TvHistory tvCacheDisplayHistory(vec3 Le, TvCacheEntry e, float historyCap) {
    const float lLe = tvLuminance(Le);
    TvHistory h;
    h.mean = Le + e.mean;
    h.lum2 = (lLe + tvLuminance(e.mean)) * (lLe + tvLuminance(e.mean)) + e.var;
    h.n = min(floor(e.n), historyCap);
    return h;
}

#endif // TV_LIGHT_CACHE_GLSL
