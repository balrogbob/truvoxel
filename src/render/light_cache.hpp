#pragma once
// M6 world-space light cache on voxel faces (docs/PLAN.md §4.2). This header is the
// specification of the GPU cache (shaders/common/light_cache.glsl, cache_*.comp and the cache
// parts of pathtrace.comp) and holds its CPU mirrors (tests, checks). Part of tv_scene
// (-ffp-contract=off). Pure C++.
//
// What is cached. Materials are Lambertian, so the light a face reflects is the same in every
// direction. Each entry holds Lr(e): the reflected radiance (emission excluded) leaving the
// face of entry e = (voxel x, face code f), averaged uniformly over the face's unit square:
//   Lr(e) = E over u, v uniform in [0, 1) of facePathSample(x, f, point(u, v))
// where facePathSample is the M4 bounce loop (pt_common.hpp) started at depth 1 on that face,
// with one change: bounce hits may end at a cached face (below). A pixel whose hit face has a
// converged entry and is small on screen (at most showFootprint pixels across) shows
// Le + Lr(e) without tracing anything; a larger face is gathered per pixel (a path whose
// bounces end at cached faces), so faces many pixels wide keep per-pixel detail (direct
// light, contact shadows) instead of one flat, slightly noisy value per face.
//
// Cells (M7 level of detail, voxel/lod.hpp). With LOD a traversal hits a cell of exponent e
// (size s = 2^e voxels, min corner x) instead of a voxel. An entry is the face of such a cell:
// everything below that says "voxel x" means the cell (x, e), its faces are s x s squares,
// and point(u, v) spans the whole face (facePoint with size s). Without LOD every cell is a
// voxel (e = 0, s = 1) and all of this is the M6 behaviour bit for bit. A cell that stops
// being a leaf (the camera moved closer) stops being hit, so its entry ages out; the refresh
// validity trace (below) also stops refreshing it.
//
// Keys and table. key = cacheKey(x, face, e) (gpu_types.hpp, never 0). Open addressing in a
// power-of-two table of GpuCacheEntry, slot sequence (cacheHash(key) + i) & mask for
// i < kCacheMaxProbe, cacheHash = splitmix64 finalizer (tvHash64 in primary.comp). Entries
// are never removed one by one, only by a rebuild into a fresh table (eviction, below), so a
// lookup may stop at the first empty slot.
//   lookup(key): first slot whose key == key -> found; key == 0 -> absent; else next slot;
//     absent after kCacheMaxProbe slots.
//   lookupOrInsert(key, frameLo): as lookup, but at an empty slot atomicCompSwap(key, 0, key):
//     success -> claimed: append the slot to the live list (liveList[atomicAdd(liveCount,
//     1)] = slot); returns (slot, created = true). lastSeen is NOT set by the claim: the
//     caller sets it with atomicExchange (pixels: below; refresh-created entries: their
//     creation frame), so a concurrent thread that finds the key cannot see a half-set
//     state and append the slot twice. Failure ->
//     re-examine the returned key at the same slot (it may be ours, inserted concurrently).
//     All kCacheMaxProbe slots full of other keys -> atomicAdd(insertFailed, 1), no entry.
//   A claimed slot's other fields are 0 (the table is cleared before use) until committed.
//
// Per frame (path-traced view, PathTraceSettings::lightCache on), passes in order:
//   "cache_rebuild_clear", "cache_rebuild", "cache_rebuild_finish" (only when the renderer
//     decided to evict, see Eviction)
//   "cache_begin" (1 thread): visibleCount = insertFailed = resets = 0.
//   "pathtrace" (kPtLightCache; pathtrace.comp, see "Pixels")
//   "cache_args" (1 thread): visible: (ceil(min(visibleCount, w*h) / 64), 1, 1);
//     samplesPerEntry (after carryCount below): budget = params.budget; if budget > 0:
//       clamp(floor(budget * w*h / max(1, min(visibleCount, w*h) + carryCount)),
//             params.samples, kCacheMaxSamplesPerEntry); else params.samples.
//     (The refresh spends about budget paths per pixel on the faces the image uses: with
//     faces many pixels wide, few entries share the budget and each converges faster; with
//     faces of a pixel or less it stays at params.samples.)
//     carry: carryCount = min(carryNext, 4*w*h) (last frame's appends); carryNext = 0;
//     carryDispatch = (ceil(carryCount / 64), 1, 1);
//     background: live = liveCount; count = min(backgroundMax, live);
//     start = live > 0 ? (backgroundStart + backgroundCount) % live : 0 (using the values of
//     the previous frame, then stored); backgroundDispatch = (ceil(count / 64), 1, 1).
//   "cache_refresh" mode 0 (indirect, visibleDispatch), mode 2 (carryDispatch), then mode 1
//     (backgroundDispatch); they only read entries (plus inserts of absent faces and the
//     lastSeen tags below), never update means.
//   "cache_commit" mode 0, 2, 1 (same dispatch arguments, separate dispatches so an entry
//     committed twice in a frame is committed in order).
//   The carry lists are a ping-pong pair: carryIn = the list the previous cache frame's
//   refresh appended to (carryOut then), carryOut = the other one. After a reset carryNext is
//   0, so carryIn is never read stale.
//   Then the M5 passes (denoise, TAA) unchanged; "cache_copy" copies the counters into the
//   slot's readback buffer.
// Every cache pass uses 64-thread workgroups (1D) except pathtrace (8x8).
//
// Specular surfaces (M10 water, M13b glass and GGX, pt_common.hpp "Specular materials"): only a
// diffuse face (pt::surfaceClass 0) ever has an entry. A pixel whose first hit is water, glass or
// specular never looks up, inserts or shows an entry (it is traced per pixel, like an object
// pixel), and a bounce hit on such a surface never looks up or inserts one (the path continues).
// Diffuse faces reached after any event keep the cache: the cached face irradiance is diffuse and
// does not depend on the path that reached the face.
//
// Pixels (pathtrace.comp with kPtLightCache). For a pixel whose texel hit with face f != 0,
// cell (x, e = texel lodLevel), surface S (pt::surfaceOf(level e, texel w)): (slot, created) = lookupOrInsert(cacheKey(x, f, e));
// if it has an entry:
//   if (old = atomicExchange(entry.lastSeen, frameLo)) != frameLo: i = atomicAdd(
//     visibleCount, 1); if i < w*h: visibleList[i] = slot; else (list full) the tag is
//     restored: atomicCompSwap(lastSeen, frameLo, old), atomicAdd(visibleDropped, 1)   (each entry listed once per frame: only the thread
//     that changed lastSeen appends; a new entry's lastSeen is 0)
//   span = (float(s) * float(height)) / (2 * tanHalfFovY * z), s = 1 << e,
//     z = dot(hitPoint - cameraPosition, cameraForward)
//     (hitPoint = camera ray origin + dir * texel t, as tvHitPoint; voxel units, so span is
//     about the face's width on screen in pixels; obliquity ignored). With s = 1 this is the
//     M6 expression's value (float(1) * height is exact).
//   if floor(entry.n) >= kCacheShowSamples and span <= params.showFootprint: the pixel shows
//   the cache and traces nothing:
//     shown = cacheDisplayHistory(Le(m), entry, historyCap), i.e. c = Le(m) + entry.mean,
//       {mean = c, lum2 = (lum(Le) + lum(entry.mean))^2 + entry.var, n = min(floor(entry.n),
//       historyCap)}.
//     Without kPtJitter: h = shown.
//     With kPtJitter (TAA on), shown pixels accumulate: h = the pixel's gathered history
//       (gatherHistory exactly as for a traced pixel; none when kPtResetHistory is set or
//       kPtHavePrev is clear);
//       if h.n == 0: h = cacheDisplayHistory(Le, entry, kCacheSeedSamples) (seed, as gather
//         pixels are seeded);
//       else: h.n = min(h.n, min(floor(entry.n), kCacheShowWindow)); then add `shown` as one
//         sample: h.n = min(h.n + 1, historyCap); h.mean += (shown.mean - h.mean) / h.n;
//         h.lum2 += (shown.lum2 - h.lum2) / h.n.
//     Write h to historyCur and h.mean (tvHalfSafe) to the output image.
//     Why: under jitter a pixel's primary ray lands on a different sub-pixel face each frame;
//     replacing the history by that one face's value every frame made the pixel jump between
//     neighbouring faces' values, and TAA (10% blend, neighbourhood clamp) passed much of it
//     through as shimmer (terrain 1024, 240x135, still camera: relative flicker of the top
//     third 0.017 vs 0.003 with the cache off). Averaging over a window of kCacheShowWindow
//     frames antialiases the faces like traced pixels' own accumulation does (0.004). The
//     window bounds the lag behind an entry that is still converging or drifting (a light
//     change cuts the entry below kCacheShowSamples, so the pixel leaves this rule and the
//     gather rule replaces its history at once). Without jitter the pixel hits the same face
//     every frame and there is nothing to average, so it shows the entry with no lag.
//     (Second moment of Le + X with luminance linear; the denoiser's variance n then comes
//     from the cache.)
//   otherwise the gather path (M5 per-pixel path): gather history; if no history was gathered
//   (h.n == 0) and floor(entry.n) >= kCacheReadSamples, seed it: h = cacheDisplayHistory(Le,
//   entry, kCacheSeedSamples) (a revisited or newly seen large face starts at its converged
//   face value with the weight of min(floor(entry.n), kCacheSeedSamples) samples, then the
//   pixel's own samples take over: per-pixel detail fades in over a few frames instead of
//   noise; after a voxel edit, which resets pixel history but not the cache, gather pixels
//   are seeded from entries that may be stale until change detection cuts them, as shown
//   faces are); then if the
//   gathered n > floor(entry.n)
//   replace it by cacheDisplayHistory(Le, entry, historyCap) (a pixel never trusts its own
//   history more than the face's entry: after a light change the entry is cut, and history
//   the pixel gathered from the old light must go too), trace one sample whose bounces use
//   cached faces (below), accumulate. An entry such a pixel sample reads is "used" this
//   frame: atomicExchange(lastSeen, frameLo) != frameLo -> appended to the visible list, as
//   above.
// Sky pixels, face 0 and insert failures: the M5 path unchanged.
// Moving objects (M8, pt_common.hpp): object pixels never touch the cache (traced like
// cache-off pixels) and a bounce hit on an object never ends at an entry. Refresh samples of
// world entries do trace the objects, so an entry holds the shadows and bounce light objects
// cast on its face; when an object moves, the new samples disagree with the entry and change
// detection cuts it like any other light change (no per-object invalidation).
//
// Bounce hits ending at the cache (pixel samples and refresh samples alike). In the M4 bounce
// loop, after a bounce hit at cell (y, ey), face ny has added its MIS-weighted emission:
//   if lookup(cacheKey(y, ny, ey)) finds an entry with n >= kCacheReadSamples:
//     L += beta * entry.mean; stop the path.
//   Refresh samples use lookupOrInsert there instead (so faces reached only by bounces get
//   entries and converge too); pixel samples only look up. A bounce hit on a face without a
//   usable entry continues the M4 loop (up to maxBounces).
//   Read-driven refresh: every entry a refresh sample reaches (found, usable or not, or just
//   created) is queued for next frame's refresh: if atomicExchange(lastSeen, frameLo + 1) !=
//   frameLo + 1: i = atomicAdd(carryNext, 1); if i < carryCapacity (4*w*h): carryOut[i] =
//   slot; else the tag is restored (atomicCompSwap(lastSeen, frameLo + 1, old)) and
//   atomicAdd(carryDropped, 1), so a dropped entry is still picked by the background window. Tagging with
//   the next frame's tag keeps it out of next frame's visible list (the pixel's exchange
//   then returns its own tag) and lists it once. So every face whose light reaches the image
//   (seen, read by a pixel's bounce, or read by such a face's refresh) is refreshed every
//   frame or the next, and the cache converges as a whole instead of waiting for the
//   background window to reach the faces that visible faces read. The background window
//   then only keeps idle entries alive at a low rate.
// The entries a path reads are those of the previous commit (refresh only reads), so
// results do not depend on thread order.
// Consequence: in a closed scene the cache converges to the infinite-bounce solution (each
// read adds every further bounce); in the furnace (albedo a, emission Le everywhere) every
// pixel converges to Le / (1 - a) = 2.
//
// Refresh (cache_refresh.comp), work item i:
//   mode 0: i < min(visibleCount, w*h): slot = visibleList[i]; result index i.
//   mode 2: i < carryCount: slot = carryIn[i]; result index w*h + i.
//   mode 1: i < backgroundCount: slot = liveList[(backgroundStart + i) % liveCount]; result
//     index 5*w*h + i; skipped (count 0) if entry.lastSeen is frameLo or frameLo + 1
//     (refreshed in mode 0 or 2 this frame, or queued for the next).
//   key -> cell x, face f (normal nf), level e (cacheKeyLevel), s = 1 << e. Surface S
//     (pt::surfaceOf of the hit's surface id: albedo, emission, stored normal): trace (with this frame's LOD view) from
//     facePoint(x, f, 0.5, 0.5, s) + nf * (0.5 * float(s)) along -nf with tMax float(s); if
//     it misses or hits another cell than (x, e) (hit.voxel != x or hit.lodLevel != e: the
//     voxel is gone, e.g. the scene changed, or the cell is no longer a leaf at this camera
//     distance): count 0. (s = 1: the M6 trace exactly.)
//   base = counters.samplesPerEntry in modes 0 and 2, params.samples in mode 1;
//   count = floor(entry.n) < kCacheShowSamples ? max(base, params.samples * kCacheYoungBoost)
//     : base (young entries, new or just cut, warm up in a few frames: with 2 bounces per
//     path, the light under an occluder needs several cache generations, and at 1 sample per
//     frame a moved shadow was still 15% dark 12 frames later, 0.9% with the boost). With a
//     large batch the growth weight is 1 until n = g * S, so a young entry holds only its
//     last batch (n then overstates its sample count until n > g * S).
//   For s in 0 .. count-1: rng = pt::rngForSample(slot, s, frameLo, seed ^ kCacheSeedSalt);
//     u = rngNext, v = rngNext; p = facePoint(x, f, u, v, s); then exactly the M4 bounce loop
//     from depth 1 (9 numbers per bounce, same order) with cell (x, e), ng = nf, S, p
//     and L = 0,
//     beta = 1, with the cache-ending rule above (refresh variant); sanitize like M4 (a
//     non-finite or negative component makes the sample 0).
//   result = {sum of samples, sum of lum(sample)^2, slot, count}.
//
// Commit (cache_commit.comp), work item i of the same ranges: r = results[index]; if
// r.count == 0 skip. e = entries[r.slot]; S = r.count; m = r.sum / S; m2 = r.sumLum2 / S.
//   n has an integer part (the sample count) and a run state in eighths: state =
//   round(fract(n) * 8): 0 no run, 1..2 a run of that many disagreeing batches with the batch
//   above the mean, 5..6 (4 | length) below it (counts and caps are integers, so the state is
//   exact). nc = floor(n). The entry stores var, the spread of samples around its own mean
//   (not a raw second moment: after a change a raw moment and a moving mean disagree, and the
//   variance they implied was 0.6 on a mean of 0.85, hiding every shadow that fell).
//   Change detection (params.flags & kCacheDetect, and nc >= kCacheDetectMinSamples):
//     thr = kCacheDetectSigma * sqrt(e.var * (1 / S + kCacheGrowth / nc))
//           + kCacheDetectRelative * max(lum(e.mean), lum(m)) + kCacheDetectAbsolute
//     (kCacheGrowth / nc: the growth-weighted mean has about nc / g effective samples)
//     disagree = |lum(m) - lum(e.mean)| > thr; dir = lum(m) > lum(e.mean) ? 0 : 4
//     disagree: run = (state has dir and length > 0) ? length + 1 : 1;
//       run >= kCacheDetectRuns: cut: mean' = m, var' = e.var (variance memory kept),
//         n' = kCacheResetSamples (state 0); atomicAdd(resets, 1); done (no Update).
//       else: state' = dir | run, then Update.
//     agree: state' = 0, then Update.
//   Without detection (or nc below the minimum) state' = 0 and Update runs.
//   Update: d = nc == 0 ? max(0, m2 - lum(m)^2)
//                       : max(0, m2 - 2 lum(e.mean) lum(m) + lum(e.mean)^2)
//     (the batch's mean square deviation from the stored mean; a new entry's mean is 0);
//     n' = min(nc + S, cap) + state' / 8; w = min(1, kCacheGrowth * S / floor(n'));
//     wv = S / floor(n'); mean' = e.mean + (m - e.mean) * w; var' = e.var + (d - e.var) * wv.
//   var uses the plain running weight S / n so it keeps a long memory: with the growth
//   weight it was a few-sample estimate, near 0 after a cut, and heavy-tailed samples then
//   tripped the detector. A run of kCacheDetectRuns batches in one direction at 2 sigma
//   removes single outliers (0 false cuts in 256 still frames of the box and furnace) and
//   still sees a shadow arrive or leave within 3 frames on faces whose samples are as noisy
//   as their mean. The cutting batch was picked for disagreeing, so it gets one sample of
//   weight (kCacheResetSamples = 1); the young-entry boost refills it.
//   Why not w = S / n' (the plain running mean): samples read neighbours that are still
//   converging, so early samples are too dark, and with feedback through bounces a plain
//   mean's error decays only as n^-(1 - albedo) (measured in the furnace: 8% low after 256
//   frames). Weight g = kCacheGrowth (samples weighted ~ k^(g-1)) makes it decay as
//   n^-g(1 - albedo) at the price of more noise: the estimate's variance is about
//   g^2 / (2g - 1) = 2.3 times var / n (not corrected in the n the pixels report; the
//   denoiser therefore sees a slightly optimistic variance). At the cap it is an exponential
//   average over about cap / g samples.
//   (A batch that disagrees with the stored mean beyond noise means the light changed: a
//   shadow arrived or left, a lamp switched. Cutting n lets the entry re-converge in a few
//   frames instead of averaging the old light in for hundreds.)
//
// Eviction (rebuild). The renderer reads liveCount back (frames-in-flight lag). When it is
// >= capacity / 2 and no rebuild ran in the last kFramesInFlight + 1 frames, the next
// path-traced frame rebuilds into the other table (both tables have the same capacity):
//   "cache_rebuild_clear": vkCmdFillBuffer 0 on the destination entries; counters.rebuildCount
//     = 0 (fill of that word).
//   "cache_rebuild": one thread per source live-list index i < liveCount (dispatch
//     ceil(capacity / 64), threads beyond liveCount return): e = source entries[liveList[i]];
//     keep if (frameLo - e.lastSeen) <= maxAge (uint arithmetic; the rebuild runs before this
//     frame's pathtrace, so the newest tag is frameLo: entries the previous frame queued);
//     an entry kept with lastSeen == frameLo is written with lastSeen = frameLo - 1, because
//     the carry list is dropped by the rebuild and the pixels must list it again; insert e (all fields) into
//     the destination by the lookupOrInsert probe (a key is unique, so the first empty slot);
//     append to the destination live list with rebuildCount.
//   "cache_rebuild_finish" (1 thread): liveCount = rebuildCount; backgroundStart =
//     backgroundCount = 0. The renderer then uses the destination as the current table.
//   maxAge starts at kCacheMaxAge. After a rebuild, when the read-back liveCount is still
//   >= 3/8 of capacity the next rebuild halves maxAge (at least kCacheMinAge); when it is
//   < 1/8 of capacity maxAge doubles (at most kCacheMaxAge). If a rebuild at kCacheMinAge
//   still leaves >= 3/8, the renderer logs once that the table is too small for the scene
//   (raise --cache-entries) and keeps rebuilding no more often than every 8 frames.
//   A render-size change drops the visible and carry lists (carryNext = 0) without touching
//   the table: entries queued for that frame miss one refresh.
//
// Resets (fill entries 0 and counters 0, background window restarts): the cache table is
// (re)created, the cache is switched on after being off, or anything that changes the light
// everywhere changes: sun direction/irradiance/size, sky colours, maxBounces, seed, cacheCap,
// samples. A scene change (GpuVoxelScene generation) does NOT reset the cache: entries of
// changed faces are caught by change detection, entries of removed voxels stop being seen
// and age out.
#include <cstdint>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "render/gpu_types.hpp"

namespace tv {

inline constexpr uint32_t kCacheMaxProbe = 32;
inline constexpr float kCacheShowSamples = 16.0f;     // a pixel shows the entry from here on
inline constexpr float kCacheReadSamples = 4.0f;      // bounces end at the entry from here on
inline constexpr float kCacheDetectMinSamples = 16.0f; // change detection only on entries this old
inline constexpr float kCacheDetectSigma = 2.0f;
inline constexpr uint32_t kCacheDetectRuns = 3;       // cut on this many disagreeing batches in a row
inline constexpr uint32_t kCacheYoungBoost = 4;       // young entries: at least samples x this
inline constexpr uint32_t kCacheMaxSamplesPerEntry = 8; // refresh budget ceiling per entry
inline constexpr float kCacheSeedSamples = 8.0f;      // weight of a gather pixel's seed
inline constexpr float kCacheShowWindow = 16.0f;      // frames a shown pixel averages under TAA
inline constexpr float kCacheDetectRelative = 0.1f;
inline constexpr float kCacheDetectAbsolute = 1e-4f;
inline constexpr float kCacheResetSamples = 1.0f;      // after a cut
inline constexpr float kCacheGrowth = 4.0f;           // commit weight min(1, g * S / n')
inline constexpr uint32_t kCacheMaxAge = 1024;        // frames (eviction)
inline constexpr uint32_t kCacheMinAge = 32;
inline constexpr uint32_t kCacheSeedSalt = 0x9E3779B9u;
inline constexpr uint32_t kCacheDefaultEntries = 1u << 21; // 64 MiB per table
inline constexpr uint32_t kCacheMinEntries = 1u << 16;
inline constexpr uint32_t kCacheMaxEntries = 1u << 26;

// splitmix64 finalizer: z = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9; z = (z ^ (z >> 27)) *
// 0x94d049bb133111eb; return z ^ (z >> 31).
uint64_t cacheHash(uint64_t key);
ivec3 cacheKeyVoxel(uint64_t key);    // bits 0..47
uint32_t cacheKeyFace(uint64_t key);  // bits 48..50
uint32_t cacheKeyLevel(uint64_t key); // bits 51..54 (the cell's e)

// Point on face `face` (code 1..6) of the cell of size `size` at `voxel` at (u, v) in [0, 1)^2:
// the face axis a is the face plane float(voxel[a] + (normal[a] > 0 ? size : 0)); the other two
// axes, lower-numbered first, are float(voxel[b]) + u * float(size) and
// float(voxel[c]) + v * float(size) (size 1: the M6 values exactly, u * 1.0f == u).
vec3 facePoint(ivec3 voxel, uint32_t face, float u, float v, int32_t size = 1);

// CPU mirror of the table operations (single-threaded; for tests and checks). Entries are
// value copies of the GPU layout.
struct CpuLightCache {
    std::vector<GpuCacheEntry> entries; // capacity (power of two), key 0 = empty
    std::vector<uint32_t> liveList;
    uint32_t insertFailed = 0;
    explicit CpuLightCache(uint32_t capacity);
    // Slot of `key` or -1.
    int64_t lookup(uint64_t key) const;
    // Slot of `key`, inserting it (lastSeen = frameLo, appended to liveList) if absent; -1 if
    // the probe limit is reached (insertFailed counts it). `created` tells whether it was new.
    int64_t lookupOrInsert(uint64_t key, uint32_t frameLo, bool& created);
};

// Commit of one refresh result to an entry (the Commit rule above, float operations in that
// order). Returns true if change detection cut the entry's history.
bool commitCacheResult(GpuCacheEntry& entry, const GpuCacheResult& result, float cap,
                       bool detect);

// GpuHistory a pixel shows from an entry (the Pixels rule above).
GpuHistory cacheDisplayHistory(vec3 emission, const GpuCacheEntry& entry, float historyCap);

// --- Checks (app --cache-reference, --cache-revisit-check, --cache-shadow-check,
// --cache-noise-check). Images are width * height, row-major (height = size / width; a
// size that is not a multiple of width fails); `history` is what
// VoxelRenderer::readHistoryNow returns (the shown mean, lum2, n per pixel). ---------------

// Converged cache against a reference image of the same view.
// Analytic (reference == nullptr, value `analytic` for every hit pixel, e.g. the furnace's
// Le / (1 - a)): every hit pixel must have n >= kCacheShowSamples and per channel
// |mean - analytic| <= 0.02 * analytic (bias bound); the image mean per channel must be within
// 0.5% of analytic; and the z-test |mean - analytic| <= 5 * sqrt(var / nEff) + 1e-3 * analytic
// with var = lum2 - lum(mean)^2 and nEff = floor(n) * (2g - 1) / g^2 (g = kCacheGrowth: the
// growth weight inflates the variance of the mean) must fail on at most 0.1% of hit pixels
// (the furnace's samples are nearly deterministic, so var alone is no noise scale).
// Image (reference given, e.g. the M4 CPU reference with kCacheReferenceBounces): over hit
// pixels, per channel relative bias |sum mean - sum ref| / sum ref <= 0.03, and the relative
// RMSE of tile x tile means (tiles with at least half their pixels hit) <= 0.05 (face
// averaging differs from per-point shading below a voxel, so the comparison is on tiles, not
// pixels; tile 8 by default, 2 for the close-up check, where every face is gathered); at
// least 95% of hit pixels have n >= kCacheShowSamples (shown, or gathered that long).
inline constexpr uint32_t kCacheReferenceBounces = 16;
struct CacheReferenceResult {
    uint64_t hitPixels = 0;
    uint64_t showing = 0;       // hit pixels with n >= kCacheShowSamples (shown or gathered)
    uint64_t failedZ = 0;       // analytic mode
    double bias[3] = {0, 0, 0}; // relative, per channel
    double tileRmse = 0.0;      // image mode
    std::string failure;        // empty if passed
    bool passed() const { return failure.empty(); }
};
CacheReferenceResult checkCacheReference(uint32_t width, const std::vector<VisibilityTexel>& texels,
                                         const std::vector<GpuHistory>& history,
                                         const std::vector<vec3>* reference, vec3 analytic,
                                         uint32_t tile = 8);

// Revisit: `before` is the history after the still view converged, `after` the first frame
// after the camera turned away for some frames and back to exactly the same camera. Passes if
// at least 95% of the hit pixels of `after` are cache-backed (n >= kCacheSeedSamples: shown,
// or a gather pixel seeded from its entry) and the
// relative RMSE of 8x8-tile luminance means of `after` against `before` is <= 0.05.
struct CacheRevisitResult {
    uint64_t hitPixels = 0;
    uint64_t showing = 0;       // hit pixels with n >= kCacheSeedSamples (cache-backed)
    double tileRmse = 0.0;
    std::string failure;
    bool passed() const { return failure.empty(); }
};
CacheRevisitResult checkCacheRevisit(uint32_t width, const std::vector<VisibilityTexel>& texels,
                                     const std::vector<GpuHistory>& before,
                                     const std::vector<GpuHistory>& after);

// Shadow update after the occluder moved: `shadowBefore[i]` / `shadowAfter[i]` (1 / 0) tell
// whether pixel i's hit point (texel of the final frame) was in the occluder's sun shadow
// before / after the move (the app traces a CPU ray from the hit point towards the sun
// direction against the old and the new tree). Regions: nowLit (1 -> 0), nowShadowed
// (0 -> 1), unchanged-lit and unchanged-shadowed (both 1 or both 0), over floor pixels only
// (`floor[i]`). Passes if each of nowLit and nowShadowed has at least 64 pixels and in every
// region with at least 64 pixels the mean luminance of `history` is within 10% of the mean
// luminance of `reference` (the M4 CPU reference of the moved scene) over the same pixels.
struct CacheShadowResult {
    uint64_t regionPixels[4] = {0, 0, 0, 0}; // nowLit, nowShadowed, lit, shadowed
    double relError[4] = {0, 0, 0, 0};       // (mean lum shown - mean lum ref) / mean lum ref
    std::string failure;
    bool passed() const { return failure.empty(); }
};
CacheShadowResult checkCacheShadow(const std::vector<GpuHistory>& history,
                                   const std::vector<vec3>& reference,
                                   const std::vector<uint8_t>& floor,
                                   const std::vector<uint8_t>& shadowBefore,
                                   const std::vector<uint8_t>& shadowAfter);

// Equal-frame noise. Noise is measured without a reference: the same view rendered twice
// with different seeds (1 and 2; a seed change resets the cache and the history), F frames
// each; noise = sqrt(mean over hit pixels and channels of (a - b)^2 / 2) / mean over hit
// pixels of lum((a + b) / 2) (relativeNoise). That excludes the reference's own noise, the
// face-average vs per-point difference and the estimands (the cache is infinite-bounce, the
// plain path tracer maxBounces). Measured for the cache on and off at the same F.
// Passes if noiseCache <= 0.9 * noisePlain. In the test scene (box 64 at 96x54) a face covers
// about 1.5 pixels, so the cache pools little across pixels; its gain is the infinite-bounce
// reads and the young-entry boost, and the growth weight costs nEff = n (2g - 1) / g^2.
// Measured on lavapipe: 0.785 at F = 32, 0.80 at F = 64; the limit leaves room for other
// drivers and catches a cache that adds noise. Equal time is reported, not tested: lavapipe timings do not
// represent GPUs.
double relativeNoise(const std::vector<VisibilityTexel>& texels, const std::vector<vec3>& a,
                     const std::vector<vec3>& b);
// Kept for logging: relative RMSE against a reference (sqrt(mean over hit pixels and
// channels of (img - ref)^2) / mean luminance of ref over hit pixels).
double relativeRmse(const std::vector<VisibilityTexel>& texels, const std::vector<vec3>& image,
                    const std::vector<vec3>& reference);

} // namespace tv
