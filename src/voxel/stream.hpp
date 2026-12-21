#pragma once
// Streaming (M12, docs/PLAN.md §6 "As built (M12)"): chunk sources and the distance policy
// that picks each chunk's tier.
//
// Tiers (ChunkTier). A resident chunk is either Full (every voxel, editable) or coarse: tier
// L2 / L3 / L4 keeps the chunk's nodes of level >= 2 / 3 / 4 (truncate.hpp), so the
// traversal stops inside it at cells of truncatedCellSize(tier) = 8 / 32 / 128 voxels or
// larger. Absent = not resident (draws nothing).
//
// Policy (StreamPolicy::desiredTier). For the chunk with min corner chunkMin, let d be the
// distance from the camera to the chunk's box [chunkMin, chunkMin + 256) (0 inside),
// minus `prefetch` (clamped at 0). With scale = lodScale(streamBias, tanHalfFovY, height)
// (lod.hpp), the chunk gets the coarsest tier t in {L4, L3, L2} with
//     d * scale >= truncatedCellSize(t) * (1 + kStreamSafety)
// and Full if none qualifies; a detail floor (StreamSettings::minCell = m >= 2, the world's
// LodView::minCell) also allows every tier t with truncatedCellSize(t) <= m at any distance
// (the coarsest such tier is the least the chunk gets), since the floor already draws those
// groups as leaves, but only for chunks with d >= StreamSettings::floorNear (nearer chunks
// keep the distance rule, so they can be Full and editable); Absent if d > viewDistance (viewDistance <= 0: unlimited) or
// the source has no content there. Every point of the chunk is at least d from the camera,
// so every group of a truncated node satisfies lodIsLeaf at lodScale(streamBias): with
// lodBias >= streamBias (and a still camera, prefetch 0) a fully streamed view is the same
// image as the fully resident world (truncate.hpp). A larger streamBias trades visible
// coarsening at mid distance for memory.
//
// Hysteresis (StreamPolicy::update): a chunk is moved to a finer tier as soon as the policy
// asks; it is moved to a coarser tier (or Absent) only when the policy asks for it with d
// shrunk by kStreamHysteresis (d / kStreamHysteresis still qualifies), so a camera hovering
// at a threshold does not make a chunk flip every frame.
//
// GPU memory budget (M14d, StreamBudget). The distance policy alone can ask for more than a card
// holds (the 160 m world on a 4 GB GTX 1650). With StreamBudget::bytes set, update() projects the
// bytes of the chunks it wants resident (the committed bytes of a chunk at its committed tier; the
// tier's mean, or the committed bytes scaled by the ratio of the tiers' means, for a chunk that
// changes tier) and, when the projection exceeds the budget, coarsens the farthest chunks first:
// every chunk wanted finer than L2 goes to L2 farthest first until the projection is back under
// kStreamBudgetLow * budget, then the same for L3, then L4, and last the farthest chunks are
// dropped (Absent). Chunks nearer than StreamSettings::floorNear are never touched (the editing
// reach stays Full). Hysteresis: the limit starts when the projection exceeds the budget and
// ends only after kStreamBudgetDwell updates and when a conservative projection of the unconstrained
// wants (real committed bytes where known; for a chunk changing tier its tier's mean, or its committed
// bytes scaled by the ratio of the tiers' means if that is more) is back under kStreamBudgetLow * budget;
// while it holds, the chunks are re-chosen to that lower target every run (a pure function of the camera,
// the sizes and the settings), so a hovering camera does not make chunks flip.
#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

#include "core/math.hpp"
#include "voxel/tree.hpp"

namespace tv::voxel {

enum class ChunkTier : uint8_t { Absent = 0, Full = 1, L2 = 2, L3 = 3, L4 = 4 };

inline constexpr float kStreamSafety = 1.0f / 64.0f; // float rounding margin of the policy
inline constexpr float kStreamHysteresis = 1.25f;
inline constexpr double kStreamBudgetLow = 0.9; // the budget's hysteresis band (fraction of the budget)
inline constexpr uint32_t kStreamBudgetDwell = 8; // policy updates a started limit lasts at least

// Where streamed content comes from. Deterministic and thread-safe: World calls generate()
// on its worker threads, concurrently.
class ChunkSource {
public:
    virtual ~ChunkSource() = default;
    // All content lies inside [boundsMin, boundsMax) (voxels, world coordinates).
    virtual ivec3 boundsMin() const = 0;
    virtual ivec3 boundsMax() const = 0;
    // False only if the chunk at chunkMin (a multiple of 256) certainly has no solid voxel.
    // Main thread; must be cheap (well under 1 ms per chunk column even the first time).
    virtual bool mayHaveContent(ivec3 chunkMin) const = 0;
    // y range [yMin, yMax) (voxels) holding all content of the column of chunks at (x, z)
    // (chunk-column min corner, multiples of 256), or false if it has none. Conservative;
    // StreamPolicy::update visits only the chunks of that range. Called on the main thread;
    // must be cheap (well under 1 ms per column even the first time). Default: the bounds.
    virtual bool contentRange(int32_t x, int32_t z, int32_t& yMin, int32_t& yMax) const {
        (void)x; (void)z;
        yMin = boundsMin().y;
        yMax = boundsMax().y;
        return true;
    }
    // Writes the chunk's voxels inside the chunk-local box [localMin, localMax) (within
    // [0, 256)^3) into `chunk` (a VoxelTree of level kChunkLevel in chunk-local coordinates,
    // world voxel = chunkMin + local). Voxels of `chunk` outside the box are left alone.
    // World uses sub-boxes to read a neighbour's border layer without generating it whole.
    virtual void generate(ivec3 chunkMin, ivec3 localMin, ivec3 localMax, VoxelTree& chunk) const = 0;

    // Coarse generation (M13e, optional). A source that returns f >= 1 from
    // coarseLevels(keepLevel) can produce the chunk at a reduced resolution for a coarse tier:
    // generateCoarse(chunkMin, f, localMin, localMax, coarse) writes a tree of rootLevel
    // kChunkLevel - f whose voxel (x, y, z) stands for the cube 4^f (x, y, z) + [0, 4^f)^3 of
    // the chunk (chunk-local), over the coarse box [localMin, localMax) (coarse units,
    // within [0, 256 / 4^f)^3; outside the box left alone, as generate). Its content is the
    // source's own approximation of the chunk at that size (e.g. a mesh voxelized at
    // 1/4^f density; a box-shaped ground: a coarse voxel is the LOD collapse of its cube, which
    // is computable exactly). The closer a coarse voxel is to the collapse (lod.hpp: recursive
    // majority) of the full content the closer the drawn chunk is to the truncated full chunk,
    // but only a source that can evaluate the collapse exactly gets the identical one; so a
    // coarse-generated chunk is drawn close to, not necessarily identical with, the truncated
    // full chunk (docs/PLAN.md §6.5 "Coarse
    // generation"). f must satisfy 1 <= f <= keepLevel - 1 (keepLevel = the tier: L2 2, L3 3,
    // L4 4), so the truncated nodes' groups still come from coarse level-1 nodes. Default: 0
    // (not supported; World generates at full resolution). Thread-safe like generate.
    virtual uint32_t coarseLevels(uint32_t keepLevel) const { (void)keepLevel; return 0; }
    virtual void generateCoarse(ivec3 chunkMin, uint32_t levels, ivec3 localMin, ivec3 localMax,
                                VoxelTree& coarse) const {
        (void)chunkMin; (void)levels; (void)localMin; (void)localMax; (void)coarse;
    }
};

struct StreamSettings {
    float streamBias = 2.0f;     // pixels per truncated cell (>= lodBias would be invisible)
    float viewDistance = 0.0f;   // voxels; 0 = unlimited
    float prefetch = 0.0f;       // voxels subtracted from d (motion margin)
    int32_t minCell = 0;         // M13c detail floor (= the renderer's LodView::minCell)
    float floorNear = 0.0f;      // voxels: the tier floor applies only at d >= floorNear
};

// What the last update() did under a budget, as the overlay and the benchmark report it
// (World::setBudgetReport / StreamStats::budget).
struct StreamBudgetReport {
    uint64_t bytes = 0;     // the budget; 0 = none
    bool limited = false;   // being enforced
    bool exceeded = false;  // over the budget with nothing left to coarsen
    uint64_t wanted = 0;    // projected bytes of what the distance policy wanted
    uint64_t projected = 0; // ... after the budget
    uint32_t coarsened = 0; // chunks given a coarser tier than wanted
    uint32_t dropped = 0;   // chunks dropped for the budget
};

// The GPU memory budget of StreamPolicy::update (see the top of this file). The caller fills the
// inputs from the World and keeps the object between runs (`limited` is the hysteresis state).
struct StreamBudget {
    uint64_t bytes = 0; // budget for the chunks' GPU scene bytes; 0 = none
    // Committed state of a chunk (the World's chunkTier / chunkGpuBytes).
    std::function<ChunkTier(ivec3)> committedTier;
    std::function<uint64_t(ivec3)> committedBytes;
    // Committed totals per tier (index = ChunkTier): bytes and chunk counts, for the per-tier means
    // that estimate a chunk at another tier (a tier with fewer than 4 chunks uses defaultTierBytes).
    uint64_t tierBytes[5] = {};
    uint32_t tierChunks[5] = {};
    // Mean bytes of a chunk of each tier before there is a sample (Full, L2, L3, L4): what the heightfield
    // terrain measures (M14d, a 256^3 chunk counted at the arenas' size classes of four per octave: Full
    // 1.3 - 1.5 MiB near the ground, L2 ~29 KiB, L3 ~1 KiB, L4 less; with power-of-two classes they were
    // 2.1 - 2.5 MiB and ~43 KiB).
    uint64_t defaultTierBytes[5] = {0, uint64_t(1536) << 10, uint64_t(32) << 10, uint64_t(2) << 10, 1024};
    // State and results of the last update().
    bool limited = false;       // in/out: the budget is being enforced
    uint32_t limitedRuns = 0;   // in/out: updates since the limit started (it ends after kStreamBudgetDwell)
    uint64_t wanted = 0;        // out: projected bytes of the tiers the distance policy wanted
    uint64_t projected = 0;     // out: projected bytes after the budget
    uint32_t coarsened = 0;     // out: chunks given a coarser tier than wanted
    uint32_t dropped = 0;       // out: chunks dropped (Absent) for the budget
    bool exceeded = false;      // out: still over the budget (every unprotected chunk is at L4 or dropped)
    bool exceededLogged = false; // caller's: exceeded was last reported (to log only the changes)
    // The bytes each chunk had at each tier it was committed at (update() records them every run, keyed by the
    // chunk's min corner): a chunk demoted for its size is then estimated at its real size at the finer tier,
    // not by the tier's mean, which is how a heavy chunk used to flip between two tiers every run.
    std::unordered_map<uint64_t, std::array<uint64_t, 5>> known;
    static uint64_t chunkKey(ivec3 c) {
        return (uint64_t(uint32_t(c.x >> 8) & 0x1FFFFFu) << 42) | (uint64_t(uint32_t(c.y >> 8) & 0x1FFFFFu) << 21) |
               uint64_t(uint32_t(c.z >> 8) & 0x1FFFFFu);
    }
    // Mean bytes of a chunk of tier t (1..4).
    double meanBytes(ChunkTier t) const;
    StreamBudgetReport report() const { return {bytes, limited, exceeded, wanted, projected, coarsened, dropped}; }
};

// One chunk of StreamPolicy::applyBudget.
struct StreamBudgetItem {
    ivec3 chunkMin{};
    float distance = 0.0f;
    ChunkTier committed = ChunkTier::Absent; // committed tier
    uint64_t committedBytes = 0;
    // Bytes this chunk had when it was last committed at each tier (index = ChunkTier; 0 = never seen):
    // the real size of a tier the chunk is not at now (StreamBudget::known, filled by update()).
    uint64_t known[5] = {};
    ChunkTier target = ChunkTier::Absent;    // in: wanted; out: after the budget
    bool protectedNear = false;              // never coarsened (nearer than floorNear)
};

struct StreamRequest {
    ivec3 chunkMin{};
    ChunkTier tier = ChunkTier::Absent;
    float distance = 0.0f; // d of the policy (priority: nearer first)
};

class StreamPolicy {
public:
    // Pure function of the inputs (no hysteresis). scale = lodScale(streamBias, ...).
    static ChunkTier desiredTier(ivec3 chunkMin, vec3 camera, float scale, const StreamSettings& s,
                                 bool hasContent);
    // Requests for every chunk of the source's bounds whose tier should change from
    // `current` (a function chunkMin -> committed or requested tier), applying the hysteresis
    // rule, sorted by distance (ties z, y, x). Only the chunks inside each column's
    // contentRange are visited, and of those only the ones with mayHaveContent: a chunk without
    // source content is never requested, neither Absent nor coarse, so edited chunks above the
    // terrain survive (the World decides when to release them). Chunks with content beyond
    // viewDistance (+ hysteresis) are requested Absent as usual.
    // Cost: one contentRange per chunk column of the bounds (the source caches it), then one
    // desiredTier per visited chunk; callers run it when the camera has moved or tiers changed.
    // `budget` (optional, M14d): enforced as described at the top; its inputs must be filled.
    static std::vector<StreamRequest> update(const ChunkSource& source, vec3 camera, float scale,
                                             const StreamSettings& s,
                                             const std::function<ChunkTier(ivec3)>& current,
                                             StreamBudget* budget = nullptr);
    // The budget step of update() on its own (for tests): changes the `target`s of `items` so that the
    // projection fits budget.bytes, updating budget.limited and the result fields.
    static void applyBudget(std::vector<StreamBudgetItem>& items, StreamBudget& budget);
};

} // namespace tv::voxel
