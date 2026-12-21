#pragma once
// Chunked, editable voxel world (M8, docs/PLAN.md §2.3 and §6). The authoritative CPU copy
// of the scene, laid out exactly as the GPU buffers are, so an edit uploads only what it
// changed.
//
// Chunks. A chunk is a level-4 cell (kChunkLevel: 256^3 voxels, 0.64 m), stored as its own
// VoxelTree(kChunkLevel) for editing. The flat arrays the renderer reads (view(), lodNodes(),
// lodRecords()) are assembled from the chunks:
//   - Top region: the root (node 0) and every node at level >= kChunkLevel, chunk roots
//     included (a chunk root is the level-4 node in its parent's child run). Laid out like
//     VoxelTree::compact() (runs placed depth first, children in bit order), node 0 = root.
//   - One block per non-empty chunk: the nodes below its root (levels kChunkLevel - 1 .. 1)
//     in compact() order, and its attributes in a separate attribute block; childBase values
//     are absolute indices into the flat arrays. A chunk root's childBase points at the first
//     node of its block.
// So the flat arrays satisfy format.hpp and are a valid TreeView (`view()`), equal in content
// to the tree that holds the same voxels (any get(), ray cast or LOD query agrees).
//
// Edits (set, erase, writeBrick, fillBox, eraseBox, fillSphere, eraseSphere, buildRegion,
// with VoxelTree's semantics and clipping) change only the chunk trees and mark touched
// chunks dirty. An edit that changes a voxel within 1 voxel of a chunk face also marks the
// chunk across that face LOD-dirty (its border voxels' face weights and exposure change; its
// voxels do not). Nothing in the flat arrays changes until commit().
//
// commit(options) (once per frame, before rendering):
//   1. Ready chunks: a dirty chunk is ready when options.settleSeconds == 0, or
//      options.now - lastEdit >= settleSeconds, or it has received more than
//      settleMaxExtraEdits edits since it became dirty (the settle window: "if another edit
//      comes within 300 ms, wait for it, up to 2 more"). LOD-dirty chunks are always ready.
//      At most options.maxChunks ready chunks are rebuilt (oldest first by the time they
//      became dirty, ties by chunk coordinate z, y, x); the rest stay dirty for later
//      commits. maxChunks == 0 = no limit.
//   2. Each rebuilt dirty chunk: its block is written anew (compact order) into a block of
//      the flat arrays (the old block is kept if the new content fits its class; a block more
//      than 1.5 times the size the content needs is cut down in place and its tail freed;
//      otherwise it is freed and a new one allocated); an emptied chunk frees its blocks and
//      leaves the top region.
//   3. If the set of non-empty chunks changed, the top region is rebuilt whole; otherwise
//      only the rebuilt chunk roots are rewritten (mask, childBase).
//   4. LOD: for each rebuilt or LOD-dirty chunk, LodBuilder::subtree over its root writes
//      the NodeLod entries of its root and block and the chunk's records (in its record
//      block; recordBase values rebased to absolute indices). The packing of step 2 and
//      this subtree LOD run on the workers (see "Background workers"). Then every top node
//      on the path from those chunk roots to the root is rebuilt with LodBuilder::node, children
//      first (the sums of top nodes and chunk roots are kept, so untouched siblings are not
//      revisited). Equal to buildLod(view(), materials) up to the placement of records.
//   5. Light: if any rebuilt chunk changed which voxels are emissive (before or after),
//      CommitResult::lightsChanged is set (the caller rebuilds its light list).
// Allocation: each flat array has an arena over [base, highWater): blocks of whole size classes and free
// extents, in address order, tile it without gaps. A block of n elements has the size of the smallest
// class >= n (poolBlockSize): exact for n <= 8 (1, 2, 4, 8), above that four per octave, 2^k * {1, 1.25,
// 1.5, 1.75} for k >= 3 (8, 10, 12, 14, 16, 20, 24, 28, 32, 40, ...), so the padding is at most 25 % (about
// 12 % on average). Free space is a coalescing set of extents (a freed block merges with the free extents
// next to it; an extent that reaches the high water lowers it), kept by position and by length. An
// allocation takes the free extent of the least length >= its size (the lowest on ties), splits it and
// leaves the rest free; with none it grows the high water. The top region and its records sit at the start
// of their arrays with spare capacity. When an array would exceed its capacity, its capacity grows (x1.5,
// rounded up to a power of two) and CommitResult::nodesGrown/attrsGrown/lodRecordsGrown ("resized") is set
// (the caller reallocates its GPU buffer and uploads that array whole). compact() re-lays everything out
// with no free extents (size-class padding inside blocks and the top region's spare slots hold stale data
// that nothing reads), with spare capacity (size * 1.25 or 4 typical chunk blocks more, whichever is
// larger, rounded up to a power of two) so ordinary edits after it do not grow an array.
//
// Compaction (M14d; CommitOptions::compactBytes, commit step 6). A streaming world churns chunks
// between tiers, so free extents pile up between the blocks; without compaction the high water never falls
// and the GPU buffers never shrink. After the commit's integration (never after a full re-layout, which
// is tight), per array (nodes with lodNodes, attrs, lod records):
//   - It is compacted while its free elements exceed 25 % of its extent (hw - base) and also a minimum:
//     the larger of 1 MiB and 8 typical blocks (the mean class size of its live blocks).
//   - A step looks at the 32 live blocks with the highest `first`, highest first, and moves the first that
//     can: its `used` elements go into the lowest-addressed free extent below it that holds
//     poolBlockSize(used) elements, as a block of exactly that size (excess padding is dropped; nothing
//     moves into a larger class); the rest of the extent stays free. If none of the 32 has such an extent
//     (every hole below is smaller than the blocks above it), the first with a free extent directly below it
//     slides down to the start of that extent (the copy overlaps the old block), which moves the hole up. The
//     old space is freed, merged with its free neighbours, and hw falls if it was at the top. The chunk's
//     stream accounting is refreshed.
//   - Everything that points into the moved block is rebased: for a node block the childBase of its
//     internal nodes (levels >= 2, not truncated) and of the chunk root's top node, and the parallel
//     lodNodes; for an attribute block the childBase of the chunk's level-1 nodes (each listed alone);
//     for a record block the recordBase of the chunk's NodeLods (the block's lodNodes and the chunk root's,
//     whose NodeLod is in the top region). The moved and rebased ranges are listed in CommitResult like a
//     rebuilt chunk's, so the caller uploads them in place. Voxels do not change: chunksChanged does not
//     list moved chunks.
//   - The budget counts upload bytes: a step charges its moved elements (times their element bytes) plus
//     the rebased entries it lists. A step is taken while it fits in what is left of compactBytes; the
//     first step of a commit may take up to twice compactBytes (one block), so a block larger than the
//     budget still moves. CommitResult::compactUploadBytes is the total charged (an edit's ranges that
//     overlap a compaction's merge, so the commit's real upload can be less). The three arrays take turns;
//     at most 1024 steps per commit. Chunks with a job in flight move like others: jobs carry
//     chunk-local indices and results are placed into the chunk's current blocks at integrate time.
// Ranges beyond an array's high water (written and then moved or freed in the same commit) are dropped
// from CommitResult. validate() checks the arenas: live blocks and free extents tile [base, hw), free
// extents are coalesced, indexes agree.
// Shrinking. After compaction, an array whose high water is below 25 % of its capacity is resized to
// compact()'s capacity rule (above; the typical block is the mean live block), if that saves at least 25 %
// of the capacity and CommitOptions::shrinkMinBytes (8 MiB) and the array was not resized (grown or
// shrunk) in the last 400 commits and, when commits carry a time (CommitOptions::now > 0), the last 10
// seconds. The *Grown flag is set and the caller uploads the array whole into a buffer of the new (smaller)
// capacity. compactBytes == 0 turns compaction and shrinking off (the high water then falls only when the
// block at the top is freed, and at compact()).
//
// Background workers (rebuilds off the main thread). The heavy part of a chunk rebuild
// (packing its block and building its LOD) runs on a pool of worker threads:
//   - Submit (in commit, for each ready chunk, within the budget): the chunk's tree is
//     copied (tight, compact order) together with its border: for each of its 6 face
//     neighbours the World holds (Full or retained), the 64 x 64 level-1 masks of the
//     neighbour's layer touching the shared face (0 where empty or outside the world). Only
//     those masks are copied here; the 6-face snapshot is assembled on the worker, which also
//     generates the faces the source provides, so a queued job holds no snapshot. The chunk
//     becomes clean (later edits make it dirty again). At most one job per chunk is in flight;
//     a chunk that is dirty while its job runs is submitted again after that job's result is
//     integrated. An unbounded submission (wait) takes the candidates grouped by chunk column,
//     so a source that caches the terrain heights of a few columns builds each once.
//     While a wait commit blocks for its results, the calling thread runs queued jobs too
//     (M13d), so all cores work during a settle; results are integrated in the same order as
//     without it (the committed world is identical).
//   - Sourced chunks (M13d): the worker generates the chunk's own content first; if it is
//     empty, the job ends there (no border faces are generated for it, the same result as
//     before: an empty chunk commits nothing).
//   - Worker: packs the copy into a local block (nodes in compact order with chunk-local
//     childBase: node indices relative to the block, attribute indices relative to the
//     attribute block), builds the LOD of the copy with LodBuilder::subtree(copy, root 0,
//     kChunkLevel, 0, ..., border from the snapshot) and returns block, attributes, NodeLods,
//     records (local recordBase) and the root's LodSums. Workers never read the World.
//   - Integrate (in commit, before submitting): every finished job's result is placed into
//     blocks of the flat arrays, indices rebased, then top region and ancestor LOD steps 3
//     and 4 run on the main thread for all integrated chunks. A result is always integrated
//     (it is a consistent past state of the chunk); the chunk stays dirty if it was edited
//     after the snapshot.
// Consistency: a border snapshot can be older than its neighbour's integrated voxels only if
// that neighbour was edited at its border after the snapshot, which marks this chunk
// LOD-dirty again; so once edits stop and the jobs drain, the arrays equal those of a
// blocking build (validate() holds).
// CommitOptions::wait = true blocks until every dirty chunk (regardless of budget and settle
// window) has been rebuilt and integrated:
// fromTree, compact, tests and scripted checks use it. Otherwise commit never waits for a
// worker: a chunk's rebuild typically appears one or two commits after its edit.
// workerThreads (constructor): 0 = max(1, hardware_concurrency - 1); 1 = still a background
// thread. The public API is not thread-safe (main thread only).
//
// Streaming (M12, stream.hpp, truncate.hpp, docs/PLAN.md §6 "As built (M12)"). Every chunk
// has a committed tier (ChunkTier): chunks made by edits or fromTree are Full. requestTier()
// asks for another one; requests are jobs like dirty chunks (same budget, maxChunks, and
// workers) and are submitted after the dirty chunks of the commit, nearest `priority` first.
//   - Content of a request: the chunk's retained full tree if it has one (a chunk that was
//     edited, or made by fromTree/edits in a World without a source, keeps its full tree in
//     CPU memory when it leaves Full: the source could not give it back), else the source
//     (setSource) generates it on the worker. A chunk with neither (no source, never had
//     content) becomes Absent.
//   - The worker builds the full chunk's block and subtree LOD exactly as for an edit, with
//     the border taken from the neighbours: a Full neighbour's tree (its layer read on the
//     main thread at submit, as in an edit), a retained tree, or the source's generate() on
//     the 4-voxel layer touching the face. For a coarse tier it then truncates the result (truncateTree on
//     the chunk's tree with keepLevel = tier: L4 keeps only the chunk root, flagged
//     truncated, and the chunk's block is empty) and returns that instead.
//   - Integration places the result like a rebuilt chunk; the chunk root's sums are those
//     of the full content, so the top region's LOD (and the image) is as if the chunk were
//     Full. A chunk with no solid voxel after generation takes no space but keeps the tier
//     it was asked for (chunkTier() reports it, StreamStats::chunks does not count it), so a
//     conservative source bound does not make the policy ask for it again; a later request
//     for another tier is met at once (empty at every tier).
//   - A request for the committed tier (and no newer request) is dropped. A newer request
//     replaces an older one not yet submitted; a request made while a job for the chunk is
//     in flight is submitted after that result is integrated.
//   - LOD-dirty coarse chunks (a Full neighbour was edited at the border) are rebuilt the
//     same way (from the retained tree or the source).
// Edits only change Full chunks: an edit (or part of one) inside a chunk that is not Full is
// dropped and counted in editsDropped() (callers keep edits near the camera, where chunks are
// Full). Exception: in a World with a source, an edit inside a chunk that is not resident,
// has no job or request pending and for which the source has no content
// (!mayHaveContent) creates it as an empty Full chunk (building above the terrain works).
// An edited chunk keeps its full tree when it leaves Full even if the edits emptied it (an
// empty retained tree: the source's content must not come back), and its neighbours' borders
// read that tree, not the source.
// Light: CommitResult::lightsChanged is also set when a chunk with an emissive voxel in its
// full content becomes Full or stops being Full (coarse chunks are not in the light list). get()/readBrick() report non-Full chunks as empty. A Full chunk edited and then
// requested coarse keeps its full tree (retained) so a later Full request restores it.
// validate() checks coarse chunks against the truncation of their full content (regenerated
// from the retained tree or the source).
// view() of a World with coarse chunks has truncated nodes: traverse it with lodNodes()
// (lod.hpp, "Truncation"); hasTruncation() says whether any chunk is coarse.
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/lod.hpp"
#include "voxel/stream.hpp"
#include "voxel/tree.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {

inline constexpr uint32_t kChunkLevel = 4;
inline constexpr int32_t kChunkSize = 256; // levelSize(kChunkLevel)

struct CommitOptions {
    uint32_t maxChunks = 0;          // dirty chunks rebuilt per commit; 0 = all ready ones
    double now = 0.0;                // seconds, any monotonic clock (only differences used)
    double settleSeconds = 0.0;      // settle window; 0 = rebuild at the next commit
    uint32_t settleMaxExtraEdits = 2;
    bool wait = false;               // drain: rebuild and integrate every dirty chunk now
    uint64_t compactBytes = uint64_t(2) << 20; // M14d: most bytes the incremental compaction adds to a
                                     // commit's in-place uploads (moved blocks and rebased entries; the first
                                     // step may take up to twice that); 0 = no compaction or shrinking (see
                                     // "Compaction" above). Default 2 MiB: with the 16 MiB update staging
                                     // buffer, a typical edit still goes in place
    uint64_t shrinkMinBytes = uint64_t(8) << 20; // M14d: an array is shrunk only if that saves this much
    uint32_t waitBatch = 0;          // M14d: with wait, submit at most this many jobs at a time and
                                     // integrate them before the next batch (bounds the memory of a big
                                     // settle: queued jobs and finished results); 0 = all at once
};

// A range of elements [first, first + count) of one flat array.
struct ElementRange {
    uint32_t first = 0;
    uint32_t count = 0;
};

struct CommitResult {
    // Element ranges written in this commit, sorted by first, non-overlapping, adjacent
    // ranges merged. Free slots are never listed. Parallel arrays (nodes and lodNodes) are
    // listed separately: a NodeLod can change while its node does not (LOD-dirty chunks).
    std::vector<ElementRange> nodes;
    std::vector<ElementRange> attrs;
    std::vector<ElementRange> lodNodes;
    std::vector<ElementRange> lodRecords;
    // Arrays whose capacity changed (grew, or M14d shrank: "resized"): upload that array whole into a
    // new buffer of world.*Capacity().
    bool nodesGrown = false;
    bool attrsGrown = false;
    bool lodRecordsGrown = false; // lodNodes grow with nodes (same length)
    // M14d: what the incremental compaction of this commit added to the ranges above (bytes charged to
    // its budget: moved blocks and rebased entries) and its CPU time; for benchmarks to tell it from an
    // edit's upload.
    uint64_t compactUploadBytes = 0;
    double compactSeconds = 0.0;
    bool lightsChanged = false;
    // M11: min corners of the chunks whose voxels this commit integrated (the dirty chunks
    // rebuilt, emptied chunks included, and (M12) chunks whose tier changed; not
    // LOD-dirty-only chunks), sorted by z, y, x, no
    // duplicates. Their fine boxes (hw_boxes.hpp) may have changed; the coarse boxes may have
    // changed iff this is non-empty. A full world upload after construction is not a commit:
    // consumers rebuild everything then.
    std::vector<ivec3> chunksChanged;
    uint32_t chunksRebuilt = 0;      // results integrated in this commit (voxels changed)
    uint32_t chunksStreamed = 0;     // M12: tier-request results integrated in this commit
    uint32_t chunksLodRebuilt = 0;   // integrated results of LOD-dirty-only chunks
    uint32_t chunksPending = 0;      // dirty or LOD-dirty chunks not yet submitted
    uint32_t chunksInFlight = 0;     // jobs running after this commit
    double integrateSeconds = 0.0;   // main-thread time spent in this commit
    bool changed() const {
        return !nodes.empty() || !attrs.empty() || !lodNodes.empty() || !lodRecords.empty();
    }
    // M12: something to upload: changed() or an array grew (a commit can grow arrays and
    // re-lay them out without listing ranges; the caller then uploads the grown arrays whole).
    bool needsUpload() const { return changed() || nodesGrown || attrsGrown || lodRecordsGrown; }
};

// The block size (elements) the pools give a block of n elements: the smallest class >= n (see
// "Allocation"); 0 for n == 0. At most 1.25 n for n > 8, n rounded up to a power of two below.
uint32_t poolBlockSize(uint32_t n);

class World {
public:
    // kChunkLevel < rootLevel <= kMaxRootLevel (asserted). `materials` feeds the LOD
    // records (copied); it can be replaced with setMaterials (all LOD is rebuilt at the next
    // commit).
    World(uint32_t rootLevel, std::span<const LodMaterial> materials, uint32_t workerThreads = 0);
    // Splits `tree` into chunks and commits with wait (chunks built on the workers in
    // parallel). Laid out as compact() leaves them (no free slots, spare capacity).
    static World fromTree(const VoxelTree& tree, std::span<const LodMaterial> materials,
                          uint32_t workerThreads = 0);
    ~World();
    World(World&&) noexcept;
    World& operator=(World&&) noexcept;

    uint32_t rootLevel() const;
    int32_t extent() const { return levelSize(rootLevel()); }
    void setMaterials(std::span<const LodMaterial> materials);

    // Edits (VoxelTree semantics). Reads (get) see the edits at once, before commit.
    bool set(ivec3 p, VoxelAttr attr);
    bool erase(ivec3 p);
    std::optional<VoxelAttr> get(ivec3 p) const;
    // Brick at brickOrigin (a multiple of 4) as VoxelTree::readBrick: the 64-bit solid mask
    // (bit x + 4y + 16z) and, if attrs is non-null, its attributes in bit order. Like get(),
    // sees edits before commit. Outside the world: 0.
    uint64_t readBrick(ivec3 brickOrigin, std::vector<VoxelAttr>* attrs = nullptr) const;
    void writeBrick(ivec3 brickOrigin, uint64_t mask, const VoxelAttr* attrs);
    void fillBox(ivec3 minCorner, ivec3 maxExclusive, VoxelAttr attr);
    void eraseBox(ivec3 minCorner, ivec3 maxExclusive);
    void fillSphere(vec3 center, float radius, VoxelAttr attr);
    void eraseSphere(vec3 center, float radius);
    void buildRegion(ivec3 minCorner, ivec3 maxExclusive, const VoxelTree::BrickSampler& sampler);

    // Streaming (see above). setSource before requesting tiers of chunks that have no
    // retained tree. The source is shared with the workers (kept alive by the World).
    void setSource(std::shared_ptr<const ChunkSource> source);
    // Coarse generation (M13e; default on). A request for a coarse tier (L2/L3/L4) of a chunk
    // with no retained tree, from a source whose coarseLevels(keepLevel) = f >= 1, is generated
    // with generateCoarse at 4^f (border faces too, at the same size) instead of generate():
    // the worker builds the coarse tree's LOD (LodBuilder over the coarse chunk, rootLevel
    // kChunkLevel - f, the border's coarse level-1 masks from the source), maps coarse level
    // k to chunk level k + f, and truncates at keepLevel (coarse keepLevel - f). Sums scale to
    // full-resolution units: weight, albedoW, emissionW, normalW by 16^f (a coarse face is
    // 16^f voxel faces), count and the unweighted sums by 64^f; records are averages and
    // unchanged. contentVoxels counts 64^f per coarse voxel. Off: coarse tiers are generated
    // at full resolution and truncated (exact, M12). Checks that compare a streamed world with
    // the resident one (--stream-check, --verify on a stream) turn it off.
    // As built: generateCoarse boxes are multiples of 4 coarse voxels (the chunk: [0, 256 / 4^f);
    // a border face: the 4-voxel-thick slab touching it). A neighbour the World holds at full
    // resolution gives its border by majority (a coarse voxel solid iff at least half of its
    // column of the neighbour's 4 outermost voxel layers is). Truncation happens at coarse level
    // keepLevel - f >= 1 (truncateTree accepts keepLevel 1 for this), the nodes keep their
    // structure, so the committed chunk looks like the exact one. A chunk whose coarse tree is
    // empty commits nothing and keeps its tier but is not "known empty": a later request for
    // another tier is built, not met at once. validate() rebuilds coarse chunks the same way.
    // The setting applies to subsequent builds; chunks already committed keep what they were built
    // with (validate() rebuilds each with its own f).
    void setCoarseGeneration(bool on);
    void requestTier(ivec3 chunkMin, ChunkTier tier, float priority = 0.0f);
    ChunkTier chunkTier(ivec3 chunkMin) const;          // committed tier (Absent if none)
    ChunkTier requestedTier(ivec3 chunkMin) const;      // pending request, else committed
    bool hasTruncation() const;                          // any committed coarse chunk (O(1))
    struct StreamStats {
        uint32_t chunks[5] = {};      // committed chunks per tier (index = ChunkTier value)
        uint32_t requestsPending = 0; // tier requests not yet submitted
        uint32_t retained = 0;        // full trees kept for non-Full chunks
        uint64_t retainedBytes = 0;
        uint64_t editsDropped = 0;    // edits that hit a non-Full chunk (since construction)
        uint64_t generated = 0;       // whole chunks generated by the source on the workers,
                                      // any tier (border layers not counted; since construction)
        uint64_t contentVoxels = 0;   // solid voxels of the full content of every committed
                                      // chunk, whatever its tier (the world's size)
        // M14d: GPU scene bytes of the committed chunks (nodes with their LOD, attributes, LOD
        // records, each block at its arena size class, i.e. rounded up to the pool's classes, four per
        // octave; what the stream budget counts), in total and per tier (index = ChunkTier), and
        // the arenas' reserved extent (high water: the used bytes plus the free blocks between).
        uint64_t gpuBytes = 0;
        uint64_t tierBytes[5] = {};
        uint64_t reservedBytes = 0;
        uint64_t capacityBytes = 0; // the flat arrays' allocated capacity (power-of-two spare included)
        // M14d compaction: bytes of blocks moved since construction, the free bytes between the blocks
        // (all arrays), and per array (0 nodes with lodNodes, 1 attrs, 2 lod records) the extent
        // (hw - base), its free bytes, the compaction threshold (free bytes above it, and above 25 % of
        // the extent, start a compaction) and the capacity.
        uint64_t compactMovedBytes = 0;
        uint64_t usedBytes = 0; // the committed blocks' elements in use (gpuBytes without class padding)
        uint64_t pow2Bytes = 0; // what gpuBytes would be with power-of-two classes (the pools' rule before M14d)
        uint64_t freeBytes = 0;
        struct ArenaStats {
            uint64_t extentBytes = 0, freeBytes = 0, thresholdBytes = 0, capacityBytes = 0;
            uint64_t movedBytes = 0; // bytes of blocks the compaction moved in this array since construction
        };
        ArenaStats arenas[3] = {};
        StreamBudgetReport budget; // the last report given to setBudgetReport
    };
    StreamStats streamStats() const; // O(1) (counters kept by commit)
    // M14d: the GPU scene bytes of the committed chunk at chunkMin (0 if none, or empty); see StreamStats.
    uint64_t chunkGpuBytes(ivec3 chunkMin) const;
    // M14d: the stream policy's budget result, kept for streamStats() (the overlay and the benchmark).
    void setBudgetReport(const StreamBudgetReport& report);

    bool dirty() const; // any chunk dirty, LOD-dirty, requested or in flight
    CommitResult commit(const CommitOptions& options = {});
    // Re-lays the flat arrays out with no free blocks (as fromTree does). Invalidates
    // indices; the caller uploads everything. Pending edits are committed first.
    void compact();

    // The committed state (as of the last commit).
    TreeView view() const;
    std::span<const Node> nodes() const;
    std::span<const VoxelAttr> attrs() const;
    std::span<const NodeLod> lodNodes() const;     // parallel to nodes()
    std::span<const LodRecord> lodRecords() const; // at least one entry
    // Capacity of each flat array (elements): GPU buffers sized to these hold every commit
    // until a *Grown flag is set.
    uint32_t nodeCapacity() const;
    uint32_t attrCapacity() const;
    uint32_t lodRecordCapacity() const;

    uint32_t chunkCount() const; // non-empty chunks (committed)
    uint64_t voxelCount() const; // solid voxels (including uncommitted edits)

    // Checks: the flat arrays satisfy format.hpp; every top node and chunk block is laid out
    // as described above; each chunk's flat content equals its chunk tree; no live slot is
    // also free; lodNodes()/lodRecords() equal buildLod(view(), materials) node for node
    // (records by content). Logs the first problem with TV_LOG_ERROR and returns false.
    // Slow (rebuilds LOD); for tests and --verify.
    bool validate() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace tv::voxel
