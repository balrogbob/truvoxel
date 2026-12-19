#include "voxel/world.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

#include "core/log.hpp"

namespace tv::voxel {
namespace {

// Records reserved per top node in the top records region (own cell + up to 8 groups).
constexpr uint32_t kTopSlot = 9;
constexpr uint32_t kMinTopCap = 64;
constexpr uint32_t kSnapSize = 64 * 64; // level-1 cells per chunk face

uint32_t defaultWorkers() {
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 1 ? hc - 1 : 1u;
}

ivec3 vmin(ivec3 a, ivec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
ivec3 vmax(ivec3 a, ivec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

uint64_t chunkKey(ivec3 c) {
    return uint64_t(uint32_t(c.x)) | (uint64_t(uint32_t(c.y)) << 16) | (uint64_t(uint32_t(c.z)) << 32);
}
ivec3 chunkOf(ivec3 p) { return {p.x >> 8, p.y >> 8, p.z >> 8}; }
ivec3 chunkOrigin(ivec3 cc) { return cc * kChunkSize; }

// Digit of chunk coordinate cc selecting the child (at childLevel) of its ancestor.
uint32_t childDigit(ivec3 cc, uint32_t childLevel) {
    const uint32_t s = 2u * (childLevel - kChunkLevel);
    return uint32_t((cc.x >> s) & 3) + 4u * uint32_t((cc.y >> s) & 3) + 16u * uint32_t((cc.z >> s) & 3);
}

uint8_t classOf(uint32_t n) { return static_cast<uint8_t>(std::bit_width(n - 1u)); }

// A block of an arena: `used` live elements at `first` inside a class of 1 << cls elements.
struct Block {
    uint32_t first = 0;
    uint32_t used = 0; // 0 = no block
    uint8_t cls = 0;
};

// Size-class allocator over [base, highWater) of one flat array.
struct Arena {
    uint32_t base = 0;
    uint32_t hw = 0;
    std::array<std::vector<uint32_t>, 33> freeList{};

    void reset(uint32_t newBase) {
        base = hw = newBase;
        for (auto& f : freeList)
            f.clear();
    }
    uint32_t take(uint32_t n, uint8_t& cls) {
        cls = classOf(n);
        auto& f = freeList[cls];
        if (!f.empty()) {
            const uint32_t r = f.back();
            f.pop_back();
            return r;
        }
        const uint32_t r = hw;
        hw += uint32_t(1) << cls;
        return r;
    }
    void give(Block& b) {
        if (b.used != 0)
            freeList[b.cls].push_back(b.first);
        b = Block{};
    }
};

// A chunk's block in block-relative indices: nodes (children run of the chunk root first),
// attributes, and leaf[i] = 1 when node i is at level 1 (its childBase indexes attrs).
struct Layout {
    std::vector<Node> nodes;
    std::vector<VoxelAttr> attrs;
    std::vector<uint8_t> leaf;
    uint64_t rootMask = 0;
};

// Appends the children run of a node (mask, childBase) at `level` to out, depth first (a run
// is placed when its parent is visited), children in bit order. Returns the run's first index
// in out (attrs for level 1).
uint32_t emitChildren(const Node* N, const VoxelAttr* A, uint64_t mask, uint32_t childBase,
                      uint32_t level, Layout& out) {
    const uint32_t n = uint32_t(std::popcount(mask));
    if (level == 1) {
        const uint32_t base = uint32_t(out.attrs.size());
        for (uint32_t k = 0; k < n; ++k)
            out.attrs.push_back(A[childBase + k]);
        return base;
    }
    const uint32_t base = uint32_t(out.nodes.size());
    out.nodes.resize(base + n);
    out.leaf.resize(base + n, 0);
    uint32_t k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) == 0)
            continue;
        const Node cs = N[childBase + k];
        out.nodes[base + k].setMask(cs.mask());
        out.leaf[base + k] = level == 2 ? 1 : 0;
        const uint32_t cb = emitChildren(N, A, cs.mask(), cs.childBase, level - 1, out);
        out.nodes[base + k].childBase = cb;
        ++k;
    }
    return base;
}

void layoutFromTree(const VoxelTree& t, Layout& L) {
    L = Layout{};
    const Node* N = t.nodes().data();
    L.rootMask = N[0].mask();
    emitChildren(N, t.attrs().data(), N[0].mask(), N[0].childBase, kChunkLevel, L);
}

void layoutFromFlat(const std::vector<Node>& N, const std::vector<VoxelAttr>& A, uint64_t mask,
                    uint32_t childBase, Layout& L) {
    L = Layout{};
    L.rootMask = mask;
    emitChildren(N.data(), A.data(), mask, childBase, kChunkLevel, L);
}

void addRange(std::vector<ElementRange>& v, uint32_t first, uint32_t count) {
    if (count != 0)
        v.push_back(ElementRange{first, count});
}

void mergeRanges(std::vector<ElementRange>& v) {
    std::sort(v.begin(), v.end(),
              [](const ElementRange& a, const ElementRange& b) { return a.first < b.first; });
    size_t out = 0;
    for (size_t i = 0; i < v.size(); ++i) {
        if (out > 0 && uint64_t(v[out - 1].first) + v[out - 1].count >= v[i].first) {
            const uint64_t end = std::max(uint64_t(v[out - 1].first) + v[out - 1].count,
                                          uint64_t(v[i].first) + v[i].count);
            v[out - 1].count = uint32_t(end - v[out - 1].first);
        } else {
            v[out++] = v[i];
        }
    }
    v.resize(out);
}

// Level-1 masks of the six face layers of a chunk's neighbours: face = axis * 2 + side (side 0:
// the -axis neighbour), entry u * 64 + v for the cell with the other two axes (b = axis + 1,
// c = axis + 2 mod 3) at 4u and 4v in the chunk's own coordinates.
using Snapshot = std::vector<uint64_t>; // 6 * kSnapSize

uint64_t snapMask(const Snapshot& s, ivec3 cell) {
    int out = -1;
    int count = 0;
    for (int a = 0; a < 3; ++a)
        if (cell[a] < 0 || cell[a] >= kChunkSize) {
            out = a;
            ++count;
        }
    if (count != 1)
        return 0;
    const int a = out;
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    const int side = cell[a] < 0 ? 0 : 1;
    const int32_t u = cell[b] >> 2;
    const int32_t v = cell[c] >> 2;
    if (cell[b] < 0 || cell[b] >= kChunkSize || cell[c] < 0 || cell[c] >= kChunkSize)
        return 0;
    return s[size_t(a * 2 + side) * kSnapSize + size_t(u * 64 + v)];
}

// Work for one chunk: its tree copy and border snapshot; the worker's output is a Layout and
// the chunk's LOD in block-relative indices (see integrate in World::Impl).
struct Job {
    uint64_t seq = 0;
    uint64_t key = 0;
    bool voxels = false;   // the tree changed since the previous job (block rewritten)
    bool emissive = false; // an edit since the previous job touched an emissive voxel
    VoxelTree tree{kChunkLevel};
    std::shared_ptr<const Snapshot> border;
    std::shared_ptr<const std::vector<LodMaterial>> materials;
};

struct JobResult {
    uint64_t seq = 0;
    uint64_t key = 0;
    bool voxels = false;
    bool emissive = false;
    bool empty = true;
    Layout layout;
    std::vector<NodeLod> lodBlock; // parallel to layout.nodes (recordBase local to records)
    NodeLod rootLod{};
    LodSums rootSums{};
    std::vector<LodRecord> records;
};

JobResult processJob(const Job& j) {
    JobResult r;
    r.seq = j.seq;
    r.key = j.key;
    r.voxels = j.voxels;
    r.emissive = j.emissive;
    if (j.tree.nodes()[0].mask() == 0)
        return r;
    r.empty = false;
    layoutFromTree(j.tree, r.layout);
    // The chunk as a tree in the storage format: root at 0, block nodes at 1..
    std::vector<Node> packed(r.layout.nodes.size() + 1);
    packed[0].setMask(r.layout.rootMask);
    packed[0].childBase = 1;
    for (size_t i = 0; i < r.layout.nodes.size(); ++i) {
        packed[i + 1] = r.layout.nodes[i];
        if (!r.layout.leaf[i])
            packed[i + 1].childBase += 1;
    }
    std::vector<NodeLod> lod(packed.size());
    LodBorder border;
    if (j.border)
        border.mask = [b = j.border](ivec3 cell) { return snapMask(*b, cell); };
    const LodBuilder builder{std::span<const LodMaterial>(*j.materials)};
    const TreeView view(std::span<const Node>(packed), std::span<const VoxelAttr>(r.layout.attrs),
                        kChunkLevel);
    r.rootSums = builder.subtree(view, 0, kChunkLevel, ivec3{0, 0, 0}, lod, r.records,
                                 j.border ? &border : nullptr);
    r.rootLod = lod[0];
    r.lodBlock.assign(lod.begin() + 1, lod.end());
    return r;
}

// Background workers: jobs in, results out. Results are taken in any order; the caller sorts
// them by sequence number.
class WorkerPool {
public:
    explicit WorkerPool(uint32_t threads) {
        for (uint32_t i = 0; i < threads; ++i)
            m_threads.emplace_back([this] { run(); });
    }
    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_stop = true;
        }
        m_cvJobs.notify_all();
        for (auto& t : m_threads)
            t.join();
    }
    WorkerPool(const WorkerPool&) = delete;
    WorkerPool& operator=(const WorkerPool&) = delete;

    void submit(Job job) {
        {
            std::lock_guard<std::mutex> lk(m_mutex);
            m_jobs.push_back(std::move(job));
            ++m_outstanding;
        }
        m_cvJobs.notify_one();
    }
    // Finished results; with block, waits until every submitted job has finished.
    std::vector<JobResult> take(bool block) {
        std::unique_lock<std::mutex> lk(m_mutex);
        if (block)
            m_cvDone.wait(lk, [this] { return m_done.size() == m_outstanding; });
        std::vector<JobResult> out;
        out.swap(m_done);
        m_outstanding -= uint32_t(out.size());
        return out;
    }
    uint32_t inFlight() const {
        std::lock_guard<std::mutex> lk(m_mutex);
        return m_outstanding;
    }

private:
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(m_mutex);
                m_cvJobs.wait(lk, [this] { return m_stop || !m_jobs.empty(); });
                if (m_jobs.empty())
                    return;
                job = std::move(m_jobs.front());
                m_jobs.pop_front();
            }
            JobResult result = processJob(job);
            {
                std::lock_guard<std::mutex> lk(m_mutex);
                m_done.push_back(std::move(result));
            }
            m_cvDone.notify_all();
        }
    }

    std::vector<std::thread> m_threads;
    mutable std::mutex m_mutex;
    std::condition_variable m_cvJobs;
    std::condition_variable m_cvDone;
    std::deque<Job> m_jobs;
    std::vector<JobResult> m_done;
    uint32_t m_outstanding = 0; // submitted and not yet taken
    bool m_stop = false;
};

} // namespace

// The chunk's edit state (tree) and its committed state (blocks). dirty: the tree changed since
// the last job was submitted; lodDirty: a neighbour's border changed since then. Timestamps are
// stamped by commit(): dirtySince at the first commit that sees the chunk dirty, lastEdit at
// each commit that follows an edit (edits themselves do not know `now`).
struct Chunk {
    ivec3 coord{};
    VoxelTree tree{kChunkLevel};
    Block nodes, attrs, records; // committed blocks
    bool committed = false;      // in the top region with blocks
    uint64_t rootMask = 0;       // committed mask of the chunk root
    uint32_t topIdx = 0;         // chunk root's index in the top region (when committed)
    NodeLod rootLod{};           // committed NodeLod of the chunk root
    LodSums rootSums{};
    bool dirty = false;
    bool lodDirty = false;
    bool inFlight = false;
    bool editedSinceCommit = false;
    bool stamped = false;
    bool emissive = false; // an edit since the last job touched an emissive voxel
    double dirtySince = 0.0;
    double lastEdit = 0.0;
    uint32_t editsSinceDirty = 0;

    explicit Chunk(ivec3 cc) : coord(cc) {}
    bool nonEmpty() const { return tree.nodes()[0].mask() != 0; }
};

struct World::Impl {
    // Per commit (see runCommit).
    struct Batch {
        bool flip = false;      // the set of committed chunks changed
        bool moved = false;     // a full re-layout moved every block
        bool materials = false; // LOD of every chunk changed (setMaterials)
        std::vector<Chunk*> integrated;   // chunks whose results were placed
        std::vector<uint64_t> erasable;   // integrated chunks that may now be dropped
        std::vector<ivec3> changed;       // M11: coords of the chunks whose voxels were integrated
        uint32_t voxelResults = 0;
        uint32_t lodResults = 0;
        bool emissive = false;
    };

    uint32_t rootLevel = 0;
    uint32_t chunksPerAxis = 1;
    std::shared_ptr<const std::vector<LodMaterial>> materials;
    std::vector<uint8_t> emissive; // per material id
    bool anyEmissive = false;
    bool materialsChanged = false;
    std::unordered_map<uint64_t, Chunk> chunks;
    std::vector<uint64_t> dirtyKeys, lodKeys, editedKeys;
    uint64_t nextSeq = 0;
    std::unique_ptr<WorkerPool> pool;

    // Flat arrays. nodes and lodNodes are parallel; their size is the capacity.
    std::vector<Node> nodes;
    std::vector<NodeLod> lodNodes;
    std::vector<VoxelAttr> attrs;
    std::vector<LodRecord> records;
    Arena nodeArena, attrArena, recArena;
    uint32_t topCap = kMinTopCap;
    uint32_t topCount = 1;
    std::vector<LodSums> topSums;    // per top index: top nodes and chunk roots
    std::vector<uint8_t> topChanged; // per top index: LOD rebuilt in this commit

    // Per-commit outputs.
    bool grownNodes = false, grownAttrs = false, grownRecords = false;
    std::vector<ElementRange> rNodes, rAttrs, rLod, rRec;

    Impl(uint32_t level, std::span<const LodMaterial> mats, uint32_t threads);

    void setMaterials(std::span<const LodMaterial> mats) {
        materials = std::make_shared<const std::vector<LodMaterial>>(mats.begin(), mats.end());
        emissive.assign(mats.size(), 0);
        anyEmissive = false;
        for (size_t i = 0; i < mats.size(); ++i) {
            const vec3 e = mats[i].emission;
            if (e.x > 0.0f || e.y > 0.0f || e.z > 0.0f) {
                emissive[i] = 1;
                anyEmissive = true;
            }
        }
        // Every non-empty chunk, in flight ones included: a job in flight carries the old
        // materials, so its chunk is resubmitted after the result is integrated (as an
        // edited chunk is). Dirty chunks are rebuilt with the new materials anyway.
        for (auto& kv : chunks) {
            Chunk& c = kv.second;
            if ((c.nonEmpty() || c.inFlight) && !c.lodDirty) {
                c.lodDirty = true;
                lodKeys.push_back(kv.first);
            }
        }
        materialsChanged = true;
    }

    bool isEmissive(VoxelAttr a) const { return a.material < emissive.size() && emissive[a.material] != 0; }
    bool contains(ivec3 p) const {
        const int32_t e = levelSize(rootLevel);
        return p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < e && p.y < e && p.z < e;
    }
    const Chunk* find(ivec3 cc) const {
        auto it = chunks.find(chunkKey(cc));
        return it == chunks.end() ? nullptr : &it->second;
    }
    Chunk& getOrCreate(ivec3 cc) {
        const uint64_t key = chunkKey(cc);
        auto it = chunks.find(key);
        if (it == chunks.end())
            it = chunks.try_emplace(key, cc).first;
        return it->second;
    }
    void markLod(ivec3 cc) {
        auto it = chunks.find(chunkKey(cc));
        if (it == chunks.end() || it->second.lodDirty)
            return;
        it->second.lodDirty = true;
        lodKeys.push_back(chunkKey(cc));
    }
    // An edit inside chunk cc covering the chunk-local box [lo, hi).
    void markEdit(ivec3 cc, ivec3 lo, ivec3 hi, bool emis) {
        const uint64_t key = chunkKey(cc);
        Chunk& c = chunks.at(key);
        if (!c.dirty) {
            c.dirty = true;
            c.stamped = false;
            c.editsSinceDirty = 0;
            dirtyKeys.push_back(key);
        }
        ++c.editsSinceDirty;
        if (!c.editedSinceCommit) {
            c.editedSinceCommit = true;
            editedKeys.push_back(key);
        }
        c.emissive = c.emissive || emis;
        for (int a = 0; a < 3; ++a) {
            ivec3 nb = cc;
            if (lo[a] <= 0 && cc[a] > 0) {
                nb[a] = cc[a] - 1;
                markLod(nb);
            }
            if (hi[a] >= kChunkSize && cc[a] + 1 < int32_t(chunksPerAxis)) {
                nb[a] = cc[a] + 1;
                markLod(nb);
            }
        }
    }
    bool regionHasEmissive(const Chunk& c, ivec3 lo, ivec3 hi) const {
        if (!anyEmissive)
            return false;
        std::vector<VoxelAttr> tmp;
        for (int32_t z = lo.z & ~3; z < hi.z; z += 4)
            for (int32_t y = lo.y & ~3; y < hi.y; y += 4)
                for (int32_t x = lo.x & ~3; x < hi.x; x += 4) {
                    tmp.clear();
                    c.tree.readBrick(ivec3{x, y, z}, &tmp);
                    for (const VoxelAttr& a : tmp)
                        if (isEmissive(a))
                            return true;
                }
        return false;
    }

    // Edits (VoxelTree semantics on the chunks).
    bool setVoxel(ivec3 p, VoxelAttr attr);
    bool eraseVoxel(ivec3 p);
    void fillBox(ivec3 mn, ivec3 mx, VoxelAttr attr);
    void eraseBox(ivec3 mn, ivec3 mx);
    void fillSphere(vec3 center, float radius, VoxelAttr attr, bool erase);
    void buildRegion(ivec3 mn, ivec3 mx, const VoxelTree::BrickSampler& sampler);
    void writeBrick(ivec3 origin, uint64_t mask, const VoxelAttr* attrs);

    // Flat arrays.
    TreeView flatView() const {
        return TreeView(std::span<const Node>(nodes.data(), nodeArena.hw),
                        std::span<const VoxelAttr>(attrs.data(), attrArena.hw), rootLevel);
    }
    void ensureNodes(uint32_t need) {
        if (need <= nodes.size())
            return;
        const uint32_t cap = std::bit_ceil(std::max<uint32_t>(need, uint32_t(nodes.size() + nodes.size() / 2)));
        nodes.resize(cap);
        lodNodes.resize(cap);
        grownNodes = true;
    }
    void ensureAttrs(uint32_t need) {
        if (need <= attrs.size())
            return;
        attrs.resize(std::bit_ceil(std::max<uint32_t>(need, uint32_t(attrs.size() + attrs.size() / 2))));
        grownAttrs = true;
    }
    void ensureRecords(uint32_t need) {
        if (need <= records.size())
            return;
        records.resize(std::bit_ceil(std::max<uint32_t>(need, uint32_t(records.size() + records.size() / 2))));
        grownRecords = true;
    }
    void placeLayout(Chunk& c, const Layout& L);
    uint32_t placeRecords(Chunk& c, uint32_t n);
    void releaseChunk(Chunk& c) {
        nodeArena.give(c.nodes);
        attrArena.give(c.attrs);
        recArena.give(c.records);
        c.committed = false;
        c.rootMask = 0;
    }

    // Commit steps.
    std::shared_ptr<const Snapshot> snapshot(const Chunk& c) const;
    void submit(Chunk& c, uint64_t key);
    uint32_t submitReady(const CommitOptions& opt, bool all);
    void integrate(std::vector<JobResult>& results, Batch& b);
    void buildTop(const std::vector<const Chunk*>& list, std::vector<Node>& out,
                  std::vector<std::pair<uint64_t, uint32_t>>* asg) const;
    void buildTopRec(const std::vector<const Chunk*>& list, uint32_t level, uint32_t idx,
                     std::vector<Node>& out, std::vector<std::pair<uint64_t, uint32_t>>* asg) const;
    void relayoutAll(Batch& b);
    void topStep(Batch& b, bool forceLayout);
    bool refreshTop(uint32_t n, uint32_t level, bool all, const LodBuilder& builder);
    void writeTop(const std::vector<Node>& top, const std::vector<std::pair<uint64_t, uint32_t>>& asg);
    void filterLists();
    void eraseDead(const std::vector<uint64_t>& keys);
    CommitResult runCommit(const CommitOptions& opt);
    void compactNow();
    bool isReady(const Chunk& c, const CommitOptions& opt) const;

    bool checkNode(TreeView v, uint32_t idx, uint32_t level, std::vector<uint8_t>& seen) const;
    bool validate() const;
};

World::Impl::Impl(uint32_t level, std::span<const LodMaterial> mats, uint32_t threads) : rootLevel(level) {
    TV_ASSERT(level > kChunkLevel && level <= kMaxRootLevel, "World rootLevel %u", level);
    chunksPerAxis = 1u << (2u * (level - kChunkLevel));
    setMaterials(mats);
    materialsChanged = false; // no chunks yet: nothing to relight
    pool = std::make_unique<WorkerPool>(threads);
    nodes.resize(kMinTopCap);
    lodNodes.resize(kMinTopCap);
    records.resize(kTopSlot * kMinTopCap);
    topSums.assign(kMinTopCap, LodSums{});
    topChanged.assign(kMinTopCap, 0);
    nodeArena.reset(kMinTopCap);
    attrArena.reset(0);
    recArena.reset(kTopSlot * kMinTopCap);
    Batch b;
    b.flip = true;
    topStep(b, true);
    grownNodes = grownAttrs = grownRecords = false;
}

bool World::Impl::isReady(const Chunk& c, const CommitOptions& opt) const {
    if (opt.settleSeconds <= 0.0)
        return true;
    if (opt.now - c.lastEdit >= opt.settleSeconds)
        return true;
    // "more than settleMaxExtraEdits edits since it became dirty" (the first edit counts).
    return c.editsSinceDirty > opt.settleMaxExtraEdits;
}

void World::Impl::placeLayout(Chunk& c, const Layout& L) {
    const uint32_t n = uint32_t(L.nodes.size());
    const uint32_t a = uint32_t(L.attrs.size());
    if (c.nodes.used != 0 && (uint32_t(1) << c.nodes.cls) >= n) {
        c.nodes.used = n;
    } else {
        nodeArena.give(c.nodes);
        uint8_t cls = 0;
        const uint32_t first = nodeArena.take(n, cls);
        c.nodes = Block{first, n, cls};
        ensureNodes(nodeArena.hw);
    }
    if (c.attrs.used != 0 && (uint32_t(1) << c.attrs.cls) >= a) {
        c.attrs.used = a;
    } else {
        attrArena.give(c.attrs);
        uint8_t cls = 0;
        const uint32_t first = attrArena.take(a, cls);
        c.attrs = Block{first, a, cls};
        ensureAttrs(attrArena.hw);
    }
    for (uint32_t i = 0; i < n; ++i) {
        Node x = L.nodes[i];
        x.childBase += L.leaf[i] ? c.attrs.first : c.nodes.first;
        nodes[c.nodes.first + i] = x;
    }
    for (uint32_t j = 0; j < a; ++j)
        attrs[c.attrs.first + j] = L.attrs[j];
    addRange(rNodes, c.nodes.first, n);
    addRange(rAttrs, c.attrs.first, a);
    c.committed = true;
    c.rootMask = L.rootMask;
}

uint32_t World::Impl::placeRecords(Chunk& c, uint32_t n) {
    if (c.records.used != 0 && (uint32_t(1) << c.records.cls) >= n) {
        c.records.used = n;
        return c.records.first;
    }
    recArena.give(c.records);
    uint8_t cls = 0;
    const uint32_t first = recArena.take(n, cls);
    c.records = Block{first, n, cls};
    ensureRecords(recArena.hw);
    return first;
}

std::shared_ptr<const Snapshot> World::Impl::snapshot(const Chunk& c) const {
    auto out = std::make_shared<Snapshot>(6 * kSnapSize, 0);
    std::vector<VoxelAttr> scratch;
    for (int a = 0; a < 3; ++a)
        for (int side = 0; side < 2; ++side) {
            ivec3 nc = c.coord;
            nc[a] += side ? 1 : -1;
            if (nc[a] < 0 || nc[a] >= int32_t(chunksPerAxis))
                continue;
            const Chunk* nb = find(nc);
            if (nb == nullptr || !nb->nonEmpty())
                continue;
            const int b = (a + 1) % 3;
            const int cc = (a + 2) % 3;
            for (int32_t u = 0; u < 64; ++u)
                for (int32_t v = 0; v < 64; ++v) {
                    ivec3 cell{};
                    // The neighbour's layer touching our face: its far side (252 / 0).
                    cell[a] = side ? 0 : 252;
                    cell[b] = 4 * u;
                    cell[cc] = 4 * v;
                    scratch.clear();
                    (*out)[size_t(a * 2 + side) * kSnapSize + size_t(u * 64 + v)] =
                        nb->tree.readBrick(cell, &scratch);
                }
        }
    return out;
}

void World::Impl::submit(Chunk& c, uint64_t key) {
    Job j;
    j.seq = nextSeq++;
    j.key = key;
    j.voxels = c.dirty;
    j.emissive = c.emissive;
    j.tree = c.tree;
    j.border = snapshot(c);
    j.materials = materials;
    c.inFlight = true;
    c.dirty = false;
    c.lodDirty = false;
    c.stamped = false;
    c.editsSinceDirty = 0;
    c.emissive = false;
    pool->submit(std::move(j));
}

// Submits dirty chunks (ready, or all) and LOD-only chunks; at most maxChunks when !all.
uint32_t World::Impl::submitReady(const CommitOptions& opt, bool all) {
    struct Cand {
        uint32_t cls;
        double since;
        ivec3 coord;
        uint64_t key;
    };
    std::vector<Cand> cand;
    for (uint64_t key : dirtyKeys) {
        const Chunk& c = chunks.at(key);
        if (c.inFlight)
            continue;
        if (all || isReady(c, opt))
            cand.push_back({0, c.dirtySince, c.coord, key});
    }
    for (uint64_t key : lodKeys) {
        const Chunk& c = chunks.at(key);
        if (c.inFlight || c.dirty || !c.lodDirty)
            continue;
        cand.push_back({1, 0.0, c.coord, key});
    }
    std::sort(cand.begin(), cand.end(), [](const Cand& a, const Cand& b) {
        if (a.cls != b.cls)
            return a.cls < b.cls;
        if (a.since != b.since)
            return a.since < b.since;
        if (a.coord.z != b.coord.z)
            return a.coord.z < b.coord.z;
        if (a.coord.y != b.coord.y)
            return a.coord.y < b.coord.y;
        return a.coord.x < b.coord.x;
    });
    size_t limit = cand.size();
    if (!all && opt.maxChunks != 0)
        limit = std::min<size_t>(limit, opt.maxChunks);
    for (size_t i = 0; i < limit; ++i)
        submit(chunks.at(cand[i].key), cand[i].key);
    return uint32_t(limit);
}

// Places finished results in submission order: voxels blocks, LOD block, records.
void World::Impl::integrate(std::vector<JobResult>& results, Batch& b) {
    std::sort(results.begin(), results.end(),
              [](const JobResult& x, const JobResult& y) { return x.seq < y.seq; });
    for (JobResult& r : results) {
        Chunk& c = chunks.at(r.key);
        c.inFlight = false;
        b.erasable.push_back(r.key);
        if (r.empty) {
            if (c.committed)
                b.flip = true;
            releaseChunk(c);
        } else {
            if (!c.committed)
                b.flip = true;
            placeLayout(c, r.layout);
            const uint32_t n = uint32_t(r.lodBlock.size());
            const uint32_t nrec = uint32_t(r.records.size());
            const uint32_t recBase = placeRecords(c, nrec);
            for (uint32_t i = 0; i < n; ++i) {
                NodeLod x = r.lodBlock[i];
                x.recordBase += recBase;
                lodNodes[c.nodes.first + i] = x;
            }
            c.rootLod = r.rootLod;
            c.rootLod.recordBase += recBase;
            c.rootSums = r.rootSums;
            std::copy(r.records.begin(), r.records.end(), records.begin() + recBase);
            addRange(rLod, c.nodes.first, n);
            addRange(rRec, recBase, nrec);
            b.integrated.push_back(&c);
        }
        if (r.voxels) {
            b.changed.push_back(chunkOrigin(c.coord));
            ++b.voxelResults;
        } else
            ++b.lodResults;
        b.emissive = b.emissive || r.emissive;
    }
    results.clear();
}

void World::Impl::buildTopRec(const std::vector<const Chunk*>& list, uint32_t level, uint32_t idx,
                              std::vector<Node>& out,
                              std::vector<std::pair<uint64_t, uint32_t>>* asg) const {
    std::array<std::vector<const Chunk*>, 64> bucket;
    for (const Chunk* c : list)
        bucket[childDigit(c->coord, level - 1)].push_back(c);
    uint64_t mask = 0;
    for (uint32_t d = 0; d < 64; ++d)
        if (!bucket[d].empty())
            mask |= uint64_t(1) << d;
    out[idx].setMask(mask);
    if (mask == 0)
        return;
    const uint32_t base = uint32_t(out.size());
    out.resize(base + std::popcount(mask));
    out[idx].childBase = base;
    uint32_t k = 0;
    for (uint32_t d = 0; d < 64; ++d) {
        if (bucket[d].empty())
            continue;
        const uint32_t child = base + k++;
        if (level - 1 == kChunkLevel) {
            // A level-4 cell is one chunk.
            const Chunk* c = bucket[d].front();
            out[child].setMask(c->rootMask);
            out[child].childBase = c->nodes.first;
            if (asg != nullptr)
                asg->push_back({chunkKey(c->coord), child});
        } else {
            buildTopRec(bucket[d], level - 1, child, out, asg);
        }
    }
}

void World::Impl::buildTop(const std::vector<const Chunk*>& list, std::vector<Node>& out,
                           std::vector<std::pair<uint64_t, uint32_t>>* asg) const {
    out.assign(1, Node{});
    buildTopRec(list, rootLevel, 0, out, asg);
}

void World::Impl::writeTop(const std::vector<Node>& top,
                           const std::vector<std::pair<uint64_t, uint32_t>>& asg) {
    topCount = uint32_t(top.size());
    TV_ASSERT(topCount <= topCap, "top %u > cap %u", topCount, topCap);
    for (uint32_t i = 0; i < topCount; ++i)
        nodes[i] = top[i];
    addRange(rNodes, 0, topCount);
    for (const auto& [key, idx] : asg)
        chunks.at(key).topIdx = idx;
}

// Every committed block is laid out anew (the top region is resized to hold `count` top nodes).
// Blocks are copied from the committed flat arrays (they may hold edits not committed yet).
void World::Impl::relayoutAll(Batch& b) {
    b.moved = true;
    std::vector<uint64_t> keys;
    for (const auto& kv : chunks)
        if (kv.second.committed)
            keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    struct Old {
        uint32_t nodeFirst = 0, nodeUsed = 0, recFirst = 0, recUsed = 0;
    };
    std::vector<Layout> lays(keys.size());
    std::vector<Old> olds(keys.size());
    const std::vector<Node> oldNodes = nodes;
    const std::vector<VoxelAttr> oldAttrs = attrs;
    const std::vector<NodeLod> oldLod = lodNodes;
    const std::vector<LodRecord> oldRec = records;
    for (size_t i = 0; i < keys.size(); ++i) {
        const Chunk& c = chunks.at(keys[i]);
        layoutFromFlat(oldNodes, oldAttrs, c.rootMask, c.nodes.first, lays[i]);
        olds[i] = {c.nodes.first, c.nodes.used, c.records.first, c.records.used};
    }
    std::vector<const Chunk*> ptrs;
    for (uint64_t key : keys)
        ptrs.push_back(&chunks.at(key));
    std::vector<Node> top;
    buildTop(ptrs, top, nullptr);
    topCap = std::max(kMinTopCap, 2u * uint32_t(top.size()));
    ensureNodes(topCap);
    ensureRecords(kTopSlot * topCap);
    topSums.assign(topCap, LodSums{});
    topChanged.assign(topCap, 0);
    nodeArena.reset(topCap);
    attrArena.reset(0);
    recArena.reset(kTopSlot * topCap);
    for (auto& kv : chunks) {
        Chunk& c = kv.second;
        c.nodes = Block{};
        c.attrs = Block{};
        c.records = Block{};
        c.committed = false;
        c.rootMask = 0;
    }
    for (size_t i = 0; i < keys.size(); ++i) {
        Chunk& c = chunks.at(keys[i]);
        const Old& o = olds[i];
        placeLayout(c, lays[i]);
        const uint32_t recBase = placeRecords(c, o.recUsed);
        for (uint32_t j = 0; j < c.nodes.used; ++j) {
            NodeLod x = oldLod[o.nodeFirst + j];
            x.recordBase = x.recordBase - o.recFirst + recBase;
            lodNodes[c.nodes.first + j] = x;
        }
        std::copy(oldRec.begin() + o.recFirst, oldRec.begin() + o.recFirst + o.recUsed,
                  records.begin() + recBase);
        c.rootLod.recordBase = c.rootLod.recordBase - o.recFirst + recBase;
    }
}

// Top region and the LOD above the chunk roots, for the integrated chunks (or all of them when
// the top moved or the materials changed).
void World::Impl::topStep(Batch& b, bool forceLayout) {
    std::vector<const Chunk*> ptrs;
    auto collect = [&] {
        ptrs.clear();
        for (const auto& kv : chunks)
            if (kv.second.committed)
                ptrs.push_back(&kv.second);
        std::sort(ptrs.begin(), ptrs.end(),
                  [](const Chunk* x, const Chunk* y) { return chunkKey(x->coord) < chunkKey(y->coord); });
    };
    collect();
    std::vector<Node> top;
    buildTop(ptrs, top, nullptr);
    if (forceLayout || top.size() > topCap) {
        relayoutAll(b);
        collect();
        b.flip = true;
    }
    std::vector<std::pair<uint64_t, uint32_t>> asg;
    buildTop(ptrs, top, &asg);
    const bool topDirty = b.flip || b.moved;
    const bool fullLod = topDirty || b.materials;
    if (topDirty) {
        writeTop(top, asg);
        for (const Chunk* c : ptrs) {
            lodNodes[c->topIdx] = c->rootLod;
            topSums[c->topIdx] = c->rootSums;
            addRange(rLod, c->topIdx, 1);
        }
    } else {
        for (Chunk* c : b.integrated) {
            if (!c->committed)
                continue;
            Node n;
            n.setMask(c->rootMask);
            n.childBase = c->nodes.first;
            nodes[c->topIdx] = n;
            lodNodes[c->topIdx] = c->rootLod;
            topSums[c->topIdx] = c->rootSums;
            topChanged[c->topIdx] = 1;
            addRange(rNodes, c->topIdx, 1);
            addRange(rLod, c->topIdx, 1);
        }
    }
    if (rootLevel > kChunkLevel && (fullLod || !b.integrated.empty())) {
        const LodBuilder builder{std::span<const LodMaterial>(*materials)};
        refreshTop(0, rootLevel, fullLod, builder);
    }
    b.materials = false;
    b.integrated.clear();
    std::fill(topChanged.begin(), topChanged.end(), uint8_t(0));
}

// Rebuilds the LOD of top node n (level >= 5) from its children, children first. Returns true
// when it was rebuilt (all: every top node is).
bool World::Impl::refreshTop(uint32_t n, uint32_t level, bool all, const LodBuilder& builder) {
    const Node node = nodes[n];
    const uint64_t mask = node.mask();
    bool any = all;
    uint32_t k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) == 0)
            continue;
        const uint32_t child = node.childBase + k++;
        if (level - 1 > kChunkLevel) {
            const bool c = refreshTop(child, level - 1, all, builder);
            any = any || c;
        } else {
            any = any || topChanged[child] != 0;
        }
    }
    if (!any)
        return false;
    std::vector<LodSums> cs;
    cs.reserve(std::popcount(mask));
    k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) == 0)
            continue;
        cs.push_back(topSums[node.childBase + k++]);
    }
    std::span<NodeLod> lod(lodNodes.data(), nodeArena.hw);
    std::vector<LodRecord> tmp;
    const TreeView view = flatView();
    const LodSums s = builder.node(view, n, level, cs, lod, tmp);
    const uint32_t slot = n * kTopSlot;
    TV_ASSERT(tmp.size() <= kTopSlot, "top node with %zu records", tmp.size());
    lod[n].recordBase += slot;
    std::copy(tmp.begin(), tmp.end(), records.begin() + slot);
    topSums[n] = s;
    topChanged[n] = 1;
    addRange(rLod, n, 1);
    addRange(rRec, slot, uint32_t(tmp.size()));
    return true;
}

void World::Impl::filterLists() {
    std::vector<uint64_t> d;
    for (uint64_t key : dirtyKeys)
        if (chunks.at(key).dirty)
            d.push_back(key);
    dirtyKeys.swap(d);
    std::vector<uint64_t> l;
    for (uint64_t key : lodKeys)
        if (chunks.at(key).lodDirty)
            l.push_back(key);
    lodKeys.swap(l);
}

void World::Impl::eraseDead(const std::vector<uint64_t>& keys) {
    for (uint64_t key : keys) {
        auto it = chunks.find(key);
        if (it == chunks.end())
            continue;
        const Chunk& c = it->second;
        if (!c.committed && !c.inFlight && !c.dirty && !c.lodDirty && !c.nonEmpty())
            chunks.erase(it);
    }
}

CommitResult World::Impl::runCommit(const CommitOptions& opt) {
    using Clock = std::chrono::steady_clock;
    CommitResult res;
    grownNodes = grownAttrs = grownRecords = false;
    rNodes.clear();
    rAttrs.clear();
    rLod.clear();
    rRec.clear();

    // 1. Edits since the last commit happened at this commit's time.
    for (uint64_t key : editedKeys) {
        Chunk& c = chunks.at(key);
        c.editedSinceCommit = false;
        c.lastEdit = opt.now;
        if (!c.stamped) {
            c.stamped = true;
            c.dirtySince = opt.now;
        }
    }
    editedKeys.clear();

    Batch b; // totals of the commit; b.flip and b.moved are reset per iteration below
    const bool matChanged = materialsChanged;
    materialsChanged = false;
    b.materials = matChanged;
    bool moved = false; // a full re-layout happened in some iteration
    double integrateSeconds = 0.0;
    const bool wait = opt.wait;
    for (;;) {
        b.flip = false;
        b.moved = false;
        // 2. Finished jobs (all of them when waiting), integrated in submission order.
        std::vector<JobResult> results = pool->take(wait);
        const auto t0 = Clock::now();
        if (!results.empty() || b.materials) {
            integrate(results, b);
            topStep(b, false);
        }
        moved = moved || b.moved;
        // 3. New jobs.
        const uint32_t submitted = submitReady(opt, wait);
        filterLists();
        eraseDead(b.erasable);
        b.erasable.clear();
        integrateSeconds += std::chrono::duration<double>(Clock::now() - t0).count();
        if (!wait)
            break;
        if (submitted == 0 && pool->inFlight() == 0)
            break;
    }

    if (moved) {
        rNodes.clear();
        rAttrs.clear();
        rLod.clear();
        rRec.clear();
        grownNodes = grownAttrs = grownRecords = true;
    }
    mergeRanges(rNodes);
    mergeRanges(rAttrs);
    mergeRanges(rLod);
    mergeRanges(rRec);
    res.nodes = rNodes;
    res.attrs = rAttrs;
    res.lodNodes = rLod;
    res.lodRecords = rRec;
    res.nodesGrown = grownNodes;
    res.attrsGrown = grownAttrs;
    res.lodRecordsGrown = grownRecords;
    res.lightsChanged = b.emissive || matChanged;
    res.chunksRebuilt = b.voxelResults;
    res.chunksLodRebuilt = b.lodResults;
    // M11: min corners of the chunks whose voxels were integrated, sorted by z, y, x, unique.
    std::sort(b.changed.begin(), b.changed.end(), [](ivec3 a, ivec3 c) {
        if (a.z != c.z)
            return a.z < c.z;
        if (a.y != c.y)
            return a.y < c.y;
        return a.x < c.x;
    });
    b.changed.erase(std::unique(b.changed.begin(), b.changed.end()), b.changed.end());
    res.chunksChanged = std::move(b.changed);
    // Dirty chunks (dirtyKeys, after filterLists) and LOD-dirty ones not also dirty.
    uint32_t pending = uint32_t(dirtyKeys.size());
    for (uint64_t key : lodKeys)
        if (!chunks.at(key).dirty)
            ++pending;
    res.chunksPending = pending;
    res.chunksInFlight = pool->inFlight();
    res.integrateSeconds = integrateSeconds;
    return res;
}

// Spare capacity after a tight layout (fromTree, compact). For an array holding `size` live
// elements, with `typical` = the mean block size of a committed chunk in that array:
//     capacity = bit_ceil(max(size + size / 4, size + 4 * typical))
// i.e. max(size * 1.25, size + 4 typical chunk blocks), rounded up to a power of two (the size
// class of the arenas, see Arena). So an ordinary edit after a load (a chunk rebuilt into a new
// block, a few new top nodes) fits without growing the array, and no *Grown flag is set; a
// grow would cost a full copy and a whole-array GPU upload on the main thread.
static uint32_t spareCapacity(uint32_t size, uint64_t typical) {
    const uint64_t want = std::max<uint64_t>(uint64_t(size) + size / 4, uint64_t(size) + 4 * typical);
    return uint32_t(std::bit_ceil(std::max<uint64_t>(want, 1)));
}

// Drains every job, then lays everything out tightly (fromTree, compact), with the spare
// capacity of spareCapacity().
void World::Impl::compactNow() {
    CommitOptions opt;
    opt.wait = true;
    runCommit(opt);
    Batch b;
    b.flip = true;
    topStep(b, true);
    uint64_t sumNodes = 0, sumAttrs = 0, sumRecs = 0, count = 0;
    for (const auto& kv : chunks)
        if (kv.second.committed) {
            sumNodes += kv.second.nodes.used;
            sumAttrs += kv.second.attrs.used;
            sumRecs += kv.second.records.used;
            ++count;
        }
    const uint64_t typNodes = count ? sumNodes / count : 0;
    const uint64_t typAttrs = count ? sumAttrs / count : 0;
    const uint64_t typRecs = count ? sumRecs / count : 0;
    const uint32_t nodeCap = spareCapacity(nodeArena.hw, typNodes);
    nodes.resize(nodeCap);
    lodNodes.resize(nodeCap);
    attrs.resize(spareCapacity(attrArena.hw, typAttrs));
    records.resize(spareCapacity(recArena.hw, typRecs));
    grownNodes = grownAttrs = grownRecords = false;
}

// ---- Edits ----

bool World::Impl::setVoxel(ivec3 p, VoxelAttr attr) {
    if (!contains(p))
        return false;
    const ivec3 cc = chunkOf(p);
    Chunk& c = getOrCreate(cc);
    const ivec3 local = p - chunkOrigin(cc);
    const std::optional<VoxelAttr> old = c.tree.get(local);
    if (!c.tree.set(local, attr))
        return false;
    markEdit(cc, local, local + ivec3{1, 1, 1}, isEmissive(attr) || (old && isEmissive(*old)));
    return true;
}

bool World::Impl::eraseVoxel(ivec3 p) {
    if (!contains(p))
        return false;
    const ivec3 cc = chunkOf(p);
    auto it = chunks.find(chunkKey(cc));
    if (it == chunks.end())
        return false;
    Chunk& c = it->second;
    const ivec3 local = p - chunkOrigin(cc);
    const std::optional<VoxelAttr> old = c.tree.get(local);
    if (!c.tree.erase(local))
        return false;
    markEdit(cc, local, local + ivec3{1, 1, 1}, old && isEmissive(*old));
    return true;
}

namespace {
// Calls f(chunk coord, local box lo, local box hi) for each chunk the box [lo, hi) touches.
template <typename F>
void forEachChunkBox(ivec3 lo, ivec3 hi, F&& f) {
    const ivec3 c0 = chunkOf(lo);
    const ivec3 c1 = chunkOf(hi - ivec3{1, 1, 1});
    for (int32_t z = c0.z; z <= c1.z; ++z)
        for (int32_t y = c0.y; y <= c1.y; ++y)
            for (int32_t x = c0.x; x <= c1.x; ++x) {
                const ivec3 cc{x, y, z};
                const ivec3 o = chunkOrigin(cc);
                f(cc, vmax(lo, o) - o, vmin(hi, o + ivec3{kChunkSize, kChunkSize, kChunkSize}) - o);
            }
}
} // namespace

void World::Impl::fillBox(ivec3 mn, ivec3 mx, VoxelAttr attr) {
    const int32_t e = levelSize(rootLevel);
    const ivec3 lo = vmax(mn, ivec3{0, 0, 0});
    const ivec3 hi = vmin(mx, ivec3{e, e, e});
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    forEachChunkBox(lo, hi, [&](ivec3 cc, ivec3 l, ivec3 h) {
        Chunk& c = getOrCreate(cc);
        const bool emis = isEmissive(attr) || regionHasEmissive(c, l, h);
        c.tree.fillBox(l, h, attr);
        markEdit(cc, l, h, emis);
    });
}

void World::Impl::eraseBox(ivec3 mn, ivec3 mx) {
    const int32_t e = levelSize(rootLevel);
    const ivec3 lo = vmax(mn, ivec3{0, 0, 0});
    const ivec3 hi = vmin(mx, ivec3{e, e, e});
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    forEachChunkBox(lo, hi, [&](ivec3 cc, ivec3 l, ivec3 h) {
        auto it = chunks.find(chunkKey(cc));
        if (it == chunks.end())
            return;
        Chunk& c = it->second;
        const bool emis = regionHasEmissive(c, l, h);
        c.tree.eraseBox(l, h);
        markEdit(cc, l, h, emis);
    });
}

// Sphere edits in world coordinates, with VoxelTree's rule: voxel p is inside iff
// |(p + 0.5) - center|^2 <= radius^2, evaluated in double (WorldSphere::containsVoxel has the
// same expression as VoxelTree's Sphere, so the two agree on every voxel for any float centre
// and radius, including fractions such as 0.3 and coordinates near 60000). The edit visits the
// bricks of the sphere's bounding box per chunk, computes each brick's 64-bit inside mask here,
// and read-modify-writes the brick in the chunk tree. Bricks with no inside voxel are skipped,
// and bricks that do not change are not written. Only changed bricks mark the chunk dirty (and
// its neighbours LOD-dirty across a face).
namespace {
struct WorldSphere {
    double cx, cy, cz, r2;

    WorldSphere(vec3 c, float radius)
        : cx(c.x), cy(c.y), cz(c.z), r2(static_cast<double>(radius) * static_cast<double>(radius)) {}

    bool containsVoxel(ivec3 p) const {
        const double dx = (static_cast<double>(p.x) + 0.5) - cx;
        const double dy = (static_cast<double>(p.y) + 0.5) - cy;
        const double dz = (static_cast<double>(p.z) + 0.5) - cz;
        return dx * dx + dy * dy + dz * dz <= r2;
    }
    // False when no voxel centre of the brick at o can be inside. The nearest point of the
    // brick's centre box is compared with a slack far above the rounding error of the test, so
    // a skipped brick never holds an inside voxel.
    bool mayTouch(ivec3 o) const {
        const double qx = std::clamp(cx, static_cast<double>(o.x) + 0.5, static_cast<double>(o.x) + 3.5) - cx;
        const double qy = std::clamp(cy, static_cast<double>(o.y) + 0.5, static_cast<double>(o.y) + 3.5) - cy;
        const double qz = std::clamp(cz, static_cast<double>(o.z) + 0.5, static_cast<double>(o.z) + 3.5) - cz;
        const double slack = 1e-9 * (r2 + cx * cx + cy * cy + cz * cz + 1.0);
        return qx * qx + qy * qy + qz * qz <= r2 + slack;
    }
    uint64_t brickMask(ivec3 o) const {
        uint64_t m = 0;
        for (int32_t z = 0; z < 4; ++z)
            for (int32_t y = 0; y < 4; ++y)
                for (int32_t x = 0; x < 4; ++x) {
                    const ivec3 d{x, y, z};
                    if (containsVoxel(o + d))
                        m |= uint64_t(1) << childIndex(d);
                }
        return m;
    }
};
} // namespace

void World::Impl::fillSphere(vec3 center, float radius, VoxelAttr attr, bool erase) {
    TV_ASSERT(std::isfinite(radius) && std::isfinite(center.x) && std::isfinite(center.y) &&
                  std::isfinite(center.z),
              "sphere parameters must be finite");
    if (!(radius >= 0.0f))
        return;
    const WorldSphere s(center, radius);
    const double r = static_cast<double>(radius);
    const double e = static_cast<double>(levelSize(rootLevel));
    ivec3 lo{}, hi{};
    for (int a = 0; a < 3; ++a) {
        // Inside needs |p + 0.5 - c| <= r, so p lies in [c - r - 0.5, c + r - 0.5]; one voxel of
        // margin on each side keeps the box conservative under rounding.
        const double c = static_cast<double>(center[a]);
        lo[a] = static_cast<int32_t>(std::clamp(std::floor(c - r) - 1.0, 0.0, e));
        hi[a] = static_cast<int32_t>(std::clamp(std::floor(c + r) + 2.0, 0.0, e));
    }
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    forEachChunkBox(lo, hi, [&](ivec3 cc, ivec3 l, ivec3 h) {
        const ivec3 o = chunkOrigin(cc);
        Chunk* c = nullptr;
        if (erase) {
            auto it = chunks.find(chunkKey(cc));
            if (it == chunks.end())
                return;
            c = &it->second;
        }
        std::vector<VoxelAttr> scratch;
        bool any = false;
        bool emis = false;
        ivec3 bl{}, bh{}; // chunk-local box of the changed bricks
        // Brick origins are multiples of 4 in chunk coordinates (chunk origins are multiples of 256).
        for (int32_t z = l.z & ~3; z < h.z; z += 4)
            for (int32_t y = l.y & ~3; y < h.y; y += 4)
                for (int32_t x = l.x & ~3; x < h.x; x += 4) {
                    const ivec3 bo{x, y, z};
                    const ivec3 wo = o + bo;
                    if (!s.mayTouch(wo))
                        continue;
                    const uint64_t sel = s.brickMask(wo);
                    if (sel == 0)
                        continue;
                    if (c == nullptr)
                        c = &getOrCreate(cc);
                    scratch.clear();
                    const uint64_t old = c->tree.readBrick(bo, &scratch);
                    std::array<VoxelAttr, 64> slot{};
                    uint32_t j = 0;
                    for (uint64_t m = old; m != 0; m &= m - 1)
                        slot[std::countr_zero(m)] = scratch[j++];
                    const uint64_t nm = erase ? (old & ~sel) : (old | sel);
                    bool changed = nm != old;
                    bool brickEmis = false;
                    if (anyEmissive) {
                        for (uint64_t m = old & sel; m != 0; m &= m - 1)
                            brickEmis = brickEmis || isEmissive(slot[std::countr_zero(m)]);
                        if (!erase)
                            brickEmis = brickEmis || isEmissive(attr);
                    }
                    if (!erase)
                        for (uint64_t m = sel; m != 0; m &= m - 1) {
                            const uint32_t i = std::countr_zero(m);
                            if (((old >> i) & 1u) == 0 || !(slot[i] == attr))
                                changed = true;
                            slot[i] = attr;
                        }
                    if (!changed)
                        continue;
                    std::array<VoxelAttr, 64> packed{};
                    uint32_t k = 0;
                    for (uint64_t m = nm; m != 0; m &= m - 1)
                        packed[k++] = slot[std::countr_zero(m)];
                    c->tree.writeBrick(bo, nm, packed.data());
                    const ivec3 bEnd = bo + ivec3{4, 4, 4};
                    if (!any) {
                        bl = bo;
                        bh = bEnd;
                    } else {
                        bl = vmin(bl, bo);
                        bh = vmax(bh, bEnd);
                    }
                    any = true;
                    emis = emis || brickEmis;
                }
        if (any)
            markEdit(cc, bl, bh, emis);
    });
}

void World::Impl::buildRegion(ivec3 mn, ivec3 mx, const VoxelTree::BrickSampler& sampler) {
    const int32_t e = levelSize(rootLevel);
    const ivec3 lo = vmax(mn, ivec3{0, 0, 0});
    const ivec3 hi = vmin(mx, ivec3{e, e, e});
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    forEachChunkBox(lo, hi, [&](ivec3 cc, ivec3 l, ivec3 h) {
        const ivec3 o = chunkOrigin(cc);
        Chunk& c = getOrCreate(cc);
        bool emis = regionHasEmissive(c, l, h);
        auto wrapper = [&](ivec3 brick, uint64_t& mask, VoxelAttr* attrsOut) {
            sampler(brick + o, mask, attrsOut);
            if (anyEmissive)
                for (uint32_t k = 0; k < uint32_t(std::popcount(mask)); ++k)
                    emis = emis || isEmissive(attrsOut[k]);
        };
        c.tree.buildRegion(l, h, wrapper);
        markEdit(cc, l, h, emis);
    });
}

void World::Impl::writeBrick(ivec3 origin, uint64_t mask, const VoxelAttr* src) {
    if (!contains(origin))
        return;
    const ivec3 cc = chunkOf(origin);
    const ivec3 local = origin - chunkOrigin(cc);
    auto it = chunks.find(chunkKey(cc));
    if (it == chunks.end()) {
        if (mask == 0)
            return;
        it = chunks.try_emplace(chunkKey(cc), cc).first;
    }
    Chunk& c = it->second;
    bool emis = regionHasEmissive(c, local, local + ivec3{4, 4, 4});
    if (anyEmissive && src != nullptr)
        for (uint32_t k = 0; k < uint32_t(std::popcount(mask)); ++k)
            emis = emis || isEmissive(src[k]);
    c.tree.writeBrick(local, mask, src);
    markEdit(cc, local, local + ivec3{4, 4, 4}, emis);
}

// ---- Validation ----

bool World::Impl::checkNode(TreeView v, uint32_t idx, uint32_t level, std::vector<uint8_t>& seen) const {
    if (idx >= v.nodes.size()) {
        TV_LOG_ERROR("World::validate: node %u out of range", idx);
        return false;
    }
    if (seen[idx]) {
        TV_LOG_ERROR("World::validate: node %u reached twice", idx);
        return false;
    }
    seen[idx] = 1;
    const Node& n = v.nodes[idx];
    const uint32_t pc = uint32_t(std::popcount(n.mask()));
    if (idx != 0 && pc == 0) {
        TV_LOG_ERROR("World::validate: empty node %u", idx);
        return false;
    }
    if (level == 1) {
        if (uint64_t(n.childBase) + pc > v.attrs.size()) {
            TV_LOG_ERROR("World::validate: attribute run of node %u out of range", idx);
            return false;
        }
        for (uint32_t k = 0; k < pc; ++k)
            if (v.attrs[n.childBase + k].material == 0) {
                TV_LOG_ERROR("World::validate: material 0 stored at node %u", idx);
                return false;
            }
        return true;
    }
    if (uint64_t(n.childBase) + pc > v.nodes.size()) {
        TV_LOG_ERROR("World::validate: child run of node %u out of range", idx);
        return false;
    }
    for (uint32_t k = 0; k < pc; ++k)
        if (!checkNode(v, n.childBase + k, level - 1, seen))
            return false;
    return true;
}

bool World::Impl::validate() const {
    if (!dirtyKeys.empty() || !lodKeys.empty() || pool->inFlight() != 0) {
        TV_LOG_ERROR("World::validate: edits or LOD changes are not committed");
        return false;
    }
    std::vector<const Chunk*> committed;
    for (const auto& kv : chunks)
        if (kv.second.committed)
            committed.push_back(&kv.second);
    std::sort(committed.begin(), committed.end(),
              [](const Chunk* x, const Chunk* y) { return chunkKey(x->coord) < chunkKey(y->coord); });
    // Top region: exactly the expected layout of the committed chunks.
    std::vector<Node> expTop;
    std::vector<std::pair<uint64_t, uint32_t>> asg;
    buildTop(committed, expTop, &asg);
    if (expTop.size() != topCount || topCount > topCap) {
        TV_LOG_ERROR("World::validate: top has %u nodes, expected %zu", topCount, expTop.size());
        return false;
    }
    for (uint32_t i = 0; i < topCount; ++i)
        if (nodes[i].mask() != expTop[i].mask() || nodes[i].childBase != expTop[i].childBase ||
            nodes[i].reserved != 0) {
            TV_LOG_ERROR("World::validate: top node %u differs from its expected layout", i);
            return false;
        }
    for (const auto& [key, idx] : asg)
        if (chunks.at(key).topIdx != idx) {
            TV_LOG_ERROR("World::validate: chunk root index stale");
            return false;
        }
    // Blocks: each chunk's block equals its tree's layout; blocks do not overlap the top, each
    // other or the free lists.
    std::vector<uint8_t> marks(nodeArena.hw, 0);
    std::vector<uint8_t> amarks(attrArena.hw, 0);
    for (uint32_t i = 0; i < topCount; ++i)
        marks[i] = 1;
    auto claim = [](std::vector<uint8_t>& m, uint32_t first, uint32_t size) {
        if (uint64_t(first) + size > m.size())
            return false;
        for (uint32_t i = first; i < first + size; ++i) {
            if (m[i])
                return false;
            m[i] = 1;
        }
        return true;
    };
    for (const Chunk* c : committed) {
        Layout L;
        layoutFromTree(c->tree, L);
        if (c->nodes.used != L.nodes.size() || c->attrs.used != L.attrs.size()) {
            TV_LOG_ERROR("World::validate: chunk block sizes differ from its tree");
            return false;
        }
        if (!claim(marks, c->nodes.first, uint32_t(1) << c->nodes.cls) ||
            !claim(amarks, c->attrs.first, uint32_t(1) << c->attrs.cls)) {
            TV_LOG_ERROR("World::validate: chunk block overlaps another block");
            return false;
        }
        for (uint32_t i = 0; i < L.nodes.size(); ++i) {
            Node x = L.nodes[i];
            x.childBase += L.leaf[i] ? c->attrs.first : c->nodes.first;
            if (nodes[c->nodes.first + i].mask() != x.mask() ||
                nodes[c->nodes.first + i].childBase != x.childBase) {
                TV_LOG_ERROR("World::validate: chunk node %u differs from its tree", i);
                return false;
            }
        }
        for (uint32_t j = 0; j < L.attrs.size(); ++j)
            if (!(attrs[c->attrs.first + j] == L.attrs[j])) {
                TV_LOG_ERROR("World::validate: chunk attribute %u differs from its tree", j);
                return false;
            }
        if (c->rootMask != L.rootMask) {
            TV_LOG_ERROR("World::validate: committed root mask stale");
            return false;
        }
    }
    for (uint32_t cls = 0; cls < nodeArena.freeList.size(); ++cls)
        for (uint32_t first : nodeArena.freeList[cls])
            if (!claim(marks, first, uint32_t(1) << cls)) {
                TV_LOG_ERROR("World::validate: free node block overlaps a live one");
                return false;
            }
    for (uint32_t cls = 0; cls < attrArena.freeList.size(); ++cls)
        for (uint32_t first : attrArena.freeList[cls])
            if (!claim(amarks, first, uint32_t(1) << cls)) {
                TV_LOG_ERROR("World::validate: free attribute block overlaps a live one");
                return false;
            }
    // Format, and LOD equal to buildLod's, node by node (records by content).
    const TreeView v = flatView();
    std::vector<uint8_t> live(v.nodes.size(), 0);
    if (!checkNode(v, 0, rootLevel, live))
        return false;
    const LodData ref = buildLod(v, std::span<const LodMaterial>(*materials));
    const std::span<const NodeLod> lod(lodNodes.data(), nodeArena.hw);
    const std::span<const LodRecord> recs(records.data(), recArena.hw);
    for (uint32_t i = 0; i < v.nodes.size(); ++i) {
        if (!live[i])
            continue;
        const NodeLod& a = lod[i];
        const NodeLod& b = ref.nodes[i];
        if (a.collapsed() != b.collapsed() || a.exposed() != b.exposed() || a.groups != b.groups) {
            TV_LOG_ERROR("World::validate: LOD of node %u differs from buildLod", i);
            return false;
        }
        const uint32_t count = 1 + uint32_t(std::popcount(a.groups));
        if (uint64_t(a.recordBase) + count > recs.size()) {
            TV_LOG_ERROR("World::validate: LOD records of node %u out of range", i);
            return false;
        }
        for (uint32_t k = 0; k < count; ++k) {
            const LodRecord& x = recs[a.recordBase + k];
            const LodRecord& y = ref.records[b.recordBase + k];
            if (x.albedo != y.albedo || x.emission != y.emission || x.normalMaterial != y.normalMaterial) {
                TV_LOG_ERROR("World::validate: LOD record %u of node %u differs from buildLod", k, i);
                return false;
            }
        }
    }
    return true;
}

// ---- World ----

World::World(uint32_t rootLevel, std::span<const LodMaterial> materials, uint32_t workerThreads)
    : m_impl(std::make_unique<Impl>(rootLevel, materials,
                                    workerThreads != 0 ? workerThreads : defaultWorkers())) {}

World::~World() = default;
World::World(World&&) noexcept = default;
World& World::operator=(World&&) noexcept = default;

World World::fromTree(const VoxelTree& tree, std::span<const LodMaterial> materials, uint32_t workerThreads) {
    World w(tree.rootLevel(), materials, workerThreads);
    // Each level-1 node is one brick: walk the tree and write the bricks into the chunks.
    struct Walker {
        World& w;
        const VoxelTree& t;
        void run(uint32_t idx, uint32_t level, ivec3 origin) {
            const Node n = t.nodes()[idx];
            if (level == 1) {
                if (n.mask() != 0)
                    w.writeBrick(origin, n.mask(), &t.attrs()[n.childBase]);
                return;
            }
            uint32_t k = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                if (((n.mask() >> i) & 1u) == 0)
                    continue;
                run(n.childBase + k, level - 1, origin + childCoord(i) * levelSize(level - 1));
                ++k;
            }
        }
    };
    Walker{w, tree}.run(0, tree.rootLevel(), ivec3{0, 0, 0});
    w.compact();
    return w;
}

uint32_t World::rootLevel() const { return m_impl->rootLevel; }

void World::setMaterials(std::span<const LodMaterial> materials) { m_impl->setMaterials(materials); }

bool World::set(ivec3 p, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "World::set with material 0");
    return m_impl->setVoxel(p, attr);
}

bool World::erase(ivec3 p) { return m_impl->eraseVoxel(p); }

std::optional<VoxelAttr> World::get(ivec3 p) const {
    if (!m_impl->contains(p))
        return std::nullopt;
    const ivec3 cc = chunkOf(p);
    const Chunk* c = m_impl->find(cc);
    if (c == nullptr)
        return std::nullopt;
    return c->tree.get(p - chunkOrigin(cc));
}

uint64_t World::readBrick(ivec3 brickOrigin, std::vector<VoxelAttr>* attrs) const {
    TV_ASSERT((brickOrigin.x & 3) == 0 && (brickOrigin.y & 3) == 0 && (brickOrigin.z & 3) == 0,
              "World::readBrick origin not a multiple of 4");
    // The extent is a multiple of 4, so a brick origin inside the world is a whole brick inside it.
    if (!m_impl->contains(brickOrigin))
        return 0;
    const ivec3 cc = chunkOf(brickOrigin);
    const Chunk* c = m_impl->find(cc);
    if (c == nullptr)
        return 0;
    return c->tree.readBrick(brickOrigin - chunkOrigin(cc), attrs);
}

void World::writeBrick(ivec3 brickOrigin, uint64_t mask, const VoxelAttr* attrs) {
    TV_ASSERT((brickOrigin.x & 3) == 0 && (brickOrigin.y & 3) == 0 && (brickOrigin.z & 3) == 0,
              "World::writeBrick origin not a multiple of 4");
    m_impl->writeBrick(brickOrigin, mask, attrs);
}

void World::fillBox(ivec3 minCorner, ivec3 maxExclusive, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "World::fillBox with material 0");
    m_impl->fillBox(minCorner, maxExclusive, attr);
}

void World::eraseBox(ivec3 minCorner, ivec3 maxExclusive) { m_impl->eraseBox(minCorner, maxExclusive); }

void World::fillSphere(vec3 center, float radius, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "World::fillSphere with material 0");
    m_impl->fillSphere(center, radius, attr, false);
}

void World::eraseSphere(vec3 center, float radius) { m_impl->fillSphere(center, radius, VoxelAttr{}, true); }

void World::buildRegion(ivec3 minCorner, ivec3 maxExclusive, const VoxelTree::BrickSampler& sampler) {
    m_impl->buildRegion(minCorner, maxExclusive, sampler);
}

bool World::dirty() const {
    return !m_impl->dirtyKeys.empty() || !m_impl->lodKeys.empty() || m_impl->pool->inFlight() != 0;
}

CommitResult World::commit(const CommitOptions& options) { return m_impl->runCommit(options); }

void World::compact() { m_impl->compactNow(); }

TreeView World::view() const { return m_impl->flatView(); }

std::span<const Node> World::nodes() const { return {m_impl->nodes.data(), m_impl->nodeArena.hw}; }
std::span<const VoxelAttr> World::attrs() const { return {m_impl->attrs.data(), m_impl->attrArena.hw}; }
std::span<const NodeLod> World::lodNodes() const { return {m_impl->lodNodes.data(), m_impl->nodeArena.hw}; }
std::span<const LodRecord> World::lodRecords() const { return {m_impl->records.data(), m_impl->recArena.hw}; }
uint32_t World::nodeCapacity() const { return uint32_t(m_impl->nodes.size()); }
uint32_t World::attrCapacity() const { return uint32_t(m_impl->attrs.size()); }
uint32_t World::lodRecordCapacity() const { return uint32_t(m_impl->records.size()); }

uint32_t World::chunkCount() const {
    uint32_t n = 0;
    for (const auto& kv : m_impl->chunks)
        n += kv.second.committed ? 1u : 0u;
    return n;
}

uint64_t World::voxelCount() const {
    uint64_t n = 0;
    for (const auto& kv : m_impl->chunks)
        n += kv.second.tree.stats().voxelCount;
    return n;
}

bool World::validate() const { return m_impl->validate(); }

} // namespace tv::voxel
