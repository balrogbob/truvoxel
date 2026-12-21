#include "voxel/world.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <iterator>
#include <map>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>

#include "core/log.hpp"
#include "voxel/truncate.hpp"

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

// Size classes of the pools (M14d). Exact for n <= 8 (1, 2, 4, 8 elements: classes 0..3); above that four
// per octave, 2^k * {1, 1.25, 1.5, 1.75} for k >= 3 (8, 10, 12, 14, 16, 20, 24, 28, 32, ...: class
// 3 + 4 (k - 3) + j for 2^k + j 2^(k-2)). The class of n is the smallest one that holds it.
constexpr uint32_t kMaxBlock = uint32_t(1) << 30;

uint8_t classOf(uint32_t n) {
    if (n <= 8)
        return static_cast<uint8_t>(std::bit_width(n - 1u));
    const uint32_t m = n - 1u;
    const uint32_t k = uint32_t(std::bit_width(m)) - 1u; // >= 3
    return static_cast<uint8_t>(3u + 4u * (k - 3u) + (((m >> (k - 2u)) & 3u) + 1u));
}

uint32_t classSize(uint8_t cls) {
    if (cls <= 3)
        return uint32_t(1) << cls;
    const uint32_t k = 3u + (cls - 3u) / 4u;
    const uint32_t r = (cls - 3u) % 4u;
    return (uint32_t(1) << k) + r * (uint32_t(1) << (k - 2u));
}

// A block of an arena: `used` live elements at `first` inside a class of classSize(cls) elements.
struct Block {
    uint32_t first = 0;
    uint32_t used = 0; // 0 = no block
    uint8_t cls = 0;
};

// Allocator of one flat array over [base, hw): a coalescing free-extent allocator (M14d). A block's size is
// classSize(cls) elements. Free space is a set of extents, kept by position (`freeByPos`: first -> length)
// and by size (`freeBySize`: (length, first)); an extent is never adjacent to another (give() merges) and
// never ends at hw (it lowers hw instead), so a free extent is always followed by a live block. Live blocks
// are indexed by position (`live`: first -> the owner chunk's key) so compaction finds the highest one.
// Invariant (World::validate): the live blocks' sizes plus the free extents tile [base, hw) exactly.
struct Arena {
    // lowestFit() scans the free extents from the lowest address at most this many before it falls back to the
    // best fit of the size index (a cap on the cost of one compaction step).
    static constexpr uint32_t kScanLimit = 2048;

    uint32_t base = 0;
    uint32_t hw = 0;
    uint64_t freeElems = 0; // elements of the free extents inside [base, hw)
    std::map<uint32_t, uint32_t> freeByPos;
    std::set<std::pair<uint32_t, uint32_t>> freeBySize;
    std::map<uint32_t, uint64_t> live;

    void reset(uint32_t newBase) {
        base = hw = newBase;
        freeElems = 0;
        freeByPos.clear();
        freeBySize.clear();
        live.clear();
    }
    uint32_t extent() const { return hw - base; }
    // A block for n > 0 elements of the size class of n: the free extent of the least length >= that size
    // (the lowest first on ties; the rest of it stays free), else the end (hw grows).
    uint32_t take(uint32_t n, uint8_t& cls, uint64_t owner) {
        TV_ASSERT(n > 0 && n <= kMaxBlock, "block of %u elements", n);
        cls = classOf(n);
        const uint32_t size = classSize(cls);
        uint32_t r;
        const auto it = freeBySize.lower_bound({size, 0u});
        if (it != freeBySize.end()) {
            r = it->second;
            carve(r, size);
        } else {
            r = hw;
            hw += size;
        }
        live[r] = owner;
        return r;
    }
    // Takes the first `size` elements of the free extent at `first`; the rest of it stays free.
    void carve(uint32_t first, uint32_t size) {
        const uint32_t len = freeByPos.at(first);
        TV_ASSERT(len >= size, "Arena::carve: extent too small");
        eraseFree(first, len);
        if (len > size)
            insertFree(first + size, len - size);
    }
    void give(Block& b) {
        if (b.used != 0) {
            live.erase(b.first);
            release(b.first, classSize(b.cls));
        }
        b = Block{};
    }
    // Shrinks a live block to the smaller class `newCls`; the tail becomes free.
    void shrink(Block& b, uint8_t newCls) {
        const uint32_t oldSize = classSize(b.cls), newSize = classSize(newCls);
        TV_ASSERT(newSize <= oldSize, "Arena::shrink grows a block");
        b.cls = newCls;
        if (newSize < oldSize)
            release(b.first + newSize, oldSize - newSize);
    }
    // Frees [first, first + len): merged with the neighbouring extents; an extent that reaches hw lowers hw.
    void release(uint32_t first, uint32_t len) {
        const auto next = freeByPos.find(first + len);
        if (next != freeByPos.end()) {
            const uint32_t nextLen = next->second;
            eraseFree(first + len, nextLen);
            len += nextLen;
        }
        auto prev = freeByPos.lower_bound(first);
        if (prev != freeByPos.begin()) {
            --prev;
            if (prev->first + prev->second == first) {
                const uint32_t prevFirst = prev->first, prevLen = prev->second;
                eraseFree(prevFirst, prevLen);
                first = prevFirst;
                len += prevLen;
            }
        }
        if (first + len == hw)
            hw = first;
        else
            insertFree(first, len);
    }
    void insertFree(uint32_t first, uint32_t len) {
        freeByPos[first] = len;
        freeBySize.insert({len, first});
        freeElems += len;
    }
    void eraseFree(uint32_t first, uint32_t len) {
        freeByPos.erase(first);
        freeBySize.erase({len, first});
        freeElems -= len;
    }
    // The free extent that ends at `end`, if any.
    bool holeBelow(uint32_t end, uint32_t& first, uint32_t& len) const {
        auto it = freeByPos.lower_bound(end);
        if (it == freeByPos.begin())
            return false;
        --it;
        if (it->first + it->second != end)
            return false;
        first = it->first;
        len = it->second;
        return true;
    }
    // The lowest-addressed free extent below `limit` with length >= need (the first of the scan's
    // kScanLimit lowest extents, else the best fit of the size index if it lies below `limit`).
    bool lowestFit(uint32_t need, uint32_t limit, uint32_t& first) const {
        if (freeBySize.empty() || freeBySize.rbegin()->first < need)
            return false;
        uint32_t scanned = 0;
        for (auto it = freeByPos.begin(); it != freeByPos.end() && it->first < limit; ++it) {
            if (it->second >= need) {
                first = it->first;
                return true;
            }
            if (++scanned >= kScanLimit) {
                const auto best = freeBySize.lower_bound({need, 0u});
                if (best == freeBySize.end() || best->second >= limit)
                    return false;
                first = best->second;
                return true;
            }
        }
        return false;
    }
};

// A chunk's block in block-relative indices: nodes (children run of the chunk root first),
// attributes, and leaf[i] = 1 when node i is at level 1 (its childBase indexes attrs).
struct Layout {
    std::vector<Node> nodes;
    std::vector<VoxelAttr> attrs;
    std::vector<uint8_t> leaf;
    uint64_t rootMask = 0;
    bool rootTruncated = false; // M12: the chunk root is a truncated node (no block below it)
    uint64_t voxels = 0;        // solid voxels of the chunk (counted for a full layout)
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
        out.nodes[base + k].reserved = cs.reserved;
        out.leaf[base + k] = level == 2 ? 1 : 0;
        if (level == 2)
            out.voxels += uint64_t(std::popcount(cs.mask()));
        if (!isTruncated(cs)) {
            const uint32_t cb = emitChildren(N, A, cs.mask(), cs.childBase, level - 1, out);
            out.nodes[base + k].childBase = cb;
        } // a truncated node stores no children (childBase 0, M12)
        ++k;
    }
    return base;
}

void layoutFromTree(const VoxelTree& t, Layout& L) {
    L = Layout{};
    const Node* N = t.nodes().data();
    L.rootMask = N[0].mask();
    emitChildren(N, t.attrs().data(), N[0].mask(), N[0].childBase, t.rootLevel(), L);
    if (t.rootLevel() == 1)
        L.voxels = uint64_t(std::popcount(L.rootMask)); // emitChildren counts below level 2 only
}

// truncated: the chunk root is a truncated node, so its block is empty (M12).
void layoutFromFlat(const std::vector<Node>& N, const std::vector<VoxelAttr>& A, uint64_t mask,
                    uint32_t childBase, bool truncated, Layout& L) {
    L = Layout{};
    L.rootMask = mask;
    L.rootTruncated = truncated;
    if (!truncated)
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

// `extent` is the view's size in its own units (kChunkSize, or a coarse chunk's 256 / 4^f, M13e;
// the snapshot then has (extent / 4)^2 entries per face).
uint64_t snapMask(const Snapshot& s, ivec3 cell, int32_t extent = kChunkSize) {
    int out = -1;
    int count = 0;
    for (int a = 0; a < 3; ++a)
        if (cell[a] < 0 || cell[a] >= extent) {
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
    if (cell[b] < 0 || cell[b] >= extent || cell[c] < 0 || cell[c] >= extent)
        return 0;
    const int32_t n = extent >> 2;
    return s[size_t(a * 2 + side) * size_t(n * n) + size_t(u * n + v)];
}

// Work for one chunk: its content (a tree copy, or generated by the source on the worker), its
// border snapshot and its target tier; the worker's output is a Layout and the chunk's LOD in
// block-relative indices (see integrate in World::Impl).
struct Job {
    uint64_t seq = 0;
    uint64_t key = 0;
    ChunkTier target = ChunkTier::Full; // Absent: no content is built, the result is empty
    bool voxels = false;   // the tree changed since the previous job (block rewritten)
    bool emissive = false; // an edit since the previous job touched an emissive voxel
    bool request = false;  // a tier request (M12)
    ivec3 origin{};        // chunk min corner, world voxels
    bool generate = false; // the content is generated by the source (tree starts empty)
    uint32_t coarse = 0;   // M13e: f >= 1: generate (and build) the chunk at 4^f-voxel resolution
    std::shared_ptr<std::atomic<uint64_t>> generated; // whole-chunk generations (M12 stats)
    uint8_t genFaces = 0;  // bit axis * 2 + side: that border face is generated by the source
    std::array<ivec3, 6> genOrigin{}; // min corner of the neighbour of each generated face
    std::shared_ptr<const ChunkSource> source;
    VoxelTree tree{kChunkLevel};
    // Border (M12 memory): the snapshot is assembled on the worker. Before that, the main thread
    // holds only the faces read from the neighbours' trees (ownFace[i] with the kSnapSize masks
    // at ownData[i * kSnapSize]); the rest is zero, or generated by the source on the worker.
    bool hasBorder = false;
    std::vector<uint8_t> ownFace;
    std::vector<uint64_t> ownData;
    std::shared_ptr<Snapshot> border; // set by buildJobInputs (worker) when hasBorder
    std::shared_ptr<const std::vector<LodMaterial>> materials;
};

// Writes the level-1 masks of a neighbour's face layer (its layer touching our face, the same
// cells snapshot() reads from a tree) generated by the source into s[face].
void fillFace(Snapshot& s, int a, int side, const ChunkSource& src, ivec3 nbOrigin) {
    VoxelTree scratch(kChunkLevel);
    ivec3 lo{0, 0, 0};
    ivec3 hi{kChunkSize, kChunkSize, kChunkSize};
    lo[a] = side ? 0 : kChunkSize - 4;
    hi[a] = side ? 4 : kChunkSize;
    src.generate(nbOrigin, lo, hi, scratch);
    const int b = (a + 1) % 3;
    const int c = (a + 2) % 3;
    std::vector<VoxelAttr> tmp;
    for (int32_t u = 0; u < 64; ++u)
        for (int32_t v = 0; v < 64; ++v) {
            ivec3 cell{};
            cell[a] = side ? 0 : kChunkSize - 4;
            cell[b] = 4 * u;
            cell[c] = 4 * v;
            tmp.clear();
            s[size_t(a * 2 + side) * kSnapSize + size_t(u * 64 + v)] = scratch.readBrick(cell, &tmp);
        }
}

// M13e: the coarse border snapshot of a job (n = 64 / 4^f level-1 cells per face axis; entry
// u * n + v of face a * 2 + side holds the 4 x 4 x 4 coarse voxels of the neighbour's layer
// touching our face, only that layer's bits set, as the exposure test reads them).
// A neighbour face the World holds at full resolution (a 64 x 64 grid of level-1 masks, only the
// 4 voxels nearest the face) becomes coarse by majority: a coarse voxel (a column of 4^f x 4^f
// voxels in the plane) is solid iff at least half of that column's 4 voxel-deep layer is solid.
// (The layer is 4 voxels deep, not 4^f: a proxy for the coarse voxel's cube, cheap and exact
// for neighbours that are solid or empty through the layer, as ground slabs are.) A neighbour
// face the source provides is generateCoarse of the 4-coarse-voxel slab touching the face (box multiples of 4).
void fillCoarseBorder(Job& j) {
    const uint32_t f = j.coarse;
    const int32_t E = kChunkSize >> (2 * f); // coarse extent, voxels
    const int32_t n = E >> 2;                // level-1 cells per axis
    const int32_t s = int32_t(1) << (2 * f); // full voxels per coarse voxel, per axis
    auto out = std::make_shared<Snapshot>(size_t(6) * size_t(n) * size_t(n), 0);
    auto bit = [](int a, int b, int c, int32_t la, int32_t lb, int32_t lc) {
        int32_t p[3] = {0, 0, 0};
        p[a] = la;
        p[b] = lb;
        p[c] = lc;
        return uint64_t(1) << (p[0] + 4 * p[1] + 16 * p[2]);
    };
    for (size_t i = 0; i < j.ownFace.size(); ++i) {
        const int face = j.ownFace[i];
        const int a = face / 2;
        const int side = face % 2;
        const int b = (a + 1) % 3;
        const int c = (a + 2) % 3;
        const uint64_t* data = j.ownData.data() + i * kSnapSize;
        const int32_t blocks = s / 4; // 4-voxel blocks per coarse voxel, per axis
        for (int32_t cu = 0; cu < E; ++cu)
            for (int32_t cv = 0; cv < E; ++cv) {
                int32_t sum = 0;
                for (int32_t U = cu * blocks; U < (cu + 1) * blocks; ++U)
                    for (int32_t V = cv * blocks; V < (cv + 1) * blocks; ++V)
                        sum += std::popcount(data[U * 64 + V]);
                if (2 * sum < 4 * s * s)
                    continue;
                (*out)[size_t(face) * size_t(n * n) + size_t((cu >> 2) * n + (cv >> 2))] |=
                    bit(a, b, c, side ? 0 : 3, cu & 3, cv & 3);
            }
    }
    for (int face = 0; face < 6; ++face) {
        if (((j.genFaces >> face) & 1u) == 0)
            continue;
        const int a = face / 2;
        const int side = face % 2;
        const int b = (a + 1) % 3;
        const int c = (a + 2) % 3;
        VoxelTree scratch(kChunkLevel - f);
        ivec3 lo{0, 0, 0};
        ivec3 hi{E, E, E};
        lo[a] = side ? 0 : E - 4; // a brick-aligned slab, 4 coarse voxels thick (as fillFace)
        hi[a] = lo[a] + 4;
        j.source->generateCoarse(j.genOrigin[size_t(face)], f, lo, hi, scratch);
        std::vector<VoxelAttr> tmp;
        for (int32_t u = 0; u < n; ++u)
            for (int32_t v = 0; v < n; ++v) {
                ivec3 cell{};
                cell[a] = side ? 0 : E - 4;
                cell[b] = 4 * u;
                cell[c] = 4 * v;
                tmp.clear();
                (*out)[size_t(face) * size_t(n * n) + size_t(u * n + v)] = scratch.readBrick(cell, &tmp);
            }
    }
    j.ownData.clear();
    j.ownData.shrink_to_fit();
    j.border = std::move(out);
}

// Generates the job's content and border faces that the source provides (on the worker).
void buildJobInputs(Job& j) {
    if (j.generate && j.coarse != 0) {
        // M13e: the chunk at 4^f-voxel resolution (a tree of rootLevel kChunkLevel - f).
        const int32_t E = kChunkSize >> (2 * j.coarse);
        j.tree = VoxelTree(kChunkLevel - j.coarse);
        j.source->generateCoarse(j.origin, j.coarse, ivec3{0, 0, 0}, ivec3{E, E, E}, j.tree);
        if (j.generated)
            j.generated->fetch_add(1, std::memory_order_relaxed);
        if (j.tree.nodes()[0].mask() != 0)
            fillCoarseBorder(j);
        return;
    }
    // M13d: the chunk's own content first. An empty chunk commits nothing (processJob returns
    // at once), so its border (faces of the neighbours, generated or not) is never read: skip it.
    if (j.generate) {
        j.source->generate(j.origin, ivec3{0, 0, 0}, ivec3{kChunkSize, kChunkSize, kChunkSize}, j.tree);
        if (j.generated)
            j.generated->fetch_add(1, std::memory_order_relaxed);
    }
    if (j.tree.nodes()[0].mask() == 0)
        return;
    if (j.hasBorder) {
        auto out = std::make_shared<Snapshot>(6 * kSnapSize, 0);
        for (size_t i = 0; i < j.ownFace.size(); ++i)
            std::copy_n(j.ownData.begin() + ptrdiff_t(i * kSnapSize), kSnapSize,
                        out->begin() + ptrdiff_t(size_t(j.ownFace[i]) * kSnapSize));
        j.ownData.clear();
        j.ownData.shrink_to_fit();
        j.border = std::move(out);
    }
    for (int f = 0; f < 6; ++f)
        if ((j.genFaces >> f) & 1u)
            fillFace(*j.border, f / 2, f % 2, *j.source, j.genOrigin[size_t(f)]);
}

struct JobResult {
    uint64_t seq = 0;
    uint64_t key = 0;
    ChunkTier target = ChunkTier::Absent;
    bool voxels = false;
    bool emissive = false;
    bool request = false;
    bool generated = false;
    bool coarse = false;                 // M13e: built from a coarse-generated tree
    uint32_t coarseF = 0;                // ... with this f (0: not coarse)
    bool empty = true;
    bool fullEmissive = false;           // the full content has an emissive voxel
    Layout layout;
    std::vector<NodeLod> lodBlock; // parallel to layout.nodes (recordBase local to records)
    NodeLod rootLod{};
    LodSums rootSums{};
    std::vector<LodRecord> records;
    uint64_t contentVoxels = 0;          // solid voxels of the full content
    std::optional<VoxelTree> tree;       // generated full content (Full targets), for the World
};

// True if some attribute's material emits light (the same test as World::Impl::setMaterials).
bool hasEmissive(const std::vector<VoxelAttr>& attrs, const std::vector<LodMaterial>& mats) {
    for (const VoxelAttr& a : attrs)
        if (a.material < mats.size()) {
            const vec3 e = mats[a.material].emission;
            if (e.x > 0.0f || e.y > 0.0f || e.z > 0.0f)
                return true;
        }
    return false;
}

// Builds the chunk's block and LOD from its full content (j.tree) and border. Coarse targets
// truncate the result (truncateTree, keepLevel = target): the layout and LOD then describe the
// truncated chunk, while rootSums stay those of the full content.
JobResult processJob(Job& j) {
    JobResult r;
    r.seq = j.seq;
    r.key = j.key;
    r.target = j.target;
    r.voxels = j.voxels;
    r.emissive = j.emissive;
    r.request = j.request;
    r.generated = j.generate;
    r.coarse = j.coarse != 0;
    r.coarseF = j.coarse;
    if (j.tree.nodes()[0].mask() == 0)
        return r;
    r.empty = false;
    layoutFromTree(j.tree, r.layout);
    // M13e: j.tree is a coarse tree of rootLevel R = kChunkLevel - f (f == 0: the full chunk).
    const uint32_t rootLevel = j.tree.rootLevel();
    const uint32_t f = kChunkLevel - rootLevel;
    r.contentVoxels = r.layout.voxels << (6 * f); // 64^f voxels per coarse voxel
    r.fullEmissive = hasEmissive(r.layout.attrs, *j.materials);
    // The chunk as a tree in the storage format: root at 0, block nodes at 1..
    std::vector<Node> packed(r.layout.nodes.size() + 1);
    packed[0].setMask(r.layout.rootMask);
    packed[0].childBase = rootLevel == 1 ? 0 : 1; // a level-1 root's children are attributes
    for (size_t i = 0; i < r.layout.nodes.size(); ++i) {
        packed[i + 1] = r.layout.nodes[i];
        if (!r.layout.leaf[i])
            packed[i + 1].childBase += 1;
    }
    std::vector<NodeLod> lod(packed.size());
    LodBorder border;
    if (j.border)
        border.mask = [b = j.border, ext = int32_t(kChunkSize >> (2 * f))](ivec3 cell) {
            return snapMask(*b, cell, ext);
        };
    const LodBuilder builder{std::span<const LodMaterial>(*j.materials)};
    const TreeView view(std::span<const Node>(packed), std::span<const VoxelAttr>(r.layout.attrs),
                        rootLevel);
    r.rootSums = builder.subtree(view, 0, rootLevel, ivec3{0, 0, 0}, lod, r.records,
                                 j.border ? &border : nullptr);
    if (f != 0) {
        // Sums in full-resolution units: a coarse voxel stands for 64^f voxels, a coarse face
        // for 16^f voxel faces (the weights are face counts).
        const double wf = double(uint64_t(1) << (4 * f));
        const double cf = double(uint64_t(1) << (6 * f));
        LodSums& q = r.rootSums;
        q.weight *= wf;
        q.count *= cf;
        for (int k = 0; k < 3; ++k) {
            q.albedoW[k] *= wf;
            q.emissionW[k] *= wf;
            q.normalW[k] *= wf;
            q.albedo[k] *= cf;
            q.emission[k] *= cf;
            q.normal[k] *= cf;
        }
    }
    if (j.target == ChunkTier::Full || j.target == ChunkTier::Absent) {
        r.rootLod = lod[0];
        r.lodBlock.assign(lod.begin() + 1, lod.end());
        return r;
    }
    // Coarse tier (M12): keep the nodes of level >= keepLevel, LOD from the full build.
    LodData full;
    full.nodes = lod;
    full.records = r.records;
    // A coarse tree's levels are the chunk's minus f: chunk level k is coarse level k - f >= 1.
    TruncatedTree t = truncateTree(view, full, static_cast<uint32_t>(j.target) - f);
    TV_ASSERT(t.nodes.size() == 1 || t.nodes[0].childBase == 1,
              "truncated chunk: the root's children do not start at 1");
    r.layout = Layout{};
    r.layout.rootMask = t.nodes[0].mask();
    r.layout.rootTruncated = isTruncated(t.nodes[0]);
    for (size_t i = 1; i < t.nodes.size(); ++i) {
        Node x = t.nodes[i];
        if (!isTruncated(x))
            x.childBase -= 1; // block-relative (packed index = block index + 1)
        r.layout.nodes.push_back(x);
        r.layout.leaf.push_back(0);
    }
    // Moved, not copied: a copy-assignment would keep the capacity of the full build's records
    // (the result would hold the whole chunk's LOD until it is integrated).
    r.records = std::move(t.records);
    r.rootLod = t.lod[0];
    r.lodBlock = std::vector<NodeLod>(t.lod.begin() + 1, t.lod.end());
    return r;
}

// Runs a job on the calling thread (a worker, or validate()).
JobResult runJob(Job& job) {
    buildJobInputs(job);
    JobResult r = processJob(job);
    if (job.generate && job.target == ChunkTier::Full)
        r.tree = std::move(job.tree);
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
    // A job that throws (on a worker or on the caller) is dropped and its exception is rethrown by take().
    // With block, the calling thread runs queued jobs (M13d) until every submitted job has
    // finished; the results are the same as the workers', and the caller sorts them by sequence.
    std::vector<JobResult> take(bool block) {
        std::unique_lock<std::mutex> lk(m_mutex);
        if (block) {
            for (;;) {
                if (m_done.size() == m_outstanding || m_error)
                    break;
                if (m_jobs.empty()) {
                    m_cvDone.wait(lk, [this] {
                        return m_done.size() == m_outstanding || !m_jobs.empty() || m_error;
                    });
                    if (m_error)
                        break;
                    continue;
                }
                JobResult result;
                {
                    Job job = std::move(m_jobs.front());
                    m_jobs.pop_front();
                    lk.unlock();
                    try {
                        result = runJob(job);
                    } catch (...) {
                        // Keep the pool consistent (the job is gone) before propagating.
                        lk.lock();
                        --m_outstanding;
                        throw;
                    }
                } // the job's buffers are freed before the lock is taken again
                lk.lock();
                m_done.push_back(std::move(result));
                m_cvDone.notify_all();
            }
        }
        if (m_error) // a job threw on a worker (or here): propagate on the calling thread
            std::rethrow_exception(std::exchange(m_error, nullptr));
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
            JobResult result;
            std::exception_ptr error;
            try {
                result = runJob(job);
            } catch (...) {
                error = std::current_exception();
            }
            job = Job{}; // free the job's buffers outside the lock
            {
                std::lock_guard<std::mutex> lk(m_mutex);
                if (error) {
                    // The job is gone: keep the counts consistent, rethrow in take() (first error wins).
                    --m_outstanding;
                    if (!m_error)
                        m_error = error;
                } else {
                    m_done.push_back(std::move(result));
                }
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
    std::exception_ptr m_error; // first exception thrown by a worker's job, rethrown by take()
};

} // namespace

// The chunk's edit state (tree) and its committed state (blocks). dirty: the tree changed since
// the last job was submitted; lodDirty: a neighbour's border changed since then. Timestamps are
// stamped by commit(): dirtySince at the first commit that sees the chunk dirty, lastEdit at
// each commit that follows an edit (edits themselves do not know `now`).
// Streaming (M12): `full` = the chunk's content is its tree, editable (Full); otherwise the tree
// holds the content only when `retained` (a chunk that is not sourced, or was edited). `tier`
// is the committed tier (Absent when not committed). A request (reqSet, reqTier) is the
// caller's latest wish; reqPending = not yet submitted.
// What a chunk contributes to the O(1) counters of World::Impl (see Impl::sync).
struct Acct {
    bool committed = false;
    uint8_t tier = 0;       // committed tier (when committed)
    uint64_t voxels = 0;    // contentVoxels when committed
    bool retained = false;  // a retained tree of a non-Full chunk
    uint64_t bytes = 0;     // its size
    bool req = false;       // a tier request not yet submitted
    uint64_t gpuBytes = 0;  // M14d: the committed blocks' bytes in the GPU scene (chunkGpuBytes)
    uint64_t usedBytes = 0; // ... of which the elements in use (no class padding)
    uint64_t pow2Bytes = 0; // ... what power-of-two classes would have taken (the pools' classes before M14d)
};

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
    // M12 streaming.
    ChunkTier tier = ChunkTier::Absent; // committed tier
    bool rootTruncated = false;         // committed chunk root is truncated (tier != Full)
    bool full = false;                  // the tree is the Full content (editable)
    bool retained = false;              // non-full, and the tree still holds the content
    bool sourced = false;               // the content is the source's, unedited since
    bool emptyCoarse = false;           // M13e: built empty from a coarse tree (not known empty)
    uint32_t builtF = 0;                // M13e: the f the committed build was generated with (0: exact);
                                        // validate() rebuilds with it, whatever setCoarseGeneration says now
    bool reqSet = false;                // a tier request is outstanding
    bool reqPending = false;            // ... and not yet submitted
    ChunkTier reqTier = ChunkTier::Absent;
    double reqPrio = 0.0;
    uint64_t contentVoxels = 0;         // solid voxels of the full content (committed)
    bool emissiveFull = false;          // the tree may hold an emissive voxel (conservative)
    Acct acct;                          // what this chunk is counted as (Impl::sync)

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
        uint32_t streamResults = 0; // M12: tier-request results
        bool emissive = false;
    };

    uint32_t rootLevel = 0;
    uint32_t chunksPerAxis = 1;
    std::shared_ptr<const std::vector<LodMaterial>> materials;
    std::vector<uint8_t> emissive; // per material id
    bool anyEmissive = false;
    bool materialsChanged = false;
    std::unordered_map<uint64_t, Chunk> chunks;
    std::vector<uint64_t> dirtyKeys, lodKeys, editedKeys, reqKeys;
    uint64_t nextSeq = 0;
    std::unique_ptr<WorkerPool> pool;
    // M12 streaming.
    std::shared_ptr<const ChunkSource> source;
    bool coarseGen = true; // M13e: generate coarse tiers with generateCoarse (setCoarseGeneration)
    uint64_t editsDropped = 0;
    // Whole-chunk generations on the workers (any tier), shared with the jobs.
    std::shared_ptr<std::atomic<uint64_t>> generated = std::make_shared<std::atomic<uint64_t>>(0);
    // O(1) counters of streamStats/hasTruncation, maintained by sync() from each chunk's Acct.
    uint32_t tierCount[5] = {};     // committed chunks per tier
    uint64_t tierBytes[5] = {};     // M14d: committed GPU scene bytes per tier
    uint64_t usedBytes = 0;         // M14d: the committed blocks' elements in use, in bytes
    uint64_t pow2Bytes = 0;         // M14d: the committed blocks at power-of-two classes, in bytes
    uint64_t contentVoxels = 0;     // solid voxels of the committed chunks' full content
    uint32_t retainedCount = 0;
    uint64_t retainedBytes = 0;
    uint32_t reqPendingCount = 0;
    StreamBudgetReport budgetReport; // M14d

    // Flat arrays. nodes and lodNodes are parallel; their size is the capacity.
    std::vector<Node> nodes;
    std::vector<NodeLod> lodNodes;
    std::vector<VoxelAttr> attrs;
    std::vector<LodRecord> records;
    Arena nodeArena, attrArena, recArena;
    uint32_t topCap = kMinTopCap;
    uint32_t topCount = 1;
    // M14d pool compaction (compactPass): bytes of blocks moved since construction (in total and per array:
    // nodes with lodNodes, attrs, records), commits so far, and the commit and time (CommitOptions::now) of
    // the last resize (grow or shrink) of each array.
    uint64_t compactMovedBytes = 0;
    uint64_t compactMoved[3] = {};
    int64_t commitSerial = 0;
    double commitNow = 0.0;
    int64_t lastResize[3] = {};
    double lastResizeTime[3] = {};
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
            if ((c.committed || c.inFlight) && !c.lodDirty) {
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
        // M13e: with coarse generation a coarse neighbour's border from this chunk is the source's
        // generateCoarse while the chunk is sourced and a majority over the outer 4 voxel layers of
        // its tree once edited: the first edit changes the rule for every face, and later edits
        // within 4 voxels of a face change the majority. (Coarse generation off: borders are the
        // exact outer layer only, nothing changes.)
        const bool lostSource = c.sourced && coarseGen;
        c.sourced = false; // edited: the content is no longer the source's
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
        c.emissiveFull = c.emissiveFull || emis;
        const int32_t reach = coarseGen ? 4 : 1; // voxels from the face that the neighbours' borders read
        for (int a = 0; a < 3; ++a) {
            ivec3 nb = cc;
            if ((lostSource || lo[a] < reach) && cc[a] > 0) {
                nb[a] = cc[a] - 1;
                markLod(nb);
            }
            if ((lostSource || hi[a] > kChunkSize - reach) && cc[a] + 1 < int32_t(chunksPerAxis)) {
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

    // Streaming helpers (M12).
    // The Full chunk an edit at cc may change (created in a World without a source when
    // `create`); nullptr when the edit is dropped (counted in editsDropped).
    Chunk* editable(ivec3 cc, bool create);
    ChunkTier targetOf(const Chunk& c) const;
    // M13e: f >= 1 if a job for tier `t` of a sourced chunk is generated coarse, else 0.
    uint32_t coarseFor(ChunkTier t) const {
        if (!coarseGen || source == nullptr || t == ChunkTier::Full || t == ChunkTier::Absent)
            return 0;
        const uint32_t k = static_cast<uint32_t>(t);
        const uint32_t f = source->coarseLevels(k);
        return f >= 1 && f + 1 <= k ? f : 0;
    }
    void leaveFull(Chunk& c);
    void markNeighbours(ivec3 cc);
    void requestTier(ivec3 cc, ChunkTier tier, float priority);
    // Re-counts chunk c in the O(1) counters (call after any change of its streaming state).
    void sync(Chunk& c);
    void addAcct(const Acct& a);
    void removeAcct(const Acct& a);
    // Border of a job for chunk c: the neighbours' face layers known now (Full or retained
    // trees); faces of the others that the source provides are marked for generation.
    void makeBorder(const Chunk& c, Job& j) const;
    // Full build of a committed chunk from its current content, as a worker would make it.
    JobResult expectedResult(const Chunk& c) const;
    bool streamingState() const;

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
        noteResize(0);
    }
    void ensureAttrs(uint32_t need) {
        if (need <= attrs.size())
            return;
        attrs.resize(std::bit_ceil(std::max<uint32_t>(need, uint32_t(attrs.size() + attrs.size() / 2))));
        grownAttrs = true;
        noteResize(1);
    }
    void ensureRecords(uint32_t need) {
        if (need <= records.size())
            return;
        records.resize(std::bit_ceil(std::max<uint32_t>(need, uint32_t(records.size() + records.size() / 2))));
        grownRecords = true;
        noteResize(2);
    }
    // A resize (grow or shrink) of array w starts its cooldown against shrinking (maybeShrink).
    void noteResize(int w) {
        lastResize[w] = commitSerial;
        lastResizeTime[w] = commitNow;
    }
    void placeLayout(Chunk& c, const Layout& L);
    uint32_t placeRecords(Chunk& c, uint32_t n);
    void releaseChunk(Chunk& c) {
        nodeArena.give(c.nodes);
        attrArena.give(c.attrs);
        recArena.give(c.records);
        c.committed = false;
        c.rootMask = 0;
        c.rootTruncated = false;
        c.tier = ChunkTier::Absent;
        c.contentVoxels = 0;
    }

    // Commit steps.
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
    // Incremental compaction of the arenas (commit step 6) and shrinking of the arrays.
    static constexpr uint64_t kElemBytes[3] = {sizeof(Node) + sizeof(NodeLod), sizeof(VoxelAttr), sizeof(LodRecord)};
    Arena& arenaOf(int which) { return which == 0 ? nodeArena : which == 1 ? attrArena : recArena; }
    const Arena& arenaOf(int which) const { return which == 0 ? nodeArena : which == 1 ? attrArena : recArena; }
    uint64_t minFreeElems(int which) const;
    template <class F>
    void walkBlock(uint64_t mask, uint32_t childPos, uint32_t parentLevel, uint32_t delta, F& f) const;
    uint64_t compactStep(int which, uint64_t budget, uint64_t spent, uint64_t& dataBytes);
    uint64_t compactPass(uint64_t budgetBytes, uint64_t shrinkMinBytes);
    void maybeShrink(uint64_t minSavedBytes);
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

namespace {
// M14d: the bytes a committed chunk reserves in the GPU scene: each of its blocks (nodes with their LOD
// nodes, attributes, LOD records) at the size class the arena gave it (classSize(cls) elements, the size classes of the
// pool's allocator: four per octave), not the elements in use. The arrays' own spare capacity
// (spareCapacity: bit_ceil of the high water + headroom) and the transient old copy of a growing array are
// not per chunk; PLAN §6 "GPU memory budget" counts them as headroom.
uint64_t chunkGpuBytes(const Chunk& c) {
    if (!c.committed)
        return 0;
    const auto cap = [](const Block& b) { return b.used != 0 ? uint64_t(classSize(b.cls)) : uint64_t(0); };
    return cap(c.nodes) * (sizeof(Node) + sizeof(NodeLod)) + cap(c.attrs) * sizeof(VoxelAttr) +
           cap(c.records) * sizeof(LodRecord);
}

Acct acctOf(const Chunk& c) {
    Acct a;
    a.committed = c.committed;
    a.tier = static_cast<uint8_t>(c.tier);
    a.voxels = c.committed ? c.contentVoxels : 0;
    a.retained = c.retained && !c.full;
    if (a.retained)
        a.bytes = uint64_t(c.tree.nodes().size()) * sizeof(Node) +
                  uint64_t(c.tree.attrs().size()) * sizeof(VoxelAttr);
    a.req = c.reqPending;
    a.gpuBytes = chunkGpuBytes(c);
    if (c.committed) {
        const auto used = [](const Block& b, uint64_t bytes) { return uint64_t(b.used) * bytes; };
        const auto pow2 = [](const Block& b, uint64_t bytes) {
            return b.used != 0 ? uint64_t(std::bit_ceil(b.used)) * bytes : uint64_t(0);
        };
        constexpr uint64_t nb = sizeof(Node) + sizeof(NodeLod);
        a.usedBytes = used(c.nodes, nb) + used(c.attrs, sizeof(VoxelAttr)) + used(c.records, sizeof(LodRecord));
        a.pow2Bytes = pow2(c.nodes, nb) + pow2(c.attrs, sizeof(VoxelAttr)) + pow2(c.records, sizeof(LodRecord));
    }
    return a;
}
} // namespace

void World::Impl::addAcct(const Acct& a) {
    if (a.committed) {
        ++tierCount[a.tier];
        tierBytes[a.tier] += a.gpuBytes;
        usedBytes += a.usedBytes;
        pow2Bytes += a.pow2Bytes;
        contentVoxels += a.voxels;
    }
    if (a.retained) {
        ++retainedCount;
        retainedBytes += a.bytes;
    }
    if (a.req)
        ++reqPendingCount;
}

void World::Impl::removeAcct(const Acct& a) {
    if (a.committed) {
        --tierCount[a.tier];
        tierBytes[a.tier] -= a.gpuBytes;
        usedBytes -= a.usedBytes;
        pow2Bytes -= a.pow2Bytes;
        contentVoxels -= a.voxels;
    }
    if (a.retained) {
        --retainedCount;
        retainedBytes -= a.bytes;
    }
    if (a.req)
        --reqPendingCount;
}

void World::Impl::sync(Chunk& c) {
    removeAcct(c.acct);
    c.acct = acctOf(c);
    addAcct(c.acct);
}

bool World::Impl::isReady(const Chunk& c, const CommitOptions& opt) const {
    if (opt.settleSeconds <= 0.0)
        return true;
    if (opt.now - c.lastEdit >= opt.settleSeconds)
        return true;
    // "more than settleMaxExtraEdits edits since it became dirty" (the first edit counts).
    return c.editsSinceDirty > opt.settleMaxExtraEdits;
}

// M14d: a chunk's rebuilt content of n elements stays in its block when the block's class holds it. A block
// more than kKeepFactor (3/2) times as large as the content needs (a chunk that went from Full to a coarse
// tier) is cut down in place to the class of n and its tail returns to the pool as a free extent.
static constexpr uint32_t kKeepNum = 3, kKeepDen = 2;
static bool reuseBlock(Arena& A, Block& b, uint32_t n) {
    if (b.used == 0)
        return false;
    const uint8_t want = classOf(n);
    const uint32_t need = classSize(want), have = classSize(b.cls);
    if (have < need)
        return false;
    if (uint64_t(have) * kKeepDen > uint64_t(need) * kKeepNum)
        A.shrink(b, want);
    b.used = n;
    return true;
}

void World::Impl::placeLayout(Chunk& c, const Layout& L) {
    const uint32_t n = uint32_t(L.nodes.size());
    const uint32_t a = uint32_t(L.attrs.size());
    // An empty block (a truncated L4 chunk) holds no arena slot.
    if (n == 0) {
        nodeArena.give(c.nodes);
        c.nodes = Block{};
    } else if (reuseBlock(nodeArena, c.nodes, n)) {
        c.nodes.used = n;
    } else {
        nodeArena.give(c.nodes);
        uint8_t cls = 0;
        const uint32_t first = nodeArena.take(n, cls, chunkKey(c.coord));
        c.nodes = Block{first, n, cls};
        ensureNodes(nodeArena.hw);
    }
    if (a == 0) {
        attrArena.give(c.attrs);
        c.attrs = Block{};
    } else if (reuseBlock(attrArena, c.attrs, a)) {
        c.attrs.used = a;
    } else {
        attrArena.give(c.attrs);
        uint8_t cls = 0;
        const uint32_t first = attrArena.take(a, cls, chunkKey(c.coord));
        c.attrs = Block{first, a, cls};
        ensureAttrs(attrArena.hw);
    }
    for (uint32_t i = 0; i < n; ++i) {
        Node x = L.nodes[i];
        if (!isTruncated(x)) // a truncated node's childBase stays 0
            x.childBase += L.leaf[i] ? c.attrs.first : c.nodes.first;
        nodes[c.nodes.first + i] = x;
    }
    for (uint32_t j = 0; j < a; ++j)
        attrs[c.attrs.first + j] = L.attrs[j];
    addRange(rNodes, c.nodes.first, n);
    addRange(rAttrs, c.attrs.first, a);
    c.committed = true;
    c.rootMask = L.rootMask;
    c.rootTruncated = L.rootTruncated;
}

uint32_t World::Impl::placeRecords(Chunk& c, uint32_t n) {
    if (reuseBlock(recArena, c.records, n)) {
        c.records.used = n;
        return c.records.first;
    }
    recArena.give(c.records);
    uint8_t cls = 0;
    const uint32_t first = recArena.take(n, cls, chunkKey(c.coord));
    c.records = Block{first, n, cls};
    ensureRecords(recArena.hw);
    return first;
}

void World::Impl::makeBorder(const Chunk& c, Job& j) const {
    j.hasBorder = true;
    std::vector<VoxelAttr> scratch;
    for (int a = 0; a < 3; ++a)
        for (int side = 0; side < 2; ++side) {
            ivec3 nc = c.coord;
            nc[a] += side ? 1 : -1;
            if (nc[a] < 0 || nc[a] >= int32_t(chunksPerAxis))
                continue;
            const Chunk* nb = find(nc);
            // M13e: a coarse-generated chunk takes the border of an unedited sourced neighbour from
            // the source's generateCoarse, whatever that neighbour's tier is now, so the chunk does
            // not depend on (and is not made stale by) the neighbour's later tier changes. Edited
            // neighbours (not sourced) are read from their trees and reduced by majority.
            const bool coarseSourced = j.coarse != 0 && nb != nullptr && nb->sourced &&
                                       source->mayHaveContent(chunkOrigin(nc));
            if (nb != nullptr && (nb->full || nb->retained) && !coarseSourced) {
                if (!nb->nonEmpty())
                    continue;
                const int b = (a + 1) % 3;
                const int cc = (a + 2) % 3;
                j.ownFace.push_back(uint8_t(a * 2 + side));
                const size_t base = j.ownData.size();
                j.ownData.resize(base + kSnapSize, 0);
                for (int32_t u = 0; u < 64; ++u)
                    for (int32_t v = 0; v < 64; ++v) {
                        ivec3 cell{};
                        // The neighbour's layer touching our face: its far side (252 / 0).
                        cell[a] = side ? 0 : 252;
                        cell[b] = 4 * u;
                        cell[cc] = 4 * v;
                        scratch.clear();
                        j.ownData[base + size_t(u * 64 + v)] = nb->tree.readBrick(cell, &scratch);
                    }
            } else if (source) {
                // Not held here: the source gives the layer (generated on the worker).
                const ivec3 org = chunkOrigin(nc);
                if (source->mayHaveContent(org)) {
                    j.genFaces = uint8_t(j.genFaces | (1u << (a * 2 + side)));
                    j.genOrigin[size_t(a * 2 + side)] = org;
                }
            }
        }
}

ChunkTier World::Impl::targetOf(const Chunk& c) const {
    if (c.reqSet)
        return c.reqTier;
    return c.full ? ChunkTier::Full : c.tier;
}

// The chunk stops being Full: its tree is kept only when it is not the source's content (an
// edit, or no source), since the source could regenerate it.
// In a World with a source, an edited chunk keeps its tree even when the edits emptied it (the
// source's content must not come back); without a source the tree is kept when it has content.
void World::Impl::leaveFull(Chunk& c) {
    c.full = false;
    c.retained = !c.sourced && (source != nullptr || c.nonEmpty());
    if (!c.retained) {
        c.tree = VoxelTree(kChunkLevel);
        c.emissiveFull = false;
    }
    sync(c);
}

void World::Impl::submit(Chunk& c, uint64_t key) {
    Job j;
    j.seq = nextSeq++;
    j.key = key;
    j.target = targetOf(c);
    j.origin = chunkOrigin(c.coord);
    j.voxels = c.dirty;
    j.emissive = c.emissive;
    j.request = c.reqSet;
    j.source = source;
    j.materials = materials;
    if (j.target != ChunkTier::Absent) {
        // M13e: an unedited sourced Full chunk going coarse is regenerated coarse like any
        // sourced chunk (so a coarse chunk is the same whatever tier it came from).
        const uint32_t coarse = c.sourced && !c.dirty ? coarseFor(j.target) : 0;
        if ((c.full || c.retained) && coarse == 0)
            j.tree = c.tree;
        else if (source && source->mayHaveContent(j.origin)) {
            j.generate = true;
            j.generated = generated;
            j.coarse = coarse != 0 ? coarse : coarseFor(j.target);
        }
        makeBorder(c, j);
    }
    c.inFlight = true;
    c.dirty = false;
    c.lodDirty = false;
    c.reqPending = false;
    c.stamped = false;
    c.editsSinceDirty = 0;
    c.emissive = false;
    sync(c);
    pool->submit(std::move(j));
}

// Submits dirty chunks (ready, or all), LOD-only chunks, then tier requests (nearest first);
// at most maxChunks when !all. A chunk is one candidate, in its first class.
uint32_t World::Impl::submitReady(const CommitOptions& opt, bool all) {
    struct Cand {
        uint32_t cls; // 0 dirty, 1 LOD only, 2 request
        double since; // dirty: dirtySince; request: priority
        ivec3 coord;
        uint64_t key;
        uint64_t column; // (x, z) of the chunk: used to group an unbounded submission (all)
    };
    std::vector<uint64_t> keys;
    keys.insert(keys.end(), dirtyKeys.begin(), dirtyKeys.end());
    keys.insert(keys.end(), lodKeys.begin(), lodKeys.end());
    keys.insert(keys.end(), reqKeys.begin(), reqKeys.end());
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    std::vector<Cand> cand;
    for (uint64_t key : keys) {
        auto it = chunks.find(key);
        if (it == chunks.end())
            continue;
        Chunk& c = it->second;
        if (c.inFlight)
            continue;
        if (!c.dirty && !c.lodDirty && !c.reqPending)
            continue;
        const ChunkTier target = targetOf(c);
        if (target == ChunkTier::Absent && !c.committed) {
            // Nothing to build for a chunk that is not resident: its content (if any) is
            // retained as it stands.
            if (c.full)
                leaveFull(c);
            c.tier = ChunkTier::Absent; // an empty chunk's kept tier (integrate) ends here
            c.emptyCoarse = false;
            c.builtF = 0;
            c.dirty = false;
            c.lodDirty = false;
            c.reqPending = false;
            c.reqSet = false;
            sync(c);
            continue;
        }
        const uint64_t column =
            (uint64_t{static_cast<uint32_t>(c.coord.x)} << 32) | static_cast<uint32_t>(c.coord.z);
        if (c.dirty) {
            if (all || isReady(c, opt))
                cand.push_back({0, c.dirtySince, c.coord, key, column});
            else if (c.reqPending)
                cand.push_back({2, c.reqPrio, c.coord, key, column});
            continue;
        }
        if (c.reqPending) {
            if (target == c.tier && !c.lodDirty) { // the request is already met
                c.reqPending = false;
                c.reqSet = false;
                sync(c);
                continue;
            }
            cand.push_back({2, c.reqPrio, c.coord, key, column});
            continue;
        }
        if (c.lodDirty && c.committed)
            cand.push_back({1, 0.0, c.coord, key, column});
    }
    // All of them (wait): the jobs of one chunk column are submitted together, so a worker's
    // terrain heights of that column are built once (a source caches a few columns). Otherwise
    // nearest first.
    std::sort(cand.begin(), cand.end(), [all](const Cand& a, const Cand& b) {
        if (a.cls != b.cls)
            return a.cls < b.cls;
        if (all && a.column != b.column)
            return a.column < b.column;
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
    if (all && opt.waitBatch != 0)
        limit = std::min<size_t>(limit, opt.waitBatch);
    for (size_t i = 0; i < limit; ++i)
        submit(chunks.at(cand[i].key), cand[i].key);
    return uint32_t(limit);
}

void World::Impl::markNeighbours(ivec3 cc) {
    for (int a = 0; a < 3; ++a)
        for (int s = -1; s <= 1; s += 2) {
            ivec3 nb = cc;
            nb[a] += s;
            if (nb[a] < 0 || nb[a] >= int32_t(chunksPerAxis))
                continue;
            markLod(nb);
        }
}

void World::Impl::requestTier(ivec3 cc, ChunkTier tier, float priority) {
    auto it = chunks.find(chunkKey(cc));
    Chunk* c = nullptr;
    if (it != chunks.end()) {
        c = &it->second;
    } else {
        if (tier == ChunkTier::Absent)
            return;
        c = &getOrCreate(cc);
    }
    // An empty source chunk (built empty for another tier, unedited): its content is empty at
    // every tier, so the request is met at once.
    // (Not when the chunk is empty only in its coarse approximation, M13e: another tier may hold voxels.)
    if (source && !c->committed && !c->full && !c->retained && !c->inFlight && !c->emptyCoarse &&
        c->tier != ChunkTier::Absent) {
        c->reqSet = false;
        c->reqPending = false;
        c->tier = tier;
        sync(*c);
        return;
    }
    c->reqSet = true;
    c->reqTier = tier;
    c->reqPrio = double(priority);
    c->reqPending = true;
    sync(*c);
    reqKeys.push_back(chunkKey(cc));
}

// Places finished results in submission order: voxels blocks, LOD block, records.
void World::Impl::integrate(std::vector<JobResult>& results, Batch& b) {
    std::sort(results.begin(), results.end(),
              [](const JobResult& x, const JobResult& y) { return x.seq < y.seq; });
    for (JobResult& r : results) {
        Chunk& c = chunks.at(r.key);
        c.inFlight = false;
        b.erasable.push_back(r.key);
        const ChunkTier before = c.tier;
        const bool wasCommitted = c.committed;
        const bool wasFull = c.full;
        const bool hadEmissive = c.emissiveFull;
        // Content: a Full result makes the chunk Full (generated content is kept as its tree);
        // any other result ends the Full state.
        if (r.target == ChunkTier::Full) {
            if (r.tree) {
                c.tree = std::move(*r.tree);
                c.sourced = true;
            }
            c.full = true;
            c.retained = false;
        } else if (c.full) {
            leaveFull(c);
        }
        // The tree now holds the job's content plus the edits made since it was submitted.
        if ((c.full || c.retained) && r.target != ChunkTier::Absent)
            c.emissiveFull = r.fullEmissive || c.emissive;
        if (r.empty) {
            if (c.committed)
                b.flip = true;
            releaseChunk(c);
            // M12: empty content keeps the tier it was built for (no data, not committed), so
            // the policy sees its request met and does not ask again (a conservative source
            // bound asks for chunks that turn out empty).
            c.tier = r.target;
            c.emptyCoarse = r.coarse;
            c.builtF = r.coarseF;
        } else {
            c.emptyCoarse = false;
            c.builtF = r.coarseF;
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
            c.tier = r.target;
            c.contentVoxels = r.contentVoxels;
            b.integrated.push_back(&c);
        }
        if (!c.reqPending)
            c.reqSet = false; // the request is met (or cannot be) by this result
        // Without a source, a chunk appearing or disappearing changes its neighbours' borders
        // (with a source the border content is the same whether the chunk is resident or not).
        if (!source && wasCommitted != c.committed)
            markNeighbours(c.coord);
        if (r.request)
            ++b.streamResults;
        else if (r.voxels)
            ++b.voxelResults;
        else
            ++b.lodResults;
        if (r.voxels || before != c.tier)
            b.changed.push_back(chunkOrigin(c.coord));
        b.emissive = b.emissive || r.emissive;
        // M12: a chunk becoming Full or stopping being Full changes the light list when its
        // full content has an emissive voxel (coarse chunks are not lights).
        if (wasFull != c.full && (hadEmissive || c.emissiveFull))
            b.emissive = true;
        sync(c);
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
            out[child].reserved = c->rootTruncated ? kNodeTruncated : 0u;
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
        layoutFromFlat(oldNodes, oldAttrs, c.rootMask, c.nodes.first, c.rootTruncated, lays[i]);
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
        sync(c); // the blocks are new: their classes are those of the re-laid-out content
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
            n.reserved = c->rootTruncated ? kNodeTruncated : 0u;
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
    for (uint64_t key : lodKeys) {
        auto it = chunks.find(key);
        if (it == chunks.end() || !it->second.lodDirty)
            continue;
        Chunk& c = it->second;
        if (c.committed || c.inFlight)
            l.push_back(key);
        else
            c.lodDirty = false; // not resident: its LOD is built when it becomes resident
    }
    lodKeys.swap(l);
    std::vector<uint64_t> r;
    for (uint64_t key : reqKeys) {
        auto it = chunks.find(key);
        if (it != chunks.end() && it->second.reqPending)
            r.push_back(key);
    }
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    reqKeys.swap(r);
}

void World::Impl::eraseDead(const std::vector<uint64_t>& keys) {
    for (uint64_t key : keys) {
        auto it = chunks.find(key);
        if (it == chunks.end())
            continue;
        const Chunk& c = it->second;
        // A Full chunk of a World with a source stays (it may be empty now, and editable).
        const bool dead = !c.full || !source;
        // An empty chunk that met a tier request stays as the record of it (see integrate).
        const bool emptyTier = source && c.tier != ChunkTier::Absent;
        if (dead && !emptyTier && !c.committed && !c.inFlight && !c.dirty && !c.lodDirty && !c.reqSet &&
            !c.retained && !c.nonEmpty()) {
            removeAcct(c.acct);
            chunks.erase(it);
        }
    }
}

CommitResult World::Impl::runCommit(const CommitOptions& opt) {
    using Clock = std::chrono::steady_clock;
    CommitResult res;
    ++commitSerial;
    commitNow = opt.now;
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

    // 6. M14d: incremental compaction and shrinking (not after a full re-layout: that one is tight).
    if (!moved && opt.compactBytes != 0) {
        const auto compactStart = Clock::now();
        res.compactUploadBytes = compactPass(opt.compactBytes, opt.shrinkMinBytes);
        res.compactSeconds = std::chrono::duration<double>(Clock::now() - compactStart).count();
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
    // Nothing at or above an array's high water is live (a compaction moved or freed it since a range
    // was listed).
    const auto clip = [](std::vector<ElementRange>& v, uint32_t limit) {
        size_t out = 0;
        for (ElementRange r : v) {
            if (r.first >= limit)
                continue;
            r.count = std::min(r.count, limit - r.first);
            v[out++] = r;
        }
        v.resize(out);
    };
    clip(rNodes, nodeArena.hw);
    clip(rLod, nodeArena.hw);
    clip(rAttrs, attrArena.hw);
    clip(rRec, recArena.hw);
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
    res.chunksStreamed = b.streamResults;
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
    for (uint64_t key : reqKeys) {
        const Chunk& c = chunks.at(key);
        if (!c.dirty && !c.lodDirty)
            ++pending;
    }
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
    opt.compactBytes = 0; // everything is re-laid out below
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
    for (int w = 0; w < 3; ++w)
        noteResize(w);
}

// ---- Pool compaction (M14d) ----

// Compaction starts in an array while its free elements exceed kCompactFreePercent of its extent and a
// minimum (the larger of kCompactMinFreeBytes and kCompactMinFreeBlocks typical blocks); a step looks at the
// kCompactTries highest live blocks, a commit takes at most kCompactMaxSteps steps.
constexpr uint64_t kCompactFreePercent = 25;
constexpr uint64_t kCompactMinFreeBytes = uint64_t(1) << 20;
constexpr uint64_t kCompactMinFreeBlocks = 8;
constexpr uint32_t kCompactTries = 32;
constexpr uint32_t kCompactMaxSteps = 1024;
// A step may go past the commit's budget only when it is the first of the commit, and then by at most
// this factor of the budget (a block larger than the budget still moves, a few commits at a time at worst).
constexpr uint64_t kCompactFirstStepFactor = 2;
// Shrinking: an array whose high water is below kShrinkBelowPercent of its capacity is resized (to what
// compact() would give it) if that saves kShrinkMinSavedPercent of the capacity and CommitOptions::
// shrinkMinBytes; after any resize (grow or shrink) of the array the next shrink waits kResizeCooldownCommits
// commits and, when commits carry a time (CommitOptions::now > 0), kResizeCooldownSeconds.
constexpr uint64_t kShrinkBelowPercent = 25;
constexpr uint64_t kShrinkMinSavedPercent = 25;
constexpr int64_t kResizeCooldownCommits = 400;
constexpr double kResizeCooldownSeconds = 10.0;

uint64_t World::Impl::minFreeElems(int which) const {
    const Arena& A = arenaOf(which);
    const uint64_t liveElems = A.extent() - A.freeElems;
    const uint64_t typical = A.live.empty() ? 0 : liveElems / A.live.size();
    return std::max<uint64_t>(kCompactMinFreeBytes / kElemBytes[which], kCompactMinFreeBlocks * typical);
}

// Visits the nodes below a chunk root in a block: f(index, level, node) for every child run entry, descending
// into the children of every node that is not truncated. `parentLevel` is the level of the node whose
// children start at `childPos` (kChunkLevel for the chunk root); the child runs of the nodes below are at
// their childBase + delta (a block that was moved by delta holds childBase values of its old position).
template <class F>
void World::Impl::walkBlock(uint64_t mask, uint32_t childPos, uint32_t parentLevel, uint32_t delta, F& f) const {
    if (parentLevel <= 1)
        return; // the children of a level-1 node are attributes
    const uint32_t n = uint32_t(std::popcount(mask));
    for (uint32_t k = 0; k < n; ++k) {
        const uint32_t idx = childPos + k;
        const Node x = nodes[idx];
        f(idx, parentLevel - 1, x);
        if (!isTruncated(x))
            walkBlock(x.mask(), x.childBase + delta, parentLevel - 1, delta, f);
    }
}

// One compaction step of an array. Of the kCompactTries highest live blocks, the first (highest) that can move,
// with exactly its used elements rounded to a class, goes into the lowest free extent below it that holds
// it; the rest of the extent stays free. If none of them has such an extent (the holes below are all
// smaller than the blocks above them), the first with a free extent directly below it slides down to the
// start of that extent (the copy overlaps the old block), which moves the hole above it. The old extent is
// freed (merged with its free neighbours; hw falls if it was at the top). Returns the bytes the step adds to the
// commit's in-place uploads (0: nothing moved) and in `dataBytes` the bytes of the block moved. `spent` is
// what the commit's earlier steps added: a step is taken only if it fits in `budget`, except the first of a
// commit, which may take kCompactFirstStepFactor times the budget.
uint64_t World::Impl::compactStep(int which, uint64_t budget, uint64_t spent, uint64_t& dataBytes) {
    Arena& A = arenaOf(which);
    if (A.freeElems * 100 <= uint64_t(A.extent()) * kCompactFreePercent || A.freeElems <= minFreeElems(which))
        return 0;
    uint64_t keys[kCompactTries];
    uint32_t count = 0;
    for (auto it = A.live.rbegin(); it != A.live.rend() && count < kCompactTries; ++it)
        keys[count++] = it->second;
    const uint64_t room = spent == 0 ? kCompactFirstStepFactor * budget : budget - std::min(budget, spent);
    std::vector<uint32_t> level1; // the chunk's level-1 nodes (attribute moves)
    for (int phase = 0; phase < 2; ++phase) { // 0: into a free extent that holds it; 1: slide down
        for (uint32_t i = 0; i < count; ++i) {
            Chunk& c = chunks.at(keys[i]);
            Block& b = which == 0 ? c.nodes : which == 1 ? c.attrs : c.records;
            const uint32_t oldFirst = b.first;
            const uint32_t used = b.used;
            const uint32_t oldSize = classSize(b.cls);
            const uint8_t newCls = classOf(used);
            const uint32_t newSize = classSize(newCls);
            uint32_t dest = 0, holeLen = 0;
            if (phase == 0 ? !A.lowestFit(newSize, oldFirst, dest) : !A.holeBelow(oldFirst, dest, holeLen))
                continue;
            // What the step uploads: the moved elements, and the entries it rebases.
            const uint64_t data = uint64_t(used) * kElemBytes[which];
            if (data > room)
                continue;
            uint64_t cost = data;
            level1.clear();
            if (which == 0) {
                cost += sizeof(Node); // the chunk root's top node
            } else if (which == 1) {
                const auto collect = [&](uint32_t idx, uint32_t level, const Node& x) {
                    if (level == 1 && !isTruncated(x))
                        level1.push_back(idx);
                };
                walkBlock(c.rootMask, c.nodes.first, kChunkLevel, 0, collect);
                cost += level1.size() * sizeof(Node);
            } else {
                cost += (uint64_t(c.nodes.used) + 1) * sizeof(NodeLod); // every NodeLod of the block, and the top one
            }
            if (cost > room)
                continue;

            const uint32_t delta = dest - oldFirst; // wraps: added to childBase and recordBase values
            if (which == 0) {
                std::copy_n(nodes.begin() + oldFirst, used, nodes.begin() + dest);
                std::copy_n(lodNodes.begin() + oldFirst, used, lodNodes.begin() + dest);
                const auto fix = [&](uint32_t idx, uint32_t level, const Node& x) {
                    if (level >= 2 && !isTruncated(x))
                        nodes[idx].childBase += delta;
                };
                walkBlock(c.rootMask, dest, kChunkLevel, delta, fix);
                nodes[c.topIdx].childBase = dest;
                addRange(rNodes, c.topIdx, 1);
                addRange(rNodes, dest, used);
                addRange(rLod, dest, used);
            } else if (which == 1) {
                std::copy_n(attrs.begin() + oldFirst, used, attrs.begin() + dest);
                for (uint32_t idx : level1) {
                    nodes[idx].childBase += delta;
                    addRange(rNodes, idx, 1);
                }
                addRange(rAttrs, dest, used);
            } else {
                std::copy_n(records.begin() + oldFirst, used, records.begin() + dest);
                for (uint32_t k = 0; k < c.nodes.used; ++k)
                    lodNodes[c.nodes.first + k].recordBase += delta;
                lodNodes[c.topIdx].recordBase += delta;
                c.rootLod.recordBase += delta;
                addRange(rRec, dest, used);
                addRange(rLod, c.nodes.first, c.nodes.used);
                addRange(rLod, c.topIdx, 1);
            }
            A.live.erase(oldFirst);
            A.live[dest] = keys[i];
            b.first = dest;
            b.cls = newCls;
            if (phase == 0) {
                A.carve(dest, newSize);
                A.release(oldFirst, oldSize);
            } else {
                A.eraseFree(dest, holeLen); // the block takes the start of the hole and of the old block's space
                A.release(dest + newSize, oldFirst + oldSize - (dest + newSize));
            }
            sync(c); // the class (its bytes) may have changed
            dataBytes = data;
            return cost;
        }
    }
    return 0;
}

// Compaction steps, the three arrays in turn, while the commit's budget lasts; then the shrink check.
// Returns the bytes the steps added to the in-place uploads.
uint64_t World::Impl::compactPass(uint64_t budgetBytes, uint64_t shrinkMinBytes) {
    uint64_t spent = 0;
    uint32_t steps = 0;
    for (bool progress = true; progress && spent < budgetBytes && steps < kCompactMaxSteps;) {
        progress = false;
        for (int w = 0; w < 3 && spent < budgetBytes && steps < kCompactMaxSteps; ++w) {
            uint64_t data = 0;
            const uint64_t cost = compactStep(w, budgetBytes, spent, data);
            if (cost == 0)
                continue;
            spent += cost;
            ++steps;
            compactMoved[w] += data;
            compactMovedBytes += data;
            progress = true;
        }
    }
    maybeShrink(shrinkMinBytes);
    return spent;
}

// Shrinks an array whose high water is below kShrinkBelowPercent of its capacity to compact()'s capacity
// rule (spareCapacity, with the mean block of the array's live blocks as the typical one), if that saves
// kShrinkMinSavedPercent of the capacity and `minSavedBytes`, and the array was not resized in the cooldown.
// All tests are O(1). The renderer sees the *Grown flag ("resized") and uploads the array whole into a
// new buffer.
void World::Impl::maybeShrink(uint64_t minSavedBytes) {
    for (int w = 0; w < 3; ++w) {
        const uint64_t cap = w == 0 ? nodes.size() : w == 1 ? attrs.size() : records.size();
        const Arena& A = arenaOf(w);
        if (uint64_t(A.hw) * 100 >= cap * kShrinkBelowPercent)
            continue;
        if (commitSerial - lastResize[w] < kResizeCooldownCommits ||
            (commitNow > 0.0 && commitNow - lastResizeTime[w] < kResizeCooldownSeconds))
            continue;
        const uint64_t typical = A.live.empty() ? 0 : (A.extent() - A.freeElems) / A.live.size();
        const uint64_t newCap = spareCapacity(A.hw, typical);
        if (newCap >= cap || (cap - newCap) * 100 < cap * kShrinkMinSavedPercent ||
            (cap - newCap) * kElemBytes[w] < minSavedBytes)
            continue;
        if (w == 0) {
            nodes.resize(newCap);
            lodNodes.resize(newCap);
            nodes.shrink_to_fit();
            lodNodes.shrink_to_fit();
            grownNodes = true;
        } else if (w == 1) {
            attrs.resize(newCap);
            attrs.shrink_to_fit();
            grownAttrs = true;
        } else {
            records.resize(newCap);
            records.shrink_to_fit();
            grownRecords = true;
        }
        noteResize(w);
    }
}

// ---- Edits ----

Chunk* World::Impl::editable(ivec3 cc, bool create) {
    auto it = chunks.find(chunkKey(cc));
    Chunk* c = it == chunks.end() ? nullptr : &it->second;
    if (c != nullptr && c->full)
        return c;
    // A World without a source has no content outside its chunks: an edit makes the chunk
    // Full (unless it holds coarse content, which is kept as it is).
    if (!source) {
        if (c == nullptr ? create : (!c->retained && !c->committed)) {
            Chunk& n = getOrCreate(cc);
            n.full = true;
            n.retained = false;
            sync(n);
            return &n;
        }
        if (c != nullptr)
            ++editsDropped;
        return nullptr;
    }
    // A World with a source: an edit into a chunk the source has no content for creates it as
    // an empty Full chunk when nothing of it is resident or pending (building above terrain).
    const bool vacant = c == nullptr || (!c->committed && !c->inFlight && !c->reqSet && !c->retained);
    if (create && vacant && !source->mayHaveContent(chunkOrigin(cc))) {
        Chunk& n = getOrCreate(cc);
        n.full = true;
        n.retained = false;
        sync(n);
        return &n;
    }
    ++editsDropped;
    return nullptr;
}

bool World::Impl::setVoxel(ivec3 p, VoxelAttr attr) {
    if (!contains(p))
        return false;
    const ivec3 cc = chunkOf(p);
    Chunk* c = editable(cc, true);
    if (c == nullptr)
        return false;
    const ivec3 local = p - chunkOrigin(cc);
    const std::optional<VoxelAttr> old = c->tree.get(local);
    if (!c->tree.set(local, attr))
        return false;
    markEdit(cc, local, local + ivec3{1, 1, 1}, isEmissive(attr) || (old && isEmissive(*old)));
    return true;
}

bool World::Impl::eraseVoxel(ivec3 p) {
    if (!contains(p))
        return false;
    const ivec3 cc = chunkOf(p);
    Chunk* c = editable(cc, false);
    if (c == nullptr)
        return false;
    const ivec3 local = p - chunkOrigin(cc);
    const std::optional<VoxelAttr> old = c->tree.get(local);
    if (!c->tree.erase(local))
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
        Chunk* c = editable(cc, true);
        if (c == nullptr)
            return;
        const bool emis = isEmissive(attr) || regionHasEmissive(*c, l, h);
        c->tree.fillBox(l, h, attr);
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
        Chunk* c = editable(cc, false);
        if (c == nullptr)
            return;
        const bool emis = regionHasEmissive(*c, l, h);
        c->tree.eraseBox(l, h);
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
        Chunk* c = nullptr; // the editable chunk, looked up at its first brick that changes
        bool decided = false;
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
                    if (!decided) {
                        c = editable(cc, !erase);
                        decided = true;
                    }
                    if (c == nullptr)
                        continue; // dropped (counted)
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
        Chunk* c = editable(cc, true);
        if (c == nullptr)
            return;
        bool emis = regionHasEmissive(*c, l, h);
        auto wrapper = [&](ivec3 brick, uint64_t& mask, VoxelAttr* attrsOut) {
            sampler(brick + o, mask, attrsOut);
            if (anyEmissive)
                for (uint32_t k = 0; k < uint32_t(std::popcount(mask)); ++k)
                    emis = emis || isEmissive(attrsOut[k]);
        };
        c->tree.buildRegion(l, h, wrapper);
        markEdit(cc, l, h, emis);
    });
}

void World::Impl::writeBrick(ivec3 origin, uint64_t mask, const VoxelAttr* src) {
    if (!contains(origin))
        return;
    const ivec3 cc = chunkOf(origin);
    const ivec3 local = origin - chunkOrigin(cc);
    Chunk* c = editable(cc, mask != 0);
    if (c == nullptr)
        return;
    bool emis = regionHasEmissive(*c, local, local + ivec3{4, 4, 4});
    if (anyEmissive && src != nullptr)
        for (uint32_t k = 0; k < uint32_t(std::popcount(mask)); ++k)
            emis = emis || isEmissive(src[k]);
    c->tree.writeBrick(local, mask, src);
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
    if (isTruncated(n)) { // M12: children not stored (their LOD is checked by the caller)
        if (level == 1) {
            TV_LOG_ERROR("World::validate: truncated level-1 node %u", idx);
            return false;
        }
        return true;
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

bool World::Impl::streamingState() const {
    if (source)
        return true;
    for (const auto& kv : chunks)
        if (!kv.second.full || (kv.second.committed && kv.second.tier != ChunkTier::Full))
            return true;
    return false;
}

JobResult World::Impl::expectedResult(const Chunk& c) const {
    Job j;
    j.target = c.tier;
    j.origin = chunkOrigin(c.coord);
    j.source = source;
    j.materials = materials;
    if (c.full || c.retained)
        j.tree = c.tree;
    else if (source && source->mayHaveContent(j.origin)) {
        j.generate = true;
        j.coarse = c.builtF; // as built (coarseGen may have been toggled since)
    }
    makeBorder(c, j);
    return runJob(j);
}

bool World::Impl::validate() const {
    if (!dirtyKeys.empty() || !lodKeys.empty() || pool->inFlight() != 0) {
        TV_LOG_ERROR("World::validate: edits or LOD changes are not committed");
        return false;
    }
    for (uint64_t key : reqKeys) {
        const auto it = chunks.find(key);
        if (it != chunks.end() && it->second.reqPending) {
            TV_LOG_ERROR("World::validate: tier requests are not committed");
            return false;
        }
    }
    // The O(1) stream counters equal a recount over the chunks.
    {
        uint32_t tc[5] = {}, rc = 0, rq = 0;
        uint64_t cv = 0, rb = 0;
        for (const auto& kv : chunks) {
            const Chunk& c = kv.second;
            const Acct a = acctOf(c);
            if (a.committed != c.acct.committed || a.tier != c.acct.tier || a.voxels != c.acct.voxels ||
                a.retained != c.acct.retained || a.bytes != c.acct.bytes || a.req != c.acct.req ||
                a.gpuBytes != c.acct.gpuBytes || a.usedBytes != c.acct.usedBytes || a.pow2Bytes != c.acct.pow2Bytes) {
                TV_LOG_ERROR("World::validate: stream counters of a chunk are stale");
                return false;
            }
            if (a.committed) {
                ++tc[a.tier];
                cv += a.voxels;
            }
            if (a.retained) {
                ++rc;
                rb += a.bytes;
            }
            if (a.req)
                ++rq;
        }
        bool same = rc == retainedCount && rb == retainedBytes && rq == reqPendingCount && cv == contentVoxels;
        for (int i = 0; i < 5; ++i)
            same = same && tc[i] == tierCount[i];
        if (!same) {
            TV_LOG_ERROR("World::validate: stream counters differ from a recount");
            return false;
        }
    }
    // A World with streamed content (a source, or non-Full chunks) is checked chunk by chunk
    // against what a worker builds from each chunk's content and border (streamed); the
    // other Worlds are checked against buildLod of the whole view, as before.
    const bool streamed = streamingState();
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
            nodes[i].reserved != expTop[i].reserved) {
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
    // Streamed Worlds: the block and LOD a worker builds from the chunk's content and border (a
    // coarse chunk's truncated), compared entry for entry.
    auto sameLodEntry = [](const NodeLod& a, const NodeLod& e, uint32_t base) {
        return a.collapsed() == e.collapsed() && a.exposed() == e.exposed() && a.groups == e.groups &&
               a.recordBase == e.recordBase + base;
    };
    auto sameRec = [](const LodRecord& a, const LodRecord& b) {
        return a.albedo == b.albedo && a.emission == b.emission && a.normalMaterial == b.normalMaterial;
    };
    auto sameSums = [](const LodSums& a, const LodSums& b) {
        return a.weight == b.weight && a.count == b.count && a.material == b.material &&
               a.albedoW[0] == b.albedoW[0] && a.albedoW[1] == b.albedoW[1] && a.albedoW[2] == b.albedoW[2] &&
               a.emissionW[0] == b.emissionW[0] && a.emissionW[1] == b.emissionW[1] &&
               a.emissionW[2] == b.emissionW[2] && a.normalW[0] == b.normalW[0] &&
               a.normalW[1] == b.normalW[1] && a.normalW[2] == b.normalW[2] && a.albedo[0] == b.albedo[0] &&
               a.albedo[1] == b.albedo[1] && a.albedo[2] == b.albedo[2] && a.emission[0] == b.emission[0] &&
               a.emission[1] == b.emission[1] && a.emission[2] == b.emission[2] && a.normal[0] == b.normal[0] &&
               a.normal[1] == b.normal[1] && a.normal[2] == b.normal[2];
    };
    for (const Chunk* c : committed) {
        Layout L;
        JobResult built;
        if (streamed) {
            if (c->full != (c->tier == ChunkTier::Full)) {
                TV_LOG_ERROR("World::validate: chunk tier and Full state disagree");
                return false;
            }
            built = expectedResult(*c);
            if (built.empty) {
                TV_LOG_ERROR("World::validate: committed chunk has no content");
                return false;
            }
            L = std::move(built.layout);
            if (c->rootTruncated != L.rootTruncated) {
                TV_LOG_ERROR("World::validate: chunk root truncation differs from its tier");
                return false;
            }
        } else {
            layoutFromTree(c->tree, L);
        }
        if (c->nodes.used != L.nodes.size() || c->attrs.used != L.attrs.size()) {
            TV_LOG_ERROR("World::validate: chunk block sizes differ from its tree");
            return false;
        }
        if ((c->nodes.used != 0 && !claim(marks, c->nodes.first, classSize(c->nodes.cls))) ||
            (c->attrs.used != 0 && !claim(amarks, c->attrs.first, classSize(c->attrs.cls)))) {
            TV_LOG_ERROR("World::validate: chunk block overlaps another block");
            return false;
        }
        for (uint32_t i = 0; i < L.nodes.size(); ++i) {
            Node x = L.nodes[i];
            if (!isTruncated(x))
                x.childBase += L.leaf[i] ? c->attrs.first : c->nodes.first;
            if (nodes[c->nodes.first + i].mask() != x.mask() ||
                nodes[c->nodes.first + i].childBase != x.childBase ||
                nodes[c->nodes.first + i].reserved != x.reserved) {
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
        if (streamed) {
            for (uint32_t i = 0; i < built.lodBlock.size(); ++i)
                if (!sameLodEntry(lodNodes[c->nodes.first + i], built.lodBlock[i], c->records.first)) {
                    TV_LOG_ERROR("World::validate: LOD of chunk node %u differs from its build", i);
                    return false;
                }
            if (c->records.used != built.records.size()) {
                TV_LOG_ERROR("World::validate: chunk LOD records differ from its build");
                return false;
            }
            for (uint32_t k = 0; k < built.records.size(); ++k)
                if (!sameRec(records[c->records.first + k], built.records[k])) {
                    TV_LOG_ERROR("World::validate: chunk (%d, %d, %d) tier %d LOD record %u differs from its build",
                                 c->coord.x, c->coord.y, c->coord.z, int(c->tier), k);
                    return false;
                }
            if (!sameLodEntry(lodNodes[c->topIdx], built.rootLod, c->records.first) ||
                !sameSums(topSums[c->topIdx], built.rootSums)) {
                TV_LOG_ERROR("World::validate: chunk root LOD differs from its build");
                return false;
            }
        }
    }
    // The arenas (M14d), per array: the live index holds exactly the chunks' blocks; the live blocks (class
    // sizes) and the free extents tile [base, hw) without gaps or overlaps (so their sizes add up to
    // hw - base); no two free extents are adjacent and none ends at hw (coalesced); the indexes of the free
    // extents agree; hw is within the capacity.
    {
        const auto checkArena = [&](const Arena& A, const char* name, int which, size_t capacity) {
            if (A.hw < A.base || A.hw > capacity) {
                TV_LOG_ERROR("World::validate: %s arena: hw %u outside [%u, capacity %zu]", name, A.hw, A.base, capacity);
                return false;
            }
            size_t liveBlocks = 0;
            uint64_t liveElems = 0;
            for (const Chunk* c : committed) {
                const Block& b = which == 0 ? c->nodes : which == 1 ? c->attrs : c->records;
                if (b.used == 0)
                    continue;
                ++liveBlocks;
                liveElems += classSize(b.cls);
                const auto it = A.live.find(b.first);
                if (it == A.live.end() || it->second != chunkKey(c->coord) || b.first < A.base ||
                    uint64_t(b.first) + classSize(b.cls) > A.hw || b.used > classSize(b.cls)) {
                    TV_LOG_ERROR("World::validate: %s live index disagrees with a chunk's block", name);
                    return false;
                }
            }
            if (liveBlocks != A.live.size()) {
                TV_LOG_ERROR("World::validate: %s live index has %zu blocks, chunks hold %zu", name, A.live.size(),
                             liveBlocks);
                return false;
            }
            uint64_t freeElems = 0;
            if (A.freeByPos.size() != A.freeBySize.size()) {
                TV_LOG_ERROR("World::validate: %s free indexes differ in size", name);
                return false;
            }
            for (const auto& [first, len] : A.freeByPos) {
                freeElems += len;
                if (len == 0 || A.freeBySize.count({len, first}) == 0) {
                    TV_LOG_ERROR("World::validate: %s free extent %u+%u is not in the size index", name, first, len);
                    return false;
                }
            }
            if (freeElems != A.freeElems || liveElems + freeElems != uint64_t(A.hw) - A.base) {
                TV_LOG_ERROR("World::validate: %s arena: live %llu + free %llu (counter %llu) != extent %llu", name,
                             static_cast<unsigned long long>(liveElems), static_cast<unsigned long long>(freeElems),
                             static_cast<unsigned long long>(A.freeElems),
                             static_cast<unsigned long long>(A.hw - A.base));
                return false;
            }
            // Sweep: live blocks and free extents in address order tile [base, hw).
            uint32_t pos = A.base;
            bool prevFree = false;
            auto li = A.live.begin();
            auto fi = A.freeByPos.begin();
            while (pos < A.hw) {
                const bool isFree = fi != A.freeByPos.end() && fi->first == pos;
                if (isFree) {
                    if (prevFree) {
                        TV_LOG_ERROR("World::validate: %s arena: free extents at %u are adjacent", name, pos);
                        return false;
                    }
                    pos += fi->second;
                    ++fi;
                } else if (li != A.live.end() && li->first == pos) {
                    const Chunk& c = chunks.at(li->second);
                    const Block& b = which == 0 ? c.nodes : which == 1 ? c.attrs : c.records;
                    pos += classSize(b.cls);
                    ++li;
                } else {
                    TV_LOG_ERROR("World::validate: %s arena: gap or overlap at %u", name, pos);
                    return false;
                }
                prevFree = isFree;
            }
            if (pos != A.hw || prevFree || li != A.live.end() || fi != A.freeByPos.end()) {
                TV_LOG_ERROR("World::validate: %s arena: the blocks do not end at hw %u (or a free extent ends there)",
                             name, A.hw);
                return false;
            }
            return true;
        };
        if (lodNodes.size() != nodes.size()) {
            TV_LOG_ERROR("World::validate: lodNodes has %zu entries, nodes %zu", lodNodes.size(), nodes.size());
            return false;
        }
        if (!checkArena(nodeArena, "node", 0, nodes.size()) || !checkArena(attrArena, "attribute", 1, attrs.size()) ||
            !checkArena(recArena, "record", 2, records.size()))
            return false;
    }
    // Format, and LOD equal to buildLod's, node by node (records by content).
    const TreeView v = flatView();
    std::vector<uint8_t> live(v.nodes.size(), 0);
    if (!checkNode(v, 0, rootLevel, live))
        return false;
    if (streamed) {
        // The top region: each top node's LOD and sums are what LodBuilder::node gives from its
        // children (chunk roots' sums are checked against their builds above).
        const LodBuilder builder{std::span<const LodMaterial>(*materials)};
        std::vector<NodeLod> cur(lodNodes.begin(), lodNodes.begin() + nodeArena.hw);
        auto topCheck = [&](auto& self, uint32_t n, uint32_t level, LodSums& out) -> bool {
            const Node node = v.nodes[n];
            const uint64_t mask = node.mask();
            std::vector<LodSums> cs;
            uint32_t k = 0;
            for (uint32_t i = 0; i < 64; ++i) {
                if (((mask >> i) & 1u) == 0)
                    continue;
                const uint32_t child = node.childBase + k++;
                if (level - 1 > kChunkLevel) {
                    LodSums s{};
                    if (!self(self, child, level - 1, s))
                        return false;
                    cs.push_back(s);
                } else {
                    cs.push_back(topSums[child]);
                }
            }
            std::vector<LodRecord> tmp;
            out = builder.node(v, n, level, cs, cur, tmp);
            const uint32_t slot = n * kTopSlot;
            if (tmp.size() > kTopSlot) {
                TV_LOG_ERROR("World::validate: top node %u with %zu records", n, tmp.size());
                return false;
            }
            if (!sameLodEntry(lodNodes[n], cur[n], slot)) {
                TV_LOG_ERROR("World::validate: top node %u LOD differs from its children", n);
                return false;
            }
            for (uint32_t r = 0; r < tmp.size(); ++r)
                if (!sameRec(records[slot + r], tmp[r])) {
                    TV_LOG_ERROR("World::validate: top node %u record differs", n);
                    return false;
                }
            if (!sameSums(topSums[n], out)) {
                TV_LOG_ERROR("World::validate: top node %u sums differ from its children", n);
                return false;
            }
            return true;
        };
        LodSums rootSums{};
        return topCheck(topCheck, 0, rootLevel, rootSums);
    }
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
    if (c == nullptr || !c->full) // a coarse or absent chunk reads as empty (M12)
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
    if (c == nullptr || !c->full)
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
    return !m_impl->dirtyKeys.empty() || !m_impl->lodKeys.empty() || !m_impl->reqKeys.empty() ||
           m_impl->pool->inFlight() != 0;
}

void World::setSource(std::shared_ptr<const ChunkSource> source) { m_impl->source = std::move(source); }

void World::setCoarseGeneration(bool on) { m_impl->coarseGen = on; }

void World::requestTier(ivec3 chunkMin, ChunkTier tier, float priority) {
    TV_ASSERT((chunkMin.x & (kChunkSize - 1)) == 0 && (chunkMin.y & (kChunkSize - 1)) == 0 &&
                  (chunkMin.z & (kChunkSize - 1)) == 0,
              "World::requestTier: chunkMin is not a chunk origin");
    if (!m_impl->contains(chunkMin))
        return;
    m_impl->requestTier(chunkOf(chunkMin), tier, priority);
}

ChunkTier World::chunkTier(ivec3 chunkMin) const {
    if (!m_impl->contains(chunkMin))
        return ChunkTier::Absent;
    const Chunk* c = m_impl->find(chunkOf(chunkMin));
    return c != nullptr ? c->tier : ChunkTier::Absent;
}

ChunkTier World::requestedTier(ivec3 chunkMin) const {
    if (!m_impl->contains(chunkMin))
        return ChunkTier::Absent;
    const Chunk* c = m_impl->find(chunkOf(chunkMin));
    if (c == nullptr)
        return ChunkTier::Absent;
    return c->reqSet ? c->reqTier : c->tier;
}

bool World::hasTruncation() const {
    const auto& t = m_impl->tierCount;
    return t[static_cast<uint8_t>(ChunkTier::L2)] + t[static_cast<uint8_t>(ChunkTier::L3)] +
               t[static_cast<uint8_t>(ChunkTier::L4)] !=
           0;
}

World::StreamStats World::streamStats() const {
    const World::Impl& m = *m_impl;
    StreamStats s;
    for (int i = 0; i < 5; ++i)
        s.chunks[i] = m.tierCount[i];
    s.requestsPending = m.reqPendingCount;
    s.retained = m.retainedCount;
    s.retainedBytes = m.retainedBytes;
    s.editsDropped = m.editsDropped;
    s.generated = m.generated->load(std::memory_order_relaxed);
    s.contentVoxels = m.contentVoxels;
    for (int i = 0; i < 5; ++i) {
        s.tierBytes[i] = m.tierBytes[i];
        s.gpuBytes += m.tierBytes[i];
    }
    s.budget = m.budgetReport;
    s.compactMovedBytes = m.compactMovedBytes;
    s.usedBytes = m.usedBytes;
    s.pow2Bytes = m.pow2Bytes;
    for (int w = 0; w < 3; ++w) {
        const Arena& A = m.arenaOf(w);
        const uint64_t eb = World::Impl::kElemBytes[w];
        s.arenas[w].extentBytes = uint64_t(A.extent()) * eb;
        s.arenas[w].freeBytes = A.freeElems * eb;
        s.arenas[w].thresholdBytes = m.minFreeElems(w) * eb;
        s.arenas[w].movedBytes = m.compactMoved[w];
        s.arenas[w].capacityBytes = uint64_t(w == 0 ? m.nodes.size() : w == 1 ? m.attrs.size() : m.records.size()) * eb;
        s.freeBytes += s.arenas[w].freeBytes;
    }
    s.reservedBytes = uint64_t(m.nodeArena.hw) * (sizeof(Node) + sizeof(NodeLod)) +
                      uint64_t(m.attrArena.hw) * sizeof(VoxelAttr) + uint64_t(m.recArena.hw) * sizeof(LodRecord);
    s.capacityBytes = uint64_t(m.nodes.size()) * (sizeof(Node) + sizeof(NodeLod)) +
                      uint64_t(m.attrs.size()) * sizeof(VoxelAttr) + uint64_t(m.records.size()) * sizeof(LodRecord);
    return s;
}

void World::setBudgetReport(const StreamBudgetReport& report) { m_impl->budgetReport = report; }

uint64_t World::chunkGpuBytes(ivec3 chunkMin) const {
    if (!m_impl->contains(chunkMin))
        return 0;
    const Chunk* c = m_impl->find(chunkOf(chunkMin));
    return c != nullptr ? tv::voxel::chunkGpuBytes(*c) : 0;
}

CommitResult World::commit(const CommitOptions& options) { return m_impl->runCommit(options); }

void World::compact() { m_impl->compactNow(); }

uint32_t poolBlockSize(uint32_t n) { return n == 0 ? 0 : classSize(classOf(n)); }

TreeView World::view() const { return m_impl->flatView(); }

std::span<const Node> World::nodes() const { return {m_impl->nodes.data(), m_impl->nodeArena.hw}; }
std::span<const VoxelAttr> World::attrs() const { return {m_impl->attrs.data(), m_impl->attrArena.hw}; }
std::span<const NodeLod> World::lodNodes() const { return {m_impl->lodNodes.data(), m_impl->nodeArena.hw}; }
std::span<const LodRecord> World::lodRecords() const { return {m_impl->records.data(), m_impl->recArena.hw}; }
uint32_t World::nodeCapacity() const { return uint32_t(m_impl->nodes.size()); }
uint32_t World::attrCapacity() const { return uint32_t(m_impl->attrs.size()); }
uint32_t World::lodRecordCapacity() const { return uint32_t(m_impl->records.size()); }

uint32_t World::chunkCount() const {
    const auto& t = m_impl->tierCount;
    return t[1] + t[2] + t[3] + t[4];
}

uint64_t World::voxelCount() const {
    uint64_t n = 0;
    for (const auto& kv : m_impl->chunks)
        if (kv.second.full) // retained trees of coarse chunks are not the world's content
            n += kv.second.tree.stats().voxelCount;
    return n;
}

bool World::validate() const { return m_impl->validate(); }

} // namespace tv::voxel
