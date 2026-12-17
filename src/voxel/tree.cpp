#include "voxel/tree.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "core/log.hpp"

namespace tv::voxel {
namespace {

constexpr uint32_t kNone = 0xFFFFFFFFu;

// Node indices visited from the root to a level-1 node. node[d] is the node at depth d
// (depth 0 = root, level = rootLevel - d); bit[d] is the child slot taken at depth d.
struct TreePath {
    uint32_t node[kMaxRootLevel];
    uint32_t bit[kMaxRootLevel];
};

inline uint32_t popcount64(uint64_t m) {
    return static_cast<uint32_t>(std::popcount(m));
}
inline uint64_t bitOf(uint32_t i) {
    return uint64_t{1} << i;
}
inline bool hasBit(uint64_t m, uint32_t i) {
    return ((m >> i) & 1u) != 0;
}
inline uint32_t lowestBit(uint64_t m) {
    return static_cast<uint32_t>(std::countr_zero(m));
}

// Slot of point p among the children of the node at `level` that contains it.
inline uint32_t childAt(ivec3 p, uint32_t level) {
    const int shift = static_cast<int>(2 * (level - 1));
    return childIndex(ivec3((p.x >> shift) & 3, (p.y >> shift) & 3, (p.z >> shift) & 3));
}

ivec3 floor4(ivec3 v) {
    return {v.x & ~3, v.y & ~3, v.z & ~3};
}

// ---- run helpers (generic over the node array and the attribute array) -------------------

template <typename T>
uint32_t allocRun(std::vector<T>& arr, RunAllocator& runs, uint32_t count) {
    const uint32_t first = runs.allocate(count);
    if (runs.highWater() > arr.size())
        arr.resize(runs.highWater());
    return first;
}

// Moves the k elements at base into a run of k+1, with `value` inserted at position r.
template <typename T>
uint32_t insertIntoRun(std::vector<T>& arr, RunAllocator& runs, uint32_t base, uint32_t k,
                       uint32_t r, T value) {
    const uint32_t nb = allocRun(arr, runs, k + 1);
    for (uint32_t j = 0; j < r; ++j)
        arr[nb + j] = arr[base + j];
    arr[nb + r] = value;
    for (uint32_t j = r; j < k; ++j)
        arr[nb + j + 1] = arr[base + j];
    if (k > 0)
        runs.free(base, k);
    return nb;
}

// Moves the k elements at base into a run of k-1, dropping the element at position r.
// Returns the new base (meaningless when k == 1).
template <typename T>
uint32_t removeFromRun(std::vector<T>& arr, RunAllocator& runs, uint32_t base, uint32_t k,
                       uint32_t r) {
    uint32_t nb = 0;
    if (k > 1) {
        nb = allocRun(arr, runs, k - 1);
        for (uint32_t j = 0; j < r; ++j)
            arr[nb + j] = arr[base + j];
        for (uint32_t j = r + 1; j < k; ++j)
            arr[nb + j - 1] = arr[base + j];
    }
    runs.free(base, k);
    return nb;
}

// Adds child slot i of node n (whose run lives in arr/runs). The new element is `value`.
template <typename T>
void insertChild(std::vector<Node>& nodes, uint32_t n, std::vector<T>& arr, RunAllocator& runs,
                 uint32_t i, T value) {
    const uint64_t m = nodes[n].mask();
    const uint32_t k = popcount64(m);
    const uint32_t nb = insertIntoRun(arr, runs, nodes[n].childBase, k, rankBelow(m, i), value);
    nodes[n].childBase = nb;
    nodes[n].setMask(m | bitOf(i));
}

// Removes child slot i of node n (which must be set).
template <typename T>
void removeChild(std::vector<Node>& nodes, uint32_t n, std::vector<T>& arr, RunAllocator& runs,
                 uint32_t i) {
    const uint64_t m = nodes[n].mask();
    const uint32_t k = popcount64(m);
    const uint32_t nb = removeFromRun(arr, runs, nodes[n].childBase, k, rankBelow(m, i));
    nodes[n].childBase = nb;
    nodes[n].setMask(m & ~bitOf(i));
}

// Walks from the root to the level-1 node covering p, inserting missing nodes.
uint32_t descendCreate(std::vector<Node>& nodes, RunAllocator& runs, uint32_t rootLevel, ivec3 p,
                       TreePath& path) {
    uint32_t n = 0;
    path.node[0] = 0;
    for (uint32_t d = 0; d + 1 < rootLevel; ++d) {
        const uint32_t i = childAt(p, rootLevel - d);
        if (!hasBit(nodes[n].mask(), i))
            insertChild(nodes, n, nodes, runs, i, Node{});
        path.bit[d] = i;
        n = nodes[n].childBase + rankBelow(nodes[n].mask(), i);
        path.node[d + 1] = n;
    }
    return n;
}

// Walks from the root to the level-1 node covering p without modifying anything.
// Returns kNone if an interior node on the way is missing.
uint32_t findLeaf(const std::vector<Node>& nodes, uint32_t rootLevel, ivec3 p, TreePath& path) {
    uint32_t n = 0;
    path.node[0] = 0;
    for (uint32_t d = 0; d + 1 < rootLevel; ++d) {
        const uint32_t i = childAt(p, rootLevel - d);
        const uint64_t m = nodes[n].mask();
        if (!hasBit(m, i))
            return kNone;
        path.bit[d] = i;
        n = nodes[n].childBase + rankBelow(m, i);
        path.node[d + 1] = n;
    }
    return n;
}

// Removes empty nodes bottom-up starting at the node at depth leafDepth. The root is never
// removed.
void pruneEmpty(std::vector<Node>& nodes, RunAllocator& runs, const TreePath& path,
                uint32_t leafDepth) {
    for (uint32_t d = leafDepth; d > 0; --d) {
        if (nodes[path.node[d]].mask() != 0)
            break;
        removeChild(nodes, path.node[d - 1], nodes, runs, path.bit[d - 1]);
    }
}

void checkBrickOrigin(ivec3 o, int32_t ext) {
    TV_ASSERT((o.x & 3) == 0 && (o.y & 3) == 0 && (o.z & 3) == 0,
              "brick origin (%d,%d,%d) is not a multiple of 4", o.x, o.y, o.z);
    TV_ASSERT(o.x >= 0 && o.y >= 0 && o.z >= 0 && o.x < ext && o.y < ext && o.z < ext,
              "brick origin (%d,%d,%d) outside extent %d", o.x, o.y, o.z, ext);
}

// Calls f(brickOrigin) for every brick overlapping [lo, hi), in z, y, x order.
// lo/hi must already be clipped to the tree.
template <typename F>
void forEachBrick(ivec3 lo, ivec3 hi, F&& f) {
    for (int32_t z = lo.z & ~3; z < hi.z; z += 4)
        for (int32_t y = lo.y & ~3; y < hi.y; y += 4)
            for (int32_t x = lo.x & ~3; x < hi.x; x += 4)
                f(ivec3(x, y, z));
}

// Voxels of brick o that lie in the box [lo, hi).
uint64_t boxMaskInBrick(ivec3 o, ivec3 lo, ivec3 hi) {
    const int32_t x0 = std::max(lo.x, o.x) - o.x, x1 = std::min(hi.x, o.x + 4) - o.x;
    const int32_t y0 = std::max(lo.y, o.y) - o.y, y1 = std::min(hi.y, o.y + 4) - o.y;
    const int32_t z0 = std::max(lo.z, o.z) - o.z, z1 = std::min(hi.z, o.z + 4) - o.z;
    uint64_t m = 0;
    for (int32_t z = z0; z < z1; ++z)
        for (int32_t y = y0; y < y1; ++y)
            for (int32_t x = x0; x < x1; ++x)
                m |= bitOf(childIndex(ivec3(x, y, z)));
    return m;
}

// How a cell of voxels relates to a region: no voxel of the cell inside, some inside, or all.
enum class Cover { Outside, Partial, Inside };

// Box of voxels [lo, hi), already clipped to the tree.
struct Box {
    ivec3 lo;
    ivec3 hi;

    Cover classify(ivec3 cmin, int32_t size) const {
        const ivec3 cmax = cmin + ivec3(size);
        if (cmax.x <= lo.x || cmin.x >= hi.x || cmax.y <= lo.y || cmin.y >= hi.y ||
            cmax.z <= lo.z || cmin.z >= hi.z)
            return Cover::Outside;
        if (cmin.x >= lo.x && cmin.y >= lo.y && cmin.z >= lo.z && cmax.x <= hi.x &&
            cmax.y <= hi.y && cmax.z <= hi.z)
            return Cover::Inside;
        return Cover::Partial;
    }
    bool containsVoxel(ivec3 p) const {
        return p.x >= lo.x && p.y >= lo.y && p.z >= lo.z && p.x < hi.x && p.y < hi.y &&
               p.z < hi.z;
    }
};

// Sphere in double precision: voxel p is inside iff |(p + 0.5) - c|^2 <= r^2.
struct Sphere {
    double cx;
    double cy;
    double cz;
    double r;
    double r2;

    Sphere(vec3 center, float radius)
        : cx(center.x), cy(center.y), cz(center.z), r(static_cast<double>(radius)),
          r2(static_cast<double>(radius) * static_cast<double>(radius)) {}

    bool containsVoxel(ivec3 p) const {
        const double dx = (static_cast<double>(p.x) + 0.5) - cx;
        const double dy = (static_cast<double>(p.y) + 0.5) - cy;
        const double dz = (static_cast<double>(p.z) + 0.5) - cz;
        return dx * dx + dy * dy + dz * dz <= r2;
    }

    // Nearest and farthest distance along one axis from c to the voxel centres of the cell
    // [cmin, cmin + size). The voxel centres lie in [cmin + 0.5, cmin + size - 0.5].
    static void axisSpan(double c, int32_t cmin, int32_t size, double& nearD, double& farD) {
        const double lo = static_cast<double>(cmin) + 0.5;
        const double hi = static_cast<double>(cmin + size) - 0.5;
        nearD = std::clamp(c, lo, hi) - c;
        farD = std::max(std::fabs(lo - c), std::fabs(hi - c));
    }

    // Outside: no voxel centre of the cell is within r (the nearest point of the centre box
    // is farther). Inside: every voxel centre is within r (the farthest corner is within r).
    // Both bounds are exact per voxel, so a size-1 cell classifies as containsVoxel does.
    Cover classify(ivec3 cmin, int32_t size) const {
        double nx = 0.0, ny = 0.0, nz = 0.0, fx = 0.0, fy = 0.0, fz = 0.0;
        axisSpan(cx, cmin.x, size, nx, fx);
        axisSpan(cy, cmin.y, size, ny, fy);
        axisSpan(cz, cmin.z, size, nz, fz);
        if (nx * nx + ny * ny + nz * nz > r2)
            return Cover::Outside;
        if (fx * fx + fy * fy + fz * fz <= r2)
            return Cover::Inside;
        return Cover::Partial;
    }

    // Conservative integer bounds [lo, hi) of voxels that may be inside, clipped to [0, ext).
    // Returns false when that box is empty.
    bool bounds(int32_t ext, ivec3& lo, ivec3& hi) const {
        const double limit = static_cast<double>(ext) + 2.0;
        auto floorClamped = [limit](double v) {
            return static_cast<int32_t>(std::floor(std::clamp(v, -2.0, limit)));
        };
        lo = ivec3(floorClamped(cx - r) - 1, floorClamped(cy - r) - 1, floorClamped(cz - r) - 1);
        hi = ivec3(floorClamped(cx + r) + 2, floorClamped(cy + r) + 2, floorClamped(cz + r) + 2);
        lo = tv::max(lo, ivec3(0));
        hi = tv::min(hi, ivec3(ext));
        return lo.x < hi.x && lo.y < hi.y && lo.z < hi.z;
    }
};

// Voxels of brick o whose centres lie inside the sphere and inside the box [lo, hi).
uint64_t sphereMaskInBrick(ivec3 o, ivec3 lo, ivec3 hi, const Sphere& s) {
    const Box box{lo, hi};
    uint64_t m = 0;
    for (int32_t z = 0; z < 4; ++z)
        for (int32_t y = 0; y < 4; ++y)
            for (int32_t x = 0; x < 4; ++x) {
                const ivec3 p = o + ivec3(x, y, z);
                if (box.containsVoxel(p) && s.containsVoxel(p))
                    m |= bitOf(childIndex(ivec3(x, y, z)));
            }
    return m;
}

// Sets the voxels of brick o selected by `region` to attr, preserving the other voxels.
// Writes only when something changes.
void fillPartialBrick(VoxelTree& tree, ivec3 o, uint64_t region, VoxelAttr attr,
                      std::vector<VoxelAttr>& scratch) {
    if (region == 0)
        return;
    scratch.clear();
    const uint64_t oldMask = tree.readBrick(o, &scratch);
    std::array<VoxelAttr, 64> slots{};
    uint32_t j = 0;
    for (uint64_t m = oldMask; m != 0; m &= m - 1)
        slots[lowestBit(m)] = scratch[j++];

    uint64_t newMask = oldMask;
    bool changed = false;
    for (uint64_t m = region; m != 0; m &= m - 1) {
        const uint32_t i = lowestBit(m);
        if (!hasBit(oldMask, i) || !(slots[i] == attr)) {
            changed = true;
            slots[i] = attr;
            newMask |= bitOf(i);
        }
    }
    if (!changed)
        return;

    std::array<VoxelAttr, 64> packed{};
    j = 0;
    for (uint64_t m = newMask; m != 0; m &= m - 1)
        packed[j++] = slots[lowestBit(m)];
    tree.writeBrick(o, newMask, packed.data());
}

// Writes all 64 voxels of brick o with attr. The brick is not read first.
void fillWholeBrick(VoxelTree& tree, ivec3 o, VoxelAttr attr) {
    std::array<VoxelAttr, 64> attrs{};
    attrs.fill(attr);
    tree.writeBrick(o, ~uint64_t{0}, attrs.data());
}

// ---- bulk erase -------------------------------------------------------------------------

// Mutable view of the tree's storage, used by the bulk erase walk.
struct Store {
    std::vector<Node>& nodes;
    std::vector<VoxelAttr>& attrs;
    RunAllocator& nodeRuns;
    RunAllocator& attrRuns;
    uint64_t& voxelCount;
};

// Frees everything stored below node idx, which sits at `level` (>= 1). The node itself stays
// in its parent's run; the caller removes it from there.
void freeBelow(Store& s, uint32_t idx, uint32_t level) {
    const Node n = s.nodes[idx];
    const uint32_t k = popcount64(n.mask());
    if (k == 0)
        return;
    if (level == 1) {
        s.attrRuns.free(n.childBase, k);
        s.voxelCount -= k;
        return;
    }
    for (uint32_t j = 0; j < k; ++j)
        freeBelow(s, n.childBase + j, level - 1);
    s.nodeRuns.free(n.childBase, k);
}

// Erases the voxels of `region` under node idx, which sits at `level` and covers the cell
// starting at `origin`. Visits existing children only. A child cell wholly inside the region
// is dropped with its subtree; a partly covered one is recursed into. Children left empty are
// removed from their parent. The node itself is never removed here.
template <typename Region>
void eraseWithin(Store& s, const Region& region, uint32_t idx, uint32_t level, ivec3 origin) {
    const int32_t childSize = levelSize(level - 1);
    uint64_t pending = s.nodes[idx].mask();
    while (pending != 0) {
        const uint32_t i = lowestBit(pending);
        pending &= pending - 1;
        const ivec3 cmin = origin + childCoord(i) * childSize;
        if (level == 1) {
            if (region.containsVoxel(cmin)) {
                removeChild(s.nodes, idx, s.attrs, s.attrRuns, i);
                --s.voxelCount;
            }
            continue;
        }
        const Cover cover = region.classify(cmin, childSize);
        if (cover == Cover::Outside)
            continue;
        const uint32_t child = s.nodes[idx].childBase + rankBelow(s.nodes[idx].mask(), i);
        if (cover == Cover::Inside) {
            freeBelow(s, child, level - 1);
        } else {
            eraseWithin(s, region, child, level - 1, cmin);
            if (s.nodes[child].mask() != 0)
                continue;
        }
        removeChild(s.nodes, idx, s.nodes, s.nodeRuns, i);
    }
}

template <typename Region>
void eraseRegion(Store& s, const Region& region, uint32_t rootLevel) {
    const ivec3 origin{};
    switch (region.classify(origin, levelSize(rootLevel))) {
    case Cover::Outside:
        return;
    case Cover::Inside:
        freeBelow(s, 0, rootLevel);
        s.nodes[0].setMask(0);
        s.nodes[0].childBase = 0;
        return;
    case Cover::Partial:
        break;
    }
    eraseWithin(s, region, 0, rootLevel, origin);
}

// ---- compaction -------------------------------------------------------------------------

void compactRec(const std::vector<Node>& oldNodes, const std::vector<VoxelAttr>& oldAttrs,
                std::vector<Node>& newNodes, std::vector<VoxelAttr>& newAttrs, uint32_t oldIdx,
                uint32_t newIdx, uint32_t level) {
    const Node s = oldNodes[oldIdx];
    const uint64_t m = s.mask();
    const uint32_t k = popcount64(m);
    newNodes[newIdx].setMask(m);
    newNodes[newIdx].childBase = 0;
    if (k == 0)
        return;
    if (level == 1) {
        newNodes[newIdx].childBase = static_cast<uint32_t>(newAttrs.size());
        for (uint32_t j = 0; j < k; ++j)
            newAttrs.push_back(oldAttrs[s.childBase + j]);
        return;
    }
    const auto base = static_cast<uint32_t>(newNodes.size());
    newNodes.resize(newNodes.size() + k);
    newNodes[newIdx].childBase = base;
    for (uint32_t j = 0; j < k; ++j)
        compactRec(oldNodes, oldAttrs, newNodes, newAttrs, s.childBase + j, base + j, level - 1);
}

// ---- stats ------------------------------------------------------------------------------

void countRec(const std::vector<Node>& nodes, uint32_t idx, uint32_t level, uint64_t& nodeCount,
              uint64_t& leafCount) {
    ++nodeCount;
    if (level == 1) {
        ++leafCount;
        return;
    }
    const Node n = nodes[idx];
    const uint32_t k = popcount64(n.mask());
    for (uint32_t j = 0; j < k; ++j)
        countRec(nodes, n.childBase + j, level - 1, nodeCount, leafCount);
}

// ---- validation -------------------------------------------------------------------------

struct ValidateState {
    ValidateState(const std::vector<Node>& n, const std::vector<VoxelAttr>& a)
        : nodes(n), attrs(a), nodeMark(n.size(), uint8_t{0}), attrMark(a.size(), uint8_t{0}) {}

    const std::vector<Node>& nodes;
    const std::vector<VoxelAttr>& attrs;
    std::vector<uint8_t> nodeMark; // 1 = live (or the root)
    std::vector<uint8_t> attrMark; // 1 = referenced by a live leaf
    uint64_t liveNonRoot = 0; // live nodes other than the root
    uint64_t attrLive = 0;    // attribute slots referenced by live leaves
    uint64_t voxels = 0;      // voxels counted from leaf masks
};

bool validateRec(ValidateState& s, uint32_t idx, uint32_t level) {
    const Node n = s.nodes[idx];
    if (n.reserved != 0) {
        TV_LOG_ERROR("VoxelTree::validate: node %u has reserved=%u", idx, n.reserved);
        return false;
    }
    const uint32_t k = popcount64(n.mask());
    if (k == 0) {
        if (idx != 0) {
            TV_LOG_ERROR("VoxelTree::validate: non-root node %u has an empty mask", idx);
            return false;
        }
        return true;
    }
    if (level == 1) {
        if (uint64_t{n.childBase} + k > s.attrs.size()) {
            TV_LOG_ERROR("VoxelTree::validate: leaf %u attr run [%u,+%u) outside array of %llu",
                         idx, n.childBase, k, static_cast<unsigned long long>(s.attrs.size()));
            return false;
        }
        for (uint32_t j = 0; j < k; ++j) {
            const uint32_t a = n.childBase + j;
            if (s.attrMark[a] != 0) {
                TV_LOG_ERROR("VoxelTree::validate: attr slot %u referenced twice", a);
                return false;
            }
            s.attrMark[a] = uint8_t{1};
            if (s.attrs[a].material == 0) {
                TV_LOG_ERROR("VoxelTree::validate: attr slot %u has material 0", a);
                return false;
            }
        }
        s.attrLive += k;
        s.voxels += k;
        return true;
    }
    if (uint64_t{n.childBase} + k > s.nodes.size()) {
        TV_LOG_ERROR("VoxelTree::validate: node %u child run [%u,+%u) outside array of %llu", idx,
                     n.childBase, k, static_cast<unsigned long long>(s.nodes.size()));
        return false;
    }
    for (uint32_t j = 0; j < k; ++j) {
        const uint32_t c = n.childBase + j;
        if (c == 0) {
            TV_LOG_ERROR("VoxelTree::validate: node %u references the root as a child", idx);
            return false;
        }
        if (s.nodeMark[c] != 0) {
            TV_LOG_ERROR("VoxelTree::validate: node %u referenced twice", c);
            return false;
        }
        s.nodeMark[c] = uint8_t{1};
        ++s.liveNonRoot;
        if (!validateRec(s, c, level - 1))
            return false;
    }
    return true;
}

} // namespace

VoxelTree::VoxelTree(uint32_t level) : m_rootLevel(level) {
    TV_ASSERT(level >= 1 && level <= kMaxRootLevel, "rootLevel=%u", level);
    m_nodes.assign(1, Node{});
    m_nodeRuns.reserve(1); // node 0 (the root) is never allocated as a run
}

bool VoxelTree::contains(ivec3 p) const {
    const int32_t e = extent();
    return p.x >= 0 && p.y >= 0 && p.z >= 0 && p.x < e && p.y < e && p.z < e;
}

bool VoxelTree::set(ivec3 p, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "material 0 is reserved");
    if (!contains(p))
        return false;
    TreePath path{};
    const uint32_t leaf = descendCreate(m_nodes, m_nodeRuns, m_rootLevel, p, path);
    const uint32_t i = childAt(p, 1);
    const uint64_t m = m_nodes[leaf].mask();
    if (hasBit(m, i)) {
        const uint32_t a = m_nodes[leaf].childBase + rankBelow(m, i);
        if (m_attrs[a] == attr)
            return false;
        m_attrs[a] = attr;
        return true;
    }
    insertChild(m_nodes, leaf, m_attrs, m_attrRuns, i, attr);
    ++m_voxelCount;
    return true;
}

bool VoxelTree::erase(ivec3 p) {
    if (!contains(p))
        return false;
    TreePath path{};
    const uint32_t leaf = findLeaf(m_nodes, m_rootLevel, p, path);
    if (leaf == kNone)
        return false;
    const uint32_t i = childAt(p, 1);
    if (!hasBit(m_nodes[leaf].mask(), i))
        return false;
    removeChild(m_nodes, leaf, m_attrs, m_attrRuns, i);
    --m_voxelCount;
    pruneEmpty(m_nodes, m_nodeRuns, path, m_rootLevel - 1);
    return true;
}

std::optional<VoxelAttr> VoxelTree::get(ivec3 p) const {
    if (!contains(p))
        return std::nullopt;
    TreePath path{};
    const uint32_t leaf = findLeaf(m_nodes, m_rootLevel, p, path);
    if (leaf == kNone)
        return std::nullopt;
    const uint32_t i = childAt(p, 1);
    const uint64_t m = m_nodes[leaf].mask();
    if (!hasBit(m, i))
        return std::nullopt;
    return m_attrs[m_nodes[leaf].childBase + rankBelow(m, i)];
}

void VoxelTree::writeBrick(ivec3 brickOrigin, uint64_t mask, const VoxelAttr* attrs) {
    checkBrickOrigin(brickOrigin, extent());
    const uint32_t k = popcount64(mask);
    TV_ASSERT(k == 0 || attrs != nullptr, "popcount(mask)=%u but attrs is null", k);
    // Copy first: attrs may point into this tree's storage, which the edit below can reallocate.
    std::array<VoxelAttr, 64> copy{};
    for (uint32_t j = 0; j < k; ++j) {
        copy[j] = attrs[j];
        TV_ASSERT(copy[j].material != 0, "brick attr %u has material 0", j);
    }

    TreePath path{};
    uint32_t leaf = kNone;
    if (mask != 0) {
        leaf = descendCreate(m_nodes, m_nodeRuns, m_rootLevel, brickOrigin, path);
    } else {
        leaf = findLeaf(m_nodes, m_rootLevel, brickOrigin, path);
        if (leaf == kNone)
            return; // nothing stored here, nothing to erase
    }

    const uint64_t oldMask = m_nodes[leaf].mask();
    const uint32_t oldK = popcount64(oldMask);
    if (oldK > 0)
        m_attrRuns.free(m_nodes[leaf].childBase, oldK);
    m_voxelCount -= oldK;

    if (k > 0) {
        const uint32_t nb = allocRun(m_attrs, m_attrRuns, k);
        for (uint32_t j = 0; j < k; ++j)
            m_attrs[nb + j] = copy[j];
        m_nodes[leaf].childBase = nb;
    } else {
        m_nodes[leaf].childBase = 0;
    }
    m_nodes[leaf].setMask(mask);
    m_voxelCount += k;

    if (mask == 0)
        pruneEmpty(m_nodes, m_nodeRuns, path, m_rootLevel - 1);
}

uint64_t VoxelTree::readBrick(ivec3 brickOrigin, std::vector<VoxelAttr>* attrs) const {
    TV_ASSERT((brickOrigin.x & 3) == 0 && (brickOrigin.y & 3) == 0 && (brickOrigin.z & 3) == 0,
              "brick origin (%d,%d,%d) is not a multiple of 4", brickOrigin.x, brickOrigin.y,
              brickOrigin.z);
    if (!contains(brickOrigin))
        return 0;
    TreePath path{};
    const uint32_t leaf = findLeaf(m_nodes, m_rootLevel, brickOrigin, path);
    if (leaf == kNone)
        return 0;
    const uint64_t m = m_nodes[leaf].mask();
    const uint32_t k = popcount64(m);
    if (attrs != nullptr) {
        const uint32_t base = m_nodes[leaf].childBase;
        for (uint32_t j = 0; j < k; ++j)
            attrs->push_back(m_attrs[base + j]);
    }
    return m;
}

void VoxelTree::fillBox(ivec3 minCorner, ivec3 maxExclusive, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "material 0 is reserved");
    // Clip first: the comparisons below then involve values in [0, extent], so nothing overflows.
    const ivec3 lo = tv::max(minCorner, ivec3(0));
    const ivec3 hi = tv::min(maxExclusive, ivec3(extent()));
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    std::vector<VoxelAttr> scratch;
    scratch.reserve(64);
    VoxelTree& self = *this;
    forEachBrick(lo, hi, [&](ivec3 o) {
        const bool covered = o.x >= lo.x && o.y >= lo.y && o.z >= lo.z && o.x + 4 <= hi.x &&
                             o.y + 4 <= hi.y && o.z + 4 <= hi.z;
        if (covered)
            fillWholeBrick(self, o, attr);
        else
            fillPartialBrick(self, o, boxMaskInBrick(o, lo, hi), attr, scratch);
    });
}

void VoxelTree::eraseBox(ivec3 minCorner, ivec3 maxExclusive) {
    const ivec3 lo = tv::max(minCorner, ivec3(0));
    const ivec3 hi = tv::min(maxExclusive, ivec3(extent()));
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    Store s{m_nodes, m_attrs, m_nodeRuns, m_attrRuns, m_voxelCount};
    eraseRegion(s, Box{lo, hi}, m_rootLevel);
}

void VoxelTree::fillSphere(vec3 center, float radius, VoxelAttr attr) {
    TV_ASSERT(attr.material != 0, "material 0 is reserved");
    TV_ASSERT(std::isfinite(radius) && std::isfinite(center.x) && std::isfinite(center.y) &&
                  std::isfinite(center.z),
              "sphere parameters must be finite");
    if (radius < 0.0f)
        return;
    const Sphere sphere(center, radius);
    ivec3 lo{};
    ivec3 hi{};
    if (!sphere.bounds(extent(), lo, hi))
        return;
    std::vector<VoxelAttr> scratch;
    scratch.reserve(64);
    VoxelTree& self = *this;
    forEachBrick(lo, hi, [&](ivec3 o) {
        const Cover cover = sphere.classify(o, 4);
        if (cover == Cover::Outside)
            return;
        if (cover == Cover::Inside)
            fillWholeBrick(self, o, attr);
        else
            fillPartialBrick(self, o, sphereMaskInBrick(o, lo, hi, sphere), attr, scratch);
    });
}

void VoxelTree::eraseSphere(vec3 center, float radius) {
    TV_ASSERT(std::isfinite(radius) && std::isfinite(center.x) && std::isfinite(center.y) &&
                  std::isfinite(center.z),
              "sphere parameters must be finite");
    if (radius < 0.0f)
        return;
    Store s{m_nodes, m_attrs, m_nodeRuns, m_attrRuns, m_voxelCount};
    eraseRegion(s, Sphere(center, radius), m_rootLevel);
}

void VoxelTree::buildRegion(ivec3 minCorner, ivec3 maxExclusive, const BrickSampler& sampler) {
    const int32_t ext = extent();
    // Clip first, then round out to whole bricks. hi <= ext and ext is a multiple of 4, so
    // hi + 3 cannot overflow and the rounded upper bound stays <= ext.
    const ivec3 lo = tv::max(minCorner, ivec3(0));
    const ivec3 hi = tv::min(maxExclusive, ivec3(ext));
    if (lo.x >= hi.x || lo.y >= hi.y || lo.z >= hi.z)
        return;
    const ivec3 brickLo = floor4(lo);
    const ivec3 brickHi = floor4(hi + ivec3(3));
    VoxelTree& self = *this;
    forEachBrick(brickLo, brickHi, [&](ivec3 o) {
        uint64_t mask = 0;
        VoxelAttr attrs[64]{};
        sampler(o, mask, attrs);
        self.writeBrick(o, mask, attrs);
    });
}

void VoxelTree::clear() {
    // Fresh vectors and allocators, so the capacity of the old arrays is released too.
    m_nodes = std::vector<Node>(1);
    m_nodeRuns = RunAllocator();
    m_nodeRuns.reserve(1);
    m_attrs = std::vector<VoxelAttr>();
    m_attrRuns = RunAllocator();
    m_voxelCount = 0;
}

void VoxelTree::compact() {
    std::vector<Node> newNodes;
    newNodes.reserve(m_nodes.size());
    newNodes.emplace_back();
    std::vector<VoxelAttr> newAttrs;
    newAttrs.reserve(m_attrs.size());

    compactRec(m_nodes, m_attrs, newNodes, newAttrs, 0, 0, m_rootLevel);
    newNodes.shrink_to_fit();
    newAttrs.shrink_to_fit();

    m_nodes = std::move(newNodes);
    m_attrs = std::move(newAttrs);
    m_nodeRuns.clear();
    m_nodeRuns.reserve(static_cast<uint32_t>(m_nodes.size()));
    m_attrRuns.clear();
    m_attrRuns.reserve(static_cast<uint32_t>(m_attrs.size()));
}

TreeStats VoxelTree::stats() const {
    TreeStats st;
    st.voxelCount = m_voxelCount;
    st.nodeSlots = m_nodes.size();
    st.attrSlots = m_attrs.size();
    st.bytes = st.nodeSlots * 16 + st.attrSlots * 4;
    if (m_nodes[0].mask() == 0)
        st.nodeCount = 1;
    else
        countRec(m_nodes, 0, m_rootLevel, st.nodeCount, st.leafCount);
    return st;
}

bool VoxelTree::validate() const {
    if (m_nodes.empty() || m_nodes.size() != m_nodeRuns.highWater() ||
        m_attrs.size() != m_attrRuns.highWater()) {
        TV_LOG_ERROR("VoxelTree::validate: arrays (%llu nodes, %llu attrs) disagree with "
                     "allocator high-water marks (%u nodes, %u attrs)",
                     static_cast<unsigned long long>(m_nodes.size()),
                     static_cast<unsigned long long>(m_attrs.size()), m_nodeRuns.highWater(),
                     m_attrRuns.highWater());
        return false;
    }

    ValidateState s(m_nodes, m_attrs);
    s.nodeMark[0] = uint8_t{1}; // the root is reserved and always live
    if (!validateRec(s, 0, m_rootLevel))
        return false;

    // Free runs must be exactly the unmarked slots: markFree fails on a slot that is both live
    // and free, or freed twice. Afterwards every slot must be marked, so none leaked.
    if (!m_nodeRuns.markFree(s.nodeMark) || !m_attrRuns.markFree(s.attrMark))
        return false;
    for (uint32_t i = 0; i < m_nodeRuns.highWater(); ++i) {
        if (s.nodeMark[i] == 0) {
            TV_LOG_ERROR("VoxelTree::validate: node slot %u is neither live nor free", i);
            return false;
        }
    }
    for (uint32_t i = 0; i < m_attrRuns.highWater(); ++i) {
        if (s.attrMark[i] == 0) {
            TV_LOG_ERROR("VoxelTree::validate: attr slot %u is neither live nor free", i);
            return false;
        }
    }

    const uint64_t nodeSlotsExpected = 1 + s.liveNonRoot + m_nodeRuns.freeElements();
    if (uint64_t{m_nodeRuns.highWater()} != nodeSlotsExpected) {
        TV_LOG_ERROR("VoxelTree::validate: node slots: highWater=%u, but live=%llu + root + free=%llu",
                     m_nodeRuns.highWater(), static_cast<unsigned long long>(s.liveNonRoot),
                     static_cast<unsigned long long>(m_nodeRuns.freeElements()));
        return false;
    }
    if (uint64_t{m_attrRuns.highWater()} != s.attrLive + m_attrRuns.freeElements()) {
        TV_LOG_ERROR("VoxelTree::validate: attr slots: highWater=%u, but live=%llu + free=%llu",
                     m_attrRuns.highWater(), static_cast<unsigned long long>(s.attrLive),
                     static_cast<unsigned long long>(m_attrRuns.freeElements()));
        return false;
    }
    if (s.voxels != m_voxelCount) {
        TV_LOG_ERROR("VoxelTree::validate: counted %llu voxels, m_voxelCount is %llu",
                     static_cast<unsigned long long>(s.voxels),
                     static_cast<unsigned long long>(m_voxelCount));
        return false;
    }
    return true;
}

} // namespace tv::voxel
