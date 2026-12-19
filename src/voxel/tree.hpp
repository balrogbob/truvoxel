#pragma once
// CPU authoritative sparse 64-tree (format in voxel/format.hpp). Covers the cube
// [0, extent())^3 in voxel units, extent = 4^rootLevel. Not thread-safe.
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/run_allocator.hpp"

namespace tv::voxel {

struct TreeStats {
    uint64_t voxelCount = 0;      // solid voxels
    uint64_t nodeCount = 0;       // live nodes including the root
    uint64_t leafCount = 0;       // live level-1 nodes
    uint64_t nodeSlots = 0;       // node array size (highWater), live + free
    uint64_t attrSlots = 0;       // attribute array size (highWater), live + free
    uint64_t bytes = 0;           // nodeSlots * 16 + attrSlots * 4
};

class VoxelTree {
public:
    // 1 <= rootLevel <= kMaxRootLevel (asserted).
    explicit VoxelTree(uint32_t rootLevel);

    uint32_t rootLevel() const { return m_rootLevel; }
    int32_t extent() const { return levelSize(m_rootLevel); }
    bool contains(ivec3 p) const; // 0 <= p < extent on every axis

    // Single-voxel edits. Coordinates outside the tree are ignored (return false).
    // attr.material must be non-zero (asserted, even when p is outside the tree). Returns true
    // if the tree changed.
    bool set(ivec3 p, VoxelAttr attr);
    bool erase(ivec3 p);
    std::optional<VoxelAttr> get(ivec3 p) const;
    bool isSolid(ivec3 p) const { return get(p).has_value(); }

    // Writes a whole 4x4x4 brick at `brickOrigin` (each component a multiple of 4, inside
    // the tree): voxel i of the brick (i = childIndex(local)) is solid iff bit i of `mask` is
    // set, with attribute attrs[rank of i among set bits] (attrs holds popcount(mask)
    // entries; may be null only when mask == 0; every material non-zero, asserted). attrs may
    // point anywhere, including into attrs() (it is copied before the tree changes). Replaces
    // the brick's previous contents; a zero mask erases it. One descent per brick: the fast
    // path for generators and bulk edits.
    void writeBrick(ivec3 brickOrigin, uint64_t mask, const VoxelAttr* attrs);
    // Reads a brick (origin a multiple of 4, asserted): returns its mask and appends
    // popcount(mask) attributes to `attrs`. A brick outside the tree reads as empty.
    uint64_t readBrick(ivec3 brickOrigin, std::vector<VoxelAttr>* attrs) const;

    // Bulk edits, clipped to the tree. Any int32 corners are valid (no overflow). Erases cost
    // O(stored voxels touched), not O(region volume): they walk the tree, skip empty cells and
    // drop subtrees whose cell lies entirely inside the region. Fills cost O(region volume/64)
    // bricks; fully covered bricks are written without being read.
    void fillBox(ivec3 minCorner, ivec3 maxExclusive, VoxelAttr attr);
    void eraseBox(ivec3 minCorner, ivec3 maxExclusive);
    // Voxel p is inside the sphere iff |(p + 0.5) - center|^2 <= radius^2, evaluated in double
    // precision (deterministic across compilers). radius < 0 selects nothing; a non-finite
    // center or radius is asserted.
    void fillSphere(vec3 center, float radius, VoxelAttr attr);
    void eraseSphere(vec3 center, float radius);
    // For every brick of the region [minCorner, maxExclusive) (rounded out to bricks, clipped)
    // calls sampler(brickOrigin, mask&, attrs[64]); the sampler fills mask and the first
    // popcount(mask) entries of attrs (packed in bit order) and the brick is written with
    // writeBrick. Bricks outside the region keep their contents.
    using BrickSampler = std::function<void(ivec3 brickOrigin, uint64_t& mask, VoxelAttr* attrs)>;
    void buildRegion(ivec3 minCorner, ivec3 maxExclusive, const BrickSampler& sampler);

    void clear();
    // Rebuilds both arrays with no free slots and releases unused capacity. Child runs are
    // laid out in depth-first order of their parents (a node's whole run is placed when the
    // node is visited, then its children are visited in bit order); deterministic. Node 0
    // remains the root. Invalidates indices held by callers. Contents are unchanged.
    void compact();

    TreeStats stats() const;
    // Checks every invariant in format.hpp plus: runs inside the arrays and not overlapping,
    // every slot either live or on a free list but not both and not twice (RunAllocator::
    // markFree), no leaked slot, attribute materials non-zero, reserved == 0, counted voxels
    // == stats().voxelCount. Logs the first problem with TV_LOG_ERROR and returns false.
    bool validate() const;

    // Raw storage for traversal and GPU upload. Free slots contain stale data.
    const std::vector<Node>& nodes() const { return m_nodes; }
    const std::vector<VoxelAttr>& attrs() const { return m_attrs; }

private:
    uint32_t m_rootLevel;
    std::vector<Node> m_nodes;      // [0] = root
    std::vector<VoxelAttr> m_attrs;
    RunAllocator m_nodeRuns;
    RunAllocator m_attrRuns;
    uint64_t m_voxelCount = 0;
};

} // namespace tv::voxel
