#pragma once
// View-dependent level of detail (M7) for the sparse 64-tree.
//
// Far from the camera a voxel covers less than a pixel, so the traversal stops early and
// treats a whole aligned cell as one solid or empty block. The simplified scene is a pure
// function of (tree, camera position, scale): every ray of a frame (primary, shadow, bounce,
// cache refresh) sees the same set of solid cells, so LOD changes the geometry consistently,
// not per ray.
//
// Cells. A cell of exponent e is the aligned cube of size s = 2^e voxels with min corner
// cellMin (cellMin a multiple of s). Even e = 2k are node cells of level k (k = 0: a voxel).
// Odd e = 2k + 1 are "groups": the 2x2x2 block of a level-(k+1) node's children (size 4^k)
// with the same (lx >> 1, ly >> 1, lz >> 1). Group g of a node:
//   g = (lx >> 1) | ((ly >> 1) << 1) | ((lz >> 1) << 2)               (0..7)
//   children of g: bits groupChildMask(g) = 0x330033 << (2 gx + 8 gy + 32 gz),
//   gx = g & 1, gy = (g >> 1) & 1, gz = g >> 2.
//
// Leaf rule (lodIsLeaf). A cell (cellMin, s) is a leaf if
//   dist2 * (scale * scale) >= float(s) * float(s)
// with, in this order and in float (-ffp-contract=off / `precise`):
//   c = vec3(cellMin) + 0.5f * float(s)           (per component: float(cellMin[a]) + 0.5f * float(s))
//   d = c - camera;  dist2 = (d.x * d.x + d.y * d.y) + d.z * d.z
// i.e. the cell is at most `bias` pixels across on screen at the distance of its centre
// (scale = lodScale below). scale <= 0 never makes a leaf by distance.
// Detail floor (M13c, LodView::minCell, FrameUniforms::lodMinCell): with minCell m >= 2 (a
// power of two, 2..128), every cell with s <= m is a leaf whatever the distance: the descent
// stops at the first cell of m voxels or less (cells halve or quarter going down, so that is
// a cell of exactly m unless the distance rule stopped it earlier; the distance rule still
// decides for the larger cells and can only make leaves coarser). m <= 1: no floor. Nothing finer than m voxels is drawn anywhere in the world:
// the user's `--detail` setting trades sharpness for speed and memory (objects are not
// affected; their density is RigidTransform::scale).
//
// Descent (lodQuery; the GPU and CPU traversals implement exactly this decision for the cell
// they are in). Start at the root node (node 0, level L = rootLevel; the root cell itself is
// never a leaf). At a node N of level L >= 1 and voxel v inside it, child size sc = 4^(L-1):
//   1. group g of v, groupMin = v & ~(2 sc - 1): if lodIsLeaf(groupMin, 2 sc):
//        the cell is (groupMin, e = 2L - 1), solid iff bit g of lod[N].groups,
//        record = groupRecord(N, g) when solid. Stop.
//   2. child i = childIndex of v, childMin = v & ~(sc - 1):
//      L == 1: the cell is the voxel (v, e = 0), solid iff mask bit i, attr = the voxel's.
//        Stop.
//   3. if lodIsLeaf(childMin, sc): the cell is (childMin, e = 2L - 2), solid iff mask bit i
//        and collapsed bit i of lod[N], record = lod[child slot].recordBase when solid. Stop.
//   4. mask bit i clear: the cell is (childMin, e = 2L - 2), empty. Stop.
//      Otherwise descend into the child node (slot = childBase + rankBelow(mask, i)), L - 1.
// With LOD off (no LOD data or scale <= 0) steps 1 and 3 never fire and this is the plain
// tree: the cell is the voxel when solid (e = 0) and the coarsest empty child otherwise.
//
// Truncation (M12, format.hpp kNodeTruncated). At a truncated node N (level L >= 2) step 1
// fires whatever lodIsLeaf says, also with scale <= 0: the cell is the group of v
// (groupMin, e = 2L - 1), solid iff bit g of lod[N].groups, record = groupRecord(N, g).
// This needs the LOD nodes: a traversal of a tree that has truncated nodes must be given
// them (LodView::nodes non-empty; asserted when a truncated node is reached without them).
// LOD is "on" (distance leaves) iff LodView::enabled(); truncation applies whenever
// LodView::nodes is non-empty. The LOD data of a truncated node is the data its full
// subtree had (World builds it before dropping the children), so where every group of a
// truncated node is a lodIsLeaf leaf anyway, the traversal is the same as on the full tree
// (hit cell, t, normal, record content).
//
// Collapsed data (NodeLod, built bottom-up by buildLod, one per node, parallel to
// tree.nodes()):
//   level 1 node: collapsed = mask (a voxel is solid as itself).
//   level >= 2 node: collapsed bit i = (mask bit i) && popcount(lod[child].groups) >= 4.
//   groups bit g = popcount(collapsed & groupChildMask(g)) >= 4    (a majority, half up).
//   exposed (surface children):
//     level 1 node: bit j iff voxel j is solid and at least one of its 6 face neighbours in
//       the whole tree is empty (a neighbour outside the tree counts as empty);
//     level >= 2 node: bit j iff mask bit j and lod[child].exposed() != 0 (the child's cell
//       holds a surface voxel).
// So a collapsed cell is solid when at least half of its sub-cells are (each judged the same
// way one level down). Entries of unused node slots (free runs) are all zero.
//
// Appearance (LodRecord): a solid LOD cell is not given the material of one of its voxels;
// its colour is the blend of what is visible of it. Picking one voxel made terrain steps
// show the dirt exposed on a step's side (or under the grass) as brown lines; the blend
// keeps the pre-LOD look: grass tops and green step sides stay green, dirt shows only in
// proportion to the dirt faces that were visible before merging.
//   Face weight of a solid voxel v: w_v = number of v's 6 face neighbours (in the whole
//   tree; outside the tree counts as empty) that are empty (0..6).
//   For a cell C (a group or a node cell): W = sum of w_v over the solid voxels v in C (every
//   solid voxel, collapsed or not). If W > 0 the blend weights are w_v, else (no surface
//   voxel inside) 1 per solid voxel. With those weights u_v and U = sum u_v, per voxel
//   material m_v (attrs) and stored normal n_v:
//     albedo   = sum u_v * materials[m_v].albedo / U
//     emission = sum u_v * materials[m_v].emission / U
//     normal   = encodeNormal(normalize(sum u_v * decodeNormal(n_v))) over voxels with
//                n_v != 0; 0 if there is none or the sum's length is below 1e-6
//     material = the material of the sub-cell with the largest weight (ties: lowest index):
//                level-1 group: the voxel with the largest u_v; group at level >= 2: the
//                child node with the largest U (its record's material); node cell: the
//                group with the largest U. (Only the debug views and the overlay use it.)
//   Sums are accumulated in double, bottom-up (a group's sums are its children's sums, a
//   node cell's are its groups' sums), so the result does not depend on the path.
// Records (LodData::records, 16 bytes each): every live node N has
//   records[N.recordBase]                             its own cell (used when its parent hits
//                                                     it as a collapsed child, step 3),
//   records[N.recordBase + 1 + popcount(groups & ((1 << g) - 1))]   group g, for every set
//                                                     bit g of groups (groupRecord(N, g)),
// so only cells that can be solid leaves take space. Records of one node are contiguous;
// node order is the build order (any; recordBase says where).
// Hits on a LOD cell (e > 0) report the record index; consumers read albedo, emission and the
// stored normal from the record instead of the material table (render/pt_common.hpp,
// "Surface"). Voxels (e = 0) are unchanged.
//
// Cost: buildLod visits every live node once; the face weights come from the same per-
// direction exposure masks (a voxel's w_v is the number of directions whose mask has its
// bit). Exposure tests a voxel's neighbours inside its level-1 node with mask bit operations;
// across node boundaries it fetches the mask of each of the 6 neighbouring level-1 nodes once
// per node (0 = empty or outside the tree) and tests the 16 voxels of that face with bit
// operations, never one tree query per voxel (a solid 2048^2 terrain must not take seconds).
// Uploads rebuild it whole (M7). Records: about 4.5 per node on terrain (2048: 2.4 M, 38 MB).
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "core/math.hpp"
#include "voxel/format.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {

// 32 bytes, scalar compatible: uvec4(collapsedLo, collapsedHi, exposedLo, exposedHi),
// uvec4(groups, recordBase, 0, 0).
struct NodeLod {
    uint32_t collapsedLo = 0; // children 0..31
    uint32_t collapsedHi = 0; // children 32..63
    uint32_t exposedLo = 0;   // surface children 0..31 (see "exposed")
    uint32_t exposedHi = 0;   // surface children 32..63
    uint32_t groups = 0;      // bits 0..7; bits 8..31 are 0
    uint32_t recordBase = 0;  // index of this node's own LodRecord (group records follow)
    uint32_t reserved[2] = {0, 0};

    constexpr uint64_t collapsed() const {
        return uint64_t(collapsedLo) | (uint64_t(collapsedHi) << 32);
    }
    constexpr void setCollapsed(uint64_t m) {
        collapsedLo = static_cast<uint32_t>(m);
        collapsedHi = static_cast<uint32_t>(m >> 32);
    }
    constexpr uint64_t exposed() const {
        return uint64_t(exposedLo) | (uint64_t(exposedHi) << 32);
    }
    constexpr void setExposed(uint64_t m) {
        exposedLo = static_cast<uint32_t>(m);
        exposedHi = static_cast<uint32_t>(m >> 32);
    }
};
static_assert(sizeof(NodeLod) == 32);

constexpr uint32_t packAttr(VoxelAttr a) {
    return uint32_t(a.material) | (uint32_t(a.normal) << 16);
}
constexpr VoxelAttr unpackAttr(uint32_t p) {
    return VoxelAttr{static_cast<uint16_t>(p & 0xFFFFu), static_cast<uint16_t>(p >> 16)};
}

// Group of child i (i = x + 4y + 16z): (x >> 1) | ((y >> 1) << 1) | ((z >> 1) << 2).
constexpr uint32_t childGroup(uint32_t i) {
    return ((i & 3u) >> 1) | ((((i >> 2) & 3u) >> 1) << 1) | ((((i >> 4) & 3u) >> 1) << 2);
}
// Mask of the 8 children of group g: 0x330033 << (2 gx + 8 gy + 32 gz).
constexpr uint64_t groupChildMask(uint32_t g) {
    const uint32_t shift = 2u * (g & 1u) + 8u * ((g >> 1) & 1u) + 32u * (g >> 2);
    return uint64_t(0x330033u) << shift;
}

// Appearance of a cell (see "Appearance"). 16 bytes, scalar compatible: uvec4.
//   albedo:   r | g << 10 | b << 20, each round(clamp(c, 0, 1) * 1023); decode float(x) / 1023.
//   emission: RGB9E5 (shared exponent, as GL_EXT_texture_shared_exponent): r | g << 9 |
//             b << 18 | e << 27 (9-bit mantissas, 5-bit exponent, bias 15); decode
//             c = float(mantissa) * 2^(e - 24) (exact: ldexp). Encoding (CPU only): clamp each
//             channel to [0, 65408]; maxc = max channel; e = max(-16, floor(log2(maxc))) + 16
//             (maxc == 0: e = 0); d = 2^(e - 24); if floor(maxc / d + 0.5) == 512: e += 1,
//             d *= 2; mantissa = floor(c / d + 0.5) per channel.
//   normalMaterial: encodeNormal(blended normal) | material << 16.
struct LodRecord {
    uint32_t albedo = 0;
    uint32_t emission = 0;
    uint32_t normalMaterial = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(LodRecord) == 16);

uint32_t packLodAlbedo(vec3 c);
vec3 unpackLodAlbedo(uint32_t p);
uint32_t packRgb9e5(vec3 c);
vec3 unpackRgb9e5(uint32_t p);

// What buildLod needs to know of a material: its linear albedo and emitted radiance (the
// renderer's GpuMaterial values). Indexed by VoxelAttr::material; ids beyond the span count
// as albedo 0 and emission 0.
struct LodMaterial {
    vec3 albedo{};
    vec3 emission{};
};

struct LodData {
    std::vector<NodeLod> nodes;     // size tree.nodes().size(), parallel to it
    std::vector<LodRecord> records; // at least one entry (so a GPU buffer is never empty)
};
// Builds the LOD data of `tree` with the given material colours.
// With no materials (tests of shape only) every albedo and emission is 0; normals and
// dominant materials are still blended.
LodData buildLod(TreeView tree, std::span<const LodMaterial> materials = {});

// Incremental build (M8, voxel/world.hpp rebuilds one chunk's subtree after an edit and then
// the nodes above it). buildLod is LodBuilder(materials).subtree over the root.
// LodSums: what a parent needs of a child cell without revisiting its voxels: the blend sums
// of "Appearance" (accumulated in double) and the cell's dominant material.
struct LodSums {
    double weight = 0.0;          // W: sum of face weights w_v
    double count = 0.0;           // solid voxels
    double albedoW[3] = {};       // sum w_v * albedo
    double emissionW[3] = {};     // sum w_v * emission
    double normalW[3] = {};       // sum w_v * decodeNormal(n_v) over n_v != 0
    double albedo[3] = {};        // unweighted sums (fallback when weight == 0)
    double emission[3] = {};
    double normal[3] = {};
    uint16_t material = 0;        // the cell's dominant material (its record's)
};
// Level-1 occupancy outside the view, for building a chunk on a worker thread from a copy of
// the chunk alone (voxel/world.hpp): mask(cellMin) returns the 64-bit mask of the level-1
// cell at cellMin (a multiple of 4, in the view's coordinates, outside [0, view extent)^3 on
// at least one axis), 0 if it is empty or outside the world. Only cells sharing a face with
// the view's cube are asked. Without a border (nullptr) outside the view counts as empty.
struct LodBorder {
    std::function<uint64_t(ivec3 cellMin)> mask;
};
class LodBuilder {
public:
    explicit LodBuilder(std::span<const LodMaterial> materials);
    // Writes lod[i] for every node i of the subtree rooted at node `root` (at `level` >= 1,
    // cell min corner `rootMin`) of `view`, appends the subtree's records to `records`
    // (recordBase values index `records`; order within the subtree is deterministic but
    // unspecified) and returns the root cell's sums. lod.size() == view.nodes.size().
    // Exposure of voxels on the subtree's border reads the neighbouring cells from `view`,
    // so the result equals the full build's for these nodes (records compared by content).
    // `border` (optional) supplies the level-1 masks outside the view (see LodBorder); with
    // it, building a chunk's own tree (rootLevel kChunkLevel, root 0, rootMin 0) gives the
    // same entries and records as building that chunk's subtree inside the whole world.
    // Thread-safe: concurrent calls on distinct outputs are fine.
    LodSums subtree(TreeView view, uint32_t root, uint32_t level, ivec3 rootMin,
                    std::span<NodeLod> lod, std::vector<LodRecord>& records,
                    const LodBorder* border = nullptr) const;
    // Rebuilds lod[node] alone for a node at `level` >= 2 whose children's lod entries are
    // current, given the children's sums in rank (bit) order (childSums.size() ==
    // popcount(mask)); appends its records (its own cell, then its set groups) and returns
    // its sums. Equal to what subtree() would produce for this node.
    LodSums node(TreeView view, uint32_t node, uint32_t level,
                 std::span<const LodSums> childSums, std::span<NodeLod> lod,
                 std::vector<LodRecord>& records) const;

private:
    std::span<const LodMaterial> m_materials;
};

// The camera-dependent part. Disabled (plain traversal) when nodes is empty or scale <= 0.
// When enabled, nodes.size() must equal tree.nodes().size() of the tree it is used with
// (raycast, occluded, raycastReference and lodQuery assert it: a stale array after an edit
// would read out of bounds).
struct LodView {
    std::span<const NodeLod> nodes; // buildLod(tree, ...).nodes of the tree being traversed
    vec3 camera{};                  // tree space (FrameUniforms::cameraPosition)
    float scale = 0.0f;             // FrameUniforms::lodScale
    int32_t minCell = 0;            // FrameUniforms::lodMinCell: detail floor (<= 1: none)
    // The same build's records. May be empty (traversal needs only the nodes): hits then
    // still report the record index, with attr = {} (no appearance).
    std::span<const LodRecord> records;
    bool enabled() const { return !nodes.empty() && (scale > 0.0f || minCell > 1); }
};

// scale = (bias * (2 * tanHalfFovY)) / float(renderHeight), evaluated in float in that order
// (computed once on the CPU per frame and stored in FrameUniforms::lodScale; 0 = off).
float lodScale(float bias, float tanHalfFovY, uint32_t renderHeight);

// groupRecord(N, g) = lod[N].recordBase + 1 + popcount(lod[N].groups & ((1 << g) - 1)): the
// record index of group g of node N (only meaningful when groups bit g is set).
uint32_t lodGroupRecord(const NodeLod& n, uint32_t g);
// The attribute reported for a LOD hit on `record` (RayHit::attr, LodCell::attr):
// {material, normal} of the record's normalMaterial (attr = {} if view.records is empty).
VoxelAttr lodRecordAttr(const LodRecord& r);

// The leaf rule above (false when !view.enabled()).
bool lodIsLeaf(const LodView& view, ivec3 cellMin, int32_t size);

struct LodCell {
    bool solid = false;
    ivec3 cellMin{};
    uint32_t level = 0;  // e: the cell is 2^e voxels per axis
    VoxelAttr attr{};    // when solid: the voxel's (level 0) or lodRecordAttr(record)
    uint32_t record = 0; // when solid and level > 0: the LodRecord index
};
// The cell of the descent above that contains voxel v (0 <= v < extent). With view disabled
// (or nullptr) it is the plain tree's answer.
LodCell lodQuery(TreeView tree, const LodView* view, ivec3 v);

} // namespace tv::voxel
