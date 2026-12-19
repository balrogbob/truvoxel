#include "voxel/lod.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "core/log.hpp"
#include "voxel/tree_view.hpp"

namespace tv::voxel {
namespace {

// Mask of the level-1 node whose cell starts at `origin` (a multiple of 4 on each axis), or 0
// when there is no such node: outside the tree, or on a path through an empty child.
uint64_t level1Mask(TreeView tree, ivec3 origin) {
    if (!tree.contains(origin) || tree.nodes.empty())
        return 0;
    const std::span<const Node> nodes = tree.nodes;
    uint32_t node = 0;
    for (uint32_t level = tree.rootLevel; level > 1; --level) {
        const Node& n = nodes[node];
        const uint64_t mask = n.mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const ivec3 local{(origin.x >> shift) & 3, (origin.y >> shift) & 3,
                          (origin.z >> shift) & 3};
        const uint32_t i = childIndex(local);
        if (((mask >> i) & 1u) == 0)
            return 0;
        node = n.childBase + rankBelow(mask, i);
    }
    return nodes[node].mask();
}

// Mask of the level-1 node at `origin` for the exposure tests: the view's node when the cell
// lies inside the view's extent, else the border's (LodBorder, lod.hpp) when one is given,
// else 0 (outside the tree counts as empty).
uint64_t neighbourMask(TreeView tree, const LodBorder* border, ivec3 origin) {
    if (tree.contains(origin))
        return level1Mask(tree, origin);
    return border != nullptr ? border->mask(origin) : 0;
}

// Empty-neighbour masks of the solid voxels of the level-1 node at `origin` with solid voxel
// mask m (lod.hpp, "exposed" and "Appearance"): faces[d] for d = +x, -x, +y, -y, +z, -z has bit
// j iff voxel j is solid and its neighbour in direction d is empty (outside the tree counts as
// empty). Neighbours inside the node are bit shifts of m. A face voxel's neighbour lies in the
// adjacent level-1 node: that node's mask is fetched once per face and shifted so that its
// facing layer lines up with this node's boundary layer.
void emptyFaces(TreeView tree, const LodBorder* border, ivec3 origin, uint64_t m,
                std::array<uint64_t, 6>& faces) {
    constexpr uint64_t kXHi = 0x8888888888888888ull; // x == 3
    constexpr uint64_t kXLo = 0x1111111111111111ull; // x == 0
    constexpr uint64_t kYHi = 0xF000F000F000F000ull; // y == 3
    constexpr uint64_t kYLo = 0x000F000F000F000Full; // y == 0
    constexpr uint64_t kZHi = 0xFFFF000000000000ull; // z == 3
    constexpr uint64_t kZLo = 0x000000000000FFFFull; // z == 0

    // In-node neighbour solid, per direction; voxels whose neighbour leaves the node are
    // excluded here and handled by the face tests below.
    const uint64_t inNeighbour[6] = {
        (m >> 1) & ~kXHi, (m << 1) & ~kXLo, (m >> 4) & ~kYHi,
        (m << 4) & ~kYLo, (m >> 16) & ~kZHi, (m << 16) & ~kZLo,
    };
    const uint64_t boundary[6] = {kXHi, kXLo, kYHi, kYLo, kZHi, kZLo};

    for (int d = 0; d < 6; ++d)
        faces[d] = m & ~inNeighbour[d] & ~boundary[d];

    // Across a face: a boundary voxel j looks at the voxel on the facing layer of the neighbour
    // (same y and z). For +x, voxel j (x == 3) faces neighbour voxel j - 3 (x == 0), so the
    // neighbour mask is shifted left by 3; -x shifts right by 3, and y and z use 12 and 48.
    if ((m & kXHi) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{4, 0, 0});
        faces[0] |= m & kXHi & ~(nb << 3);
    }
    if ((m & kXLo) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{-4, 0, 0});
        faces[1] |= m & kXLo & ~(nb >> 3);
    }
    if ((m & kYHi) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{0, 4, 0});
        faces[2] |= m & kYHi & ~(nb << 12);
    }
    if ((m & kYLo) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{0, -4, 0});
        faces[3] |= m & kYLo & ~(nb >> 12);
    }
    if ((m & kZHi) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{0, 0, 4});
        faces[4] |= m & kZHi & ~(nb << 48);
    }
    if ((m & kZLo) != 0) {
        const uint64_t nb = neighbourMask(tree, border, origin + ivec3{0, 0, -4});
        faces[5] |= m & kZLo & ~(nb >> 48);
    }
}

// A sum of three doubles (an RGB or xyz accumulator).
struct Sum3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Sum3& operator+=(const Sum3& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
};

Sum3 scaled(vec3 v, double k) { return Sum3{k * v.x, k * v.y, k * v.z}; }

// Blend sums of one cell (lod.hpp, "Appearance"), in double. The w sums use the face weights
// w_v, the u sums weight 1 per solid voxel. `material` is the cell's dominant material (only
// set once the cell is finished).
struct Blend {
    double w = 0.0; // W: sum of the face weights of the solid voxels
    double n = 0.0; // solid voxel count
    Sum3 wAlbedo;
    Sum3 uAlbedo;
    Sum3 wEmission;
    Sum3 uEmission;
    Sum3 wNormal;   // sum of w_v * decodeNormal(n_v) over voxels with n_v != 0
    Sum3 uNormal;   // sum of decodeNormal(n_v) over voxels with n_v != 0
    uint32_t material = 0;

    Blend& operator+=(const Blend& o) {
        w += o.w;
        n += o.n;
        wAlbedo += o.wAlbedo;
        uAlbedo += o.uAlbedo;
        wEmission += o.wEmission;
        uEmission += o.uEmission;
        wNormal += o.wNormal;
        uNormal += o.uNormal;
        return *this;
    }
};

// The blend of one solid voxel with face weight w and attribute a.
Blend voxelBlend(std::span<const LodMaterial> materials, VoxelAttr a, double w) {
    Blend b;
    b.w = w;
    b.n = 1.0;
    const LodMaterial m = a.material < materials.size() ? materials[a.material] : LodMaterial{};
    b.wAlbedo = scaled(m.albedo, w);
    b.uAlbedo = scaled(m.albedo, 1.0);
    b.wEmission = scaled(m.emission, w);
    b.uEmission = scaled(m.emission, 1.0);
    if (a.normal != 0) {
        const vec3 n = decodeNormal(a.normal);
        b.wNormal = scaled(n, w);
        b.uNormal = scaled(n, 1.0);
    }
    b.material = a.material;
    return b;
}

// The dominant sub-cell of a cell: the largest weight, ties to the lowest index (offers come
// in index order).
struct Dominant {
    double best = -1.0;
    uint32_t material = 0;

    void offer(double weight, uint32_t sub) {
        if (weight > best) {
            best = weight;
            material = sub;
        }
    }
};

// The record of a cell with blend b (lod.hpp, "Appearance"): weighted by w_v when W > 0, else
// the unweighted average; the zero record when the cell has no solid voxel.
LodRecord recordOf(const Blend& b) {
    LodRecord r;
    if (b.n == 0.0)
        return r;
    const bool weighted = b.w > 0.0;
    const double total = weighted ? b.w : b.n;
    const Sum3 alb = weighted ? b.wAlbedo : b.uAlbedo;
    const Sum3 em = weighted ? b.wEmission : b.uEmission;
    const Sum3 nrm = weighted ? b.wNormal : b.uNormal;
    r.albedo = packLodAlbedo(vec3{static_cast<float>(alb.x / total),
                                  static_cast<float>(alb.y / total),
                                  static_cast<float>(alb.z / total)});
    r.emission = packRgb9e5(vec3{static_cast<float>(em.x / total),
                                 static_cast<float>(em.y / total),
                                 static_cast<float>(em.z / total)});
    const vec3 sum{static_cast<float>(nrm.x), static_cast<float>(nrm.y),
                   static_cast<float>(nrm.z)};
    uint32_t enc = 0;
    if (length(sum) >= 1e-6f)
        enc = encodeNormal(normalize(sum));
    r.normalMaterial = enc | (b.material << 16);
    return r;
}

// The sums of a child, as the parent's dominance choice needs them.
struct ChildSum {
    double w = 0.0;
    double n = 0.0;
    uint32_t material = 0;
};

void store(const Sum3& v, double (&a)[3]) {
    a[0] = v.x;
    a[1] = v.y;
    a[2] = v.z;
}
Sum3 load(const double (&a)[3]) {
    return Sum3{a[0], a[1], a[2]};
}

LodSums toSums(const Blend& b) {
    LodSums s;
    s.weight = b.w;
    s.count = b.n;
    store(b.wAlbedo, s.albedoW);
    store(b.wEmission, s.emissionW);
    store(b.wNormal, s.normalW);
    store(b.uAlbedo, s.albedo);
    store(b.uEmission, s.emission);
    store(b.uNormal, s.normal);
    s.material = static_cast<uint16_t>(b.material);
    return s;
}

Blend fromSums(const LodSums& s) {
    Blend b;
    b.w = s.weight;
    b.n = s.count;
    b.wAlbedo = load(s.albedoW);
    b.wEmission = load(s.emissionW);
    b.wNormal = load(s.normalW);
    b.uAlbedo = load(s.albedo);
    b.uEmission = load(s.emission);
    b.uNormal = load(s.normal);
    b.material = s.material;
    return b;
}

// Bit i of collapsed / exposed for child i of a level >= 2 node, from the child's lod entry.
void addChildBits(const NodeLod& child, uint32_t i, uint64_t& collapsed, uint64_t& exposed) {
    if (std::popcount(child.groups) >= 4)
        collapsed |= uint64_t(1) << i;
    if (child.exposed() != 0)
        exposed |= uint64_t(1) << i;
}

// Dominant child of each group of a level >= 2 node: the largest U (U = W when the group's
// W > 0), ties to the lowest index. kid[i] is set for every set bit i of mask.
void chooseDominantChildren(uint64_t mask, const std::array<ChildSum, 64>& kid,
                            std::array<Blend, 8>& groupBlend) {
    for (uint32_t g = 0; g < 8; ++g) {
        Blend& gb = groupBlend[g];
        if (gb.n == 0.0)
            continue;
        const bool weighted = gb.w > 0.0;
        Dominant dom;
        for (uint32_t i = 0; i < 64; ++i) {
            if (((mask >> i) & 1u) == 0 || childGroup(i) != g)
                continue;
            dom.offer(weighted ? kid[i].w : kid[i].n, kid[i].material);
        }
        gb.material = dom.material;
    }
}

// The bottom-up LOD build over one view (lod.hpp). Nodes are built in post-order: a node's
// children first, then its own groups, cell and records. Each call returns the node cell's
// blend.
struct Builder {
    TreeView tree;
    std::span<const LodMaterial> materials;
    std::span<NodeLod> lod;
    std::vector<LodRecord>& records;
    const LodBorder* border = nullptr;

    Blend build(uint32_t node, uint32_t level, ivec3 origin);
    // Sets lod[node] from its collapsed and exposed bits and its group blends (whose materials
    // are already chosen), appends its records and returns its cell blend.
    Blend finish(uint32_t node, uint64_t collapsed, uint64_t exposed,
                 const std::array<Blend, 8>& groupBlend);
};

Blend Builder::build(uint32_t node, uint32_t level, ivec3 origin) {
    const Node& n = tree.nodes[node];
    const uint64_t mask = n.mask();
    uint64_t collapsed = 0;
    uint64_t exposed = 0;
    std::array<Blend, 8> groupBlend{};

    if (level == 1) {
        std::array<uint64_t, 6> faces{};
        emptyFaces(tree, border, origin, mask, faces);
        collapsed = mask; // a voxel is solid as itself
        uint8_t w[64] = {};
        for (const uint64_t f : faces) {
            exposed |= f;
            for (uint64_t bits = f; bits != 0; bits &= bits - 1)
                ++w[std::countr_zero(bits)];
        }
        for (uint32_t i = 0; i < 64; ++i) {
            if (((mask >> i) & 1u) == 0)
                continue;
            const VoxelAttr a = tree.attrs[n.childBase + rankBelow(mask, i)];
            groupBlend[childGroup(i)] += voxelBlend(materials, a, w[i]);
        }
        // Dominant voxel of each group: the largest u_v (u_v = w_v when the group's W > 0).
        for (uint32_t g = 0; g < 8; ++g) {
            Blend& gb = groupBlend[g];
            if (gb.n == 0.0)
                continue;
            const bool weighted = gb.w > 0.0;
            Dominant dom;
            for (uint32_t i = 0; i < 64; ++i) {
                if (((mask >> i) & 1u) == 0 || childGroup(i) != g)
                    continue;
                const VoxelAttr a = tree.attrs[n.childBase + rankBelow(mask, i)];
                dom.offer(weighted ? w[i] : 1.0, a.material);
            }
            gb.material = dom.material;
        }
    } else {
        const int32_t sc = levelSize(level - 1);
        std::array<ChildSum, 64> kid{};
        for (uint32_t i = 0; i < 64; ++i) {
            if (((mask >> i) & 1u) == 0)
                continue;
            const uint32_t slot = n.childBase + rankBelow(mask, i);
            const Blend c = build(slot, level - 1, origin + childCoord(i) * sc);
            kid[i] = ChildSum{c.w, c.n, c.material};
            addChildBits(lod[slot], i, collapsed, exposed);
            groupBlend[childGroup(i)] += c;
        }
        chooseDominantChildren(mask, kid, groupBlend);
    }
    return finish(node, collapsed, exposed, groupBlend);
}

Blend Builder::finish(uint32_t node, uint64_t collapsed, uint64_t exposed,
                      const std::array<Blend, 8>& groupBlend) {
    uint32_t groups = 0;
    for (uint32_t g = 0; g < 8; ++g) {
        if (std::popcount(collapsed & groupChildMask(g)) >= 4)
            groups |= 1u << g;
    }

    // The node cell: the sum of its groups; dominant group: the largest U (U = W when the
    // node's W > 0).
    Blend cell;
    for (uint32_t g = 0; g < 8; ++g)
        cell += groupBlend[g];
    if (cell.n > 0.0) {
        const bool weighted = cell.w > 0.0;
        Dominant dom;
        for (uint32_t g = 0; g < 8; ++g)
            dom.offer(weighted ? groupBlend[g].w : groupBlend[g].n, groupBlend[g].material);
        cell.material = dom.material;
    }

    // Records (lod.hpp, "Records"): this node's cell, then one per set group bit, in order.
    NodeLod& ln = lod[node];
    ln.setCollapsed(collapsed);
    ln.setExposed(exposed);
    ln.groups = groups;
    ln.recordBase = static_cast<uint32_t>(records.size());
    records.push_back(recordOf(cell));
    for (uint32_t g = 0; g < 8; ++g) {
        if (((groups >> g) & 1u) != 0)
            records.push_back(recordOf(groupBlend[g]));
    }
    return cell;
}

// round(clamp(c, 0, 1) * scale); NaN counts as 0.
uint32_t quantise(float c, float scale) {
    const float x = c > 0.0f ? (c < 1.0f ? c : 1.0f) : 0.0f;
    return static_cast<uint32_t>(std::floor(x * scale + 0.5f));
}

// Emission clamp of RGB9E5 (lod.hpp): [0, 65408]; NaN counts as 0.
float clampEmission(float c) {
    return c > 0.0f ? (c < 65408.0f ? c : 65408.0f) : 0.0f;
}

} // namespace

uint32_t packLodAlbedo(vec3 c) {
    return quantise(c.x, 1023.0f) | (quantise(c.y, 1023.0f) << 10) |
           (quantise(c.z, 1023.0f) << 20);
}

vec3 unpackLodAlbedo(uint32_t p) {
    return vec3{static_cast<float>(p & 1023u) / 1023.0f,
                static_cast<float>((p >> 10) & 1023u) / 1023.0f,
                static_cast<float>((p >> 20) & 1023u) / 1023.0f};
}

uint32_t packRgb9e5(vec3 c) {
    const float x[3] = {clampEmission(c.x), clampEmission(c.y), clampEmission(c.z)};
    const float maxc = std::max({x[0], x[1], x[2]});
    int e = 0;
    if (maxc > 0.0f)
        e = std::max(-16, std::ilogb(maxc)) + 16;
    float d = std::ldexp(1.0f, e - 24);
    if (std::floor(maxc / d + 0.5f) == 512.0f) {
        e += 1;
        d *= 2.0f;
    }
    uint32_t m[3];
    for (int k = 0; k < 3; ++k)
        m[k] = static_cast<uint32_t>(std::floor(x[k] / d + 0.5f));
    return m[0] | (m[1] << 9) | (m[2] << 18) | (static_cast<uint32_t>(e) << 27);
}

vec3 unpackRgb9e5(uint32_t p) {
    const float s = std::ldexp(1.0f, static_cast<int>(p >> 27) - 24);
    return vec3{static_cast<float>(p & 511u) * s, static_cast<float>((p >> 9) & 511u) * s,
                static_cast<float>((p >> 18) & 511u) * s};
}

LodBuilder::LodBuilder(std::span<const LodMaterial> materials) : m_materials(materials) {}

LodSums LodBuilder::subtree(TreeView view, uint32_t root, uint32_t level, ivec3 rootMin,
                            std::span<NodeLod> lod, std::vector<LodRecord>& records,
                            const LodBorder* border) const {
    TV_ASSERT(root < view.nodes.size(), "subtree root %u of %zu nodes", root,
              view.nodes.size());
    TV_ASSERT(lod.size() == view.nodes.size(), "lod has %zu entries for %zu nodes", lod.size(),
              view.nodes.size());
    TV_ASSERT(level >= 1, "subtree level 0");
    Builder builder{view, m_materials, lod, records, border};
    return toSums(builder.build(root, level, rootMin));
}

LodSums LodBuilder::node(TreeView view, uint32_t nodeIndex, uint32_t level,
                         std::span<const LodSums> childSums, std::span<NodeLod> lod,
                         std::vector<LodRecord>& records) const {
    TV_ASSERT(level >= 2, "LodBuilder::node at level %u (leaves: use subtree)", level);
    TV_ASSERT(nodeIndex < view.nodes.size(), "node %u of %zu nodes", nodeIndex,
              view.nodes.size());
    TV_ASSERT(lod.size() == view.nodes.size(), "lod has %zu entries for %zu nodes", lod.size(),
              view.nodes.size());
    const Node& n = view.nodes[nodeIndex];
    const uint64_t mask = n.mask();
    TV_ASSERT(childSums.size() == static_cast<size_t>(std::popcount(mask)),
              "%zu child sums for %d children", childSums.size(), std::popcount(mask));
    std::array<ChildSum, 64> kid{};
    std::array<Blend, 8> groupBlend{};
    uint64_t collapsed = 0;
    uint64_t exposed = 0;
    uint32_t k = 0;
    for (uint32_t i = 0; i < 64; ++i) {
        if (((mask >> i) & 1u) == 0)
            continue;
        const uint32_t slot = n.childBase + rankBelow(mask, i);
        const Blend c = fromSums(childSums[k++]);
        kid[i] = ChildSum{c.w, c.n, c.material};
        addChildBits(lod[slot], i, collapsed, exposed);
        groupBlend[childGroup(i)] += c;
    }
    chooseDominantChildren(mask, kid, groupBlend);
    Builder builder{view, m_materials, lod, records};
    return toSums(builder.finish(nodeIndex, collapsed, exposed, groupBlend));
}

LodData buildLod(TreeView tree, std::span<const LodMaterial> materials) {
    LodData data;
    data.nodes.resize(tree.nodes.size());
    if (!data.nodes.empty())
        LodBuilder(materials).subtree(tree, 0, tree.rootLevel, ivec3{0, 0, 0}, data.nodes,
                                      data.records);
    if (data.records.empty())
        data.records.push_back(LodRecord{});
    return data;
}

uint32_t lodGroupRecord(const NodeLod& n, uint32_t g) {
    return n.recordBase + 1 + static_cast<uint32_t>(std::popcount(n.groups & ((1u << g) - 1u)));
}

VoxelAttr lodRecordAttr(const LodRecord& r) {
    return VoxelAttr{static_cast<uint16_t>(r.normalMaterial >> 16),
                     static_cast<uint16_t>(r.normalMaterial & 0xFFFFu)};
}

float lodScale(float bias, float tanHalfFovY, uint32_t renderHeight) {
    if (renderHeight == 0)
        return 0.0f; // no meaningful scale: off
    return (bias * (2.0f * tanHalfFovY)) / static_cast<float>(renderHeight);
}

bool lodIsLeaf(const LodView& view, ivec3 cellMin, int32_t size) {
    if (!view.enabled())
        return false;
    // Detail floor (lod.hpp): every cell of at most minCell voxels is a leaf, whatever the
    // distance (the descent stops at the first cell of minCell or less). Integer comparison, so
    // the GPU's identical test agrees exactly.
    if (view.minCell > 1 && size <= view.minCell)
        return true;
    // scale <= 0 never makes a leaf by distance (lod.hpp; the GPU rule has the same test).
    if (!(view.scale > 0.0f))
        return false;
    const float s = static_cast<float>(size);
    const float cx = static_cast<float>(cellMin.x) + 0.5f * s;
    const float cy = static_cast<float>(cellMin.y) + 0.5f * s;
    const float cz = static_cast<float>(cellMin.z) + 0.5f * s;
    const float dx = cx - view.camera.x;
    const float dy = cy - view.camera.y;
    const float dz = cz - view.camera.z;
    const float dist2 = (dx * dx + dy * dy) + dz * dz;
    return dist2 * (view.scale * view.scale) >= s * s;
}

LodCell lodQuery(TreeView tree, const LodView* view, ivec3 v) {
    const bool on = view != nullptr && view->enabled();
    // Truncated nodes (lod.hpp, "Truncation") need the LOD nodes whether or not LOD is on.
    const bool haveNodes = view != nullptr && !view->nodes.empty();
    if (haveNodes)
        TV_ASSERT(view->nodes.size() == tree.nodes.size(),
                  "stale LodView: %zu entries for a tree of %zu nodes", view->nodes.size(),
                  tree.nodes.size());
    const std::span<const Node> nodes = tree.nodes;
    const std::span<const VoxelAttr> attrs = tree.attrs;

    // The attribute of a LOD cell on `record` (lodRecordAttr; {} without records).
    auto recordAttr = [view](uint32_t record) {
        if (view->records.empty())
            return VoxelAttr{};
        TV_ASSERT(record < view->records.size(), "LOD record %u out of %zu", record,
                  view->records.size());
        return lodRecordAttr(view->records[record]);
    };

    LodCell out;
    uint32_t node = 0;
    uint32_t level = tree.rootLevel;
    for (;;) {
        const Node& n = nodes[node];
        const uint64_t mask = n.mask();
        const int shift = 2 * (static_cast<int>(level) - 1);
        const ivec3 local{(v.x >> shift) & 3, (v.y >> shift) & 3, (v.z >> shift) & 3};
        const uint32_t i = childIndex(local);
        const int32_t sc = levelSize(level - 1);

        // Truncation: a truncated node's groups are its cells, whatever the camera.
        if (isTruncated(n)) {
            TV_ASSERT(haveNodes, "truncated node %u reached without LOD nodes", node);
            const int32_t gSize = 2 * sc;
            const uint32_t g = childGroup(i);
            out.cellMin = ivec3{v.x & ~(gSize - 1), v.y & ~(gSize - 1), v.z & ~(gSize - 1)};
            out.level = 2 * level - 1;
            if (((view->nodes[node].groups >> g) & 1u) != 0) {
                out.solid = true;
                out.record = lodGroupRecord(view->nodes[node], g);
                out.attr = recordAttr(out.record);
            }
            return out;
        }

        // Step 1: the group of v.
        if (on) {
            const int32_t gSize = 2 * sc;
            const ivec3 gMin{v.x & ~(gSize - 1), v.y & ~(gSize - 1), v.z & ~(gSize - 1)};
            if (lodIsLeaf(*view, gMin, gSize)) {
                const uint32_t g = childGroup(i);
                out.cellMin = gMin;
                out.level = 2 * level - 1;
                if (((view->nodes[node].groups >> g) & 1u) != 0) {
                    out.solid = true;
                    out.record = lodGroupRecord(view->nodes[node], g);
                    out.attr = recordAttr(out.record);
                }
                return out;
            }
        }

        const bool set = ((mask >> i) & 1u) != 0;
        const ivec3 childMin{v.x & ~(sc - 1), v.y & ~(sc - 1), v.z & ~(sc - 1)};

        // Step 2: level 1, the child is a voxel.
        if (level == 1) {
            out.cellMin = childMin;
            out.level = 0;
            if (set) {
                out.solid = true;
                out.attr = attrs[n.childBase + rankBelow(mask, i)];
            }
            return out;
        }

        // Step 3: the child cell is a leaf.
        if (on && lodIsLeaf(*view, childMin, sc)) {
            out.cellMin = childMin;
            out.level = 2 * level - 2;
            if (set && ((view->nodes[node].collapsed() >> i) & 1u) != 0) {
                const uint32_t slot = n.childBase + rankBelow(mask, i);
                out.solid = true;
                out.record = view->nodes[slot].recordBase;
                out.attr = recordAttr(out.record);
            }
            return out;
        }

        // Step 4: empty child, or descend.
        if (!set) {
            out.cellMin = childMin;
            out.level = 2 * level - 2;
            return out;
        }
        node = n.childBase + rankBelow(mask, i);
        --level;
    }
}

} // namespace tv::voxel
