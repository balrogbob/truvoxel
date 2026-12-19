#include "content/vox.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <string_view>
#include <system_error>

#include "voxel/format.hpp"
#include "voxel/tree.hpp"

namespace tv::content {
namespace {

// MagicaVoxel default palette (MagicaVoxel-file-format-vox.txt, section 8), copied verbatim.
// Entry i is colour index i. Each word is read little-endian as RGBA bytes: low byte = R.
constexpr uint32_t kDefaultPalette[256] = {
    0x00000000, 0xffffffff, 0xffccffff, 0xff99ffff, 0xff66ffff, 0xff33ffff, 0xff00ffff, 0xffffccff,
    0xffccccff, 0xff99ccff, 0xff66ccff, 0xff33ccff, 0xff00ccff, 0xffff99ff, 0xffcc99ff, 0xff9999ff,
    0xff6699ff, 0xff3399ff, 0xff0099ff, 0xffff66ff, 0xffcc66ff, 0xff9966ff, 0xff6666ff, 0xff3366ff,
    0xff0066ff, 0xffff33ff, 0xffcc33ff, 0xff9933ff, 0xff6633ff, 0xff3333ff, 0xff0033ff, 0xffff00ff,
    0xffcc00ff, 0xff9900ff, 0xff6600ff, 0xff3300ff, 0xff0000ff, 0xffffffcc, 0xffccffcc, 0xff99ffcc,
    0xff66ffcc, 0xff33ffcc, 0xff00ffcc, 0xffffcccc, 0xffcccccc, 0xff99cccc, 0xff66cccc, 0xff33cccc,
    0xff00cccc, 0xffff99cc, 0xffcc99cc, 0xff9999cc, 0xff6699cc, 0xff3399cc, 0xff0099cc, 0xffff66cc,
    0xffcc66cc, 0xff9966cc, 0xff6666cc, 0xff3366cc, 0xff0066cc, 0xffff33cc, 0xffcc33cc, 0xff9933cc,
    0xff6633cc, 0xff3333cc, 0xff0033cc, 0xffff00cc, 0xffcc00cc, 0xff9900cc, 0xff6600cc, 0xff3300cc,
    0xff0000cc, 0xffffff99, 0xffccff99, 0xff99ff99, 0xff66ff99, 0xff33ff99, 0xff00ff99, 0xffffcc99,
    0xffcccc99, 0xff99cc99, 0xff66cc99, 0xff33cc99, 0xff00cc99, 0xffff9999, 0xffcc9999, 0xff999999,
    0xff669999, 0xff339999, 0xff009999, 0xffff6699, 0xffcc6699, 0xff996699, 0xff666699, 0xff336699,
    0xff006699, 0xffff3399, 0xffcc3399, 0xff993399, 0xff663399, 0xff333399, 0xff003399, 0xffff0099,
    0xffcc0099, 0xff990099, 0xff660099, 0xff330099, 0xff000099, 0xffffff66, 0xffccff66, 0xff99ff66,
    0xff66ff66, 0xff33ff66, 0xff00ff66, 0xffffcc66, 0xffcccc66, 0xff99cc66, 0xff66cc66, 0xff33cc66,
    0xff00cc66, 0xffff9966, 0xffcc9966, 0xff999966, 0xff669966, 0xff339966, 0xff009966, 0xffff6666,
    0xffcc6666, 0xff996666, 0xff666666, 0xff336666, 0xff006666, 0xffff3366, 0xffcc3366, 0xff993366,
    0xff663366, 0xff333366, 0xff003366, 0xffff0066, 0xffcc0066, 0xff990066, 0xff660066, 0xff330066,
    0xff000066, 0xffffff33, 0xffccff33, 0xff99ff33, 0xff66ff33, 0xff33ff33, 0xff00ff33, 0xffffcc33,
    0xffcccc33, 0xff99cc33, 0xff66cc33, 0xff33cc33, 0xff00cc33, 0xffff9933, 0xffcc9933, 0xff999933,
    0xff669933, 0xff339933, 0xff009933, 0xffff6633, 0xffcc6633, 0xff996633, 0xff666633, 0xff336633,
    0xff006633, 0xffff3333, 0xffcc3333, 0xff993333, 0xff663333, 0xff333333, 0xff003333, 0xffff0033,
    0xffcc0033, 0xff990033, 0xff660033, 0xff330033, 0xff000033, 0xffffff00, 0xffccff00, 0xff99ff00,
    0xff66ff00, 0xff33ff00, 0xff00ff00, 0xffffcc00, 0xffcccc00, 0xff99cc00, 0xff66cc00, 0xff33cc00,
    0xff00cc00, 0xffff9900, 0xffcc9900, 0xff999900, 0xff669900, 0xff339900, 0xff009900, 0xffff6600,
    0xffcc6600, 0xff996600, 0xff666600, 0xff336600, 0xff006600, 0xffff3300, 0xffcc3300, 0xff993300,
    0xff663300, 0xff333300, 0xff003300, 0xffff0000, 0xffcc0000, 0xff990000, 0xff660000, 0xff330000,
    0xff0000ee, 0xff0000dd, 0xff0000bb, 0xff0000aa, 0xff000088, 0xff000077, 0xff000055, 0xff000044,
    0xff000022, 0xff000011, 0xff00ee00, 0xff00dd00, 0xff00bb00, 0xff00aa00, 0xff008800, 0xff007700,
    0xff005500, 0xff004400, 0xff002200, 0xff001100, 0xffee0000, 0xffdd0000, 0xffbb0000, 0xffaa0000,
    0xff880000, 0xff770000, 0xff550000, 0xff440000, 0xff220000, 0xff110000, 0xffeeeeee, 0xffdddddd,
    0xffbbbbbb, 0xffaaaaaa, 0xff888888, 0xff777777, 0xff555555, 0xff444444, 0xff222222, 0xff111111,
};

constexpr int kMaxModelSize = 2048;
constexpr int kMaxSceneDepth = 256;
constexpr size_t kMaxNameBytes = 256;

// Clamps a parsed value into [lo, hi]; non-finite values take the fallback.
float sanitize(float v, float lo, float hi, float fallback) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}

using Dict = std::vector<std::pair<std::string, std::string>>;

const std::string* findKey(const Dict& d, std::string_view key) {
    for (const auto& kv : d)
        if (kv.first == key) return &kv.second;
    return nullptr;
}

uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

int32_t i32(const uint8_t* p) { return static_cast<int32_t>(u32(p)); }

// Full-string integer parse (invalid text or trailing characters: false).
bool parseInt(std::string_view s, int64_t& out) {
    int64_t v = 0;
    const char* first = s.data();
    const char* last = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(first, last, v);
    if (ec != std::errc() || ptr != last || first == last) return false;
    out = v;
    return true;
}

// Full-string finite float parse.
bool parseFloat(std::string_view s, float& out) {
    float v = 0.0f;
    const char* first = s.data();
    const char* last = s.data() + s.size();
    auto [ptr, ec] = std::from_chars(first, last, v);
    if (ec != std::errc() || ptr != last || first == last || !std::isfinite(v)) return false;
    out = v;
    return true;
}

struct Mat3 {
    int32_t m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

Mat3 mul(const Mat3& a, const Mat3& b) {
    Mat3 r;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            int32_t s = 0;
            for (int k = 0; k < 3; ++k) s += a.m[i][k] * b.m[k][j];
            r.m[i][j] = s;
        }
    return r;
}

// R * v in 64-bit (translations are bounded, so the sums cannot overflow).
void mulVec(const Mat3& r, int64_t x, int64_t y, int64_t z, int64_t out[3]) {
    const int64_t v[3] = {x, y, z};
    for (int i = 0; i < 3; ++i)
        out[i] = int64_t(r.m[i][0]) * v[0] + int64_t(r.m[i][1]) * v[1] + int64_t(r.m[i][2]) * v[2];
}

// Rotation byte _r (spec section (c)): bits 0-1 / 2-3 = column of the non-zero entry of rows 0
// and 1, bits 4 / 5 / 6 = sign of rows 0 / 1 / 2 (1 = negative); row 2 takes the remaining column.
bool decodeRotation(int64_t byte, Mat3& out) {
    if (byte < 0 || byte > 255) return false;
    const int r = static_cast<int>(byte);
    const int c0 = r & 3, c1 = (r >> 2) & 3;
    if (c0 == 3 || c1 == 3 || c0 == c1) return false;
    const int c2 = 3 - c0 - c1;
    Mat3 m;
    for (auto& row : m.m)
        for (int32_t& e : row) e = 0;
    m.m[0][c0] = (r & (1 << 4)) ? -1 : 1;
    m.m[1][c1] = (r & (1 << 5)) ? -1 : 1;
    m.m[2][c2] = (r & (1 << 6)) ? -1 : 1;
    out = m;
    return true;
}

// Integers "x y z" (single or repeated spaces between them).
bool parseTriple(std::string_view s, int64_t out[3]) {
    size_t p = 0;
    for (int i = 0; i < 3; ++i) {
        while (p < s.size() && s[p] == ' ') ++p;
        const size_t start = p;
        if (p < s.size() && s[p] == '-') ++p;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') ++p;
        if (!parseInt(s.substr(start, p - start), out[i])) return false;
    }
    while (p < s.size() && s[p] == ' ') ++p;
    return p == s.size();
}

struct Frame {
    Mat3 rot;
    int64_t t[3] = {0, 0, 0};
};

struct Node {
    enum class Kind { Transform, Group, Shape };
    Kind kind = Kind::Transform;
    Dict attrs;
    int32_t child = -1;   // Transform: child node id
    int32_t layer = -1;   // Transform: layer id
    std::vector<Frame> frames; // Transform: frame 0 is used
    std::vector<int32_t> children; // Group
    std::vector<int32_t> models;   // Shape: model ids (first is used)
    bool onPath = false;           // set while the walk is inside this node (cycle check)
};

class Parser {
public:
    Parser(std::span<const uint8_t> bytes, VoxFile& out, std::string& err)
        : m_bytes(bytes), m_out(out), m_err(err) {}

    bool run() {
        if (m_bytes.size() < 8 + 12) return fail("file too short");
        const uint8_t* b = m_bytes.data();
        if (std::memcmp(b, "VOX ", 4) != 0) return fail("bad magic (expected 'VOX ')");
        m_out.version = i32(b + 4);
        if (std::memcmp(b + 8, "MAIN", 4) != 0) return fail("missing MAIN chunk");
        const size_t n = u32(b + 12), mChildren = u32(b + 16);
        const size_t contentBegin = 20;
        if (n > m_bytes.size() - contentBegin) return fail("MAIN content overruns the file");
        const size_t childBegin = contentBegin + n;
        if (mChildren > m_bytes.size() - childBegin) return fail("MAIN children overrun the file");
        if (!chunks(childBegin, childBegin + mChildren, 0)) return false;
        return finish();
    }

private:
    bool fail(const char* msg) {
        if (m_err.empty()) m_err = std::string("vox: ") + msg;
        return false;
    }

    bool readI32(size_t& p, size_t end, int32_t& v) {
        if (p > end || end - p < 4) return fail("value overruns its chunk");
        v = i32(m_bytes.data() + p);
        p += 4;
        return true;
    }

    bool readString(size_t& p, size_t end, std::string& s) {
        int32_t len = 0;
        if (!readI32(p, end, len)) return false;
        if (len < 0 || size_t(len) > end - p) return fail("string overruns its chunk");
        s.assign(reinterpret_cast<const char*>(m_bytes.data() + p), size_t(len));
        p += size_t(len);
        return true;
    }

    bool readDict(size_t& p, size_t end, Dict& d) {
        int32_t count = 0;
        if (!readI32(p, end, count)) return false;
        if (count < 0) return fail("negative DICT count");
        d.clear();
        for (int32_t i = 0; i < count; ++i) {
            std::string key, value;
            if (!readString(p, end, key) || !readString(p, end, value)) return false;
            d.emplace_back(std::move(key), std::move(value));
        }
        return true;
    }

    bool chunks(size_t begin, size_t end, int depth) {
        if (depth > 16) return fail("chunks nested too deeply");
        size_t p = begin;
        while (p < end) {
            if (end - p < 12) return fail("chunk header overruns its parent");
            const uint8_t* h = m_bytes.data() + p;
            const size_t n = u32(h + 4), m = u32(h + 8);
            const size_t contentBegin = p + 12;
            if (n > end - contentBegin) return fail("chunk content overruns its parent");
            const size_t childBegin = contentBegin + n;
            if (m > end - childBegin) return fail("chunk children overrun their parent");
            const size_t childEnd = childBegin + m;
            if (!chunk(std::string_view(reinterpret_cast<const char*>(h), 4), contentBegin, contentBegin + n))
                return false;
            if (m > 0 && !chunks(childBegin, childEnd, depth + 1)) return false;
            p = childEnd;
        }
        return true;
    }

    bool chunk(std::string_view id, size_t b, size_t e) {
        if (id == "SIZE") return sizeChunk(b, e);
        if (id == "XYZI") return voxelChunk(b, e);
        if (id == "RGBA") return paletteChunk(b, e);
        if (id == "MATL") return materialChunk(b, e);
        if (id == "nTRN") return transformChunk(b, e);
        if (id == "nGRP") return groupChunk(b, e);
        if (id == "nSHP") return shapeChunk(b, e);
        if (id == "LAYR") return layerChunk(b, e);
        return true; // rOBJ, rCAM, NOTE, IMAP, PACK, unknown chunks
    }

    bool sizeChunk(size_t p, size_t e) {
        if (m_pendingSize) return fail("SIZE without a following XYZI");
        int32_t s[3];
        for (int32_t& v : s)
            if (!readI32(p, e, v)) return false;
        for (int32_t v : s)
            if (v < 1 || v > kMaxModelSize) return fail("model SIZE outside 1..2048");
        m_pendingSize = ivec3(s[0], s[1], s[2]);
        return true;
    }

    bool voxelChunk(size_t p, size_t e) {
        if (!m_pendingSize) return fail("XYZI without a SIZE");
        int32_t count = 0;
        if (!readI32(p, e, count)) return false;
        if (count < 0 || size_t(count) > (e - p) / 4) return fail("XYZI count overruns its chunk");
        VoxModel model;
        model.size = *m_pendingSize;
        m_pendingSize.reset();
        model.voxels.reserve(size_t(count));
        for (int32_t i = 0; i < count; ++i, p += 4) {
            const uint8_t* v = m_bytes.data() + p;
            if (v[0] >= model.size.x || v[1] >= model.size.y || v[2] >= model.size.z || v[3] == 0) {
                ++m_out.skipped;
                continue;
            }
            model.voxels.push_back({v[0], v[1], v[2], v[3]});
        }
        m_out.models.push_back(std::move(model));
        return true;
    }

    bool paletteChunk(size_t b, size_t e) {
        if (e - b < 256 * 4) return fail("RGBA chunk shorter than 256 entries");
        for (int k = 0; k < 255; ++k) {
            const uint8_t* c = m_bytes.data() + b + 4 * size_t(k);
            m_out.palette[size_t(k) + 1] = {c[0], c[1], c[2], c[3]};
        }
        m_sawPalette = true;
        return true;
    }

    bool materialChunk(size_t p, size_t e) {
        int32_t id = 0;
        if (!readI32(p, e, id)) return false;
        Dict d;
        if (!readDict(p, e, d)) return false;
        if (id < 1 || id > 255) return true;
        VoxMaterial mat;
        if (const std::string* t = findKey(d, "_type")) {
            if (*t == "_metal") mat.type = VoxMaterialType::Metal;
            else if (*t == "_glass") mat.type = VoxMaterialType::Glass;
            else if (*t == "_emit") mat.type = VoxMaterialType::Emit;
            else if (*t == "_blend") mat.type = VoxMaterialType::Blend;
            else if (*t == "_media") mat.type = VoxMaterialType::Media;
            else mat.type = VoxMaterialType::Diffuse;
        }
        // Invalid or non-finite numbers keep the default; the rest is clamped (vox.hpp).
        float v = 0.0f;
        if (const std::string* s = findKey(d, "_rough"); s && parseFloat(*s, v)) mat.rough = sanitize(v, 0.0f, 1.0f, 1.0f);
        if (const std::string* s = findKey(d, "_metal"); s && parseFloat(*s, v)) mat.metal = sanitize(v, 0.0f, 1.0f, 0.0f);
        if (const std::string* s = findKey(d, "_ior"); s && parseFloat(*s, v))
            mat.ior = sanitize(1.0f + v, 1.0f, 4.0f, 1.5f);
        if (const std::string* s = findKey(d, "_trans"); s && parseFloat(*s, v)) mat.trans = sanitize(v, 0.0f, 1.0f, 0.0f);
        if (const std::string* s = findKey(d, "_emit"); s && parseFloat(*s, v)) mat.emit = sanitize(v, 0.0f, 1000.0f, 0.0f);
        if (const std::string* s = findKey(d, "_flux"); s && parseFloat(*s, v)) mat.flux = sanitize(v, -8.0f, 8.0f, 0.0f);
        m_out.materials[size_t(id)] = mat;
        return true;
    }

    bool claimId(int32_t id) {
        if (id < 0) return fail("negative node id");
        if (m_nodes.contains(id)) return fail("duplicate node id");
        return true;
    }

    bool transformChunk(size_t p, size_t e) {
        int32_t id = 0;
        if (!readI32(p, e, id) || !claimId(id)) return false;
        Node node;
        node.kind = Node::Kind::Transform;
        if (!readDict(p, e, node.attrs)) return false;
        for (auto& kv : node.attrs)
            if (kv.first == "_name" && kv.second.size() > kMaxNameBytes) kv.second.resize(kMaxNameBytes);
        int32_t reserved = 0, frames = 0;
        if (!readI32(p, e, node.child) || !readI32(p, e, reserved) || !readI32(p, e, node.layer) ||
            !readI32(p, e, frames))
            return false;
        if (frames < 1) return fail("nTRN with no frames");
        for (int32_t f = 0; f < frames; ++f) {
            Dict fd;
            if (!readDict(p, e, fd)) return false;
            Frame frame;
            if (const std::string* r = findKey(fd, "_r")) {
                int64_t byte = 0;
                if (!parseInt(*r, byte) || !decodeRotation(byte, frame.rot)) return fail("bad rotation byte _r");
            }
            if (const std::string* t = findKey(fd, "_t")) {
                if (!parseTriple(*t, frame.t)) return fail("bad translation _t");
                for (int64_t c : frame.t)
                    if (c > kVoxMaxTranslation || c < -kVoxMaxTranslation)
                        return fail("translation _t out of range");
            }
            if (f == 0) node.frames.push_back(frame);
        }
        m_nodes.emplace(id, std::move(node));
        m_sawTransform = true;
        return true;
    }

    bool groupChunk(size_t p, size_t e) {
        int32_t id = 0;
        if (!readI32(p, e, id) || !claimId(id)) return false;
        Node node;
        node.kind = Node::Kind::Group;
        if (!readDict(p, e, node.attrs)) return false;
        int32_t count = 0;
        if (!readI32(p, e, count)) return false;
        if (count < 0 || size_t(count) > (e - p) / 4) return fail("nGRP child count overruns its chunk");
        for (int32_t i = 0; i < count; ++i) {
            int32_t child = 0;
            if (!readI32(p, e, child)) return false;
            node.children.push_back(child);
        }
        m_nodes.emplace(id, std::move(node));
        return true;
    }

    bool shapeChunk(size_t p, size_t e) {
        int32_t id = 0;
        if (!readI32(p, e, id) || !claimId(id)) return false;
        Node node;
        node.kind = Node::Kind::Shape;
        if (!readDict(p, e, node.attrs)) return false;
        int32_t count = 0;
        if (!readI32(p, e, count)) return false;
        if (count < 1) return fail("nSHP with no models");
        for (int32_t i = 0; i < count; ++i) {
            int32_t model = 0;
            Dict md;
            if (!readI32(p, e, model) || !readDict(p, e, md)) return false;
            node.models.push_back(model);
        }
        m_nodes.emplace(id, std::move(node));
        return true;
    }

    bool layerChunk(size_t p, size_t e) {
        int32_t id = 0, reserved = 0;
        if (!readI32(p, e, id)) return false;
        Dict d;
        if (!readDict(p, e, d) || !readI32(p, e, reserved)) return false;
        const std::string* hidden = findKey(d, "_hidden");
        m_hiddenLayers[id] = hidden && *hidden == "1";
        return true;
    }

    bool layerHidden(int32_t layer) const {
        auto it = m_hiddenLayers.find(layer);
        return it != m_hiddenLayers.end() && it->second;
    }

    bool addInstance(int32_t model, const Mat3& r, const int64_t t[3], const std::string& name) {
        if (m_out.instances.size() >= kVoxMaxInstances) return fail("too many instances");
        if (model < 0 || size_t(model) >= m_out.models.size()) return fail("SHP model id out of range");
        const uint64_t voxels = m_out.models[size_t(model)].voxels.size();
        if (voxels > kVoxMaxInstanceVoxels - m_instanceVoxels) return fail("instances have too many voxels");
        m_instanceVoxels += voxels;
        VoxInstance inst;
        inst.model = model;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) inst.rotation[i][j] = r.m[i][j];
        for (int i = 0; i < 3; ++i) {
            if (t[i] > kVoxMaxTranslation || t[i] < -kVoxMaxTranslation) return fail("translation out of range");
        }
        inst.translation = ivec3(int32_t(t[0]), int32_t(t[1]), int32_t(t[2]));
        // Names are cut to kMaxNameBytes (a copy of at most that many bytes per instance).
        inst.name = name.size() > kMaxNameBytes ? name.substr(0, kMaxNameBytes) : name;
        m_out.instances.push_back(std::move(inst));
        return true;
    }

    // (R, t) is the parent's accumulated transform; a transform node multiplies its own in.
    bool walk(int32_t id, const Mat3& r, const int64_t t[3], const std::string& name) {
        if (++m_visits > kVoxMaxSceneVisits) return fail("scene graph has too many node visits");
        if (m_depth >= kMaxSceneDepth) return fail("scene graph too deep");
        auto it = m_nodes.find(id);
        if (it == m_nodes.end()) return fail("missing scene graph node");
        Node& node = it->second;
        if (node.onPath) return fail("cycle in scene graph");
        node.onPath = true;
        ++m_depth;
        bool ok = true;
        switch (node.kind) {
        case Node::Kind::Transform: {
            const std::string* hid = findKey(node.attrs, "_hidden");
            const bool hidden = hid && *hid == "1";
            if (!hidden && !layerHidden(node.layer)) {
                const Frame& f = node.frames.front();
                Mat3 rn = mul(r, f.rot);
                int64_t tp[3];
                mulVec(r, f.t[0], f.t[1], f.t[2], tp);
                // Both addends are within the bound (parents are checked here), so no overflow.
                int64_t tn[3] = {tp[0] + t[0], tp[1] + t[1], tp[2] + t[2]};
                for (int64_t c : tn)
                    if (c > kVoxMaxTranslation || c < -kVoxMaxTranslation) return fail("accumulated translation out of range");
                const std::string* nm = findKey(node.attrs, "_name");
                ok = walk(node.child, rn, tn, nm ? *nm : name);
            }
            break;
        }
        case Node::Kind::Group:
            for (int32_t c : node.children) {
                if (!walk(c, r, t, name)) {
                    ok = false;
                    break;
                }
            }
            break;
        case Node::Kind::Shape:
            ok = addInstance(node.models.front(), r, t, name);
            break;
        }
        node.onPath = false;
        --m_depth;
        return ok;
    }

    bool finish() {
        if (m_pendingSize) return fail("SIZE without a following XYZI");
        if (!m_sawPalette) {
            // The table is indexed by colour index: palette[i] = table[i] (entry 0 is 0).
            for (size_t i = 0; i < 256; ++i) {
                const uint32_t w = kDefaultPalette[i];
                m_out.palette[i] = {uint8_t(w), uint8_t(w >> 8), uint8_t(w >> 16), uint8_t(w >> 24)};
            }
        }
        if (!m_sawTransform) {
            // Version 150 (no scene graph): each model keeps its own coordinates.
            for (size_t i = 0; i < m_out.models.size(); ++i) {
                const ivec3 s = m_out.models[i].size;
                const int64_t t[3] = {s.x / 2, s.y / 2, s.z / 2};
                if (!addInstance(int32_t(i), Mat3{}, t, std::string())) return false;
            }
            return true;
        }
        auto root = m_nodes.find(0);
        if (root == m_nodes.end()) return fail("missing root node 0");
        if (root->second.kind != Node::Kind::Transform) return fail("root node 0 is not a transform");
        const int64_t zero[3] = {0, 0, 0};
        return walk(0, Mat3{}, zero, std::string());
    }

    std::span<const uint8_t> m_bytes;
    VoxFile& m_out;
    std::string& m_err;
    std::optional<ivec3> m_pendingSize;
    bool m_sawPalette = false;
    bool m_sawTransform = false;
    uint64_t m_visits = 0;         // scene graph node visits (kVoxMaxSceneVisits)
    uint64_t m_instanceVoxels = 0; // sum of instance model voxel counts (kVoxMaxInstanceVoxels)
    std::map<int32_t, Node> m_nodes;
    std::map<int32_t, bool> m_hiddenLayers;
    int m_depth = 0;               // the walk's current depth (kMaxSceneDepth)
};

} // namespace

bool parseVox(std::span<const uint8_t> bytes, VoxFile& out, std::string* error) {
    VoxFile result;
    std::string err;
    Parser parser(bytes, result, err);
    const bool ok = parser.run();
    if (ok) {
        out = std::move(result);
    } else {
        out = VoxFile{};
        if (error) *error = err;
    }
    return ok;
}

bool loadVox(const std::filesystem::path& path, VoxFile& out, std::string* error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        out = VoxFile{};
        if (error) *error = "vox: cannot open " + path.string();
        return false;
    }
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return parseVox(bytes, out, error);
}

ivec3 voxToTruVoxel(ivec3 v) {
    return {v.x, v.z, -v.y - 1};
}

bool voxBounds(const VoxFile& file, ivec3& min, ivec3& max) {
    min = ivec3{};
    max = ivec3{};
    bool any = false;
    for (const VoxInstance& inst : file.instances) {
        if (inst.model < 0 || size_t(inst.model) >= file.models.size()) continue;
        const VoxModel& m = file.models[size_t(inst.model)];
        const ivec3 half(m.size.x / 2, m.size.y / 2, m.size.z / 2);
        for (const auto& v : m.voxels) {
            const int64_t lx = int64_t(v[0]) - half.x, ly = int64_t(v[1]) - half.y, lz = int64_t(v[2]) - half.z;
            int64_t s[3];
            mulVec(Mat3{{{inst.rotation[0][0], inst.rotation[0][1], inst.rotation[0][2]},
                         {inst.rotation[1][0], inst.rotation[1][1], inst.rotation[1][2]},
                         {inst.rotation[2][0], inst.rotation[2][1], inst.rotation[2][2]}}},
                   lx, ly, lz, s);
            const ivec3 scene(int32_t(s[0] + inst.translation.x), int32_t(s[1] + inst.translation.y),
                              int32_t(s[2] + inst.translation.z));
            const ivec3 c = voxToTruVoxel(scene);
            if (!any) {
                min = c;
                max = c + ivec3(1);
                any = true;
            } else {
                min = {std::min(min.x, c.x), std::min(min.y, c.y), std::min(min.z, c.z)};
                max = {std::max(max.x, c.x + 1), std::max(max.y, c.y + 1), std::max(max.z, c.z + 1)};
            }
        }
    }
    return any;
}

VoxImportResult importVox(const VoxFile& file, MaterialTable& table, const VoxImportSettings& settings,
                          ivec3 offset, voxel::VoxelTree& tree) {
    VoxImportResult result;
    if (settings.scale < 1 || settings.scale > 64) return result;
    const int64_t scale = settings.scale;
    const int64_t extent = tree.extent();

    // One material per colour index used by an instance, interned in colour order.
    std::array<bool, 256> used{};
    for (const VoxInstance& inst : file.instances) {
        if (inst.model < 0 || size_t(inst.model) >= file.models.size()) continue;
        for (const auto& v : file.models[size_t(inst.model)].voxels) used[v[3]] = true;
    }
    std::array<uint16_t, 256> materialId{};
    std::vector<uint16_t> distinct;
    for (size_t c = 1; c < 256; ++c) {
        if (!used[c]) continue;
        const auto& rgba = file.palette[c];
        const VoxMaterial& vm = file.materials[c];
        GpuMaterial gm{};
        gm.albedo = vec3(srgbToLinear(rgba[0]), srgbToLinear(rgba[1]), srgbToLinear(rgba[2]));
        gm.roughness = vm.rough;
        // albedo * emit * emissionScale (left to right), for emissive materials only. The scale
        // is a caller value: non-finite or negative takes 0 (no radiance).
        const float emissionScale =
            std::isfinite(settings.emissionScale) && settings.emissionScale >= 0.0f ? settings.emissionScale : 0.0f;
        gm.emission = vm.type == VoxMaterialType::Emit ? (gm.albedo * vm.emit) * emissionScale : vec3(0.0f);
        gm.metallic = vm.type == VoxMaterialType::Metal ? vm.metal : 0.0f;
        MaterialInfo info;
        info.transmission = std::max(vm.trans, vm.type == VoxMaterialType::Glass ? 1.0f : 0.0f);
        if (vm.type == VoxMaterialType::Glass) info.ior = vm.ior;
        materialId[c] = table.intern(gm, info);
        if (std::find(distinct.begin(), distinct.end(), materialId[c]) == distinct.end())
            distinct.push_back(materialId[c]);
    }
    result.materials = static_cast<uint32_t>(distinct.size());

    bool any = false;
    ivec3 lo{}, hi{};
    for (const VoxInstance& inst : file.instances) {
        if (inst.model < 0 || size_t(inst.model) >= file.models.size()) continue;
        const VoxModel& m = file.models[size_t(inst.model)];
        const ivec3 half(m.size.x / 2, m.size.y / 2, m.size.z / 2);
        const Mat3 rot{{{inst.rotation[0][0], inst.rotation[0][1], inst.rotation[0][2]},
                        {inst.rotation[1][0], inst.rotation[1][1], inst.rotation[1][2]},
                        {inst.rotation[2][0], inst.rotation[2][1], inst.rotation[2][2]}}};
        for (const auto& v : m.voxels) {
            int64_t s[3];
            mulVec(rot, int64_t(v[0]) - half.x, int64_t(v[1]) - half.y, int64_t(v[2]) - half.z, s);
            const ivec3 scene(int32_t(s[0] + inst.translation.x), int32_t(s[1] + inst.translation.y),
                              int32_t(s[2] + inst.translation.z));
            const ivec3 c = voxToTruVoxel(scene);
            // Box [base, base + scale)^3 clipped to the tree.
            int64_t b[3], e[3];
            const int64_t cc[3] = {c.x, c.y, c.z};
            const int64_t of[3] = {offset.x, offset.y, offset.z};
            bool empty = false;
            for (int i = 0; i < 3; ++i) {
                b[i] = of[i] + scale * cc[i];
                e[i] = b[i] + scale;
                if (b[i] < 0) b[i] = 0;
                if (e[i] > extent) e[i] = extent;
                if (b[i] >= e[i]) empty = true;
            }
            if (empty) continue;
            const ivec3 bmin(static_cast<int32_t>(b[0]), static_cast<int32_t>(b[1]), static_cast<int32_t>(b[2]));
            const ivec3 bmax(static_cast<int32_t>(e[0]), static_cast<int32_t>(e[1]), static_cast<int32_t>(e[2]));
            tree.fillBox(bmin, bmax, voxel::VoxelAttr{materialId[v[3]], 0});
            result.voxels += uint64_t(e[0] - b[0]) * uint64_t(e[1] - b[1]) * uint64_t(e[2] - b[2]);
            if (!any) {
                lo = bmin;
                hi = bmax;
                any = true;
            } else {
                lo = {std::min(lo.x, bmin.x), std::min(lo.y, bmin.y), std::min(lo.z, bmin.z)};
                hi = {std::max(hi.x, bmax.x), std::max(hi.y, bmax.y), std::max(hi.z, bmax.z)};
            }
        }
    }
    if (any) {
        result.min = lo;
        result.max = hi;
    }
    return result;
}

} // namespace tv::content
