#include "content/gltf.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

#include "content/json.hpp"

namespace tv::content {
namespace {

constexpr uint32_t kGlbMagic = 0x46546C67u;     // "glTF"
constexpr uint32_t kGlbChunkJson = 0x4E4F534Au; // "JSON"
constexpr uint32_t kGlbChunkBin = 0x004E4942u;  // "BIN\0"

constexpr int64_t kCtByte = 5120;
constexpr int64_t kCtUByte = 5121;
constexpr int64_t kCtShort = 5122;
constexpr int64_t kCtUShort = 5123;
constexpr int64_t kCtUInt = 5125;
constexpr int64_t kCtFloat = 5126;

constexpr int64_t kWrapClamp = 33071;
constexpr int64_t kWrapMirror = 33648;
constexpr int64_t kWrapRepeat = 10497;

constexpr uint8_t kPngSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

const char* const kSupportedExtensions[] = {
    "KHR_materials_emissive_strength",
    "KHR_materials_transmission",
    "KHR_materials_ior",
};

uint32_t le16(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8);
}
uint32_t le32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

size_t componentSize(int64_t ct) {
    switch (ct) {
    case kCtByte:
    case kCtUByte:
        return 1;
    case kCtShort:
    case kCtUShort:
        return 2;
    case kCtUInt:
    case kCtFloat:
        return 4;
    default:
        return 0;
    }
}

// Components of an accessor type, 0 for unsupported types (matrices are not needed).
uint32_t typeComponents(std::string_view t) {
    if (t == "SCALAR") return 1;
    if (t == "VEC2") return 2;
    if (t == "VEC3") return 3;
    if (t == "VEC4") return 4;
    return 0;
}

// One component as float; integer types are normalized when `normalized` (glTF 2.0 section
// 3.11.3): unsigned v / (2^n - 1), signed max(v / (2^(n-1) - 1), -1).
float componentValue(const uint8_t* p, int64_t ct, bool normalized) {
    switch (ct) {
    case kCtFloat:
        return std::bit_cast<float>(le32(p));
    case kCtUByte:
        return normalized ? static_cast<float>(p[0]) / 255.0f : static_cast<float>(p[0]);
    case kCtUShort:
        return normalized ? static_cast<float>(le16(p)) / 65535.0f : static_cast<float>(le16(p));
    case kCtByte: {
        const int8_t v = static_cast<int8_t>(p[0]);
        return normalized ? std::max(static_cast<float>(v) / 127.0f, -1.0f) : static_cast<float>(v);
    }
    case kCtShort: {
        const int16_t v = static_cast<int16_t>(static_cast<uint16_t>(le16(p)));
        return normalized ? std::max(static_cast<float>(v) / 32767.0f, -1.0f) : static_cast<float>(v);
    }
    default:
        return 0.0f;
    }
}

int hexValue(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Percent-escapes (%XX) decoded; a malformed escape is an error.
bool percentDecode(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] != '%') {
            out.push_back(in[i]);
            continue;
        }
        if (i + 2 >= in.size()) return false;
        const int hi = hexValue(in[i + 1]);
        const int lo = hexValue(in[i + 2]);
        if (hi < 0 || lo < 0) return false;
        out.push_back(static_cast<char>(hi * 16 + lo));
        i += 2;
    }
    return true;
}

// Standard base64 alphabet; '=' padding optional, anything else is an error.
bool base64Decode(std::string_view s, std::vector<uint8_t>& out) {
    size_t end = s.size();
    while (end > 0 && s[end - 1] == '=') --end;
    if (s.size() - end > 2) return false;
    if (end % 4 == 1) return false;
    uint32_t acc = 0;
    int bits = 0;
    for (size_t i = 0; i < end; ++i) {
        const char c = s[i];
        uint32_t v = 0;
        if (c >= 'A' && c <= 'Z') v = uint32_t(c - 'A');
        else if (c >= 'a' && c <= 'z') v = uint32_t(c - 'a') + 26;
        else if (c >= '0' && c <= '9') v = uint32_t(c - '0') + 52;
        else if (c == '+') v = 62;
        else if (c == '/') v = 63;
        else return false;
        acc = ((acc << 6) | v) & 0xFFFFFFu;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

// Whole file into `out`. Files above kGltfMaxFileBytes (or unreadable) are refused before any
// of their bytes are read.
bool readFile(const std::filesystem::path& path, std::vector<uint8_t>& out) {
    out.clear();
    std::error_code ec;
    const std::uintmax_t size = std::filesystem::file_size(path, ec);
    if (ec || size > kGltfMaxFileBytes) return false;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.resize(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(size));
    if (f.bad() || f.gcount() != static_cast<std::streamsize>(size)) {
        out.clear();
        return false;
    }
    return true;
}

uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

// RGBA bytes a PNG would decode to, from its IHDR alone (an upper bound for the budget; 0 when
// the header is not plausible, in which case decodePng rejects the bytes).
uint64_t pngRgbaBytes(const std::vector<uint8_t>& bytes) {
    if (bytes.size() < 24 || !std::equal(std::begin(kPngSignature), std::end(kPngSignature), bytes.begin()))
        return 0;
    const uint32_t w = be32(bytes.data() + 16);
    const uint32_t h = be32(bytes.data() + 20);
    if (w == 0 || h == 0 || w > kPngMaxDimension || h > kPngMaxDimension) return 0;
    const uint64_t pixels = uint64_t(w) * h;
    return pixels > kPngMaxPixels ? 0 : pixels * 4;
}

// Integer-valued JSON number in the int64 range we accept.
bool asInt(const JsonValue& v, int64_t& out) {
    if (!v.isNumber()) return false;
    const double d = v.asNumber();
    if (!(std::floor(d) == d) || d < -9.0e15 || d > 9.0e15) return false;
    out = static_cast<int64_t>(d);
    return true;
}

std::string strMember(const JsonValue& obj, const char* key) {
    const JsonValue* v = obj.find(key);
    return (v && v->isString()) ? v->asString() : std::string();
}

bool boolMember(const JsonValue& obj, const char* key, bool fallback) {
    const JsonValue* v = obj.find(key);
    return (v && v->isBool()) ? v->asBool() : fallback;
}

struct View {
    size_t buffer = 0;
    uint64_t offset = 0;
    uint64_t length = 0;
    uint64_t stride = 0; // 0 = tightly packed
};

// An accessor read into tightly packed elements.
struct Accessor {
    uint32_t count = 0;
    uint32_t n = 0; // components per element
    int64_t ct = 0;
    bool normalized = false;
    std::vector<uint8_t> packed;
};

class Parser {
public:
    explicit Parser(GltfModel& out) : m_out(out) {}

    bool run(std::span<const uint8_t> bytes, const std::filesystem::path& baseDir);
    const std::string& error() const { return m_err; }

private:
    bool fail(std::string msg) {
        if (m_err.empty()) m_err = std::move(msg);
        return false;
    }
    void warn(std::string msg) { m_out.warnings.push_back(std::move(msg)); }

    const JsonValue* section(const char* key) const {
        const JsonValue* v = m_json.find(key);
        return (v && v->isArray()) ? v : nullptr;
    }
    static size_t countOf(const JsonValue* arr) { return arr ? arr->size() : 0; }

    bool reqInt(const JsonValue& obj, const char* key, int64_t& out);
    bool optInt(const JsonValue& obj, const char* key, int64_t& out, int64_t fallback);
    bool numberArray(const JsonValue& obj, const char* key, double* out, size_t n);
    bool checkIndex(int64_t i, size_t count, const char* what);

    bool loadUri(const std::string& uri, std::vector<uint8_t>& out);
    bool charge(uint64_t bytes, const char* what);
    bool optionalRef(const JsonValue* v, int64_t& idx);
    bool loadBuffers(bool hasBin);
    bool view(int64_t index, View& v);
    bool accessor(int64_t index, Accessor& a);
    bool toFloats(const Accessor& a, bool allowNormalized, std::vector<float>& out);
    bool indicesOf(int64_t index, std::vector<uint32_t>& out);

    bool checkExtensions();
    bool loadImages();
    bool textureRef(const JsonValue* info, GltfTextureRef& out);
    bool parseMaterials();
    bool parseMeshes();
    bool parsePrimitive(const JsonValue& p, GltfPrimitive& out, bool& keep);
    bool parseNodes();
    bool parseHierarchy();
    bool parseScenes();
    bool parseAnimations();

    GltfModel& m_out;
    std::string m_err;
    JsonValue m_json;
    std::vector<std::vector<uint8_t>> m_buffers;
    std::span<const uint8_t> m_bin; // the GLB BIN chunk (a view into the caller's bytes)
    uint64_t m_decoded = 0;         // decoded bytes charged so far (kGltfMaxDecodedBytes budget)
    std::filesystem::path m_baseDir;
};

bool Parser::run(std::span<const uint8_t> bytes, const std::filesystem::path& baseDir) {
    m_baseDir = baseDir;
    std::string_view jsonText;
    std::span<const uint8_t> bin;
    bool hasBin = false;
    if (bytes.size() >= 4 && le32(bytes.data()) == kGlbMagic) {
        if (bytes.size() < 12) return fail("glb header truncated");
        const uint32_t version = le32(bytes.data() + 4);
        const uint32_t length = le32(bytes.data() + 8);
        if (version != 2) return fail("unsupported glb version " + std::to_string(version));
        if (length != bytes.size()) return fail("glb length does not match the file size");
        size_t off = 12;
        bool haveJson = false;
        while (off < bytes.size()) {
            if (bytes.size() - off < 8) return fail("truncated chunk header");
            const uint32_t cl = le32(bytes.data() + off);
            const uint32_t ct = le32(bytes.data() + off + 4);
            off += 8;
            if (cl > bytes.size() - off) return fail("chunk length out of range");
            const uint8_t* data = bytes.data() + off;
            if (!haveJson) {
                if (ct != kGlbChunkJson) return fail("first glb chunk is not JSON");
                jsonText = std::string_view(reinterpret_cast<const char*>(data), cl);
                haveJson = true;
            } else if (ct == kGlbChunkBin && !hasBin) {
                bin = std::span<const uint8_t>(data, cl);
                hasBin = true;
            }
            off += cl;
        }
        if (!haveJson) return fail("glb has no JSON chunk");
    } else {
        jsonText = std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }

    std::string jsonError;
    if (!parseJson(jsonText, m_json, &jsonError)) return fail(jsonError);
    if (!m_json.isObject()) return fail("top level is not a JSON object");

    const JsonValue* asset = m_json.find("asset");
    if (!asset || !asset->isObject()) return fail("missing asset");
    const std::string version = strMember(*asset, "version");
    if (version.empty() || version[0] != '2') return fail("unsupported glTF version '" + version + "'");

    if (!checkExtensions()) return false;
    m_bin = bin;
    if (!loadBuffers(hasBin)) return false;
    if (!loadImages()) return false;
    if (!parseMaterials()) return false;
    if (!parseMeshes()) return false;
    if (!parseNodes()) return false;
    if (!parseHierarchy()) return false;
    if (!parseScenes()) return false;
    if (!parseAnimations()) return false;
    return true;
}

// Adds `bytes` to the decoded-data budget; fails (before anything is allocated) when the total
// of the file would exceed kGltfMaxDecodedBytes.
bool Parser::charge(uint64_t bytes, const char* what) {
    if (bytes > kGltfMaxDecodedBytes - m_decoded)
        return fail(std::string(what) + " exceeds the decoded-data limit");
    m_decoded += bytes;
    return true;
}

// An optional index field: absent gives -1 ("no reference"); the caller treats -1 as absent
// and range-checks anything else.
bool Parser::optionalRef(const JsonValue* v, int64_t& idx) {
    idx = -1;
    if (!v) return true;
    if (!asInt(*v, idx)) return fail("index field is not an integer");
    return true;
}

bool Parser::reqInt(const JsonValue& obj, const char* key, int64_t& out) {
    if (!obj.find(key)) return fail(std::string("missing '") + key + "'");
    return optInt(obj, key, out, 0);
}

bool Parser::optInt(const JsonValue& obj, const char* key, int64_t& out, int64_t fallback) {
    const JsonValue* v = obj.find(key);
    if (!v) {
        out = fallback;
        return true;
    }
    if (!asInt(*v, out)) return fail(std::string("'") + key + "' is not an integer");
    return true;
}

bool Parser::numberArray(const JsonValue& obj, const char* key, double* out, size_t n) {
    const JsonValue* v = obj.find(key);
    if (!v) return true;
    if (!v->isArray() || v->size() != n) return fail(std::string("'") + key + "' has the wrong length");
    for (size_t i = 0; i < n; ++i) {
        if (!(*v)[i].isNumber()) return fail(std::string("'") + key + "' holds a non-number");
        out[i] = (*v)[i].asNumber();
        if (!std::isfinite(out[i])) return fail(std::string("'") + key + "' holds a non-finite number");
    }
    return true;
}

bool Parser::checkIndex(int64_t i, size_t count, const char* what) {
    if (i < 0 || static_cast<uint64_t>(i) >= count) return fail(std::string(what) + " index out of range");
    return true;
}

bool Parser::checkExtensions() {
    if (const JsonValue* req = m_json.find("extensionsRequired"); req && req->isArray()) {
        for (size_t i = 0; i < req->size(); ++i) {
            const std::string name = (*req)[i].isString() ? (*req)[i].asString() : std::string();
            const bool supported =
                std::any_of(std::begin(kSupportedExtensions), std::end(kSupportedExtensions),
                            [&](const char* s) { return name == s; });
            if (!supported) return fail("unsupported required extension '" + name + "'");
        }
    }
    if (const JsonValue* used = m_json.find("extensionsUsed"); used && used->isArray()) {
        for (size_t i = 0; i < used->size(); ++i) {
            const std::string name = (*used)[i].isString() ? (*used)[i].asString() : std::string();
            const bool supported =
                std::any_of(std::begin(kSupportedExtensions), std::end(kSupportedExtensions),
                            [&](const char* s) { return name == s; });
            if (!supported) warn("gltf: extension '" + name + "' is not supported (ignored)");
        }
    }
    return true;
}

bool Parser::loadUri(const std::string& uri, std::vector<uint8_t>& out) {
    out.clear();
    if (uri.rfind("data:", 0) == 0) {
        const size_t comma = uri.find(',');
        if (comma == std::string::npos) return fail("data uri without ','");
        const std::string_view header(uri.data() + 5, comma - 5);
        const std::string_view payload(uri.data() + comma + 1, uri.size() - comma - 1);
        constexpr std::string_view kBase64 = ";base64";
        if (header.size() >= kBase64.size() && header.substr(header.size() - kBase64.size()) == kBase64) {
            if (!base64Decode(payload, out)) return fail("malformed base64 in data uri");
        } else {
            std::string bytes;
            if (!percentDecode(payload, bytes)) return fail("malformed percent escape in data uri");
            out.assign(bytes.begin(), bytes.end());
        }
        return true;
    }

    std::string rel;
    if (!percentDecode(uri, rel)) return fail("malformed percent escape in uri '" + uri + "'");
    if (rel.find('\0') != std::string::npos) return fail("uri '" + uri + "' has a NUL byte");
    if (rel.empty() || rel.find(':') != std::string::npos || rel[0] == '/' || rel[0] == '\\')
        return fail("absolute uri '" + uri + "' is not allowed");
    {
        const std::string_view rv(rel);
        size_t pos = 0;
        while (true) {
            const size_t e = rv.find_first_of("/\\", pos);
            const std::string_view component = rv.substr(pos, e == std::string_view::npos ? e : e - pos);
            if (component == "..") return fail("uri '" + uri + "' has a '..' component");
            if (e == std::string_view::npos) break;
            pos = e + 1;
        }
    }
    if (m_baseDir.empty()) return fail("relative uri '" + uri + "' with no base directory");
    if (!readFile(m_baseDir / rel, out)) return fail("cannot read '" + uri + "'");
    return true;
}

bool Parser::loadBuffers(bool hasBin) {
    const JsonValue* arr = section("buffers");
    const size_t n = countOf(arr);
    m_buffers.assign(n, {});
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& b = (*arr)[i];
        if (!b.isObject()) return fail("buffer is not an object");
        int64_t byteLength = 0;
        if (!reqInt(b, "byteLength", byteLength)) return false;
        if (byteLength < 0) return fail("negative buffer byteLength");
        if (!charge(static_cast<uint64_t>(byteLength), "buffer data")) return false;
        std::vector<uint8_t>& data = m_buffers[i];
        if (const JsonValue* uri = b.find("uri")) {
            if (!uri->isString()) return fail("buffer uri is not a string");
            if (!loadUri(uri->asString(), data)) return false;
        } else if (i == 0 && hasBin) {
            data.assign(m_bin.begin(), m_bin.end());
        } else {
            return fail("buffer " + std::to_string(i) + " has no uri");
        }
        if (static_cast<uint64_t>(data.size()) < static_cast<uint64_t>(byteLength))
            return fail("buffer " + std::to_string(i) + " is shorter than its byteLength");
        data.resize(static_cast<size_t>(byteLength));
    }
    return true;
}

bool Parser::view(int64_t index, View& v) {
    const JsonValue* arr = section("bufferViews");
    if (!checkIndex(index, countOf(arr), "bufferView")) return false;
    const JsonValue& bv = (*arr)[static_cast<size_t>(index)];
    int64_t buffer = 0, offset = 0, length = 0, stride = 0;
    if (!reqInt(bv, "buffer", buffer)) return false;
    if (!checkIndex(buffer, m_buffers.size(), "buffer")) return false;
    if (!optInt(bv, "byteOffset", offset, 0)) return false;
    if (!reqInt(bv, "byteLength", length)) return false;
    if (!optInt(bv, "byteStride", stride, 0)) return false;
    if (offset < 0 || length < 0 || stride < 0) return fail("negative bufferView offset, length or stride");
    const size_t bufferSize = m_buffers[static_cast<size_t>(buffer)].size();
    if (static_cast<uint64_t>(offset) + static_cast<uint64_t>(length) > bufferSize)
        return fail("bufferView " + std::to_string(index) + " is out of its buffer");
    v.buffer = static_cast<size_t>(buffer);
    v.offset = static_cast<uint64_t>(offset);
    v.length = static_cast<uint64_t>(length);
    v.stride = static_cast<uint64_t>(stride);
    return true;
}

bool Parser::accessor(int64_t index, Accessor& a) {
    const JsonValue* arr = section("accessors");
    if (!checkIndex(index, countOf(arr), "accessor")) return false;
    const JsonValue& o = (*arr)[static_cast<size_t>(index)];
    if (!o.isObject()) return fail("accessor is not an object");
    int64_t count = 0, ct = 0;
    if (!reqInt(o, "count", count)) return false;
    if (!reqInt(o, "componentType", ct)) return false;
    const std::string type = strMember(o, "type");
    a.n = typeComponents(type);
    if (a.n == 0) return fail("unsupported accessor type '" + type + "'");
    const size_t cs = componentSize(ct);
    if (cs == 0) return fail("unsupported accessor componentType " + std::to_string(ct));
    if (o.find("sparse")) return fail("sparse accessors are not supported");
    if (count < 0 || static_cast<uint64_t>(count) > kGltfMaxAccessorCount) return fail("accessor count out of range");
    a.count = static_cast<uint32_t>(count);
    a.ct = ct;
    a.normalized = boolMember(o, "normalized", false);
    const uint64_t elem = uint64_t(cs) * a.n;

    // Every check below runs before anything is allocated.
    int64_t bvIndex = -1, accOffset = 0;
    if (o.find("bufferView") && !reqInt(o, "bufferView", bvIndex)) return false;
    if (!optInt(o, "byteOffset", accOffset, 0)) return false;
    if (accOffset < 0) return fail("negative accessor byteOffset");
    const bool hasView = bvIndex != -1; // -1 or absent: no bufferView, all zeros
    View v;
    if (hasView && !view(bvIndex, v)) return false;
    if (hasView && v.stride != 0) {
        if (v.stride < 4 || v.stride > 252 || v.stride % 4 != 0)
            return fail("byteStride must be 4 to 252 and a multiple of 4");
        if (v.stride < elem) return fail("byteStride smaller than the element size");
    }
    const uint64_t stride = (hasView && v.stride != 0) ? v.stride : elem;
    if (hasView && a.count > 0) {
        // Last read: accOffset + (count - 1) * stride + elem <= view length. Division form, so
        // no product or sum can wrap.
        if (uint64_t(accOffset) > v.length || v.length - uint64_t(accOffset) < elem)
            return fail("accessor reads past its bufferView");
        const uint64_t room = (v.length - uint64_t(accOffset) - elem) / stride;
        if (uint64_t(a.count) - 1 > room) return fail("accessor reads past its bufferView");
    }

    if (!charge(uint64_t(a.count) * elem, "accessor data")) return false;
    a.packed.assign(static_cast<size_t>(uint64_t(a.count) * elem), 0); // zeros when no bufferView
    if (hasView && a.count > 0) {
        const std::vector<uint8_t>& buf = m_buffers[v.buffer];
        const uint64_t start = v.offset + uint64_t(accOffset);
        for (uint32_t k = 0; k < a.count; ++k) {
            std::memcpy(a.packed.data() + size_t(k) * elem, buf.data() + start + uint64_t(k) * stride, elem);
        }
    }
    return true;
}

bool Parser::toFloats(const Accessor& a, bool allowNormalized, std::vector<float>& out) {
    if (a.ct == kCtUInt) return fail("UNSIGNED_INT is only allowed for indices");
    if (a.ct != kCtFloat && (!allowNormalized || !a.normalized))
        return fail("attribute must be FLOAT or normalized integers");
    const size_t cs = componentSize(a.ct);
    const size_t total = size_t(a.count) * a.n;
    if (!charge(uint64_t(total) * sizeof(float), "attribute data")) return false;
    out.resize(total);
    for (size_t k = 0; k < total; ++k) {
        out[k] = componentValue(a.packed.data() + k * cs, a.ct, a.normalized);
    }
    return true;
}

bool Parser::indicesOf(int64_t index, std::vector<uint32_t>& out) {
    Accessor a;
    if (!accessor(index, a)) return false;
    if (a.n != 1) return fail("indices must be SCALAR");
    if (a.ct != kCtUByte && a.ct != kCtUShort && a.ct != kCtUInt) return fail("indices must be unsigned");
    if (!charge(uint64_t(a.count) * sizeof(uint32_t), "index data")) return false;
    out.resize(a.count);
    for (uint32_t k = 0; k < a.count; ++k) {
        const uint8_t* p = a.packed.data() + size_t(k) * componentSize(a.ct);
        if (a.ct == kCtUByte) out[k] = p[0];
        else if (a.ct == kCtUShort) out[k] = le16(p);
        else out[k] = le32(p);
    }
    return true;
}

bool Parser::loadImages() {
    const JsonValue* arr = section("images");
    const size_t n = countOf(arr);
    m_out.images.clear();
    m_out.images.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& im = (*arr)[i];
        if (!im.isObject()) return fail("image is not an object");
        const std::string label = "image " + std::to_string(i);
        const std::string mime = strMember(im, "mimeType");
        if (!mime.empty() && mime != "image/png") {
            warn("gltf: " + label + ": unsupported format '" + mime + "' (empty image, factors only)");
            m_out.images.emplace_back();
            continue;
        }
        std::vector<uint8_t> bytes;
        if (const JsonValue* uri = im.find("uri")) {
            if (!uri->isString()) return fail(label + ": uri is not a string");
            if (!loadUri(uri->asString(), bytes)) return false;
        } else {
            int64_t bvIndex = -1;
            if (im.find("bufferView") && !reqInt(im, "bufferView", bvIndex)) return false;
            if (bvIndex == -1) return fail(label + " has neither uri nor bufferView");
            View v;
            if (!view(bvIndex, v)) return false;
            const std::vector<uint8_t>& buf = m_buffers[v.buffer];
            bytes.assign(buf.begin() + static_cast<std::ptrdiff_t>(v.offset),
                         buf.begin() + static_cast<std::ptrdiff_t>(v.offset + v.length));
        }
        const bool isPng = bytes.size() >= 8 && std::equal(std::begin(kPngSignature), std::end(kPngSignature), bytes.begin());
        if (mime.empty() && !isPng) {
            warn("gltf: " + label + ": unknown image format (empty image, factors only)");
            m_out.images.emplace_back();
            continue;
        }
        if (!charge(pngRgbaBytes(bytes), "image data")) return false;
        Image img;
        std::string decodeError;
        if (!decodePng(bytes, img, &decodeError)) {
            warn("gltf: " + label + ": " + decodeError + " (empty image, factors only)");
            img = Image{};
        }
        m_out.images.push_back(std::move(img));
    }
    return true;
}

// Sampler wrap mode (default REPEAT); other values are reported by the caller and use REPEAT.
GltfWrap wrapOf(const JsonValue* v) {
    if (!v) return GltfWrap::Repeat;
    int64_t w = 0;
    if (!asInt(*v, w)) return GltfWrap::Repeat;
    if (w == kWrapClamp) return GltfWrap::Clamp;
    if (w == kWrapMirror) return GltfWrap::Mirror;
    return GltfWrap::Repeat;
}

bool Parser::textureRef(const JsonValue* info, GltfTextureRef& out) {
    out = GltfTextureRef{};
    if (!info) return true;
    if (!info->isObject()) return fail("texture reference is not an object");
    int64_t index = 0;
    if (!reqInt(*info, "index", index)) return false;
    if (index == -1) return true; // no texture
    const JsonValue* textures = section("textures");
    if (!checkIndex(index, countOf(textures), "texture")) return false;
    const JsonValue& tex = (*textures)[static_cast<size_t>(index)];
    if (!tex.isObject()) return fail("texture is not an object");
    int64_t texCoord = 0;
    if (!optInt(*info, "texCoord", texCoord, 0)) return false;
    if (texCoord != 0) warn("gltf: texCoord " + std::to_string(texCoord) + " is not supported (using TEXCOORD_0)");
    if (info->find("extensions")) {
        const JsonValue* ext = info->find("extensions");
        if (ext->find("KHR_texture_transform")) warn("gltf: KHR_texture_transform is not supported (ignored)");
    }
    if (const JsonValue* src = tex.find("source")) {
        int64_t image = 0;
        if (!asInt(*src, image)) return fail("texture source is not an integer");
        if (image != -1) {
            if (!checkIndex(image, m_out.images.size(), "image")) return false;
            out.image = static_cast<int32_t>(image);
        }
    }
    if (const JsonValue* sampler = tex.find("sampler")) {
        int64_t si = 0;
        if (!asInt(*sampler, si)) return fail("texture sampler is not an integer");
        if (si == -1) return true; // no sampler: default wrap modes
        const JsonValue* samplers = section("samplers");
        if (!checkIndex(si, countOf(samplers), "sampler")) return false;
        const JsonValue& s = (*samplers)[static_cast<size_t>(si)];
        out.wrapS = wrapOf(s.find("wrapS"));
        out.wrapT = wrapOf(s.find("wrapT"));
        for (const JsonValue* w : {s.find("wrapS"), s.find("wrapT")}) {
            int64_t value = 0;
            if (w && (!asInt(*w, value) || (value != kWrapClamp && value != kWrapMirror && value != kWrapRepeat)))
                warn("gltf: unsupported sampler wrap mode (using REPEAT)");
        }
    }
    return true;
}

bool Parser::parseMaterials() {
    const JsonValue* arr = section("materials");
    const size_t n = countOf(arr);
    m_out.materials.assign(n, GltfMaterial{});
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& mo = (*arr)[i];
        if (!mo.isObject()) return fail("material is not an object");
        GltfMaterial& m = m_out.materials[i];
        m.name = strMember(mo, "name");
        if (const JsonValue* pbr = mo.find("pbrMetallicRoughness")) {
            if (!pbr->isObject()) return fail("pbrMetallicRoughness is not an object");
            double base[4] = {1.0, 1.0, 1.0, 1.0};
            if (!numberArray(*pbr, "baseColorFactor", base, 4)) return false;
            for (int c = 0; c < 4; ++c) m.baseColorFactor[c] = static_cast<float>(base[c]);
            if (!textureRef(pbr->find("baseColorTexture"), m.baseColorTexture)) return false;
            double metallic = 1.0, roughness = 1.0;
            if (const JsonValue* v = pbr->find("metallicFactor")) {
                if (!v->isNumber()) return fail("metallicFactor is not a number");
                metallic = v->asNumber();
            }
            if (const JsonValue* v = pbr->find("roughnessFactor")) {
                if (!v->isNumber()) return fail("roughnessFactor is not a number");
                roughness = v->asNumber();
            }
            m.metallic = static_cast<float>(metallic);
            m.roughness = static_cast<float>(roughness);
        }
        double emissive[3] = {0.0, 0.0, 0.0};
        if (!numberArray(mo, "emissiveFactor", emissive, 3)) return false;
        double strength = 1.0;
        const JsonValue* ext = mo.find("extensions");
        if (ext && !ext->isObject()) return fail("material extensions is not an object");
        if (ext) {
            if (const JsonValue* es = ext->find("KHR_materials_emissive_strength")) {
                if (const JsonValue* v = es->find("emissiveStrength")) {
                    if (!v->isNumber()) return fail("emissiveStrength is not a number");
                    strength = v->asNumber();
                }
            }
            if (const JsonValue* tr = ext->find("KHR_materials_transmission")) {
                if (const JsonValue* v = tr->find("transmissionFactor")) {
                    if (!v->isNumber()) return fail("transmissionFactor is not a number");
                    m.transmission = static_cast<float>(v->asNumber());
                }
            }
            if (const JsonValue* ior = ext->find("KHR_materials_ior")) {
                if (const JsonValue* v = ior->find("ior")) {
                    if (!v->isNumber()) return fail("ior is not a number");
                    m.ior = static_cast<float>(v->asNumber());
                }
            }
        }
        for (int c = 0; c < 3; ++c) m.emissiveFactor[c] = static_cast<float>(emissive[c] * strength);
        if (!textureRef(mo.find("emissiveTexture"), m.emissiveTexture)) return false;
        const std::string mode = strMember(mo, "alphaMode");
        if (mode.empty() || mode == "OPAQUE") m.alphaMode = GltfAlphaMode::Opaque;
        else if (mode == "MASK") m.alphaMode = GltfAlphaMode::Mask;
        else if (mode == "BLEND") m.alphaMode = GltfAlphaMode::Blend;
        else return fail("unknown alphaMode '" + mode + "'");
        if (const JsonValue* v = mo.find("alphaCutoff")) {
            if (!v->isNumber()) return fail("alphaCutoff is not a number");
            m.alphaCutoff = static_cast<float>(v->asNumber());
        }
    }
    return true;
}

bool Parser::parsePrimitive(const JsonValue& p, GltfPrimitive& out, bool& keep) {
    keep = true;
    if (!p.isObject()) return fail("primitive is not an object");
    int64_t mode = 4;
    if (!optInt(p, "mode", mode, 4)) return false;
    if (mode < 0 || mode > 6) return fail("unknown primitive mode " + std::to_string(mode));
    if (mode <= 3) {
        warn("gltf: primitive mode " + std::to_string(mode) + " (points or lines) skipped");
        keep = false;
        return true;
    }
    const JsonValue* attrs = p.find("attributes");
    if (!attrs || !attrs->isObject()) return fail("primitive without attributes");
    const JsonValue* pos = attrs->find("POSITION");
    if (!pos) return fail("primitive without POSITION");
    int64_t posIndex = 0;
    if (!asInt(*pos, posIndex)) return fail("POSITION is not an accessor index");
    Accessor pa;
    if (!accessor(posIndex, pa)) return false;
    if (pa.n != 3 || pa.ct != kCtFloat) return fail("POSITION must be VEC3 FLOAT");
    if (!toFloats(pa, false, out.positions)) return false;
    for (float f : out.positions) {
        if (!std::isfinite(f)) return fail("POSITION holds a non-finite value");
    }
    const uint32_t vertexCount = pa.count;

    int64_t idx = -1;
    if (!optionalRef(attrs->find("TEXCOORD_0"), idx)) return false;
    if (idx != -1) {
        Accessor a;
        if (!accessor(idx, a)) return false;
        if (a.n != 2) return fail("TEXCOORD_0 must be VEC2");
        if (a.count != vertexCount) return fail("TEXCOORD_0 count differs from POSITION");
        if (!toFloats(a, true, out.uvs)) return false;
    }
    if (!optionalRef(attrs->find("COLOR_0"), idx)) return false;
    if (idx != -1) {
        Accessor a;
        if (!accessor(idx, a)) return false;
        if (a.n != 3 && a.n != 4) return fail("COLOR_0 must be VEC3 or VEC4");
        if (a.count != vertexCount) return fail("COLOR_0 count differs from POSITION");
        std::vector<float> raw;
        if (!toFloats(a, true, raw)) return false;
        out.colors.resize(size_t(vertexCount) * 4);
        for (uint32_t v = 0; v < vertexCount; ++v) {
            for (uint32_t c = 0; c < 4; ++c) {
                out.colors[size_t(v) * 4 + c] = c < a.n ? raw[size_t(v) * a.n + c] : 1.0f;
            }
        }
    }

    std::vector<uint32_t> list;
    if (!optionalRef(p.find("indices"), idx)) return false;
    if (idx != -1) {
        if (!indicesOf(idx, list)) return false;
    } else {
        list.resize(vertexCount);
        for (uint32_t v = 0; v < vertexCount; ++v) list[v] = v;
    }
    for (uint32_t v : list) {
        if (v >= vertexCount) return fail("index " + std::to_string(v) + " is past the vertex count");
    }

    out.indices.clear();
    if (mode == 4) {
        if (list.size() % 3 != 0) warn("gltf: incomplete triangle at the end of a primitive ignored");
        for (size_t k = 0; k + 2 < list.size(); k += 3) {
            out.indices.push_back(list[k]);
            out.indices.push_back(list[k + 1]);
            out.indices.push_back(list[k + 2]);
        }
    } else if (mode == 5) {
        for (size_t k = 0; k + 2 < list.size(); ++k) {
            if (k % 2 == 0) {
                out.indices.push_back(list[k]);
                out.indices.push_back(list[k + 1]);
            } else {
                out.indices.push_back(list[k + 1]);
                out.indices.push_back(list[k]);
            }
            out.indices.push_back(list[k + 2]);
        }
    } else {
        for (size_t k = 0; k + 2 < list.size(); ++k) {
            out.indices.push_back(list[0]);
            out.indices.push_back(list[k + 1]);
            out.indices.push_back(list[k + 2]);
        }
    }

    out.material = -1;
    if (!optionalRef(p.find("material"), idx)) return false;
    if (idx != -1) {
        if (!checkIndex(idx, m_out.materials.size(), "material")) return false;
        out.material = static_cast<int32_t>(idx);
    }
    return true;
}

bool Parser::parseMeshes() {
    const JsonValue* arr = section("meshes");
    const size_t n = countOf(arr);
    m_out.meshes.assign(n, GltfMesh{});
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& mo = (*arr)[i];
        if (!mo.isObject()) return fail("mesh is not an object");
        GltfMesh& mesh = m_out.meshes[i];
        mesh.name = strMember(mo, "name");
        const JsonValue* prims = mo.find("primitives");
        if (!prims || !prims->isArray()) return fail("mesh without primitives");
        for (size_t k = 0; k < prims->size(); ++k) {
            GltfPrimitive prim;
            bool keep = true;
            if (!parsePrimitive((*prims)[k], prim, keep)) return false;
            if (keep) mesh.primitives.push_back(std::move(prim));
        }
    }
    return true;
}

bool Parser::parseNodes() {
    const JsonValue* arr = section("nodes");
    const size_t n = countOf(arr);
    m_out.nodes.assign(n, GltfNode{});
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& o = (*arr)[i];
        if (!o.isObject()) return fail("node is not an object");
        GltfNode& node = m_out.nodes[i];
        node.name = strMember(o, "name");
        int64_t mesh = -1;
        if (!optInt(o, "mesh", mesh, -1)) return false;
        if (mesh != -1 && !checkIndex(mesh, m_out.meshes.size(), "mesh")) return false;
        node.mesh = static_cast<int32_t>(mesh);
        if (o.find("skin")) warn("gltf: node " + std::to_string(i) + ": skins are ignored");
        if (const JsonValue* mx = o.find("matrix")) {
            if (o.find("translation") || o.find("rotation") || o.find("scale"))
                return fail("node has both matrix and translation/rotation/scale");
            if (!mx->isArray() || mx->size() != 16) return fail("node matrix must hold 16 numbers");
            double d[16];
            for (size_t k = 0; k < 16; ++k) {
                if (!(*mx)[k].isNumber()) return fail("node matrix holds a non-number");
                d[k] = (*mx)[k].asNumber();
                if (!std::isfinite(d[k])) return fail("node matrix holds a non-finite number");
            }
            node.hasMatrix = true;
            for (size_t r = 0; r < 3; ++r) {
                for (size_t c = 0; c < 4; ++c) node.matrix.m[r][c] = d[c * 4 + r];
            }
        } else {
            if (!numberArray(o, "translation", node.trs.t, 3)) return false;
            if (!numberArray(o, "rotation", node.trs.r, 4)) return false;
            if (!numberArray(o, "scale", node.trs.s, 3)) return false;
        }
        if (const JsonValue* ch = o.find("children")) {
            if (!ch->isArray()) return fail("node children is not an array");
            for (size_t k = 0; k < ch->size(); ++k) {
                int64_t c = 0;
                if (!asInt((*ch)[k], c)) return fail("node child is not an index");
                if (!checkIndex(c, n, "node")) return false;
                node.children.push_back(static_cast<int32_t>(c));
            }
        }
    }
    return true;
}

bool Parser::parseHierarchy() {
    const size_t n = m_out.nodes.size();
    for (size_t i = 0; i < n; ++i) {
        for (int32_t c : m_out.nodes[i].children) {
            GltfNode& child = m_out.nodes[static_cast<size_t>(c)];
            if (child.parent != -1) return fail("node " + std::to_string(c) + " has two parents");
            child.parent = static_cast<int32_t>(i);
        }
    }
    // Cycles: walk each parent chain once; reaching a node of the current chain is a cycle.
    // 0 = unvisited, 1 = on the current chain, 2 = done.
    std::vector<uint8_t> state(n, 0);
    std::vector<int32_t> chain;
    for (size_t i = 0; i < n; ++i) {
        if (state[i] != 0) continue;
        chain.clear();
        int32_t p = static_cast<int32_t>(i);
        while (p != -1 && state[static_cast<size_t>(p)] == 0) {
            state[static_cast<size_t>(p)] = 1;
            chain.push_back(p);
            p = m_out.nodes[static_cast<size_t>(p)].parent;
        }
        if (p != -1 && state[static_cast<size_t>(p)] == 1) return fail("node hierarchy has a cycle");
        for (int32_t q : chain) state[static_cast<size_t>(q)] = 2;
    }
    return true;
}

bool Parser::parseScenes() {
    m_out.roots.clear();
    const JsonValue* scenes = section("scenes");
    if (!scenes || scenes->size() == 0) {
        for (size_t i = 0; i < m_out.nodes.size(); ++i) {
            if (m_out.nodes[i].parent == -1) m_out.roots.push_back(static_cast<int32_t>(i));
        }
        return true;
    }
    int64_t scene = 0;
    if (!optInt(m_json, "scene", scene, 0)) return false;
    if (scene == -1) { // no scene: every parentless node is a root
        for (size_t i = 0; i < m_out.nodes.size(); ++i) {
            if (m_out.nodes[i].parent == -1) m_out.roots.push_back(static_cast<int32_t>(i));
        }
        return true;
    }
    if (!checkIndex(scene, scenes->size(), "scene")) return false;
    const JsonValue& s = (*scenes)[static_cast<size_t>(scene)];
    if (!s.isObject()) return fail("scene is not an object");
    const JsonValue* nodes = s.find("nodes");
    if (!nodes) return true;
    if (!nodes->isArray()) return fail("scene nodes is not an array");
    for (size_t k = 0; k < nodes->size(); ++k) {
        int64_t r = 0;
        if (!asInt((*nodes)[k], r)) return fail("scene node is not an index");
        if (!checkIndex(r, m_out.nodes.size(), "scene node")) return false;
        if (m_out.nodes[static_cast<size_t>(r)].parent != -1) return fail("scene root has a parent");
        m_out.roots.push_back(static_cast<int32_t>(r));
    }
    return true;
}

bool Parser::parseAnimations() {
    const JsonValue* arr = section("animations");
    const size_t n = countOf(arr);
    m_out.animations.assign(n, GltfAnimation{});
    for (size_t i = 0; i < n; ++i) {
        const JsonValue& ao = (*arr)[i];
        if (!ao.isObject()) return fail("animation is not an object");
        GltfAnimation& anim = m_out.animations[i];
        anim.name = strMember(ao, "name");
        const JsonValue* samplers = ao.find("samplers");
        const JsonValue* channels = ao.find("channels");
        if (!samplers || !samplers->isArray()) return fail("animation without samplers");
        if (!channels || !channels->isArray()) return fail("animation without channels");
        for (size_t c = 0; c < channels->size(); ++c) {
            const JsonValue& ch = (*channels)[c];
            if (!ch.isObject()) return fail("channel is not an object");
            int64_t samplerIndex = 0;
            if (!reqInt(ch, "sampler", samplerIndex)) return false;
            if (!checkIndex(samplerIndex, samplers->size(), "sampler")) return false;
            const JsonValue* target = ch.find("target");
            if (!target || !target->isObject()) return fail("channel without target");
            int64_t node = -1;
            if (!optInt(*target, "node", node, -1)) return false;
            if (node == -1) continue; // pointer-only targets are not ours
            if (!checkIndex(node, m_out.nodes.size(), "channel node")) return false;
            const std::string path = strMember(*target, "path");
            if (path == "weights") continue;
            GltfPath gp = GltfPath::Translation;
            size_t k = 3;
            if (path == "translation") { gp = GltfPath::Translation; k = 3; }
            else if (path == "rotation") { gp = GltfPath::Rotation; k = 4; }
            else if (path == "scale") { gp = GltfPath::Scale; k = 3; }
            else return fail("unknown channel path '" + path + "'");

            const JsonValue& so = (*samplers)[static_cast<size_t>(samplerIndex)];
            if (!so.isObject()) return fail("sampler is not an object");
            GltfInterp interp = GltfInterp::Linear;
            const std::string im = strMember(so, "interpolation");
            if (im.empty() || im == "LINEAR") interp = GltfInterp::Linear;
            else if (im == "STEP") interp = GltfInterp::Step;
            else if (im == "CUBICSPLINE") interp = GltfInterp::CubicSpline;
            else return fail("unknown interpolation '" + im + "'");

            int64_t inIndex = 0, outIndex = 0;
            if (!reqInt(so, "input", inIndex)) return false;
            if (!reqInt(so, "output", outIndex)) return false;
            Accessor times;
            if (!accessor(inIndex, times)) return false;
            if (times.n != 1) return fail("animation input must be SCALAR");
            if (times.count == 0) return fail("animation sampler without keys");
            GltfChannel out;
            out.node = static_cast<int32_t>(node);
            out.path = gp;
            out.interpolation = interp;
            if (!toFloats(times, false, out.times)) return false;
            for (size_t t = 0; t < out.times.size(); ++t) {
                if (!std::isfinite(out.times[t])) return fail("animation key time is not finite");
                if (t > 0 && !(out.times[t] > out.times[t - 1]))
                    return fail("animation key times are not strictly increasing");
            }
            Accessor values;
            if (!accessor(outIndex, values)) return false;
            if (values.n != k) return fail("animation output has the wrong number of components");
            const size_t expected = interp == GltfInterp::CubicSpline ? 3 * out.times.size() : out.times.size();
            if (values.count != expected) return fail("animation output count does not match its keys");
            if (!toFloats(values, gp == GltfPath::Rotation, out.values)) return false;
            for (float f : out.values) {
                if (!std::isfinite(f)) return fail("animation value is not finite");
            }
            anim.channels.push_back(std::move(out));
        }
        anim.duration = 0.0f;
        for (const GltfChannel& ch : anim.channels) {
            if (!ch.times.empty()) anim.duration = std::max(anim.duration, ch.times.back());
        }
    }
    return true;
}

} // namespace

bool parseGltf(std::span<const uint8_t> bytes, const std::filesystem::path& baseDir, GltfModel& out,
               std::string* error) {
    out = GltfModel{};
    Parser parser(out);
    if (!parser.run(bytes, baseDir)) {
        out = GltfModel{};
        if (error) *error = "gltf: " + parser.error();
        return false;
    }
    return true;
}

bool loadGltf(const std::filesystem::path& path, GltfModel& out, std::string* error) {
    std::vector<uint8_t> bytes;
    if (!readFile(path, bytes)) {
        if (error) *error = "gltf: " + path.string() + ": cannot read file";
        return false;
    }
    std::filesystem::path base = path.parent_path();
    if (base.empty()) base = ".";
    out = GltfModel{};
    Parser parser(out);
    if (!parser.run(bytes, base)) {
        out = GltfModel{};
        if (error) *error = "gltf: " + path.string() + ": " + parser.error();
        return false;
    }
    return true;
}

Affine affineFromTrs(const Trs& trs) {
    double x = trs.r[0], y = trs.r[1], z = trs.r[2], w = trs.r[3];
    const double len = std::sqrt(x * x + y * y + z * z + w * w);
    if (!(len > 1e-12)) {
        x = 0.0; y = 0.0; z = 0.0; w = 1.0;
    } else {
        x /= len; y /= len; z /= len; w /= len;
    }
    const double r[3][3] = {
        {1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)},
        {2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)},
        {2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)},
    };
    Affine a;
    for (int row = 0; row < 3; ++row) {
        for (int c = 0; c < 3; ++c) a.m[row][c] = r[row][c] * trs.s[c];
        a.m[row][3] = trs.t[row];
    }
    return a;
}

Affine affineMultiply(const Affine& a, const Affine& b) {
    Affine out;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out.m[r][c] = a.m[r][0] * b.m[0][c] + a.m[r][1] * b.m[1][c] + a.m[r][2] * b.m[2][c];
        }
        out.m[r][3] = a.m[r][0] * b.m[0][3] + a.m[r][1] * b.m[1][3] + a.m[r][2] * b.m[2][3] + a.m[r][3];
    }
    return out;
}

void affineApply(const Affine& a, const double p[3], double out[3]) {
    for (int r = 0; r < 3; ++r) {
        out[r] = a.m[r][0] * p[0] + a.m[r][1] * p[1] + a.m[r][2] * p[2] + a.m[r][3];
    }
}

void affineApplyVector(const Affine& a, const double v[3], double out[3]) {
    for (int r = 0; r < 3; ++r) {
        out[r] = a.m[r][0] * v[0] + a.m[r][1] * v[1] + a.m[r][2] * v[2];
    }
}

namespace {

// Value of key `key`, part (0 = in-tangent, 1 = value, 2 = out-tangent) of a channel with K
// components per value.
const float* keyValue(const GltfChannel& ch, size_t k, size_t part, size_t K) {
    const size_t base = ch.interpolation == GltfInterp::CubicSpline ? (k * 3 + part) * K : k * K;
    return ch.values.data() + base;
}

void sampleChannel(const GltfChannel& ch, double t, double out[4]) {
    const size_t K = ch.path == GltfPath::Rotation ? 4 : 3;
    const size_t n = ch.times.size();
    if (n == 0) return;
    const double first = ch.times.front();
    const double last = ch.times.back();
    t = std::clamp(t, first, last);
    // Key k = the last with times[k] <= t.
    const auto it = std::upper_bound(ch.times.begin(), ch.times.end(), t,
                                     [](double tv, float x) { return tv < static_cast<double>(x); });
    size_t k = it == ch.times.begin() ? 0 : static_cast<size_t>(it - ch.times.begin()) - 1;
    if (k + 1 >= n) {
        const float* v = keyValue(ch, n - 1, 1, K);
        for (size_t c = 0; c < K; ++c) out[c] = v[c];
        return;
    }
    const double t0 = ch.times[k];
    const double t1 = ch.times[k + 1];
    const double dt = t1 - t0;
    const double u = (t - t0) / dt;
    if (ch.interpolation == GltfInterp::Step) {
        const float* v = keyValue(ch, k, 1, K);
        for (size_t c = 0; c < K; ++c) out[c] = v[c];
        return;
    }
    if (ch.interpolation == GltfInterp::Linear) {
        const float* a = keyValue(ch, k, 1, K);
        const float* b = keyValue(ch, k + 1, 1, K);
        if (K == 4) {
            double q1[4] = {b[0], b[1], b[2], b[3]};
            const double d = double(a[0]) * q1[0] + double(a[1]) * q1[1] + double(a[2]) * q1[2] + double(a[3]) * q1[3];
            if (d < 0.0) {
                for (double& c : q1) c = -c;
            }
            double q[4];
            for (size_t c = 0; c < 4; ++c) q[c] = (1.0 - u) * a[c] + u * q1[c];
            const double len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
            for (size_t c = 0; c < 4; ++c) out[c] = len > 0.0 ? q[c] / len : double(a[c]);
        } else {
            for (size_t c = 0; c < K; ++c) out[c] = (1.0 - u) * a[c] + u * b[c];
        }
        return;
    }
    // CubicSpline: Hermite with tangents scaled by dt.
    const float* p0 = keyValue(ch, k, 1, K);
    const float* m0 = keyValue(ch, k, 2, K);
    const float* p1 = keyValue(ch, k + 1, 1, K);
    const float* m1 = keyValue(ch, k + 1, 0, K);
    const double s = u, s2 = s * s, s3 = s2 * s;
    const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
    const double h10 = s3 - 2.0 * s2 + s;
    const double h01 = -2.0 * s3 + 3.0 * s2;
    const double h11 = s3 - s2;
    for (size_t c = 0; c < K; ++c) {
        out[c] = h00 * p0[c] + h10 * dt * m0[c] + h01 * p1[c] + h11 * dt * m1[c];
    }
    if (K == 4) {
        const double len = std::sqrt(out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]);
        if (len > 0.0) {
            for (size_t c = 0; c < 4; ++c) out[c] /= len;
        }
    }
}

} // namespace

void evaluatePose(const GltfModel& model, int32_t animation, double time, std::vector<Affine>& local) {
    const size_t n = model.nodes.size();
    std::vector<Trs> trs(n);
    for (size_t i = 0; i < n; ++i) trs[i] = model.nodes[i].trs;
    if (animation >= 0 && static_cast<size_t>(animation) < model.animations.size()) {
        for (const GltfChannel& ch : model.animations[static_cast<size_t>(animation)].channels) {
            const size_t node = static_cast<size_t>(ch.node);
            if (ch.node < 0 || node >= n || model.nodes[node].hasMatrix) continue;
            double v[4] = {0.0, 0.0, 0.0, 0.0};
            sampleChannel(ch, time, v);
            Trs& tr = trs[node];
            switch (ch.path) {
            case GltfPath::Translation:
                for (int c = 0; c < 3; ++c) tr.t[c] = v[c];
                break;
            case GltfPath::Rotation:
                for (int c = 0; c < 4; ++c) tr.r[c] = v[c];
                break;
            case GltfPath::Scale:
                for (int c = 0; c < 3; ++c) tr.s[c] = v[c];
                break;
            }
        }
    }
    local.resize(n);
    for (size_t i = 0; i < n; ++i) {
        local[i] = model.nodes[i].hasMatrix ? model.nodes[i].matrix : affineFromTrs(trs[i]);
    }
}

void worldTransforms(const GltfModel& model, const std::vector<Affine>& local, std::vector<Affine>& world) {
    const size_t n = model.nodes.size();
    world = local;
    world.resize(n);
    std::vector<uint8_t> visited(n, 0);
    std::vector<int32_t> stack;
    for (int32_t root : model.roots) {
        if (root < 0 || static_cast<size_t>(root) >= n || visited[static_cast<size_t>(root)]) continue;
        visited[static_cast<size_t>(root)] = 1;
        stack.push_back(root);
        while (!stack.empty()) {
            const size_t node = static_cast<size_t>(stack.back());
            stack.pop_back();
            for (int32_t c : model.nodes[node].children) {
                const size_t child = static_cast<size_t>(c);
                if (child >= n || visited[child]) continue;
                visited[child] = 1;
                world[child] = affineMultiply(world[node], local[child]);
                stack.push_back(c);
            }
        }
    }
}

std::vector<Affine> restPose(const GltfModel& model) {
    std::vector<Affine> local;
    std::vector<Affine> world;
    evaluatePose(model, -1, 0.0, local);
    worldTransforms(model, local, world);
    return world;
}

} // namespace tv::content
