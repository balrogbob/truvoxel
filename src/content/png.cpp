#include "content/png.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>

namespace tv::content {

namespace {

// ---- Checksums ------------------------------------------------------------------------------

std::array<uint32_t, 256> makeCrcTable() {
    std::array<uint32_t, 256> table{};
    for (uint32_t n = 0; n < 256; ++n) {
        uint32_t c = n;
        for (int k = 0; k < 8; ++k)
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        table[n] = c;
    }
    return table;
}

uint32_t be32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

uint32_t be16(const uint8_t* p) {
    return (uint32_t(p[0]) << 8) | uint32_t(p[1]);
}

// Chunk type as a big-endian word, so it can be compared with a literal.
constexpr uint32_t tag(const char* s) {
    return (uint32_t(uint8_t(s[0])) << 24) | (uint32_t(uint8_t(s[1])) << 16) |
           (uint32_t(uint8_t(s[2])) << 8) | uint32_t(uint8_t(s[3]));
}

// ---- Bit reader (LSB-first, as DEFLATE) -----------------------------------------------------

class BitReader {
public:
    explicit BitReader(std::span<const uint8_t> in) : m_in(in) {}

    // Next k bits (k <= 32) without consuming them; bits past the end read as zero.
    uint32_t peek(uint32_t k) {
        if (m_cnt < k)
            refill();
        return static_cast<uint32_t>(m_buf & ((uint64_t(1) << k) - 1));
    }
    void drop(uint32_t k) {
        m_buf >>= k;
        m_cnt -= k;
    }
    uint32_t get(uint32_t k) {
        const uint32_t v = peek(k);
        drop(k);
        return v;
    }
    void alignToByte() { drop(m_cnt % 8); }

    // True once more bits have been consumed than the input holds.
    bool overrun() const { return bitsUsed() > uint64_t(m_in.size()) * 8; }
    uint64_t bitsUsed() const { return uint64_t(m_pos) * 8 - m_cnt; }

    // Byte index of the next unread byte (valid when byte aligned).
    size_t bytePos() const { return static_cast<size_t>(bitsUsed() / 8); }
    void seekBytes(size_t p) {
        m_pos = p;
        m_buf = 0;
        m_cnt = 0;
    }
    std::span<const uint8_t> input() const { return m_in; }

private:
    void refill() {
        while (m_cnt <= 56) {
            const uint64_t b = m_pos < m_in.size() ? m_in[m_pos] : 0;
            ++m_pos;
            m_buf |= b << m_cnt;
            m_cnt += 8;
        }
    }

    std::span<const uint8_t> m_in;
    size_t m_pos = 0;
    uint64_t m_buf = 0;
    uint32_t m_cnt = 0;
};

// ---- Canonical Huffman decoding -------------------------------------------------------------

// Single-level lookup table indexed by the next `bits` input bits. Entry: symbol << 4 | length,
// 0 for a bit pattern that is not a code (incomplete code).
struct Huffman {
    std::vector<uint16_t> table;
    uint32_t bits = 0;
};

// Builds the table for code lengths lens[0..n). Returns nullptr on success, else the reason.
// An empty code (all lengths 0) is allowed only when allowEmpty; an incomplete code is allowed
// only when its longest length is 1 (a single one-bit code, as zlib allows).
const char* buildHuffman(const uint8_t* lens, size_t n, bool allowEmpty, Huffman& h) {
    uint32_t count[16] = {};
    uint32_t maxLen = 0;
    for (size_t i = 0; i < n; ++i) {
        ++count[lens[i]];
        maxLen = std::max<uint32_t>(maxLen, lens[i]);
    }
    count[0] = 0;

    int64_t left = 1;
    for (uint32_t len = 1; len <= 15; ++len) {
        left = (left << 1) - count[len];
        if (left < 0)
            return "over-subscribed code";
    }
    if (left > 0) {
        if (maxLen == 0 && allowEmpty) {
            h.bits = 0;
            h.table.assign(1, 0);
            return nullptr;
        }
        if (maxLen != 1)
            return "incomplete code";
    }

    uint32_t nextCode[16] = {};
    uint32_t code = 0;
    for (uint32_t bits = 1; bits <= 15; ++bits) {
        code = (code + count[bits - 1]) << 1;
        nextCode[bits] = code;
    }

    h.bits = maxLen;
    h.table.assign(size_t(1) << maxLen, 0);
    for (size_t sym = 0; sym < n; ++sym) {
        const uint32_t len = lens[sym];
        if (len == 0)
            continue;
        const uint32_t c = nextCode[len]++;
        uint32_t rev = 0; // DEFLATE stores Huffman codes most significant bit first
        for (uint32_t i = 0; i < len; ++i)
            rev |= ((c >> i) & 1u) << (len - 1 - i);
        const uint16_t entry = static_cast<uint16_t>((sym << 4) | len);
        for (uint32_t idx = rev; idx < (1u << maxLen); idx += (1u << len))
            h.table[idx] = entry;
    }
    return nullptr;
}

bool decodeSymbol(BitReader& br, const Huffman& h, uint32_t& sym) {
    const uint16_t e = h.table[br.peek(h.bits)];
    const uint32_t len = e & 15u;
    if (len == 0)
        return false;
    br.drop(len);
    sym = e >> 4;
    return true;
}

const Huffman& fixedLiteralCode() {
    static const Huffman h = [] {
        uint8_t lens[288];
        for (int i = 0; i < 288; ++i)
            lens[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
        Huffman x;
        buildHuffman(lens, 288, false, x);
        return x;
    }();
    return h;
}

const Huffman& fixedDistanceCode() {
    static const Huffman h = [] {
        uint8_t lens[32];
        std::fill(std::begin(lens), std::end(lens), uint8_t(5));
        Huffman x;
        buildHuffman(lens, 32, false, x);
        return x;
    }();
    return h;
}

// ---- Inflate --------------------------------------------------------------------------------

constexpr uint16_t kLengthBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                      31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr uint8_t kLengthExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                      2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr uint16_t kDistBase[30] = {1,   2,   3,   4,   5,   7,    9,    13,   17,   25,
                                    33,  49,  65,  97,  129, 193,  257,  385,  513,  769,
                                    1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6,
                                    6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

// Decodes literal/length and distance symbols until end-of-block. `base` is the output size
// when the stream started; maxOutput counts bytes produced since then. Returns nullptr on success.
const char* inflateCodes(BitReader& br, std::vector<uint8_t>& out, size_t maxOutput, size_t base,
                         const Huffman& lit, const Huffman& dist) {
    while (true) {
        if (br.overrun())
            return "truncated input";
        uint32_t sym = 0;
        if (!decodeSymbol(br, lit, sym))
            return "invalid literal/length code";
        if (sym < 256) {
            if (out.size() - base >= maxOutput)
                return "output exceeds maxOutput";
            out.push_back(static_cast<uint8_t>(sym));
            continue;
        }
        if (sym == 256)
            return nullptr;
        if (sym > 285)
            return "invalid literal/length symbol";

        const uint32_t lenIdx = sym - 257;
        const size_t len = kLengthBase[lenIdx] + br.get(kLengthExtra[lenIdx]);

        uint32_t dsym = 0;
        if (!decodeSymbol(br, dist, dsym))
            return "invalid distance code";
        if (dsym >= 30)
            return "invalid distance symbol";
        const size_t distance = kDistBase[dsym] + br.get(kDistExtra[dsym]);
        if (br.overrun())
            return "truncated input";

        const size_t produced = out.size() - base;
        if (distance > produced)
            return "distance too far back";
        if (len > maxOutput - produced)
            return "output exceeds maxOutput";
        size_t from = out.size() - distance;
        for (size_t i = 0; i < len; ++i) {
            const uint8_t b = out[from + i]; // copy one byte at a time: overlap is allowed
            out.push_back(b);
        }
    }
}

const char* readDynamicTables(BitReader& br, Huffman& lit, Huffman& dist) {
    const uint32_t hlit = br.get(5) + 257;
    const uint32_t hdist = br.get(5) + 1;
    const uint32_t hclen = br.get(4) + 4;
    if (hlit > 286 || hdist > 30)
        return "bad code counts"; // zlib's limits: literal/length codes 286 max, distance codes 30 max

    static constexpr uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5,
                                           11, 4, 12, 3, 13, 2, 14, 1, 15};
    uint8_t clens[19] = {};
    for (uint32_t i = 0; i < hclen; ++i)
        clens[kOrder[i]] = static_cast<uint8_t>(br.get(3));
    if (br.overrun())
        return "truncated input";
    Huffman clCode;
    if (buildHuffman(clens, 19, false, clCode) != nullptr)
        return "invalid code length code";

    uint8_t lens[288 + 32] = {};
    const uint32_t total = hlit + hdist;
    uint32_t i = 0;
    while (i < total) {
        uint32_t sym = 0;
        if (!decodeSymbol(br, clCode, sym))
            return "invalid code length code";
        if (br.overrun())
            return "truncated input";
        if (sym < 16) {
            lens[i++] = static_cast<uint8_t>(sym);
            continue;
        }
        uint32_t repeat = 0;
        uint8_t value = 0;
        if (sym == 16) {
            if (i == 0)
                return "repeat with no previous code length";
            value = lens[i - 1];
            repeat = 3 + br.get(2);
        } else if (sym == 17) {
            repeat = 3 + br.get(3);
        } else {
            repeat = 11 + br.get(7);
        }
        if (repeat > total - i)
            return "code lengths overflow";
        std::fill(lens + i, lens + i + repeat, value);
        i += repeat;
    }
    if (br.overrun())
        return "truncated input";
    if (lens[256] == 0)
        return "missing end-of-block code";
    if (buildHuffman(lens, hlit, false, lit) != nullptr)
        return "invalid literal/length code";
    if (buildHuffman(lens + hlit, hdist, true, dist) != nullptr)
        return "invalid distance code";
    return nullptr;
}

// Decodes DEFLATE blocks until the final one. Returns nullptr on success, else the reason.
const char* inflateBlocks(BitReader& br, std::vector<uint8_t>& out, size_t maxOutput, size_t base) {
    bool last = false;
    while (!last) {
        if (br.overrun())
            return "truncated input";
        last = br.get(1) != 0;
        const uint32_t type = br.get(2);
        if (br.overrun())
            return "truncated input";

        if (type == 0) {
            br.alignToByte();
            const uint32_t len = br.get(16);
            const uint32_t nlen = br.get(16);
            if (br.overrun())
                return "truncated input";
            if (len != (~nlen & 0xFFFFu))
                return "stored block LEN/NLEN mismatch";
            const size_t start = br.bytePos();
            const auto in = br.input();
            if (start + len > in.size())
                return "truncated input";
            if (out.size() - base + len > maxOutput)
                return "output exceeds maxOutput";
            out.insert(out.end(), in.begin() + start, in.begin() + start + len);
            br.seekBytes(start + len);
        } else if (type == 1) {
            if (const char* e = inflateCodes(br, out, maxOutput, base, fixedLiteralCode(),
                                             fixedDistanceCode()))
                return e;
        } else if (type == 2) {
            Huffman lit, dist;
            if (const char* e = readDynamicTables(br, lit, dist))
                return e;
            if (const char* e = inflateCodes(br, out, maxOutput, base, lit, dist))
                return e;
        } else {
            return "invalid block type";
        }
    }
    if (br.overrun())
        return "truncated input";
    return nullptr;
}

// ---- PNG helpers ----------------------------------------------------------------------------

constexpr uint8_t kPngSignature[8] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};

uint32_t channelsOf(uint8_t colorType) {
    switch (colorType) {
    case 0: return 1;
    case 2: return 3;
    case 3: return 1;
    case 4: return 2;
    default: return 4; // 6
    }
}

// Whether `depth` is allowed for `colorType` by the PNG specification.
bool depthAllowed(uint8_t colorType, uint8_t depth) {
    switch (colorType) {
    case 0: return depth == 1 || depth == 2 || depth == 4 || depth == 8 || depth == 16;
    case 2: return depth == 8 || depth == 16;
    case 3: return depth == 1 || depth == 2 || depth == 4 || depth == 8;
    case 4: return depth == 8 || depth == 16;
    case 6: return depth == 8 || depth == 16;
    default: return false;
    }
}

struct PngData {
    bool haveIhdr = false;
    uint32_t width = 0;
    uint32_t height = 0;
    uint8_t depth = 0;
    uint8_t colorType = 0;
    uint8_t interlace = 0;
    bool havePlte = false;
    std::vector<uint8_t> plte;   // RGB triples
    bool haveTrns = false;
    std::vector<uint8_t> trns;   // raw tRNS payload
    std::vector<uint8_t> idat;   // concatenated IDAT payloads
};

std::string chunkName(uint32_t type) {
    std::string s(4, '?');
    for (int i = 0; i < 4; ++i)
        s[i] = static_cast<char>((type >> (24 - 8 * i)) & 0xFF);
    return s;
}

// Parses and validates the IHDR payload (13 bytes).
std::string parseIhdr(const uint8_t* data, PngData& d) {
    d.width = be32(data);
    d.height = be32(data + 4);
    d.depth = data[8];
    d.colorType = data[9];
    const uint8_t compression = data[10];
    const uint8_t filter = data[11];
    d.interlace = data[12];
    if (d.width == 0 || d.height == 0 || d.width > kPngMaxDimension || d.height > kPngMaxDimension)
        return "bad image dimensions";
    if (uint64_t(d.width) * d.height > kPngMaxPixels)
        return "image too large";
    if (!depthAllowed(d.colorType, d.depth))
        return "invalid bit depth for colour type";
    if (compression != 0)
        return "unsupported compression method";
    if (filter != 0)
        return "unsupported filter method";
    if (d.interlace > 1)
        return "unsupported interlace method";
    d.haveIhdr = true;
    return "";
}

// Walks the chunk sequence, checking every CRC and gathering the data needed for decoding.
std::string readChunks(std::span<const uint8_t> bytes, PngData& d) {
    if (bytes.size() < 8 || std::memcmp(bytes.data(), kPngSignature, 8) != 0)
        return "bad signature";

    size_t p = 8;
    bool sawIdat = false;
    bool idatDone = false; // a non-IDAT chunk followed the IDAT run
    bool sawEnd = false;
    while (!sawEnd) {
        if (bytes.size() - p < 12)
            return "truncated (missing IEND)";
        const uint32_t len = be32(bytes.data() + p);
        const uint32_t type = be32(bytes.data() + p + 4);
        if (len > 0x7FFFFFFFu)
            return "chunk too long";
        if (bytes.size() - p - 12 < len)
            return "truncated " + chunkName(type) + " chunk";
        const uint8_t* data = bytes.data() + p + 8;
        const uint32_t want = be32(data + len);
        if (crc32(bytes.subspan(p + 4, size_t(len) + 4)) != want)
            return "bad CRC in " + chunkName(type) + " chunk";

        if (!d.haveIhdr && type != tag("IHDR"))
            return "missing IHDR";
        if (type == tag("IHDR")) {
            if (d.haveIhdr)
                return "duplicate IHDR";
            if (len != 13)
                return "bad IHDR length";
            if (std::string err = parseIhdr(data, d); !err.empty())
                return err;
        } else if (type == tag("IDAT")) {
            if (idatDone)
                return "IDAT chunks not consecutive";
            sawIdat = true;
            d.idat.insert(d.idat.end(), data, data + len);
        } else {
            if (sawIdat)
                idatDone = true;
            if (type == tag("IEND")) {
                sawEnd = true;
            } else if (type == tag("PLTE")) {
                if (sawIdat)
                    return "PLTE after IDAT";
                if (d.havePlte)
                    return "duplicate PLTE";
                if (len == 0 || len % 3 != 0 || len > 768)
                    return "bad PLTE length";
                d.plte.assign(data, data + len);
                d.havePlte = true;
            } else if (type == tag("tRNS")) {
                if (sawIdat)
                    return "tRNS after IDAT";
                if (d.haveTrns)
                    return "duplicate tRNS";
                d.trns.assign(data, data + len);
                d.haveTrns = true;
            } else if ((type >> 24) & 0x20) {
                // Ancillary chunk (lowercase first letter): skipped.
            } else {
                return "unknown critical chunk " + chunkName(type);
            }
        }
        p += 12 + size_t(len);
    }
    if (!d.haveIhdr)
        return "missing IHDR";
    if (!sawIdat)
        return "missing IDAT";
    return "";
}

struct PassGeometry {
    uint32_t x0, y0, dx, dy; // origin and step in the full image
    uint32_t pw, ph;         // pass size in pixels (0 means the pass is absent)
};

std::vector<PassGeometry> makePasses(uint32_t w, uint32_t h, bool adam7) {
    // Adam7 (x0, y0, dx, dy) for the seven passes.
    static constexpr uint32_t kAdam7[7][4] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
                                              {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    std::vector<PassGeometry> passes;
    const uint32_t count = adam7 ? 7 : 1;
    for (uint32_t i = 0; i < count; ++i) {
        PassGeometry g{0, 0, 1, 1, w, h};
        if (adam7) {
            g.x0 = kAdam7[i][0];
            g.y0 = kAdam7[i][1];
            g.dx = kAdam7[i][2];
            g.dy = kAdam7[i][3];
            g.pw = w > g.x0 ? (w - g.x0 + g.dx - 1) / g.dx : 0;
            g.ph = h > g.y0 ? (h - g.y0 + g.dy - 1) / g.dy : 0;
        }
        passes.push_back(g);
    }
    return passes;
}

size_t rowBytesFor(uint32_t pixels, uint32_t channels, uint32_t depth) {
    return (size_t(pixels) * channels * depth + 7) / 8;
}

// Sample `idx` of a scanline (MSB first within each byte), at the given bit depth.
uint32_t sampleAt(const uint8_t* row, size_t idx, uint32_t depth) {
    if (depth == 8)
        return row[idx];
    if (depth == 16)
        return be16(row + 2 * idx);
    const size_t bit = idx * depth;
    const uint32_t shift = 8 - depth - static_cast<uint32_t>(bit & 7);
    return (uint32_t(row[bit >> 3]) >> shift) & ((1u << depth) - 1u);
}

// Sample value at `depth` bits converted to 8 bits (exact for the depths PNG allows).
uint8_t to8(uint32_t v, uint32_t depth) {
    if (depth == 16)
        return static_cast<uint8_t>(v >> 8);
    if (depth == 8)
        return static_cast<uint8_t>(v);
    return static_cast<uint8_t>(v * 255u / ((1u << depth) - 1u));
}

uint8_t paeth(uint8_t a, uint8_t b, uint8_t c) {
    const int p = int(a) + int(b) - int(c);
    const int pa = std::abs(p - int(a));
    const int pb = std::abs(p - int(b));
    const int pc = std::abs(p - int(c));
    if (pa <= pb && pa <= pc)
        return a;
    if (pb <= pc)
        return b;
    return c;
}

// Reverses the scanline filter in place. `prev` is the previous reconstructed row (zeros for
// the first row of a pass). bpp is the filter byte distance (at least 1).
void unfilterRow(uint8_t filter, uint8_t* cur, const uint8_t* prev, size_t n, size_t bpp) {
    switch (filter) {
    case 1:
        for (size_t i = bpp; i < n; ++i)
            cur[i] = static_cast<uint8_t>(cur[i] + cur[i - bpp]);
        break;
    case 2:
        for (size_t i = 0; i < n; ++i)
            cur[i] = static_cast<uint8_t>(cur[i] + prev[i]);
        break;
    case 3:
        for (size_t i = 0; i < n; ++i) {
            const uint32_t left = i >= bpp ? cur[i - bpp] : 0u;
            cur[i] = static_cast<uint8_t>(cur[i] + ((left + prev[i]) >> 1));
        }
        break;
    case 4:
        for (size_t i = 0; i < n; ++i) {
            const uint8_t a = i >= bpp ? cur[i - bpp] : 0;
            const uint8_t c = i >= bpp ? prev[i - bpp] : 0;
            cur[i] = static_cast<uint8_t>(cur[i] + paeth(a, prev[i], c));
        }
        break;
    default:
        break; // filter 0: none
    }
}

// Converts pixel x of an unfiltered row to RGBA8. Returns false for a palette index out of range.
bool convertPixel(const PngData& d, uint32_t entries, const uint8_t* row, uint32_t x,
                  uint8_t* px) {
    const uint32_t ch = channelsOf(d.colorType);
    const uint32_t depth = d.depth;
    const size_t base = size_t(x) * ch;
    const bool keyed = d.haveTrns;
    switch (d.colorType) {
    case 0: {
        const uint32_t g = sampleAt(row, base, depth);
        const uint32_t key = keyed ? be16(d.trns.data()) : 0u;
        const uint8_t v = to8(g, depth);
        px[0] = px[1] = px[2] = v;
        px[3] = (keyed && g == key) ? 0 : 255;
        return true;
    }
    case 2: {
        const uint32_t r = sampleAt(row, base, depth);
        const uint32_t g = sampleAt(row, base + 1, depth);
        const uint32_t b = sampleAt(row, base + 2, depth);
        bool transparent = false;
        if (keyed) {
            transparent = r == be16(d.trns.data()) && g == be16(d.trns.data() + 2) &&
                          b == be16(d.trns.data() + 4);
        }
        px[0] = to8(r, depth);
        px[1] = to8(g, depth);
        px[2] = to8(b, depth);
        px[3] = transparent ? 0 : 255;
        return true;
    }
    case 3: {
        const uint32_t idx = sampleAt(row, base, depth);
        if (idx >= entries)
            return false;
        px[0] = d.plte[3 * idx];
        px[1] = d.plte[3 * idx + 1];
        px[2] = d.plte[3 * idx + 2];
        px[3] = idx < d.trns.size() ? d.trns[idx] : 255;
        return true;
    }
    case 4: {
        const uint8_t g = to8(sampleAt(row, base, depth), depth);
        px[0] = px[1] = px[2] = g;
        px[3] = to8(sampleAt(row, base + 1, depth), depth);
        return true;
    }
    default: { // 6
        px[0] = to8(sampleAt(row, base, depth), depth);
        px[1] = to8(sampleAt(row, base + 1, depth), depth);
        px[2] = to8(sampleAt(row, base + 2, depth), depth);
        px[3] = to8(sampleAt(row, base + 3, depth), depth);
        return true;
    }
    }
}

// Decodes validated chunk data into `out`. Returns "" on success, else the reason.
std::string decodeImage(const PngData& d, Image& out) {
    if (d.colorType == 3 && !d.havePlte)
        return "missing PLTE for palette image";
    const uint32_t entries = static_cast<uint32_t>(d.plte.size() / 3);
    if (d.haveTrns) {
        if (d.colorType == 0 && d.trns.size() != 2)
            return "bad tRNS length";
        if (d.colorType == 2 && d.trns.size() != 6)
            return "bad tRNS length";
        if (d.colorType == 3 && d.trns.size() > entries)
            return "tRNS longer than PLTE";
    }

    const uint32_t ch = channelsOf(d.colorType);
    const auto passes = makePasses(d.width, d.height, d.interlace == 1);
    size_t expected = 0;
    for (const auto& g : passes) {
        if (g.pw == 0 || g.ph == 0)
            continue;
        expected += size_t(g.ph) * (1 + rowBytesFor(g.pw, ch, d.depth));
    }

    std::vector<uint8_t> raw;
    std::string zerr;
    if (!zlibDecompress(d.idat, raw, expected, &zerr)) {
        if (zerr.find("maxOutput") != std::string::npos)
            return "too much image data";
        if (zerr.find("truncated") != std::string::npos)
            return "too little image data";
        return zerr;
    }
    if (raw.size() < expected)
        return "too little image data";
    if (raw.size() > expected)
        return "too much image data";

    out.width = d.width;
    out.height = d.height;
    out.rgba.assign(size_t(d.width) * d.height * 4, 0);

    const size_t bpp = std::max<size_t>(1, (ch * d.depth) / 8);
    size_t off = 0;
    for (const auto& g : passes) {
        if (g.pw == 0 || g.ph == 0)
            continue;
        const size_t rowBytes = rowBytesFor(g.pw, ch, d.depth);
        std::vector<uint8_t> prev(rowBytes, 0), cur(rowBytes, 0);
        for (uint32_t y = 0; y < g.ph; ++y) {
            const uint8_t filter = raw[off++];
            if (filter > 4)
                return "bad filter type " + std::to_string(filter);
            std::copy_n(raw.data() + off, rowBytes, cur.data());
            off += rowBytes;
            unfilterRow(filter, cur.data(), prev.data(), rowBytes, bpp);

            const size_t rowY = size_t(g.y0) + size_t(y) * g.dy;
            for (uint32_t x = 0; x < g.pw; ++x) {
                uint8_t px[4];
                if (!convertPixel(d, entries, cur.data(), x, px))
                    return "palette index out of range";
                const size_t rowX = size_t(g.x0) + size_t(x) * g.dx;
                std::copy_n(px, 4, out.rgba.data() + (rowY * d.width + rowX) * 4);
            }
            std::swap(prev, cur);
        }
    }
    return "";
}

} // namespace

// ---- Public functions -----------------------------------------------------------------------

bool inflateRaw(std::span<const uint8_t> in, std::vector<uint8_t>& out, size_t maxOutput,
                size_t* consumed, std::string* error) {
    const size_t base = out.size();
    BitReader br(in);
    if (const char* e = inflateBlocks(br, out, maxOutput, base)) {
        out.resize(base);
        if (error)
            *error = std::string("inflate: ") + e;
        return false;
    }
    if (consumed)
        *consumed = static_cast<size_t>((br.bitsUsed() + 7) / 8);
    return true;
}

bool zlibDecompress(std::span<const uint8_t> in, std::vector<uint8_t>& out, size_t maxOutput,
                    std::string* error) {
    if (in.size() < 2) {
        if (error)
            *error = "zlib: truncated header";
        return false;
    }
    const uint8_t cmf = in[0];
    const uint8_t flg = in[1];
    if ((cmf & 0x0F) != 8) {
        if (error)
            *error = "zlib: unsupported compression method";
        return false;
    }
    if ((cmf >> 4) > 7) {
        if (error)
            *error = "zlib: invalid window size";
        return false;
    }
    if (((uint32_t(cmf) << 8) | flg) % 31 != 0) {
        if (error)
            *error = "zlib: bad header check";
        return false;
    }
    if (flg & 0x20) {
        if (error)
            *error = "zlib: preset dictionary not supported";
        return false;
    }

    const size_t base = out.size();
    size_t used = 0;
    if (!inflateRaw(in.subspan(2), out, maxOutput, &used, error))
        return false;

    const size_t adlerPos = 2 + used;
    if (in.size() - adlerPos < 4) {
        out.resize(base);
        if (error)
            *error = "zlib: truncated adler32";
        return false;
    }
    const uint32_t want = be32(in.data() + adlerPos);
    const std::span<const uint8_t> produced(out.data() + base, out.size() - base);
    if (adler32(produced) != want) {
        out.resize(base);
        if (error)
            *error = "zlib: adler32 mismatch";
        return false;
    }
    return true;
}

uint32_t crc32(std::span<const uint8_t> data) {
    static const std::array<uint32_t, 256> table = makeCrcTable();
    uint32_t c = 0xFFFFFFFFu;
    for (uint8_t b : data)
        c = table[(c ^ b) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

uint32_t adler32(std::span<const uint8_t> data) {
    constexpr uint32_t kMod = 65521;
    constexpr size_t kChunk = 5552; // largest run that cannot overflow 32-bit sums
    uint32_t a = 1, b = 0;
    size_t i = 0;
    while (i < data.size()) {
        const size_t end = std::min(data.size(), i + kChunk);
        for (; i < end; ++i) {
            a += data[i];
            b += a;
        }
        a %= kMod;
        b %= kMod;
    }
    return (b << 16) | a;
}

bool decodePng(std::span<const uint8_t> bytes, Image& out, std::string* error) {
    out = Image{};
    PngData d;
    std::string err = readChunks(bytes, d);
    if (err.empty())
        err = decodeImage(d, out);
    if (!err.empty()) {
        out = Image{};
        if (error)
            *error = "png: " + err;
        return false;
    }
    return true;
}

} // namespace tv::content
