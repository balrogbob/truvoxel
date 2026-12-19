// M13: PNG decoder, inflate/zlib and checksum tests (src/content/png.cpp, png.hpp).
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

#include "content/png.hpp"
#include "test.hpp"

namespace {

using tv::content::adler32;
using tv::content::crc32;
using tv::content::decodePng;
using tv::content::Image;
using tv::content::inflateRaw;
using tv::content::zlibDecompress;

using Bytes = std::vector<uint8_t>;

// Deflate vectors from Python's zlib (level 0 / 9, raw or zlib-wrapped). The dynamic and
// long-reference inputs are rebuilt in C++ with the same LCG (see lcgBytes).
// Stored block (level 0) of "hello stored".
inline constexpr uint8_t kStoredRaw[] = {
    0x01, 0x0c, 0x00, 0xf3, 0xff, 0x68, 0x65, 0x6c, 0x6c, 0x6f, 0x20, 0x73, 0x74, 0x6f, 0x72, 0x65,
    0x64,
};

// Fixed-Huffman block of "abcabcabcabcabc" (level 9).
inline constexpr uint8_t kFixedRaw[] = {
    0x4b, 0x4c, 0x4a, 0x4e, 0x44, 0x42, 0x00,
};

// Dynamic-Huffman block of 2500 bytes: lcg(seed 12345, alphabet "abcd").
inline constexpr uint8_t kDynamicRaw[] = {
    0x45, 0x96, 0x0b, 0x76, 0xc3, 0x30, 0x08, 0x04, 0xcf, 0xca, 0xe7, 0xfe, 0x67, 0xa8, 0x76, 0x06,
    0xa7, 0x2f, 0x69, 0x63, 0x4b, 0x18, 0x16, 0x58, 0x56, 0xae, 0xea, 0xd9, 0xee, 0x99, 0xae, 0x9d,
    0xdd, 0xea, 0xf7, 0xd9, 0xce, 0x6f, 0x65, 0x67, 0xde, 0xea, 0x5b, 0x9e, 0xb7, 0xd0, 0x31, 0x79,
    0x3f, 0xef, 0xdb, 0x6f, 0x71, 0x58, 0x7b, 0x96, 0xf5, 0xd6, 0x63, 0x15, 0xb3, 0x77, 0x15, 0xbb,
    0xad, 0xb7, 0xc9, 0x62, 0x16, 0xe6, 0x7d, 0x9f, 0x9f, 0xe7, 0xeb, 0xdd, 0xf7, 0xee, 0xbe, 0xdb,
    0x5c, 0xe7, 0xd1, 0x17, 0xe1, 0xad, 0x27, 0x66, 0xb1, 0xff, 0x1e, 0xe2, 0xea, 0x39, 0x7d, 0x76,
    0xef, 0xee, 0x79, 0x1a, 0x42, 0x3e, 0x94, 0xef, 0x0a, 0x97, 0xcf, 0x19, 0x21, 0xb3, 0x5a, 0xb9,
    0x25, 0xcc, 0x73, 0x5b, 0x03, 0xf4, 0xec, 0x3f, 0xef, 0xcf, 0x4b, 0x09, 0xfe, 0xdd, 0x25, 0xbc,
    0x7f, 0x78, 0x22, 0x95, 0xec, 0x25, 0x8b, 0x1a, 0x8a, 0x10, 0xec, 0x09, 0x9a, 0x6c, 0x05, 0x15,
    0x0f, 0xfa, 0x25, 0x83, 0xe7, 0x6d, 0x70, 0xce, 0xae, 0xa6, 0x85, 0x83, 0x20, 0x19, 0xf6, 0x63,
    0x30, 0xe4, 0xbe, 0x49, 0x3d, 0x19, 0xc7, 0xbd, 0xb8, 0x70, 0x45, 0x8e, 0x24, 0x9b, 0xdc, 0x93,
    0x2e, 0xa9, 0x24, 0x89, 0x11, 0xc8, 0x2e, 0x49, 0x50, 0x62, 0xd2, 0xde, 0x74, 0xc8, 0x7f, 0x94,
    0x9b, 0x4f, 0x5a, 0x03, 0xec, 0x3c, 0xf5, 0x22, 0x04, 0xd7, 0xfb, 0xe4, 0x9b, 0x2e, 0x15, 0x0d,
    0xec, 0x2b, 0xb9, 0x40, 0xde, 0xd5, 0xb5, 0x6b, 0x03, 0xb6, 0x28, 0x28, 0x25, 0x4e, 0x59, 0x92,
    0x02, 0x88, 0x2b, 0xcf, 0x24, 0x83, 0x4e, 0x76, 0x14, 0x68, 0x69, 0xa9, 0x2d, 0xa2, 0xee, 0x4b,
    0x69, 0x8c, 0xfc, 0x39, 0x4a, 0x20, 0x9e, 0x1b, 0x50, 0xec, 0xe5, 0x9d, 0x72, 0xa4, 0x06, 0x4d,
    0x58, 0x7c, 0x76, 0x10, 0x85, 0x3b, 0xf1, 0x5b, 0x5e, 0x77, 0xba, 0x15, 0xf2, 0xb4, 0x18, 0x87,
    0xe6, 0xc6, 0xe1, 0xf3, 0xd5, 0xdd, 0x56, 0x2e, 0x0f, 0x07, 0x40, 0x6b, 0x9a, 0xb4, 0x62, 0x58,
    0x47, 0x8c, 0xe0, 0x48, 0xc2, 0x01, 0x49, 0x4b, 0x87, 0xff, 0xd0, 0x76, 0xa5, 0x29, 0xfb, 0xc1,
    0xbf, 0x94, 0xb1, 0xf7, 0xa8, 0x60, 0x53, 0x25, 0x34, 0x51, 0xf7, 0x82, 0x8e, 0x11, 0xf3, 0x40,
    0x4b, 0xfb, 0x40, 0xda, 0xfe, 0x7a, 0x24, 0x53, 0x0b, 0x22, 0x57, 0xeb, 0x17, 0xff, 0xc5, 0xc4,
    0x30, 0x57, 0x44, 0x81, 0x7f, 0x09, 0xde, 0x92, 0x8e, 0xa1, 0xb3, 0x70, 0x43, 0xa6, 0xd2, 0x8b,
    0x78, 0x90, 0xb0, 0x9d, 0x8c, 0x58, 0x25, 0x42, 0xea, 0x56, 0xe4, 0xc5, 0xe0, 0x41, 0x58, 0xb3,
    0xaf, 0x0f, 0x54, 0xca, 0x2c, 0x83, 0xf9, 0xe9, 0x4b, 0x02, 0xef, 0x4c, 0x22, 0x9d, 0xdf, 0x91,
    0xd3, 0xd6, 0x7f, 0x2d, 0x0e, 0xc3, 0x70, 0x8c, 0x2b, 0x01, 0x34, 0xad, 0xbc, 0xdd, 0xbd, 0x2e,
    0x2f, 0xa4, 0x82, 0x75, 0xcd, 0x50, 0x40, 0x2f, 0xfa, 0x0d, 0x2f, 0x3e, 0x31, 0xe1, 0xd9, 0x81,
    0x9c, 0x8c, 0x19, 0xb5, 0x61, 0x3a, 0x20, 0xc7, 0x3a, 0xba, 0xfb, 0x7d, 0xa9, 0xf4, 0xa0, 0x38,
    0x37, 0xee, 0x03, 0xba, 0xe3, 0x70, 0x72, 0x84, 0x5f, 0xbb, 0x73, 0xcd, 0x0f, 0x90, 0x66, 0xe6,
    0x52, 0xe0, 0xfa, 0x66, 0x08, 0x96, 0x43, 0x78, 0xac, 0x6d, 0xbb, 0xc4, 0x60, 0x28, 0xd8, 0x0c,
    0x29, 0xa9, 0x70, 0x03, 0x74, 0xe8, 0xfe, 0x8d, 0x3c, 0x8a, 0x23, 0x90, 0x70, 0x05, 0x05, 0x41,
    0x83, 0x7e, 0x15, 0x81, 0xbf, 0xf4, 0x84, 0x78, 0xba, 0x6c, 0xd5, 0xa4, 0x84, 0x48, 0x8a, 0x65,
    0xdb, 0x95, 0x41, 0x81, 0xf4, 0x37, 0x48, 0x2a, 0x14, 0x75, 0xb8, 0x05, 0x72, 0xf9, 0x8a, 0xd4,
    0xb2, 0x3c, 0x08, 0xfb, 0xa7, 0x57, 0x08, 0x5b, 0xdb, 0x25, 0x7b, 0x00, 0x21, 0x4f, 0xba, 0xf7,
    0x68, 0x02, 0x10, 0x96, 0x52, 0x43, 0x51, 0x32, 0xca, 0x26, 0x7c, 0x12, 0x58, 0x52, 0x94, 0x74,
    0x62, 0x47, 0xdf, 0xd0, 0x18, 0xf4, 0xdd, 0xc6, 0x63, 0x0a, 0xe7, 0x51, 0x51, 0xd2, 0x1e, 0xbd,
    0xd2, 0x23, 0xf3, 0xed, 0x55, 0x9e, 0x31, 0xaf, 0x4f, 0x0c, 0xbd, 0xa1, 0xe8, 0x73, 0xd6, 0x47,
    0x24, 0xcf, 0x9a, 0x8c, 0x73, 0x03, 0x69, 0xae, 0x33, 0x75, 0xb2, 0x82, 0x66, 0x1c, 0x5f, 0x21,
    0x0c, 0xa8, 0x1d, 0x66, 0xf8, 0x09, 0x71, 0x3d, 0x3a, 0x5a, 0x85, 0x1f, 0x5b, 0x55, 0xe2, 0x44,
    0x5c, 0x21, 0x50, 0xd3, 0x66, 0xe8, 0x1e, 0xb6, 0x28, 0x71, 0x08, 0x4d, 0x76, 0xe4, 0xbe, 0xc1,
    0x06, 0x3c, 0x2d, 0x0f, 0xd2, 0x57, 0xc8, 0xad, 0x76, 0x38, 0xb8, 0xf3, 0x13, 0xf0, 0xd3, 0xd1,
    0x41, 0x09, 0x9b, 0xfd, 0x70, 0x02, 0x57, 0x45, 0xf1, 0x3c, 0x10, 0x5b, 0xfc, 0x6b, 0x67, 0x89,
    0xb9, 0x28, 0x16, 0xee, 0x8e, 0x58, 0x8a, 0x0b, 0xb4, 0xe8, 0x9b, 0x3d, 0x07, 0x78, 0x3f, 0x2b,
    0xdb, 0xd5, 0x08, 0x17, 0x53, 0xe1, 0x49, 0x3c, 0xc7, 0xd6, 0xef, 0x60, 0x0d, 0xc7, 0xeb, 0x5f,
    0xf9, 0xee, 0x38, 0xae, 0x52, 0xd1, 0xca, 0x13, 0xe4, 0xf7, 0x5c, 0x7b, 0x80, 0xdb, 0x40, 0xce,
    0x95, 0xf5, 0xbc, 0x51, 0x9a, 0x89, 0xb3, 0x9e, 0x2a, 0xaa, 0xb4, 0x9a, 0x40, 0x49, 0x38, 0x78,
    0xc0, 0xe6, 0xc1, 0xee, 0x70, 0xdf, 0x64, 0xa4, 0x14, 0xa8, 0xb8, 0xe2, 0x80, 0x6c, 0xd2, 0x74,
    0x19, 0xe4, 0xa9, 0x8a, 0x9d, 0x23, 0x33, 0x37, 0xbb, 0xbc, 0x27, 0x78, 0x2a, 0x89, 0xa5, 0xf7,
    0xb4, 0xcc, 0xd9, 0xe8, 0x9b, 0x29, 0xe4, 0xd1, 0xc4, 0x8e, 0xe6, 0x8d, 0x6e, 0xf6, 0xa7, 0x4e,
    0x66, 0xc8, 0xcf, 0x94, 0x3a, 0xb6, 0x9f, 0xfa, 0xf3, 0x7a, 0x02, 0x6f, 0x91, 0x66, 0x87, 0x45,
    0x9e, 0x71, 0x3b, 0xe2, 0xd8, 0xb6, 0x09, 0xff, 0xec, 0xe7, 0x7d, 0xa5, 0xad, 0xe3, 0xb1, 0x03,
    0x12, 0xf9, 0x26, 0x84, 0xa0, 0xac, 0x13, 0xe2, 0xcc, 0x28, 0x41, 0x2b, 0x5b, 0xca, 0xa6, 0xd1,
    0x79, 0x5f, 0x80, 0x14, 0x46, 0xaa, 0xbe, 0x0a, 0x75, 0x79, 0xa6, 0xf3, 0xd2, 0x62, 0x03, 0x51,
    0x75, 0x46, 0xff, 0x53, 0x1b, 0xb4, 0xd9, 0x73, 0x04, 0x21, 0xba, 0x53, 0xfc, 0x0f,
};

// Back reference at distance ~20100: lcg(100 bytes, seed 777) + 20000 zeros + the same 100 bytes.
inline constexpr uint8_t kLongRaw[] = {
    0xed, 0xdc, 0x31, 0x4a, 0x02, 0x00, 0x00, 0x00, 0xc0, 0x0a, 0xc4, 0x88, 0xc4, 0xc5, 0x9a, 0x6a,
    0x8a, 0xc6, 0x42, 0x90, 0x86, 0x96, 0x96, 0x02, 0xc1, 0x25, 0x08, 0x41, 0x72, 0x50, 0x6c, 0x0b,
    0x21, 0x1b, 0x84, 0x92, 0x10, 0x6a, 0xc8, 0x5a, 0x1c, 0x05, 0x0d, 0xa2, 0x21, 0x92, 0xe6, 0xa6,
    0x06, 0x69, 0x0c, 0x5c, 0x82, 0x22, 0xa4, 0x5c, 0x5a, 0xa4, 0xc9, 0x41, 0x83, 0xa0, 0xb1, 0x5f,
    0x88, 0xc3, 0xdd, 0x43, 0xae, 0xb7, 0x77, 0xb7, 0xb0, 0xfa, 0x5d, 0xb9, 0xdc, 0xf9, 0x3d, 0x9e,
    0xf9, 0x68, 0x2f, 0x3e, 0xa4, 0x2e, 0xde, 0x6b, 0xe5, 0xdc, 0x4d, 0xfc, 0x2b, 0xdf, 0x99, 0x3b,
    0xdb, 0xa8, 0x06, 0x97, 0xb7, 0x9f, 0x1b, 0xc9, 0x50, 0x2a, 0xb6, 0xd2, 0xba, 0x3a, 0x18, 0x44,
    0x3a, 0x81, 0x44, 0xfd, 0xf0, 0x3a, 0xf3, 0xf8, 0xba, 0x56, 0x6f, 0xce, 0xe7, 0xa3, 0x7f, 0x27,
    0xc5, 0xd3, 0xa9, 0xf3, 0xcf, 0xe0, 0x70, 0xf8, 0xb3, 0x7e, 0x9f, 0x5d, 0x9a, 0x4d, 0x3f, 0x75,
    0x37, 0xfb, 0x47, 0x5b, 0xa5, 0xe9, 0xdd, 0xb7, 0xfe, 0x64, 0xbc, 0x10, 0xde, 0xbf, 0x2d, 0xbf,
    0x14, 0x4b, 0xb5, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc6, 0x42, 0x6f, 0x04, 0x07, 0xdd, 0x3f,
};

// Run of 1000 "a" (length-258 matches).
inline constexpr uint8_t kRunRaw[] = {
    0x4b, 0x4c, 0x1c, 0x05, 0xa3, 0x60, 0x14, 0x0c, 0x77, 0x00, 0x00,
};

// zlib (RFC 1950) stream of "hello hello hello".
inline constexpr uint8_t kZlibHello[] = {
    0x78, 0xda, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x57, 0xc8, 0x40, 0x90, 0x00, 0x3a, 0x2e, 0x06, 0x7d,
};

// Same LCG as the generator: s = (s * 1103515245 + 12345) mod 2^31, index = (s >> 16) % n.
Bytes lcgBytes(size_t n, uint32_t seed, const char* alphabet, size_t alphabetSize) {
    Bytes out;
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = (s * 1103515245u + 12345u) & 0x7fffffffu;
        out.push_back(static_cast<uint8_t>(alphabet[(s >> 16) % alphabetSize]));
    }
    return out;
}

Bytes dynamicInput() {
    return lcgBytes(2500, 12345, "abcd", 4);
}

Bytes longRefInput() {
    // lcgBytes with the byte alphabet 0..255 is (s >> 16) & 0xFF.
    Bytes a;
    uint32_t s = 777;
    for (int i = 0; i < 100; ++i) {
        s = (s * 1103515245u + 12345u) & 0x7fffffffu;
        a.push_back(static_cast<uint8_t>((s >> 16) % 256));
    }
    Bytes out = a;
    out.insert(out.end(), 20000, uint8_t(0));
    out.insert(out.end(), a.begin(), a.end());
    return out;
}

std::string str(const Bytes& b) {
    return std::string(b.begin(), b.end());
}

Bytes bytesOf(const std::string& s) {
    return Bytes(s.begin(), s.end());
}

// Inflates `in` (raw deflate). Returns "<ok>" and the output on success, else the error.
std::string inflateToString(const Bytes& in, size_t maxOutput = size_t(1) << 24,
                            size_t* consumed = nullptr) {
    Bytes out;
    std::string err;
    if (inflateRaw(in, out, maxOutput, consumed, &err))
        return str(out);
    TV_CHECK(out.empty());
    return err;
}

// ---- Encoder helpers (test only) ------------------------------------------------------------

void appendBe32(Bytes& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v >> 24));
    out.push_back(static_cast<uint8_t>(v >> 16));
    out.push_back(static_cast<uint8_t>(v >> 8));
    out.push_back(static_cast<uint8_t>(v));
}

// Appends one chunk: length, type, data, CRC over type and data.
void appendChunk(Bytes& out, const std::string& type, const Bytes& data) {
    appendBe32(out, static_cast<uint32_t>(data.size()));
    Bytes td(type.begin(), type.end());
    td.insert(td.end(), data.begin(), data.end());
    out.insert(out.end(), td.begin(), td.end());
    appendBe32(out, crc32(td));
}

using Chunks = std::vector<std::pair<std::string, Bytes>>;

Bytes frame(const Chunks& chunks) {
    Bytes out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    for (const auto& c : chunks)
        appendChunk(out, c.first, c.second);
    return out;
}

Bytes ihdr(uint32_t w, uint32_t h, uint8_t depth, uint8_t colorType, uint8_t compression = 0,
           uint8_t filter = 0, uint8_t interlace = 0) {
    Bytes d;
    appendBe32(d, w);
    appendBe32(d, h);
    d.push_back(depth);
    d.push_back(colorType);
    d.push_back(compression);
    d.push_back(filter);
    d.push_back(interlace);
    return d;
}

// zlib stream made of stored blocks, with the Adler-32 trailer.
Bytes zlibStored(const Bytes& data) {
    Bytes z = {0x78, 0x01};
    size_t pos = 0;
    do {
        const size_t n = std::min<size_t>(65535, data.size() - pos);
        const bool last = pos + n == data.size();
        z.push_back(last ? 1 : 0);
        z.push_back(static_cast<uint8_t>(n & 0xFF));
        z.push_back(static_cast<uint8_t>(n >> 8));
        z.push_back(static_cast<uint8_t>(~n & 0xFF));
        z.push_back(static_cast<uint8_t>((~n >> 8) & 0xFF));
        z.insert(z.end(), data.begin() + pos, data.begin() + pos + n);
        pos += n;
    } while (pos < data.size());
    appendBe32(z, adler32(data));
    return z;
}

// Splits a zlib stream into `parts` IDAT chunks (non-empty when the stream is).
void addIdat(Chunks& chunks, const Bytes& z, size_t parts) {
    for (size_t i = 0; i < parts; ++i) {
        const size_t a = z.size() * i / parts;
        const size_t b = z.size() * (i + 1) / parts;
        chunks.push_back({"IDAT", Bytes(z.begin() + a, z.begin() + b)});
    }
}

uint32_t channelsOf(uint8_t colorType) {
    switch (colorType) {
    case 0: return 1;
    case 2: return 3;
    case 3: return 1;
    case 4: return 2;
    default: return 4;
    }
}

struct Spec {
    uint32_t w = 5;
    uint32_t h = 3;
    uint8_t ct = 0;
    uint8_t depth = 8;
    uint8_t il = 0;
    int filter = -1;      // -1: row y uses filter y % 5; otherwise every row uses this filter
    Bytes plte;           // RGB triples (colour type 3)
    bool hasTrns = false;
    Bytes trns;           // tRNS payload when hasTrns
    size_t idatParts = 1; // number of IDAT chunks the zlib stream is split into
};

struct Pass {
    uint32_t x0, y0, dx, dy, pw, ph;
};

std::vector<Pass> passesFor(const Spec& s) {
    if (!s.il)
        return {Pass{0, 0, 1, 1, s.w, s.h}};
    static const uint32_t kAdam7[7][4] = {{0, 0, 8, 8}, {4, 0, 8, 8}, {0, 4, 4, 8}, {2, 0, 4, 4},
                                          {0, 2, 2, 4}, {1, 0, 2, 2}, {0, 1, 1, 2}};
    std::vector<Pass> out;
    for (const auto& a : kAdam7) {
        Pass p{a[0], a[1], a[2], a[3], 0, 0};
        p.pw = s.w > p.x0 ? (s.w - p.x0 + p.dx - 1) / p.dx : 0;
        p.ph = s.h > p.y0 ? (s.h - p.y0 + p.dy - 1) / p.dy : 0;
        out.push_back(p);
    }
    return out;
}

// Deterministic test samples, one per channel, in image order.
std::vector<uint32_t> makeSamples(const Spec& s) {
    const uint32_t ch = channelsOf(s.ct);
    const uint32_t entries = static_cast<uint32_t>(s.plte.size() / 3);
    const uint32_t mod = s.depth == 16 ? 65536u : (1u << s.depth);
    std::vector<uint32_t> out(size_t(s.w) * s.h * ch);
    for (uint32_t y = 0; y < s.h; ++y)
        for (uint32_t x = 0; x < s.w; ++x)
            for (uint32_t c = 0; c < ch; ++c) {
                uint32_t v = (x * 7 + y * 13 + c * 31 + x * y * 3 + 5) % mod;
                if (s.ct == 3)
                    v %= entries;
                out[(size_t(y) * s.w + x) * ch + c] = v;
            }
    return out;
}

// tRNS key for colour types 0 and 2: the samples of pixel (0, 0), so some pixels match it.
Bytes keyTrns(const Spec& s) {
    const auto samples = makeSamples(s);
    const uint32_t ch = channelsOf(s.ct);
    Bytes out;
    for (uint32_t c = 0; c < ch; ++c) {
        out.push_back(static_cast<uint8_t>(samples[c] >> 8));
        out.push_back(static_cast<uint8_t>(samples[c]));
    }
    return out;
}

void packSample(Bytes& raw, size_t idx, uint32_t depth, uint32_t v) {
    if (depth == 16) {
        raw[2 * idx] = static_cast<uint8_t>(v >> 8);
        raw[2 * idx + 1] = static_cast<uint8_t>(v);
    } else if (depth == 8) {
        raw[idx] = static_cast<uint8_t>(v);
    } else {
        const size_t bit = idx * depth;
        raw[bit >> 3] = static_cast<uint8_t>(raw[bit >> 3] | (v << (8 - depth - (bit & 7))));
    }
}

uint8_t paethPredict(int a, int b, int c) {
    const int p = a + b - c;
    const int pa = std::abs(p - a), pb = std::abs(p - b), pc = std::abs(p - c);
    if (pa <= pb && pa <= pc)
        return static_cast<uint8_t>(a);
    if (pb <= pc)
        return static_cast<uint8_t>(b);
    return static_cast<uint8_t>(c);
}

// Forward filter: the encoder side of the PNG filters.
Bytes filterRow(uint8_t filter, const Bytes& raw, const Bytes& prev, size_t bpp) {
    Bytes out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        const int a = i >= bpp ? raw[i - bpp] : 0;
        const int b = prev[i];
        const int c = i >= bpp ? prev[i - bpp] : 0;
        int pred = 0;
        switch (filter) {
        case 1: pred = a; break;
        case 2: pred = b; break;
        case 3: pred = (a + b) / 2; break;
        case 4: pred = paethPredict(a, b, c); break;
        default: pred = 0; break;
        }
        out[i] = static_cast<uint8_t>(raw[i] - pred);
    }
    return out;
}

// Filtered scanlines for all passes of the image (samples in image order).
Bytes encodeScan(const std::vector<uint32_t>& samples, const Spec& s) {
    const uint32_t ch = channelsOf(s.ct);
    Bytes out;
    for (const Pass& p : passesFor(s)) {
        if (!p.pw || !p.ph)
            continue;
        const size_t rowBytes = (size_t(p.pw) * ch * s.depth + 7) / 8;
        const size_t bpp = std::max<size_t>(1, (ch * s.depth) / 8);
        Bytes prev(rowBytes, 0);
        for (uint32_t y = 0; y < p.ph; ++y) {
            Bytes raw(rowBytes, 0);
            for (uint32_t x = 0; x < p.pw; ++x) {
                const size_t gx = p.x0 + size_t(x) * p.dx;
                const size_t gy = p.y0 + size_t(y) * p.dy;
                for (uint32_t c = 0; c < ch; ++c)
                    packSample(raw, size_t(x) * ch + c, s.depth,
                               samples[(gy * s.w + gx) * ch + c]);
            }
            const uint8_t f = s.filter < 0 ? static_cast<uint8_t>(y % 5) : static_cast<uint8_t>(s.filter);
            out.push_back(f);
            const Bytes filtered = filterRow(f, raw, prev, bpp);
            out.insert(out.end(), filtered.begin(), filtered.end());
            prev = raw;
        }
    }
    return out;
}

Bytes encodeFile(const Spec& s, const std::vector<uint32_t>& samples) {
    Chunks chunks;
    chunks.push_back({"IHDR", ihdr(s.w, s.h, s.depth, s.ct, 0, 0, s.il)});
    if (!s.plte.empty())
        chunks.push_back({"PLTE", s.plte});
    if (s.hasTrns)
        chunks.push_back({"tRNS", s.trns});
    addIdat(chunks, zlibStored(encodeScan(samples, s)), s.idatParts);
    chunks.push_back({"IEND", {}});
    return frame(chunks);
}

// Expected RGBA8 for the samples, written from the PNG rules (not from the decoder).
Bytes expectedRgba(const Spec& s, const std::vector<uint32_t>& samples) {
    const uint32_t ch = channelsOf(s.ct);
    Bytes out(size_t(s.w) * s.h * 4);
    auto grey = [&](uint32_t g) -> uint8_t {
        switch (s.depth) {
        case 1: return g ? 255 : 0;
        case 2: return static_cast<uint8_t>(g * 85);
        case 4: return static_cast<uint8_t>(g * 17);
        case 8: return static_cast<uint8_t>(g);
        default: return static_cast<uint8_t>(g >> 8);
        }
    };
    auto to8 = [&](uint32_t v) -> uint8_t {
        return static_cast<uint8_t>(s.depth == 16 ? v >> 8 : v);
    };
    const Bytes& t = s.trns;
    for (size_t p = 0; p < size_t(s.w) * s.h; ++p) {
        const uint32_t* v = &samples[p * ch];
        uint8_t px[4] = {0, 0, 0, 255};
        switch (s.ct) {
        case 0:
            px[0] = px[1] = px[2] = grey(v[0]);
            if (s.hasTrns && v[0] == (uint32_t(t[0]) << 8 | t[1]))
                px[3] = 0;
            break;
        case 2:
            px[0] = to8(v[0]);
            px[1] = to8(v[1]);
            px[2] = to8(v[2]);
            if (s.hasTrns && v[0] == (uint32_t(t[0]) << 8 | t[1]) &&
                v[1] == (uint32_t(t[2]) << 8 | t[3]) && v[2] == (uint32_t(t[4]) << 8 | t[5]))
                px[3] = 0;
            break;
        case 3:
            px[0] = s.plte[3 * v[0]];
            px[1] = s.plte[3 * v[0] + 1];
            px[2] = s.plte[3 * v[0] + 2];
            px[3] = v[0] < t.size() ? t[v[0]] : 255;
            break;
        case 4:
            px[0] = px[1] = px[2] = grey(v[0]);
            px[3] = to8(v[1]);
            break;
        default:
            px[0] = to8(v[0]);
            px[1] = to8(v[1]);
            px[2] = to8(v[2]);
            px[3] = to8(v[3]);
            break;
        }
        std::copy_n(px, 4, out.data() + p * 4);
    }
    return out;
}

// Decodes `file` and compares every RGBA byte with the expected image. Reports `label` on a
// mismatch.
void expectDecodes(const Bytes& file, const Spec& s, const std::vector<uint32_t>& samples,
                   const std::string& label) {
    Image img;
    std::string err;
    if (!decodePng(file, img, &err)) {
        tvtest::reportFailure(__FILE__, __LINE__, label + ": decode failed: " + err);
        return;
    }
    if (img.width != s.w || img.height != s.h) {
        tvtest::reportFailure(__FILE__, __LINE__, label + ": wrong dimensions");
        return;
    }
    const Bytes want = expectedRgba(s, samples);
    TV_CHECK_EQ(img.rgba.size(), want.size());
    for (size_t i = 0; i < std::min(img.rgba.size(), want.size()); ++i) {
        if (img.rgba[i] != want[i]) {
            tvtest::reportFailure(__FILE__, __LINE__,
                                  label + ": byte " + std::to_string(i) + " (pixel " +
                                      std::to_string(i / 4) + ") is " +
                                      std::to_string(img.rgba[i]) + ", want " +
                                      std::to_string(want[i]));
            return;
        }
    }
}

void roundTrip(const std::string& label, const Spec& s) {
    const auto samples = makeSamples(s);
    expectDecodes(encodeFile(s, samples), s, samples, label);
}

// Error string from decodePng; "<ok>" on success. A failed decode must leave the image empty.
std::string decodeError(const Bytes& file) {
    Image img;
    std::string err;
    if (decodePng(file, img, &err))
        return "<ok>";
    TV_CHECK(img.empty());
    TV_CHECK(img.rgba.empty());
    return err;
}

Bytes readFile(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// ---- Checksums -----------------------------------------------------------------------------

TV_TEST(png_crc32_known_values) {
    TV_CHECK_EQ(crc32(bytesOf("123456789")), 0xCBF43926u);
    TV_CHECK_EQ(crc32(Bytes{}), 0u);
    TV_CHECK_EQ(crc32(bytesOf("The quick brown fox jumps over the lazy dog")), 0x414FA339u);
    TV_CHECK_EQ(crc32(Bytes{0x00}), 0xD202EF8Du);
}

TV_TEST(png_adler32_known_values) {
    TV_CHECK_EQ(adler32(bytesOf("123456789")), 0x091E01DEu);
    TV_CHECK_EQ(adler32(bytesOf("Wikipedia")), 0x11E60398u);
    TV_CHECK_EQ(adler32(Bytes{}), 1u);
    // Longer than one 5552-byte run, so the modular reduction between runs is exercised.
    TV_CHECK_EQ(adler32(Bytes(100000, 0xFF)), 0x149a302cu);
}

// ---- Inflate -------------------------------------------------------------------------------

TV_TEST(inflate_stored_block) {
    size_t consumed = 0;
    TV_CHECK_EQ(inflateToString(Bytes(std::begin(kStoredRaw), std::end(kStoredRaw)),
                                size_t(1) << 20, &consumed),
                std::string("hello stored"));
    TV_CHECK_EQ(consumed, sizeof(kStoredRaw));
    // Hand-built stored block (final, LEN 5, NLEN ~5).
    TV_CHECK_EQ(inflateToString(Bytes{1, 5, 0, 0xFA, 0xFF, 'h', 'e', 'l', 'l', 'o'}), std::string("hello"));
    // Empty final stored block.
    TV_CHECK_EQ(inflateToString(Bytes{1, 0, 0, 0xFF, 0xFF}), std::string(""));
}

TV_TEST(inflate_fixed_block) {
    size_t consumed = 0;
    TV_CHECK_EQ(inflateToString(Bytes(std::begin(kFixedRaw), std::end(kFixedRaw)), size_t(1) << 20,
                                &consumed),
                std::string("abcabcabcabcabc"));
    TV_CHECK_EQ(consumed, sizeof(kFixedRaw));
    // Hand-built fixed block: literals 'h' and 'i', end of block.
    size_t used = 0;
    TV_CHECK_EQ(inflateToString(Bytes{203, 200, 4, 0}, size_t(1) << 20, &used), std::string("hi"));
    TV_CHECK_EQ(used, size_t(4));
}

TV_TEST(inflate_dynamic_block) {
    const Bytes want = dynamicInput();
    TV_CHECK_EQ(want.size(), size_t(2500));
    size_t consumed = 0;
    const std::string got = inflateToString(Bytes(std::begin(kDynamicRaw), std::end(kDynamicRaw)),
                                            size_t(1) << 20, &consumed);
    TV_CHECK(got == str(want));
    TV_CHECK_EQ(consumed, sizeof(kDynamicRaw));
}

TV_TEST(inflate_long_backreference) {
    const Bytes want = longRefInput();
    TV_CHECK_EQ(want.size(), size_t(20200));
    const std::string got = inflateToString(Bytes(std::begin(kLongRaw), std::end(kLongRaw)));
    TV_CHECK(got == str(want));
}

TV_TEST(inflate_run_of_258_byte_matches) {
    TV_CHECK_EQ(inflateToString(Bytes(std::begin(kRunRaw), std::end(kRunRaw))), std::string(1000, 'a'));
}

TV_TEST(inflate_consumed_excludes_trailing_bytes) {
    Bytes in(std::begin(kFixedRaw), std::end(kFixedRaw));
    in.push_back(0xAA);
    in.push_back(0xBB);
    size_t consumed = 0;
    TV_CHECK_EQ(inflateToString(in, size_t(1) << 20, &consumed), std::string("abcabcabcabcabc"));
    TV_CHECK_EQ(consumed, sizeof(kFixedRaw));
}

TV_TEST(inflate_appends_and_counts_only_new_output) {
    Bytes out = bytesOf("xy");
    std::string err;
    // 15 new bytes with maxOutput 15: fits even though the buffer already holds 2 bytes.
    TV_CHECK(inflateRaw(Bytes(std::begin(kFixedRaw), std::end(kFixedRaw)), out, 15, nullptr, &err));
    TV_CHECK_EQ(str(out), std::string("xyabcabcabcabcabc"));
}

TV_TEST(inflate_max_output_boundary) {
    const Bytes in(std::begin(kRunRaw), std::end(kRunRaw));
    TV_CHECK_EQ(inflateToString(in, 1000), std::string(1000, 'a'));
    TV_CHECK_EQ(inflateToString(in, 999), std::string("inflate: output exceeds maxOutput"));
    Bytes out;
    std::string err;
    TV_CHECK(!inflateRaw(in, out, 10, nullptr, &err));
    TV_CHECK(out.empty()); // output is removed again on failure
}

TV_TEST(inflate_error_invalid_block_type) {
    TV_CHECK_EQ(inflateToString(Bytes{0x07}), std::string("inflate: invalid block type"));
    TV_CHECK_EQ(inflateToString(Bytes{0x06}), std::string("inflate: invalid block type"));
}

TV_TEST(inflate_error_stored_len_nlen_mismatch) {
    TV_CHECK_EQ(inflateToString(Bytes{0x01, 0x02, 0x00, 0x00, 0x00, 'a', 'b'}),
                std::string("inflate: stored block LEN/NLEN mismatch"));
}

TV_TEST(inflate_error_distance_too_far) {
    // Fixed block: match (length 3, distance 1) before any output exists.
    TV_CHECK_EQ(inflateToString(Bytes{3, 2, 0}), std::string("inflate: distance too far back"));
}

TV_TEST(inflate_error_invalid_length_symbol) {
    // Fixed block: literal/length symbol 286 (not allowed).
    TV_CHECK_EQ(inflateToString(Bytes{27, 3, 0}), std::string("inflate: invalid literal/length symbol"));
}

TV_TEST(inflate_error_over_subscribed_code_lengths) {
    // Dynamic block whose code-length code has four length-1 codes.
    TV_CHECK_EQ(inflateToString(Bytes{5, 0, 146, 4}), std::string("inflate: invalid code length code"));
}

TV_TEST(inflate_error_truncated) {
    TV_CHECK_EQ(inflateToString(Bytes{}), std::string("inflate: truncated input"));
    // Every proper prefix of a valid stream must fail (the final bits are missing).
    for (size_t n = 0; n < sizeof(kFixedRaw); ++n) {
        Bytes in(kFixedRaw, kFixedRaw + n);
        TV_CHECK(inflateToString(in).rfind("inflate: ", 0) == 0);
    }
    for (size_t n = 0; n < sizeof(kDynamicRaw); n += 7) {
        Bytes in(kDynamicRaw, kDynamicRaw + n);
        TV_CHECK(inflateToString(in).rfind("inflate: ", 0) == 0);
    }
    TV_CHECK(inflateToString(Bytes(kDynamicRaw, kDynamicRaw + sizeof(kDynamicRaw) - 1)).rfind("inflate: ", 0) == 0);
}

// ---- zlib ----------------------------------------------------------------------------------

std::string zlibOf(const Bytes& in, size_t maxOutput = size_t(1) << 20) {
    Bytes out;
    std::string err;
    if (zlibDecompress(in, out, maxOutput, &err))
        return str(out);
    TV_CHECK(out.empty());
    return err;
}

TV_TEST(inflate_zlib_round_trip) {
    const Bytes in(std::begin(kZlibHello), std::end(kZlibHello));
    TV_CHECK_EQ(zlibOf(in), std::string("hello hello hello"));
    TV_CHECK_EQ(zlibOf(in, 16), std::string("inflate: output exceeds maxOutput"));
    TV_CHECK_EQ(zlibOf(in, 17), std::string("hello hello hello"));
}

TV_TEST(inflate_zlib_header_errors) {
    Bytes in(std::begin(kZlibHello), std::end(kZlibHello));
    Bytes badMethod = in;
    badMethod[0] = 0x79; // CM 9
    TV_CHECK_EQ(zlibOf(badMethod), std::string("zlib: unsupported compression method"));
    Bytes badWindow = in;
    badWindow[0] = 0x88; // CINFO 8
    TV_CHECK_EQ(zlibOf(badWindow), std::string("zlib: invalid window size"));
    Bytes badCheck = in;
    badCheck[1] = 0xDB;
    TV_CHECK_EQ(zlibOf(badCheck), std::string("zlib: bad header check"));
    Bytes dict = {0x78, 0x20, 0x00, 0x00, 0x00, 0x00};
    TV_CHECK_EQ(zlibOf(dict), std::string("zlib: preset dictionary not supported"));
    TV_CHECK_EQ(zlibOf(Bytes{0x78}), std::string("zlib: truncated header"));
}

TV_TEST(inflate_zlib_trailer_errors) {
    Bytes in(std::begin(kZlibHello), std::end(kZlibHello));
    Bytes badAdler = in;
    badAdler.back() ^= 1;
    TV_CHECK_EQ(zlibOf(badAdler), std::string("zlib: adler32 mismatch"));
    Bytes shortAdler(in.begin(), in.end() - 2);
    TV_CHECK_EQ(zlibOf(shortAdler), std::string("zlib: truncated adler32"));
}

// ---- PNG -----------------------------------------------------------------------------------

TV_TEST(png_grey_bit_depths) {
    for (uint8_t depth : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8), uint8_t(16)}) {
        Spec s;
        s.ct = 0;
        s.depth = depth;
        s.w = 5;
        s.h = 3;
        roundTrip("grey depth " + std::to_string(depth), s);
        s.hasTrns = true;
        s.trns = keyTrns(s);
        roundTrip("grey depth " + std::to_string(depth) + " keyed", s);
    }
}

TV_TEST(png_grey_scaling_is_exact) {
    // 1-bit: 0/255. 2-bit: 0/85/170/255. 4-bit: v * 17. 16-bit keeps the high byte.
    Spec s;
    s.ct = 0;
    s.w = 4;
    s.h = 1;
    s.depth = 2;
    Bytes f = encodeFile(s, {0, 1, 2, 3});
    Image img;
    TV_CHECK(decodePng(f, img));
    TV_CHECK_EQ(img.rgba[0], 0);
    TV_CHECK_EQ(img.rgba[4], 85);
    TV_CHECK_EQ(img.rgba[8], 170);
    TV_CHECK_EQ(img.rgba[12], 255);
    TV_CHECK_EQ(img.rgba[13], 255);
    TV_CHECK_EQ(img.rgba[14], 255);
    TV_CHECK_EQ(img.rgba[15], 255);

    s.depth = 4;
    s.w = 3;
    TV_CHECK(decodePng(encodeFile(s, {0, 9, 15}), img));
    TV_CHECK_EQ(img.rgba[4], 9 * 17);
    TV_CHECK_EQ(img.rgba[8], 15 * 17);

    s.depth = 1;
    s.w = 2;
    TV_CHECK(decodePng(encodeFile(s, {0, 1}), img));
    TV_CHECK_EQ(img.rgba[0], 0);
    TV_CHECK_EQ(img.rgba[4], 255);

    s.depth = 16;
    s.w = 3;
    TV_CHECK(decodePng(encodeFile(s, {0x1234, 0xFF01, 0x0080}), img));
    TV_CHECK_EQ(img.rgba[0], 0x12);
    TV_CHECK_EQ(img.rgba[4], 0xFF);
    TV_CHECK_EQ(img.rgba[8], 0x00);
}

TV_TEST(png_grey_tRNS_compares_at_file_depth) {
    // 16-bit key 0x1234 matches exactly that sample, not the high byte alone.
    Spec s;
    s.ct = 0;
    s.depth = 16;
    s.w = 3;
    s.h = 1;
    s.hasTrns = true;
    s.trns = {0x12, 0x34};
    Image img;
    TV_CHECK(decodePng(encodeFile(s, {0x1234, 0x1334, 0x0034}), img));
    TV_CHECK_EQ(img.rgba[3], 0);
    TV_CHECK_EQ(img.rgba[7], 255);
    TV_CHECK_EQ(img.rgba[11], 255);
    TV_CHECK_EQ(img.rgba[0], 0x12);
    // 8-bit: key 0x0034 is compared with the 8-bit sample 0x34.
    s.depth = 8;
    s.trns = {0x00, 0x34};
    TV_CHECK(decodePng(encodeFile(s, {0x34, 0x35, 0x34}), img));
    TV_CHECK_EQ(img.rgba[3], 0);
    TV_CHECK_EQ(img.rgba[7], 255);
    TV_CHECK_EQ(img.rgba[11], 0);
}

TV_TEST(png_rgb_bit_depths_and_key) {
    for (uint8_t depth : {uint8_t(8), uint8_t(16)}) {
        Spec s;
        s.ct = 2;
        s.depth = depth;
        s.w = 7;
        s.h = 4;
        roundTrip("rgb depth " + std::to_string(depth), s);
        s.hasTrns = true;
        s.trns = keyTrns(s);
        roundTrip("rgb depth " + std::to_string(depth) + " keyed", s);
    }
}

TV_TEST(png_palette_bit_depths_and_trns) {
    for (uint8_t depth : {uint8_t(1), uint8_t(2), uint8_t(4), uint8_t(8)}) {
        Spec s;
        s.ct = 3;
        s.depth = depth;
        s.w = 6;
        s.h = 5;
        const uint32_t entries = depth == 1 ? 2 : depth == 2 ? 4 : 6;
        for (uint32_t i = 0; i < entries; ++i) {
            s.plte.push_back(static_cast<uint8_t>(i * 40 + 1));
            s.plte.push_back(static_cast<uint8_t>(255 - i * 30));
            s.plte.push_back(static_cast<uint8_t>(i * 7 + 3));
        }
        roundTrip("palette depth " + std::to_string(depth), s);
        // Partial tRNS: entries past its end are opaque.
        s.hasTrns = true;
        s.trns = depth == 1 ? Bytes{0} : depth == 2 ? Bytes{0, 128} : Bytes{0, 128, 255};
        roundTrip("palette depth " + std::to_string(depth) + " tRNS", s);
    }
}

TV_TEST(png_palette_index_out_of_range_and_missing_plte) {
    Spec s;
    s.ct = 3;
    s.depth = 2;
    s.w = 2;
    s.h = 1;
    s.plte = {1, 2, 3, 4, 5, 6}; // two entries
    TV_CHECK_EQ(decodeError(encodeFile(s, {1, 0})), std::string("<ok>"));
    TV_CHECK_EQ(decodeError(encodeFile(s, {1, 3})), std::string("png: palette index out of range"));
    TV_CHECK_EQ(decodeError(encodeFile(s, {2, 0})), std::string("png: palette index out of range"));

    Spec noPlte = s;
    noPlte.plte.clear();
    TV_CHECK_EQ(decodeError(encodeFile(noPlte, {0, 0})), std::string("png: missing PLTE for palette image"));

    Spec longTrns = s;
    longTrns.hasTrns = true;
    longTrns.trns = {0, 0, 0};
    TV_CHECK_EQ(decodeError(encodeFile(longTrns, {0, 0})), std::string("png: tRNS longer than PLTE"));
}

TV_TEST(png_grey_alpha_and_rgba_bit_depths) {
    for (uint8_t depth : {uint8_t(8), uint8_t(16)}) {
        Spec s;
        s.ct = 4;
        s.depth = depth;
        s.w = 5;
        s.h = 4;
        roundTrip("grey+alpha depth " + std::to_string(depth), s);
        s.ct = 6;
        roundTrip("rgba depth " + std::to_string(depth), s);
    }
}

TV_TEST(png_each_filter_type_fixed_and_cycled) {
    for (int f = 0; f <= 4; ++f) {
        Spec s;
        s.ct = 6;
        s.depth = 8;
        s.w = 7;
        s.h = 5;
        s.filter = f;
        roundTrip("rgba filter " + std::to_string(f), s);
        // Filters with bytes-per-pixel 1, 2 and 3 as well.
        s.ct = 0;
        s.depth = 1;
        roundTrip("grey1 filter " + std::to_string(f), s);
        s.ct = 2;
        s.depth = 16;
        roundTrip("rgb16 filter " + std::to_string(f), s);
        s.ct = 4;
        s.depth = 16;
        roundTrip("grey16a filter " + std::to_string(f), s);
    }
    Spec cycled;
    cycled.ct = 6;
    cycled.depth = 16;
    cycled.w = 9;
    cycled.h = 11;
    roundTrip("rgba16 cycled filters", cycled);
    Spec pal;
    pal.ct = 3;
    pal.depth = 4;
    pal.w = 9;
    pal.h = 8;
    pal.plte = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
    pal.filter = 4;
    roundTrip("palette4 paeth", pal);
}

TV_TEST(png_adam7_matches_expected_positions) {
    const uint32_t sizes[][2] = {{13, 9}, {1, 1}, {2, 1}, {1, 2}, {3, 5}, {8, 8}};
    for (const auto& sz : sizes) {
        for (int mode = 0; mode < 6; ++mode) {
            Spec s;
            s.il = 1;
            s.w = sz[0];
            s.h = sz[1];
            s.filter = -1;
            switch (mode) {
            case 0: s.ct = 0; s.depth = 1; break;
            case 1: s.ct = 0; s.depth = 16; break;
            case 2: s.ct = 2; s.depth = 8; break;
            case 3: s.ct = 4; s.depth = 8; break;
            case 4: s.ct = 6; s.depth = 16; break;
            default:
                s.ct = 3;
                s.depth = 2;
                s.plte = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120};
                break;
            }
            roundTrip("adam7 " + std::to_string(sz[0]) + "x" + std::to_string(sz[1]) + " mode " +
                          std::to_string(mode),
                      s);
        }
    }
}

TV_TEST(png_multiple_idat_chunks) {
    Spec s;
    s.ct = 6;
    s.w = 9;
    s.h = 6;
    s.idatParts = 5;
    roundTrip("five IDAT chunks", s);
    // A zero-length IDAT inside the run is allowed.
    const auto samples = makeSamples(s);
    const Bytes z = zlibStored(encodeScan(samples, s));
    Chunks c;
    c.push_back({"IHDR", ihdr(s.w, s.h, 8, 6)});
    c.push_back({"IDAT", Bytes(z.begin(), z.begin() + z.size() / 2)});
    c.push_back({"IDAT", {}});
    c.push_back({"IDAT", Bytes(z.begin() + z.size() / 2, z.end())});
    c.push_back({"IEND", {}});
    expectDecodes(frame(c), s, samples, "zero-length IDAT");
}

TV_TEST(png_ancillary_chunks_are_skipped) {
    Spec s;
    s.ct = 2;
    s.w = 4;
    s.h = 3;
    const auto samples = makeSamples(s);
    const Bytes z = zlibStored(encodeScan(samples, s));
    Chunks c;
    c.push_back({"IHDR", ihdr(s.w, s.h, 8, 2)});
    c.push_back({"gAMA", Bytes{0, 0, 0xB1, 0x8F}});
    c.push_back({"sRGB", Bytes{0}});
    c.push_back({"abCd", Bytes{1, 2, 3}}); // unknown ancillary (lowercase first letter)
    c.push_back({"IDAT", z});
    c.push_back({"tEXt", bytesOf(std::string("Comment\0hello", 13))});
    c.push_back({"IEND", {}});
    Bytes file = frame(c);
    file.insert(file.end(), {0x00, 0x01, 0x02}); // bytes after IEND are ignored
    expectDecodes(file, s, samples, "ancillary chunks");
}

TV_TEST(png_unknown_critical_chunk_is_error) {
    Chunks c;
    c.push_back({"IHDR", ihdr(1, 1, 8, 0)});
    c.push_back({"XYZW", {}});
    c.push_back({"IDAT", zlibStored(Bytes{0, 0})});
    c.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(c)), std::string("png: unknown critical chunk XYZW"));
}

TV_TEST(png_signature_and_chunk_order_errors) {
    Bytes ok = encodeFile(Spec{}, makeSamples(Spec{}));
    Bytes badSig = ok;
    badSig[1] = 'X';
    TV_CHECK_EQ(decodeError(badSig), std::string("png: bad signature"));
    TV_CHECK_EQ(decodeError(Bytes{0x89, 'P', 'N', 'G'}), std::string("png: bad signature"));

    Chunks noIhdr;
    noIhdr.push_back({"IDAT", zlibStored(Bytes{0, 0})});
    noIhdr.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(noIhdr)), std::string("png: missing IHDR"));
    TV_CHECK_EQ(decodeError(frame({{"IEND", {}}})), std::string("png: missing IHDR"));

    Chunks notConsecutive;
    notConsecutive.push_back({"IHDR", ihdr(1, 1, 8, 0)});
    notConsecutive.push_back({"IDAT", Bytes{1}});
    notConsecutive.push_back({"tEXt", bytesOf("a")});
    notConsecutive.push_back({"IDAT", Bytes{2}});
    notConsecutive.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(notConsecutive)), std::string("png: IDAT chunks not consecutive"));

    Chunks noIdat;
    noIdat.push_back({"IHDR", ihdr(1, 1, 8, 0)});
    noIdat.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(noIdat)), std::string("png: missing IDAT"));

    Chunks dupIhdr;
    dupIhdr.push_back({"IHDR", ihdr(1, 1, 8, 0)});
    dupIhdr.push_back({"IHDR", ihdr(1, 1, 8, 0)});
    dupIhdr.push_back({"IDAT", zlibStored(Bytes{0, 0})});
    dupIhdr.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(dupIhdr)), std::string("png: duplicate IHDR"));
}

TV_TEST(png_crc_errors_are_detected) {
    Spec s;
    s.ct = 0;
    s.w = 2;
    s.h = 2;
    Bytes file = encodeFile(s, makeSamples(s));
    // IHDR chunk data starts at byte 16; IDAT chunk data starts at byte 41.
    Bytes badIhdr = file;
    badIhdr[16] ^= 1;
    TV_CHECK_EQ(decodeError(badIhdr), std::string("png: bad CRC in IHDR chunk"));
    Bytes badIdat = file;
    badIdat[41] ^= 1;
    TV_CHECK_EQ(decodeError(badIdat), std::string("png: bad CRC in IDAT chunk"));
}

TV_TEST(png_truncated_and_missing_iend) {
    Spec s;
    s.ct = 0;
    s.w = 2;
    s.h = 2;
    Bytes file = encodeFile(s, makeSamples(s));
    TV_CHECK_EQ(decodeError(Bytes(file.begin(), file.begin() + 50)), std::string("png: truncated IDAT chunk"));
    Bytes noEnd(file.begin(), file.end() - 12);
    TV_CHECK_EQ(decodeError(noEnd), std::string("png: truncated (missing IEND)"));
}

TV_TEST(png_ihdr_validation_errors) {
    const Bytes idat = zlibStored(Bytes{0, 0});
    auto withIhdr = [&](const Bytes& h) {
        return frame({{"IHDR", h}, {"IDAT", idat}, {"IEND", {}}});
    };
    TV_CHECK_EQ(decodeError(frame({{"IHDR", Bytes(12, 0)}, {"IEND", {}}})), std::string("png: bad IHDR length"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(0, 1, 8, 0))), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 0, 8, 0))), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(16385, 1, 8, 0))), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 16385, 8, 0))), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 4, 2))), std::string("png: invalid bit depth for colour type"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 16, 3))), std::string("png: invalid bit depth for colour type"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 8, 5))), std::string("png: invalid bit depth for colour type"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 8, 0, 1))), std::string("png: unsupported compression method"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 8, 0, 0, 1))), std::string("png: unsupported filter method"));
    TV_CHECK_EQ(decodeError(withIhdr(ihdr(1, 1, 8, 0, 0, 0, 2))), std::string("png: unsupported interlace method"));
}

TV_TEST(png_plte_and_trns_length_errors) {
    Spec s;
    s.ct = 3;
    s.depth = 8;
    s.w = 1;
    s.h = 1;
    s.plte = {1, 2, 3};
    Chunks c;
    c.push_back({"IHDR", ihdr(1, 1, 8, 3)});
    c.push_back({"PLTE", Bytes{1, 2, 3, 4}});
    c.push_back({"IDAT", zlibStored(Bytes{0, 0})});
    c.push_back({"IEND", {}});
    TV_CHECK_EQ(decodeError(frame(c)), std::string("png: bad PLTE length"));
    c[1].second.clear();
    TV_CHECK_EQ(decodeError(frame(c)), std::string("png: bad PLTE length"));

    Spec grey;
    grey.ct = 0;
    grey.w = 1;
    grey.h = 1;
    grey.hasTrns = true;
    grey.trns = {0, 0, 0};
    TV_CHECK_EQ(decodeError(encodeFile(grey, {0})), std::string("png: bad tRNS length"));
    Spec rgb = grey;
    rgb.ct = 2;
    rgb.trns = {0, 0};
    TV_CHECK_EQ(decodeError(encodeFile(rgb, {0, 0, 0})), std::string("png: bad tRNS length"));
}

TV_TEST(png_too_little_and_too_much_data) {
    Spec s;
    s.ct = 6;
    s.w = 3;
    s.h = 2;
    const auto samples = makeSamples(s);
    const Bytes scan = encodeScan(samples, s);

    Bytes shortScan(scan.begin(), scan.end() - 1);
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(3, 2, 8, 6)}, {"IDAT", zlibStored(shortScan)}, {"IEND", {}}})),
                std::string("png: too little image data"));
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(3, 2, 8, 6)}, {"IDAT", zlibStored(Bytes{})}, {"IEND", {}}})),
                std::string("png: too little image data"));

    Bytes longScan = scan;
    longScan.push_back(0);
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(3, 2, 8, 6)}, {"IDAT", zlibStored(longScan)}, {"IEND", {}}})),
                std::string("png: too much image data"));
}

TV_TEST(png_bad_filter_type) {
    Spec s;
    s.ct = 0;
    s.w = 2;
    s.h = 2;
    Bytes scan = encodeScan(makeSamples(s), s);
    scan[0] = 5;
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(2, 2, 8, 0)}, {"IDAT", zlibStored(scan)}, {"IEND", {}}})),
                std::string("png: bad filter type 5"));
}

TV_TEST(png_zlib_stream_errors) {
    Spec s;
    s.ct = 0;
    s.w = 2;
    s.h = 2;
    const Bytes z = zlibStored(encodeScan(makeSamples(s), s));
    auto withIdat = [&](const Bytes& data) {
        return frame({{"IHDR", ihdr(2, 2, 8, 0)}, {"IDAT", data}, {"IEND", {}}});
    };
    Bytes badHeader = z;
    badHeader[0] = 0x79;
    TV_CHECK_EQ(decodeError(withIdat(badHeader)), std::string("png: zlib: unsupported compression method"));
    Bytes badAdler = z;
    badAdler.back() ^= 0x40;
    TV_CHECK_EQ(decodeError(withIdat(badAdler)), std::string("png: zlib: adler32 mismatch"));
    Bytes badLen = z;
    badLen[4] ^= 1; // LEN no longer matches NLEN
    TV_CHECK_EQ(decodeError(withIdat(badLen)), std::string("png: inflate: stored block LEN/NLEN mismatch"));
    Bytes cut(z.begin(), z.end() - 2);
    TV_CHECK_EQ(decodeError(withIdat(cut)), std::string("png: too little image data"));
}

TV_TEST(png_dimension_limits_and_size_are_checked) {
    const Bytes idat = zlibStored(Bytes{0, 0});
    auto header = [&](uint32_t w, uint32_t h) {
        return frame({{"IHDR", ihdr(w, h, 8, 0)}, {"IDAT", idat}, {"IEND", {}}});
    };
    // Zero and above the per-side limit (16384): bad dimensions.
    TV_CHECK_EQ(decodeError(header(0, 1)), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(header(1, 0)), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(header(16385, 1)), std::string("png: bad image dimensions"));
    TV_CHECK_EQ(decodeError(header(1, 16385)), std::string("png: bad image dimensions"));
    // Over the pixel cap kPngMaxPixels = 2^26 (8192 x 8192): rejected from the header alone.
    TV_CHECK_EQ(decodeError(header(8193, 8192)), std::string("png: image too large"));
    TV_CHECK_EQ(decodeError(header(16384, 16384)), std::string("png: image too large"));
    // Within the cap the header passes; the two data bytes are far too little.
    TV_CHECK_EQ(decodeError(header(8192, 8192)), std::string("png: too little image data"));
    TV_CHECK_EQ(decodeError(header(16384, 4096)), std::string("png: too little image data"));
    TV_CHECK_EQ(decodeError(header(16384, 1)), std::string("png: too little image data"));
}

TV_TEST(png_zlib_bomb_stops_at_expected_size) {
    // A 1x1 RGBA image expects 5 raw bytes; the stream holds a megabyte. Decoding must stop at
    // the expected size instead of inflating the whole stream.
    const Bytes bomb = zlibStored(Bytes(size_t(1) << 20, 0));
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(1, 1, 8, 6)}, {"IDAT", bomb}, {"IEND", {}}})),
                std::string("png: too much image data"));
    // The same deflate data (zlib header and trailer removed) is refused at maxOutput.
    const Bytes raw(bomb.begin() + 2, bomb.end() - 4);
    TV_CHECK_EQ(inflateToString(raw, 5), std::string("inflate: output exceeds maxOutput"));
}

// Bits written least significant first, as DEFLATE packs them: (value, bit count) fields.
Bytes bitsLsb(std::initializer_list<std::pair<uint32_t, int>> fields) {
    Bytes out;
    size_t bit = 0;
    for (const auto& f : fields) {
        for (int i = 0; i < f.second; ++i, ++bit) {
            if (bit % 8 == 0) out.push_back(0);
            if ((f.first >> i) & 1u) out.back() = static_cast<uint8_t>(out.back() | (1u << (bit % 8)));
        }
    }
    return out;
}

TV_TEST(png_inflate_code_counts_limited_like_zlib) {
    // Dynamic block (BFINAL 1, BTYPE 2) with HLIT 287 (286 max) or HDIST 32 (30 max).
    TV_CHECK_EQ(inflateToString(bitsLsb({{1, 1}, {2, 2}, {30, 5}, {0, 5}, {0, 4}})),
                std::string("inflate: bad code counts"));
    TV_CHECK_EQ(inflateToString(bitsLsb({{1, 1}, {2, 2}, {0, 5}, {31, 5}, {0, 4}})),
                std::string("inflate: bad code counts"));
}

TV_TEST(png_plte_and_trns_after_idat_are_errors) {
    const Bytes z = zlibStored(Bytes{0, 0});
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(1, 1, 8, 3)}, {"IDAT", z}, {"PLTE", Bytes{1, 2, 3}}, {"IEND", {}}})),
                std::string("png: PLTE after IDAT"));
    TV_CHECK_EQ(decodeError(frame({{"IHDR", ihdr(1, 1, 8, 0)}, {"IDAT", z}, {"tRNS", Bytes{0, 0}}, {"IEND", {}}})),
                std::string("png: tRNS after IDAT"));
}

TV_TEST(png_real_file_atlas_wilds) {
    const Bytes file = readFile(TV_TEST_DATA_DIR "/content/atlas_wilds.png");
    TV_REQUIRE(!file.empty());
    Image img;
    std::string err;
    TV_REQUIRE(decodePng(file, img, &err));
    TV_CHECK_EQ(img.width, 256u);
    TV_CHECK_EQ(img.height, 512u);
    TV_CHECK_EQ(img.rgba.size(), size_t(256) * 512 * 4);

    // Sum of R, G and B over the image (computed by Python's zlib decoder); alpha is opaque.
    uint64_t sum = 0;
    bool opaque = true;
    for (size_t i = 0; i < img.rgba.size(); i += 4) {
        sum += img.rgba[i] + img.rgba[i + 1] + img.rgba[i + 2];
        opaque = opaque && img.rgba[i + 3] == 255;
    }
    TV_CHECK_EQ(sum, uint64_t(44848623));
    TV_CHECK(opaque);

    auto texel = [&](uint32_t x, uint32_t y, uint8_t r, uint8_t g, uint8_t b) {
        const uint8_t* t = img.texel(x, y);
        TV_CHECK_EQ(int(t[0]), int(r));
        TV_CHECK_EQ(int(t[1]), int(g));
        TV_CHECK_EQ(int(t[2]), int(b));
    };
    texel(0, 0, 136, 139, 143);
    texel(1, 0, 143, 147, 151);
    texel(255, 0, 160, 118, 71);
    texel(10, 20, 153, 157, 161);
    texel(128, 256, 42, 68, 74);
    texel(100, 300, 151, 131, 84);
    texel(0, 511, 128, 128, 128);
    texel(255, 511, 128, 128, 128);
}

} // namespace
