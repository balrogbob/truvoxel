#pragma once
// zlib inflate (RFC 1950/1951) and PNG decoding (PNG 1.2 / ISO 15948) for glTF textures (M13).
// No third-party code.
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace tv::content {

// Raw DEFLATE stream (RFC 1951): stored, fixed-Huffman and dynamic-Huffman blocks, back
// references up to 32768 bytes. Appends the decoded bytes to `out`. Fails (returns false, sets
// *error "inflate: <what>") on: truncated input, invalid block type 3, a stored block whose
// LEN != ~NLEN, an incomplete or over-subscribed code-length/literal/distance code (an
// incomplete code with a single used length is allowed, as zlib allows for distances), a
// literal/length symbol 286 or 287 or distance symbol 30 or 31, a distance farther back than
// the bytes produced so far, or output beyond `maxOutput` bytes (decoding stops there). On
// success *consumed (if non-null) is the number of input bytes used (the final block's last
// byte included; trailing bytes are ignored).
bool inflateRaw(std::span<const uint8_t> in, std::vector<uint8_t>& out, size_t maxOutput,
                size_t* consumed = nullptr, std::string* error = nullptr);

// zlib stream (RFC 1950): 2-byte header (CM 8, CINFO <= 7, (CMF*256 + FLG) % 31 == 0, FDICT 0,
// else error), DEFLATE data, big-endian Adler-32 of the output (checked, mismatch is an error).
// Appends to `out`; maxOutput as for inflateRaw.
bool zlibDecompress(std::span<const uint8_t> in, std::vector<uint8_t>& out, size_t maxOutput,
                    std::string* error = nullptr);

uint32_t crc32(std::span<const uint8_t> data);   // ISO-HDLC CRC (PNG chunks), init/final ~0
uint32_t adler32(std::span<const uint8_t> data); // RFC 1950

// 8-bit RGBA image, rows top to bottom, 4 bytes per pixel (R, G, B, A). Colour values are as
// stored in the file (sRGB-encoded for glTF base colour and emissive textures).
struct Image {
    uint32_t width = 0;
    uint32_t height = 0;
    std::vector<uint8_t> rgba; // width * height * 4
    bool empty() const { return width == 0 || height == 0; }
    // Texel (x, y), x < width and y < height (asserted).
    const uint8_t* texel(uint32_t x, uint32_t y) const { return rgba.data() + (size_t(y) * width + x) * 4; }
};

inline constexpr uint32_t kPngMaxDimension = 16384;
inline constexpr uint64_t kPngMaxPixels = uint64_t(1) << 26; // 8192 x 8192 (textures; bounds zlib bombs)

// Decodes a PNG file held in memory. Supported: every colour type (0 grey, 2 RGB, 3 palette,
// 4 grey+alpha, 6 RGBA) at every bit depth the standard allows for it (1/2/4/8/16 grey,
// 8/16 RGB, 1/2/4/8 palette, 8/16 grey+alpha and RGBA), filter types 0-4 per row, interlace
// method 0 (none) and 1 (Adam7). Conversion to RGBA8:
//   - 16-bit samples keep their high byte (v >> 8).
//   - Grey at depth d < 8 scales by 255 / (2^d - 1) (exact integers: 1-bit 0/255, 2-bit
//     0/85/170/255, 4-bit v * 17); grey becomes R = G = B.
//   - Palette: PLTE entry (index >= entry count is an error); alpha from tRNS (entries past
//     the tRNS length are 255).
//   - tRNS for colour types 0 and 2 is a key colour compared at the file's bit depth (before
//     any scaling): pixels equal to it get alpha 0, all others 255. Types without alpha and
//     without tRNS get alpha 255.
// Chunks: IHDR must come first; PLTE required for type 3 (allowed and ignored for 2 and 6);
// IDAT chunks are concatenated (they must be consecutive); IEND ends the file. Every chunk's
// CRC is checked. Unknown ancillary chunks (lowercase first letter) are skipped; an unknown
// critical chunk is an error. gAMA, sRGB, iCCP, cHRM are ignored (texels are taken as sRGB).
// Width/height 0 or above kPngMaxDimension, or width * height > kPngMaxPixels, is an error, as
// is filter/compression method != 0, a bad signature, a bad filter type byte, or too little
// or too much decompressed data (trailing zlib output beyond the image is an error).
// On failure returns false, `out` is left empty and *error is "png: <what>".
bool decodePng(std::span<const uint8_t> bytes, Image& out, std::string* error = nullptr);

} // namespace tv::content
