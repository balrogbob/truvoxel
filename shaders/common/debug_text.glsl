// Debug text overlay: samples the per-frame cell grid written by DebugText (src/render/debug_text.cpp)
// and returns premultiplied colour + alpha for compositing. Cell encoding and grid size must match
// src/render/debug_text.hpp (kCols = 160, kRows = 64).
#ifndef TV_DEBUG_TEXT_GLSL
#define TV_DEBUG_TEXT_GLSL

// Requires (declared by the including shader before any include, because #extension is only
// valid before other code): GL_EXT_buffer_reference, GL_EXT_buffer_reference2,
// GL_EXT_scalar_block_layout, GL_EXT_shader_explicit_arithmetic_types_int64.

const uint TV_TEXT_COLS = 160u;
const uint TV_TEXT_ROWS = 64u;

layout(buffer_reference, scalar) readonly buffer TvTextCells {
    uint cells[];
};

// 8x16 glyphs for ASCII 32..126, 4 words per glyph (rows 4k..4k+3 in word k,
// row r in byte r%4 of its word, bit 7-x is column x). Hand-designed 5x8 pixel glyphs
// (columns 1..5 of the cell) scaled 1x horizontally and 2x vertically: design row s covers
// cell rows 2s and 2s+1, so the x-height sits on design rows 2..6 (baseline below row 6)
// and design row 7 (cell rows 14..15) holds the descenders of g j p q y.
const uint TV_FONT[95 * 4] = uint[95 * 4](
    0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x10101010u, 0x10101010u, 0x00001010u, 0x00001010u,
    0x28282828u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x7C7C2828u, 0x28282828u, 0x7C7C2828u, 0x00002828u,
    0x3C3C1010u, 0x38385050u, 0x78781414u, 0x00001010u,
    0x68686464u, 0x10100808u, 0x2C2C2020u, 0x00000C0Cu,
    0x48483030u, 0x20205050u, 0x48485454u, 0x00003434u,
    0x10101010u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x10100808u, 0x20202020u, 0x10102020u, 0x00000808u,
    0x10102020u, 0x08080808u, 0x10100808u, 0x00002020u,
    0x54540000u, 0x7C7C3838u, 0x54543838u, 0x00000000u,
    0x10100000u, 0x7C7C1010u, 0x10101010u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x10101010u, 0x00002020u,
    0x00000000u, 0x7C7C0000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x10100000u, 0x00000000u,
    0x04040404u, 0x10100808u, 0x40402020u, 0x00004040u,
    0x44443838u, 0x54544C4Cu, 0x44446464u, 0x00003838u,
    0x30301010u, 0x10101010u, 0x10101010u, 0x00003838u,
    0x44443838u, 0x08080404u, 0x20201010u, 0x00007C7Cu,
    0x08087C7Cu, 0x08081010u, 0x44440404u, 0x00003838u,
    0x18180808u, 0x48482828u, 0x08087C7Cu, 0x00000808u,
    0x40407C7Cu, 0x04047878u, 0x44440404u, 0x00003838u,
    0x20201818u, 0x78784040u, 0x44444444u, 0x00003838u,
    0x04047C7Cu, 0x10100808u, 0x20202020u, 0x00002020u,
    0x44443838u, 0x38384444u, 0x44444444u, 0x00003838u,
    0x44443838u, 0x3C3C4444u, 0x08080404u, 0x00003030u,
    0x10100000u, 0x00000000u, 0x10100000u, 0x00000000u,
    0x10100000u, 0x00000000u, 0x10101010u, 0x00002020u,
    0x10100808u, 0x40402020u, 0x10102020u, 0x00000808u,
    0x00000000u, 0x00007C7Cu, 0x00007C7Cu, 0x00000000u,
    0x10102020u, 0x04040808u, 0x10100808u, 0x00002020u,
    0x44443838u, 0x08080404u, 0x00001010u, 0x00001010u,
    0x44443838u, 0x54545C5Cu, 0x40405C5Cu, 0x00003838u,
    0x44443838u, 0x7C7C4444u, 0x44444444u, 0x00004444u,
    0x44447878u, 0x78784444u, 0x44444444u, 0x00007878u,
    0x44443838u, 0x40404040u, 0x44444040u, 0x00003838u,
    0x44447878u, 0x44444444u, 0x44444444u, 0x00007878u,
    0x40407C7Cu, 0x78784040u, 0x40404040u, 0x00007C7Cu,
    0x40407C7Cu, 0x78784040u, 0x40404040u, 0x00004040u,
    0x44443838u, 0x5C5C4040u, 0x44444444u, 0x00003C3Cu,
    0x44444444u, 0x7C7C4444u, 0x44444444u, 0x00004444u,
    0x10103838u, 0x10101010u, 0x10101010u, 0x00003838u,
    0x08081C1Cu, 0x08080808u, 0x48480808u, 0x00003030u,
    0x48484444u, 0x60605050u, 0x48485050u, 0x00004444u,
    0x40404040u, 0x40404040u, 0x40404040u, 0x00007C7Cu,
    0x6C6C4444u, 0x54545454u, 0x44444444u, 0x00004444u,
    0x64644444u, 0x4C4C5454u, 0x44444444u, 0x00004444u,
    0x44443838u, 0x44444444u, 0x44444444u, 0x00003838u,
    0x44447878u, 0x78784444u, 0x40404040u, 0x00004040u,
    0x44443838u, 0x44444444u, 0x48485454u, 0x00003434u,
    0x44447878u, 0x78784444u, 0x48485050u, 0x00004444u,
    0x40403C3Cu, 0x38384040u, 0x04040404u, 0x00007878u,
    0x10107C7Cu, 0x10101010u, 0x10101010u, 0x00001010u,
    0x44444444u, 0x44444444u, 0x44444444u, 0x00003838u,
    0x44444444u, 0x44444444u, 0x28284444u, 0x00001010u,
    0x44444444u, 0x54544444u, 0x6C6C5454u, 0x00004444u,
    0x44444444u, 0x10102828u, 0x44442828u, 0x00004444u,
    0x44444444u, 0x10102828u, 0x10101010u, 0x00001010u,
    0x04047C7Cu, 0x10100808u, 0x40402020u, 0x00007C7Cu,
    0x20203838u, 0x20202020u, 0x20202020u, 0x00003838u,
    0x40404040u, 0x10102020u, 0x04040808u, 0x00000404u,
    0x08083838u, 0x08080808u, 0x08080808u, 0x00003838u,
    0x28281010u, 0x00004444u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x00000000u, 0x00000000u, 0x00007C7Cu,
    0x10102020u, 0x00000000u, 0x00000000u, 0x00000000u,
    0x00000000u, 0x04043838u, 0x44443C3Cu, 0x00003C3Cu,
    0x40404040u, 0x44447878u, 0x44444444u, 0x00007878u,
    0x00000000u, 0x40403838u, 0x44444040u, 0x00003838u,
    0x04040404u, 0x44443C3Cu, 0x44444444u, 0x00003C3Cu,
    0x00000000u, 0x44443838u, 0x40407C7Cu, 0x00003838u,
    0x24241818u, 0x70702020u, 0x20202020u, 0x00002020u,
    0x00000000u, 0x44443838u, 0x3C3C4444u, 0x70700404u,
    0x40404040u, 0x44447878u, 0x44444444u, 0x00004444u,
    0x00001010u, 0x10103030u, 0x10101010u, 0x00003838u,
    0x00000808u, 0x08080808u, 0x08080808u, 0x30304848u,
    0x40404040u, 0x50504848u, 0x50506060u, 0x00004848u,
    0x10103030u, 0x10101010u, 0x10101010u, 0x00003838u,
    0x00000000u, 0x54546868u, 0x44445454u, 0x00004444u,
    0x00000000u, 0x64645858u, 0x44444444u, 0x00004444u,
    0x00000000u, 0x44443838u, 0x44444444u, 0x00003838u,
    0x00000000u, 0x44447878u, 0x78784444u, 0x40404040u,
    0x00000000u, 0x44443C3Cu, 0x3C3C4444u, 0x04040404u,
    0x00000000u, 0x64645858u, 0x40404040u, 0x00004040u,
    0x00000000u, 0x40403C3Cu, 0x04043838u, 0x00007878u,
    0x20202020u, 0x20207070u, 0x24242020u, 0x00001818u,
    0x00000000u, 0x44444444u, 0x4C4C4444u, 0x00003434u,
    0x00000000u, 0x44444444u, 0x28284444u, 0x00001010u,
    0x00000000u, 0x44444444u, 0x54545454u, 0x00002828u,
    0x00000000u, 0x28284444u, 0x28281010u, 0x00004444u,
    0x00000000u, 0x44444444u, 0x10102828u, 0x40402020u,
    0x00000000u, 0x08087C7Cu, 0x20201010u, 0x00007C7Cu,
    0x10100808u, 0x20201010u, 0x10101010u, 0x00000808u,
    0x10101010u, 0x10101010u, 0x10101010u, 0x00001010u,
    0x10102020u, 0x08081010u, 0x10101010u, 0x00002020u,
    0x00000000u, 0x54542020u, 0x00000808u, 0x00000000u
);

// Glyph bit for character code `code` at glyph-local column x (0..7) and row y (0..15).
bool tvGlyphBit(uint code, uint x, uint y) {
    uint glyph = (code >= 32u && code <= 126u) ? (code - 32u) : (63u - 32u); // '?' otherwise
    uint word = TV_FONT[glyph * 4u + (y >> 2u)];
    uint bits = (word >> ((y & 3u) * 8u)) & 0xFFu;
    return ((bits >> (7u - x)) & 1u) != 0u;
}

// sRGB electro-optical transfer function (exact piecewise form), per channel.
vec3 tvSrgbToLinear(vec3 c) {
    vec3 low = c / 12.92;
    vec3 high = pow((c + vec3(0.055)) / vec3(1.055), vec3(2.4));
    return mix(high, low, lessThanEqual(c, vec3(0.04045)));
}

// Palette values are sRGB display values; the swapchain is sRGB so the result is linear.
vec3 tvTextColour(uint index) {
    switch (index) {
        case 1u: return tvSrgbToLinear(vec3(0.62, 0.62, 0.66)); // grey
        case 2u: return tvSrgbToLinear(vec3(0.35, 1.00, 0.45)); // green
        case 3u: return tvSrgbToLinear(vec3(1.00, 0.88, 0.25)); // yellow
        case 4u: return tvSrgbToLinear(vec3(1.00, 0.35, 0.35)); // red
        case 5u: return tvSrgbToLinear(vec3(0.35, 0.90, 1.00)); // cyan
        default: return vec3(1.00, 1.00, 1.00);                 // white (linear 1.0 either way)
    }
}

// Premultiplied RGBA for one screen pixel; alpha 0 where nothing is drawn.
vec4 tvDebugText(uint64_t cellsAddress, uvec2 pixel) {
    uvec2 cell = pixel / uvec2(8u, 16u);
    if (cell.x >= TV_TEXT_COLS || cell.y >= TV_TEXT_ROWS) return vec4(0.0);

    TvTextCells grid = TvTextCells(cellsAddress);
    uint value = grid.cells[cell.y * TV_TEXT_COLS + cell.x];
    if (value == 0u) return vec4(0.0);

    uint code = value & 0xFFu;
    uint colour = (value >> 8u) & 0xFu;
    bool box = ((value >> 12u) & 1u) != 0u;

    uvec2 local = pixel - cell * uvec2(8u, 16u);
    vec4 result = box ? vec4(0.0, 0.0, 0.0, 0.6) : vec4(0.0);

    if (code > 32u && tvGlyphBit(code, local.x, local.y)) {
        return vec4(tvTextColour(colour), 1.0);
    }
    // One-pixel drop shadow, down and to the right of each glyph pixel. Glyph columns are 1..5;
    // non-descender glyphs use rows 0..13, so their shadow stays inside the cell. Descender
    // pixels on row 15 cast a shadow below the cell, which is clipped (the cell is the limit).
    if (local.x > 0u && local.y > 0u && tvGlyphBit(code, local.x - 1u, local.y - 1u)) {
        return vec4(0.0, 0.0, 0.0, 0.85);
    }
    return result;
}

#endif
