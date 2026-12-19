#pragma once
// Text overlay: a fixed grid of character cells written on the CPU each frame, uploaded to a
// per-frame-slot host-visible buffer and drawn by shaders/common/debug_text.glsl, which
// composites it in the present pass. Glyphs are 8x16 pixels from an embedded font covering
// printable ASCII 32..126 (the font table lives in the GLSL include). Colours are specified
// as sRGB display values and converted to linear in the shader (the swapchain is sRGB).
// Cell encoding (uint32): bits 0-7 character code, bits 8-11 colour index
// (0 white, 1 grey, 2 green, 3 yellow, 4 red, 5 cyan), bit 12 = draw dark background box.
// A cell value of 0 is empty.
#include <cstdint>
#include <vector>

#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

class Context;
class DeviceAllocator;

class DebugText {
public:
    static constexpr uint32_t kCols = 160;
    static constexpr uint32_t kRows = 64;
    enum Color : uint32_t { White = 0, Grey, Green, Yellow, Red, Cyan };

    DebugText(const Context& context, DeviceAllocator& allocator, uint32_t frameSlots);
    ~DebugText(); // destroys buffers (caller waited for the device)
    DebugText(const DebugText&) = delete;
    DebugText& operator=(const DebugText&) = delete;

    void clear();
    // When enabled, subsequent print() calls set the background-box bit on their cells.
    void setBackground(bool enabled) { m_background = enabled; }
    // printf-style; writes from (col,row) rightwards, clipping at kCols; '\n' moves to the
    // next row at the original column. Characters outside 32..126 print as '?'.
    void print(uint32_t col, uint32_t row, Color color, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
        __attribute__((format(printf, 5, 6)))
#endif
        ;

    // Copies the grid into the slot's buffer; returns its device address (pass it to the
    // shader in push constants). The buffer layout is uint32 cells[kRows][kCols].
    VkDeviceAddress upload(uint32_t frameSlot);

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    std::vector<uint32_t> m_cells;
    bool m_background = false;
    std::vector<Buffer> m_buffers;
};

} // namespace tv
