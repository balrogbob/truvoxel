#include "render/debug_text.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <string>

#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {
namespace {

constexpr uint32_t kCellBytes = 4;
constexpr uint32_t kGridBytes = DebugText::kCols * DebugText::kRows * kCellBytes;

} // namespace

DebugText::DebugText(const Context& context, DeviceAllocator& allocator, uint32_t frameSlots)
    : m_context(context), m_allocator(allocator), m_cells(kCols * kRows, 0u) {
    TV_ASSERT(frameSlots > 0, "DebugText needs at least one frame slot");
    m_buffers.reserve(frameSlots);
    for (uint32_t slot = 0; slot < frameSlots; ++slot) {
        BufferDesc desc{};
        desc.size = kGridBytes;
        desc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        desc.memory = MemoryUsage::Upload;
        desc.name = "debug text";
        Buffer buffer = createBuffer(m_context, m_allocator, desc);
        TV_ASSERT(buffer.mapped() != nullptr, "debug text buffer is not host-mapped");
        m_buffers.push_back(buffer);
    }
}

DebugText::~DebugText() {
    for (Buffer& buffer : m_buffers) destroyBuffer(m_context, m_allocator, buffer);
    m_buffers.clear();
}

void DebugText::clear() {
    std::memset(m_cells.data(), 0, m_cells.size() * sizeof(uint32_t));
}

void DebugText::print(uint32_t col, uint32_t row, Color color, const char* fmt, ...) {
    if (row >= kRows || col >= kCols) return;

    // Format the whole string; the caller's text may be longer than any fixed buffer.
    va_list args;
    va_start(args, fmt);
    va_list measure;
    va_copy(measure, args);
    const int needed = std::vsnprintf(nullptr, 0, fmt, measure);
    va_end(measure);

    std::string text;
    if (needed > 0) {
        text.resize(static_cast<size_t>(needed) + 1);
        std::vsnprintf(text.data(), text.size(), fmt, args);
        text.resize(static_cast<size_t>(needed));
    }
    va_end(args);

    const uint32_t colorBits = (static_cast<uint32_t>(color) & 0xFu) << 8;
    const uint32_t backgroundBit = m_background ? (1u << 12) : 0u;
    uint32_t c = col;
    uint32_t r = row;
    for (const char ch : text) {
        if (ch == '\n') {
            ++r;
            c = col;
            if (r >= kRows) break;
            continue;
        }
        if (c >= kCols) continue; // clipped until the next newline
        if (r >= kRows) break;

        const unsigned char code = static_cast<unsigned char>(ch);
        const uint32_t glyph = (code >= 32 && code <= 126) ? code : static_cast<uint32_t>('?');
        m_cells[r * kCols + c] = glyph | colorBits | backgroundBit;
        ++c;
    }
}

VkDeviceAddress DebugText::upload(uint32_t frameSlot) {
    TV_ASSERT(frameSlot < m_buffers.size(), "frame slot %u out of range", frameSlot);
    Buffer& buffer = m_buffers[frameSlot];
    std::memcpy(buffer.mapped(), m_cells.data(), kGridBytes);
    return buffer.address;
}

} // namespace tv
