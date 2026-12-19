#pragma once
// Copies a render-graph image into a host-visible buffer during a frame, for verification
// and screenshots. Usage: addPass() while building the frame's graph; after the frame's
// fence has signalled (e.g. after Context::waitIdle()), data() holds the texels.
#include <cstdint>

#include "gpu/resources.hpp"
#include "render/graph.hpp"

namespace tv {

class Context;
class DeviceAllocator;

class ImageReadback {
public:
    ImageReadback(const Context& context, DeviceAllocator& allocator);
    ~ImageReadback(); // destroys the buffer immediately (caller has waited for the device)
    ImageReadback(const ImageReadback&) = delete;
    ImageReadback& operator=(const ImageReadback&) = delete;

    // Adds a pass named `name` that copies mip 0 of `image` (extent, bytesPerTexel per
    // texel, colour aspect) into the readback buffer, tightly packed row-major. The image is
    // used as Access::TransferSrc. (Re)creates the buffer (MemoryUsage::Readback,
    // TRANSFER_DST) if it is too small. After the copy the pass records a buffer memory
    // barrier (COPY / TRANSFER_WRITE -> HOST / HOST_READ) so the host may read it once the
    // frame's fence has signalled (memory is HOST_COHERENT, no invalidate needed); the old buffer is destroyed immediately, so the
    // caller must only call this when no earlier copy is still in flight (e.g. once, or after
    // waiting idle).
    void addPass(RenderGraph& graph, const char* name, ImageHandle image, VkExtent2D extent,
                 uint32_t bytesPerTexel);

    const void* data() const;          // mapped buffer; valid after the copy completed
    VkExtent2D extent() const { return m_extent; }
    uint32_t bytesPerTexel() const { return m_bytesPerTexel; }

private:
    const Context& m_context;
    DeviceAllocator& m_allocator;
    Buffer m_buffer;
    VkExtent2D m_extent{0, 0};
    uint32_t m_bytesPerTexel = 0;
};

// Writes a binary PPM (P6) from RGBA16F texels (half floats, tightly packed): colour =
// sRGB-encode(ACES-fitted(rgb * exposure)), the same tone curve as shaders/present.frag.
// Returns false (and logs) if the file cannot be written.
bool writeHdrScreenshotPpm(const char* path, const void* rgba16f, uint32_t width, uint32_t height,
                           float exposure);

} // namespace tv
