#include "render/readback.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include "core/log.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/resources.hpp"
#include "gpu/vk.hpp"

namespace tv {

namespace {

// IEEE 754 binary16 to binary32. Exact for every input: normals are (1024 + mantissa) * 2^(e-25),
// subnormals are mantissa * 2^-24, infinities and NaN map to their binary32 counterparts.
float halfToFloat(uint16_t h) {
    const bool negative = (h & 0x8000u) != 0;
    const uint32_t exponent = (h >> 10) & 0x1Fu;
    const uint32_t mantissa = h & 0x3FFu;

    float magnitude;
    if (exponent == 0) {
        magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 0x1F) {
        magnitude = mantissa == 0 ? std::numeric_limits<float>::infinity()
                                  : std::numeric_limits<float>::quiet_NaN();
    } else {
        magnitude = std::ldexp(static_cast<float>(1024u + mantissa), static_cast<int>(exponent) - 25);
    }
    return negative ? -magnitude : magnitude;
}

// Same curve as acesFitted in shaders/present.frag, operation for operation.
float acesFitted(float x) {
    const float a = 2.51f;
    const float b = 0.03f;
    const float c = 2.43f;
    const float d = 0.59f;
    const float e = 0.14f;
    const float ratio = (x * (a * x + b)) / (x * (c * x + d) + e);
    return std::fmin(std::fmax(ratio, 0.0f), 1.0f);
}

// Tone maps one linear HDR channel to display-referred [0, 1] sRGB-encoded.
float toneMapChannel(float linear, float exposure) {
    float x = linear * exposure;
    // Non-finite values: NaN is black; the curve tends to 1 as x -> +inf (-inf maps to black
    // so that an invalid negative overflow does not look like a highlight).
    if (std::isnan(x)) return 0.0f;
    if (std::isinf(x)) return x > 0.0f ? 1.0f : 0.0f;
    const float mapped = acesFitted(x);
    // sRGB transfer function (IEC 61966-2-1), piecewise.
    if (mapped <= 0.0031308f) return 12.92f * mapped;
    return 1.055f * std::pow(mapped, 1.0f / 2.4f) - 0.055f;
}

uint8_t toByte(float unit) {
    const float scaled = std::fmin(std::fmax(unit, 0.0f), 1.0f) * 255.0f;
    return static_cast<uint8_t>(std::lround(scaled));
}

} // namespace

ImageReadback::ImageReadback(const Context& context, DeviceAllocator& allocator)
    : m_context(context), m_allocator(allocator) {}

ImageReadback::~ImageReadback() {
    // Caller has waited for the device; the copy is no longer in flight.
    destroyBuffer(m_context, m_allocator, m_buffer);
}

void ImageReadback::addPass(RenderGraph& graph, const char* name, ImageHandle image, VkExtent2D extent,
                            uint32_t bytesPerTexel) {
    TV_ASSERT(extent.width > 0 && extent.height > 0, "ImageReadback extent must be non-zero");
    TV_ASSERT(bytesPerTexel > 0, "ImageReadback bytesPerTexel must be non-zero");

    const VkDeviceSize bytes =
        static_cast<VkDeviceSize>(extent.width) * extent.height * bytesPerTexel;
    if (!m_buffer || m_buffer.size < bytes) {
        destroyBuffer(m_context, m_allocator, m_buffer);
        BufferDesc desc{};
        desc.size = bytes;
        desc.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        desc.memory = MemoryUsage::Readback;
        desc.name = "image readback";
        m_buffer = createBuffer(m_context, m_allocator, desc);
        TV_ASSERT(m_buffer.mapped() != nullptr, "image readback buffer is not host-mapped");
    }
    m_extent = extent;
    m_bytesPerTexel = bytesPerTexel;

    const VkBuffer buffer = m_buffer.handle;
    const VkExtent2D copyExtent = extent;

    graph.addPass(
        name,
        [image](PassBuilder& pass) { pass.use(image, Access::TransferSrc); },
        [image, buffer, copyExtent, bytes](PassContext& ctx) {
            const VkCommandBuffer cmd = ctx.cmd();

            VkBufferImageCopy region{};
            region.bufferOffset = 0;
            region.bufferRowLength = 0;   // tightly packed
            region.bufferImageHeight = 0; // tightly packed
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel = 0;
            region.imageSubresource.baseArrayLayer = 0;
            region.imageSubresource.layerCount = 1;
            region.imageOffset = {0, 0, 0};
            region.imageExtent = {copyExtent.width, copyExtent.height, 1};
            vkCmdCopyImageToBuffer(cmd, ctx.image(image), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   buffer, 1, &region);

            // Make the copy visible to the host. The host read is ordered by the frame's fence.
            VkBufferMemoryBarrier2 barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            // HOST for the CPU read after the fence; COPY so the next copy into this buffer (a later
            // frame) is ordered after this one (write-after-write).
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT | VK_PIPELINE_STAGE_2_COPY_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = buffer;
            barrier.offset = 0;
            barrier.size = bytes;

            VkDependencyInfo info{};
            info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
            info.bufferMemoryBarrierCount = 1;
            info.pBufferMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd, &info);
        });
}

const void* ImageReadback::data() const {
    return m_buffer.mapped();
}

bool writeHdrScreenshotPpm(const char* path, const void* rgba16f, uint32_t width, uint32_t height,
                           float exposure) {
    if (path == nullptr || rgba16f == nullptr || width == 0 || height == 0) {
        TV_LOG_ERROR("writeHdrScreenshotPpm: invalid arguments");
        return false;
    }

    const size_t pixelCount = static_cast<size_t>(width) * height;
    const auto* texels = static_cast<const unsigned char*>(rgba16f);

    const std::string header = "P6\n" + std::to_string(width) + " " + std::to_string(height) + "\n255\n";
    std::vector<unsigned char> out(header.size() + pixelCount * 3);
    std::memcpy(out.data(), header.data(), header.size());

    unsigned char* dst = out.data() + header.size();
    for (size_t i = 0; i < pixelCount; ++i) {
        // Four halves per texel, little-endian in memory (RGBA order).
        const unsigned char* texel = texels + i * 8;
        for (size_t channel = 0; channel < 3; ++channel) {
            const uint16_t bits = static_cast<uint16_t>(
                texel[channel * 2] | (static_cast<uint16_t>(texel[channel * 2 + 1]) << 8));
            const float value = halfToFloat(bits);
            dst[i * 3 + channel] = toByte(toneMapChannel(value, exposure));
        }
    }

#ifdef _WIN32
    // `path` is UTF-8. A narrow fopen on MSVC would take it in the ANSI code page, so the path
    // is built from its UTF-8 bytes and written through a binary std::ofstream instead.
    const std::filesystem::path target(std::u8string(reinterpret_cast<const char8_t*>(path)));
    std::ofstream file(target, std::ios::binary | std::ios::trunc);
    if (!file) {
        TV_LOG_ERROR("writeHdrScreenshotPpm: cannot open '%s' for writing", path);
        return false;
    }
    file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    file.close();
    if (file.fail()) {
        TV_LOG_ERROR("writeHdrScreenshotPpm: failed to write '%s'", path);
        return false;
    }
    return true;
#else
    std::FILE* file = std::fopen(path, "wb");
    if (file == nullptr) {
        TV_LOG_ERROR("writeHdrScreenshotPpm: cannot open '%s' for writing", path);
        return false;
    }
    const bool written = std::fwrite(out.data(), 1, out.size(), file) == out.size();
    const bool closed = std::fclose(file) == 0;
    if (!written || !closed) {
        TV_LOG_ERROR("writeHdrScreenshotPpm: failed to write '%s'", path);
        return false;
    }
    return true;
#endif
}

} // namespace tv
