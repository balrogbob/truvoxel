#include "app/app.hpp"

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/profiler.hpp"
#include "gpu/resources.hpp"
#include "gpu/swapchain.hpp"
#include "gpu/vk.hpp"
#include "platform/window.hpp"
#include "render/debug_text.hpp"
#include "render/graph.hpp"

namespace tv {
namespace {

constexpr uint32_t kStatsInterval = 120;
constexpr uint32_t kMaxDimension = 16384;
constexpr uint32_t kComputeGroupSize = 8;

// Must match the push-constant block in shaders/test_pattern.comp (16 bytes).
struct TestPatternPush {
    uint32_t outImage;
    uint32_t width;
    uint32_t height;
    float time;
};
static_assert(sizeof(TestPatternPush) == 16, "push constant block must match test_pattern.comp");

// Must match the push-constant block in shaders/present.frag (std430; textCells at offset 8).
struct PresentPush {
    uint32_t hdrTexture;
    uint32_t samplerIndex;
    uint64_t textCells;
    float exposure;
    uint32_t showText;
};
static_assert(sizeof(PresentPush) == 24, "push constant block must match present.frag");
static_assert(offsetof(PresentPush, textCells) == 8, "textCells must sit at offset 8");
static_assert(offsetof(PresentPush, exposure) == 16, "exposure must sit at offset 16");
static_assert(offsetof(PresentPush, showText) == 20, "showText must sit at offset 20");
static_assert(sizeof(PresentPush) <= BindlessHeap::kPushConstantSize,
              "push constants exceed the bindless layout's range");

struct FrameSync {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
};

[[noreturn]] void usageError(const std::string& message) {
    std::fprintf(stderr, "error: %s\n", message.c_str());
    std::fprintf(stderr,
                 "usage: truvoxel [--width N] [--height N] [--frames N] [--validation]\n"
                 "                [--no-validation] [--no-vsync] [--help]\n");
    std::exit(2);
}

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage: truvoxel [options]\n"
                 "  --width N        window width in screen coordinates, 1..%u (default 1280)\n"
                 "  --height N       window height in screen coordinates, 1..%u (default 720)\n"
                 "  --frames N       render N frames then exit; 0 runs until the window closes (default 0)\n"
                 "  --validation     enable Vulkan validation layers\n"
                 "  --no-validation  disable Vulkan validation layers\n"
                 "  --no-vsync       do not wait for vblank when presenting\n"
                 "  --help           print this message and exit\n",
                 kMaxDimension, kMaxDimension);
}

const char* takeValue(int argc, char** argv, int& i) {
    const char* flag = argv[i];
    if (i + 1 >= argc) usageError(std::string(flag) + " requires a value");
    ++i;
    return argv[i];
}

uint32_t parseUnsigned(const char* flag, const char* value, uint32_t minValue, uint32_t maxValue) {
    if (value[0] < '0' || value[0] > '9')
        usageError(std::string(flag) + " expects a non-negative number, got '" + value + "'");
    char* end = nullptr;
    errno = 0;
    const unsigned long parsed = std::strtoul(value, &end, 10);
    if (end == value || *end != '\0' || errno == ERANGE || parsed < minValue || parsed > maxValue)
        usageError(std::string(flag) + " must be between " + std::to_string(minValue) + " and " +
                   std::to_string(maxValue) + ", got '" + value + "'");
    return static_cast<uint32_t>(parsed);
}

FrameSync createFrameSync(VkDevice device, uint32_t queueFamily) {
    FrameSync frame;

    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    poolInfo.queueFamilyIndex = queueFamily;
    TV_VK_CHECK(vkCreateCommandPool(device, &poolInfo, nullptr, &frame.pool));

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = frame.pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    TV_VK_CHECK(vkAllocateCommandBuffers(device, &allocInfo, &frame.cmd));

    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    TV_VK_CHECK(vkCreateSemaphore(device, &semInfo, nullptr, &frame.imageAvailable));

    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    TV_VK_CHECK(vkCreateFence(device, &fenceInfo, nullptr, &frame.inFlight));

    return frame;
}

// Writes this frame's overlay grid. Rows are assigned in order; the layout never depends on
// the timing values, so lines do not jump around.
void buildOverlay(DebugText& text, const Context& context, VkExtent2D extent, double frameMs,
                  double fps, const GpuProfiler& profiler, const MemoryStats& memory,
                  uint32_t barriers, const PipelineManager& pipelines) {
    constexpr double kMiB = 1024.0 * 1024.0;

    text.clear();
    text.setBackground(true); // dark box behind every overlay cell, for readability over HDR
    uint32_t row = 0;
    text.print(1, row++, DebugText::Yellow, "TruVoxel M1 - GPU foundation");
    text.print(1, row++, DebugText::White, "device: %s", context.properties().deviceName);
    text.print(1, row++, DebugText::White, "resolution: %ux%u", extent.width, extent.height);
    text.print(1, row++, DebugText::Green, "frame: %.2f ms (cpu)  %.1f fps", frameMs, fps);

    if (profiler.supported()) {
        text.print(1, row++, DebugText::Green, "gpu total: %.3f ms", profiler.totalMs());
        for (const GpuTiming& timing : profiler.timings()) {
            text.print(3 + 2 * timing.depth, row++, DebugText::Cyan, "%s: %.3f ms",
                       timing.name.c_str(), timing.smoothedMs);
        }
    } else {
        text.print(1, row++, DebugText::Grey, "gpu timestamps: not supported");
    }

    text.print(1, row++, DebugText::White, "memory: %.1f MiB used / %.1f MiB reserved",
               static_cast<double>(memory.usedBytes) / kMiB,
               static_cast<double>(memory.reservedBytes) / kMiB);
    text.print(1, row++, DebugText::White, "blocks: %u  allocations: %u (dedicated %u)",
               memory.blockCount, memory.allocationCount, memory.dedicatedCount);
    text.print(1, row++, DebugText::White, "render graph barriers (last frame): %u", barriers);

    const bool reload = pipelines.hotReloadEnabled();
    text.print(1, row++, reload ? DebugText::Green : DebugText::Grey, "hot reload: %s",
               reload ? "on" : "off");
    if (!pipelines.hotReloadStatus().empty())
        text.print(1, row++, DebugText::Yellow, "reload status: %s",
                   pipelines.hotReloadStatus().c_str());

    text.print(1, row++, DebugText::Grey, "Esc: quit");

    text.setBackground(false);
}

} // namespace

AppOptions parseOptions(int argc, char** argv) {
    AppOptions opts; // validation defaults to kDefaultValidation (on in debug builds)

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0) {
            printUsage(stdout);
            std::exit(0);
        } else if (std::strcmp(arg, "--width") == 0) {
            opts.width = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--height") == 0) {
            opts.height = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--frames") == 0) {
            opts.frames = parseUnsigned(arg, takeValue(argc, argv, i), 0, UINT32_MAX);
        } else if (std::strcmp(arg, "--validation") == 0) {
            opts.validation = true;
        } else if (std::strcmp(arg, "--no-validation") == 0) {
            opts.validation = false;
        } else if (std::strcmp(arg, "--no-vsync") == 0) {
            opts.vsync = false;
        } else {
            usageError(std::string("unknown option '") + arg + "'");
        }
    }
    return opts;
}

// True when the framebuffer no longer matches the swapchain extent (used for SUBOPTIMAL).
static bool framebufferDiffers(const Window& window, VkExtent2D extent) {
    int w = 0;
    int h = 0;
    window.framebufferSize(w, h);
    return w < 0 || h < 0 || static_cast<uint32_t>(w) != extent.width ||
           static_cast<uint32_t>(h) != extent.height;
}

// Owns every object that holds Vulkan or GLFW state. Everything is destroyed when this returns
// (in reverse declaration order), so validation messages emitted during teardown are counted by
// the caller. validationActive receives Context::validationActive().
static void runScoped(const AppOptions& options, bool& validationActive) {
    // Declaration order matters for destruction: the render-side objects declared last go first,
    // then Swapchain, Context and Window.
    WindowDesc windowDesc;
    windowDesc.width = static_cast<int>(options.width);
    windowDesc.height = static_cast<int>(options.height);
    Window window(windowDesc);

    ContextDesc contextDesc;
    contextDesc.enableValidation = options.validation;
    Context context(contextDesc, window);
    validationActive = context.validationActive();

    window.waitWhileMinimized();
    if (window.shouldClose()) return;

    int fbWidth = 0;
    int fbHeight = 0;
    window.framebufferSize(fbWidth, fbHeight);
    Swapchain swapchain(context, static_cast<uint32_t>(fbWidth), static_cast<uint32_t>(fbHeight),
                        options.vsync);

    const VkDevice device = context.device();

    std::vector<FrameSync> frames;
    frames.reserve(kFramesInFlight);
    for (uint32_t i = 0; i < kFramesInFlight; ++i)
        frames.push_back(createFrameSync(device, context.queueFamily()));

    // Render-side objects. Declared after Swapchain so they are destroyed before it.
    // Construction order: allocator and heap first (everything below may allocate or hold indices
    // from them), then the deletion queue (pushed to by the pipelines, the graph and the
    // swapchain recreation), then the objects that hold references to any of those.
    // Teardown is the reverse: graph, debugText, profiler, pipelines, deletions (already flushed
    // explicitly at shutdown), heap, allocator.
    DeviceAllocator allocator(context);
    BindlessHeap heap(context);
    DeletionQueue deletions;
    PipelineManager pipelines(context, heap);
    GpuProfiler profiler(context, kFramesInFlight);
    DebugText debugText(context, allocator, kFramesInFlight);
    RenderGraph graph(context, allocator, heap, profiler, deletions);

    // Wait stage for the swapchain's acquire semaphore. The first use of the swapchain image is
    // the present-pass colour attachment, so the layout transition only has to wait for colour
    // output; the compute pass that precedes it may run before the image is acquired.
    constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

    ComputePipelineDesc testPatternDesc;
    testPatternDesc.shader = "test_pattern.comp";
    const PipelineHandle testPattern = pipelines.createCompute(testPatternDesc);

    GraphicsPipelineDesc presentDesc;
    presentDesc.vertexShader = "fullscreen.vert";
    presentDesc.fragmentShader = "present.frag";
    presentDesc.colorFormats = {swapchain.format()};
    const PipelineHandle present = pipelines.createGraphics(presentDesc);
    VkFormat presentFormat = swapchain.format();

    // Rebuilds the swapchain for the current framebuffer size. Returns false if the surface is
    // not ready (the swapchain is then unchanged); the caller retries on a later frame. The
    // present pipeline is updated only when the swapchain format changed.
    uint64_t frameNumber = 0;
    auto recreateSwapchain = [&]() -> bool {
        int w = 0;
        int h = 0;
        window.framebufferSize(w, h);
        if (w <= 0 || h <= 0) return false;
        if (!swapchain.recreate(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) return false;
        if (swapchain.format() != presentFormat) {
            presentFormat = swapchain.format();
            pipelines.setColorFormats(present, {presentFormat}, deletions, frameNumber);
        }
        return true;
    };

    const auto startTime = std::chrono::steady_clock::now();
    auto lastFrameTime = startTime;
    auto statsTime = startTime;
    uint32_t statsFrames = 0;
    double frameMs = 0.0;
    double fps = 0.0;
    bool haveFrameSample = false;
    bool needRebuild = false;

    while (!window.shouldClose() && (options.frames == 0 || frameNumber < options.frames)) {
        window.pollEvents();
        window.waitWhileMinimized();
        if (window.shouldClose()) break;

        if (window.consumeResized()) needRebuild = true;
        if (needRebuild) {
            // Surface not ready yet: keep the request and try again on a later iteration.
            if (!recreateSwapchain()) continue;
            needRebuild = false;
        }

        const uint32_t slot = static_cast<uint32_t>(frameNumber % kFramesInFlight);
        FrameSync& frame = frames[slot];
        TV_VK_CHECK(vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX));

        // The slot's previous frame is complete now, so everything it released can go.
        if (frameNumber >= kFramesInFlight) deletions.collect(frameNumber - kFramesInFlight);
        pipelines.pollHotReload(deletions, frameNumber);

        uint32_t imageIndex = 0;
        const VkResult acquired = swapchain.acquire(frame.imageAvailable, imageIndex);
        if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
            // Nothing was submitted and the fence is still signalled. Rebuild at the top of the
            // next iteration, after pollEvents/waitWhileMinimized, so a not-ready surface does
            // not spin here.
            needRebuild = true;
            continue;
        }

        const auto now = std::chrono::steady_clock::now();
        const double intervalMs = std::chrono::duration<double, std::milli>(now - lastFrameTime).count();
        lastFrameTime = now;
        frameMs = haveFrameSample ? frameMs * 0.9 + intervalMs * 0.1 : intervalMs;
        haveFrameSample = true;
        fps = frameMs > 0.0 ? 1000.0 / frameMs : 0.0;

        // Only reset the fence once we know work will be submitted for it.
        TV_VK_CHECK(vkResetFences(device, 1, &frame.inFlight));
        TV_VK_CHECK(vkResetCommandBuffer(frame.cmd, 0));

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        TV_VK_CHECK(vkBeginCommandBuffer(frame.cmd, &beginInfo));

        profiler.beginFrame(frame.cmd, slot);
        graph.reset(frameNumber);

        const VkExtent2D extent = swapchain.extent();
        const float elapsed = std::chrono::duration<float>(now - startTime).count();

        // Overlay text is built before graph.execute, since the present pass reads its address.
        buildOverlay(debugText, context, extent, frameMs, fps, profiler, allocator.stats(),
                     graph.lastBarrierCount(), pipelines);
        const VkDeviceAddress textCells = debugText.upload(slot);

        const ImageHandle swap = graph.importImage(
            "swapchain", swapchain.image(imageIndex), swapchain.view(imageIndex), swapchain.format(),
            extent, Access::None, Access::Present, kAcquireWaitStage);

        GraphImageDesc hdrDesc;
        hdrDesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        hdrDesc.width = extent.width;
        hdrDesc.height = extent.height;
        const ImageHandle hdr = graph.createImage("hdr", hdrDesc);

        graph.addPass(
            "test_pattern",
            [&](PassBuilder& pass) { pass.use(hdr, Access::ComputeWrite); },
            [&heap, &pipelines, testPattern, hdr, extent, elapsed](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines.get(testPattern));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);

                TestPatternPush push{};
                push.outImage = ctx.storageIndex(hdr);
                push.width = extent.width;
                push.height = extent.height;
                push.time = elapsed;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDispatch(cmd, (extent.width + kComputeGroupSize - 1) / kComputeGroupSize,
                              (extent.height + kComputeGroupSize - 1) / kComputeGroupSize, 1);
            });

        graph.addPass(
            "present",
            [&](PassBuilder& pass) {
                pass.use(hdr, Access::FragmentSampled);
                pass.use(swap, Access::ColorAttachment);
            },
            [&heap, &pipelines, present, hdr, swap, extent, textCells](PassContext& ctx) {
                VkCommandBuffer cmd = ctx.cmd();

                VkRenderingAttachmentInfo colorAttachment{};
                colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                colorAttachment.imageView = ctx.view(swap);
                colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE; // fully overwritten
                colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

                VkRenderingInfo renderingInfo{};
                renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
                renderingInfo.renderArea.offset = {0, 0};
                renderingInfo.renderArea.extent = extent;
                renderingInfo.layerCount = 1;
                renderingInfo.colorAttachmentCount = 1;
                renderingInfo.pColorAttachments = &colorAttachment;
                vkCmdBeginRendering(cmd, &renderingInfo);

                VkViewport viewport{};
                viewport.x = 0.0f;
                viewport.y = 0.0f;
                viewport.width = static_cast<float>(extent.width);
                viewport.height = static_cast<float>(extent.height);
                viewport.minDepth = 0.0f;
                viewport.maxDepth = 1.0f;
                vkCmdSetViewport(cmd, 0, 1, &viewport);

                VkRect2D scissor{};
                scissor.offset = {0, 0};
                scissor.extent = extent;
                vkCmdSetScissor(cmd, 0, 1, &scissor);

                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines.get(present));
                heap.bind(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);

                PresentPush push{};
                push.hdrTexture = ctx.sampledIndex(hdr);
                push.samplerIndex = BindlessHeap::LinearClamp;
                push.textCells = textCells;
                push.exposure = 1.0f;
                push.showText = 1;
                heap.pushConstants(cmd, &push, static_cast<uint32_t>(sizeof(push)));

                vkCmdDraw(cmd, 3, 1, 0, 0);
                vkCmdEndRendering(cmd);
            });

        graph.execute(frame.cmd);
        TV_VK_CHECK(vkEndCommandBuffer(frame.cmd));

        VkCommandBufferSubmitInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cmdInfo.commandBuffer = frame.cmd;

        // Must match kAcquireWaitStage, which the graph uses to chain the swapchain image's first
        // layout transition after this wait.
        VkSemaphoreSubmitInfo waitInfo{};
        waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waitInfo.semaphore = frame.imageAvailable;
        waitInfo.stageMask = kAcquireWaitStage;

        VkSemaphoreSubmitInfo signalInfo{};
        signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        signalInfo.semaphore = swapchain.renderFinished(imageIndex);
        signalInfo.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;

        VkSubmitInfo2 submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submit.waitSemaphoreInfoCount = 1;
        submit.pWaitSemaphoreInfos = &waitInfo;
        submit.commandBufferInfoCount = 1;
        submit.pCommandBufferInfos = &cmdInfo;
        submit.signalSemaphoreInfoCount = 1;
        submit.pSignalSemaphoreInfos = &signalInfo;
        TV_VK_CHECK(vkQueueSubmit2(context.queue(), 1, &submit, frame.inFlight));

        const VkResult presented = swapchain.present(context.queue(), imageIndex);
        if (presented == VK_ERROR_OUT_OF_DATE_KHR) {
            needRebuild = true;
        } else if (presented == VK_SUBOPTIMAL_KHR && framebufferDiffers(window, swapchain.extent())) {
            // SUBOPTIMAL can persist on some platforms; only rebuild when the size really changed.
            needRebuild = true;
        }

        ++frameNumber;

        if (++statsFrames == kStatsInterval) {
            const auto statsNow = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(statsNow - statsTime).count();
            const double count = static_cast<double>(statsFrames);
            TV_LOG_INFO("avg %.1f fps, %.3f ms/frame", count / seconds, seconds * 1000.0 / count);
            statsTime = statsNow;
            statsFrames = 0;
        }
    }

    // Release everything this function created. Pending deletions reference the heap and the
    // allocator, so they run now, while both still exist. The remaining objects are destroyed
    // by their destructors in reverse declaration order when this function returns.
    context.waitIdle();
    deletions.flush();
    for (FrameSync& frame : frames) {
        vkDestroySemaphore(device, frame.imageAvailable, nullptr);
        vkDestroyFence(device, frame.inFlight, nullptr);
        vkDestroyCommandPool(device, frame.pool, nullptr); // frees frame.cmd
    }
    frames.clear();
}

int runApp(const AppOptions& options) {
    TV_LOG_INFO("options: %ux%u frames=%u validation=%s vsync=%s", options.width, options.height,
                options.frames, options.validation ? "on" : "off", options.vsync ? "on" : "off");

    bool validationActive = false;
    runScoped(options, validationActive);

    // Read the counters only now: teardown messages (leaked objects reported by vkDestroyDevice /
    // vkDestroyInstance) are emitted while the render objects, Swapchain, Context and Window are
    // destroyed above.
    if (!options.validation) return 0;
    if (!validationActive) {
        TV_LOG_ERROR("validation requested but not active");
        return 1;
    }
    const uint32_t errors = Context::validationErrorCount();
    const uint32_t warnings = Context::validationWarningCount();
    TV_LOG_INFO("validation: %u errors, %u warnings", errors, warnings);
    return errors > 0 ? 1 : 0;
}

} // namespace tv
