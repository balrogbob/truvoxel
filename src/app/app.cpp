#include "app/app.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu/context.hpp"
#include "gpu/shader.hpp"
#include "gpu/swapchain.hpp"
#include "gpu/vk.hpp"
#include "platform/window.hpp"

namespace tv {
namespace {

constexpr uint32_t kFramesInFlight = 2;
constexpr uint32_t kStatsInterval = 120;
constexpr uint32_t kMaxDimension = 16384;

// Must match the push-constant block in shaders/background.frag.
struct PushConstants {
    float time;
    float aspect;
    float pad[2];
};
static_assert(sizeof(PushConstants) == 16, "push constant block must match background.frag");

struct FrameSync {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore imageAvailable = VK_NULL_HANDLE;
    VkFence inFlight = VK_NULL_HANDLE;
};

struct BackgroundPipeline {
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkFormat colorFormat = VK_FORMAT_UNDEFINED;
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

VkPipelineLayout createPipelineLayout(VkDevice device) {
    VkPushConstantRange range{};
    range.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    range.offset = 0;
    range.size = static_cast<uint32_t>(sizeof(PushConstants));

    VkPipelineLayoutCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    info.pushConstantRangeCount = 1;
    info.pPushConstantRanges = &range;

    VkPipelineLayout layout = VK_NULL_HANDLE;
    TV_VK_CHECK(vkCreatePipelineLayout(device, &info, nullptr, &layout));
    return layout;
}

// Graphics pipeline for a single colour target of the given format (dynamic rendering).
VkPipeline createPipeline(VkDevice device, VkPipelineLayout layout, VkFormat colorFormat) {
    VkShaderModule vert = loadShaderModule(device, "fullscreen.vert");
    VkShaderModule frag = loadShaderModule(device, "background.frag");

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vert;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = frag;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.blendEnable = VK_FALSE;
    blendAttachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                     VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo colorBlend{};
    colorBlend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlend.attachmentCount = 1;
    colorBlend.pAttachments = &blendAttachment;

    const VkDynamicState dynamicStates[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 2;
    dynamicState.pDynamicStates = dynamicStates;

    VkPipelineRenderingCreateInfo rendering{};
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &colorFormat;
    rendering.depthAttachmentFormat = VK_FORMAT_UNDEFINED;
    rendering.stencilAttachmentFormat = VK_FORMAT_UNDEFINED;

    VkGraphicsPipelineCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 2;
    info.pStages = stages;
    info.pVertexInputState = &vertexInput;
    info.pInputAssemblyState = &inputAssembly;
    info.pViewportState = &viewportState;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depthStencil;
    info.pColorBlendState = &colorBlend;
    info.pDynamicState = &dynamicState;
    info.layout = layout;
    info.renderPass = VK_NULL_HANDLE;
    info.subpass = 0;

    VkPipeline pipeline = VK_NULL_HANDLE;
    TV_VK_CHECK(vkCreateGraphicsPipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline));

    // Shader modules are only needed for pipeline creation.
    vkDestroyShaderModule(device, vert, nullptr);
    vkDestroyShaderModule(device, frag, nullptr);
    return pipeline;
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

void recordFrame(VkCommandBuffer cmd, const Swapchain& swapchain, uint32_t imageIndex,
                 const BackgroundPipeline& bg, const PushConstants& pc) {
    const VkExtent2D extent = swapchain.extent();

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    TV_VK_CHECK(vkBeginCommandBuffer(cmd, &beginInfo));

    VkImageSubresourceRange range{};
    range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    range.baseMipLevel = 0;
    range.levelCount = 1;
    range.baseArrayLayer = 0;
    range.layerCount = 1;

    // UNDEFINED -> COLOR_ATTACHMENT_OPTIMAL before rendering.
    VkImageMemoryBarrier2 toColor{};
    toColor.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    toColor.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toColor.srcAccessMask = 0;
    toColor.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toColor.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    toColor.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toColor.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toColor.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColor.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toColor.image = swapchain.image(imageIndex);
    toColor.subresourceRange = range;

    VkDependencyInfo toColorDep{};
    toColorDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    toColorDep.imageMemoryBarrierCount = 1;
    toColorDep.pImageMemoryBarriers = &toColor;
    vkCmdPipelineBarrier2(cmd, &toColorDep);

    VkRenderingAttachmentInfo colorAttachment{};
    colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    colorAttachment.imageView = swapchain.view(imageIndex);
    colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAttachment.clearValue.color.float32[0] = 0.02f;
    colorAttachment.clearValue.color.float32[1] = 0.03f;
    colorAttachment.clearValue.color.float32[2] = 0.08f;
    colorAttachment.clearValue.color.float32[3] = 1.0f;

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

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bg.pipeline);
    vkCmdPushConstants(cmd, bg.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                       static_cast<uint32_t>(sizeof(PushConstants)), &pc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRendering(cmd);

    // COLOR_ATTACHMENT_OPTIMAL -> PRESENT_SRC_KHR after rendering.
    VkImageMemoryBarrier2 toPresent{};
    toPresent.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    toPresent.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    toPresent.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    // Declares the present read to synchronization validation: without it, every present reports
    // SYNC-HAZARD-PRESENT-AFTER-WRITE. Presentation is already ordered by the renderFinished
    // semaphore, so this only changes what the validation layer sees.
    toPresent.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    toPresent.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT;
    toPresent.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    toPresent.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    toPresent.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresent.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toPresent.image = swapchain.image(imageIndex);
    toPresent.subresourceRange = range;

    VkDependencyInfo toPresentDep{};
    toPresentDep.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    toPresentDep.imageMemoryBarrierCount = 1;
    toPresentDep.pImageMemoryBarriers = &toPresent;
    vkCmdPipelineBarrier2(cmd, &toPresentDep);

    TV_VK_CHECK(vkEndCommandBuffer(cmd));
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
// (Swapchain, then Context, then Window), so validation messages emitted during teardown are
// counted by the caller. validationActive receives Context::validationActive().
static void runScoped(const AppOptions& options, bool& validationActive) {
    // Declaration order matters for destruction: Swapchain first, then Context, then Window.
    // The per-frame objects and pipeline are released explicitly at the end, before these.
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

    BackgroundPipeline bg;
    bg.layout = createPipelineLayout(device);
    bg.colorFormat = swapchain.format();
    bg.pipeline = createPipeline(device, bg.layout, bg.colorFormat);

    // Rebuilds the swapchain for the current framebuffer size. Returns false if the surface is
    // not ready (the swapchain is then unchanged); the caller retries on a later frame. The
    // pipeline is rebuilt only when the swapchain was rebuilt and its format changed.
    auto recreateSwapchain = [&]() -> bool {
        int w = 0;
        int h = 0;
        window.framebufferSize(w, h);
        if (w <= 0 || h <= 0) return false;
        if (!swapchain.recreate(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) return false;
        if (swapchain.format() != bg.colorFormat) {
            context.waitIdle();
            vkDestroyPipeline(device, bg.pipeline, nullptr);
            bg.colorFormat = swapchain.format();
            bg.pipeline = createPipeline(device, bg.layout, bg.colorFormat);
        }
        return true;
    };

    const auto startTime = std::chrono::steady_clock::now();
    auto statsTime = startTime;
    uint32_t statsFrames = 0;
    uint32_t submitted = 0;
    uint32_t slot = 0;
    bool needRebuild = false;

    while (!window.shouldClose() && (options.frames == 0 || submitted < options.frames)) {
        window.pollEvents();
        window.waitWhileMinimized();
        if (window.shouldClose()) break;

        if (window.consumeResized()) needRebuild = true;
        if (needRebuild) {
            // Surface not ready yet: keep the request and try again on a later iteration.
            if (!recreateSwapchain()) continue;
            needRebuild = false;
        }

        FrameSync& frame = frames[slot];
        TV_VK_CHECK(vkWaitForFences(device, 1, &frame.inFlight, VK_TRUE, UINT64_MAX));

        uint32_t imageIndex = 0;
        const VkResult acquired = swapchain.acquire(frame.imageAvailable, imageIndex);
        if (acquired == VK_ERROR_OUT_OF_DATE_KHR) {
            // Nothing was submitted and the fence is still signalled. Rebuild at the top of the
            // next iteration, after pollEvents/waitWhileMinimized, so a not-ready surface does
            // not spin here.
            needRebuild = true;
            continue;
        }

        // Only reset the fence once we know work will be submitted for it.
        TV_VK_CHECK(vkResetFences(device, 1, &frame.inFlight));
        TV_VK_CHECK(vkResetCommandBuffer(frame.cmd, 0));

        const VkExtent2D extent = swapchain.extent();
        PushConstants pc{};
        pc.time = std::chrono::duration<float>(std::chrono::steady_clock::now() - startTime).count();
        pc.aspect = static_cast<float>(extent.width) /
                    static_cast<float>(extent.height > 0 ? extent.height : 1);

        recordFrame(frame.cmd, swapchain, imageIndex, bg, pc);

        VkCommandBufferSubmitInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        cmdInfo.commandBuffer = frame.cmd;

        VkSemaphoreSubmitInfo waitInfo{};
        waitInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waitInfo.semaphore = frame.imageAvailable;
        waitInfo.stageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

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

        ++submitted;
        slot = (slot + 1) % kFramesInFlight;

        if (++statsFrames == kStatsInterval) {
            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - statsTime).count();
            const double count = static_cast<double>(statsFrames);
            TV_LOG_INFO("avg %.1f fps, %.3f ms/frame", count / seconds, seconds * 1000.0 / count);
            statsTime = now;
            statsFrames = 0;
        }
    }

    // Release everything this function created, in reverse order of creation.
    context.waitIdle();
    vkDestroyPipeline(device, bg.pipeline, nullptr);
    vkDestroyPipelineLayout(device, bg.layout, nullptr);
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
    // vkDestroyInstance) are emitted while Swapchain, Context and Window are destroyed above.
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
