#include "app/app.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/math.hpp"
#include "gpu/bindless.hpp"
#include "gpu/context.hpp"
#include "gpu/memory.hpp"
#include "gpu/pipelines.hpp"
#include "gpu/profiler.hpp"
#include "gpu/resources.hpp"
#include "gpu/swapchain.hpp"
#include "gpu/upload.hpp"
#include "gpu/vk.hpp"
#include "platform/window.hpp"
#include "render/camera.hpp"
#include "render/debug_text.hpp"
#include "render/graph.hpp"
#include "render/gpu_types.hpp"
#include "render/readback.hpp"
#include "render/traversal_check.hpp"
#include "render/voxel_renderer.hpp"
#include "render/voxel_scene.hpp"
#include "voxel/tree.hpp"
#include "world/scenes.hpp"

namespace tv {
namespace {

constexpr uint32_t kStatsInterval = 120;
constexpr uint32_t kMaxDimension = 16384;
constexpr uint32_t kMinSceneSize = 64;
constexpr uint32_t kMaxSceneSize = 16384;
constexpr uint32_t kVerifyFrames = 3;
constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr double kMiB = 1024.0 * 1024.0;
constexpr double kMetresPerVoxel = 0.0025; // 2.5 mm voxels
constexpr uint64_t kMaxRenderPixels = 67108864ull; // --render-size WxH, total pixels (8192x8192)
constexpr double kMinExposure = 0.01;
constexpr double kMaxExposure = 100.0;
constexpr double kMaxFrameSampleMs = 250.0; // longer frame intervals are clamped in the average

static_assert(kDebugViewCount <= 7, "the debug views are bound to the keys 1..7");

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
                 "                [--no-validation] [--no-vsync] [--render-size WxH]\n"
                 "                [--scene NAME] [--scene-size N] [--view NAME] [--camera SPEC]\n"
                 "                [--count | --no-count] [--exposure X] [--verify]\n"
                 "                [--verify-stride N] [--screenshot PATH] [--help]\n");
    std::exit(2);
}

void printUsage(std::FILE* out) {
    std::fprintf(out,
                 "usage: truvoxel [options]\n"
                 "  --width N          window width in screen coordinates, 1..%u (default 1280)\n"
                 "  --height N         window height in screen coordinates, 1..%u (default 720)\n"
                 "  --frames N         render N frames then exit; 0 runs until the window closes (default 0)\n"
                 "  --validation       enable Vulkan validation layers\n"
                 "  --no-validation    disable Vulkan validation layers\n"
                 "  --no-vsync         do not wait for vblank when presenting\n"
                 "  --render-size WxH  primary/shade resolution, each 1..%u, at most %llu pixels in\n"
                 "                     total (default: the swapchain size)\n"
                 "  --scene NAME       terrain, blobs or spheres (default terrain)\n"
                 "  --scene-size N     scene size in voxels, 64..%u, multiple of 64 (default 2048)\n"
                 "  --view NAME        shaded, normal, depth, steps, material, voxel or face (default shaded)\n"
                 "  --camera SPEC      x,y,z,yawDegrees,pitchDegrees, overriding the scene's view\n"
                 "  --count            count unique visible voxels on the GPU (default off; Tab toggles)\n"
                 "  --no-count         do not count unique visible voxels\n"
                 "  --exposure X       exposure applied by present, %g..%g (default 0.8)\n"
                 "  --verify           compare the GPU visibility with the CPU ray cast on the last\n"
                 "                     frame; implies --count and --frames %u unless --frames is given;\n"
                 "                     fails on mismatches; --frames 0 is a usage error\n"
                 "  --verify-stride N  check every Nth pixel in x and y, 1..%u (default 1)\n"
                 "  --screenshot PATH  write the last frame's shaded image as a PPM (implies --frames %u\n"
                 "                     unless --frames is given; --frames 0 is a usage error)\n"
                 "  --help             print this message and exit\n",
                 kMaxDimension, kMaxDimension, kMaxDimension,
                 static_cast<unsigned long long>(kMaxRenderPixels), kMaxSceneSize, kMinExposure,
                 kMaxExposure, kVerifyFrames, kMaxDimension, kVerifyFrames);
}

// The next argument is the value of `flag`. A value may not start with "--": a missing value is
// reported rather than swallowing the next option.
const char* takeValue(int argc, char** argv, int& i) {
    const char* flag = argv[i];
    if (i + 1 >= argc || std::strncmp(argv[i + 1], "--", 2) == 0)
        usageError(std::string(flag) + " requires a value");
    ++i;
    return argv[i];
}

double parseExposure(const char* flag, const char* value) {
    char* end = nullptr;
    errno = 0;
    const double parsed = std::strtod(value, &end);
    if (end == value || *end != '\0' || errno == ERANGE || !(parsed >= kMinExposure && parsed <= kMaxExposure))
        usageError(std::string(flag) + " must be between " + std::to_string(kMinExposure) + " and " +
                   std::to_string(kMaxExposure) + ", got '" + value + "'");
    return parsed;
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

// Everything the overlay shows that is not in DebugText's own layout.
struct OverlayInfo {
    const Context& context;
    VkExtent2D window;
    VkExtent2D render;
    double frameMs;
    double fps;
    const GpuProfiler& profiler;
    const MemoryStats& memory;
    uint32_t barriers;
    const PipelineManager& pipelines;
    const std::string& sceneDescription;
    uint64_t voxels;
    uint64_t nodes;
    uint64_t gpuSceneBytes;
    const VoxelFrameStats& stats;
    bool counting;
    DebugView view;
    const Camera& camera;
};

// Writes this frame's overlay grid. Rows are assigned in order; the layout never depends on
// the timing values, so lines do not jump around.
void buildOverlay(DebugText& text, const OverlayInfo& o) {
    text.clear();
    text.setBackground(true); // dark box behind every overlay cell, for readability over HDR
    uint32_t row = 0;
    text.print(1, row++, DebugText::Yellow, "TruVoxel M3 - compute traversal");
    text.print(1, row++, DebugText::White, "device: %s", o.context.properties().deviceName);
    text.print(1, row++, DebugText::White, "window: %ux%u  render: %ux%u", o.window.width,
               o.window.height, o.render.width, o.render.height);
    text.print(1, row++, DebugText::Green, "frame: %.2f ms (cpu)  %.1f fps", o.frameMs, o.fps);

    if (o.profiler.supported()) {
        text.print(1, row++, DebugText::Green, "gpu total: %.3f ms", o.profiler.totalMs());
        for (const GpuTiming& timing : o.profiler.timings()) {
            text.print(3 + 2 * timing.depth, row++, DebugText::Cyan, "%s: %.3f ms",
                       timing.name.c_str(), timing.smoothedMs);
        }
    } else {
        text.print(1, row++, DebugText::Grey, "gpu timestamps: not supported");
    }

    text.print(1, row++, DebugText::White, "scene: %s", o.sceneDescription.c_str());
    text.print(1, row++, DebugText::White,
               "stored voxels: %llu  live nodes: %llu  GPU scene: %.1f MiB",
               static_cast<unsigned long long>(o.voxels), static_cast<unsigned long long>(o.nodes),
               static_cast<double>(o.gpuSceneBytes) / kMiB);

    if (!o.counting) {
        text.print(1, row++, DebugText::Grey, "unique visible voxels: off (Tab)");
    } else if (!o.stats.valid) {
        text.print(1, row++, DebugText::Grey, "unique visible voxels: pending");
    } else {
        text.print(1, row++, DebugText::Green,
                   "unique visible voxels: %u  (frame %llu, hit pixels %u of %llu)",
                   o.stats.uniqueVoxels, static_cast<unsigned long long>(o.stats.frameNumber),
                   o.stats.hitPixels, static_cast<unsigned long long>(o.stats.width) * o.stats.height);
        text.print(1, row++, DebugText::White, "traversal steps: avg %.2f  max %u",
                   o.stats.averageSteps, o.stats.maxSteps);
        if (o.stats.hashOverflow > 0) {
            text.print(1, row++, DebugText::Red,
                       "hash set overflow: %u inserts dropped (unique count is a lower bound)",
                       o.stats.hashOverflow);
        }
    }

    text.print(1, row++, DebugText::White, "view: %s", debugViewName(o.view));
    text.print(1, row++, DebugText::White,
               "camera: %.1f %.1f %.1f voxels  (%.3f %.3f %.3f m)", o.camera.position.x,
               o.camera.position.y, o.camera.position.z, o.camera.position.x * kMetresPerVoxel,
               o.camera.position.y * kMetresPerVoxel, o.camera.position.z * kMetresPerVoxel);
    text.print(1, row++, DebugText::White, "yaw %.1f deg  pitch %.1f deg",
               o.camera.yaw * kRadToDeg, o.camera.pitch * kRadToDeg);

    text.print(1, row++, DebugText::White, "memory: %.1f MiB used / %.1f MiB reserved",
               static_cast<double>(o.memory.usedBytes) / kMiB,
               static_cast<double>(o.memory.reservedBytes) / kMiB);
    text.print(1, row++, DebugText::White, "blocks: %u  allocations: %u (dedicated %u)",
               o.memory.blockCount, o.memory.allocationCount, o.memory.dedicatedCount);
    text.print(1, row++, DebugText::White, "render graph barriers (last frame): %u", o.barriers);

    const bool reload = o.pipelines.hotReloadEnabled();
    text.print(1, row++, reload ? DebugText::Green : DebugText::Grey, "hot reload: %s",
               reload ? "on" : "off");
    if (!o.pipelines.hotReloadStatus().empty())
        text.print(1, row++, DebugText::Yellow, "reload status: %s",
                   o.pipelines.hotReloadStatus().c_str());

    text.print(1, row++, DebugText::Grey, "WASD move  Q/E down/up  Shift fast  Ctrl slow  right-drag look");
    text.print(1, row++, DebugText::Grey, "1-7 view  Tab count  F1 overlay  Esc quit");

    text.setBackground(false);
}

// Compares the GPU visibility buffer of the last frame with the CPU ray cast, and (for stride 1)
// the GPU unique-voxel count with the CPU count of the same texels. Returns true when it passed.
bool verifyLastFrame(const voxel::VoxelTree& tree, const VoxelRenderer& renderer,
                     const ImageReadback& readback, const AppOptions& options,
                     bool countedLastFrame) {
    const auto* texels = static_cast<const VisibilityTexel*>(readback.data());
    const TraversalCheckResult result =
        checkTraversal(tree, renderer.frameUniforms(), texels, options.verifyStride);

    TV_LOG_INFO("verify: %llu pixels checked (stride %u): %llu exact, %llu grazing, %llu mismatches",
                static_cast<unsigned long long>(result.checked), options.verifyStride,
                static_cast<unsigned long long>(result.exactMatches),
                static_cast<unsigned long long>(result.grazing),
                static_cast<unsigned long long>(result.mismatches));
    TV_LOG_INFO("verify: GPU hits %llu, CPU hits %llu, CPU unique voxels %llu",
                static_cast<unsigned long long>(result.gpuHits),
                static_cast<unsigned long long>(result.cpuHits),
                static_cast<unsigned long long>(result.cpuUniqueVoxels));

    bool passed = result.passed();
    if (!result.passed()) {
        TV_LOG_ERROR("verify: traversal mismatch, first: %s", result.firstMismatch.c_str());
    }

    if (!countedLastFrame) {
        TV_LOG_ERROR("verify: counting was off on the last frame, unique count not compared");
        passed = false;
    } else if (options.verifyStride != 1) {
        TV_LOG_INFO("verify: unique count not compared (stride %u)", options.verifyStride);
    } else {
        const VoxelFrameStats gpu = renderer.readStatsNow();
        if (static_cast<uint64_t>(gpu.hitPixels) != result.gpuHits) {
            TV_LOG_ERROR("verify: GPU stats hit pixels %u != visibility-buffer hits %llu", gpu.hitPixels,
                         static_cast<unsigned long long>(result.gpuHits));
            passed = false;
        }
        if (gpu.hashOverflow > 0) {
            TV_LOG_WARN("verify: hash set overflowed (%u inserts dropped), unique count is a lower bound",
                        gpu.hashOverflow);
            if (gpu.uniqueVoxels > result.cpuUniqueVoxels) {
                TV_LOG_ERROR("verify: GPU unique count %u exceeds CPU count %llu", gpu.uniqueVoxels,
                             static_cast<unsigned long long>(result.cpuUniqueVoxels));
                passed = false;
            }
        } else if (static_cast<uint64_t>(gpu.uniqueVoxels) != result.cpuUniqueVoxels) {
            TV_LOG_ERROR("verify: unique voxels GPU %u != CPU %llu", gpu.uniqueVoxels,
                         static_cast<unsigned long long>(result.cpuUniqueVoxels));
            passed = false;
        } else {
            TV_LOG_INFO("verify: unique voxels match (%u)", gpu.uniqueVoxels);
        }
    }

    TV_LOG_INFO("verify: %s", passed ? "PASSED" : "FAILED");
    return passed;
}

} // namespace

AppOptions parseOptions(int argc, char** argv) {
    AppOptions opts; // validation defaults to kDefaultValidation (on in debug builds)
    bool framesGiven = false;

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
            framesGiven = true;
        } else if (std::strcmp(arg, "--validation") == 0) {
            opts.validation = true;
        } else if (std::strcmp(arg, "--no-validation") == 0) {
            opts.validation = false;
        } else if (std::strcmp(arg, "--no-vsync") == 0) {
            opts.vsync = false;
        } else if (std::strcmp(arg, "--render-size") == 0) {
            const char* value = takeValue(argc, argv, i);
            const char* x = std::strchr(value, 'x');
            if (!x) usageError(std::string(arg) + " expects WxH, got '" + value + "'");
            const std::string width(value, static_cast<size_t>(x - value));
            const uint32_t renderWidth = parseUnsigned(arg, width.c_str(), 1, kMaxDimension);
            const uint32_t renderHeight = parseUnsigned(arg, x + 1, 1, kMaxDimension);
            if (static_cast<uint64_t>(renderWidth) * renderHeight > kMaxRenderPixels)
                usageError(std::string(arg) + " is limited to " +
                           std::to_string(kMaxRenderPixels) + " pixels in total, got '" + value + "'");
            opts.renderWidth = renderWidth;
            opts.renderHeight = renderHeight;
        } else if (std::strcmp(arg, "--scene") == 0) {
            const char* value = takeValue(argc, argv, i);
            world::SceneKind kind{};
            if (!world::parseSceneKind(value, kind))
                usageError(std::string(arg) + " expects terrain, blobs or spheres, got '" + value + "'");
            opts.scene = static_cast<uint32_t>(kind);
        } else if (std::strcmp(arg, "--scene-size") == 0) {
            const uint32_t size = parseUnsigned(arg, takeValue(argc, argv, i), kMinSceneSize, kMaxSceneSize);
            if (size % kMinSceneSize != 0)
                usageError(std::string(arg) + " must be a multiple of " + std::to_string(kMinSceneSize));
            opts.sceneSize = size;
        } else if (std::strcmp(arg, "--view") == 0) {
            const char* value = takeValue(argc, argv, i);
            DebugView view{};
            if (!parseDebugView(value, view))
                usageError(std::string(arg) + " expects shaded, normal, depth, steps, material, voxel or face, got '" + value + "'");
            opts.view = static_cast<uint32_t>(view);
        } else if (std::strcmp(arg, "--camera") == 0) {
            const char* value = takeValue(argc, argv, i);
            Camera camera;
            if (!parseCamera(value, camera))
                usageError(std::string(arg) + " expects x,y,z,yawDegrees,pitchDegrees, got '" + value + "'");
            opts.hasCamera = true;
            opts.camera[0] = camera.position.x;
            opts.camera[1] = camera.position.y;
            opts.camera[2] = camera.position.z;
            opts.camera[3] = static_cast<float>(camera.yaw * kRadToDeg);
            opts.camera[4] = static_cast<float>(camera.pitch * kRadToDeg);
        } else if (std::strcmp(arg, "--count") == 0) {
            opts.countUnique = true;
        } else if (std::strcmp(arg, "--no-count") == 0) {
            opts.countUnique = false;
        } else if (std::strcmp(arg, "--exposure") == 0) {
            opts.exposure = static_cast<float>(parseExposure(arg, takeValue(argc, argv, i)));
        } else if (std::strcmp(arg, "--verify") == 0) {
            opts.verify = true;
        } else if (std::strcmp(arg, "--verify-stride") == 0) {
            opts.verifyStride = parseUnsigned(arg, takeValue(argc, argv, i), 1, kMaxDimension);
        } else if (std::strcmp(arg, "--screenshot") == 0) {
            opts.screenshot = takeValue(argc, argv, i);
        } else {
            usageError(std::string("unknown option '") + arg + "'");
        }
    }

    const bool needsLastFrame = opts.verify || !opts.screenshot.empty();
    if (needsLastFrame && framesGiven && opts.frames == 0)
        usageError("--verify and --screenshot need at least one frame; --frames 0 is not allowed with them");
    // A verify or screenshot run needs a last frame to read back, so it defaults to a few frames.
    if (needsLastFrame && !framesGiven) opts.frames = kVerifyFrames;
    // --verify always counts unique voxels so the GPU count can be compared (--no-count does not
    // turn that off).
    if (opts.verify) opts.countUnique = true;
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
// the caller. validationActive receives Context::validationActive(). runFailed is set when
// --verify found a mismatch or could not run, when --screenshot could not be written, or when
// the last frame of a verify/screenshot run was not rendered.
static void runScoped(const AppOptions& options, bool& validationActive, bool& runFailed) {
    // Declaration order matters for destruction: the render-side objects declared last go first,
    // then Swapchain, Context and Window.
    WindowDesc windowDesc;
    windowDesc.width = static_cast<int>(options.width);
    windowDesc.height = static_cast<int>(options.height);
    Window window(windowDesc);
    window.setTitle("TruVoxel M3 - compute traversal");

    ContextDesc contextDesc;
    contextDesc.enableValidation = options.validation;
    Context context(contextDesc, window);
    validationActive = context.validationActive();

    window.waitWhileMinimized();
    if (window.shouldClose()) {
        if (options.verify || !options.screenshot.empty()) runFailed = true; // no frame was rendered
        return;
    }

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

    // The CPU scene. Built once; uploaded to the GPU below. Lives until the end of the function
    // (--verify reads it after the frames).
    const auto sceneKind = static_cast<world::SceneKind>(options.scene);
    voxel::VoxelTree tree(8);
    const world::SceneInfo sceneInfo = world::buildScene(tree, sceneKind, options.sceneSize);
    const voxel::TreeStats treeStats = tree.stats();
    TV_LOG_INFO("scene: %s (%llu voxels, %llu nodes, %.2f MiB CPU, built in %.3f s)",
                sceneInfo.description.c_str(), static_cast<unsigned long long>(treeStats.voxelCount),
                static_cast<unsigned long long>(treeStats.nodeCount),
                static_cast<double>(treeStats.bytes) / kMiB, sceneInfo.buildSeconds);

    // Render-side objects. Declared after Swapchain so they are destroyed before it.
    // Construction order: allocator and heap first (everything below may allocate or hold indices
    // from them), then the deletion queue (pushed to by the pipelines, the graph, the scene and
    // the renderer, and the swapchain recreation), then the objects that hold references to any
    // of those. Teardown is the reverse: renderer, readbacks, scene, uploader, graph, debugText,
    // profiler, pipelines, deletions (already flushed explicitly at shutdown), heap, allocator.
    DeviceAllocator allocator(context);
    BindlessHeap heap(context);
    DeletionQueue deletions;
    PipelineManager pipelines(context, heap);
    GpuProfiler profiler(context, kFramesInFlight);
    DebugText debugText(context, allocator, kFramesInFlight);
    RenderGraph graph(context, allocator, heap, profiler, deletions);
    Uploader uploader(context, allocator);
    GpuVoxelScene gpuScene(context, allocator);
    ImageReadback verifyReadback(context, allocator);
    ImageReadback screenshotReadback(context, allocator);
    VoxelRenderer renderer(context, allocator, heap, pipelines, deletions, kFramesInFlight);

    std::array<GpuMaterial, kMaxMaterials> materials{};
    defaultMaterials(materials);
    gpuScene.upload(tree, materials, uploader, deletions, 0);
    TV_LOG_INFO("GPU scene: %.2f MiB (%llu voxels, %llu live nodes)",
                static_cast<double>(gpuScene.bytes()) / kMiB,
                static_cast<unsigned long long>(gpuScene.voxelCount()),
                static_cast<unsigned long long>(gpuScene.nodeCount()));

    // Wait stage for the swapchain's acquire semaphore. The first use of the swapchain image is
    // the present-pass colour attachment, so the layout transition only has to wait for colour
    // output; the compute passes that precede it may run before the image is acquired.
    constexpr VkPipelineStageFlags2 kAcquireWaitStage = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;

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

    // Interactive state. The camera starts at the scene's view or the --camera override.
    Camera camera = sceneInfo.defaultCamera;
    if (options.hasCamera) {
        camera.position = vec3(options.camera[0], options.camera[1], options.camera[2]);
        camera.yaw = static_cast<float>(options.camera[3] * kDegToRad);
        camera.pitch = static_cast<float>(options.camera[4] * kDegToRad);
    }
    const float flySpeed = static_cast<float>(options.sceneSize) * 0.25f; // voxels per second
    const float exposure = options.exposure;
    uint32_t view = options.view;
    bool counting = options.countUnique;
    bool showOverlay = true;

    const bool verifying = options.verify;
    const bool screenshotting = !options.screenshot.empty();
    bool lastFrameRecorded = false;
    bool lastFrameCounted = false;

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
        int minWidth = 0;
        int minHeight = 0;
        window.framebufferSize(minWidth, minHeight);
        const bool wasMinimized = minWidth <= 0 || minHeight <= 0;
        window.waitWhileMinimized();
        if (window.shouldClose()) break;
        // The time spent minimized is not a frame interval.
        if (wasMinimized) lastFrameTime = std::chrono::steady_clock::now();

        if (window.consumeResized()) needRebuild = true;
        if (needRebuild) {
            // Surface not ready yet: keep the request and try again on a later iteration, waiting
            // for events briefly so this does not spin.
            if (!recreateSwapchain()) {
                window.waitEventsTimeout(0.01);
                continue;
            }
            needRebuild = false;
            lastFrameTime = std::chrono::steady_clock::now(); // a rebuild is not a frame interval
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
        const double intervalMs = std::min(
            kMaxFrameSampleMs, std::chrono::duration<double, std::milli>(now - lastFrameTime).count());
        lastFrameTime = now;
        frameMs = haveFrameSample ? frameMs * 0.9 + intervalMs * 0.1 : intervalMs;
        haveFrameSample = true;
        fps = frameMs > 0.0 ? 1000.0 / frameMs : 0.0;

        // Input for this frame: fly camera, debug view, counting and overlay toggles. Presses
        // since the previous rendered frame are taken here, so none is lost.
        window.beginFrameInput();
        const float dt = static_cast<float>(std::min(intervalMs, 100.0) * 0.001);
        FlyInput fly;
        fly.moveForward = (window.keyDown(Key::W) ? 1.0f : 0.0f) - (window.keyDown(Key::S) ? 1.0f : 0.0f);
        fly.moveRight = (window.keyDown(Key::D) ? 1.0f : 0.0f) - (window.keyDown(Key::A) ? 1.0f : 0.0f);
        fly.moveUp = (window.keyDown(Key::E) ? 1.0f : 0.0f) - (window.keyDown(Key::Q) ? 1.0f : 0.0f);
        fly.fast = window.keyDown(Key::Shift);
        fly.slow = window.keyDown(Key::Ctrl);
        window.mouseDelta(fly.lookDeltaX, fly.lookDeltaY);
        updateFlyCamera(camera, fly, dt, flySpeed);
        for (uint32_t i = 0; i < kDebugViewCount; ++i) {
            if (window.keyPressed(static_cast<Key>(static_cast<uint32_t>(Key::Num1) + i))) view = i;
        }
        if (window.keyPressed(Key::Tab)) counting = !counting;
        if (window.keyPressed(Key::F1)) showOverlay = !showOverlay;

        // Only reset the fence once we know work will be submitted for it.
        TV_VK_CHECK(vkResetFences(device, 1, &frame.inFlight));
        TV_VK_CHECK(vkResetCommandBuffer(frame.cmd, 0));

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        TV_VK_CHECK(vkBeginCommandBuffer(frame.cmd, &beginInfo));

        // The slot's previous frame has completed, so its stats readback can be read now.
        renderer.beginFrame(slot, frameNumber);
        profiler.beginFrame(frame.cmd, slot);
        graph.reset(frameNumber);

        const VkExtent2D extent = swapchain.extent();
        const VkExtent2D renderExtent = (options.renderWidth != 0 && options.renderHeight != 0)
                                            ? VkExtent2D{options.renderWidth, options.renderHeight}
                                            : extent;
        const float elapsed = std::chrono::duration<float>(now - startTime).count();

        // Overlay text is built before graph.execute, since the present pass reads its address.
        if (showOverlay) {
            const MemoryStats memoryStats = allocator.stats();
            const OverlayInfo info{context,
                                   extent,
                                   renderExtent,
                                   frameMs,
                                   fps,
                                   profiler,
                                   memoryStats,
                                   graph.lastBarrierCount(),
                                   pipelines,
                                   sceneInfo.description,
                                   gpuScene.voxelCount(),
                                   gpuScene.nodeCount(),
                                   gpuScene.bytes(),
                                   renderer.lastStats(),
                                   counting,
                                   static_cast<DebugView>(view),
                                   camera};
            buildOverlay(debugText, info);
        } else {
            debugText.clear();
        }
        const VkDeviceAddress textCells = debugText.upload(slot);

        const ImageHandle swap = graph.importImage(
            "swapchain", swapchain.image(imageIndex), swapchain.view(imageIndex), swapchain.format(),
            extent, Access::None, Access::Present, kAcquireWaitStage);

        GraphImageDesc hdrDesc;
        hdrDesc.format = VK_FORMAT_R16G16B16A16_SFLOAT;
        hdrDesc.width = renderExtent.width;
        hdrDesc.height = renderExtent.height;
        const ImageHandle hdr = graph.createImage("hdr", hdrDesc);

        VoxelFrameParams params;
        params.camera = camera;
        params.renderExtent = renderExtent;
        params.view = static_cast<DebugView>(view);
        params.countUnique = counting;
        params.exposure = exposure;
        params.time = elapsed;
        const ImageHandle visibility = renderer.addPasses(graph, gpuScene, hdr, params);

        // Readbacks for --verify and --screenshot happen on the last frame, before present.
        const bool lastFrame = options.frames != 0 && frameNumber + 1 == options.frames;
        if (lastFrame) {
            lastFrameRecorded = true;
            lastFrameCounted = counting;
            if (verifying)
                verifyReadback.addPass(graph, "verify_readback", visibility, renderExtent,
                                       static_cast<uint32_t>(sizeof(VisibilityTexel)));
            if (screenshotting)
                screenshotReadback.addPass(graph, "screenshot_readback", hdr, renderExtent, 8);
        }

        graph.addPass(
            "present",
            [&](PassBuilder& pass) {
                pass.use(hdr, Access::FragmentSampled);
                pass.use(swap, Access::ColorAttachment);
            },
            [&heap, &pipelines, present, hdr, swap, extent, textCells, showOverlay, exposure](PassContext& ctx) {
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

                // The HDR image is sampled at the swapchain size (bilinear when they differ).
                PresentPush push{};
                push.hdrTexture = ctx.sampledIndex(hdr);
                push.samplerIndex = BindlessHeap::LinearClamp;
                push.textCells = textCells;
                push.exposure = exposure;
                push.showText = showOverlay ? 1u : 0u;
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

    // The last frame is complete once the device is idle; then the readbacks can be read.
    context.waitIdle();
    if (verifying || screenshotting) {
        if (!lastFrameRecorded) {
            TV_LOG_ERROR("verify/screenshot: the last frame was not rendered");
            runFailed = true;
        } else {
            if (verifying && !verifyLastFrame(tree, renderer, verifyReadback, options, lastFrameCounted))
                runFailed = true;
            if (screenshotting) {
                const VkExtent2D shotExtent = screenshotReadback.extent();
                if (writeHdrScreenshotPpm(options.screenshot.c_str(), screenshotReadback.data(),
                                          shotExtent.width, shotExtent.height, exposure)) {
                    TV_LOG_INFO("screenshot: %s (%ux%u)", options.screenshot.c_str(), shotExtent.width,
                                shotExtent.height);
                } else {
                    runFailed = true;
                }
            }
        }
    }

    // Release everything this function created. Pending deletions reference the heap and the
    // allocator, so they run now, while both still exist. The remaining objects are destroyed
    // by their destructors in reverse declaration order when this function returns.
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
    bool runFailed = false;
    runScoped(options, validationActive, runFailed);

    // Read the counters only now: teardown messages (leaked objects reported by vkDestroyDevice /
    // vkDestroyInstance) are emitted while the render objects, Swapchain, Context and Window are
    // destroyed above.
    if (!options.validation) return runFailed ? 1 : 0;
    if (!validationActive) {
        TV_LOG_ERROR("validation requested but not active");
        return 1;
    }
    const uint32_t errors = Context::validationErrorCount();
    const uint32_t warnings = Context::validationWarningCount();
    TV_LOG_INFO("validation: %u errors, %u warnings", errors, warnings);
    return (errors > 0 || runFailed) ? 1 : 0;
}

} // namespace tv
