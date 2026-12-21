cmake_minimum_required(VERSION 3.24)

project(truvoxel LANGUAGES C CXX)

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

get_property(TV_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT TV_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

option(TV_WARNINGS_AS_ERRORS "Treat compiler warnings as errors in TruVoxel targets" OFF)
option(TV_SHADER_HOT_RELOAD "Recompile and reload shaders at runtime when their sources change (never in Release)" ON)

include(${CMAKE_CURRENT_LIST_DIR}/cmake/Dependencies.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/Shaders.cmake)

# ---------------------------------------------------------------------------
# Warning interface (applied PRIVATE to our targets only; never to third-party code)
# ---------------------------------------------------------------------------
add_library(tv_warnings INTERFACE)
target_compile_options(tv_warnings INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /permissive- /utf-8 /external:anglebrackets /external:W0>
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion>
)
if(TV_WARNINGS_AS_ERRORS)
    target_compile_options(tv_warnings INTERFACE
        $<$<CXX_COMPILER_ID:MSVC>:/WX>
        $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Werror>
    )
endif()

# ---------------------------------------------------------------------------
# Required compile flags (correctness, not warnings). src/core/log.hpp's TV_ASSERT
# uses C++20 __VA_OPT__, which MSVC's traditional preprocessor does not support, so
# /Zc:preprocessor is mandatory. Linked PRIVATE into every TruVoxel target.
# ---------------------------------------------------------------------------
add_library(tv_compile_options INTERFACE)
target_compile_options(tv_compile_options INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:/Zc:preprocessor>
)
# The standard C functions we use (std::getenv, vsnprintf) are not unsafe as used;
# silence MSVC's C4996 "use _s variants" deprecations rather than writing MSVC-only code.
target_compile_definitions(tv_compile_options INTERFACE
    $<$<CXX_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>
)

function(tv_configure_target target)
    target_link_libraries(${target} PRIVATE tv_warnings tv_compile_options)
    if(MSVC)
        target_compile_definitions(${target} PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Libraries
# ---------------------------------------------------------------------------
add_library(tv_core STATIC
    src/core/log.cpp
    src/core/paths.cpp
    src/core/tlsf.cpp
)
target_include_directories(tv_core PUBLIC ${PROJECT_SOURCE_DIR}/src)
tv_configure_target(tv_core)

# CPU voxel data structure (sparse 64-tree) and procedural content. No GPU dependency.
add_library(tv_voxel STATIC
    src/voxel/format.cpp
    src/voxel/run_allocator.cpp
    src/voxel/tree.cpp
    src/voxel/raycast.cpp
    src/voxel/lod.cpp
    src/voxel/tree_view.cpp
    src/voxel/world.cpp
    src/voxel/object.cpp
    src/voxel/water_surface.cpp
    src/voxel/hw_boxes.cpp
    src/voxel/truncate.cpp
    src/voxel/stream.cpp
    src/world/noise.cpp
    src/world/generators.cpp
)
target_link_libraries(tv_voxel PUBLIC tv_core)
# Procedural content must be bit-identical on every compiler: no FMA contraction.
target_compile_options(tv_voxel PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>
    $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
)
tv_configure_target(tv_voxel)

# Rigid bodies and destruction (M9): voxel bodies, contacts, solver, island detachment.
add_library(tv_physics STATIC
    src/physics/body.cpp
    src/physics/collide.cpp
    src/physics/scene.cpp
    src/physics/islands.cpp
)
target_link_libraries(tv_physics PUBLIC tv_voxel)
tv_configure_target(tv_physics)

# Water (M10): shallow-water simulation and buoyancy.
add_library(tv_water STATIC
    src/water/water_sim.cpp
    src/water/buoyancy.cpp
)
target_link_libraries(tv_water PUBLIC tv_voxel tv_physics)
tv_configure_target(tv_water)

# CPU side of rendering: camera, shared GPU struct packing, traversal verification, scenes.
add_library(tv_scene STATIC
    src/render/gpu_types.cpp
    src/render/camera.cpp
    src/render/traversal_check.cpp
    src/render/pt_common.cpp
    src/render/light_list.cpp
    src/render/path_reference.cpp
    src/render/pt_compare.cpp
    src/render/reprojection.cpp
    src/render/denoise.cpp
    src/render/light_cache.cpp
    src/render/stability.cpp
    src/world/scenes.cpp
)
find_package(Threads REQUIRED)
target_link_libraries(tv_scene PUBLIC tv_voxel Threads::Threads)
# cameraRay must match shaders/common/camera.glsl (which uses `precise`): no FMA contraction.
target_compile_options(tv_scene PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>
    $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
)
tv_configure_target(tv_scene)

# M13 content import: JSON, PNG, glTF, .vox, mesh voxelizer, material table. No GPU dependency.
add_library(tv_content STATIC
    src/content/json.cpp
    src/content/png.cpp
    src/content/gltf.cpp
    src/content/materials.cpp
    src/content/voxelize.cpp
    src/content/vox.cpp
    src/content/model.cpp
)
target_link_libraries(tv_content PUBLIC tv_voxel tv_scene)
# Voxelizing a window must give exactly the voxels of the whole model: no FMA contraction.
target_compile_options(tv_content PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>
    $<$<CXX_COMPILER_ID:MSVC>:/fp:precise>
)
tv_configure_target(tv_content)

add_library(tv_gpu STATIC
    src/gpu/vk.cpp
    src/gpu/context.cpp
    src/gpu/swapchain.cpp
    src/gpu/shader.cpp
    src/gpu/memory.cpp
    src/gpu/resources.cpp
    src/gpu/bindless.cpp
    src/gpu/pipelines.cpp
    src/gpu/profiler.cpp
    src/render/graph.cpp
    src/render/debug_text.cpp
    src/gpu/upload.cpp
    src/gpu/accel.cpp
    src/render/hw_scene.cpp
    src/render/voxel_scene.cpp
    src/render/readback.cpp
    src/render/voxel_renderer.cpp
    src/render/object_pool.cpp
    # Window lives in platform/ but belongs here: Context depends on it and
    # Window depends on Vulkan types.
    src/platform/window.cpp
)
target_link_libraries(tv_gpu PUBLIC tv_core tv_scene tv_physics tv_water tv_content volk glfw)
target_compile_definitions(tv_gpu PRIVATE
    GLFW_INCLUDE_NONE
    # Hot reload bakes absolute source/compiler paths into the binary: keep it out of Release.
    TV_SHADER_HOT_RELOAD=$<AND:$<BOOL:${TV_SHADER_HOT_RELOAD}>,$<NOT:$<CONFIG:Release>>>
    TV_SHADER_SOURCE_DIR="${PROJECT_SOURCE_DIR}/shaders"
    TV_GLSLANG_EXECUTABLE="${GLSLANG_VALIDATOR}"
)
tv_configure_target(tv_gpu)

# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
add_executable(truvoxel
    src/main.cpp
    src/app/app.cpp
    src/app/benchmark.cpp
    src/app/materials_scene.cpp
)
target_link_libraries(truvoxel PRIVATE tv_gpu)
tv_configure_target(truvoxel)
# M14a benchmark results record the build: `git describe` at configure time ("unknown" without git or a
# repository), the configuration, and where the benchmark's model files are.
set(TV_GIT_DESCRIBE "unknown")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(COMMAND ${GIT_EXECUTABLE} describe --always --dirty --tags
                    WORKING_DIRECTORY ${PROJECT_SOURCE_DIR}
                    OUTPUT_VARIABLE _tv_git_describe OUTPUT_STRIP_TRAILING_WHITESPACE
                    ERROR_QUIET RESULT_VARIABLE _tv_git_result)
    if(_tv_git_result EQUAL 0 AND NOT _tv_git_describe STREQUAL "")
        set(TV_GIT_DESCRIBE "${_tv_git_describe}")
    endif()
endif()
target_compile_definitions(truvoxel PRIVATE
    TV_GIT_DESCRIBE="${TV_GIT_DESCRIBE}"
    TV_BUILD_TYPE="$<CONFIG>"
    TV_BENCH_CONTENT_DIR="${PROJECT_SOURCE_DIR}/tests/data/content"
)

tv_add_shaders(TARGET truvoxel
    SOURCES
        shaders/fullscreen.vert
        shaders/present.frag
        shaders/primary.comp
        shaders/beam.comp
        shaders/beam_compare.comp
        shaders/shade.comp
        shaders/pathtrace.comp
        shaders/restir.comp
        shaders/denoise_prep.comp
        shaders/atrous.comp
        shaders/remodulate.comp
        shaders/taa.comp
        shaders/cache_begin.comp
        shaders/cache_args.comp
        shaders/cache_refresh.comp
        shaders/cache_commit.comp
        shaders/cache_rebuild.comp
        shaders/cache_rebuild_finish.comp
    # M11: also compiled as "<stem>_hw.comp.spv" with -DTV_HW_RT=1 (gpu/pipelines.hpp).
    HW_SOURCES
        shaders/primary.comp
        shaders/shade.comp
        shaders/pathtrace.comp
        shaders/restir.comp
        shaders/cache_refresh.comp
    # M13b: also compiled without the specular / glass code ("<stem>_nospec.comp.spv", gpu/pipelines.hpp
    # ComputePipelineDesc::specVariants), used while the material table has no non-diffuse material.
    NOSPEC_SOURCES
        shaders/shade.comp
        shaders/pathtrace.comp
        shaders/restir.comp
        shaders/denoise_prep.comp
        shaders/atrous.comp
        shaders/remodulate.comp
        shaders/taa.comp
        shaders/cache_refresh.comp
    NOSPEC_HW_SOURCES
        shaders/shade.comp
        shaders/pathtrace.comp
        shaders/restir.comp
        shaders/cache_refresh.comp
)

# ---------------------------------------------------------------------------
# Testing
# ---------------------------------------------------------------------------
include(CTest)
if(BUILD_TESTING)
    # CPU unit tests (no GPU needed).
    add_executable(tv_tests
        tests/test_main.cpp
        tests/tlsf_test.cpp
        tests/run_allocator_test.cpp
        tests/format_test.cpp
        tests/tree_test.cpp
        tests/raycast_test.cpp
        tests/noise_test.cpp
        tests/camera_test.cpp
        tests/pt_common_test.cpp
        tests/path_reference_test.cpp
        tests/specular_test.cpp
        tests/light_list_test.cpp
        tests/reprojection_test.cpp
        tests/denoise_test.cpp
        tests/light_cache_test.cpp
        tests/lod_test.cpp
        tests/world_test.cpp
        tests/object_test.cpp
        tests/object_render_test.cpp
        tests/object_scale_test.cpp
        tests/stability_test.cpp
        tests/physics_body_test.cpp
        tests/physics_collide_test.cpp
        tests/physics_scene_test.cpp
        tests/physics_islands_test.cpp
        tests/water_surface_test.cpp
        tests/hw_boxes_test.cpp
        tests/hw_ranges_test.cpp
        tests/truncate_test.cpp
        tests/stream_test.cpp
        tests/stream_budget_test.cpp
        tests/world_stream_test.cpp
        tests/world_compact_test.cpp
        tests/coarse_gen_test.cpp
        tests/terrain_coarse_test.cpp
        tests/water_sim_test.cpp
        tests/buoyancy_test.cpp
        tests/water_optics_test.cpp
        tests/json_test.cpp
        tests/png_test.cpp
        tests/gltf_test.cpp
        tests/materials_test.cpp
        tests/voxelize_test.cpp
        tests/vox_test.cpp
        tests/model_test.cpp
    )
    target_link_libraries(tv_tests PRIVATE tv_core tv_voxel tv_scene tv_physics tv_water tv_content)
    # M13 test assets (Procibattle exports, see tests/data/content/README.md).
    target_compile_definitions(tv_tests PRIVATE TV_TEST_DATA_DIR="${PROJECT_SOURCE_DIR}/tests/data")
    target_include_directories(tv_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    tv_configure_target(tv_tests)
    # Six shards (tests by registration index mod 6) so each process stays well inside the
    # CI timeout in MSVC Debug (the whole suite alone took ~170 s there by M11, ~335 s by M13d).
    foreach(shard RANGE 5)
        add_test(NAME unit_${shard} COMMAND tv_tests --shard ${shard}/6)
        set_tests_properties(unit_${shard} PROPERTIES LABELS cpu TIMEOUT 180)
    endforeach()

    # Tree build / ray throughput (not a test; run by hand, Release only).
    add_executable(voxel_bench tools/voxel_bench.cpp)
    target_link_libraries(voxel_bench PRIVATE tv_voxel)
    tv_configure_target(voxel_bench)

    add_test(NAME smoke COMMAND truvoxel --frames 60 --render-size 640x360 --scene-size 256 --validation)
    set_tests_properties(smoke PROPERTIES
        LABELS gpu
        TIMEOUT 120
    )

    # GPU traversal vs CPU ray cast (every pixel) plus exact unique-voxel / hit-pixel counts.
    # terrain: the default (frame-filling) view, at tree coordinates near 32768 (float precision);
    # spheres: overhangs and silhouettes; camera_inside: origin below the stored surface
    # shell (surface-only storage) inside the content box, rays hitting it from beneath; outside_tree: origin outside the 65536^3 tree
    # (clipping on entry).
    set(_verify_common --frames 3 --render-size 480x270 --verify --validation)
    add_test(NAME gpu_verify_terrain COMMAND truvoxel ${_verify_common} --scene terrain --scene-size 1024)
    add_test(NAME gpu_verify_spheres COMMAND truvoxel ${_verify_common} --scene spheres --scene-size 512)
    add_test(NAME gpu_verify_camera_inside COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 256 --camera 32768,30010,32768,30,-10)
    add_test(NAME gpu_verify_outside_tree COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 256 --camera 32768,70000,-4000,0,-40)
    # M7 (LOD): the verify of terrain runs with LOD on (default bias 1); _nolod is the plain
    # traversal, _lod a bias of 2 pixels so that LOD cells (not only voxels) are hit and checked.
    add_test(NAME gpu_verify_terrain_nolod COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 1024 --lod off)
    add_test(NAME gpu_verify_terrain_lod COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 1024 --lod on --lod-bias 2)
    set_tests_properties(gpu_verify_terrain gpu_verify_spheres gpu_verify_camera_inside
                         gpu_verify_outside_tree gpu_verify_terrain_nolod gpu_verify_terrain_lod
                         PROPERTIES LABELS gpu TIMEOUT 120)

    # GPU path tracer vs the CPU reference (statistical, per 8x8 tile) after N samples per
    # pixel; every run first renders 3 frames with another sun, so the accumulation reset is
    # exercised. furnace: also the analytic value sum 0.5^d (2 and 4 bounces); box: emissive
    # NEE + MIS, colour bleeding; terrain: sun and sky, stored normals, coordinates near 32768;
    # lights: emitters of ~20x different power (alias table, light pdf), cubes seen from 2-3
    # faces, tilted stored normals next to lamps, a wide sun (penumbra), 3 bounces.
    set(_pt_common --render-size 96x54 --validation)
    add_test(NAME gpu_pt_furnace COMMAND truvoxel ${_pt_common} --scene furnace --scene-size 64
             --pt-reference 32)
    add_test(NAME gpu_pt_furnace_b4 COMMAND truvoxel ${_pt_common} --scene furnace --scene-size 64
             --pt-reference 32 --bounces 4)
    add_test(NAME gpu_pt_lights COMMAND truvoxel ${_pt_common} --scene lights --scene-size 128
             --pt-reference 128 --bounces 3 --sun-size 3)
    add_test(NAME gpu_pt_box COMMAND truvoxel ${_pt_common} --scene box --scene-size 128
             --pt-reference 128)
    add_test(NAME gpu_pt_terrain COMMAND truvoxel ${_pt_common} --scene terrain --scene-size 256
             --pt-reference 64)
    # M13c: the CPU reference applies the world's detail floor (--detail 3: LodView::minCell 8) as the GPU does.
    add_test(NAME gpu_pt_reference_detail COMMAND truvoxel ${_pt_common} --scene terrain --scene-size 256
             --pt-reference 32 --detail 3)
    set_tests_properties(gpu_pt_reference_detail PROPERTIES LABELS gpu TIMEOUT 300)

    # M5: history kept on surfaces still in view after a small camera move and reset where
    # surfaces are newly revealed (terrain: relief; box: blocks occluding the walls); the
    # denoiser lowers the error of a 4-spp image against a converged CPU reference without
    # biasing it.
    add_test(NAME gpu_temporal_terrain COMMAND truvoxel ${_pt_common} --scene terrain
             --scene-size 256 --temporal-check)
    add_test(NAME gpu_temporal_box COMMAND truvoxel ${_pt_common} --scene box --scene-size 128
             --temporal-check)
    add_test(NAME gpu_denoise_box COMMAND truvoxel ${_pt_common} --scene box --scene-size 128
             --denoise-check 4)
    # Terrain has sub-pixel shading structure the edge-stopping filter must keep, so its test
    # only asks for "helps, does no harm" (ratio 0.9); lights: wide sun, emitters, 3 bounces.
    # The fresh history (--denoise-check 1: n = 3) must not be made worse than the raw estimate.
    add_test(NAME gpu_denoise_terrain COMMAND truvoxel ${_pt_common} --scene terrain
             --scene-size 256 --denoise-check 4 --denoise-check-ratio 0.9)
    add_test(NAME gpu_denoise_terrain_fresh COMMAND truvoxel ${_pt_common} --scene terrain
             --scene-size 256 --denoise-check 1 --denoise-check-ratio 1.0)
    add_test(NAME gpu_denoise_lights COMMAND truvoxel ${_pt_common} --scene lights
             --scene-size 128 --denoise-check 4 --bounces 3 --sun-size 3)
    # TAA: the sun (radiance above the half-float range) stays clamped, never zeroed or
    # non-finite, in the hdr image and the TAA history while the camera turns towards it.
    # The sun disk (0.115 degrees) must cover whole pixels for the check to see it: 640x360.
    add_test(NAME gpu_taa_check COMMAND truvoxel --render-size 640x360 --validation --scene terrain --scene-size 256
             --taa-check)
    # M6: the light cache converges to the reference of the same scene. furnace: the analytic
    # value 2 (every pixel shows the cache); box: the CPU reference at 16 bounces, per-channel
    # bias and 8x8 tile error; revisit: the same view after turning away and back; shadow: a
    # stone slab moves, shadows must follow within 10 %; noise: the cached image after 16 frames
    # is at least 30 % less noisy than the plain path tracer at the same frame count.
    add_test(NAME gpu_cache_furnace COMMAND truvoxel ${_pt_common} --scene furnace --scene-size 64
             --cache-reference 256)
    add_test(NAME gpu_cache_box COMMAND truvoxel ${_pt_common} --scene box --scene-size 64
             --cache-reference 256)
    add_test(NAME gpu_cache_revisit COMMAND truvoxel ${_pt_common} --scene box --scene-size 128
             --cache-revisit-check)
    add_test(NAME gpu_cache_shadow COMMAND truvoxel ${_pt_common} --scene occluder --scene-size 128
             --cache-shadow-check)
    # The shadow check with every face gathered per pixel (--cache-footprint 0).
    add_test(NAME gpu_cache_shadow_gather COMMAND truvoxel ${_pt_common} --scene occluder
             --scene-size 128 --cache-shadow-check --cache-footprint 0)
    add_test(NAME gpu_cache_noise COMMAND truvoxel ${_pt_common} --scene box --scene-size 64
             --cache-noise-check 32)
    # Close-up: faces about 2.5 pixels wide, gathered per pixel; 4x4 tiles against a 256 spp
    # reference (lavapipe: 0.045 gathered, 0.058 with every face shown flat; limit 0.05).
    add_test(NAME gpu_cache_closeup COMMAND truvoxel --render-size 160x90 --validation
             --scene box --scene-size 64 --cache-reference 128 --cache-reference-tile 4
             --pt-reference-spp 256)
    # M7 (LOD): still-camera flicker and the image of the terrain at 240x135 with LOD on, held
    # to the limits in app.cpp (the stability check renders 64 frames, the LOD check 2 x 32).
    add_test(NAME gpu_stability_terrain COMMAND truvoxel --render-size 240x135 --validation
             --scene terrain --scene-size 256 --stability-check --cache off)
    add_test(NAME gpu_stability_terrain_cache COMMAND truvoxel --render-size 240x135 --validation
             --scene terrain --scene-size 256 --stability-check)
    add_test(NAME gpu_lod_check_terrain COMMAND truvoxel --render-size 240x135 --validation
             --scene terrain --scene-size 1024 --lod-check 32)
    set_tests_properties(gpu_cache_furnace gpu_cache_box gpu_cache_revisit gpu_cache_shadow
                         gpu_cache_noise gpu_cache_closeup gpu_cache_shadow_gather PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_stability_terrain gpu_stability_terrain_cache gpu_lod_check_terrain
                         PROPERTIES LABELS gpu TIMEOUT 300)
    add_test(NAME gpu_edit_check_terrain COMMAND truvoxel --render-size 240x135 --validation
             --scene terrain --scene-size 512 --edit-check)
    set_tests_properties(gpu_edit_check_terrain PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_temporal_terrain gpu_temporal_box gpu_denoise_box
                         gpu_denoise_terrain gpu_denoise_terrain_fresh gpu_denoise_lights
                         gpu_taa_check PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_pt_furnace gpu_pt_furnace_b4 gpu_pt_box gpu_pt_terrain gpu_pt_lights
                         PROPERTIES LABELS gpu TIMEOUT 300)

    # M8 moving voxel objects: 16 path-traced frames with objects moving (traversal check with the
    # objects, hits on objects, finite HDR); the --verify check with still objects; the path tracer
    # against the CPU reference with still objects (box 256: the 48-voxel demo objects would
    # enclose the camera in a smaller room; here they cover about 2/3 of the view).
    add_test(NAME gpu_object_check COMMAND truvoxel --render-size 240x135 --validation
             --scene terrain --scene-size 256 --objects 8 --object-check 16)
    add_test(NAME gpu_verify_objects COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 1024 --objects 24 --objects-still)
    add_test(NAME gpu_pt_objects COMMAND truvoxel ${_pt_common} --scene box --scene-size 256
             --objects 3 --objects-still --pt-reference 32)
    set_tests_properties(gpu_object_check gpu_verify_objects gpu_pt_objects
                         PROPERTIES LABELS gpu TIMEOUT 300)

    # M9 rigid bodies: a pillar on the terrain cut in two (the top detaches and falls), crates
    # beside it, side by side; 240 scripted physics frames (the bakes settle by about frame 150), then
    # the sleep, bake, voxel count, validate and traversal checks.
    add_test(NAME gpu_physics_check COMMAND truvoxel --render-size 96x54 --validation
             --scene terrain --scene-size 256 --physics --physics-check 240)
    set_tests_properties(gpu_physics_check PROPERTIES LABELS gpu TIMEOUT 300)

    # M10 water: a flood over the terrain with three crates and a rock dropped over the deepest
    # water and a hull moving across it: volume drift, wake, floating crates, resting rock, no
    # killed body, traversal with the water (--water-check implies --water and --physics); the
    # traversal check of the same scene with the water stepping; and the path tracer against the CPU
    # reference with the frozen water seen from a camera over the basin.
    add_test(NAME gpu_water_check COMMAND truvoxel --render-size 96x54 --validation
             --scene terrain --scene-size 256 --water-check 240)
    add_test(NAME gpu_verify_water COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 256 --water)
    add_test(NAME gpu_pt_water COMMAND truvoxel ${_pt_common} --scene terrain --scene-size 256
             --water --water-still --pt-reference 64 --camera 32740,30125,32600,0,-30)
    set_tests_properties(gpu_water_check gpu_verify_water gpu_pt_water PROPERTIES LABELS gpu TIMEOUT 300)

    # M11 hardware ray tracing (--backend hw, render/hw_scene.hpp): the traversal check on the
    # hardware backend (terrain; LOD cells at bias 2 pixels on the larger scene; still
    # demo objects), the compute-vs-hardware visibility comparison (--backend-check 8), the path
    # tracer reference (as gpu_pt_terrain) and the edit check (chunk BLASes rebuilt on edits). Each
    # test exits 77 (skipped) when the device has no hardware ray tracing.
    add_test(NAME gpu_verify_hw COMMAND truvoxel --backend hw --verify --scene terrain
             --scene-size 256 --render-size 96x54 --validation --frames 3)
    add_test(NAME gpu_verify_hw_lod COMMAND truvoxel --backend hw --verify --scene terrain
             --scene-size 1024 --lod on --lod-bias 2 --render-size 96x54 --validation --frames 3
             --hw-expect coarse)
    add_test(NAME gpu_verify_hw_objects COMMAND truvoxel --backend hw --verify --scene terrain
             --scene-size 256 --objects 8 --objects-still --render-size 96x54 --validation --frames 3
             --hw-expect objects)
    add_test(NAME gpu_backend_check COMMAND truvoxel --backend-check 8 --scene terrain
             --scene-size 256 --render-size 240x135 --validation)
    add_test(NAME gpu_backend_check_lod_objects COMMAND truvoxel --backend-check 8 --scene terrain
             --scene-size 1024 --lod on --lod-bias 2 --objects 8 --objects-still
             --render-size 240x135 --validation)
    add_test(NAME gpu_pt_hw COMMAND truvoxel --backend hw --render-size 96x54 --validation
             --scene terrain --scene-size 256 --pt-reference 64)
    add_test(NAME gpu_edit_check_hw COMMAND truvoxel --backend hw --render-size 240x135 --validation
             --scene terrain --scene-size 512 --edit-check)
    # M14d hardware scene memory: moving objects keep the instance list stable (TLAS refit, the
    # periodic rebuild after 64 updates of a slot), the streamed chunks rebuild BLASes that are then
    # compacted, prims ranges are written on the GPU; the verified frame must still be exact. The
    # run fails (exit code) unless updates, the periodic rebuild and compactions happened
    # (--hw-expect); the log line "hw accel:" has the totals.
    add_test(NAME gpu_hw_accel COMMAND truvoxel --backend hw --verify --scene terrain --scene-size 1024
             --stream --objects 8 --render-size 96x54 --validation --frames 200
             --hw-compact-min 0 --hw-expect objects,updates,compaction)
    set_tests_properties(gpu_hw_accel PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77
                         FAIL_REGULAR_EXPRESSION "validation: [1-9][0-9]* error")
    set_tests_properties(gpu_verify_hw gpu_verify_hw_objects
                         PROPERTIES LABELS gpu TIMEOUT 120 SKIP_RETURN_CODE 77)
    set_tests_properties(gpu_verify_hw_lod gpu_backend_check gpu_backend_check_lod_objects
                         gpu_pt_hw gpu_edit_check_hw
                         PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # M13b specular materials (--scene materials, app/materials_scene.hpp): the path tracer against the CPU
    # reference on the eight-object row (sun at 150,45: reflections of the sun disk, glass shadows through the
    # lit ground), on a second view through the glass and the pane at the ground lit under a lower sun, and the
    # white furnace variant (--furnace: uniform sky 1, no ground or lamp, 8 bounces): smooth metal, glass and
    # the pane must return the sky radiance (within 3 %), the compensated rough metals at least 0.88 / 0.80 and
    # the CPU reference's, the dielectrics the CPU reference's (the tile test covers the whole image). hw variants skip (77) without hardware ray tracing. The smoke tests run the
    # full pipeline (path view, denoiser, TAA, light cache on) for 64 frames and fail on a non-finite image.
    add_test(NAME gpu_pt_materials COMMAND truvoxel ${_pt_common} --scene materials --scene-size 512
             --pt-reference 128)
    add_test(NAME gpu_pt_materials_glass COMMAND truvoxel ${_pt_common} --scene materials --scene-size 512
             --pt-reference 128 --sun 150,30 --camera 32640,30055,32614,0,-10)
    add_test(NAME gpu_pt_materials_furnace COMMAND truvoxel ${_pt_common} --scene materials --furnace
             --scene-size 512 --pt-reference 256)
    add_test(NAME gpu_pt_materials_hw COMMAND truvoxel --backend hw ${_pt_common} --scene materials
             --scene-size 512 --pt-reference 128)
    add_test(NAME gpu_pt_materials_glass_hw COMMAND truvoxel --backend hw ${_pt_common} --scene materials
             --scene-size 512 --pt-reference 128 --sun 150,30 --camera 32640,30055,32614,0,-10)
    add_test(NAME gpu_pt_materials_furnace_hw COMMAND truvoxel --backend hw ${_pt_common} --scene materials
             --furnace --scene-size 512 --pt-reference 256)
    add_test(NAME gpu_smoke_materials COMMAND truvoxel --render-size 240x135 --validation --scene materials
             --scene-size 512 --stability-check)
    add_test(NAME gpu_smoke_materials_hw COMMAND truvoxel --backend hw --render-size 240x135 --validation
             --scene materials --scene-size 512 --stability-check)
    set_tests_properties(gpu_pt_materials gpu_pt_materials_glass gpu_pt_materials_furnace gpu_smoke_materials
                         PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_pt_materials_hw gpu_pt_materials_glass_hw gpu_pt_materials_furnace_hw
                         gpu_smoke_materials_hw PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # M12 streaming (--stream, --stream-check; docs/PLAN.md §6 "As built (M12)"): the streamed terrain
    # settled from empty against the policy (tiers, World::validate), the traversal check of that frame,
    # the streamed image against the resident world (CPU primary rays at the streaming bias, LOD on),
    # a fly across the terrain with non-waiting commits, a settle at its end and the checks again. The
    # hw variant runs the same on the hardware backend (exit 77 without hardware ray tracing). The bias
    # test streams at --stream-bias 4 (the check forces --lod-bias to the streaming bias).
    add_test(NAME gpu_stream_check COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --stream-check --render-size 96x54 --validation)
    add_test(NAME gpu_stream_check_hw COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --stream-check --backend hw --render-size 96x54 --validation)
    add_test(NAME gpu_stream_bias COMMAND truvoxel --scene terrain --scene-size 2048 --stream
             --stream-bias 4 --stream-check --render-size 96x54 --validation)
    add_test(NAME gpu_stream_bias_hw COMMAND truvoxel --scene terrain --scene-size 2048 --stream
             --stream-bias 4 --stream-check --backend hw --render-size 96x54 --validation)
    # Near ground (--camera): the start camera sits just above the terrain, so the view holds Full and
    # L2 chunks (the fly then moves along +x). The check requires every tier with hits to have >= 50.
    add_test(NAME gpu_stream_near COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --stream-check --camera 32768,30250,32768,0,-10 --render-size 96x54 --validation)
    add_test(NAME gpu_stream_near_hw COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --stream-check --camera 32768,30250,32768,0,-10 --backend hw --render-size 96x54 --validation)
    set_tests_properties(gpu_stream_check gpu_stream_bias gpu_stream_near PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_stream_check_hw gpu_stream_bias_hw gpu_stream_near_hw
                         PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # M13 content: --scene models (the models in a row, streamed) and --model-objects (one moving voxel
    # object per part of a glTF). Test assets: tests/data/content (README.md). Low densities keep each run
    # well under the timeout in a Debug build on lavapipe.
    set(_content ${PROJECT_SOURCE_DIR}/tests/data/content)
    # The models stream check: the streamed world against the resident one (--stream-check, the same
    # checks as gpu_stream_check); the hw variant on the hardware backend (77 without hardware RT).
    add_test(NAME gpu_models_stream_check COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model ${_content}/tree_oak.glb --model ${_content}/street_light.glb
             --model-vpm 32 --model-palette-vpm 8 --scene-size 2048 --stream-check
             --render-size 96x54 --validation)
    add_test(NAME gpu_models_stream_check_hw COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model ${_content}/tree_oak.glb --model ${_content}/street_light.glb
             --model-vpm 32 --model-palette-vpm 8 --scene-size 2048 --stream-check
             --backend hw --render-size 96x54 --validation)
    # All five models, streamed and settled at startup, then the traversal check of the settled frame.
    # (The backend check also settles at startup: the tiers must not change between its two phases.)
    add_test(NAME gpu_models_verify COMMAND truvoxel --frames 3 --render-size 240x135 --verify --validation
             --scene models --model ${_content}/car_sedan.glb --model ${_content}/excavator.glb
             --model ${_content}/tree_oak.glb --model ${_content}/building_shop.glb
             --model ${_content}/street_light.glb --model-vpm 32 --model-palette-vpm 8
             --scene-size 2048 --stream-wait)
    # One model in the scene and one moving excavator (the clip work) in front of the row: the
    # object-check with model parts as object slots (the app requires >= 1 % object pixels and a moving part).
    # PASS_REGULAR_EXPRESSION: the object-check line says PASSED only when every object-check condition held.
    add_test(NAME gpu_model_objects COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model-vpm 50 --model-palette-vpm 8
             --model-objects ${_content}/excavator.glb --model-anim work --object-check 8
             --stream-wait --render-size 240x135 --validation)
    set_tests_properties(gpu_model_objects PROPERTIES PASS_REGULAR_EXPRESSION "object-check:.*PASSED")
    # The verify run's app-side models check (some world hit on an imported material) logs PASSED last,
    # after the traversal check and validate(), so it is the pass marker.
    set_tests_properties(gpu_models_verify PROPERTIES PASS_REGULAR_EXPRESSION "models-check: PASSED")
    add_test(NAME gpu_models_backend_check COMMAND truvoxel --backend-check 8 --scene models
             --model ${_content}/car_sedan.glb --model ${_content}/excavator.glb --model ${_content}/tree_oak.glb
             --model ${_content}/building_shop.glb --model ${_content}/street_light.glb
             --model-vpm 32 --model-palette-vpm 8 --scene-size 2048 --stream-wait
             --render-size 240x135 --validation)
    # "backend-check: PASSED" is the last line of the check (it needs the models check too, which runs first).
    set_tests_properties(gpu_models_backend_check PROPERTIES PASS_REGULAR_EXPRESSION "backend-check: PASSED")
    set_tests_properties(gpu_models_stream_check gpu_models_verify gpu_model_objects
                         PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_models_stream_check_hw gpu_models_backend_check
                         PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # M13c density settings (docs/PLAN.md §6.5). --detail 3: a world detail floor of 8 voxels (nothing finer than
    # 8-voxel LOD cells is drawn; the coarse streaming tier L2 is allowed). The verify runs the GPU and
    # the CPU traversal on the same floor (exact); the app fails a verified frame with no GPU hits.
    add_test(NAME gpu_verify_detail COMMAND truvoxel --frames 3 --render-size 480x270 --verify --validation
             --scene terrain --scene-size 1024 --lod on --lod-bias 2 --detail 3)
    add_test(NAME gpu_verify_detail_hw COMMAND truvoxel --frames 3 --render-size 480x270 --verify --validation
             --scene terrain --scene-size 1024 --lod on --lod-bias 2 --detail 3 --backend hw)
    # The streamed terrain against its resident world with the floor (the same checks as gpu_stream_check).
    add_test(NAME gpu_stream_check_detail COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --stream-check --detail 3 --render-size 96x54 --validation)
    # --model-objects-scale 4: the excavator's parts at 1/4 density, drawn at object scale 4; the same object-check
    # as gpu_model_objects (its PASSED line needs >= 1 % object pixels and a moving part).
    add_test(NAME gpu_model_objects_scaled COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model-vpm 50 --model-palette-vpm 8
             --model-objects ${_content}/excavator.glb --model-anim work --model-objects-scale 4 --object-check 8
             --stream-wait --render-size 240x135 --validation)
    set_tests_properties(gpu_model_objects_scaled PROPERTIES PASS_REGULAR_EXPRESSION "object-check:.*PASSED")
    set_tests_properties(gpu_verify_detail gpu_stream_check_detail gpu_model_objects_scaled
                         PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_verify_detail_hw PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)
    # --object-scale 2: the demo objects at object scale 2 (RigidTransform::scale), the traversal verify on them.
    add_test(NAME gpu_verify_objects_scaled COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 1024 --objects 24 --objects-still --object-scale 2)
    add_test(NAME gpu_verify_objects_scaled_hw COMMAND truvoxel --backend hw ${_verify_common} --scene terrain
             --scene-size 1024 --objects 24 --objects-still --object-scale 2)
    set_tests_properties(gpu_verify_objects_scaled PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_verify_objects_scaled_hw PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)
    # --object-scale 8 (the largest): the same verify on the compute and the hardware backends.
    add_test(NAME gpu_verify_objects_scaled_k8 COMMAND truvoxel ${_verify_common} --scene terrain
             --scene-size 1024 --objects 24 --objects-still --object-scale 8)
    add_test(NAME gpu_verify_objects_scaled_k8_hw COMMAND truvoxel --backend hw ${_verify_common} --scene terrain
             --scene-size 1024 --objects 24 --objects-still --object-scale 8)
    set_tests_properties(gpu_verify_objects_scaled_k8 PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_verify_objects_scaled_k8_hw PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # The hardware traversal at detail 4 (floor 16) on a car with LOD bias 8: coarse hits (cells larger than 16)
    # as well as the floor's tie cases on a shared cell edge (the verify must accept them as ties, rule (d)).
    # --lod-bias 8 is what gives coarse hits at this floor; --detail 4 is the largest --detail.
    add_test(NAME gpu_verify_detail_hw_coarse COMMAND truvoxel --backend hw --scene models
             --model ${_content}/car_sedan.glb --model-vpm 50 --detail 4 --lod on --lod-bias 8
             --verify --frames 3 --render-size 240x135 --hw-expect coarse)
    set_tests_properties(gpu_verify_detail_hw_coarse PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # The streamed car against its resident world at detail 4 (the same checks as gpu_models_stream_check).
    add_test(NAME gpu_stream_check_detail_models COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model-vpm 32 --model-palette-vpm 8 --scene-size 2048
             --stream-check --detail 4 --render-size 96x54 --validation)
    set_tests_properties(gpu_stream_check_detail_models PROPERTIES LABELS gpu TIMEOUT 300)

    # M14b beam pre-pass (docs/PLAN.md "Beam pre-pass (M14b)"): every run renders with --beam check, i.e. each
    # frame twice (with and without the pre-pass) and compares the visibility texels (steps excluded); the
    # renderer logs "beam-check: PASSED" at exit. The runs also keep their own checks (verify, stream-check,
    # object-check, water-check), so the beam is checked against the CPU ray cast as well. Scenes: terrain
    # without and with LOD (bias 2), the detail floor, camera inside the tree and outside it, objects, water,
    # the streamed terrain and car (truncated nodes), the models scene. The hardware backend does not use the
    # pre-pass (the check is then trivially empty: no "beam-check" line), so there is no hw variant.
    set(_beam_common --beam check --validation)
    set(_beam_verify ${_beam_common} --frames 3 --render-size 480x270 --verify)
    add_test(NAME gpu_beam_terrain_nolod COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 1024 --lod off)
    add_test(NAME gpu_beam_terrain_lod COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 1024
             --lod on --lod-bias 2)
    add_test(NAME gpu_beam_detail COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 1024
             --lod on --lod-bias 2 --detail 3)
    add_test(NAME gpu_beam_spheres COMMAND truvoxel ${_beam_verify} --scene spheres --scene-size 512)
    add_test(NAME gpu_beam_camera_inside COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 256
             --camera 32768,30010,32768,30,-10)
    add_test(NAME gpu_beam_outside_tree COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 256
             --camera 32768,70000,-4000,0,-40)
    add_test(NAME gpu_beam_objects COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 1024
             --objects 24 --objects-still)
    add_test(NAME gpu_beam_water COMMAND truvoxel ${_beam_verify} --scene terrain --scene-size 256 --water)
    add_test(NAME gpu_beam_stream COMMAND truvoxel ${_beam_common} --scene terrain --scene-size 1024 --stream
             --stream-check --render-size 96x54)
    add_test(NAME gpu_beam_stream_models COMMAND truvoxel ${_beam_common} --scene models
             --model ${_content}/car_sedan.glb --model-vpm 32 --model-palette-vpm 8 --scene-size 2048
             --stream-check --detail 4 --render-size 96x54)
    add_test(NAME gpu_beam_models COMMAND truvoxel ${_beam_common} --frames 3 --render-size 240x135 --verify
             --scene models --model ${_content}/car_sedan.glb --model ${_content}/excavator.glb
             --model ${_content}/tree_oak.glb --model ${_content}/building_shop.glb
             --model ${_content}/street_light.glb --model-vpm 32 --model-palette-vpm 8
             --scene-size 2048 --stream-wait)
    # Far from the origin: the streamed terrain at 32768 columns (the largest --scene-size) with the camera at
    # (32000, 40000, 32000), above the surface (the scene's surface is 30000 + baseHeight +- amplitude, i.e.
    # at most about 39600 with baseHeight 4096 and amplitude 5461). Tests the beam's interval arithmetic at
    # large coordinates.
    add_test(NAME gpu_beam_far COMMAND truvoxel ${_beam_common} --frames 3 --render-size 480x270 --scene terrain
             --scene-size 32768 --stream --camera 32000,40000,32000,30,-20)
    # The result is the exit code: a mismatch makes the run fail (exit 1, "beam-check: FAILED"). No PASS regex:
    # ctest takes a PASS_REGULAR_EXPRESSION match over the exit code.
    set(_beam_tests gpu_beam_terrain_nolod gpu_beam_terrain_lod gpu_beam_detail gpu_beam_spheres
        gpu_beam_camera_inside gpu_beam_outside_tree gpu_beam_objects gpu_beam_water gpu_beam_stream
        gpu_beam_stream_models gpu_beam_models gpu_beam_far)
    set_tests_properties(${_beam_tests} PROPERTIES LABELS gpu TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "beam-check: FAILED;verify: FAILED;stream-check[^\n]*FAILED;\\[error\\]")

    # M13e --coarse-check: the streamed world with coarse generation against the same source generated exactly,
    # both settled at the start camera and rendered on the CPU; the tolerances are in src/app/app.cpp. Only the
    # models source has coarse generation (32 voxels/m, the same scene as gpu_models_stream_check).
    add_test(NAME gpu_models_coarse_check COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model ${_content}/tree_oak.glb --model ${_content}/street_light.glb
             --model-vpm 32 --model-palette-vpm 8 --scene-size 2048 --coarse-check
             --render-size 96x54 --validation)
    add_test(NAME gpu_models_coarse_check_hw COMMAND truvoxel --scene models
             --model ${_content}/car_sedan.glb --model ${_content}/tree_oak.glb --model ${_content}/street_light.glb
             --model-vpm 32 --model-palette-vpm 8 --scene-size 2048 --coarse-check
             --backend hw --render-size 96x54 --validation)
    set_tests_properties(gpu_models_coarse_check PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_models_coarse_check_hw PROPERTIES LABELS gpu TIMEOUT 300
                         SKIP_RETURN_CODE 77)

    # M14d: the same check on the heightfield terrain (its coarse tiers are computed from the column heights):
    # a 2.56 m world (L2), and a 10 m world seen from above (L2 and L3).
    add_test(NAME gpu_terrain_coarse_check COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --coarse-check --render-size 96x54 --validation)
    add_test(NAME gpu_terrain_coarse_check_hw COMMAND truvoxel --scene terrain --scene-size 1024 --stream
             --coarse-check --backend hw --render-size 96x54 --validation)
    add_test(NAME gpu_terrain_coarse_check_far COMMAND truvoxel --scene terrain --scene-size 4096 --stream
             --camera 32768,31300,31000,0,-25 --coarse-check --render-size 96x54 --validation)
    set_tests_properties(gpu_terrain_coarse_check gpu_terrain_coarse_check_far PROPERTIES LABELS gpu TIMEOUT 300)
    set_tests_properties(gpu_terrain_coarse_check_hw PROPERTIES LABELS gpu TIMEOUT 300 SKIP_RETURN_CODE 77)

    # M14d stream memory budget: a 10 m terrain with a small stream bias (a lot of Full chunks, ~390 MiB
    # unbudgeted) streamed under --stream-memory 64: the settled world must stay under the budget (the app logs
    # an error otherwise), validation clean, and the GPU traversal equals the CPU one (--verify) on a view with
    # hits (the verify counts them).
    add_test(NAME gpu_stream_memory COMMAND truvoxel --scene terrain --scene-size 4096 --stream --stream-bias 0.25
             --camera 32768,30700,32000,0,-25 --stream-wait --stream-memory 64 --verify --frames 3
             --render-size 240x135 --validation)
    add_test(NAME gpu_stream_memory_hw COMMAND truvoxel --scene terrain --scene-size 4096 --stream --stream-bias 0.25
             --camera 32768,30700,32000,0,-25 --stream-wait --stream-memory 64 --verify --frames 3
             --backend hw --render-size 240x135 --validation)
    set_tests_properties(gpu_stream_memory PROPERTIES LABELS gpu TIMEOUT 600
        FAIL_REGULAR_EXPRESSION "stream memory: the settled world;verify: FAILED;\\[error\\]")
    set_tests_properties(gpu_stream_memory_hw PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77
        FAIL_REGULAR_EXPRESSION "stream memory: the settled world;verify: FAILED;\\[error\\]")

    # M14d pool compaction (world.hpp "Compaction"): a fly along the terrain (--stream-fly: 41 frames of camera
    # motion with non-waiting commits, chunks stream in and out, the node/attribute/record pools compact in
    # place and the GPU copy follows by range uploads or a resized array), then --verify: the GPU traversal of the
    # last frame equals the CPU's on the world as the fly left it, validation clean. After the verified frame one
    # waiting commit with a large compaction budget runs; the run fails if a pool is then above its contract (free
    # bytes over 25 % of its extent and over its threshold), or if the pools were above the trigger and no block
    # ever moved. Compute backend only: the compaction does not depend on the backend (both read the same buffers,
    # and the hardware boxes are position based).
    add_test(NAME gpu_stream_compact COMMAND truvoxel --scene terrain --scene-size 4096 --stream --stream-bias 0.5
             --stream-fly --camera 32768,30700,31000,0,-20 --verify --frames 48 --render-size 96x54 --validation)
    set_tests_properties(gpu_stream_compact PROPERTIES LABELS gpu TIMEOUT 600
        FAIL_REGULAR_EXPRESSION "verify: FAILED;\\[error\\]")

    # M14c ReSTIR DI (docs/PLAN.md section 4.4, "ReSTIR DI (M14c)" in src/render/pt_common.hpp): --restir ris
    # on the many-light `lamps` scene (1024 single-voxel emitters) against the CPU reference's ris estimator
    # (tile z-test, validation clean), on both backends, and on the box scene. The variance test renders one
    # frame of history (a single sample) per mode at four render sizes (each size is another noise
    # realization) and compares the median over the sizes of the relative luminance RMSE against the CPU
    # reference as ratios to `off` (tests/restir_rmse.cmake; measured on lavapipe over nine sizes: ris/off
    # 0.54-1.14, temporal/off 0.37-0.49, full/off 0.39-0.61; limits 0.85 / 0.70 / 0.70, one CTest of about
    # 90 s). The smoke runs put the full mode with the denoiser and the light cache through the stability check.
    add_test(NAME gpu_restir_ris_lamps COMMAND truvoxel ${_pt_common} --scene lamps --scene-size 128
             --sun 0,-20 --bounces 2 --pt-reference 128 --restir ris)
    add_test(NAME gpu_restir_ris_lamps_hw COMMAND truvoxel --backend hw ${_pt_common} --scene lamps
             --scene-size 128 --sun 0,-20 --bounces 2 --pt-reference 64 --restir ris)
    add_test(NAME gpu_restir_ris_box COMMAND truvoxel ${_pt_common} --scene box --scene-size 128
             --pt-reference 64 --restir ris)
    add_test(NAME gpu_restir_variance
             COMMAND ${CMAKE_COMMAND} -DEXE=$<TARGET_FILE:truvoxel>
                     -P ${PROJECT_SOURCE_DIR}/tests/restir_rmse.cmake)
    set_tests_properties(gpu_restir_variance PROPERTIES LABELS gpu TIMEOUT 300)
    add_test(NAME gpu_restir_smoke_full COMMAND truvoxel --render-size 240x135 --validation --scene box
             --scene-size 128 --stability-check --restir full)
    add_test(NAME gpu_restir_smoke_full_hw COMMAND truvoxel --backend hw --render-size 240x135 --validation
             --scene box --scene-size 128 --stability-check --restir full)
    set_tests_properties(gpu_restir_ris_lamps gpu_restir_ris_box gpu_restir_smoke_full
                         PROPERTIES LABELS gpu TIMEOUT 120)
    set_tests_properties(gpu_restir_ris_lamps_hw gpu_restir_smoke_full_hw
                         PROPERTIES LABELS gpu TIMEOUT 120 SKIP_RETURN_CODE 77)

    # M14a benchmark suite (docs/PLAN.md section 8): every scenario at a tiny size for a few frames; the run
    # writes its JSON, parses it back (src/app/benchmark.cpp) and exits 0 whatever the targets say. The compare
    # tool runs on the result against itself (needs python3: no regression, exit 0) and against a copy that is
    # 50 % slower (exit 1). The numbers of a small lavapipe run mean nothing.
    add_test(NAME gpu_benchmark_smoke COMMAND truvoxel --benchmark all --bench-small --bench-frames 4
             --bench-warmup 2 --width 160 --height 90
             --bench-out ${CMAKE_CURRENT_BINARY_DIR}/bench-smoke.json)
    set_tests_properties(gpu_benchmark_smoke PROPERTIES LABELS gpu TIMEOUT 600 FIXTURES_SETUP bench_smoke)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME gpu_benchmark_compare
                 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/bench_compare.py
                         ${CMAKE_CURRENT_BINARY_DIR}/bench-smoke.json ${CMAKE_CURRENT_BINARY_DIR}/bench-smoke.json
                         --fail-above 1)
        add_test(NAME gpu_benchmark_compare_regression
                 COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/tools/bench_compare.py --self-test
                         ${CMAKE_CURRENT_BINARY_DIR}/bench-smoke.json)
        set_tests_properties(gpu_benchmark_compare gpu_benchmark_compare_regression
                             PROPERTIES LABELS gpu TIMEOUT 60 FIXTURES_REQUIRED bench_smoke)
    endif()
endif()
