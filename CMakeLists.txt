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
    # Window lives in platform/ but belongs here: Context depends on it and
    # Window depends on Vulkan types.
    src/platform/window.cpp
)
target_link_libraries(tv_gpu PUBLIC tv_core volk glfw)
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
)
target_link_libraries(truvoxel PRIVATE tv_gpu)
tv_configure_target(truvoxel)

tv_add_shaders(TARGET truvoxel
    SOURCES
        shaders/fullscreen.vert
        shaders/present.frag
        shaders/test_pattern.comp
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
    )
    target_link_libraries(tv_tests PRIVATE tv_core tv_voxel)
    target_include_directories(tv_tests PRIVATE ${PROJECT_SOURCE_DIR}/tests)
    tv_configure_target(tv_tests)
    add_test(NAME unit COMMAND tv_tests)
    set_tests_properties(unit PROPERTIES LABELS cpu TIMEOUT 60)

    # Tree build / ray throughput (not a test; run by hand, Release only).
    add_executable(voxel_bench tools/voxel_bench.cpp)
    target_link_libraries(voxel_bench PRIVATE tv_voxel)
    tv_configure_target(voxel_bench)

    add_test(NAME smoke COMMAND truvoxel --frames 120 --validation)
    set_tests_properties(smoke PROPERTIES
        LABELS gpu
        TIMEOUT 120
    )
endif()
