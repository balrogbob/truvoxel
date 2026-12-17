# Third-party dependencies, all pinned to exact tags and fetched at configure time.
include(FetchContent)

set(FETCHCONTENT_QUIET OFF)

# ---------------------------------------------------------------------------
# Vulkan-Headers: provides the Vulkan::Headers target.
# ---------------------------------------------------------------------------
FetchContent_Declare(VulkanHeaders
    GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
    GIT_TAG        vulkan-sdk-1.3.296.0
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(VulkanHeaders)

# ---------------------------------------------------------------------------
# volk: sources only. Its own CMakeLists is deliberately not used; we build
# the static library ourselves below. SOURCE_SUBDIR points at a directory that
# does not exist so FetchContent does not try to add_subdirectory() anything.
# ---------------------------------------------------------------------------
FetchContent_Declare(volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        vulkan-sdk-1.3.296.0
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  cmake/tv-volk-sources-only
)
FetchContent_Populate(volk)

if(NOT TARGET volk)
    add_library(volk STATIC ${volk_SOURCE_DIR}/volk.c)
    target_include_directories(volk PUBLIC ${volk_SOURCE_DIR})
    target_link_libraries(volk PUBLIC Vulkan::Headers)
    target_compile_definitions(volk PUBLIC VK_NO_PROTOTYPES)
    if(NOT WIN32)
        target_link_libraries(volk PUBLIC ${CMAKE_DL_LIBS})
    endif()
    add_library(tv::volk ALIAS volk)
endif()

# ---------------------------------------------------------------------------
# GLFW 3.4: windowing. Default platform backends (X11 + Wayland on Linux) are kept.
# ---------------------------------------------------------------------------
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)

FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG        3.4
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(glfw)
