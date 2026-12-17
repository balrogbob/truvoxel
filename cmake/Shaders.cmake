# GLSL -> SPIR-V compilation via glslangValidator.
#
# Usage:
#   tv_add_shaders(TARGET truvoxel SOURCES shaders/fullscreen.vert shaders/background.frag)
#
# Compiled .spv files are written to ${CMAKE_BINARY_DIR}/shaders and copied next to
# the executable in <exe dir>/shaders by the tv_shaders target (works for multi-config
# generators because the copy uses a generator expression for the output directory).

find_program(GLSLANG_VALIDATOR glslangValidator
    HINTS
        $ENV{VULKAN_SDK}/bin
        $ENV{VULKAN_SDK}/Bin
    DOC "Path to glslangValidator (ships with the Vulkan SDK)"
)
if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR
        "glslangValidator not found.\n"
        "Install the Vulkan SDK (https://vulkan.lunarg.com/) and set the VULKAN_SDK "
        "environment variable, or put glslangValidator on PATH.")
endif()

set(TV_SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders)

function(tv_add_shaders)
    cmake_parse_arguments(TV "" "TARGET" "SOURCES" ${ARGN})
    if(NOT TV_TARGET)
        message(FATAL_ERROR "tv_add_shaders: TARGET is required")
    endif()
    if(NOT TV_SOURCES)
        message(FATAL_ERROR "tv_add_shaders: SOURCES is required")
    endif()

    if(NOT TARGET tv_shaders)
        add_custom_target(tv_shaders ALL)
    endif()

    set(outputs "")
    foreach(src IN LISTS TV_SOURCES)
        get_filename_component(name ${src} NAME)
        set(src_abs ${PROJECT_SOURCE_DIR}/${src})
        set(out ${TV_SHADER_OUT_DIR}/${name}.spv)
        set(depfile ${CMAKE_BINARY_DIR}/shader_deps/${name}.d)
        add_custom_command(
            OUTPUT ${out}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${TV_SHADER_OUT_DIR} ${CMAKE_BINARY_DIR}/shader_deps
            COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3
                    -I${PROJECT_SOURCE_DIR}/shaders
                    --depfile ${depfile}
                    -o ${out} ${src_abs}
            DEPENDS ${src_abs}
            DEPFILE ${depfile}
            COMMENT "Compiling shader ${src}"
            VERBATIM
        )
        list(APPEND outputs ${out})
    endforeach()

    # Per-consumer target: compiles the shaders, then copies them next to the executable.
    # A custom target's commands run on every build, so the copy stays correct even when
    # the executable itself is not relinked. (POST_BUILD is not available on custom targets.)
    set(stamp_target tv_shaders_${TV_TARGET})
    add_custom_target(${stamp_target}
        DEPENDS ${outputs}
        COMMAND ${CMAKE_COMMAND} -E copy_directory
                ${TV_SHADER_OUT_DIR}
                $<TARGET_FILE_DIR:${TV_TARGET}>/shaders
        COMMENT "Copying shaders to $<TARGET_FILE_DIR:${TV_TARGET}>/shaders"
        VERBATIM
    )
    add_dependencies(tv_shaders ${stamp_target})
    add_dependencies(${TV_TARGET} tv_shaders)
endfunction()
