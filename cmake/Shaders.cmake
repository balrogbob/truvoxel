# GLSL -> SPIR-V compilation via glslangValidator (or glslang, as shipped by newer releases).
#
# Usage:
#   tv_add_shaders(TARGET truvoxel SOURCES shaders/fullscreen.vert shaders/present.frag)
#
# Compiled .spv files are written to ${CMAKE_BINARY_DIR}/shaders_spv (an intermediate
# directory, deliberately distinct from the runtime location) and then copied per file
# into <exe dir>/shaders by the tv_shaders_<target> custom target. Unchanged files are
# not rewritten (copy_if_different). The copy uses a generator expression for the output
# directory, so it works for multi-config generators too.

set(TV_VULKAN_HINTS "")
if(DEFINED ENV{VULKAN_SDK})
    list(APPEND TV_VULKAN_HINTS $ENV{VULKAN_SDK}/bin $ENV{VULKAN_SDK}/Bin)
endif()

find_program(GLSLANG_VALIDATOR
    NAMES glslangValidator glslang
    HINTS ${TV_VULKAN_HINTS}
    DOC "Path to glslangValidator or glslang (Vulkan SDK, or KhronosGroup/glslang releases)"
)
if(NOT GLSLANG_VALIDATOR)
    message(FATAL_ERROR
        "glslangValidator (or glslang) not found.\n"
        "Install the Vulkan SDK (https://vulkan.lunarg.com/) and set the VULKAN_SDK "
        "environment variable, or put glslangValidator / glslang on PATH.")
endif()

set(TV_SHADER_OUT_DIR ${CMAKE_BINARY_DIR}/shaders_spv)

function(tv_add_shaders)
    # HW_SOURCES (optional): each listed .comp also compiles with -DTV_HW_RT=1 to
    # ${TV_SHADER_OUT_DIR}/<stem>_hw.comp.spv (the M11 "hw" variant, see gpu/pipelines.hpp).
    # NOSPEC_SOURCES / NOSPEC_HW_SOURCES: each listed .comp also compiles with -DTV_NO_SPEC=1 to
    # <stem>_nospec.comp.spv / (with -DTV_HW_RT=1) <stem>_hw_nospec.comp.spv, the M13b variant
    # without specular and glass code (ComputePipelineDesc::specVariants).
    cmake_parse_arguments(TV "" "TARGET" "SOURCES;HW_SOURCES;NOSPEC_SOURCES;NOSPEC_HW_SOURCES" ${ARGN})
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

    # Hardware ray tracing variants: <stem>.comp -> <stem>_hw.comp.spv with TV_HW_RT=1.
    foreach(src IN LISTS TV_HW_SOURCES)
        get_filename_component(name ${src} NAME)
        string(REGEX REPLACE "\\.comp$" "" stem ${name})
        if(stem STREQUAL name)
            message(FATAL_ERROR "tv_add_shaders: HW_SOURCES entry '${src}' is not a .comp shader")
        endif()
        set(src_abs ${PROJECT_SOURCE_DIR}/${src})
        set(out ${TV_SHADER_OUT_DIR}/${stem}_hw.comp.spv)
        set(depfile ${CMAKE_BINARY_DIR}/shader_deps/${stem}_hw.comp.d)
        add_custom_command(
            OUTPUT ${out}
            COMMAND ${CMAKE_COMMAND} -E make_directory ${TV_SHADER_OUT_DIR} ${CMAKE_BINARY_DIR}/shader_deps
            COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3
                    -I${PROJECT_SOURCE_DIR}/shaders
                    -DTV_HW_RT=1
                    --depfile ${depfile}
                    -o ${out} ${src_abs}
            DEPENDS ${src_abs}
            DEPFILE ${depfile}
            COMMENT "Compiling shader ${src} (hw ray tracing variant)"
            VERBATIM
        )
        list(APPEND outputs ${out})
    endforeach()

    # M13b "nospec" variants: -DTV_NO_SPEC=1 (and -DTV_HW_RT=1 for the hw ones).
    foreach(kind IN ITEMS NOSPEC NOSPEC_HW)
        foreach(src IN LISTS TV_${kind}_SOURCES)
            get_filename_component(name ${src} NAME)
            string(REGEX REPLACE "\\.comp$" "" stem ${name})
            if(stem STREQUAL name)
                message(FATAL_ERROR "tv_add_shaders: ${kind}_SOURCES entry '${src}' is not a .comp shader")
            endif()
            set(defs -DTV_NO_SPEC=1)
            set(suffix _nospec)
            if(kind STREQUAL "NOSPEC_HW")
                set(defs -DTV_HW_RT=1 -DTV_NO_SPEC=1)
                set(suffix _hw_nospec)
            endif()
            set(src_abs ${PROJECT_SOURCE_DIR}/${src})
            set(out ${TV_SHADER_OUT_DIR}/${stem}${suffix}.comp.spv)
            set(depfile ${CMAKE_BINARY_DIR}/shader_deps/${stem}${suffix}.comp.d)
            add_custom_command(
                OUTPUT ${out}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${TV_SHADER_OUT_DIR} ${CMAKE_BINARY_DIR}/shader_deps
                COMMAND ${GLSLANG_VALIDATOR} -V --target-env vulkan1.3
                        -I${PROJECT_SOURCE_DIR}/shaders
                        ${defs}
                        --depfile ${depfile}
                        -o ${out} ${src_abs}
                DEPENDS ${src_abs}
                DEPFILE ${depfile}
                COMMENT "Compiling shader ${src} (no specular variant${suffix})"
                VERBATIM
            )
            list(APPEND outputs ${out})
        endforeach()
    endforeach()

    # Per-consumer target: makes sure the runtime shader directory exists, then copies each
    # compiled .spv into it with copy_if_different so unchanged shaders keep their mtime.
    # A custom target's commands run on every build, so the copy stays correct even when
    # the executable itself is not relinked. (POST_BUILD is not available on custom targets.)
    set(stamp_target tv_shaders_${TV_TARGET})
    set(runtime_dir $<TARGET_FILE_DIR:${TV_TARGET}>/shaders)
    set(copy_commands "")
    foreach(out IN LISTS outputs)
        list(APPEND copy_commands
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${out} ${runtime_dir}/)
    endforeach()
    add_custom_target(${stamp_target}
        DEPENDS ${outputs}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${runtime_dir}
        ${copy_commands}
        COMMENT "Copying shaders to ${runtime_dir}"
        VERBATIM
    )
    add_dependencies(tv_shaders ${stamp_target})
    add_dependencies(${TV_TARGET} tv_shaders)
endfunction()
