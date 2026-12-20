# M14c variance check driver (cmake -P). One frame of history (a single sample per pixel) of every ReSTIR
# mode on the `lamps` scene is compared with a CPU reference (64 spp) and the check passes on RATIOS to the
# `off` mode, taken as the median over several render sizes: the relative luminance RMSE of a single sample is
# heavy tailed (a few fireflies decide it), so one noise realization says little (measured on lavapipe: ris
# over off ranges 0.54..1.14 over nine sizes, temporal 0.37..0.49, full 0.39..0.61; off 0.087..0.75). The render size is the only
# knob that changes the realization (there is no seed option). docs/PLAN.md section 4.4 has the table.
# The exit code of a run is ignored (the per-tile z-test is not meaningful for 1 spp), but an [error] line
# (validation) in any output fails the check.
#   -DEXE=<truvoxel>
# Limits (median over the sizes of mode RMSE / off RMSE, in per mille; LIVE_MIN: micro-units, per size):
set(RIS_MAX 850)       # median over the four sizes 0.63 (35 % margin); single sizes reach 1.14
set(TEMPORAL_MAX 700)  # median 0.45 (55 % margin); range 0.37-0.49
set(FULL_MAX 700)      # median 0.56 (25 % margin); range 0.39-0.61
set(LIVE_MIN 30000)     # off: every size must show real noise (measured 0.087-0.75)
set(SIZES 96x54 90x51 97x55 104x58)

# "0.437529" -> 437529 (micro-units, integer: cmake has no float arithmetic).
function(to_micro str out)
    if(NOT str MATCHES "^([0-9]+)\\.?([0-9]*)")
        message(FATAL_ERROR "restir: cannot parse the number '${str}'")
    endif()
    set(whole "${CMAKE_MATCH_1}")
    set(frac "${CMAKE_MATCH_2}000000")
    string(SUBSTRING "${frac}" 0 6 frac)
    # "1" in front keeps leading zeros from being read as octal.
    string(REGEX REPLACE "^0+([0-9])" "\\1" whole "${whole}")
    math(EXPR v "${whole} * 1000000 + 1${frac} - 1000000")
    set(${out} ${v} PARENT_SCOPE)
endfunction()

function(median list out)
    list(SORT list COMPARE NATURAL)
    list(LENGTH list n)
    math(EXPR hi "${n} / 2")
    math(EXPR lo "(${n} - 1) / 2")
    list(GET list ${lo} a)
    list(GET list ${hi} b)
    math(EXPR m "(${a} + ${b}) / 2")
    set(${out} ${m} PARENT_SCOPE)
endfunction()

function(measure mode size out)
    execute_process(
        COMMAND ${EXE} --render-size ${size} --scene lamps --scene-size 128 --sun 0,-20 --bounces 1
                --history 1 --pt-reference 16 --pt-reference-spp 64 --restir ${mode}
        OUTPUT_VARIABLE o ERROR_VARIABLE e TIMEOUT 60)
    set(all "${o}${e}")
    string(REGEX MATCH "relative luminance RMSE ([0-9.eE+-]+)" _m "${all}")
    if(NOT _m)
        message(FATAL_ERROR "restir ${mode} ${size}: no RMSE line in the output:\n${all}")
    endif()
    set(rmse "${CMAKE_MATCH_1}")
    if(all MATCHES "\\[error\\]")
        message(FATAL_ERROR "restir ${mode} ${size}: validation / error lines in the output:\n${all}")
    endif()
    to_micro("${rmse}" v)
    message(STATUS "restir ${mode} ${size}: relative luminance RMSE ${rmse}")
    set(${out} ${v} PARENT_SCOPE)
endfunction()

foreach(size ${SIZES})
    measure(off ${size} off_${size})
    # Liveness: every size's off image must show real noise (measured 0.087..0.70; a dead metric is ~0).
    if(off_${size} LESS ${LIVE_MIN})
        message(FATAL_ERROR "restir off ${size}: RMSE ${off_${size}} micro is below ${LIVE_MIN}: the metric is not alive")
    endif()
endforeach()
set(failed FALSE)
foreach(mode ris temporal full)
    string(TOUPPER ${mode} upper)
    set(ratios)
    foreach(size ${SIZES})
        measure(${mode} ${size} v)
        math(EXPR r "${v} * 1000 / ${off_${size}}")
        list(APPEND ratios ${r})
    endforeach()
    median("${ratios}" ratio)
    message(STATUS "restir ${mode}: RMSE / off per mille ${ratios}, median ${ratio} (allowed ${${upper}_MAX})")
    if(ratio GREATER ${upper}_MAX)
        message(SEND_ERROR "restir ${mode}: the median ratio to off ${ratio} per mille is above ${${upper}_MAX}")
        set(failed TRUE)
    endif()
    # A mode that reproduced the reference exactly would have a ratio of 0: not a variance win but a bug.
    if(ratio LESS 50)
        message(SEND_ERROR "restir ${mode}: the median ratio to off ${ratio} per mille is implausibly low")
        set(failed TRUE)
    endif()
endforeach()
if(failed)
    message(FATAL_ERROR "restir variance check failed")
endif()
