# Production, operator tests, and standalone HIP tools share these flags.
# Ordered sums and non-finite values are required by host reference code
# inside mixed HIP units, so host code stays strict; device code takes fast
# math with finite-math off (1700ab736 production flags, KNOWHOW).
set(gufo_hip_default -O3 -fno-fast-math -Xarch_device -ffast-math -Xarch_device -fno-finite-math-only)
set(gufo_ieee_rounding -ffp-contract=off -Xarch_device -fno-fast-math -Xarch_device -ffp-contract=off)

function(gufo_ieee_sources target)
  foreach(source IN LISTS ARGN)
    if(CMAKE_SCRIPT_MODE_FILE)
      if(GUFO_HIP_SOURCE STREQUAL source)
        set(standalone_flags ${gufo_hip_default} ${gufo_ieee_rounding} PARENT_SCOPE)
      endif()
    elseif(TARGET ${target})
      set_property(SOURCE "${PROJECT_SOURCE_DIR}/${source}" TARGET_DIRECTORY ${target}
        APPEND PROPERTY COMPILE_OPTIONS ${gufo_ieee_rounding})
    endif()
  endforeach()
endfunction()

function(gufo_apply_ieee_sources)
  # KVarN writers need the rounded product in the compensated variance.
  gufo_ieee_sources(gufo_core src/kernels/rocm/attention/kvarn.hip
                    src/kernels/rocm/ggml/draft_encoding.hip)
  gufo_ieee_sources(gufo_core src/kernels/rocm/kv/quantize.hip src/kernels/rocm/kv/paged_records.hip)
  gufo_ieee_sources(kvarn_decode_bench tools/bench/kvarn_decode_bench.hip)
  # The post-norm gate preserves the scaled state before the gate product.
  gufo_ieee_sources(gufo_core src/kernels/rocm/recurrent/delta_rows.hip src/kernels/rocm/recurrent/epilogue.hip)
  # Offline HC feedback rounds its FP64 product before subtracting it.
  gufo_ieee_sources(hc_feedback tools/exl3_quant/hc/gptq_gpu.hip.cpp)
  # On gfx1151, -O3 doubles vector registers for the 128x64 trellis bucket.
  set(exl3_prefill src/core/quant/exl3/prefill.hip)
  if(CMAKE_SCRIPT_MODE_FILE)
    if(GUFO_HIP_SOURCE STREQUAL exl3_prefill)
      list(APPEND standalone_flags -O2)
    endif()
    set(standalone_flags "${standalone_flags}" PARENT_SCOPE)
  elseif(ENGINE_ENABLE_HIP AND TARGET gufo_core)
    set_property(SOURCE "${PROJECT_SOURCE_DIR}/${exl3_prefill}" TARGET_DIRECTORY gufo_core
      APPEND PROPERTY COMPILE_OPTIONS -O2)
  endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
  set(standalone_flags ${gufo_hip_default})
  gufo_apply_ieee_sources()
  if(GUFO_HIP_SOURCE MATCHES "^(src|tools)/models/([^/]+)/")
    include("${CMAKE_CURRENT_LIST_DIR}/../src/models/${CMAKE_MATCH_2}/numerics.cmake" OPTIONAL)
  endif()
  execute_process(COMMAND "${CMAKE_COMMAND}" -E echo ${standalone_flags})
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:${gufo_hip_default}>")
  # Append to source options after the targets and their wave sizes are defined.
  cmake_language(DEFER CALL gufo_apply_ieee_sources)
endif()
