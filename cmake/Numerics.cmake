# Production, operator tests, and standalone HIP tools share these flags.
# Ordered sums and non-finite values are required by host reference code
# inside mixed HIP units. Qualify the default against production on gfx1151.
set(gufo_hip_default -O3 -fno-fast-math)
set(gufo_ieee_rounding -ffp-contract=off)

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
  gufo_ieee_sources(gufo_core src/kernels/rocm/attention/kvarn.hip)
  gufo_ieee_sources(gufo_inkling2_hip src/models/inkling2/hip/kvarn.hip)
  gufo_ieee_sources(gufo_core src/kernels/rocm/kv/quantize.hip src/kernels/rocm/kv/paged_records.hip)
  gufo_ieee_sources(kvarn_decode_bench tools/bench/kvarn_decode_bench.hip)
  # The draft quantizer rounds at Q4_K bin boundaries.
  gufo_ieee_sources(gufo_qwen4exp src/models/qwen4exp/kernels/rocm/draft_head.hip.cpp)
  # The post-norm gate preserves the scaled state before the gate product.
  gufo_ieee_sources(gufo_core src/kernels/rocm/recurrent/delta_rows.hip src/kernels/rocm/recurrent/epilogue.hip)
  # BF16 attention and diffusion steps preserve intermediate rounding.
  gufo_ieee_sources(gufo_minimax_h3 src/models/minimax_h3/attention.hip
    src/models/minimax_h3/sampling.hip)
  gufo_ieee_sources(gufo_qwen_image_21 src/models/qwen_image_21/hip/attention.hip
    src/models/qwen_image_21/hip/convolution.hip src/models/qwen_image_21/hip/dense.hip
    src/models/qwen_image_21/hip/kernels.hip tools/models/qwen_image_21/qwen_image_gemm_bench.hip)
  # Offline HC feedback rounds its FP64 product before subtracting it.
  gufo_ieee_sources(hc_feedback tools/exl3_quant/hc/gptq_gpu.hip.cpp)
  if(CMAKE_SCRIPT_MODE_FILE)
    execute_process(COMMAND "${CMAKE_COMMAND}" -E echo ${standalone_flags})
  endif()
endfunction()

if(CMAKE_SCRIPT_MODE_FILE)
  set(standalone_flags ${gufo_hip_default})
  gufo_apply_ieee_sources()
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:HIP>:${gufo_hip_default}>")
  # Append to source options after the targets and their wave sizes are defined.
  cmake_language(DEFER CALL gufo_apply_ieee_sources)
endif()
