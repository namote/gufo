add_library(gufo_qwen STATIC
  adaptation.cpp
  continuation_layout.cpp
  model_config.cpp
  sampling_preset.cpp
  oracles.cpp
  state.cpp
  weights.cpp
  native_weights.cpp
  native_metadata.cpp
  ssm.cpp
  forward.cpp
  modules/attention.cpp
  modules/embed.cpp
  modules/ffn.cpp
  modules/norm.cpp
  modules/quant_gemm.cpp
  modules/residual.cpp
  modules/rope.cpp
  modules/sample.cpp
  modules/ssm.cpp
  modules/unembed.cpp
  generator.cpp
  mtp_reference.cpp)

target_link_libraries(gufo_qwen PUBLIC gufo_core)

if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo_qwen PRIVATE gufo_verification)
  target_include_directories(gufo_qwen SYSTEM PRIVATE ${HIPCUB_INCLUDE_DIR} ${ROCPRIM_INCLUDE_DIR})
  target_sources(gufo_qwen PRIVATE
    continuation_adapter.cpp
    hip/kernels/abliteration.hip
    hip/kernels/prefill_ssm.hip
    hip/kernels/prefill_swiglu.hip
    hip/kernels/gemv.hip
    hip/kernels/qkv.hip
    hip/kernels/ssm.hip
    hip/kernels/swiglu.hip
    hip/arena.cpp
    hip/batched_decode.cpp
    hip/decode.cpp
    hip/decode_step.cpp
    hip/verification_target.cpp
    hip/executor.cpp
    hip/lora.cpp
    hip/model_loader.cpp
    hip/prefill.cpp
    hip/prefill_chunk.cpp
    hip/prompt_hidden_buffer.cpp
    hip/ssm_replay.cpp
    hip/mtp/model.cpp
    hip/mtp/executor.cpp
    hip/mtp/backend.cpp)

endif()

if (ENGINE_ENABLE_HIP AND GUFO_BUILD_TOOLS)
  find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h REQUIRED)
  find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx REQUIRED)
  add_executable(gufo-kernel-bench
    tools/kernel_bench_main.cpp
  )
  target_compile_definitions(gufo-kernel-bench PRIVATE
    GUFO_REVISION="${GUFO_REVISION}")
  target_include_directories(gufo-kernel-bench SYSTEM PRIVATE
    ${ROCTX_INCLUDE_DIR})
  target_link_libraries(gufo-kernel-bench PRIVATE
    gufo_kernel_bench_support
    gufo_diagnostics
    gufo_qwen
    ${ROCTX_LIBRARY})

  set_target_properties(gufo-kernel-bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}")
  install(TARGETS gufo-kernel-bench DESTINATION bin)
  add_executable(qwen27b_continuation_probe EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tests/models/qwen27b/continuation_probe.cpp)
  target_link_libraries(qwen27b_continuation_probe PRIVATE gufo_qwen)
endif()

target_sources(gufo_text_models PRIVATE cpu_text_factory.cpp execution_policy_for.cpp)

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_text_models PRIVATE benchmark.cpp text_factory.cpp)
endif()
