# Qwen3.8-Flash-Next (qwen4exp) model package. The scalar oracle is built
# only by explicit validation targets, not by production or routine checks.
add_library(gufo_qwen4exp STATIC
  abliteration.cpp
  adaptation.cpp
  activation_collection.cpp
  exl3_hc_q8.cpp
  exl3_ngram.cpp
  exl3_weights.cpp
  config.cpp
  continuation_layout.cpp
  ngram.cpp
  native_metadata.cpp
  rope_scaling.cpp
  host_reencode.cpp
  weights.cpp)

target_include_directories(gufo_qwen4exp PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_qwen4exp PUBLIC gufo_core Threads::Threads)

add_library(gufo_qwen4exp_reference STATIC EXCLUDE_FROM_ALL
  cpu_ops.cpp reference.cpp)
target_link_libraries(gufo_qwen4exp_reference PUBLIC
  gufo_qwen4exp)

# The reference decodes every weight on the fly; unoptimized it is unusable
# even as an oracle, so it keeps -O2 in every configuration.
set_source_files_properties(cpu_ops.cpp reference.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  set(QFN_ROCM_DIR "${CMAKE_CURRENT_SOURCE_DIR}/kernels/rocm")
  set(QFN_RUNTIME_DIR "${CMAKE_CURRENT_SOURCE_DIR}/runtime")
  # Model kernels by stage, sharing the private kernels_internal.hpp;
  # kernels.hpp declares their launchers.
  set(QFN_KERNEL_SOURCES
    ${QFN_ROCM_DIR}/embed_norm.hip.cpp
    ${QFN_ROCM_DIR}/hc.hip.cpp
    ${QFN_ROCM_DIR}/activation.hip.cpp
    ${QFN_ROCM_DIR}/abliteration.hip.cpp
    ${QFN_ROCM_DIR}/small_gemm.hip.cpp
    ${QFN_ROCM_DIR}/w8a8.hip.cpp
    ${QFN_ROCM_DIR}/routed_f16.hip.cpp
    ${QFN_ROCM_DIR}/dense_gemm.hip.cpp
    ${QFN_ROCM_DIR}/recurrent.hip.cpp
    ${QFN_ROCM_DIR}/kvarn_quantize.hip.cpp
    ${QFN_ROCM_DIR}/attention_prep.hip.cpp
    ${QFN_ROCM_DIR}/attention_select.hip.cpp
    ${QFN_ROCM_DIR}/attention.hip.cpp
    ${QFN_ROCM_DIR}/wmma_heads16.hip.cpp
    ${QFN_ROCM_DIR}/moe_glue.hip.cpp
    ${QFN_ROCM_DIR}/mtp.hip.cpp
    ${QFN_ROCM_DIR}/draft_head.hip.cpp)
  # Host runtime: the device-resident model, the executor by stage and the
  # batched multi-session decode.
  set(QFN_RUNTIME_SOURCES
    ${QFN_RUNTIME_DIR}/device_model.cpp
    ${QFN_RUNTIME_DIR}/executor.cpp
    ${QFN_RUNTIME_DIR}/executor_snapshot.cpp
    ${QFN_RUNTIME_DIR}/executor_dense.cpp
    ${QFN_RUNTIME_DIR}/executor_hc.cpp
    ${QFN_RUNTIME_DIR}/executor_lora.cpp
    ${QFN_RUNTIME_DIR}/executor_ple.cpp
    ${QFN_RUNTIME_DIR}/executor_gdn.cpp
    ${QFN_RUNTIME_DIR}/executor_attention.cpp
    ${QFN_RUNTIME_DIR}/executor_moe.cpp
    ${QFN_RUNTIME_DIR}/executor_forward.cpp
    ${QFN_RUNTIME_DIR}/executor_score.cpp
    ${QFN_RUNTIME_DIR}/executor_mtp.cpp
    ${QFN_RUNTIME_DIR}/executor_batch.cpp)
  set(QFN_HIP_SOURCES
    continuation_adapter.cpp
    ${QFN_ROCM_DIR}/exl3_moe.hip.cpp
    ${QFN_KERNEL_SOURCES}
    ${QFN_RUNTIME_SOURCES}
    engine.cpp)
  target_sources(gufo_qwen4exp PRIVATE ${QFN_HIP_SOURCES})
  set_source_files_properties(${QFN_KERNEL_SOURCES} ${QFN_ROCM_DIR}/exl3_moe.hip.cpp
    PROPERTIES LANGUAGE HIP)
  target_compile_definitions(gufo_qwen4exp PRIVATE QFN_ROCM_BUILD=1)
  target_compile_options(gufo_qwen4exp PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_qwen4exp SYSTEM PUBLIC
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR}
    ${ROCWMMA_INCLUDE_DIR})
  target_link_libraries(gufo_qwen4exp PUBLIC
    gufo_cache_hip
    hip::host roc::hipblas roc::hipblaslt)

  # Tool builds without tests still get the continuation probe, which
  # tests/models/qwen4exp declares when testing is on.
  if (GUFO_BUILD_TOOLS AND NOT BUILD_TESTING)
    add_executable(qwen4exp_continuation_probe EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tests/models/qwen4exp/continuation_probe.cpp)
    target_link_libraries(qwen4exp_continuation_probe PRIVATE
      gufo_qwen4exp)
  endif()
endif()
