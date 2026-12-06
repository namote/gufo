# Model-specific checks live here; generic Qwen operator controls stay in qwen/.
add_test(NAME qwen27b.tools
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools_test.py)
set_tests_properties(qwen27b.tools PROPERTIES LABELS "cpu;qwen27b;tools")
add_test(NAME qwen27b.rotquant-groups
  COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/rotquant_groups_test.py)
set_tests_properties(qwen27b.rotquant-groups PROPERTIES
  LABELS "cpu;qwen27b;tools;quantization" TIMEOUT 30)

function(add_qwen27b_test target source labels)
  add_executable(${target} ${CMAKE_CURRENT_SOURCE_DIR}/${source})
  target_link_libraries(${target} PRIVATE gufo_core)
  add_test(NAME ${target} COMMAND ${target})
  set_tests_properties(${target} PROPERTIES LABELS "qwen27b;${labels}"
    SKIP_RETURN_CODE 77)
endfunction()

add_qwen27b_test(qwen27b_vision_test vision_test.cpp "cpu;vision;correctness")
add_qwen27b_test(qwen27b_continuation_layout_test continuation_layout_test.cpp
  "cpu;correctness")
add_qwen27b_test(qwen27b_rotation_binding_test rotation_binding_test.cpp
  "cpu;rotation;correctness")
add_qwen27b_test(qwen27b_abliteration_test abliteration_test.cpp
  "cpu;abliteration;correctness")
add_qwen27b_test(qwen27b_lora_schema_test lora_schema_test.cpp
  "cpu;adapt;correctness")

add_qwen27b_test(qwen_mtp_reference_test mtp_reference_test.cpp
  "cpu;mtp;external-model")
# KVarN K0 study: the C++ fake quantization against the NumPy reference.
add_executable(qwen27b_kvarn_fake_quant kvarn_fake_quant_cli.cpp)
add_test(NAME qwen27b.kvarn-reference COMMAND ${Python3_EXECUTABLE}
  ${PROJECT_SOURCE_DIR}/tools/qwen27b/kvarn.py check
  $<TARGET_FILE:qwen27b_kvarn_fake_quant>)
set_tests_properties(qwen27b.kvarn-reference PROPERTIES
  LABELS "cpu;qwen27b;tools" SKIP_RETURN_CODE 77)
# X1 EXL3 correctness path: qwen35 GGUF tensors from an EXL3 checkpoint
# (compare against the BF16 GGUF, or write a BF16 GGUF); needs the
# checkpoints, so no CTest.
add_executable(qwen27b_exl3_to_gguf EXCLUDE_FROM_ALL exl3_to_gguf.cpp)
target_link_libraries(qwen27b_exl3_to_gguf PRIVATE gufo_core)
if (ENGINE_ENABLE_HIP)
  # KVarN K0 accuracy study; needs a model and prompt files, so no CTest.
  add_executable(qwen27b_kvarn_k0 kvarn_k0.cpp)
  target_link_libraries(qwen27b_kvarn_k0 PRIVATE gufo_core)
  # RQ R0 quality harness collector (tools/qwen27b/rq_quality); needs a model
  # and corpus windows, so no CTest.
  add_executable(qwen27b_rq_logits EXCLUDE_FROM_ALL rq_logits.cpp)
  target_link_libraries(qwen27b_rq_logits PRIVATE gufo_core hip::host)
  # RQ R2 loader check: llama.cpp --kl-divergence-base files from gufo logits.
  add_executable(qwen27b_rq_kld_base EXCLUDE_FROM_ALL rq_kld_base.cpp)
  target_link_libraries(qwen27b_rq_kld_base PRIVATE gufo_core hip::host)
  # V3-4 recurrent-state storage quality (fp32 vs fp16/bf16 state); needs a
  # model and a long prompt file, so no CTest.
  add_executable(qwen27b_state_compare EXCLUDE_FROM_ALL state_compare.cpp)
  target_link_libraries(qwen27b_state_compare PRIVATE gufo_core
    gufo_model_artifact hip::host)
  # Model-level LoRA: every target kind against the CPU reference with
  # merged weights, stacking, mixed batches and the no-adapter path; needs a
  # model (--model MODEL [--reference GGUF]), so no CTest.
  add_executable(qwen27b_lora_model_test EXCLUDE_FROM_ALL lora_model_test.cpp)
  target_link_libraries(qwen27b_lora_model_test PRIVATE gufo_core
    gufo_model_artifact hip::host)
  add_executable(qwen27b_continuation_adapter_test EXCLUDE_FROM_ALL
    continuation_adapter_test.cpp continuation_fault.cpp)
  target_link_libraries(qwen27b_continuation_adapter_test PRIVATE gufo_core ${CMAKE_DL_LIBS})
  add_qwen27b_test(qwen_sampling_hip_test sampling_test.hip
    "hip;gpu;sampling;correctness")
  target_link_libraries(qwen_sampling_hip_test PRIVATE hip::host)
  # RQ R2 diagnosis probe: per-layer hidden states at a corpus position; needs
  # a model and the corpus token file, so no CTest.
  add_executable(qwen27b_rq_hidden_probe EXCLUDE_FROM_ALL rq_hidden_probe.cpp)
  target_link_libraries(qwen27b_rq_hidden_probe PRIVATE gufo_core hip::host)
  add_qwen27b_test(qwen27b_rotation_kernels_test rotation_kernels_test.hip
    "hip;gpu;rotation;kernels;correctness")
  target_link_libraries(qwen27b_rotation_kernels_test PRIVATE hip::host)
  add_qwen27b_test(qwen27b_abliteration_ops_test abliteration_ops_test.hip
    "hip;gpu;abliteration;kernels;correctness")
  target_link_libraries(qwen27b_abliteration_ops_test PRIVATE hip::host)
  # Native activation/evaluation collector for profile preparation
  # (tools/qwen27b/abliteration); needs a model and a dataset, so no CTest.
  add_executable(qwen27b_abliteration_collect EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qwen27b/abliteration/collect.cpp)
  target_link_libraries(qwen27b_abliteration_collect PRIVATE gufo_core
    gufo_model_artifact)
  add_qwen27b_test(qwen27b_exl3_reference_test exl3_reference_test.hip
    "hip;gpu;exl3;correctness")
  target_link_libraries(qwen27b_exl3_reference_test PRIVATE hip::host)
  add_qwen27b_test(qwen27b_exl3_kernel_test exl3_kernel_test.hip
    "hip;gpu;exl3;kernels;correctness")
  target_link_libraries(qwen27b_exl3_kernel_test PRIVATE hip::host)
  # Every codebook x rate through every shared EXL3 fast path (synthetic
  # weights).
  add_test(NAME qwen27b_exl3_kernel_format_matrix
    COMMAND qwen27b_exl3_kernel_test --format-matrix)
  set_tests_properties(qwen27b_exl3_kernel_format_matrix PROPERTIES
    LABELS "qwen27b;hip;gpu;exl3;kernels;correctness" SKIP_RETURN_CODE 77)
  add_qwen27b_test(qwen27b_plain_prefill_stable_test
    plain_prefill_stable_test.hip "hip;gpu;kernels;correctness")
  # The verbatim SmallGemmStable reference keeps Flash-Next's kernel flags.
  target_sources(qwen27b_plain_prefill_stable_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/small_gemm_stable_reference.hip)
  set_source_files_properties(
    ${CMAKE_CURRENT_SOURCE_DIR}/small_gemm_stable_reference.hip PROPERTIES
    COMPILE_OPTIONS "-O3;-ffast-math;-fno-finite-math-only;-Wno-switch")
  target_link_libraries(qwen27b_plain_prefill_stable_test PRIVATE hip::host)
  # The CLI tests drive the gufo binary, which Windows does not build yet.
  if (TARGET gufo)
    add_test(NAME qwen27b.cli-options COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.py $<TARGET_FILE:gufo> --scope options)
    set_tests_properties(qwen27b.cli-options PROPERTIES LABELS "qwen27b;cpu;cli")
    add_test(NAME qwen27b.cli COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/cli_test.py $<TARGET_FILE:gufo>)
    set_tests_properties(qwen27b.cli PROPERTIES
      LABELS "qwen27b;gpu;hip;cli;external-model" SKIP_RETURN_CODE 77)
  endif()
  add_qwen27b_test(qwen27b_target_test target_test.cpp
    "gpu;hip;target;external-model")
  add_qwen27b_test(qwen27b_kvarn_decode_test kvarn_decode_test.cpp
    "gpu;hip;kvarn;external-model")
  add_qwen27b_test(qwen_mtp_gpu_test mtp_test.cpp "gpu;hip;mtp;external-model")
  add_qwen27b_test(qwen_dflash_gpu_test dflash_test.cpp
    "gpu;hip;dflash;dflash2;external-model")
  target_link_libraries(qwen_dflash_gpu_test PRIVATE gufo_verification)
  target_link_libraries(qwen27b_kvarn_decode_test PRIVATE gufo_verification)
  add_qwen27b_test(qwen_dflash_upload_lifetime_test
    dflash_upload_lifetime_test.cpp "gpu;hip;dflash2;external-model")
  target_link_libraries(qwen_dflash_upload_lifetime_test PRIVATE hip::host)
  target_link_options(qwen_dflash_upload_lifetime_test
    PRIVATE -Wl,--wrap=hipMemcpyAsync)
  add_qwen27b_test(qwen_dflash_noncausal_attention_ops_test attention_test.cpp
    "gpu;hip;dflash;dflash2;kernels")
  target_link_libraries(qwen_dflash_noncausal_attention_ops_test PRIVATE hip::host)
  add_library(qwen_serving_test_support STATIC
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_capture.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_frontier.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_lease.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_generation_scheduler.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/inference_backend.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/persistence_identity.cpp)
  target_link_libraries(qwen_serving_test_support PUBLIC gufo_logging gufo_model_artifact
    gufo_verification gufo_kv_cache_type gufo_qwen4exp gufo_cache_hip
    gufo_inkling2_runner hip::host)
  add_executable(inference_backend_gpu_test serving_test.cpp)
  target_link_libraries(inference_backend_gpu_test PRIVATE qwen_serving_test_support)
  add_executable(qwen_vision_serving_test ../qwen/vision_serving_test.cpp)
  target_link_libraries(qwen_vision_serving_test PRIVATE qwen_serving_test_support)
  add_test(NAME qwen_vision_serving_test COMMAND qwen_vision_serving_test)
  set_tests_properties(qwen_vision_serving_test PROPERTIES
    LABELS "qwen27b;qwen38-flash-next;hip;gpu;vision;external-model"
    SKIP_RETURN_CODE 77)
  add_qwen27b_test(qwen_vision_prepare_test ../qwen/vision_prepare_test.cpp
    "qwen38-flash-next;gpu;hip;vision;external-model")
  target_link_libraries(qwen_vision_prepare_test PRIVATE hip::host)
  target_link_options(qwen_vision_prepare_test PRIVATE -Wl,--wrap=hipMemcpyAsync)
  add_test(NAME inference_backend_gpu_test COMMAND inference_backend_gpu_test)
  set_tests_properties(inference_backend_gpu_test PROPERTIES
    LABELS "qwen27b;hip;gpu;server;correctness;external-model"
    SKIP_RETURN_CODE 77)

endif()
