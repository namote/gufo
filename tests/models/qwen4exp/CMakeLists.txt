# Small operator checks are the default. Full-model qualification and
# diagnostic probes are built explicitly so routine iterations stay focused.
add_custom_target(qwen4exp_tests)

# Model benchmarks live in tools/qwen4exp/bench; their targets are
# declared here, beside the tests that share their libraries.
set(QFN_BENCH_DIR ${PROJECT_SOURCE_DIR}/tools/qwen4exp/bench)

function(add_qwen4exp_test name library labels)
  set(target qwen4exp_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  add_test(NAME qwen4exp.${name} COMMAND ${target})
  set_tests_properties(qwen4exp.${name} PROPERTIES
    LABELS "qwen4exp;${labels}")
  add_dependencies(qwen4exp_tests ${target})
endfunction()

add_qwen4exp_test(exl3_reference gufo_qwen4exp_reference "cpu;exl3")
add_qwen4exp_test(gdn_reference gufo_qwen4exp_reference "cpu")

add_qwen4exp_test(exl3_loader gufo_qwen4exp "cpu;exl3")

add_qwen4exp_test(config gufo_qwen4exp "cpu")
add_qwen4exp_test(route_policy gufo_qwen4exp "cpu")
add_qwen4exp_test(weights gufo_qwen4exp "cpu")
add_qwen4exp_test(host_reencode gufo_qwen4exp "cpu")
add_qwen4exp_test(abliteration gufo_qwen4exp "cpu")
add_qwen4exp_test(activation_collection gufo_qwen4exp "cpu")
add_qwen4exp_test(dynamic_abliteration gufo_qwen4exp "cpu")
add_qwen4exp_test(continuation_layout gufo_qwen4exp "cpu")
add_qwen4exp_test(ngram gufo_qwen4exp "cpu")
add_qwen4exp_test(native gufo_qwen4exp "cpu;exl3")
add_qwen4exp_test(mtp_sampling gufo_core "cpu")
add_qwen4exp_test(rope_scaling gufo_qwen4exp "cpu")
add_qwen4exp_test(hc_mode gufo_core "cpu")
# The HF-oracle/off-bit-identity checks link the scalar model oracle, so
# (like ngram) this stays out of cmake/Checks.cmake's hosted check-pr set.
add_qwen4exp_test(rope_scaling_oracle
  gufo_qwen4exp_reference "cpu")
add_qwen4exp_test(draft_vocab gufo_core "cpu")
add_qwen4exp_test(draft_head_q4k gufo_core "cpu")
# DFlash-2 Hugging Face loading and the scalar draft forward (tiny drafter).
add_qwen4exp_test(dflash_reference gufo_core "cpu;dflash2")
add_test(NAME qwen4exp.dflash_loader COMMAND qwen4exp_dflash_reference_test --loader-only)
set_tests_properties(qwen4exp.dflash_loader PROPERTIES LABELS "qwen4exp;cpu;dflash2")

add_executable(qwen4exp_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
target_link_libraries(qwen4exp_reference_probe PRIVATE
  gufo_qwen4exp_reference)
set_source_files_properties(reference_probe.cpp PROPERTIES COMPILE_OPTIONS "-O2")

if (ENGINE_ENABLE_HIP)
  add_executable(qwen4exp_abliteration_collect EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/qwen4exp/abliteration/collect.cpp)
  target_link_libraries(qwen4exp_abliteration_collect PRIVATE gufo_qwen4exp)
  add_qwen4exp_test(abliteration_ops gufo_qwen4exp "hip;gpu")
  # Match production device arithmetic (the single-direction reference kernel
  # must compile like the library) while keeping CPU oracles strict.
  set_source_files_properties(abliteration_ops_test.cpp PROPERTIES LANGUAGE HIP)
  # Multi-LoRA shrink/expand against merged weights, mixed and stacked
  # adapters, the draft column map, and the masked additive launch.
  add_qwen4exp_test(lora_ops gufo_qwen4exp "hip;gpu")
  set_source_files_properties(lora_ops_test.cpp PROPERTIES LANGUAGE HIP)
  add_executable(qwen4exp_rq_logits_probe EXCLUDE_FROM_ALL rq_logits_probe.cpp)
  target_link_libraries(qwen4exp_rq_logits_probe PRIVATE
    gufo_qwen4exp hip::host)

  # Decode HC projection timing (tools/qwen4exp/bench), on the production kernels.
  add_executable(qwen4exp_hc_decode_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/hc_decode_bench.hip)
  set_source_files_properties(
    ${QFN_BENCH_DIR}/hc_decode_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_hc_decode_bench PRIVATE
    gufo_qwen4exp_reference)

  # U4-5 screen: upstream #894's one-launch decode HC mixer (a copy, not
  # production) against the production decode mixer sequence.
  add_executable(qwen4exp_hc_mix_fused_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/experiments/hc_mix_fused_bench.hip)
  set_source_files_properties(
    ${QFN_BENCH_DIR}/experiments/hc_mix_fused_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_hc_mix_fused_bench PRIVATE
    gufo_qwen4exp)

  # Prefill MoE glue, plain-store kernel copies vs production (tools/qwen4exp/bench).
  # The copies compile with the production library's HIP flags.
  add_executable(qwen4exp_moe_glue_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/moe_glue_bench.hip)
  set_source_files_properties(
    ${QFN_BENCH_DIR}/moe_glue_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_moe_glue_bench PRIVATE
    gufo_qwen4exp)

  # Prefill HC combine + W8A8 HC down against the frozen plain-store combine
  # (tools/qwen4exp/bench), compiled with the production library's HIP flags.
  add_executable(qwen4exp_hc_prefill_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/hc_prefill_bench.hip)
  set_source_files_properties(
    ${QFN_BENCH_DIR}/hc_prefill_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_hc_prefill_bench PRIVATE
    gufo_qwen4exp)

  # ctypes loads a shared object, so compile the four production operands
  # with the module's position-independent settings.
  set(mtp_probe_kernels
    ${PROJECT_SOURCE_DIR}/src/models/qwen4exp/kernels/rocm/embed_norm.hip.cpp
    ${PROJECT_SOURCE_DIR}/src/models/qwen4exp/kernels/rocm/small_gemm.hip.cpp)
  set_source_files_properties(${mtp_probe_kernels} PROPERTIES LANGUAGE HIP)
  add_library(mtp_gufo_probe MODULE EXCLUDE_FROM_ALL
    ${PROJECT_SOURCE_DIR}/tools/exl3_quant/flash_next/native/mtp_gufo_probe.cpp
    ${PROJECT_SOURCE_DIR}/src/core/quant/exl3/format.cpp
    ${PROJECT_SOURCE_DIR}/src/core/quant/exl3/gemv.hip
    ${mtp_probe_kernels})
  target_link_libraries(mtp_gufo_probe PRIVATE gufo_qwen4exp)
  set_target_properties(mtp_gufo_probe PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)

  # These source-level experiments instantiate internal tile shapes.
  foreach(topic IN ITEMS moe_glue moe_combine routed_gemv prefill_tile_variants dense_decode_verify prefill_shapes)
    add_executable(qwen4exp_experiment_${topic} EXCLUDE_FROM_ALL
      ${QFN_BENCH_DIR}/experiments/${topic}_bench.hip)
    target_link_libraries(qwen4exp_experiment_${topic} PRIVATE gufo_qwen4exp)
  endforeach()

  foreach(topic IN ITEMS exl3_prefill exl3_wmma_threshold)
    add_executable(${topic}_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/bench/${topic}_bench.hip)
    target_link_libraries(${topic}_bench PRIVATE gufo_qwen4exp)
  endforeach()

  # EXL3 prefill GEMM ceiling screen (tools/qwen4exp/bench):
  # production launchers against no-decode/WMMA-only/decode-only/warp-
  # specialized variants, with numeric checks against the CPU projection.
  add_executable(qwen4exp_exl3_wmma_ceiling_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/exl3_wmma_ceiling_bench.hip)
  set_source_files_properties(
    ${QFN_BENCH_DIR}/exl3_wmma_ceiling_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_exl3_wmma_ceiling_bench PRIVATE
    gufo_qwen4exp)

  # FN-C item 9b: the chunked expert buckets against the route they replace
  # (tools/qwen4exp/bench/exl3_prefill_glue_bench.hip).
  add_executable(qwen4exp_exl3_prefill_glue_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/exl3_prefill_glue_bench.hip)
  set_source_files_properties(${QFN_BENCH_DIR}/exl3_prefill_glue_bench.hip
    PROPERTIES LANGUAGE HIP)
  target_link_libraries(qwen4exp_exl3_prefill_glue_bench PRIVATE
    gufo_qwen4exp)

  # One binary, cases by stage: decode (exl3_ops_test.cpp, main), prefill and
  # MTP, sharing exl3_ops_fixture.hpp.
  add_qwen4exp_test(exl3_ops gufo_qwen4exp_reference "hip;gpu;gfx1151;exl3")
  target_sources(qwen4exp_exl3_ops_test PRIVATE
    exl3_prefill_ops.cpp exl3_mtp_ops.cpp exl3_wide_ops.cpp)
  set_source_files_properties(exl3_ops_test.cpp exl3_prefill_ops.cpp
    exl3_mtp_ops.cpp exl3_wide_ops.cpp PROPERTIES LANGUAGE HIP)
  add_qwen4exp_test(exl3_moe_kernel gufo_qwen4exp "hip;gpu;gfx1151;exl3")
  set_source_files_properties(exl3_moe_kernel_test.cpp PROPERTIES LANGUAGE HIP)
  # Every codebook x rate through the expert kernels (synthetic banks).
  add_test(NAME qwen4exp.exl3_format_matrix
    COMMAND qwen4exp_exl3_moe_kernel_test --format-matrix)
  set_tests_properties(qwen4exp.exl3_format_matrix PROPERTIES
    LABELS "qwen4exp;hip;gpu;gfx1151;exl3")
  add_test(NAME qwen4exp.exl3_shared_invariance
    COMMAND qwen4exp_exl3_ops_test --shared-invariance-only)
  set_tests_properties(qwen4exp.exl3_shared_invariance PROPERTIES
    LABELS "qwen4exp;hip;gpu;gfx1151;exl3")
  add_qwen4exp_test(exl3_invariance gufo_qwen4exp "hip;gpu;gfx1151;exl3")
  set_source_files_properties(exl3_invariance_test.cpp PROPERTIES LANGUAGE HIP)
  foreach(name IN ITEMS mtp_ops blaslt_ops hc_mix_ops gdn_ops
      attention_ops attention_rows moe_epilogue_ops moe_ids_ops projection_ops routed_wmma_ops
      select_ops verification_sampling kvarn_ops qwen4_ops launcher_checks_ops
      glue_ops)
    add_qwen4exp_test(${name} gufo_qwen4exp "hip;gpu;gfx1151")
  endforeach()
  target_link_libraries(qwen4exp_gdn_ops_test PRIVATE gufo_qwen4exp_reference)
  target_link_libraries(qwen4exp_select_ops_test PRIVATE gufo_qwen4exp_reference)
  target_link_libraries(qwen4exp_projection_ops_test PRIVATE gufo_qwen4exp_reference)
  target_link_libraries(qwen4exp_qwen4_ops_test PRIVATE gufo_qwen4exp_reference)
  target_link_libraries(qwen4exp_attention_rows_test PRIVATE gufo_qwen4exp_reference)
  foreach(width IN ITEMS 6 8)
    add_test(NAME qwen4exp.kvarn_ops_k${width}v${width}
      COMMAND qwen4exp_kvarn_ops_test --k${width}v${width})
    set_tests_properties(qwen4exp.kvarn_ops_k${width}v${width} PROPERTIES
      LABELS "qwen4exp;hip;gpu;gfx1151")
  endforeach()
  add_test(NAME qwen4exp.mtp_kv
    COMMAND qwen4exp_attention_ops_test --mtp-kv)
  add_test(NAME qwen4exp.mtp_kv_group
    COMMAND qwen4exp_exl3_ops_test --mtp-kv-group)
  add_test(NAME qwen4exp.mtp_kv_executor
    COMMAND qwen4exp_exl3_ops_test --mtp-kv-executor)
  add_test(NAME qwen4exp.exl3_wide_verification
    COMMAND qwen4exp_exl3_ops_test --wide-verification)
  add_test(NAME qwen4exp.exl3_producer_rotation
    COMMAND qwen4exp_exl3_ops_test --producer-rotation)
  add_test(NAME qwen4exp.exl3_decode_side_branches
    COMMAND qwen4exp_exl3_ops_test --decode-side-branches)
  add_test(NAME qwen4exp.exl3_prefill_executor
    COMMAND qwen4exp_exl3_ops_test --prefill-experts-only)
  add_test(NAME qwen4exp.exl3_dense_prefill
    COMMAND qwen4exp_exl3_ops_test --dense-prefill-only)
  add_test(NAME qwen4exp.exl3_plain_prefill
    COMMAND qwen4exp_exl3_ops_test --plain-prefill-only)
  add_test(NAME qwen4exp.exl3_gdn_prefill
    COMMAND qwen4exp_exl3_ops_test --gdn-prefill-only)
  add_test(NAME qwen4exp.exl3_prefill_overlap
    COMMAND qwen4exp_exl3_ops_test --prefill-overlap-only)
  add_test(NAME qwen4exp.exl3_prefill_scratch
    COMMAND qwen4exp_exl3_ops_test --prefill-scratch-only)
  set_tests_properties(qwen4exp.exl3_prefill_scratch PROPERTIES
    LABELS "qwen4exp;cpu;exl3")
  add_test(NAME qwen4exp.hc_down_f16
    COMMAND qwen4exp_projection_ops_test --hc-down-f16)
  # Fused versus separate stable GDN route: see RunStableCase in gdn_ops_test.cpp.
  add_test(NAME qwen4exp.gdn_stable_route_quality
    COMMAND qwen4exp_gdn_ops_test --stable-route-quality)
  set_tests_properties(qwen4exp.mtp_kv qwen4exp.mtp_kv_group
    qwen4exp.mtp_kv_executor qwen4exp.exl3_wide_verification
    qwen4exp.hc_down_f16
    qwen4exp.gdn_stable_route_quality
    qwen4exp.exl3_producer_rotation
    qwen4exp.exl3_decode_side_branches
    qwen4exp.exl3_prefill_executor
    qwen4exp.exl3_dense_prefill
    qwen4exp.exl3_plain_prefill
    qwen4exp.exl3_gdn_prefill
    qwen4exp.exl3_prefill_overlap
    PROPERTIES LABELS "qwen4exp;hip;gpu;gfx1151;exl3")
  # The rope phase and RMS checks compare against the scalar CPU oracle.
  target_link_libraries(qwen4exp_attention_ops_test PRIVATE
    gufo_qwen4exp_reference)

  add_executable(qwen4exp_session_test EXCLUDE_FROM_ALL session_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_capture.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_frontier.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_lease.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_generation_scheduler.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/inference_backend.cpp)
  target_link_libraries(qwen4exp_session_test PRIVATE gufo_logging gufo_text_models gufo_qwen4exp gufo_cache_hip
    gufo_inkling2_runner hip::host)
  add_executable(qwen4exp_snapshot_test EXCLUDE_FROM_ALL snapshot_test.cpp
    device_headroom_fault.cpp)
  target_link_libraries(qwen4exp_snapshot_test PRIVATE
    gufo_qwen4exp ${CMAKE_DL_LIBS})
  add_executable(qwen4exp_continuation_adapter_test EXCLUDE_FROM_ALL
    continuation_adapter_test.cpp reset_submission_fault.cpp)
  target_link_libraries(qwen4exp_continuation_adapter_test PRIVATE
    gufo_qwen4exp ${CMAKE_DL_LIBS})
  add_executable(qwen4exp_continuation_probe EXCLUDE_FROM_ALL
    continuation_probe.cpp)
  target_link_libraries(qwen4exp_continuation_probe PRIVATE
    gufo_qwen4exp)
  # KVarN K0 accuracy study; needs the model.
  add_executable(qwen4exp_kvarn_k0_probe EXCLUDE_FROM_ALL kvarn_k0_probe.cpp)
  target_link_libraries(qwen4exp_kvarn_k0_probe PRIVATE
    gufo_qwen4exp_reference)
  # DFlash-2 on the Qwen4 target: draft forward against the scalar reference,
  # greedy DFlash equal to greedy AR, a mixed batch (session_test's way:
  # --model TARGET.gguf --dflash-model DRAFTER).
  add_executable(qwen4exp_dflash_test EXCLUDE_FROM_ALL dflash_test.cpp)
  target_link_libraries(qwen4exp_dflash_test PRIVATE gufo_qwen4exp hip::host)
  # Per-session LoRA on a real artifact: synthetic adapters per target kind
  # against the scalar reference with merged weights, mixed batches, the
  # no-adapter path (--model MODEL [--draft mtp|dflash PATH]).
  add_executable(qwen4exp_lora_model_test EXCLUDE_FROM_ALL lora_model_test.cpp)
  target_link_libraries(qwen4exp_lora_model_test PRIVATE
    gufo_qwen4exp_reference hip::host)
  add_custom_target(qwen4exp_model_tests
    DEPENDS qwen4exp_session_test qwen4exp_snapshot_test
      qwen4exp_continuation_adapter_test qwen4exp_dflash_test
      qwen4exp_lora_model_test)

  add_executable(qwen4exp_dense_gemm_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/dense_gemm_bench.cpp)
  target_link_libraries(qwen4exp_dense_gemm_bench PRIVATE
    gufo_qwen4exp_reference gufo_qwen4exp hip::host)

  add_executable(qwen4exp_attn_bench EXCLUDE_FROM_ALL ${QFN_BENCH_DIR}/attn_bench.cpp)
  target_link_libraries(qwen4exp_attn_bench PRIVATE
    gufo_qwen4exp_reference gufo_qwen4exp hip::host)

  add_executable(qwen4exp_decode_attn_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/decode_attn_bench.cpp)
  target_link_libraries(qwen4exp_decode_attn_bench PRIVATE
    gufo_qwen4exp hip::host)

  add_executable(qwen4exp_overlap_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/overlap_bench.cpp)
  target_link_libraries(qwen4exp_overlap_bench PRIVATE
    gufo_qwen4exp hip::host)

  add_executable(qwen4exp_f16_gemm_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/f16_gemm_bench.cpp)
  target_link_libraries(qwen4exp_f16_gemm_bench PRIVATE
    gufo_qwen4exp hip::host roc::hipblaslt)

  add_executable(qwen4exp_gdn_prefill_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/gdn_prefill_bench.cpp)
  target_link_libraries(qwen4exp_gdn_prefill_bench PRIVATE
    gufo_qwen4exp_reference gufo_qwen4exp hip::host)

  add_executable(qwen4exp_routed_gemm_bench EXCLUDE_FROM_ALL
    ${QFN_BENCH_DIR}/routed_gemm_bench.cpp)
  target_link_libraries(qwen4exp_routed_gemm_bench PRIVATE
    gufo_qwen4exp hip::host)

  add_executable(qwen4exp_gpu_probe EXCLUDE_FROM_ALL gpu_probe.cpp
    mtp_audit.cpp mtp_trace.cpp)
  target_link_libraries(qwen4exp_gpu_probe PRIVATE
    gufo_qwen4exp_reference)
endif()
