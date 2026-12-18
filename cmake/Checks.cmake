# Hosted CPU regression suite. Other tests remain available through CTest and
# explicit targets; adding a model oracle must not make every PR expensive.
set(gufo_pr_targets
  openai_chat_test
  cache_adapter_test
  cache_adapter_lifecycle_test
  cache_ledger_test
  cache_checkpoint_test
  cache_prefix_index_test
  cache_slot_test
  cache_disk_test
  cache_disk_publication_test
  cache_streaming_test
  cache_tiered_test
  arg_parser_test json_test json_constraint_test tool_dialect_test
  gguf_identity_test
  lora_adapter_test session_adaptation_test
  kv_block_layout_test launch_plan_test
  scratch_arena_test
  heap_placement_test
  platform_publish_test platform_prefault_test platform_mapped_file_test
  platform_fs_test
  logit_sampler_test ggml_dequant_test
  quote_tracker_test loop_detector_test logprobs_test sampling_test han_script_test
  logit_bias_test logit_bias_request_test
  http_server_signals_test trace_test
  audio_websocket_test
  text_generation_scheduler_test
  component_text_cache_test text_model_runner_test
  prompt_cli_test eval_http_client_test
)
set(gufo_pr_tests ${gufo_pr_targets} ${gufo_model_pr_tests})
list(APPEND gufo_pr_targets ${gufo_model_pr_targets})
list(APPEND gufo_pr_tests
  gufo_version gufo_help serve_cli_test eval_http_test functional_runner_test
  cache_workloads_test cache_disk_faults_test
  cache_boundary_test model_packages_check
  kernel_resources_parser_test check_docs_test check_pr_title_test
  pinned_rocm101_test exl3_quant_tools_test)
if (WIN32)
  # Linux-only hosted suites: RLIMIT_FSIZE and fork()-based tests, the
  # dup2/mmap/socket fixture tests,
  # the cache tests that fork or wrap libc symbols, and the 1,250-chunk
  # per-file fsync stress in component_text_cache_test, and the Flash-Next
  # serving supervisor (fcntl, /sys paths).
  set(gufo_pr_linux_only
    gguf_identity_test lora_adapter_test platform_publish_test
    platform_prefault_test trace_test http_server_signals_test
    audio_websocket_test
    component_text_cache_test eval_http_client_test cache_disk_faults_test
    cache_boundary_test cache_adapter_test cache_slot_test cache_disk_test
    cache_streaming_test cache_tiered_test cache_disk_publication_test)
  list(REMOVE_ITEM gufo_pr_targets ${gufo_pr_linux_only})
  list(REMOVE_ITEM gufo_pr_tests ${gufo_pr_linux_only})
endif()

list(JOIN gufo_pr_tests "|" gufo_pr_pattern)
add_custom_target(check-pr
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --no-tests=error
    --timeout 60 -R "^(${gufo_pr_pattern})$"
  DEPENDS gufo ${gufo_pr_targets}
    $<$<NOT:$<BOOL:${WIN32}>>:cache_disk_faults>
    $<$<NOT:$<BOOL:${WIN32}>>:cache_disk_faults_writer>
  USES_TERMINAL VERBATIM)
