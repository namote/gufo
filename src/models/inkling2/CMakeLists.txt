# Inkling 2 Mini (inkling2_loop). Imported from upstream Gufo's extension
# (src/models/inkling2/extension.cmake); this fork builds it in tree and the
# server selects it by GGUF architecture.

# Host-only tool call dialect for the server's HTTP layer.
add_library(gufo_inkling2_dialect STATIC text/tool_dialect.cpp stream_dialect.cpp)
target_include_directories(gufo_inkling2_dialect PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_inkling2_dialect PUBLIC gufo_core)

# Host-only: configuration, probe, weight table, the cache component layout
# and the text front-end (tokenizer, chat template, tool dialect). No HIP, so
# probes, the text tests and the cache tests run on machines without a GPU.
add_library(gufo_inkling2 STATIC
  adaptation.cpp
  config.cpp
  dspark_layout.cpp
  session_rows.cpp
  state_budget.cpp
  state_layout.cpp
  weights.cpp
  probe.cpp
  text/chat_template.cpp
  text/gguf_meta.cpp
  text/pretokenizer.cpp
  text/tokenizer.cpp
  text/unicode.cpp
  text/unicode_tables.cpp
  # The host logic of the extension session-state memory (demand-mapped
  # pages, ledger, park); its HIP backend is in gufo_inkling2_hip.
  ${PROJECT_SOURCE_DIR}/src/ext/state_declaration.cpp
  ${PROJECT_SOURCE_DIR}/src/ext/session_state.cpp)
target_include_directories(gufo_inkling2 PUBLIC
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(gufo_inkling2 PUBLIC gufo_core gufo_inkling2_dialect)

if (ENGINE_ENABLE_HIP)
  # Engine, cache adapter, DSpark drafter and vision encoder, with the
  # extension session-state allocator (src/ext).
  add_library(gufo_inkling2_hip STATIC
    engine.cpp
    state_access.cpp
    cache_adapter.cpp
    dspark.cpp
    vision/vision_image.cpp
    vision/mmproj_gguf.cpp
    hip/kernels.hip
    hip/fast.hip
    hip/fast_bf16.hip
    hip/prefill_bf16.hip
    hip/dspark.hip
    hip/kvarn.hip
    vision/vision_encoder.hip
    ${PROJECT_SOURCE_DIR}/src/ext/session_state_hip.cpp)
  target_compile_options(gufo_inkling2_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
  target_include_directories(gufo_inkling2_hip PUBLIC
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(gufo_inkling2_hip PUBLIC
    gufo_inkling2 gufo_core gufo_cache gufo_cache_hip hip::host)

  # The text runner on the server's TextModelRunner contract. Its base
  # class and pool live in the serving sources, so only the targets that
  # compile them (gufo and the serving tests) link it.
  add_library(gufo_inkling2_runner STATIC runner.cpp)
  target_link_libraries(gufo_inkling2_runner PUBLIC gufo_inkling2_hip)
endif()

# Install model-owned license material.
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/LICENSE.inkling2"
  DESTINATION share/licenses/gufo/third-party)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY.md"
  DESTINATION share/licenses/gufo/third-party
  RENAME inkling2-THIRD_PARTY.md)

if (BUILD_TESTING)
  add_executable(inkling2_launch_plan_test tests/launch_plan_test.cpp)
  target_link_libraries(inkling2_launch_plan_test PRIVATE gufo_inkling2)
  add_test(NAME inkling2_launch_plan_test COMMAND inkling2_launch_plan_test)
  set_tests_properties(inkling2_launch_plan_test PROPERTIES LABELS "cpu;inkling2;plan")

  # CPU tests.
  add_executable(inkling2_probe_test tests/probe_test.cpp)
  target_link_libraries(inkling2_probe_test PRIVATE gufo_inkling2)
  add_executable(inkling2_text_test tests/text/text_tests.cpp)
  target_link_libraries(inkling2_text_test PRIVATE gufo_inkling2)
  target_compile_definitions(inkling2_text_test PRIVATE
    INKLING2_TEXT_GOLDENS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/text/goldens")
  add_executable(inkling2_policy_test tests/spec/policy_test.cpp)
  target_link_libraries(inkling2_policy_test PRIVATE gufo_inkling2)
  # Reads the GGUFs given on its command line; without one it skips.
  add_executable(inkling2_weights_test tests/weights_test.cpp)
  target_link_libraries(inkling2_weights_test PRIVATE gufo_inkling2)

  # Typical acceptance of DSpark proposals: rule, guards, exactness when off.
  add_executable(inkling2_typical_test tests/typical_test.cpp)
  target_link_libraries(inkling2_typical_test PRIVATE gufo_inkling2)

  # Decode-path plan, BF16 tile plan and DSpark layout checks (host-only).
  add_executable(inkling2_plan_test tests/plan_test.cpp)
  target_link_libraries(inkling2_plan_test PRIVATE gufo_inkling2)

  # KVarN geometry, passes, plane rows, layout, option names and encode /
  # decode against the CPU oracle.
  add_executable(inkling2_kvarn_test tests/kvarn_test.cpp)
  target_link_libraries(inkling2_kvarn_test PRIVATE gufo_inkling2
    gufo_text_models)
  target_include_directories(inkling2_kvarn_test PRIVATE ${PROJECT_SOURCE_DIR})

  # The LoRA AdaptationSchema: names, geometry, hooks, PEFT paths.
  add_executable(inkling2_lora_schema_test tests/lora_schema_test.cpp)
  target_link_libraries(inkling2_lora_schema_test PRIVATE gufo_inkling2)
  add_test(NAME inkling2.lora_schema COMMAND inkling2_lora_schema_test)

  add_executable(inkling2_framing_test tests/framing_test.cpp)
  target_link_libraries(inkling2_framing_test PRIVATE gufo_inkling2)
  # The runner descriptor against the server's pool validation and a
  # component-cache fake (the serving sources, as component_text_cache_test).
  add_executable(inkling2_descriptor_test
    tests/descriptor_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_capture.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_frontier.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_lease.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp)
  target_link_libraries(inkling2_descriptor_test PRIVATE gufo_cache_fake
    gufo_core gufo_logging)
  target_include_directories(inkling2_descriptor_test PRIVATE
    ${PROJECT_SOURCE_DIR})

  # The real cache adapter and component layout over a host-memory engine
  # (tests/cache/fake_engine.cpp, linked instead of engine.cpp and
  # state_access.cpp) on the serving cache: checkpoints, branch points,
  # rewind points, idle release and disk.
  add_executable(inkling2_cache_tree_test
    tests/cache/cache_tree_test.cpp
    tests/cache/fake_engine.cpp
    tests/cache/memfd_pages.cpp
    cache_adapter.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_capture.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_frontier.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache_lease.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp)
  target_link_libraries(inkling2_cache_tree_test PRIVATE gufo_inkling2
    gufo_cache_fake gufo_core gufo_logging)
  target_include_directories(inkling2_cache_tree_test PRIVATE
    ${PROJECT_SOURCE_DIR})

  # Demand-mapped session state on a memfd page backend (real second
  # mappings): ledger, floor, retention, copy-on-write, restore staging.
  add_executable(inkling2_state_memory_test
    tests/cache/state_memory_test.cpp
    tests/cache/memfd_pages.cpp)
  target_link_libraries(inkling2_state_memory_test PRIVATE gufo_inkling2)

  add_test(NAME inkling2.cache_tree COMMAND inkling2_cache_tree_test)
  add_test(NAME inkling2.state_memory COMMAND inkling2_state_memory_test)
  add_test(NAME inkling2.framing COMMAND inkling2_framing_test)
  add_test(NAME inkling2.kvarn COMMAND inkling2_kvarn_test)
  add_test(NAME inkling2.descriptor COMMAND inkling2_descriptor_test)
  add_test(NAME inkling2.probe COMMAND inkling2_probe_test)
  add_test(NAME inkling2.plan COMMAND inkling2_plan_test)
  add_test(NAME inkling2.policy COMMAND inkling2_policy_test)
  add_test(NAME inkling2.typical COMMAND inkling2_typical_test)
  add_test(NAME inkling2.text COMMAND inkling2_text_test)
  add_test(NAME inkling2.weights COMMAND inkling2_weights_test)
  set_tests_properties(inkling2.probe inkling2.plan inkling2.policy inkling2.text
    inkling2.weights inkling2.framing inkling2.descriptor inkling2.cache_tree
    inkling2.state_memory inkling2.kvarn inkling2.typical inkling2.lora_schema
    PROPERTIES LABELS "inkling2;cpu" SKIP_RETURN_CODE 77)

  if (ENGINE_ENABLE_HIP)
    # GPU tools: they need the model files and a device, so they are built
    # but not registered with CTest (run them in the combined pass).
    add_executable(inkling2_oracle tests/oracle/oracle.cpp)
    target_link_libraries(inkling2_oracle PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_bench tests/bench/bench.cpp)
    target_link_libraries(inkling2_bench PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_vision_bench tests/bench/vision_bench.cpp)
    target_link_libraries(inkling2_vision_bench PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_sampling_test tests/spec/sampling_test.cpp)
    target_link_libraries(inkling2_sampling_test PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_spec_test tests/spec/spec_test.cpp)
    target_link_libraries(inkling2_spec_test PRIVATE gufo_inkling2_hip)
    # Per-session LoRA against merged-weight engines, mixed batches,
    # stacking and the DSpark head delta (a model and --scratch space).
    add_executable(inkling2_lora_model_test tests/lora/lora_model_test.cpp)
    target_link_libraries(inkling2_lora_model_test PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_cache_test tests/cache/cache_test.cpp)
    target_link_libraries(inkling2_cache_test PRIVATE gufo_inkling2_hip)
    # The BF16 kernels and the generic kernels against CPU products (random data,
    # no model file).
    add_executable(inkling2_q8_ops_test
      ${PROJECT_SOURCE_DIR}/tests/models/inkling2/q8_ops_test.cpp)
    target_link_libraries(inkling2_q8_ops_test PRIVATE gufo_inkling2_hip)
    add_test(NAME inkling2.q8_ops COMMAND inkling2_q8_ops_test)
    set_tests_properties(inkling2.q8_ops PROPERTIES LABELS "gpu;inkling2;quant")
    add_executable(inkling2_nvfp4_moe_bench EXCLUDE_FROM_ALL
      ${PROJECT_SOURCE_DIR}/tools/bench/inkling2_nvfp4_moe_bench.hip)
    target_link_libraries(inkling2_nvfp4_moe_bench PRIVATE gufo_core)
    add_executable(inkling2_bf16_test tests/bf16/bf16_test.cpp)
    target_link_libraries(inkling2_bf16_test PRIVATE gufo_inkling2_hip)
    # The KVarN kernels against the host encoder and a double-precision
    # attention reference (random data, no model file; I5-DESIGN.md §9).
    add_executable(inkling2_kvarn_ops_test tests/kvarn/kvarn_ops_test.cpp)
    target_link_libraries(inkling2_kvarn_ops_test PRIVATE gufo_inkling2_hip)
    target_include_directories(inkling2_kvarn_ops_test PRIVATE
      ${PROJECT_SOURCE_DIR})
  endif()
endif()
