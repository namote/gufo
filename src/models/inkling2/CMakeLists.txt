# Inkling 2 Mini (inkling2_loop). Imported from upstream Gufo's extension
# (src/models/inkling2/extension.cmake); this fork builds it in tree and the
# server selects it by GGUF architecture. See plan/inkling2/I2-DESIGN.md.

# Host-only: configuration, probe, weight table and the text front-end
# (tokenizer, chat template, tool dialect). No HIP, so probes and the text
# tests run on machines without a GPU.
add_library(gufo_inkling2 STATIC
  config.cpp
  weights.cpp
  probe.cpp
  text/chat_template.cpp
  text/gguf_meta.cpp
  text/json.cpp
  text/pretokenizer.cpp
  text/tokenizer.cpp
  text/tool_dialect.cpp
  text/unicode.cpp
  text/unicode_tables.cpp)
target_include_directories(gufo_inkling2 PUBLIC
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(gufo_inkling2 PUBLIC gufo_core)

if (ENGINE_ENABLE_HIP)
  # Engine, cache adapter, DSpark drafter and vision encoder, with the
  # extension session-state allocator (src/ext).
  add_library(gufo_inkling2_hip STATIC
    engine.cpp
    state_layout.cpp
    cache_adapter.cpp
    dspark.cpp
    vision/vision_image.cpp
    vision/mmproj_gguf.cpp
    hip/kernels.hip
    hip/fast.hip
    hip/dspark.hip
    vision/vision_encoder.hip
    ${PROJECT_SOURCE_DIR}/src/ext/state_declaration.cpp
    ${PROJECT_SOURCE_DIR}/src/ext/session_state.cpp)
  target_compile_options(gufo_inkling2_hip PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3;-Wno-unused-command-line-argument>)
  target_include_directories(gufo_inkling2_hip PUBLIC
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/include)
  target_link_libraries(gufo_inkling2_hip PUBLIC
    gufo_inkling2 gufo_core gufo_cache gufo_cache_hip hip::host)

  # The text runner on the server's TextModelRunner contract. Its base
  # class and pool live in the gufo executable, so only gufo links it.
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

  add_executable(inkling2_framing_test tests/framing_test.cpp)
  target_link_libraries(inkling2_framing_test PRIVATE gufo_inkling2)
  # The runner descriptor against the server's pool validation and a
  # component-cache fake (the serving sources, as component_text_cache_test).
  add_executable(inkling2_descriptor_test
    tests/descriptor_test.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/component_text_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_cache.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/continuation_disk_store.cpp
    ${PROJECT_SOURCE_DIR}/src/cli/serve/text_model_runner.cpp)
  target_link_libraries(inkling2_descriptor_test PRIVATE gufo_cache_fake
    gufo_core gufo_logging)
  target_include_directories(inkling2_descriptor_test PRIVATE
    ${PROJECT_SOURCE_DIR})

  add_test(NAME inkling2.framing COMMAND inkling2_framing_test)
  add_test(NAME inkling2.descriptor COMMAND inkling2_descriptor_test)
  add_test(NAME inkling2.probe COMMAND inkling2_probe_test)
  add_test(NAME inkling2.policy COMMAND inkling2_policy_test)
  add_test(NAME inkling2.text COMMAND inkling2_text_test)
  add_test(NAME inkling2.weights COMMAND inkling2_weights_test)
  set_tests_properties(inkling2.probe inkling2.policy inkling2.text
    inkling2.weights inkling2.framing inkling2.descriptor PROPERTIES LABELS "inkling2;cpu" SKIP_RETURN_CODE 77)

  if (ENGINE_ENABLE_HIP)
    # GPU tools: they need the model files and a device, so they are built
    # but not registered with CTest (run them in the combined pass).
    add_executable(inkling2_oracle tests/oracle/oracle.cpp)
    target_link_libraries(inkling2_oracle PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_bench tests/bench/bench.cpp)
    target_link_libraries(inkling2_bench PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_vision_bench tests/bench/vision_bench.cpp)
    target_link_libraries(inkling2_vision_bench PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_spec_test tests/spec/spec_test.cpp)
    target_link_libraries(inkling2_spec_test PRIVATE gufo_inkling2_hip)
    add_executable(inkling2_cache_test tests/cache/cache_test.cpp)
    target_link_libraries(inkling2_cache_test PRIVATE gufo_inkling2_hip)
  endif()
endif()
