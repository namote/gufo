add_subdirectory(tests/models/qwen)
add_subdirectory(tests/models/qwen27b)

add_executable(exact_token_test tests/quality/exact_token_test.cpp)
target_link_libraries(exact_token_test PRIVATE gufo_qwen)
add_test(NAME exact_token_test COMMAND exact_token_test)
set_tests_properties(exact_token_test PROPERTIES LABELS "cpu;quality;tokens")

if(ENGINE_ENABLE_HIP)
  add_executable(chat_template_hf_token_golden_test
    tests/models/chat_template_hf_token_golden_test.cpp)
  target_link_libraries(chat_template_hf_token_golden_test PRIVATE gufo_qwen)
  target_compile_definitions(chat_template_hf_token_golden_test PRIVATE
    GUFO_CHAT_TEMPLATE_HF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")
  add_test(NAME chat_template_hf_token_golden_test
    COMMAND chat_template_hf_token_golden_test)
  set_tests_properties(chat_template_hf_token_golden_test PROPERTIES
    LABELS "gpu;hip;tokenization;chat_template;qwen;external-model"
    SKIP_RETURN_CODE 77)
endif()

add_test(NAME speculative_corpus_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/speculative_corpus_test.py)
set_tests_properties(speculative_corpus_test PROPERTIES
  LABELS "cpu;tools;benchmarks;speculative;qwen")

# the prefetch fixture uses mkstemp and mmap
if (NOT WIN32)
add_executable(gguf_reader_test tests/core/gguf_reader_test.cpp)
target_link_libraries(gguf_reader_test PRIVATE gufo_qwen)

add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
set_tests_properties(gguf_reader_test PROPERTIES LABELS "cpu;core;gguf;model_config")
endif()

if (ENGINE_ENABLE_HIP)
  add_executable(persistent_deltanet_test
    tests/kernels/persistent_deltanet_test.cpp)
  target_link_libraries(persistent_deltanet_test PRIVATE gufo_qwen hip::host)
  add_test(NAME persistent_deltanet_test COMMAND persistent_deltanet_test)
  set_tests_properties(persistent_deltanet_test PROPERTIES
    LABELS "hip;gpu;kernels;deltanet;speculative")
endif()

add_executable(kv_cache_type_test tests/cli/kv_cache_type_test.cpp)
target_link_libraries(kv_cache_type_test PRIVATE gufo_text_models)
add_test(NAME kv_cache_type_test COMMAND kv_cache_type_test)
set_tests_properties(kv_cache_type_test PROPERTIES LABELS "cpu;cli;kv")

gufo_hosted_model_tests(qwen_tokenizer_test qwen_chat_template_test qwen_chat_template_qwen4_test
  qwen27b_continuation_layout_test qwen27b_launch_plan_test kv_cache_type_test)
if (NOT WIN32)
  gufo_hosted_model_tests(gguf_reader_test)
endif()
