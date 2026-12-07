add_subdirectory(tests/models/qwen4exp)

add_executable(collection_jobs_test tests/cli/collection_jobs_test.cpp)
target_link_libraries(collection_jobs_test PRIVATE gufo_http gufo_qwen4exp)
add_test(NAME collection_jobs_test COMMAND collection_jobs_test)
set_tests_properties(collection_jobs_test PROPERTIES
  LABELS "cpu;server;abliteration;queue;cancellation" TIMEOUT 60)

add_executable(http_server_test tests/cli/http_server_test.cpp)
target_link_libraries(http_server_test PRIVATE gufo_http gufo_qwen4exp)
add_test(NAME http_server_test COMMAND http_server_test)
set_tests_properties(http_server_test PROPERTIES LABELS "cpu;server;http" TIMEOUT 30)

# R5 coding-set evaluation tools (tools/qwen4exp/coding_eval): code
# extraction, the test harness on our own snippets, scoring and the request
# contract; no Docker or server. Standard library only, POSIX process groups.
if (NOT WIN32)
add_test(NAME flash_next_coding_eval_test
  COMMAND ${Python3_EXECUTABLE} -B -m unittest discover
    -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen4exp/coding_eval -p "test_*.py")
set_tests_properties(flash_next_coding_eval_test PROPERTIES LABELS "cpu;tools" TIMEOUT 60)
endif()

add_executable(bench_cli_test
  tests/cli/bench_test.cpp
)
target_link_libraries(bench_cli_test PRIVATE gufo_llm_cli)

add_test(NAME bench_cli_test COMMAND bench_cli_test)
set_tests_properties(bench_cli_test PROPERTIES LABELS "cpu;server;cli")

if (TARGET gufo_inkling2)
  add_executable(speculative_verification_test tests/core/test_speculative_verification.cpp)
  target_link_libraries(speculative_verification_test PRIVATE gufo_verification)
  add_test(NAME speculative_verification_test COMMAND speculative_verification_test)
  set_tests_properties(speculative_verification_test PROPERTIES LABELS "cpu;speculative")
endif()

gufo_hosted_model_tests(collection_jobs_test bench_cli_test)
if (NOT WIN32)
  gufo_hosted_model_tests(http_server_test)
endif()
foreach(test config mtp_sampling rope_scaling hc_mode continuation_layout
             activation_collection weights route_policy host_reencode)
  list(APPEND gufo_model_pr_targets qwen4exp_${test}_test)
  list(APPEND gufo_model_pr_tests "qwen4exp\\.${test}")
endforeach()

if (NOT WIN32)
  # Flash-Next serving supervisor (tools/serving/flash_next): fence parsing,
  # host classification, journal deltas and the installer; standard library only.
  add_test(NAME flash_next_serving_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/serving/flash_next -p "test_*.py")
  set_tests_properties(flash_next_serving_test PROPERTIES LABELS "cpu;tools" TIMEOUT 30)
  list(APPEND gufo_model_pr_tests flash_next_serving_test)
endif()
