add_executable(openai_chat_test
  tests/cli/openai_chat_test.cpp
  src/cli/serve/openai_chat.cpp
)
target_link_libraries(openai_chat_test PRIVATE gufo_text_models)
add_test(NAME openai_chat_test COMMAND openai_chat_test)
set_tests_properties(openai_chat_test PROPERTIES
  LABELS "cpu;server;api;openai;streaming;tools")

gufo_hosted_model_tests(openai_chat_test inkling2_launch_plan_test)
