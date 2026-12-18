# CPU checks of the Mistral 5 package. checkpoint_test reads the real
# checkpoint named by GUFO_MISTRAL5_MODEL and skips (77) without it.
add_custom_target(mistral5_tests)

function(add_mistral5_test name labels)
  set(target mistral5_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE gufo_mistral5)
  target_compile_definitions(${target} PRIVATE
    MISTRAL5_PARAMS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/params.json")
  add_test(NAME mistral5.${name} COMMAND ${target})
  set_tests_properties(mistral5.${name} PROPERTIES
    LABELS "mistral5;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(mistral5_tests ${target})
endfunction()

add_mistral5_test(config "cpu")
add_mistral5_test(weight_map "cpu")
add_mistral5_test(artifact "cpu")
add_mistral5_test(checkpoint "cpu;external-model")
