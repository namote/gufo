# CPU checks of the Mistral 5 package. checkpoint_test and
# reference_model_test read the real checkpoint named by GUFO_MISTRAL5_MODEL
# and skip (77) without it.
add_custom_target(mistral5_tests)

function(add_mistral5_test name library labels)
  set(target mistral5_${name}_test)
  add_executable(${target} ${name}_test.cpp)
  target_link_libraries(${target} PRIVATE ${library})
  target_compile_definitions(${target} PRIVATE
    MISTRAL5_PARAMS_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/params.json")
  add_test(NAME mistral5.${name} COMMAND ${target})
  set_tests_properties(mistral5.${name} PROPERTIES
    LABELS "mistral5;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(mistral5_tests ${target})
endfunction()

add_mistral5_test(config gufo_mistral5 "cpu")
add_mistral5_test(weight_map gufo_mistral5 "cpu")
add_mistral5_test(artifact gufo_mistral5 "cpu")
add_mistral5_test(chat_template gufo_mistral5 "cpu;tokenizer")
add_mistral5_test(checkpoint gufo_mistral5 "cpu;external-model")
add_mistral5_test(runtime_plan gufo_mistral5 "cpu")
add_mistral5_test(mtp_cycle gufo_mistral5 "cpu")
add_mistral5_test(continuation gufo_mistral5 "cpu")
# The F32 reference: operators against hand-computed cases, and a few tokens
# of the real checkpoint.
add_mistral5_test(reference_ops gufo_mistral5_reference "cpu")
add_mistral5_test(reference_model gufo_mistral5_reference
  "cpu;external-model")
set_source_files_properties(reference_model_test.cpp PROPERTIES
  COMPILE_OPTIONS "-O2")

# Token-id probe of the reference: per-position top logits, continuation
# NLL, logits/hidden dumps for device comparisons.
add_executable(mistral5_reference_probe EXCLUDE_FROM_ALL reference_probe.cpp)
target_link_libraries(mistral5_reference_probe PRIVATE
  gufo_mistral5_reference)

# Token-id probe of the device executor: the reference probe's dumps, from
# passes of --rows rows (decode rows or prompt chunks). Runs on the GPU.
if (ENGINE_ENABLE_HIP)
  add_executable(mistral5_device_probe EXCLUDE_FROM_ALL device_probe.cpp)
  target_link_libraries(mistral5_device_probe PRIVATE gufo_mistral5 gufo_text_models)
  add_mistral5_test(vision_gpu gufo_mistral5_reference
    "hip;gpu;gfx1151;external-model")
  # Greedy MTP decoding equals autoregressive decoding on the device.
  add_mistral5_test(mtp_greedy gufo_mistral5 "hip;gpu;gfx1151;external-model")
  # Capture, restore, fork and prefix reuse through the cache adapter equal
  # straight runs, with and without MTP.
  add_mistral5_test(continuation_gpu gufo_mistral5
    "hip;gpu;gfx1151;external-model")
endif()
