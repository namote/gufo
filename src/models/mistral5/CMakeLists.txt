# Mistral 5 Nano (NemoChonk) model package: params.json config, weight map,
# chat framing and checkpoint recognition.
add_library(gufo_mistral5 STATIC
  artifact.cpp
  chat_template.cpp
  image.cpp
  checkpoint_weights.cpp
  continuation.cpp
  native_checkpoint.cpp
  config.cpp
  weight_map.cpp
  runtime/plan.cpp)
target_include_directories(gufo_mistral5 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_mistral5 PUBLIC gufo_core)

# The F32 CPU reference (accuracy oracle) is built only by the validation
# targets that link it. It decodes every weight row on the fly, so it keeps
# -O2 in every configuration.
add_library(gufo_mistral5_reference STATIC EXCLUDE_FROM_ALL
  reference_ops.cpp reference.cpp reference_vision.cpp)
target_link_libraries(gufo_mistral5_reference PUBLIC
  gufo_mistral5 Threads::Threads)
set_source_files_properties(reference_ops.cpp reference.cpp reference_vision.cpp
  PROPERTIES COMPILE_OPTIONS "-O2")

# The device-resident model and its passes over the shared kernels, which
# gufo_core compiles.
if (ENGINE_ENABLE_HIP)
  target_sources(gufo_mistral5 PRIVATE runtime/executor.cpp runtime/vision.hip
    continuation_adapter.cpp)
  target_link_libraries(gufo_mistral5 PUBLIC hip::host)
endif()

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_text_models PRIVATE text_factory.cpp)
endif()
