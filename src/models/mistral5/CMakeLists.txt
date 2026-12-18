# Mistral 5 Nano (NemoChonk) model package: params.json config, weight map
# and checkpoint recognition.
add_library(gufo_mistral5 STATIC
  artifact.cpp
  native_checkpoint.cpp
  config.cpp
  weight_map.cpp)
target_include_directories(gufo_mistral5 PUBLIC ${PROJECT_SOURCE_DIR})
target_link_libraries(gufo_mistral5 PUBLIC gufo_core)
