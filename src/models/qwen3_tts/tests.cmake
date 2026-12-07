add_test(NAME gufo_serve_tts_help COMMAND gufo serve tts --help)
set_tests_properties(gufo_serve_tts_help PROPERTIES
  LABELS "cpu;server;cli;qwen3-tts")

add_executable(qwen3_tts_loader_test
  tests/models/qwen3_tts/loader_test.cpp)
target_link_libraries(qwen3_tts_loader_test PRIVATE gufo_qwen3_tts)
add_test(NAME qwen3_tts_loader_test COMMAND qwen3_tts_loader_test)
set_tests_properties(qwen3_tts_loader_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;loader;safetensors"
  SKIP_RETURN_CODE 77)

add_executable(qwen3_tts_audio_api_test
  tests/models/qwen3_tts/audio_api_test.cpp
  src/cli/serve/audio_tts_api.cpp
  src/cli/serve/tts_service.cpp)
target_link_libraries(qwen3_tts_audio_api_test PRIVATE gufo_media_models)
add_test(NAME qwen3_tts_audio_api_test COMMAND qwen3_tts_audio_api_test)
set_tests_properties(qwen3_tts_audio_api_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;server;api;audio;quality")

add_executable(qwen3_tts_audio_test
  tests/models/qwen3_tts/audio_test.cpp)
target_link_libraries(qwen3_tts_audio_test PRIVATE gufo_qwen3_tts)
add_test(NAME qwen3_tts_audio_test COMMAND qwen3_tts_audio_test)
set_tests_properties(qwen3_tts_audio_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;audio;quality;resampling")

add_executable(qwen3_tts_config_test
  tests/models/qwen3_tts/config_test.cpp)
target_link_libraries(qwen3_tts_config_test PRIVATE gufo_qwen3_tts)
add_test(NAME qwen3_tts_config_test COMMAND qwen3_tts_config_test)

add_executable(qwen3_tts_tokenizer_test
  tests/models/qwen3_tts/tokenizer_test.cpp)
target_link_libraries(qwen3_tts_tokenizer_test PRIVATE gufo_qwen3_tts)
add_test(NAME qwen3_tts_tokenizer_test COMMAND qwen3_tts_tokenizer_test)
set_tests_properties(qwen3_tts_tokenizer_test PROPERTIES
  SKIP_RETURN_CODE 77)
set_tests_properties(qwen3_tts_config_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;config;quality")

add_executable(qwen3_tts_prompt_test
  tests/models/qwen3_tts/prompt_test.cpp)
target_link_libraries(qwen3_tts_prompt_test PRIVATE gufo_qwen3_tts)
add_test(NAME qwen3_tts_prompt_test COMMAND qwen3_tts_prompt_test)
set_tests_properties(qwen3_tts_prompt_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;prompt;quality;exact")

add_test(NAME qwen3_tts_reference_artifacts_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference/verify_artifacts.py
    --contract
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/models/qwen3_tts/reference_contract.json
    --artifacts
    ${CMAKE_CURRENT_SOURCE_DIR}/artifacts/qwen3_tts)
set_tests_properties(qwen3_tts_reference_artifacts_test PROPERTIES
  LABELS "cpu;models;qwen3-tts;reference;quality;exact"
  SKIP_RETURN_CODE 77)

if (ENGINE_ENABLE_HIP)
  add_executable(qwen3_tts_synthesis_hip_test
    tests/models/qwen3_tts/synthesis_hip_test.cpp)
  target_link_libraries(qwen3_tts_synthesis_hip_test PRIVATE gufo_qwen3_tts)
  add_test(NAME qwen3_tts_synthesis_hip_test COMMAND qwen3_tts_synthesis_hip_test)
  set_tests_properties(qwen3_tts_synthesis_hip_test PROPERTIES
    LABELS "hip;gpu;models;qwen3-tts;quality;external-model;slow" SKIP_RETURN_CODE 77)
  add_executable(qwen3_tts_speech_decoder_hip_test
    tests/models/qwen3_tts/speech_decoder_hip_test.cpp)
  target_link_libraries(qwen3_tts_speech_decoder_hip_test PRIVATE
    gufo_qwen3_tts hip::host)
  add_test(NAME qwen3_tts_speech_decoder_hip_test
    COMMAND qwen3_tts_speech_decoder_hip_test)
  set_tests_properties(qwen3_tts_speech_decoder_hip_test PROPERTIES
    LABELS "hip;gpu;gfx1151;models;qwen3-tts;speech-decoder;audio;quality;external-model;slow;opt-qwen3-tts-device-copy"
    SKIP_RETURN_CODE 77)
  add_executable(qwen3_tts_talker_hip_prefill_test
    tests/models/qwen3_tts/talker_hip_prefill_test.cpp)
  target_link_libraries(qwen3_tts_talker_hip_prefill_test PRIVATE
    gufo_qwen3_tts hip::host)
  add_test(NAME qwen3_tts_talker_hip_prefill_test
    COMMAND qwen3_tts_talker_hip_prefill_test)
  set_tests_properties(qwen3_tts_talker_hip_prefill_test PROPERTIES
    LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;prefill;quality;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_variant_talker_hip_test
    tests/models/qwen3_tts/variant_talker_hip_test.cpp)
  target_link_libraries(qwen3_tts_variant_talker_hip_test PRIVATE
    gufo_qwen3_tts hip::host)
  add_test(NAME qwen3_tts_variant_talker_hip_test
    COMMAND qwen3_tts_variant_talker_hip_test)
  set_tests_properties(qwen3_tts_variant_talker_hip_test PROPERTIES
    LABELS "hip;gpu;gfx1151;models;qwen3-tts;talker;voice-design;base;quality;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(qwen3_tts_base_encoders_hip_test
    tests/models/qwen3_tts/base_encoders_hip_test.cpp)
  target_link_libraries(qwen3_tts_base_encoders_hip_test PRIVATE
    gufo_qwen3_tts hip::host)
  add_test(NAME qwen3_tts_base_encoders_hip_test
    COMMAND qwen3_tts_base_encoders_hip_test)
  set_tests_properties(qwen3_tts_base_encoders_hip_test PROPERTIES
    LABELS "hip;gpu;gfx1151;models;qwen3-tts;base;speech-encoder;speaker-encoder;quality;external-model;slow"
    SKIP_RETURN_CODE 77)
endif()

gufo_hosted_model_tests(qwen3_tts_config_test qwen3_tts_audio_api_test)
