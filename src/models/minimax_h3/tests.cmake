add_test(NAME strix_video_help COMMAND gufo video --help)
set_tests_properties(strix_video_help PROPERTIES
  LABELS "cpu;server;cli;minimax-h3")

add_executable(video_cli_test
  tests/cli/video_test.cpp
  src/cli/video/video.cpp
)
target_link_libraries(video_cli_test PRIVATE gufo_media_models)
add_test(NAME video_cli_test COMMAND video_cli_test)
set_tests_properties(video_cli_test PROPERTIES
  LABELS "cpu;server;cli;minimax-h3;quality")

add_executable(video_jobs_test
  tests/cli/video_jobs_test.cpp
  src/cli/serve/video_jobs.cpp
)
target_link_libraries(video_jobs_test PRIVATE gufo_logging gufo_media_models gufo_cache)
add_test(NAME video_jobs_test COMMAND video_jobs_test)
set_tests_properties(video_jobs_test PROPERTIES
  LABELS "cpu;server;video;minimax-h3;queue;cancellation;quality")

add_executable(video_api_test
  tests/cli/video_api_test.cpp
  src/cli/serve/video_api.cpp
  src/cli/serve/video_jobs.cpp
)
target_link_libraries(video_api_test PRIVATE gufo_logging gufo_media_models gufo_cache)
add_test(NAME video_api_test COMMAND video_api_test)
set_tests_properties(video_api_test PROPERTIES
  LABELS "cpu;server;api;video;minimax-h3;quality")

add_test(NAME h3_profile_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_test.py)
set_tests_properties(h3_profile_test PROPERTIES
  LABELS "cpu;profiling;video;minimax-h3;quality")

add_test(NAME h3_preset_quality_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_preset_quality_test.py)
set_tests_properties(h3_preset_quality_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality;video;audio")

add_test(NAME h3_rng_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_rng_test.py)
set_tests_properties(h3_rng_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality")

add_test(NAME h3_latent_quality_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_latent_quality_test.py)
set_tests_properties(h3_latent_quality_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;quality")

add_test(NAME h3_cache_control_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_cache_control_test.py)
set_tests_properties(h3_cache_control_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;profiling")

add_test(NAME h3_profile_report_test
  COMMAND ${Python3_EXECUTABLE}
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/h3_profile_report_test.py)
set_tests_properties(h3_profile_report_test PROPERTIES
  LABELS "cpu;tools;models;minimax-h3;profiling")

add_executable(minimax_h3_runtime_test
  tests/models/minimax_h3_runtime_test.cpp)
target_link_libraries(minimax_h3_runtime_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_runtime_test COMMAND minimax_h3_runtime_test)
set_tests_properties(minimax_h3_runtime_test PROPERTIES
  LABELS "cpu;models;minimax-h3;safetensors;residency;failure-injection")

add_executable(minimax_h3_tokenizer_test
  tests/models/minimax_h3_tokenizer_test.cpp)
target_link_libraries(minimax_h3_tokenizer_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_tokenizer_test COMMAND minimax_h3_tokenizer_test)
set_tests_properties(minimax_h3_tokenizer_test PROPERTIES
  LABELS "cpu;models;minimax-h3;tokenizer;quality")

add_executable(minimax_h3_sampling_test
  tests/models/minimax_h3_sampling_test.cpp)
target_link_libraries(minimax_h3_sampling_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_sampling_test COMMAND minimax_h3_sampling_test)
set_tests_properties(minimax_h3_sampling_test PROPERTIES
  LABELS "cpu;models;minimax-h3;layout;schedule;rng;quality")

add_executable(minimax_h3_generation_test
  tests/models/minimax_h3_generation_test.cpp)
target_link_libraries(minimax_h3_generation_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_generation_test
  COMMAND minimax_h3_generation_test)
set_tests_properties(minimax_h3_generation_test PROPERTIES
  LABELS "cpu;models;minimax-h3;generation;cli;quality;cancellation")

add_executable(minimax_h3_video_vae_test
  tests/models/minimax_h3_video_vae_test.cpp)
target_link_libraries(minimax_h3_video_vae_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_video_vae_plan
  COMMAND minimax_h3_video_vae_test)
set_tests_properties(minimax_h3_video_vae_plan PROPERTIES
  LABELS "cpu;models;minimax-h3;video;vae;tiling;chunking")

add_executable(minimax_h3_media_test
  tests/models/minimax_h3_media_test.cpp)
target_link_libraries(minimax_h3_media_test PRIVATE gufo_minimax_h3)
add_test(NAME minimax_h3_media_test COMMAND minimax_h3_media_test)
set_tests_properties(minimax_h3_media_test PROPERTIES
  LABELS "cpu;models;minimax-h3;video;audio;ffmpeg;mux;quality"
  SKIP_RETURN_CODE 77)

if (ENGINE_ENABLE_HIP)
  add_executable(minimax_h3_runtime_hip_test
    tests/models/minimax_h3_runtime_hip_test.cpp)
  target_link_libraries(minimax_h3_runtime_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_runtime_hip_test
    COMMAND minimax_h3_runtime_hip_test)
  set_tests_properties(minimax_h3_runtime_hip_test PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_prompt_encoder_hip_test
    tests/models/minimax_h3_prompt_encoder_hip_test.hip)
  target_compile_definitions(minimax_h3_prompt_encoder_hip_test PRIVATE
    GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
  target_link_libraries(minimax_h3_prompt_encoder_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_prompt_encoder_analytic
    COMMAND minimax_h3_prompt_encoder_hip_test --analytic)
  set_tests_properties(minimax_h3_prompt_encoder_analytic PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;analytic")
  add_test(NAME minimax_h3_prompt_encoder_real
    COMMAND minimax_h3_prompt_encoder_hip_test --real)
  set_tests_properties(minimax_h3_prompt_encoder_real PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;prompt-encoder;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_sampling_hip_test
    tests/models/minimax_h3_sampling_hip_test.hip)
  target_link_libraries(minimax_h3_sampling_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_sampling_hip_test
    COMMAND minimax_h3_sampling_hip_test)
  set_tests_properties(minimax_h3_sampling_hip_test PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;sampling;euler;analytic"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_dit_hip_test
    tests/models/minimax_h3_dit_hip_test.hip)
  target_compile_definitions(minimax_h3_dit_hip_test PRIVATE
    GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
  target_link_libraries(minimax_h3_dit_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_dit_analytic
    COMMAND minimax_h3_dit_hip_test --analytic)
  set_tests_properties(minimax_h3_dit_analytic PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;analytic")
  add_test(NAME minimax_h3_dit_block0_real
    COMMAND minimax_h3_dit_hip_test --real)
  set_tests_properties(minimax_h3_dit_block0_real PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_denoiser_hip_test
    tests/models/minimax_h3_denoiser_hip_test.hip)
  target_compile_definitions(minimax_h3_denoiser_hip_test PRIVATE
    GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")
  target_link_libraries(minimax_h3_denoiser_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_denoiser_smoke
    COMMAND minimax_h3_denoiser_hip_test --smoke)
  set_tests_properties(minimax_h3_denoiser_smoke PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;external-model;slow"
    SKIP_RETURN_CODE 77)
  add_test(NAME minimax_h3_denoiser_oracle
    COMMAND minimax_h3_denoiser_hip_test --oracle-forward)
  set_tests_properties(minimax_h3_denoiser_oracle PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
    SKIP_RETURN_CODE 77)
  add_test(NAME minimax_h3_denoiser_production_shape_oracle
    COMMAND minimax_h3_denoiser_hip_test --oracle-512-forward)
  set_tests_properties(minimax_h3_denoiser_production_shape_oracle PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;quality;external-model;slow"
    SKIP_RETURN_CODE 77)
  add_test(NAME minimax_h3_denoiser_reuse_smoke
    COMMAND minimax_h3_denoiser_hip_test --reuse-smoke)
  set_tests_properties(minimax_h3_denoiser_reuse_smoke PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;dit;denoiser;reuse;quality;external-model;slow"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_video_vae_hip_test
    tests/models/minimax_h3_video_vae_hip_test.hip)
  target_compile_definitions(minimax_h3_video_vae_hip_test PRIVATE
    GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
    GUFO_H3_VIDEO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/video-vae-oracle-v1.json")
  target_link_libraries(minimax_h3_video_vae_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_video_vae_real
    COMMAND minimax_h3_video_vae_hip_test)
  set_tests_properties(minimax_h3_video_vae_real PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;video;vae;quality;external-model;very-slow"
    SKIP_RETURN_CODE 77)

  add_executable(minimax_h3_audio_vae_hip_test
    tests/models/minimax_h3_audio_vae_hip_test.hip)
  target_compile_definitions(minimax_h3_audio_vae_hip_test PRIVATE
    GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
    GUFO_H3_AUDIO_VAE_FIXTURE="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/minimax_h3/audio-vae-oracle-v1.json")
  target_link_libraries(minimax_h3_audio_vae_hip_test PRIVATE
    gufo_minimax_h3 hip::host)
  add_test(NAME minimax_h3_audio_vae_primitives
    COMMAND minimax_h3_audio_vae_hip_test --primitives)
  set_tests_properties(minimax_h3_audio_vae_primitives PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;analytic")
  add_test(NAME minimax_h3_audio_vae_real
    COMMAND minimax_h3_audio_vae_hip_test --real)
  set_tests_properties(minimax_h3_audio_vae_real PROPERTIES
    LABELS "gpu;hip;gfx1151;minimax-h3;audio;vae;quality;external-model;very-slow"
    SKIP_RETURN_CODE 77)
endif()

gufo_hosted_model_tests(video_api_test minimax_h3_sampling_test minimax_h3_runtime_test)
