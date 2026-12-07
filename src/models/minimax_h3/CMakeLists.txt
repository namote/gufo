add_library(gufo_minimax_h3 STATIC
  audio_vae.cpp
  denoiser.cpp
  dit.cpp
  generation.cpp
  "$<$<PLATFORM_ID:Windows>:media_windows.cpp>"
  "$<$<NOT:$<PLATFORM_ID:Windows>>:media_posix.cpp>"
  prompt_encoder.cpp
  runtime.cpp
  sampling.cpp
  tokenizer.cpp
  video_entry.cpp
  video_vae.cpp)
target_link_libraries(gufo_minimax_h3 PUBLIC gufo_core)
target_compile_definitions(gufo_minimax_h3 PRIVATE
  GUFO_FFMPEG_EXECUTABLE="${GUFO_FFMPEG_EXECUTABLE}"
  GUFO_FFPROBE_EXECUTABLE="${GUFO_FFPROBE_EXECUTABLE}")

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_minimax_h3 PRIVATE
    audio_vae.hip
    denoiser.hip
    dit.hip
    dense.hip
    runtime_hip.cpp
    prompt_encoder.hip
    sampling.hip
    video_vae.hip
    attention.hip)
  set_property(SOURCE dit.hip APPEND PROPERTY COMPILE_OPTIONS -O2)
endif()

set(source_manifest "MINIMAX_H3_FL2VA_BF16.source-manifest.json")
set(manifest_destination "share/gufo/models/minimax_h3")
target_compile_definitions(gufo_minimax_h3 PRIVATE
  GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/${source_manifest}"
  GUFO_H3_INSTALLED_SOURCE_MANIFEST="${CMAKE_INSTALL_PREFIX}/${manifest_destination}/${source_manifest}")
install(FILES "${source_manifest}" DESTINATION "${manifest_destination}")
