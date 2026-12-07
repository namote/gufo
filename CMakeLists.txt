cmake_minimum_required(VERSION 3.21)
project(gufo LANGUAGES C CXX)
# Production remains Linux x86-64 on gfx1151; Windows x86-64 is a supported
# native build target sharing the same source tree.
if (NOT (CMAKE_SYSTEM_NAME STREQUAL "Linux" OR CMAKE_SYSTEM_NAME STREQUAL "Windows")
    OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  message(FATAL_ERROR "Gufo requires Linux or Windows on x86-64 with an AMD gfx1151 GPU")
endif()
if (WIN32)
  # Declared before any subdirectory: windows.h must never define the
  # min/max macros that break std::min/std::max and rocPRIM device headers.
  # PSAPI_VERSION=2 resolves GetProcessMemoryInfo through kernel32 directly.
  add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN PSAPI_VERSION=2)
endif()
if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_INSTALL_RPATH_USE_LINK_PATH TRUE)
option(BUILD_TESTING "Build correctness tests" OFF)
option(GUFO_BUILD_TOOLS "Build development benchmarks and tuning tools" OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS ON)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(GUFO_RELEASE_VERSION "development" CACHE STRING "Gufo release version")
set(GUFO_REVISION "unknown" CACHE STRING "Gufo source revision")
include_directories(${CMAKE_SOURCE_DIR})

# Reuse the compiler cache whenever it is installed, as the CPU check
# derivations do. HIP kernels stay uncached: hipcc drive files and bitcode
# paths need their own hit-rate measurement before they join the cache.
find_program(GUFO_CCACHE_PROGRAM NAMES ccache)
if (GUFO_CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${GUFO_CCACHE_PROGRAM}")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${GUFO_CCACHE_PROGRAM}")
  # Newer CMake gives clang-cl gcc-style depfiles (-clang:-MD), which ccache
  # rejects as unsupported; /showIncludes is cacheable.
  if (CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
    set(GUFO_CCACHE_CLANG_CL ON)
    foreach(lang C CXX)
      set(CMAKE_DEPFILE_FLAGS_${lang} "/showIncludes")
      set(CMAKE_${lang}_DEPFILE_FORMAT msvc)
    endforeach()
  endif()
  message(STATUS "gufo: compiling C and CXX through ${GUFO_CCACHE_PROGRAM}")
else()
  message(STATUS "gufo: ccache not found, compiling without a launcher")
endif()

# Windows host checks build only the OS leaves, the CPU cache library and
# their portable tests. The rest of the tree targets Linux only.
option(GUFO_PLATFORM_ONLY
  "Build only the platform leaves, the CPU cache and their portable tests" OFF)
if (GUFO_PLATFORM_ONLY)
  find_package(Threads REQUIRED)
  add_compile_options(-Wall -Wextra -Wpedantic -UNDEBUG)
  add_subdirectory(src/core/platform)
  add_subdirectory(src/cache)
  include(CTest)
  if (BUILD_TESTING)
    if (NOT WIN32)
      find_package(Python3 REQUIRED COMPONENTS Interpreter)
    endif()
    include(cmake/PlatformTests.cmake)
    add_subdirectory(tests/cache)
  endif()
  return()
endif()
# Linux libstdc++ must be parsed before HIP defines its __noinline__ macro.
if (NOT WIN32)
  add_compile_options(
    "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include \"${CMAKE_SOURCE_DIR}/src/core/hip/libstdcxx_noinline.hpp\">")
endif()
find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Threads REQUIRED)
find_package(CURL REQUIRED)
find_package(PNG REQUIRED)
find_package(JPEG REQUIRED)
if (WIN32)
  # Windows has no system pkg-config; locate the pkgconf tool vcpkg installs.
  # .pc files resolve via CMAKE_PREFIX_PATH, which the vcpkg toolchain already
  # points at the manifest install tree.
  find_program(PKG_CONFIG_EXECUTABLE pkgconf REQUIRED
    HINTS "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/tools/pkgconf")
endif()
find_package(PkgConfig REQUIRED)
pkg_check_modules(WEBP REQUIRED IMPORTED_TARGET libwebp)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
pkg_check_modules(SOXR REQUIRED IMPORTED_TARGET soxr)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
set(GUFO_FFMPEG_EXECUTABLE "ffmpeg" CACHE STRING
  "FFmpeg executable used for generated media")
set(GUFO_FFPROBE_EXECUTABLE "ffprobe" CACHE STRING
  "FFprobe executable used to validate generated media")

# CPU-only builds exist for host checks; production targets gfx1151 only.
option(ENGINE_ENABLE_HIP "Build the gfx1151 HIP backend" ON)
set(CMAKE_HIP_ARCHITECTURES gfx1151 CACHE STRING "HIP architecture")
if (ENGINE_ENABLE_HIP AND NOT CMAKE_HIP_ARCHITECTURES STREQUAL "gfx1151")
  message(FATAL_ERROR "Gufo kernels require CMAKE_HIP_ARCHITECTURES=gfx1151")
endif()
# Standard ROCm installations; custom prefixes use CMAKE_PREFIX_PATH. As a
# system prefix /opt/rocm is searched after CMAKE_PREFIX_PATH in the
# environment, so a development shell's ROCm wins over the host's.
if (EXISTS /opt/rocm)
  list(APPEND CMAKE_SYSTEM_PREFIX_PATH /opt/rocm)
endif()

if (ENGINE_ENABLE_HIP)
  enable_language(HIP)
  include(cmake/Numerics.cmake)
  # clang-cl compiles HIP like C++ on Windows, so ccache covers it there.
  if (GUFO_CCACHE_CLANG_CL)
    set(CMAKE_HIP_COMPILER_LAUNCHER "${GUFO_CCACHE_PROGRAM}")
    set(CMAKE_DEPFILE_FLAGS_HIP "/showIncludes")
    set(CMAKE_HIP_DEPFILE_FORMAT msvc)
    message(STATUS "gufo: compiling HIP through ${GUFO_CCACHE_PROGRAM}")
  endif()
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  find_package(rocblas REQUIRED)
  find_package(rocm-core CONFIG QUIET)
  find_path(HIPCUB_INCLUDE_DIR hipcub/hipcub.hpp REQUIRED)
  find_path(ROCPRIM_INCLUDE_DIR rocprim/rocprim.hpp REQUIRED)
  find_path(ROCWMMA_INCLUDE_DIR rocwmma/rocwmma.hpp REQUIRED)
  message(STATUS "gufo: HIP target ${CMAKE_HIP_ARCHITECTURES}")
  if (WIN32)
    # The AMD driver installs an older amdhip64 into System32 that shadows
    # the TheRock runtime on the DLL search path; executables must carry the
    # matching runtime beside them (the exe directory precedes System32).
    # ROCM_PATH comes from cmake/toolchains/windows-therock.cmake (HIP_PATH).
    file(GLOB GUFO_HIP_RUNTIME_DLLS "${ROCM_PATH}/bin/*.dll")
    if (NOT GUFO_HIP_RUNTIME_DLLS)
      message(FATAL_ERROR "No HIP runtime DLLs under ROCM_PATH=${ROCM_PATH}/bin")
    endif()
    message(STATUS "gufo: staging ${GUFO_HIP_RUNTIME_DLLS}")
  endif()
endif()

function(gufo_stage_hip_runtime target)
  if (ENGINE_ENABLE_HIP AND WIN32 AND GUFO_HIP_RUNTIME_DLLS)
    add_custom_command(TARGET ${target} POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
              ${GUFO_HIP_RUNTIME_DLLS} $<TARGET_FILE_DIR:${target}>)
    # rocBLAS/hipBLASLt resolve their Tensile kernel libraries relative to
    # their own DLL location, so the data directories ship beside the exe.
    foreach(data_dir rocblas hipblaslt)
      if (EXISTS "${ROCM_PATH}/bin/${data_dir}")
        add_custom_command(TARGET ${target} POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_directory
                  "${ROCM_PATH}/bin/${data_dir}"
                  "$<TARGET_FILE_DIR:${target}>/${data_dir}")
      endif()
    endforeach()
  endif()
endfunction()

# Qwen3.8-Flash-Next — model-private CPU reference plus ROCm runtime.
add_subdirectory(src/models/qwen4exp)

# Qwen3-TTS — CPU reference + HIP kernels (CustomVoice 12Hz).
add_subdirectory(src/models/qwen3_tts)

# Qwen3-ASR — model-private 1.7B speech recognition runtime.
add_subdirectory(src/models/qwen3_asr)

# EmbeddingGemma 2 is a model-private BF16 text/image embedding runtime.
add_subdirectory(src/models/embedding_gemma2)

# Compiler warnings and sanitizers
option(GUFO_ENABLE_WARNINGS "Enable compiler warnings" ON)
option(GUFO_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)

if (GUFO_ENABLE_WARNINGS)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-Wall -Wextra -Wpedantic)
  endif()
endif()

if (GUFO_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()

if (WIN32 AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
  # CMake drives lld-link directly, which skips the clang-cl driver and its
  # runtime selection. Code using __builtin_cpu_supports (the disk CRC
  # dispatch) needs the builtins' __cpu_model at link time.
  # Ask the compiler in use for its runtime directory.
  execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-runtime-dir
                  OUTPUT_VARIABLE GUFO_CLANG_RT_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  set(GUFO_CLANG_RT_BUILTINS
      "${GUFO_CLANG_RT_DIR}/clang_rt.builtins-x86_64.lib")
  if (EXISTS "${GUFO_CLANG_RT_BUILTINS}")
    add_link_options("${GUFO_CLANG_RT_BUILTINS}")
  else()
    message(WARNING "clang_rt.builtins not found under '${GUFO_CLANG_RT_DIR}'")
  endif()
  if (ENGINE_ENABLE_HIP)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:-print-resource-dir
                    OUTPUT_VARIABLE GUFO_CLANG_RESOURCE_DIR
                    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    set(GUFO_HIP_CMATH "${GUFO_CLANG_RESOURCE_DIR}/include/__clang_hip_cmath.h")
    if (EXISTS "${GUFO_HIP_CMATH}")
      file(READ "${GUFO_HIP_CMATH}" GUFO_HIP_CMATH_CONTENT)
      if (NOT GUFO_HIP_CMATH_CONTENT MATCHES "GUFO_MSVC_CMATH_PATCH")
        message(FATAL_ERROR
          "TheRock HIP math headers are not patched for MSVC 14.40+; run: "
          "python tools/windows/patch_sdk_math.py")
      endif()
    endif()
  endif()
endif()

if (WIN32)
  # Platform layer: WinSock (net), process memory counters (logging), BCrypt
  # and the registry (os_info).
  set(GUFO_PLATFORM_LIBS ws2_32 iphlpapi bcrypt advapi32)
endif()

add_subdirectory(src/cache)

if (ENGINE_ENABLE_HIP)
  add_library(gufo_hip_host STATIC src/core/hip/host_allocations.cpp
    src/core/hip/kv_block_pool.cpp src/core/hip/kv_block_session.cpp src/core/hip/scratch_arena.cpp
    src/core/hip/scratch_arena_vmm.cpp src/core/hip/vmm_pages.cpp src/core/hip/deferred_snapshot.cpp
    src/kernels/rocm/kv/snapshot_copy.hip)
  target_link_libraries(gufo_hip_host PUBLIC hip::host gufo_platform)
  # HIP loads ROCr through libamdhip64's own RUNPATH, so a build tree runs
  # the unpatched runtime unless LD_LIBRARY_PATH names the patched one (the
  # Nix package wraps `gufo` for this). With GUFO_ROCR_LIBRARY_DIR (the Nix
  # shells export it) every HIP binary links that ROCr directly: the loader
  # maps it first and HIP reuses it, one soname per process.
  set(GUFO_ROCR_LIBRARY_DIR "" CACHE PATH
      "ROCr runtime directory HIP binaries load (empty: HIP's own)")
  set(gufo_rocr_dir "${GUFO_ROCR_LIBRARY_DIR}")
  if (NOT gufo_rocr_dir AND DEFINED ENV{GUFO_ROCR_LIBRARY_DIR})
    set(gufo_rocr_dir "$ENV{GUFO_ROCR_LIBRARY_DIR}")
  endif()
  if (gufo_rocr_dir AND NOT WIN32)
    find_library(GUFO_ROCR_LIBRARY hsa-runtime64 PATHS "${gufo_rocr_dir}"
                 NO_DEFAULT_PATH NO_CACHE REQUIRED)
    target_link_libraries(gufo_hip_host PUBLIC
                          "${GUFO_ROCR_LIBRARY}")
    message(STATUS "gufo: ROCr runtime ${GUFO_ROCR_LIBRARY}")
  endif()
  target_include_directories(gufo_hip_host PUBLIC ${PROJECT_SOURCE_DIR})
  add_library(gufo_cache_hip STATIC
    src/core/hip/staging.cpp
    src/core/hip/transfer_pool.cpp)
  target_link_libraries(gufo_cache_hip PUBLIC gufo_cache gufo_hip_host hip::host)
  if (BUILD_TESTING)
    target_compile_options(gufo_cache_hip PRIVATE -UNDEBUG)
  endif()
  if (GUFO_BUILD_TOOLS)
    add_executable(cache_streaming_bench tests/cache/streaming_bench.cpp)
    target_link_libraries(cache_streaming_bench PRIVATE gufo_cache_hip)
  endif()
endif()

add_library(gufo_diagnostics STATIC
  src/core/diagnostics/gpu_queues.cpp
  src/core/diagnostics/linux_sysfs.cpp
  src/core/diagnostics/system_inventory.cpp
  src/core/diagnostics/compatibility.cpp
  src/core/diagnostics/fingerprint.cpp
  src/core/diagnostics/artifact_validator.cpp
  src/core/diagnostics/allocation_benchmark.cpp
  src/core/diagnostics/bandwidth.cpp
  src/core/hip/bandwidth.cpp
  src/core/diagnostics/report.cpp
  src/cli/diagnose/diagnose.cpp
)
target_include_directories(gufo_diagnostics PUBLIC ${CMAKE_SOURCE_DIR})
target_link_libraries(gufo_diagnostics PUBLIC gufo_platform)
target_compile_definitions(gufo_diagnostics PRIVATE
  GUFO_REVISION="${GUFO_REVISION}")

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_diagnostics PRIVATE
    src/core/hip/allocation_benchmark.hip)
  target_compile_definitions(gufo_diagnostics PRIVATE ENGINE_ENABLE_HIP=1)
  if (rocm-core_FOUND)
    target_compile_definitions(gufo_diagnostics PRIVATE
      GUFO_ROCM_VERSION="${rocm-core_VERSION}")
  endif()
  target_link_libraries(gufo_diagnostics PRIVATE hip::host roc::hipblas roc::rocblas)
endif()

add_subdirectory(src/core/platform)

add_library(gufo_core STATIC
  src/families/qwen/vision/exl3_weights.cpp
  src/families/qwen/qwen2_bpe.cpp
  src/families/qwen/dflash/weights.cpp
  src/families/qwen/dflash/safetensors.cpp
  src/core/adapt/lora_adapter.cpp
  src/core/adapt/lora_reference.cpp
  src/core/adapt/lora_registry.cpp
  src/core/adapt/output_basis.cpp
  src/core/adapt/abliteration.cpp
  src/core/adapt/abliteration_table.cpp
  src/core/adapt/dynamic_abliteration.cpp
  src/core/adapt/schema.cpp
  src/core/adapt/session_adaptation.cpp
  src/core/image.cpp
  src/core/media/image_resize.cpp
  src/core/crypto/sha256.cpp
  src/core/device_code_identity.cpp
  src/core/weight_tensors.cpp
  src/core/gguf_reader.cpp
  src/core/gguf_identity.cpp
  src/core/json_constraint.cpp
  src/core/json_schema_lexeme.cpp
  src/core/json_schema_regex.cpp
  src/core/logit_bias.cpp
  src/core/sampling.cpp
  src/core/chat/tool_dialect.cpp
  src/core/text/collection.cpp
  src/cache/persistence_identity.cpp
  src/core/media/synthesis.cpp
  src/core/media/image_generation.cpp
  src/core/media/embedding.cpp
  src/core/media/audio.cpp
  src/core/text/text_model_runner.cpp
  src/core/text/component_text_cache.cpp
  src/core/text/component_text_cache_capture.cpp
  src/core/text/component_text_cache_frontier.cpp
  src/core/text/component_text_cache_lease.cpp
  src/core/text/runner_pool.cpp
  src/testing/compare/logit_comparator.cpp
  src/eval/dataset.cpp
  src/eval/extract.cpp
  src/eval/regrade.cpp
  src/core/hip/hipblaslt_plan_database.cpp
  src/core/weights/reencode.cpp
  src/core/quant/ggml_dequant.cpp
  src/core/quant/ggml_gemm.cpp
  src/core/quant/rotation.cpp
  src/core/quant/exl3/format.cpp
  src/core/quant/exl3/checkpoint.cpp
  src/core/quant/exl3/coverage.cpp
)
target_include_directories(gufo_core PUBLIC ${CMAKE_SOURCE_DIR})
# gufo_logging: model loads report their EXL3 kernel coverage
# (src/core/quant/exl3/coverage.cpp).
target_link_libraries(gufo_core PUBLIC gufo_cache gufo_platform gufo_logging ICU::uc ICU::i18n
  Threads::Threads PNG::PNG JPEG::JPEG PkgConfig::WEBP CURL::libcurl
  OpenSSL::Crypto)

add_subdirectory(src/models/minimax_h3)
add_subdirectory(src/models/qwen)
add_subdirectory(src/models/qwen_image_21)

target_link_libraries(gufo_qwen3_tts PUBLIC gufo_core)

find_package(OpenMP)
if (OpenMP_CXX_FOUND)
  target_link_libraries(gufo_core PUBLIC OpenMP::OpenMP_CXX)
endif()

add_library(gufo_verification STATIC src/core/speculative/verification_loop.cpp)
target_link_libraries(gufo_verification PUBLIC gufo_core)

if (ENGINE_ENABLE_HIP)
  set_source_files_properties(src/kernels/rocm/w8a8/wave64.hip PROPERTIES COMPILE_OPTIONS -mwavefrontsize64)
  target_sources(gufo_core PRIVATE
    src/families/qwen/vision/encoder.hip
    src/families/qwen/vision/device_input.hip
    src/kernels/rocm/gemm/prefill_gemm.hip
    src/kernels/rocm/gemm/prefill_quant_gemm.hip
    src/kernels/rocm/embedding/lookup.hip
    src/kernels/rocm/rotation/ops.hip
    src/families/qwen/vision/unpack_qg.hip
    src/families/qwen/vision/rope_ops.hip
    src/kernels/rocm/norm/projection_ops.hip
    src/kernels/rocm/speculative/dflash.hip
    src/families/qwen/dflash/model.cpp
    src/families/qwen/dflash/executor.cpp
    src/families/qwen/dflash/batch.cpp
    src/families/qwen/dflash/backend.cpp
    src/kernels/rocm/w8a8/direct_gemm.hip
    src/kernels/rocm/w8a8/direct_wave64.hip
    src/kernels/rocm/kv/quantize.hip
    src/kernels/rocm/kv/paged_records.hip
    src/kernels/rocm/recurrent/gdn.hip
    src/kernels/rocm/recurrent/delta_decode.hip
    src/kernels/rocm/recurrent/delta_rows.hip
    src/kernels/rocm/recurrent/epilogue.hip
    src/kernels/rocm/kv/store.hip
    src/kernels/rocm/ggml/projection.hip
    src/kernels/rocm/ggml/rows.hip
    src/kernels/rocm/ggml/sketch.hip
    src/kernels/rocm/moe/exl3.hip
    src/kernels/rocm/moe/group.hip
    src/kernels/rocm/moe/route.hip
    src/kernels/rocm/moe/low_bit.hip
    src/kernels/rocm/moe/half.hip
    src/core/quant/exl3/group_args.hip
    src/core/quant/exl3/prefill.hip
    src/core/quant/exl3/gemv.hip
    src/core/adapt/lora_device.cpp
    src/kernels/rocm/w8a8/gemm.hip
    src/kernels/rocm/w8a8/wave64.hip
    src/kernels/rocm/activation/swiglu.hip
    src/kernels/rocm/gemm/prefill_fp16.hip
    src/kernels/rocm/gemm/fp32_projection.hip
    src/kernels/rocm/gemm/staged_wave64.hip
    src/kernels/rocm/ggml/prefill.hip
    src/kernels/rocm/ggml/prefill_wave64.hip
    src/kernels/rocm/ggml/grouped_wave64.hip
    src/kernels/rocm/gemm/hipblaslt.hip
    src/kernels/rocm/attention/window.hip
    src/kernels/rocm/attention/paged.hip
    src/kernels/rocm/attention/split_wave64.hip
    src/kernels/rocm/attention/kvarn.hip
    src/kernels/rocm/attention/dense_wmma.hip
    src/kernels/rocm/attention/selected.hip
    src/kernels/rocm/attention/selection.hip
    src/kernels/rocm/attention/prepare.hip
    src/kernels/rocm/adapt/lora.hip
    src/kernels/rocm/sampling/sample.hip
    src/kernels/rocm/sampling/argmax.hip
    src/core/quant/exl3/reference.hip
    src/core/hip/exl3_upload.cpp
    src/core/hip/matrix_upload.cpp
    src/core/hip/resident_weights.cpp
    src/core/hip/weight_upload.cpp
  )
  set_source_files_properties(src/kernels/rocm/gemm/staged_wave64.hip src/kernels/rocm/w8a8/direct_wave64.hip
    PROPERTIES COMPILE_OPTIONS -mwavefrontsize64)
  set_source_files_properties(src/kernels/rocm/attention/split_wave64.hip src/kernels/rocm/ggml/prefill_wave64.hip
    src/kernels/rocm/ggml/grouped_wave64.hip PROPERTIES COMPILE_OPTIONS -mwavefrontsize64)
  # Avoid wide scale/offset SLP tuples which spill Q3_K/Q6_K 128x128 tiles.
  set_property(SOURCE src/kernels/rocm/ggml/prefill.hip src/kernels/rocm/ggml/prefill_wave64.hip
    APPEND PROPERTY COMPILE_OPTIONS -fno-slp-vectorize)
  target_compile_definitions(gufo_core PUBLIC ENGINE_ENABLE_HIP=1)
  target_include_directories(gufo_core SYSTEM PRIVATE
    ${HIPCUB_INCLUDE_DIR}
    ${ROCPRIM_INCLUDE_DIR})
  target_sources(gufo_core PRIVATE src/core/text/hip_text_runner.cpp)
  target_link_libraries(gufo_core PUBLIC gufo_cache_hip gufo_hip_host hip::host roc::hipblas
    roc::hipblaslt roc::rocblas)
endif()

add_library(gufo_text_models STATIC
  src/core/text/benchmark.cpp
  src/core/text/model_load.cpp
  src/models/qwen/cpu_text_factory.cpp
  src/core/text/model_artifact.cpp
  src/core/text/storage.cpp
  src/cli/kv_cache_type.cpp
  src/models/qwen/execution_policy_for.cpp)
target_link_libraries(gufo_text_models PUBLIC gufo_core)
if(ENGINE_ENABLE_HIP)
  target_sources(gufo_text_models PRIVATE src/models/qwen/benchmark.cpp src/models/qwen4exp/benchmark.cpp
    src/families/qwen/runner_prompt.cpp)
  target_link_libraries(gufo_text_models PUBLIC gufo_cache_hip gufo_verification)
endif()

# Hard references retain every linked factory when loading a static archive.
macro(gufo_text_model directory)
  string(APPEND model_includes "#include \"src/models/${directory}/text_entry.hpp\"\n")
  string(APPEND model_entries "      ${directory}_factory::entry,\n")
  target_link_libraries(gufo_text_models PUBLIC ${ARGN})
  if(ENGINE_ENABLE_HIP)
    target_sources(gufo_text_models PRIVATE "src/models/${directory}/text_factory.cpp")
  endif()
endmacro()
gufo_text_model(qwen)
gufo_text_model(qwen4exp gufo_qwen4exp)
gufo_text_model(inkling2 "$<$<BOOL:${ENGINE_ENABLE_HIP}>:gufo_inkling2_runner>")
configure_file(src/models/text_registry.cpp.in text_model_registry.cpp @ONLY)
target_sources(gufo_text_models PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/text_model_registry.cpp")

add_library(gufo_llm_cli STATIC src/cli/bench/bench.cpp src/cli/prompt/prompt.cpp)
target_link_libraries(gufo_llm_cli PUBLIC gufo_text_models)

# Also the serve loop detector (src/cli/serve/loop_detector.cpp): every
# scheduler user links gufo_logging.
add_library(gufo_logging STATIC src/core/logging.cpp src/cli/serve/trace.cpp
  src/cli/serve/loop_detector.cpp)
target_include_directories(gufo_logging PUBLIC ${PROJECT_SOURCE_DIR})
target_compile_features(gufo_logging PUBLIC cxx_std_20)
target_link_libraries(gufo_logging PUBLIC gufo_platform)

add_library(gufo_media_models STATIC src/models/media_registry.cpp src/models/embedding_gemma2/embedding_entry.cpp src/core/media/transcription.cpp)
target_link_libraries(gufo_media_models PUBLIC gufo_qwen3_asr gufo_qwen3_tts gufo_qwen_image_21 gufo_embedding_gemma2 gufo_minimax_h3)

add_library(gufo_http STATIC
  src/cli/serve/image_api.cpp
  src/cli/serve/audio_asr_api.cpp
  src/cli/serve/asr_service.cpp
  src/cli/serve/embeddings_api.cpp
  src/cli/serve/embedding_service.cpp
  src/cli/serve/audio_tts_api.cpp
  src/cli/serve/tts_service.cpp
  src/cli/serve/video_api.cpp
  src/cli/serve/video_jobs.cpp
  src/cli/serve/collection_jobs.cpp
  src/cli/serve/http_server.cpp
  src/cli/serve/websocket.cpp
  src/cli/serve/asr_websocket.cpp
  src/cli/serve/tts_websocket.cpp
  src/cli/serve/openai_chat.cpp
)
target_link_libraries(gufo_http PUBLIC gufo_media_models gufo_logging
  gufo_qwen4exp
  # Inkling 2's call scanner (text/tool_dialect.cpp), host-only.
  gufo_inkling2_dialect)

add_executable(gufo
  src/cli/main.cpp
  src/cli/banner.cpp
  src/cli/eval/eval.cpp
  src/cli/transcribe/transcribe.cpp
  src/cli/video/video.cpp
  src/cli/serve/serve.cpp
  src/cli/serve/text_generation_scheduler.cpp
  src/cli/serve/inference_backend.cpp
  src/eval/http_client.cpp
)
target_link_libraries(gufo PRIVATE gufo_cache gufo_diagnostics gufo_core gufo_llm_cli gufo_http CURL::libcurl)
gufo_stage_hip_runtime(gufo)
target_compile_definitions(gufo PRIVATE
  GUFO_RELEASE_VERSION="${GUFO_RELEASE_VERSION}"
  GUFO_REVISION="${GUFO_REVISION}"
  GUFO_EVAL_SOURCE_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json"
  GUFO_EVAL_INSTALLED_DATA="${CMAKE_INSTALL_PREFIX}/share/gufo/eval/antirez-ds4.json"
  GUFO_H3_SOURCE_MANIFEST="${CMAKE_CURRENT_SOURCE_DIR}/src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json"
  GUFO_H3_INSTALLED_SOURCE_MANIFEST="${CMAKE_INSTALL_PREFIX}/share/gufo/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json")

if (ENGINE_ENABLE_HIP)
  target_link_libraries(gufo PRIVATE gufo_cache_hip gufo_inkling2_runner)
endif()

if (NOT WIN32)
  add_custom_target(gufo-server ALL
    COMMAND ${CMAKE_COMMAND} -E create_symlink $<TARGET_FILE_NAME:gufo> ${CMAKE_CURRENT_BINARY_DIR}/gufo-server
    DEPENDS gufo
  )
else()
  add_custom_target(gufo-server ALL
    COMMAND ${CMAKE_COMMAND} -E copy $<TARGET_FILE:gufo> ${CMAKE_CURRENT_BINARY_DIR}/gufo-server.exe
    DEPENDS gufo
  )
endif()
if (BUILD_TESTING OR GUFO_BUILD_TOOLS)
  add_library(gufo_kernel_bench_support STATIC
    src/cli/bench/kernel_bench.cpp)
  target_include_directories(gufo_kernel_bench_support PUBLIC ${CMAKE_SOURCE_DIR})
endif()

if (ENGINE_ENABLE_HIP AND GUFO_BUILD_TOOLS)
  find_path(ROCTX_INCLUDE_DIR rocprofiler-sdk-roctx/roctx.h REQUIRED)
  find_library(ROCTX_LIBRARY NAMES rocprofiler-sdk-roctx REQUIRED)
  add_executable(gufo-kernel-bench
    src/models/qwen/tools/kernel_bench_main.cpp
  )
  target_compile_definitions(gufo-kernel-bench PRIVATE
    GUFO_REVISION="${GUFO_REVISION}")
  target_include_directories(gufo-kernel-bench SYSTEM PRIVATE
    ${ROCTX_INCLUDE_DIR})
  target_link_libraries(gufo-kernel-bench PRIVATE
    gufo_kernel_bench_support
    gufo_diagnostics
    gufo_core
    ${ROCTX_LIBRARY})

  add_executable(tune_hipblaslt tools/bench/tune_hipblaslt.cpp)
  target_link_libraries(tune_hipblaslt PRIVATE gufo_core hip::host)

  add_executable(wmma_layout_test tools/bench/wmma_layout_test.hip)
  target_link_libraries(wmma_layout_test PRIVATE gufo_core hip::device)
endif()

install(TARGETS gufo DESTINATION bin)
install(FILES
  src/models/minimax_h3/MINIMAX_H3_FL2VA_BF16.source-manifest.json
  DESTINATION share/gufo/models/minimax_h3)
install(FILES
  tests/fixtures/eval/antirez-ds4.json
  DESTINATION share/gufo/eval)
install(FILES LICENSE NOTICE THIRD_PARTY_NOTICES.md DESTINATION share/licenses/gufo)
install(DIRECTORY licenses/ DESTINATION share/licenses/gufo/third-party)
if (NOT WIN32)
install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E create_symlink gufo \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/gufo-server\")")
else()
  install(CODE "execute_process(COMMAND \"${CMAKE_COMMAND}\" -E copy \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/gufo.exe\" \"\$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/gufo-server.exe\")")
endif()
if (ENGINE_ENABLE_HIP AND GUFO_BUILD_TOOLS)
  install(TARGETS gufo-kernel-bench tune_hipblaslt
    DESTINATION bin)
endif()

# CTest integration
include(CTest)

# Inkling 2 Mini (inkling2_loop), imported from upstream's extension; after
# include(CTest) so its CPU tests register.
add_subdirectory(src/models/inkling2)

# Test assertions remain active when model code uses production optimization.
if (BUILD_TESTING)
  if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    add_compile_options(-UNDEBUG)
  elseif (MSVC)
    add_compile_options(/UNDEBUG)
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)

  add_subdirectory(tests/cache)

  # Opt-in live process-failure checks, never preloaded into hosted tests or
  # production. No HIP headers are needed for these stable C ABI hooks.
  add_library(device_loss_faults SHARED EXCLUDE_FROM_ALL
    tests/functional/device_loss_faults.cpp)
  target_link_libraries(device_loss_faults PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
  # Linux-only: the gate interposes fsync via dlsym(RTLD_NEXT) and reads
  # /proc/self/fd, neither of which exists on Windows.
  if (NOT WIN32)
  add_library(cache_disk_faults SHARED
    tests/functional/cache_disk_faults.cpp)
  target_link_libraries(cache_disk_faults PRIVATE ${CMAKE_DL_LIBS})
  # The process the gate is preloaded into, linked like gufo: an interpreter
  # with another C library cannot load the gate.
  add_executable(cache_disk_faults_writer
    tests/functional/cache_disk_faults_writer.cpp)
  endif()
  # The fault libraries are LD_PRELOADed into uninstrumented processes (the
  # test's writer, a release server); a sanitized library aborts there with
  # "ASan runtime does not come first".
  if (GUFO_ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    foreach(preload device_loss_faults cache_disk_faults
            cache_disk_faults_writer)
      if (TARGET ${preload})
        target_compile_options(${preload} PRIVATE -fno-sanitize=all)
        target_link_options(${preload} PRIVATE -fno-sanitize=all)
      endif()
    endforeach()
  endif()

  add_subdirectory(tests/models/qwen)
  add_subdirectory(tests/models/qwen27b)
  gufo_qwen3_asr_register_tests()
  gufo_qwen_image_21_register_tests()

  add_subdirectory(tests/models/embedding_gemma2)

  add_test(NAME gufo_version COMMAND gufo --version)
  set_tests_properties(gufo_version PROPERTIES
    LABELS "cpu"
    PASS_REGULAR_EXPRESSION
      "gufo version ${GUFO_RELEASE_VERSION} \\(${GUFO_REVISION}\\)")

  add_test(NAME gufo_help COMMAND gufo --help)
  set_tests_properties(gufo_help PROPERTIES LABELS "cpu")

  add_test(NAME gufo_probe COMMAND gufo probe)
  set_tests_properties(gufo_probe PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_help COMMAND gufo diagnose --help)
  set_tests_properties(strix_diagnose_help PROPERTIES LABELS "cpu")

  add_test(NAME strix_diagnose_json COMMAND gufo diagnose --json --section platform)
  set_tests_properties(strix_diagnose_json PROPERTIES LABELS "cpu")

  add_test(NAME strix_prompt_help COMMAND gufo prompt --help)
  set_tests_properties(strix_prompt_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_video_help COMMAND gufo video --help)
  set_tests_properties(strix_video_help PROPERTIES
    LABELS "cpu;server;cli;minimax-h3")

  add_test(NAME gufo_transcribe_help COMMAND gufo transcribe --help)
  set_tests_properties(gufo_transcribe_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")

  add_test(NAME gufo_serve_asr_help COMMAND gufo serve asr --help)
  set_tests_properties(gufo_serve_asr_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-asr")
  add_test(NAME gufo_serve_tts_help COMMAND gufo serve tts --help)
  set_tests_properties(gufo_serve_tts_help PROPERTIES
    LABELS "cpu;server;cli;qwen3-tts")
  add_test(NAME gufo_serve_embedding_help COMMAND gufo serve embedding --help)
  set_tests_properties(gufo_serve_embedding_help PROPERTIES
    LABELS "cpu;server;cli;embedding-gemma2")

  add_test(NAME strix_serve_help COMMAND gufo serve --help)
  set_tests_properties(strix_serve_help PROPERTIES LABELS "cpu;server;cli")

  add_test(NAME strix_prompt_smoke COMMAND gufo prompt "Hello world")
  set_tests_properties(strix_prompt_smoke PROPERTIES LABELS "cpu;server;cli")

  add_executable(arg_parser_test
    tests/cli/arg_parser_test.cpp
  )
  target_link_libraries(arg_parser_test PRIVATE gufo_core)
  add_test(NAME arg_parser_test COMMAND arg_parser_test)
  set_tests_properties(arg_parser_test PROPERTIES LABELS "cpu;cli")

  add_executable(json_constraint_test tests/core/json_constraint_test.cpp)
  target_link_libraries(json_constraint_test PRIVATE gufo_core)
  target_compile_definitions(json_constraint_test PRIVATE
    GUFO_LLAMA_TOOL_GRAMMAR_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/llama_cpp_tool_grammar.json"
    GUFO_JSON_CONSTRAINT_GRAMMARS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/json_constraint_grammars.json")
  add_test(NAME json_constraint_test COMMAND json_constraint_test)
  set_tests_properties(json_constraint_test PROPERTIES LABELS "cpu;json;sampling")

  add_executable(json_test tests/core/json_test.cpp)
  target_link_libraries(json_test PRIVATE gufo_core)
  add_test(NAME json_test COMMAND json_test)
  set_tests_properties(json_test PROPERTIES LABELS "cpu;json")

  add_executable(request_memory_budget_test tests/cli/request_memory_budget_test.cpp)
  target_include_directories(request_memory_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME request_memory_budget_test COMMAND request_memory_budget_test)
  set_tests_properties(request_memory_budget_test PROPERTIES LABELS "cpu;server;memory")

  add_executable(launch_plan_test tests/core/launch_plan_test.cpp)
  target_include_directories(launch_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME launch_plan_test COMMAND launch_plan_test)
  set_tests_properties(launch_plan_test PROPERTIES LABELS "cpu;core")

  add_executable(attention_test tests/core/attention_test.cpp)
  target_include_directories(attention_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME attention_test COMMAND attention_test)
  set_tests_properties(attention_test PROPERTIES LABELS "cpu;core;attention")

  add_executable(kv_block_layout_test tests/core/kv_block_layout_test.cpp)
  target_include_directories(kv_block_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME kv_block_layout_test COMMAND kv_block_layout_test)
  set_tests_properties(kv_block_layout_test PROPERTIES LABELS "cpu;core;cache")

  add_executable(kvarn_layout_test tests/core/kvarn_layout_test.cpp)
  target_include_directories(kvarn_layout_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME kvarn_layout_test COMMAND kvarn_layout_test)
  set_tests_properties(kvarn_layout_test PROPERTIES LABELS "cpu;core;cache")

  add_executable(scratch_arena_test tests/core/scratch_arena_test.cpp
    src/core/hip/scratch_arena.cpp)
  target_include_directories(scratch_arena_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME scratch_arena_test COMMAND scratch_arena_test)
  set_tests_properties(scratch_arena_test PROPERTIES LABELS "cpu;core;memory")

  add_executable(heap_placement_test tests/core/heap_placement_test.cpp)
  target_link_libraries(heap_placement_test PRIVATE gufo_core)
  add_test(NAME heap_placement_test COMMAND heap_placement_test)
  set_tests_properties(heap_placement_test PROPERTIES LABELS "cpu;hip;core")

  add_executable(speculative_verification_test tests/core/test_speculative_verification.cpp)
  target_link_libraries(speculative_verification_test PRIVATE gufo_verification)
  add_test(NAME speculative_verification_test COMMAND speculative_verification_test)
  set_tests_properties(speculative_verification_test PROPERTIES LABELS "cpu;speculative")

  add_executable(prompt_lookup_test tests/core/prompt_lookup_test.cpp)
  target_link_libraries(prompt_lookup_test PRIVATE gufo_core)
  add_test(NAME prompt_lookup_test COMMAND prompt_lookup_test)
  set_tests_properties(prompt_lookup_test PROPERTIES LABELS "cpu;core;speculative")

  add_executable(sampling_test tests/core/sampling_test.cpp)
  target_link_libraries(sampling_test PRIVATE gufo_core)
  add_test(NAME sampling_test COMMAND sampling_test)
  set_tests_properties(sampling_test PROPERTIES LABELS "cpu;sampling")

  add_executable(han_script_test tests/core/han_script_test.cpp)
  target_link_libraries(han_script_test PRIVATE gufo_core)
  add_test(NAME han_script_test COMMAND han_script_test)
  set_tests_properties(han_script_test PROPERTIES LABELS "cpu;sampling")

  add_executable(logit_bias_test tests/core/logit_bias_test.cpp)
  target_link_libraries(logit_bias_test PRIVATE gufo_core)
  add_test(NAME logit_bias_test COMMAND logit_bias_test)
  set_tests_properties(logit_bias_test PROPERTIES LABELS "cpu;sampling")

  add_executable(logit_bias_request_test
    tests/cli/logit_bias_request_test.cpp)
  target_link_libraries(logit_bias_request_test PRIVATE gufo_core)
  add_test(NAME logit_bias_request_test COMMAND logit_bias_request_test)
  set_tests_properties(logit_bias_request_test PROPERTIES
    LABELS "cpu;sampling;server")

  add_executable(logprobs_test tests/cli/logprobs_test.cpp)
  target_link_libraries(logprobs_test PRIVATE gufo_core)
  add_test(NAME logprobs_test COMMAND logprobs_test)
  set_tests_properties(logprobs_test PROPERTIES LABELS "cpu;server;api;openai")

  add_executable(openai_chat_test
    tests/cli/openai_chat_test.cpp
    src/cli/serve/openai_chat.cpp
  )
  target_link_libraries(openai_chat_test PRIVATE gufo_core gufo_inkling2_dialect)
  add_test(NAME openai_chat_test COMMAND openai_chat_test)
  set_tests_properties(openai_chat_test PROPERTIES
    LABELS "cpu;server;api;openai;streaming;tools")

  add_executable(loop_detector_test tests/cli/loop_detector_test.cpp)
  target_link_libraries(loop_detector_test PRIVATE gufo_logging)
  add_test(NAME loop_detector_test COMMAND loop_detector_test)
  set_tests_properties(loop_detector_test PROPERTIES LABELS "cpu;server")

  add_executable(quote_tracker_test tests/cli/quote_tracker_test.cpp)
  target_link_libraries(quote_tracker_test PRIVATE gufo_core)
  add_test(NAME quote_tracker_test COMMAND quote_tracker_test)
  set_tests_properties(quote_tracker_test PROPERTIES LABELS "cpu;server;api")

  # the trace suite simulates RLIMIT_FSIZE
  if (NOT WIN32)
  add_executable(trace_test tests/cli/trace_test.cpp)
  target_link_libraries(trace_test PRIVATE gufo_logging gufo_platform)
  add_test(NAME trace_test COMMAND trace_test)
  set_tests_properties(trace_test PROPERTIES LABELS "cpu;server;trace")
  endif()

  # These HTTP/WebSocket suites drive raw POSIX sockets or fork() directly.
  if (NOT WIN32)
  add_executable(collection_jobs_test tests/cli/collection_jobs_test.cpp)
  target_link_libraries(collection_jobs_test PRIVATE gufo_http)
  add_test(NAME collection_jobs_test COMMAND collection_jobs_test)
  set_tests_properties(collection_jobs_test PROPERTIES
    LABELS "cpu;server;abliteration;queue;cancellation" TIMEOUT 60)

  add_executable(http_server_test tests/cli/http_server_test.cpp)
  target_link_libraries(http_server_test PRIVATE gufo_http)
  add_test(NAME http_server_test COMMAND http_server_test)
  set_tests_properties(http_server_test PROPERTIES LABELS "cpu;server;http" TIMEOUT 30)

  add_executable(http_server_signals_test tests/cli/http_server_signals_test.cpp)
  target_link_libraries(http_server_signals_test PRIVATE gufo_http)
  add_test(NAME http_server_signals_test COMMAND http_server_signals_test)
  set_tests_properties(http_server_signals_test
    PROPERTIES LABELS "cpu;server;http" TIMEOUT 60)

  add_executable(audio_websocket_test tests/cli/audio_websocket_test.cpp)
  target_link_libraries(audio_websocket_test PRIVATE gufo_http)
  add_test(NAME audio_websocket_test COMMAND audio_websocket_test)
  set_tests_properties(audio_websocket_test PROPERTIES LABELS "cpu;server;audio" TIMEOUT 30)
  endif()

  add_test(NAME serve_cli_test
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/serve_test.py
      $<TARGET_FILE:gufo>)
  set_tests_properties(serve_cli_test PROPERTIES LABELS "cpu;server;cli" TIMEOUT 30)

  add_test(NAME kernel_resources_parser_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/kernel_resources_test.py)
  set_tests_properties(kernel_resources_parser_test PROPERTIES
    LABELS "cpu;kernels" TIMEOUT 30)

  # Rotated-weight converter on synthetic tensors; needs NumPy, so it stays
  # out of the hosted check-pr set (see cmake/Checks.cmake).
  add_test(NAME rotquant_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/rotquant_test.py)
  set_tests_properties(rotquant_test PROPERTIES
    LABELS "cpu;tools;quantization" TIMEOUT 60)

  # imatrix calibration corpus builder on synthetic rows.
  add_test(NAME rotquant_calibration_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/rotquant_calibration_test.py)
  set_tests_properties(rotquant_calibration_test PROPERTIES
    LABELS "cpu;tools;quantization" TIMEOUT 30)

  # EXL3 conversion tooling: the Kyojin pin, the retained c03 inputs and
  # c02_to_caldata; standard library only.
  add_test(NAME exl3_quant_tools_test
    COMMAND ${Python3_EXECUTABLE} -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/exl3_quant -p "test_*.py")
  set_tests_properties(exl3_quant_tools_test PROPERTIES
    LABELS "cpu;tools;quantization" TIMEOUT 60)

  # Flash-Next serving supervisor (tools/serving/flash_next): fence parsing,
  # host classification, journal deltas and the installer; standard library only.
  add_test(NAME flash_next_serving_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/serving/flash_next -p "test_*.py")
  set_tests_properties(flash_next_serving_test PROPERTIES LABELS "cpu;tools" TIMEOUT 30)

  # R5 coding-set evaluation tools (tools/qwen4exp/coding_eval): code
  # extraction, the test harness on our own snippets, scoring and the request
  # contract; no Docker or server. Standard library only, POSIX process groups.
  if (NOT WIN32)
  add_test(NAME flash_next_coding_eval_test
    COMMAND ${Python3_EXECUTABLE} -B -m unittest discover
      -s ${CMAKE_CURRENT_SOURCE_DIR}/tools/qwen4exp/coding_eval -p "test_*.py")
  set_tests_properties(flash_next_coding_eval_test PROPERTIES LABELS "cpu;tools" TIMEOUT 60)
  endif()

  # Pinned ROCm 10.1 Docker environment (tools/docker); standard library only.
  add_test(NAME pinned_rocm101_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/pinned_rocm101_test.py)
  set_tests_properties(pinned_rocm101_test PROPERTIES LABELS "cpu;tools" TIMEOUT 30)

  add_test(NAME check_docs_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_docs_test.py)
  set_tests_properties(check_docs_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  add_test(NAME check_pr_title_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/check_pr_title_test.py)
  set_tests_properties(check_pr_title_test PROPERTIES LABELS "cpu;docs" TIMEOUT 30)

  # It reads the gufo binary, which Windows does not build yet.
  if(ENGINE_ENABLE_HIP AND TARGET gufo)
    # A compiler update can make a kernel spill with no source change. Clang 23
    # increased the scratch of the Q8 prefill GEMM from 0 to 480 bytes. This
    # test fails if a kernel uses more scratch than the baseline allows. It
    # reads the code objects in the binary and does not use a GPU.
    get_filename_component(GUFO_HIP_BIN_DIR ${CMAKE_HIP_COMPILER} DIRECTORY)
    add_test(NAME kernel_resources_test
      COMMAND ${Python3_EXECUTABLE}
        ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/check-kernel-resources.py
        $<TARGET_FILE:gufo>
        --baseline ${CMAKE_CURRENT_SOURCE_DIR}/tools/ci/kernel-resources.json
        --bundler ${GUFO_HIP_BIN_DIR}/clang-offload-bundler)
    set_tests_properties(kernel_resources_test PROPERTIES
      LABELS "cpu;kernels" TIMEOUT 120)
  endif()

  add_subdirectory(tests/models/qwen4exp)

  if(ENGINE_ENABLE_HIP)
    add_executable(chat_template_hf_token_golden_test
      tests/models/chat_template_hf_token_golden_test.cpp)
    target_link_libraries(chat_template_hf_token_golden_test PRIVATE gufo_core)
    target_compile_definitions(chat_template_hf_token_golden_test PRIVATE
      GUFO_CHAT_TEMPLATE_HF_GOLDENS="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/chat_template_hf_goldens.json")
    add_test(NAME chat_template_hf_token_golden_test
      COMMAND chat_template_hf_token_golden_test)
    set_tests_properties(chat_template_hf_token_golden_test PROPERTIES
      LABELS "gpu;hip;tokenization;chat_template;qwen;external-model"
      SKIP_RETURN_CODE 77)
  endif()

  add_executable(component_text_cache_test
    tests/cli/component_text_cache_test.cpp
    src/cli/serve/text_generation_scheduler.cpp)
  target_link_libraries(component_text_cache_test PRIVATE gufo_cache_fake gufo_core gufo_logging)
  add_test(NAME component_text_cache_test COMMAND component_text_cache_test)
  set_tests_properties(component_text_cache_test PROPERTIES LABELS "cpu;server;cache;state;lifecycle")

  add_executable(persistence_identity_test
    tests/cli/persistence_identity_test.cpp)
  target_link_libraries(persistence_identity_test PRIVATE gufo_core)
  add_test(NAME persistence_identity_test COMMAND persistence_identity_test)
  set_tests_properties(persistence_identity_test PROPERTIES LABELS "cpu;server;cache")

  add_executable(row_block_admission_test tests/cli/row_block_admission_test.cpp)
  target_include_directories(row_block_admission_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME row_block_admission_test COMMAND row_block_admission_test)
  set_tests_properties(row_block_admission_test PROPERTIES LABELS "cpu;cli;cache")

  add_executable(text_model_runner_test
    tests/cli/text_model_runner_test.cpp)
  target_link_libraries(text_model_runner_test PRIVATE gufo_logging gufo_core gufo_cache_fake)
  add_test(NAME text_model_runner_test COMMAND text_model_runner_test)
  set_tests_properties(text_model_runner_test PROPERTIES
    LABELS "cpu;server;runner;cache;state;lifecycle")

  add_executable(logit_sampler_test tests/cli/logit_sampler_test.cpp)
  target_link_libraries(logit_sampler_test PRIVATE gufo_core)
  add_test(NAME logit_sampler_test COMMAND logit_sampler_test)
  set_tests_properties(logit_sampler_test PROPERTIES
    LABELS "cpu;server;sampling")

  add_executable(text_generation_scheduler_test
    tests/cli/text_generation_scheduler_test.cpp
    src/cli/serve/text_generation_scheduler.cpp)
  target_link_libraries(text_generation_scheduler_test PRIVATE gufo_logging gufo_core gufo_cache_fake)
  add_test(NAME text_generation_scheduler_test
    COMMAND text_generation_scheduler_test)
  set_tests_properties(text_generation_scheduler_test PROPERTIES
    LABELS "cpu;server;scheduler;queue;state;lifecycle;cancellation")

  add_executable(prompt_cli_test
    tests/cli/prompt_test.cpp
  )
  target_link_libraries(prompt_cli_test PRIVATE gufo_llm_cli)

  add_test(NAME prompt_cli_test COMMAND prompt_cli_test)
  set_tests_properties(prompt_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(bench_cli_test
    tests/cli/bench_test.cpp
  )
  target_link_libraries(bench_cli_test PRIVATE gufo_llm_cli)

  add_test(NAME bench_cli_test COMMAND bench_cli_test)
  set_tests_properties(bench_cli_test PROPERTIES LABELS "cpu;server;cli")

  add_executable(kv_cache_type_test tests/cli/kv_cache_type_test.cpp)
  target_link_libraries(kv_cache_type_test PRIVATE gufo_text_models)
  add_test(NAME kv_cache_type_test COMMAND kv_cache_type_test)
  set_tests_properties(kv_cache_type_test PROPERTIES LABELS "cpu;cli;kv")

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

  add_test(NAME serving_bench_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/serving_bench_test.py)
  set_tests_properties(serving_bench_test PROPERTIES
    LABELS "cpu;tools;server;benchmarks;statistics;json")

  add_test(NAME functional_runner_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_runner.py)
  set_tests_properties(functional_runner_test PROPERTIES LABELS "cpu;server;functional")
  add_test(NAME cache_workloads_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/test_cache_workloads.py)
  set_tests_properties(cache_workloads_test PROPERTIES LABELS "cpu;server;functional")
  # the fault runner needs the Linux-only gate library
  if (NOT WIN32)
  add_test(NAME cache_disk_faults_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/functional/cache_disk_faults_test.py
      $<TARGET_FILE:cache_disk_faults>
      $<TARGET_FILE:cache_disk_faults_writer>)
  set_tests_properties(cache_disk_faults_test PROPERTIES LABELS "cpu;server;functional")
  endif()

  add_test(NAME speculative_corpus_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/speculative_corpus_test.py)
  set_tests_properties(speculative_corpus_test PROPERTIES
    LABELS "cpu;tools;benchmarks;speculative;qwen")

  add_test(NAME prof_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/prof_test.py)
  set_tests_properties(prof_test PROPERTIES
    LABELS "cpu;tools;profiling")

  add_executable(gpu_queues_test tests/diagnostics/gpu_queues_test.cpp)
  target_link_libraries(gpu_queues_test PRIVATE gufo_diagnostics gufo_platform)
  add_test(NAME gpu_queues_test COMMAND gpu_queues_test)
  set_tests_properties(gpu_queues_test PROPERTIES LABELS "cpu;diagnostics;serving")

  add_executable(bandwidth_test tests/diagnostics/bandwidth_test.cpp)
  target_compile_definitions(bandwidth_test PRIVATE TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(bandwidth_test PRIVATE gufo_diagnostics)

  add_test(NAME bandwidth_test COMMAND bandwidth_test)
  set_tests_properties(bandwidth_test PROPERTIES LABELS "cpu;diagnostics;bandwidth;bandwidth_schema;bandwidth_correctness")

  add_executable(allocation_benchmark_test
    tests/diagnostics/allocation_benchmark_test.cpp)
  target_compile_definitions(allocation_benchmark_test PRIVATE
    TEST_FIXTURES_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/diagnostics")
  target_link_libraries(allocation_benchmark_test PRIVATE gufo_diagnostics)
  add_test(NAME allocation_benchmark_test COMMAND allocation_benchmark_test)
  set_tests_properties(allocation_benchmark_test PROPERTIES
    LABELS "gpu;hip;gfx1151;diagnostics;allocation;opt-c091")

  add_executable(weight_tensors_test tests/core/weight_tensors_test.cpp)
  target_link_libraries(weight_tensors_test PRIVATE gufo_core)
  add_test(NAME weight_tensors_test COMMAND weight_tensors_test)
  set_tests_properties(weight_tensors_test PROPERTIES LABELS "cpu;core;safetensors")

  # the prefetch fixture uses mkstemp and mmap
  if (NOT WIN32)
  add_executable(gguf_reader_test tests/core/gguf_reader_test.cpp)
  target_link_libraries(gguf_reader_test PRIVATE gufo_core)

  add_test(NAME gguf_reader_test COMMAND gguf_reader_test)
  set_tests_properties(gguf_reader_test PROPERTIES LABELS "cpu;core;gguf;model_config")
  endif()

  # mkdtemp fixtures
  if (NOT WIN32)
  add_executable(lora_adapter_test tests/core/adapt/lora_adapter_test.cpp)
  target_link_libraries(lora_adapter_test PRIVATE gufo_core)
  add_test(NAME lora_adapter_test COMMAND lora_adapter_test)
  set_tests_properties(lora_adapter_test PROPERTIES LABELS "cpu;core;adapt")
  endif()

  add_executable(session_adaptation_test
    tests/core/adapt/session_adaptation_test.cpp)
  target_link_libraries(session_adaptation_test PRIVATE gufo_core)
  add_test(NAME session_adaptation_test COMMAND session_adaptation_test)
  set_tests_properties(session_adaptation_test PROPERTIES
    LABELS "cpu;core;adapt")

  # the digest-cache case restores mtimes with utimensat
  if (NOT WIN32)
  add_executable(gguf_identity_test tests/core/gguf_identity_test.cpp)
  target_link_libraries(gguf_identity_test PRIVATE gufo_core)

  add_test(NAME gguf_identity_test COMMAND gguf_identity_test)
  set_tests_properties(gguf_identity_test PROPERTIES LABELS "cpu;core;gguf")
  endif()

  add_executable(minimax_h3_runtime_test
    tests/models/minimax_h3_runtime_test.cpp)
  target_link_libraries(minimax_h3_runtime_test PRIVATE gufo_minimax_h3)
  add_test(NAME minimax_h3_runtime_test COMMAND minimax_h3_runtime_test)
  set_tests_properties(minimax_h3_runtime_test PROPERTIES
    LABELS "cpu;models;minimax-h3;safetensors;residency;failure-injection")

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

  add_executable(ggml_dequant_test tests/core/ggml_dequant_test.cpp)
  target_link_libraries(ggml_dequant_test PRIVATE gufo_core)

  add_test(NAME ggml_dequant_test COMMAND ggml_dequant_test)
  set_tests_properties(ggml_dequant_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(quant_rotation_test tests/core/quant/rotation_test.cpp)
  target_link_libraries(quant_rotation_test PRIVATE gufo_core)
  add_test(NAME quant_rotation_test COMMAND quant_rotation_test)
  set_tests_properties(quant_rotation_test PROPERTIES
    LABELS "cpu;core;quant;rotation")

  add_executable(quant_exl3_format_test tests/core/quant/exl3_format_test.cpp)
  target_link_libraries(quant_exl3_format_test PRIVATE gufo_core)
  add_test(NAME quant_exl3_format_test COMMAND quant_exl3_format_test)
  set_tests_properties(quant_exl3_format_test PROPERTIES
    LABELS "cpu;core;quant;exl3")

  add_executable(quant_exl3_coverage_test
    tests/core/quant/exl3_coverage_test.cpp)
  target_link_libraries(quant_exl3_coverage_test PRIVATE gufo_core)
  add_test(NAME quant_exl3_coverage_test COMMAND quant_exl3_coverage_test)
  set_tests_properties(quant_exl3_coverage_test PROPERTIES
    LABELS "cpu;core;quant;exl3")

  # Upstream ExLlamaV3 comparison (tools/qwen27b/rq_quality/exl3/dump_ref.py).
  add_executable(quant_exl3_upstream_test
    tests/core/quant/exl3_upstream_test.cpp)
  target_link_libraries(quant_exl3_upstream_test PRIVATE gufo_core)
  if(EXISTS ${CMAKE_SOURCE_DIR}/tests/core/quant/exl3_upstream_synth.json)
    add_test(NAME quant_exl3_upstream_test COMMAND quant_exl3_upstream_test
      ${CMAKE_SOURCE_DIR}/tests/core/quant/exl3_upstream_synth.json)
    set_tests_properties(quant_exl3_upstream_test PROPERTIES
      LABELS "cpu;core;quant;exl3")
  endif()

  add_executable(ggml_gemm_parity_test tests/core/ggml_gemm_parity_test.cpp)
  target_link_libraries(ggml_gemm_parity_test PRIVATE gufo_core)

  add_test(NAME ggml_gemm_parity_test COMMAND ggml_gemm_parity_test)
  set_tests_properties(ggml_gemm_parity_test PROPERTIES LABELS "cpu;core;quant")

  add_executable(exact_token_test tests/quality/exact_token_test.cpp)
  target_link_libraries(exact_token_test PRIVATE gufo_core)
  add_test(NAME exact_token_test COMMAND exact_token_test)
  set_tests_properties(exact_token_test PROPERTIES LABELS "cpu;quality;tokens")

  add_executable(eval_regrade_test tests/quality/eval_regrade_test.cpp)
  target_link_libraries(eval_regrade_test PRIVATE gufo_core)
  add_test(NAME eval_regrade_test COMMAND eval_regrade_test)
  set_tests_properties(eval_regrade_test PROPERTIES LABELS "cpu;quality;eval")

  # The pinned capability cases `gufo eval` ships, imported from antirez/ds4.
  add_executable(eval_dataset_test tests/quality/eval_dataset_test.cpp)
  target_compile_definitions(eval_dataset_test PRIVATE
    GUFO_EVAL_TEST_DATA="${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json")
  target_link_libraries(eval_dataset_test PRIVATE gufo_core)
  add_test(NAME eval_dataset_test COMMAND eval_dataset_test)
  set_tests_properties(eval_dataset_test PROPERTIES
    LABELS "cpu;quality;eval;dataset;extractor")

  add_test(NAME eval_dataset_provenance_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/quality/eval_dataset_test.py)
  set_tests_properties(eval_dataset_provenance_test PROPERTIES
    LABELS "cpu;quality;eval;dataset;provenance;license")

  add_test(NAME eval_http_test
    COMMAND ${Python3_EXECUTABLE}
      ${CMAKE_CURRENT_SOURCE_DIR}/tests/tools/test_eval_http.py
      --gufo $<TARGET_FILE:gufo>
      --data ${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/eval/antirez-ds4.json)
  set_tests_properties(eval_http_test PROPERTIES
    LABELS "cpu;quality;eval;http;cli;server")

  # The eval client fixture drives raw POSIX sockets directly.
  if (NOT WIN32)
  add_executable(eval_http_client_test
    tests/quality/eval_http_client_test.cpp src/eval/http_client.cpp)
  target_include_directories(eval_http_client_test PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(eval_http_client_test PRIVATE CURL::libcurl Threads::Threads)
  add_test(NAME eval_http_client_test COMMAND eval_http_client_test)
  set_tests_properties(eval_http_client_test PROPERTIES LABELS "cpu;quality;eval;http")
  endif()

  add_executable(kernel_bench_test tests/benchmarks/kernel_bench_test.cpp)
  target_link_libraries(kernel_bench_test PRIVATE gufo_kernel_bench_support)
  add_test(NAME kernel_bench_test COMMAND kernel_bench_test)
  set_tests_properties(kernel_bench_test PROPERTIES
    LABELS "cpu;benchmarks;statistics;json")

  # the publish suite drives descriptors through dup2
  if (NOT WIN32)
  add_executable(platform_publish_test
    tests/core/platform_publish_test.cpp src/core/platform/publish.cpp)
  target_link_libraries(platform_publish_test PRIVATE Threads::Threads)
  if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_options(platform_publish_test PRIVATE "-Wl,--wrap=fsync")
  endif()
  add_test(NAME platform_publish_test COMMAND platform_publish_test)
  set_tests_properties(platform_publish_test PROPERTIES LABELS "cpu;platform")
  endif()

  # the prefault fixture maps pages with mmap
  if (NOT WIN32)
  add_executable(platform_prefault_test tests/core/platform_prefault_test.cpp)
  target_link_libraries(platform_prefault_test PRIVATE Threads::Threads)
  add_test(NAME platform_prefault_test COMMAND platform_prefault_test)
  set_tests_properties(platform_prefault_test PROPERTIES LABELS "cpu;platform")
  endif()

  include(cmake/PlatformTests.cmake)

  add_executable(hipblaslt_plan_cache_test
    tests/core/hipblaslt_plan_cache_test.cpp)
  target_link_libraries(hipblaslt_plan_cache_test PRIVATE gufo_core)
  add_test(NAME hipblaslt_plan_cache_test COMMAND hipblaslt_plan_cache_test)
  set_tests_properties(hipblaslt_plan_cache_test PROPERTIES
    LABELS "cpu;hipblaslt;cache")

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

    add_executable(vision_attention_test tests/core/vision_attention_test.hip)
    target_link_libraries(vision_attention_test PRIVATE gufo_core hip::host roc::hipblas)
    add_test(NAME vision_attention_test COMMAND vision_attention_test)
    set_tests_properties(vision_attention_test PROPERTIES LABELS "hip;gpu;attention;vision")

    add_executable(attention_q8_test tests/core/attention_q8_test.hip)
    target_link_libraries(attention_q8_test PRIVATE gufo_core hip::host)
    add_test(NAME attention_q8_test COMMAND attention_q8_test)
    set_tests_properties(attention_q8_test PROPERTIES LABELS "hip;gpu;attention")

    add_executable(hip_memory_visibility_test
      tests/core/hip_memory_visibility_test.hip)
    target_link_libraries(hip_memory_visibility_test PRIVATE gufo_core hip::host)
    add_test(NAME hip_memory_visibility_test COMMAND hip_memory_visibility_test)
    add_test(NAME hip_memory_visibility_restricted_test
      COMMAND hip_memory_visibility_test --deny-long-term-pins)
    add_test(NAME hip_memory_visibility_driver_test COMMAND hip_memory_visibility_test)
    set_tests_properties(hip_memory_visibility_test hip_memory_visibility_restricted_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=1")
    set_tests_properties(hip_memory_visibility_driver_test PROPERTIES
      LABELS "gpu;hip;gfx1151"
      ENVIRONMENT "HSA_USERPTR_FOR_PAGED_MEM=0")

    add_executable(scratch_arena_gpu_test tests/core/scratch_arena_gpu_test.hip)
    target_link_libraries(scratch_arena_gpu_test PRIVATE gufo_hip_host hip::host)
    add_test(NAME scratch_arena_gpu_test COMMAND scratch_arena_gpu_test)
    set_tests_properties(scratch_arena_gpu_test PROPERTIES
      LABELS "gpu;hip;gfx1151" TIMEOUT 120)

    add_executable(snapshot_frontier_test tests/core/snapshot_frontier_test.cpp)
    target_link_libraries(snapshot_frontier_test PRIVATE gufo_hip_host)
    add_test(NAME snapshot_frontier_test COMMAND snapshot_frontier_test)
    set_tests_properties(snapshot_frontier_test PROPERTIES LABELS "cpu;core;cache")

    add_executable(snapshot_copy_test tests/core/snapshot_copy_test.cpp)
    target_link_libraries(snapshot_copy_test PRIVATE gufo_core hip::host)
    add_test(NAME snapshot_copy_test COMMAND snapshot_copy_test)
    set_tests_properties(snapshot_copy_test PROPERTIES LABELS "gpu;hip;gfx1151")

    add_executable(hip_weight_upload_test tests/core/hip_weight_upload_test.cpp)
    target_link_libraries(hip_weight_upload_test PRIVATE gufo_core)
    add_test(NAME hip_weight_upload_test COMMAND hip_weight_upload_test)
    set_tests_properties(hip_weight_upload_test PROPERTIES LABELS "hip;gpu;gfx1151")

    add_executable(ggml_indexed_test tests/kernels/ggml_indexed_test.cpp)
    target_link_libraries(ggml_indexed_test PRIVATE gufo_core hip::host)
    add_test(NAME ggml_indexed_test COMMAND ggml_indexed_test)
    set_tests_properties(ggml_indexed_test PROPERTIES LABELS "gpu;hip;gfx1151;quant")

    add_executable(hipblaslt_runtime_cache_test
      tests/kernels/hipblaslt_runtime_cache_test.cpp)
    target_link_libraries(hipblaslt_runtime_cache_test PRIVATE
      gufo_core hip::host)
    add_test(NAME hipblaslt_runtime_cache_test
      COMMAND hipblaslt_runtime_cache_test)
    set_tests_properties(hipblaslt_runtime_cache_test PROPERTIES
      LABELS "hip;gpu;hipblaslt;cache")

    add_executable(persistent_deltanet_test
      tests/kernels/persistent_deltanet_test.cpp)
    target_link_libraries(persistent_deltanet_test PRIVATE gufo_core hip::host)
    add_test(NAME persistent_deltanet_test COMMAND persistent_deltanet_test)
    set_tests_properties(persistent_deltanet_test PROPERTIES
      LABELS "hip;gpu;kernels;deltanet;speculative")

    add_executable(gfx1151_acceptance_test tests/benchmarks/gfx1151_acceptance_test.cpp)
    target_link_libraries(gfx1151_acceptance_test PRIVATE gufo_core hip::host roc::hipblas roc::rocblas)
    add_test(NAME gfx1151_acceptance_test COMMAND gfx1151_acceptance_test)
    set_tests_properties(gfx1151_acceptance_test PROPERTIES LABELS "hip;gpu;benchmarks")

  endif()

  if (ENGINE_ENABLE_HIP)
    add_test(NAME gufo_gpu_probe COMMAND gufo)
    set_tests_properties(gufo_gpu_probe PROPERTIES
      LABELS "platform;probe;hip;gpu")
  else()
    add_test(NAME gufo_cpu_probe COMMAND gufo)
    set_tests_properties(gufo_cpu_probe PROPERTIES
      LABELS "platform;probe;cpu")
  endif()
endif()

if (BUILD_TESTING)
  include(cmake/Checks.cmake)
endif()
