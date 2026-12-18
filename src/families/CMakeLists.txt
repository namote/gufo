target_sources(gufo_core PRIVATE
  qwen/vision/native_weights.cpp
  qwen/qwen2_bpe.cpp
  qwen/dflash/weights.cpp
  qwen/dflash/safetensors.cpp
  qwen/vision/config.cpp
  qwen/vision/image_cache.cpp
  qwen/vision/prompt.cpp
  qwen/vision/video.cpp
  qwen/tokenizer.cpp
  qwen/chat_template.cpp
  qwen/chat_template_artifact.cpp
  qwen/chat_template_qwen4.cpp
  qwen/native_pack.cpp
  mistral/native_checkpoint.cpp)

if (ENGINE_ENABLE_HIP)
  target_sources(gufo_core PRIVATE
    qwen/vision/encoder.hip
    qwen/vision/device_input.hip
    qwen/vision/unpack_qg.hip
    qwen/vision/rope_ops.hip
    qwen/dflash/model.cpp
    qwen/dflash/executor.cpp
    qwen/dflash/batch.cpp
    qwen/dflash/backend.cpp)
  target_sources(gufo_text_models PRIVATE
    qwen/runner_prompt.cpp)
endif()
