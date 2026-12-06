#pragma once
#include "src/core/media/audio.hpp"

namespace gufo::models::qwen3_tts {
using media::AudioBuffer;
using media::DecodeBase64Wav;
using media::ResampleMono;
inline bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
                      std::string* error = nullptr) {
  return media::DecodeReferenceWav(bytes, output, error);
}
}  // namespace gufo::models::qwen3_tts
