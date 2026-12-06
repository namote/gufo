#pragma once
#include "src/core/media/audio.hpp"

namespace gufo::models::qwen3_tts {
using media::AudioBuffer;
using media::DecodeBase64Wav;
using media::ResampleMono;
inline constexpr std::size_t kSpeakerMelBins = 128;
struct SpeakerFeatures {
  std::vector<float> values;
  std::size_t frames{0};
};

SpeakerFeatures ComputeSpeakerFeatures(const AudioBuffer& audio);

inline bool DecodeWav(std::span<const std::byte> bytes, AudioBuffer* output,
                      std::string* error = nullptr) {
  return media::DecodeReferenceWav(bytes, output, error);
}
}  // namespace gufo::models::qwen3_tts
