#ifndef GUFO_CORE_MEDIA_SYNTHESIS_HPP_
#define GUFO_CORE_MEDIA_SYNTHESIS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/core/media/audio.hpp"

namespace gufo::media {

enum class ModelVariant : std::uint8_t {
  kBase,
  kVoiceDesign,
  kCustomVoice,
  kUnsupported,
};

struct SamplingOptions {
  bool sample{true};
  std::uint32_t seed{42};
  std::size_t top_k{50};
  float temperature{0.9F};
  float top_p{1.0F};
  bool predictor_sample{true};
  std::size_t predictor_top_k{50};
  float predictor_temperature{0.9F};
  float predictor_top_p{1.0F};
  float repetition_penalty{1.05F};
};

[[nodiscard]] bool ValidSamplingOptions(const SamplingOptions& options);

struct SynthesisRequest {
  std::string text;
  std::string speaker{"vivian"};
  std::string language{"english"};
  std::string instruct;
  AudioBuffer reference_audio;
  std::string reference_text;
  bool speaker_embedding_only{false};
  std::size_t max_new_tokens{3000};
  SamplingOptions sampling;
  // Called with newly generated mono audio at 24 kHz. Returning false cancels
  // generation. Streaming results retain codes but do not buffer the waveform.
  std::function<bool(std::span<const float>)> on_audio{};
};

struct SynthesisResult {
  std::uint32_t sample_rate{0};
  std::uint32_t code_groups{0};
  std::vector<float> samples;
  // Frame-major [frames, code_groups].
  std::vector<std::int32_t> codes;
  std::size_t sample_count{0};
};

using CancellationCheck = std::function<bool()>;

using Synthesizer =
    std::function<bool(const SynthesisRequest&, const CancellationCheck&,
                       SynthesisResult*, std::string*)>;
struct SpeechVoices {
  ModelVariant variant{ModelVariant::kCustomVoice};
  std::string model_id;
  std::vector<std::string> voices;
};
struct SynthesisFactory {
  bool (*describe)(const std::filesystem::path&, bool validate, SpeechVoices&);
  Synthesizer (*open)(const std::filesystem::path&, std::size_t context,
                      ModelVariant, std::string* error);
};
std::span<const SynthesisFactory> SynthesisEntries();
}  // namespace gufo::media

#endif  // GUFO_CORE_MEDIA_SYNTHESIS_HPP_
