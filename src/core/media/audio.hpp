#ifndef GUFO_CORE_MEDIA_AUDIO_HPP_
#define GUFO_CORE_MEDIA_AUDIO_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::media {

struct AudioBuffer {
  std::uint32_t sample_rate{0};
  std::uint32_t channels{0};
  // Interleaved float samples.
  std::vector<float> samples;
};

struct WavInput {
  std::uint32_t maximum_seconds;
  bool allow_wide_pcm;
  const char* null_output;
  const char* invalid_header;
  const char* truncated;
  const char* invalid_format_chunk;
  const char* unsupported_format;
  const char* unsupported_samples;
  const char* too_long;
  const char* nonfinite_samples;
};

[[nodiscard]] bool DecodeWav(std::span<const std::byte> bytes,
                             const WavInput& input, AudioBuffer* output,
                             std::string* error = nullptr);

[[nodiscard]] bool DecodeBase64Wav(std::string_view encoded,
                                   AudioBuffer* output,
                                   std::string* error = nullptr);

[[nodiscard]] bool DecodeReferenceWav(std::span<const std::byte> bytes,
                                      AudioBuffer* output,
                                      std::string* error = nullptr);

[[nodiscard]] std::vector<float> ResampleMono(const AudioBuffer& audio,
                                              std::uint32_t output_sample_rate);

}  // namespace gufo::media

#endif  // GUFO_CORE_MEDIA_AUDIO_HPP_
