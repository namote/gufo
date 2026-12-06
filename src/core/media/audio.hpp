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
