#ifndef GUFO_SERVER_AUDIO_STREAM_HPP_
#define GUFO_SERVER_AUDIO_STREAM_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>

#include "src/core/base64.hpp"

namespace gufo::server {

// An empty result for nonempty input reports an invalid waveform.
inline std::string EncodePcm16(std::span<const float> samples) {
  std::string bytes;
  bytes.reserve(samples.size() * 2);
  for (const float sample : samples) {
    if (!std::isfinite(sample))
      return {};
    const auto value = static_cast<std::uint16_t>(
        static_cast<std::int16_t>(std::clamp(sample, -1.0F, 1.0F) * 32767.0F));
    bytes.push_back(static_cast<char>(value & 255));
    bytes.push_back(static_cast<char>(value >> 8));
  }
  return bytes;
}

inline std::string EncodeAudioBase64(std::string_view bytes) {
  constexpr std::string_view alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string encoded;
  encoded.reserve((bytes.size() + 2) / 3 * 4);
  for (std::size_t i = 0; i < bytes.size(); i += 3) {
    const auto a = static_cast<unsigned char>(bytes[i]);
    const auto b =
        i + 1 < bytes.size() ? static_cast<unsigned char>(bytes[i + 1]) : 0;
    const auto c =
        i + 2 < bytes.size() ? static_cast<unsigned char>(bytes[i + 2]) : 0;
    encoded.push_back(alphabet[a >> 2]);
    encoded.push_back(alphabet[((a & 3) << 4) | (b >> 4)]);
    encoded.push_back(
        i + 1 < bytes.size() ? alphabet[((b & 15) << 2) | (c >> 6)] : '=');
    encoded.push_back(i + 2 < bytes.size() ? alphabet[c & 63] : '=');
  }
  return encoded;
}

// Strict canonical base64, with an allocation bound supplied by the caller.
inline bool DecodeAudioBase64(std::string_view text, std::size_t limit,
                              std::string* bytes) {
  bytes->clear();
  if (text.size() / 4 > (limit + 2) / 3)
    return false;
  return DecodeBase64(text, *bytes) && bytes->size() <= limit;
}

}  // namespace gufo::server

#endif  // GUFO_SERVER_AUDIO_STREAM_HPP_
