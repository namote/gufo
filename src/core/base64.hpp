#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace gufo {

/// Appends the bytes of padded standard-alphabet base64 (RFC 4648 section 4)
/// to `output`, whose value type is constructible from a byte value. Only
/// the canonical spelling is accepted: the length is a multiple of four,
/// padding appears only at the end and unused bits are zero. On failure the
/// return is false and `output` may hold a partial result.
template<class Output>
[[nodiscard]] bool DecodeBase64(std::string_view encoded, Output& output) {
  static constexpr auto kDigits = [] {
    std::array<std::int8_t, 256> digits{};
    digits.fill(-1);
    constexpr std::string_view alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (std::size_t i = 0; i < alphabet.size(); ++i)
      digits[static_cast<unsigned char>(alphabet[i])] =
          static_cast<std::int8_t>(i);
    return digits;
  }();
  using Byte = typename Output::value_type;
  if (encoded.size() % 4 != 0)
    return false;
  for (std::size_t offset = 0; offset < encoded.size(); offset += 4) {
    const bool last = offset + 4 == encoded.size();
    std::uint32_t bits = 0;
    unsigned padding = 0;
    for (unsigned j = 0; j < 4; ++j) {
      const char c = encoded[offset + j];
      if (c == '=') {
        if (!last || j < 2)
          return false;
        ++padding;
        bits <<= 6U;
        continue;
      }
      const auto digit = kDigits[static_cast<unsigned char>(c)];
      if (digit < 0 || padding != 0)
        return false;
      bits = (bits << 6U) | static_cast<std::uint32_t>(digit);
    }
    if ((padding == 1 && (bits & 0xffU) != 0) ||
        (padding == 2 && (bits & 0xffffU) != 0))
      return false;
    output.push_back(static_cast<Byte>(bits >> 16U));
    if (padding < 2)
      output.push_back(static_cast<Byte>((bits >> 8U) & 0xffU));
    if (padding == 0)
      output.push_back(static_cast<Byte>(bits & 0xffU));
  }
  return true;
}

}  // namespace gufo
