#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>

namespace gufo::tokenization {

// The GPT-2 alphabet assigns each of the 256 byte values one printable
// Unicode scalar. Vocabularies record the UTF-8 spelling of those scalars.
struct ByteAlphabet {
  std::array<std::string, 256> spellings;
  std::unordered_map<char32_t, uint8_t> bytes;
  ByteAlphabet() {
    char32_t next = 256;
    for (unsigned b = 0; b < spellings.size(); ++b) {
      const bool direct =
          (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
      const char32_t cp = direct ? b : next++;
      if (cp < 128)
        spellings[b].push_back(char(cp));
      else {
        spellings[b].push_back(char(0xc0 | (cp >> 6)));
        spellings[b].push_back(char(0x80 | (cp & 63)));
      }
      bytes.emplace(cp, b);
    }
  }
  static const ByteAlphabet& Get() {
    static const ByteAlphabet alphabet;
    return alphabet;
  }
};
inline const std::string& ByteToGpt2Utf8(uint8_t b) {
  return ByteAlphabet::Get().spellings[b];
}
inline bool DecodeByteSpelling(std::string_view text, std::string& result,
                               bool preserve_unknown) {
  result.clear();
  result.reserve(text.size());
  const auto& bytes = ByteAlphabet::Get().bytes;
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<uint8_t>(text[i]);
    char32_t cp = lead;
    size_t n = 1;
    if ((lead & 0xe0) == 0xc0 && text.size() - i >= 2) {
      n = 2;
      cp = lead & 31;
    } else if ((lead & 0xf0) == 0xe0 && text.size() - i >= 3) {
      n = 3;
      cp = lead & 15;
    } else if (preserve_unknown && (lead & 0xf8) == 0xf0 &&
               text.size() - i >= 4) {
      n = 4;
      cp = lead & 7;
    } else if (lead >= 128 && !preserve_unknown)
      return false;
    for (size_t j = 1; j < n; ++j)
      cp = (cp << 6) | (static_cast<uint8_t>(text[i + j]) & 63);
    if (const auto byte = bytes.find(cp); byte != bytes.end())
      result.push_back(char(byte->second));
    else if (preserve_unknown)
      result.append(text.substr(i, n));
    else
      return false;
    i += n;
  }
  return true;
}
inline std::string UnescapeGpt2Bytes(std::string_view text) {
  std::string result;
  DecodeByteSpelling(text, result, true);
  return result;
}
}  // namespace gufo::tokenization
