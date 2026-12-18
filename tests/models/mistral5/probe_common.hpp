#ifndef GUFO_TESTS_MODELS_MISTRAL5_PROBE_COMMON_HPP_
#define GUFO_TESTS_MODELS_MISTRAL5_PROBE_COMMON_HPP_

// Token parsing, NLL and dumps shared by the reference and device probes:
// both write the same binary dumps (F32 per position, back to back).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace gufo::tests::mistral5 {

inline std::vector<std::int32_t> ParseTokens(
    std::string text, void (*usage)(const std::string&)) {
  std::replace(text.begin(), text.end(), ',', ' ');
  std::istringstream in(text);
  std::vector<std::int32_t> out;
  std::string word;
  while (in >> word) {
    std::size_t used = 0;
    long value = 0;
    try {
      value = std::stol(word, &used);
    } catch (const std::exception&) {
      used = 0;
    }
    if (used != word.size() || value < 0 || value > INT32_MAX)
      usage("bad token id \"" + word + "\"");
    out.push_back(static_cast<std::int32_t>(value));
  }
  return out;
}

// -log softmax(logits)[target], in double.
inline double Nll(const std::vector<float>& logits, std::int32_t target) {
  const float top = *std::max_element(logits.begin(), logits.end());
  double sum = 0.0;
  for (const float l : logits)
    sum += std::exp(static_cast<double>(l) - top);
  return std::log(sum) - (static_cast<double>(logits[target]) - top);
}

inline std::int32_t Argmax(const std::vector<float>& logits) {
  return static_cast<std::int32_t>(
      std::max_element(logits.begin(), logits.end()) - logits.begin());
}

inline void Dump(std::ofstream& out, std::span<const float> values) {
  if (out.is_open())
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size_bytes()));
}

}  // namespace gufo::tests::mistral5

#endif  // GUFO_TESTS_MODELS_MISTRAL5_PROBE_COMMON_HPP_
