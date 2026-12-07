#include "src/families/qwen/qwen2_bpe.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/stringpiece.h>
#include <unicode/unistr.h>

#include <istream>
#include <memory>
#include <stdexcept>

namespace gufo::models::qwen {

std::vector<std::string> Qwen2Pieces(std::string_view input) {
  static const auto pattern = [] {
    UErrorCode status = U_ZERO_ERROR;
    std::unique_ptr<icu::RegexPattern> compiled(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(
            R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)"),
        0, status));
    if (U_FAILURE(status) || !compiled)
      throw std::runtime_error("cannot compile Qwen2 tokenizer regex");
    return compiled;
  }();
  UErrorCode status = U_ZERO_ERROR;
  const auto* nfc = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status))
    throw std::runtime_error("cannot initialize Qwen2 NFC normalization");
  icu::UnicodeString normalized;
  nfc->normalize(icu::UnicodeString::fromUTF8(icu::StringPiece(input)),
                 normalized, status);
  std::unique_ptr<icu::RegexMatcher> matcher(
      pattern->matcher(normalized, status));
  if (U_FAILURE(status) || !matcher)
    throw std::runtime_error("cannot initialize Qwen2 pre-tokenization");
  std::vector<std::string> pieces;
  while (matcher->find(status)) {
    matcher->group(status).toUTF8String(pieces.emplace_back());
  }
  if (U_FAILURE(status))
    throw std::runtime_error("Qwen2 pre-tokenization failed");
  return pieces;
}

void ReadQwen2Merges(std::istream& input,
                     const std::function<void(const std::string&)>& consume) {
  bool first = true;
  std::string line;
  while (std::getline(input, line)) {
    if (line.ends_with('\r'))
      line.pop_back();
    const bool header =
        first && (line == "#version: 0.2" || line == "#version: 0.1");
    first = false;
    if (!line.empty() && !header)
      consume(line);
  }
  if (input.bad())
    throw std::runtime_error("cannot read Qwen2 tokenizer merges");
}

}  // namespace gufo::models::qwen
