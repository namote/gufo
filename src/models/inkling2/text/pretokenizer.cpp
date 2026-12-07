#include "src/models/inkling2/text/pretokenizer.hpp"

#include <unicode/regex.h>
#include <unicode/utf8.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace inkling2::text {
namespace {

#include "src/models/inkling2/text/unicode_sets.inc"

// tokenizer.json requests an isolated split. No normalization or whitespace
// trimming may run before byte-level BPE.
const icu::RegexPattern& PiecePattern() {
  static const auto pattern = [] {
    UErrorCode status = U_ZERO_ERROR;
    const std::string letters = std::string(kUpper) + kLower + kUncased;
    const std::string upper =
        "[" + std::string(kUpper) + kUncased + kMark + "]";
    const std::string lower =
        "[" + std::string(kLower) + kUncased + kMark + "]";
    const std::string prefix = "[^\\r\\n" + letters + kNumber + "]?";
    // The Unicode 16 White_Space property. Case-folding an ASCII suffix
    // only adds U+017F (long s) to its ASCII upper/lower spellings.
    const std::string space =
        R"(\x09-\x0D\x20\x85\xA0\u1680\u2000-\u200A\u2028\u2029\u202F\u205F\u3000)";
    const std::string ws = "[" + space + "]";
    const std::string contraction =
        R"(('[sS\u017F]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?)";
    const std::string pattern =
        prefix + upper + "*" + lower + "+" + contraction + "|" + prefix +
        upper + "+" + lower + "*" + contraction + "|[" + kNumber +
        "]{1,3}| ?[^" + space + letters + kNumber + "]+[\\r\\n/]*|" + ws +
        "*[\\r\\n]+|" + ws + "+(?![^" + space + "])|" + ws + "+";
    auto out = std::unique_ptr<icu::RegexPattern>(icu::RegexPattern::compile(
        icu::UnicodeString::fromUTF8(pattern), 0, status));
    if (U_FAILURE(status))
      throw std::runtime_error(u_errorName(status));
    return out;
  }();
  return *pattern;
}
}  // namespace

void SplitPieces(std::string_view text,
                 std::vector<std::pair<std::uint32_t, std::uint32_t>>* out) {
  icu::UnicodeString scalars;
  std::vector<std::uint32_t> offsets{0};
  for (size_t i = 0; i < text.size();) {
    const auto start = i;
    UChar32 cp;
    U8_NEXT(text.data(), i, text.size(), cp);
    if (cp < 0) {
      // Each invalid input byte is a separate non-letter. Replacements are
      // used only for matching; the caller tokenizes the original bytes.
      i = start + 1;
      cp = 0xfffd;
    }
    scalars.append(cp);
    if (U16_LENGTH(cp) == 2)
      offsets.push_back(start);
    offsets.push_back(i);
  }
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<icu::RegexMatcher> matcher(
      PiecePattern().matcher(scalars, status));
  if (U_FAILURE(status))
    throw std::runtime_error(u_errorName(status));
  matcher->setStackLimit(0, status);
  while (matcher->find(status))
    out->emplace_back(offsets[matcher->start(status)],
                      offsets[matcher->end(status)]);
  if (U_FAILURE(status))
    throw std::runtime_error(u_errorName(status));
}
}  // namespace inkling2::text
