#pragma once

#include <functional>
#include <memory>
#include <string_view>

namespace gufo::tokenization {

// A pre-tokenization pattern compiled by ICU, with \s / \S meaning the
// Unicode White_Space property as in the regex dialect of tiktoken-format
// vocabularies (ICU's own \s omits U+000B and U+0085, so the compiler
// rewrites them). Other constructs keep their ICU meaning; tokenizer
// patterns use property classes, quantifiers and lookaround, where the two
// dialects agree. Splitting reports each successive leftmost
// non-empty match as a slice of the input bytes; text between matches is
// not reported. Malformed UTF-8 matches as U+FFFD but slices keep the input
// bytes.
class PieceRegex {
public:
  // Throws std::invalid_argument when the pattern does not compile.
  explicit PieceRegex(std::string_view pattern);
  PieceRegex(PieceRegex&&) noexcept;
  PieceRegex& operator=(PieceRegex&&) noexcept;
  ~PieceRegex();

  void Split(std::string_view text,
             const std::function<void(std::string_view)>& visit) const;

private:
  struct Compiled;
  std::unique_ptr<const Compiled> compiled_;
};

}  // namespace gufo::tokenization
