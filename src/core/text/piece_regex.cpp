#include "src/core/text/piece_regex.hpp"

#include <unicode/regex.h>
#include <unicode/unistr.h>
#include <unicode/utext.h>

#include <stdexcept>
#include <string>

namespace gufo::tokenization {

struct PieceRegex::Compiled {
  std::unique_ptr<icu::RegexPattern> pattern;
};

namespace {

std::string IcuSpelling(std::string_view pattern) {
  std::string spelled;
  spelled.reserve(pattern.size() + 64);
  for (std::size_t i = 0; i < pattern.size(); ++i) {
    if (pattern[i] != '\\' || i + 1 == pattern.size()) {
      spelled.push_back(pattern[i]);
      continue;
    }
    const char escaped = pattern[++i];
    if (escaped == 's')
      spelled.append("\\p{White_Space}");
    else if (escaped == 'S')
      spelled.append("\\P{White_Space}");
    else
      spelled.append({'\\', escaped});
  }
  return spelled;
}

struct UTextCloser {
  void operator()(UText* text) const { utext_close(text); }
};

}  // namespace

PieceRegex::PieceRegex(std::string_view pattern) {
  UErrorCode status = U_ZERO_ERROR;
  UParseError where{};
  std::unique_ptr<icu::RegexPattern> compiled(icu::RegexPattern::compile(
      icu::UnicodeString::fromUTF8(IcuSpelling(pattern)), 0, where, status));
  if (U_FAILURE(status) || !compiled)
    throw std::invalid_argument(
        "pre-tokenizer pattern does not compile at offset " +
        std::to_string(where.offset) + ": " + u_errorName(status));
  compiled_ = std::make_unique<const Compiled>(Compiled{std::move(compiled)});
}

PieceRegex::PieceRegex(PieceRegex&&) noexcept = default;
PieceRegex& PieceRegex::operator=(PieceRegex&&) noexcept = default;
PieceRegex::~PieceRegex() = default;

void PieceRegex::Split(
    std::string_view text,
    const std::function<void(std::string_view)>& visit) const {
  if (text.empty())
    return;
  UErrorCode status = U_ZERO_ERROR;
  std::unique_ptr<UText, UTextCloser> input(utext_openUTF8(
      nullptr, text.data(), static_cast<int64_t>(text.size()), &status));
  std::unique_ptr<icu::RegexMatcher> matcher(
      compiled_->pattern->matcher(status));
  if (U_FAILURE(status) || !input || !matcher)
    throw std::runtime_error("cannot start pre-tokenization");
  matcher->reset(input.get());
  // Backtracking depth grows with the input (a whitespace run before
  // non-whitespace backtracks one scalar); input size bounds it.
  matcher->setStackLimit(0, status);
  while (matcher->find(status)) {
    const int64_t begin = matcher->start64(status);
    const int64_t end = matcher->end64(status);
    if (U_FAILURE(status))
      break;
    if (end > begin)
      visit(text.substr(static_cast<std::size_t>(begin),
                        static_cast<std::size_t>(end - begin)));
  }
  if (U_FAILURE(status))
    throw std::runtime_error(std::string("pre-tokenization failed: ") +
                             u_errorName(status));
}

}  // namespace gufo::tokenization
