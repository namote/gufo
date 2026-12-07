#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace gufo::tokenization {

using SpecialSpelling = std::pair<std::string, std::uint32_t>;

inline std::string SpecialInitials(std::span<const SpecialSpelling> tokens) {
  std::string bytes;
  for (const auto& [name, id] : tokens)
    if (!name.empty() && bytes.find(name.front()) == std::string::npos)
      bytes.push_back(name.front());
  return bytes;
}

// Match the leftmost literal, then the longest spelling at that byte.
// Tokenizers keep their published vocabulary order, including ties.
template<class Ordinary, class Special>
void VisitSpecialSpans(std::string_view text,
                       std::span<const SpecialSpelling> tokens,
                       std::string_view initials, Ordinary ordinary,
                       Special special) {
  size_t begin = 0, scan = 0;
  while (scan < text.size() && !initials.empty()) {
    const auto at = initials.size() == 1 ? text.find(initials.front(), scan)
                                         : text.find_first_of(initials, scan);
    if (at == std::string_view::npos)
      break;
    const SpecialSpelling* matched = nullptr;
    const auto suffix = text.substr(at);
    for (const auto& token : tokens)
      if (!token.first.empty() &&
          (!matched || token.first.size() > matched->first.size()) &&
          suffix.starts_with(token.first))
        matched = &token;
    if (matched) {
      if (begin < at)
        ordinary(text.substr(begin, at - begin));
      special(matched->second);
      begin = scan = at + matched->first.size();
    } else {
      scan = at + 1;
    }
  }
  if (begin < text.size())
    ordinary(text.substr(begin));
}

}  // namespace gufo::tokenization
