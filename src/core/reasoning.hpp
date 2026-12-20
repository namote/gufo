#ifndef GUFO_CORE_REASONING_HPP_
#define GUFO_CORE_REASONING_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

namespace gufo {

/// Provider-neutral reasoning levels accepted by the HTTP and CLI surfaces.
///
/// Model formatters map these levels onto their native, smaller effort sets.
enum class ReasoningEffort : std::uint8_t {
  kMinimal,
  kLow,
  kMedium,
  kHigh,
  kXHigh,
  kMax,
};

/// In increasing effort order. Discovery and request parsing use the same
/// inputs even when several of them select one native template level.
inline constexpr std::pair<std::string_view, ReasoningEffort>
    kReasoningEfforts[] = {
        {"minimal", ReasoningEffort::kMinimal},
        {"low", ReasoningEffort::kLow},
        {"medium", ReasoningEffort::kMedium},
        {"high", ReasoningEffort::kHigh},
        {"xhigh", ReasoningEffort::kXHigh},
        {"max", ReasoningEffort::kMax},
};

[[nodiscard]] constexpr std::optional<ReasoningEffort> ParseReasoningEffort(
    std::string_view value) {
  for (const auto& [name, effort] : kReasoningEfforts)
    if (name == value)
      return effort;
  return std::nullopt;
}

struct ReasoningOptions {
  std::optional<bool> enabled;
  std::optional<ReasoningEffort> effort;
  std::optional<bool> preserve_thinking;
  /// Reasoning tokens before the end of thinking is forced (#266).
  std::optional<std::size_t> budget_tokens;
};

}  // namespace gufo

#endif  // GUFO_CORE_REASONING_HPP_
