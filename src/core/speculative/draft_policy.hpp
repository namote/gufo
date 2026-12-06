#ifndef GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_
#define GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_

#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace gufo::speculative {

inline constexpr std::uint32_t kDefaultDraftTokens = 7;
enum class DFlashDraftPolicy : std::uint32_t { kFixed, kAdaptive };

[[nodiscard]] inline DFlashDraftPolicy ParseDFlashDraftPolicy(
    std::string_view value) {
  if (value == "fixed")
    return DFlashDraftPolicy::kFixed;
  if (value.empty() || value == "adaptive")
    return DFlashDraftPolicy::kAdaptive;
  throw std::invalid_argument("DFlash2 draft policy must be fixed or adaptive");
}

[[nodiscard]] inline std::string_view DFlashDraftPolicyName(
    DFlashDraftPolicy policy) {
  return policy == DFlashDraftPolicy::kFixed ? "fixed" : "adaptive";
}

}  // namespace gufo::speculative

#endif  // GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_
