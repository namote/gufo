#pragma once

#include <algorithm>
#include <cstdint>

namespace gufo::models::inkling2::dsp {

// The non-causal attention kernel evaluates a complete block, including its
// anchor.
inline constexpr int kBlock = 8;
// Largest specialization of the low-rank head (one latents tile per session).
inline constexpr int kHeadSessions = 8;
constexpr int ProposalCapacity(std::uint32_t requested) {
  return static_cast<int>(std::min<std::uint32_t>(requested, kBlock - 1));
}

}  // namespace gufo::models::inkling2::dsp
