#pragma once

#include <cstdint>
#include <stdexcept>

namespace gufo::models::inkling2::dsp {

// The non-causal attention kernel evaluates a complete block, including its
// anchor.
inline constexpr int kBlock = 8;
// Largest specialization of the low-rank head (one latents tile per session).
inline constexpr int kHeadSessions = 8;
constexpr int ProposalCapacity(std::uint32_t requested) {
  if (requested >= kBlock)
    throw std::invalid_argument(
        "DSpark draft count exceeds the proposal block");
  return static_cast<int>(requested);
}

}  // namespace gufo::models::inkling2::dsp
