#pragma once

#include <array>
#include <cstdint>
#include <stdexcept>

namespace gufo::models::inkling2 {
inline constexpr int kDraftLayers = 3;
}  // namespace gufo::models::inkling2

namespace gufo::models::inkling2::dsp {

// The non-causal attention kernel evaluates a complete block, including its
// anchor.
inline constexpr int kBlock = 8;
// Logical visits in the native draft checkpoint's feature tensor schema.
inline constexpr std::array<unsigned, 4> kTargetFeatureVisits{5, 23, 41, 48};
// Request batch capacity shared with the proposal pass and its scratch.
inline constexpr int kHeadSessions = 8;
constexpr int ProposalCapacity(std::uint32_t requested) {
  if (requested >= kBlock)
    throw std::invalid_argument(
        "DSpark draft count exceeds the proposal block");
  return static_cast<int>(requested);
}

}  // namespace gufo::models::inkling2::dsp
