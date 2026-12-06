#pragma once

#include <cstdint>

namespace gufo::models::qwen4exp::rocm {
// A decode convolution tile is one thread's token vector. Verification
// includes the anchor, followed by the proposals to retain or roll back.
inline constexpr std::uint32_t kRecurrentTileRows = 8;
inline constexpr std::uint32_t kProposalRows = kRecurrentTileRows - 1;
}  // namespace gufo::models::qwen4exp::rocm
