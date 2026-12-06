#pragma once

#include <cstdint>

namespace gufo::hip {
struct ScoredLogprob {
  double logprob;
  /// The row holds NaN or +inf, has no finite value, or the target is out of
  /// range (sampling::CollectLogprobs refuses such rows); logprob is then 0.
  std::uint32_t nonfinite;
};
struct ArgmaxCandidate {
  float value;
  std::int32_t index;
};
struct PenaltyArgmaxCandidate {
  double value;
  std::int32_t index;
};
inline constexpr std::uint32_t kArgmaxParts = 64;
}  // namespace gufo::hip
