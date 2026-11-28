#ifndef GUFO_CORE_TYPICAL_ACCEPTANCE_HPP_
#define GUFO_CORE_TYPICAL_ACCEPTANCE_HPP_

#include <algorithm>
#include <cmath>

#include "src/core/sampling.hpp"

namespace gufo::sampling {

/// Typical acceptance (SamplingConfig::typical_acceptance; Medusa, Cai et
/// al. 2024, arXiv 2401.10774, with Kyojin d8dbb75's thresholds): a proposal
/// the exact test rejected is still kept when its probability p under the
/// target sampling distribution (after its filters, penalties and
/// temperature) satisfies p > 0 and p >= min(eps, delta * exp(-H)), H being
/// that distribution's entropy in nats. Filtered tokens (p = 0) are never
/// kept. This does not preserve the target distribution. Shared by
/// Flash-Next MTP (mtp_sampling.hpp) and Inkling DSpark (inkling2/typical.hpp);
/// the caller applies SamplerState's guards.
inline constexpr double kTypicalEpsilon = 0.09;
inline constexpr double kTypicalDelta = 0.3;

inline bool TypicalProposal(const SamplingDistribution& target, TokenId token) {
  const double p = target.probability(token);
  if (!(p > 0))
    return false;
  if (p >= kTypicalEpsilon)
    return true;  // min(eps, ...) <= eps: no entropy pass needed
  double entropy = 0;
  for (const auto& entry : target.entries())
    if (entry.value > 0)
      entropy -= entry.value * std::log(entry.value);
  return p >= std::min(kTypicalEpsilon, kTypicalDelta * std::exp(-entropy));
}

}  // namespace gufo::sampling

#endif  // GUFO_CORE_TYPICAL_ACCEPTANCE_HPP_
