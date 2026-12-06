#ifndef GUFO_CORE_SPECULATIVE_SAMPLING_HPP_
#define GUFO_CORE_SPECULATIVE_SAMPLING_HPP_

#include "src/core/typical_acceptance.hpp"

namespace gufo::core::speculative {

struct SampledVerificationResult {
  sampling::TokenId token{0};
  bool accepted{false};
};

/// Compare a draw from q to the target p. A rejection draws from (p-q)+.
/// The caller commits accepted tokens at its native transaction boundary.
inline SampledVerificationResult VerifySampledProposal(
    const sampling::SamplingDistribution& target, sampling::TokenId draft,
    std::span<const sampling::TokenId> ids,
    std::span<const float> probabilities, double draft_probability,
    sampling::SamplerState& sampler, bool allow_typical = false) {
  if (sampler.Uniform() * draft_probability < target.probability(draft) ||
      (allow_typical && sampler.TypicalAcceptanceOpen() &&
       sampling::TypicalProposal(target, draft) &&
       sampler.AllowsTypicalAcceptance(draft)))
    return {draft, true};
  return {
      target.SampleResidual(ids, probabilities, sampler.mutable_rng_state()),
      false};
}

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_SAMPLING_HPP_
