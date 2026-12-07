#ifndef GUFO_CORE_SPECULATIVE_SAMPLING_HPP_
#define GUFO_CORE_SPECULATIVE_SAMPLING_HPP_

#include <stdexcept>

#include "src/core/typical_acceptance.hpp"

namespace gufo::core::speculative {

// Tentative draws never mutate the request sampler. Each boundary can be
// published independently after the corresponding target rows are accepted.
inline void StageUniforms(std::uint64_t state,
                          std::span<std::uint64_t> boundaries, auto draw) {
  if (boundaries.empty())
    throw std::invalid_argument("missing verification draw boundary");
  for (std::size_t row = 0; row + 1 < boundaries.size(); ++row) {
    boundaries[row] = state;
    draw(row, sampling::Uniform(&state));
  }
  boundaries.back() = state;
}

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
