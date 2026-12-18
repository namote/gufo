#ifndef GUFO_CORE_SPECULATIVE_SAMPLING_HPP_
#define GUFO_CORE_SPECULATIVE_SAMPLING_HPP_

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "src/core/sampling.hpp"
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

/// A draft head's top candidates: MTP heads (a chain of drafts, one per
/// head pass) report the logits of their best kMtpCandidates tokens.
inline constexpr std::size_t kMtpCandidates = 64;

struct MtpCandidateLogits {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> logits{};
  std::size_t size{0};
};

// Packed device selection writes IDs then scores. The host supplies size.
inline constexpr std::size_t kMtpCandidateStride =
    sizeof(MtpCandidateLogits) / sizeof(std::uint32_t);
static_assert(offsetof(MtpCandidateLogits, logits) ==
              kMtpCandidates * sizeof(std::uint32_t));

struct MtpProposal {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
  /// A prompt-lookup copy (a point mass): typical acceptance never relaxes
  /// its test.
  bool copied{false};
};

/// The proposal has bounded support; the target distribution stays complete.
/// Integer probability masses sum to 2^24, so the exported F32 q sums to
/// exactly one and is exactly the distribution used to draw the proposal.
inline MtpProposal SampleMtpProposal(const MtpCandidateLogits& candidates,
                                     const sampling::SamplerState& sampler,
                                     std::uint64_t* rng) {
  if (candidates.size == 0 || candidates.size > kMtpCandidates) {
    throw std::invalid_argument("invalid MTP candidate count");
  }
  const auto distribution =
      sampler.Distribution(std::span(candidates.logits).first(candidates.size),
                           std::span(candidates.ids).first(candidates.size));
  constexpr std::uint32_t units = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  MtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = candidates.ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * units));
    total += mass[i];
  }
  mass[0] += units - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * units);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] = static_cast<float>(mass[i]) / units;
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  return proposal;
}

/// The same FP64 target distribution drives AR draws, support, acceptance
/// and residual correction. Only proposal q uses the compact F32 masses.
/// A typical-acceptance request also keeps a rejected MTP draft of typical
/// probability when its guards allow (SamplerState::AllowsTypicalAcceptance);
/// its uniform draw is consumed either way. Copied proposals stay exact.
template<typename Target>
inline SampledVerificationResult VerifyMtpTarget(
    std::size_t vocab, const MtpProposal& proposal,
    sampling::SamplerState& sampler, Target&& distribution) {
  if (proposal.size == 0 || proposal.size > kMtpCandidates ||
      proposal.token >= vocab || !std::isfinite(proposal.probability) ||
      proposal.probability <= 0 || proposal.probability > 1)
    throw std::invalid_argument("invalid MTP proposal");
  double total = 0;
  double selected = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    if (proposal.ids[i] >= vocab || !std::isfinite(proposal.probabilities[i]) ||
        proposal.probabilities[i] < 0)
      throw std::invalid_argument("invalid MTP proposal mass");
    total += proposal.probabilities[i];
    if (proposal.ids[i] == proposal.token)
      selected += proposal.probabilities[i];
  }
  if (total != 1 || selected != proposal.probability)
    throw std::invalid_argument("MTP proposal masses do not match the draw");
  return VerifySampledProposal(
      distribution(), proposal.token,
      std::span(proposal.ids).first(proposal.size),
      std::span(proposal.probabilities).first(proposal.size),
      proposal.probability, sampler, !proposal.copied);
}

inline SampledVerificationResult VerifyMtpProposal(
    std::span<const float> logits, const MtpProposal& proposal,
    sampling::SamplerState& sampler) {
  return VerifyMtpTarget(logits.size(), proposal, sampler,
                         [&] { return sampler.Distribution(logits); });
}

inline SampledVerificationResult VerifyMtpProposal(
    std::span<const sampling::LogitCandidate> candidates, std::size_t vocab,
    const MtpProposal& proposal, sampling::SamplerState& sampler) {
  return VerifyMtpTarget(vocab, proposal, sampler, [&] {
    return sampler.DistributionFromCandidates(candidates);
  });
}

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_SAMPLING_HPP_
