#ifndef GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_

#include <cstdint>
#include <type_traits>

#include "src/core/speculative/draft_policy.hpp"
#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/prompt_lookup.hpp"
#include "src/core/speculative/sampling.hpp"
#include "src/models/qwen4exp/mtp_costs.hpp"

namespace gufo::models::qwen4exp {

// The MTP chain, its sampled proposals and its cycle pricing are the shared
// ones (src/core/speculative); this model supplies its measured costs and
// calibration.
using core::speculative::DraftConfidence;
using core::speculative::kMtpCandidates;
using core::speculative::kMtpCandidateStride;
using core::speculative::MtpCandidateLogits;
using core::speculative::MtpCycleLane;
using core::speculative::MtpCycleMeasures;
using core::speculative::MtpCyclePricing;
using core::speculative::MtpCycleSample;
using core::speculative::MtpDraftProvider;
using core::speculative::MtpProposal;
using core::speculative::ProposeMtpChain;
using core::speculative::SampleMtpProposal;
using core::speculative::VerifyMtpProposal;
using sampling::kTypicalDelta;
using sampling::kTypicalEpsilon;
using sampling::TypicalProposal;

inline constexpr unsigned kMeasuredMtpDrafts =
    std::extent_v<decltype(kMtpSampledSubsetMilliseconds), 1> - 1;

using MtpLengthState =
    core::speculative::WidthPolicy::PrefixEvidence<kMeasuredMtpDrafts>;
using MtpCycleCosts =
    core::speculative::WidthPolicy::CycleCosts<MtpCostTable,
                                               kMeasuredMtpDrafts>;
using MtpLengthController =
    core::speculative::WidthPolicy::ChainHistory<MtpCostTable,
                                                 kMeasuredMtpDrafts>;
using MtpBatchController =
    core::speculative::WidthPolicy::CohortHistory<MtpCostTable,
                                                  kMeasuredMtpDrafts>;
using MtpPricing = MtpLengthController::Pricing;
using MtpCycleKind = core::speculative::WidthPolicy::CycleKind;
/// The provider state an MTP proposal restores besides the shared
/// boundary: the prompt-lookup index and the head's draft carried between
/// cycles.
struct MtpDraftState {
  speculative::PromptLookup<>::State lookup;
  std::int32_t token;
};
using MtpDraftBoundary =
    core::speculative::MtpDraftBoundary<MtpLengthController, MtpDraftState>;

/// Single-session greedy chain length by draft confidence (TierRule of
/// Yamz-Labs/kyojin tools/qwen/spec_policy.py at 2132bd24, MIT): the reach is
/// the product of the drafts' probabilities. The first three depths continue
/// while it is at least 0.6 and keep a draft at 0.3 (Kyojin's values); deeper
/// drafts continue at 0.9 and are kept at 0.4. Kyojin's 0.95 / 0.85 cut a
/// long code answer's accepted chains short (plan W9 I1 ABBA: 8 % slower).
/// The first draft is always kept. A dropped draft was computed but is not
/// verified. Offline replay of the W9 serving prompts models +9 % decode over
/// choosing the length before drafting.
using MtpConfidenceRule = core::speculative::WidthPolicy::Confidence<
    core::speculative::WidthPolicy::Thresholds{3, 0.3, 0.6, 0.4, 0.9}>;
using MtpCycleScope = core::speculative::WidthPolicy::SerialCycle;

}  // namespace gufo::models::qwen4exp
#endif
