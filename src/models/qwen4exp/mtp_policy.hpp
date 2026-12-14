#ifndef GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <type_traits>

#include "src/core/speculative/draft_policy.hpp"
#include "src/models/qwen4exp/mtp_costs.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"

namespace gufo::models::qwen4exp {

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

/// How an unplanned draft cycle prices its widths. An unseeded request
/// prices with this server's measured cycle costs. A seed asks for a
/// reproducible run, draft statistics and restored snapshots included, so a
/// seeded request prices from the static table alone: its widths depend
/// only on committed acceptance history. Greedy output does not depend on
/// the width, so greedy cycles price at the requests decoding now; a seeded
/// sampled request also keeps the configured session count, so it replays
/// the same widths (and draws) in any batch. A planned batch keeps its
/// plan's row.
[[nodiscard]] inline MtpPricing MtpCyclePricing(
    bool sampled, bool seeded, bool planned_batch, std::uint32_t occupancy,
    const MtpCycleCosts& measured) noexcept {
  return {.concurrency = (sampled && seeded) || planned_batch ? 0 : occupancy,
          .kind = sampled ? MtpCycleKind::kSampled : MtpCycleKind::kGreedy,
          .measured = seeded ? nullptr : &measured};
}

/// One request's part of a finished decode cycle, as the cycle cost model
/// sees it.
struct MtpCycleLane {
  bool completed{false};    ///< verified and published its rows
  bool mtp{false};          ///< drafted by MTP (enabled, not DFlash)
  std::uint32_t lookup{0};  ///< copied proposals
  std::uint32_t drafts{0};  ///< verified MTP drafts (0 for plain decoding)
  MtpCycleKind kind{MtpCycleKind::kGreedy};
};
struct MtpCycleSample {
  std::uint32_t drafts;
  MtpCycleKind kind;
};
/// The cost-table cell a finished cycle measures, or nothing; the caller
/// then skips the cycle (MtpCycleCosts::SkipCycle), so the next one is a
/// transition. A cycle measures a cell only when every lane completed with
/// MTP and no copies, and all ran the same width: the planned one when
/// planned (a chain stopped early at a stop token verifies fewer rows), or,
/// unplanned, with one verification kind. `others_resident`: other sessions
/// step between this one's cycles (a lone step beside residents, a retried
/// or split batch group), so its catch-up may belong to another chain.
[[nodiscard]] inline std::optional<MtpCycleSample> MtpCycleMeasures(
    std::span<const MtpCycleLane> lanes, std::optional<std::uint32_t> planned,
    bool others_resident) noexcept {
  if (lanes.empty() || others_resident)
    return std::nullopt;
  for (const auto& lane : lanes)
    if (!lane.completed || !lane.mtp || lane.lookup != 0 ||
        lane.drafts != (planned ? *planned : lanes.front().drafts) ||
        (!planned && lane.kind != lanes.front().kind))
      return std::nullopt;
  if (planned)
    return MtpCycleSample{*planned, MtpCycleKind::kGreedy};
  return MtpCycleSample{lanes.front().drafts, lanes.front().kind};
}

/// Softmax probability of a drafted `token` over the head's reported top
/// candidates, or -1 when the token is not among them (the draft is their
/// argmax, so this is not expected). qwen4exp_gpu_probe --mtp-trace
/// reports the same value; tools/qwen4exp/spec/spec_sim.py replays it.
[[nodiscard]] inline double DraftConfidence(const MtpCandidateLogits& c,
                                            std::int32_t token) noexcept {
  std::size_t self = c.size;
  float peak = -INFINITY;
  for (std::size_t i = 0; i < c.size; ++i) {
    peak = std::max(peak, c.logits[i]);
    if (static_cast<std::int32_t>(c.ids[i]) == token && self == c.size)
      self = i;
  }
  if (self == c.size)
    return -1.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < c.size; ++i)
    sum += std::exp(static_cast<double>(c.logits[i]) - peak);
  return std::exp(static_cast<double>(c.logits[self]) - peak) / sum;
}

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
