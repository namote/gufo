#ifndef GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

#include "src/models/qwen4exp/kernels/rocm/recurrent_shape.hpp"
#include "src/models/qwen4exp/mtp_costs.hpp"
#include "src/models/qwen4exp/mtp_sampling.hpp"

namespace gufo::models::qwen4exp {

using rocm::kProposalRows;

/// The occupancy an unplanned draft cycle is priced at, or 0 for the
/// configured session count. Greedy output does not depend on the width, and
/// an unseeded sampled request has nothing to replay, so both price at the
/// requests decoding now. A seeded sampled request keeps the configured count
/// so it replays the same widths, and a planned batch keeps its plan's row.
[[nodiscard]] constexpr std::uint32_t MtpPolicyConcurrency(
    bool sampled, bool seeded, bool planned_batch,
    std::uint32_t occupancy) noexcept {
  return (sampled && seeded) || planned_batch ? 0 : occupancy;
}

struct MtpLengthState {
  std::array<float, kProposalRows> successes;
  std::array<float, kProposalRows> failures;
  std::uint32_t retry_tokens{0};
  std::uint32_t probe_depth{0};
  std::uint32_t explored_depth{0};
  std::uint32_t probe_delay{0};
  std::uint32_t failed_depths{0};
};

// Length depends on committed acceptance history, never request timings.
// Only the first rejected draft is an observed failure; its unverified tail
// and a fully accepted, budget-limited chain are censored observations.
class MtpLengthController {
public:
  /// `costs` is the loaded profile's table (ProfileTraits::mtp_costs).
  MtpLengthController(const MtpCostTable& costs, std::uint32_t limit,
                      std::uint32_t concurrency = 1)
      : costs_(&costs),
        limit_(std::clamp(limit, 1U, kProposalRows)),
        concurrency_(std::clamp(concurrency, 1U, 8U)) {
    Reset();
  }

  // `concurrency` prices this cycle at another occupancy than the configured
  // one; 0 keeps the configured value (MtpPolicyConcurrency).
  [[nodiscard]] std::uint32_t Choose(
      std::uint32_t budget, std::uint32_t context = 0,
      std::uint32_t concurrency = 0,
      bool sampled_subset = false) const noexcept {
    const auto cap = std::min(budget, limit_);
    if (cap == 0 || state_.retry_tokens != 0) {
      return 0;
    }
    // Keep the first cycle's conservative width until acceptance is observed.
    // The smaller head's steady-state curve otherwise widens short replies
    // from the prior alone, paying for a new verifier shape before it can help.
    sampled_subset = sampled_subset && state_.explored_depth != 0;
    // After a bounded AR interval, try one proposal to detect recovery.
    return std::min(
        cap,
        std::max({1U, BestLength(cap, context, concurrency, sampled_subset),
                  state_.probe_depth}));
  }

  [[nodiscard]] float ExpectedTokens(std::uint32_t drafts) const noexcept {
    float expected = 1.0F, survival = 1.0F;
    for (unsigned depth = 0; depth < std::min(drafts, limit_); ++depth) {
      survival *= Probability(depth);
      expected += survival;
    }
    return expected;
  }

  void Observe(std::size_t accepted, std::size_t drafted,
               std::uint32_t context = 0, std::uint32_t concurrency = 0,
               bool sampled_subset = false,
               bool recover_backoff = false) noexcept {
    if (drafted == 0)
      return;
    drafted = std::min<std::size_t>(drafted, limit_);
    accepted = std::min(accepted, drafted);
    const auto observed = accepted + (accepted < drafted ? 1 : 0);
    for (std::size_t depth = 0; depth < observed; ++depth) {
      state_.successes[depth] =
          0.75F * state_.successes[depth] + (depth < accepted ? 1.0F : 0.0F);
      state_.failures[depth] =
          0.75F * state_.failures[depth] + (depth == accepted ? 1.0F : 0.0F);
    }
    // A fully accepted chain supplies no observations for its tail. Probe
    // farther rather than permanently treating those depths as the prior.
    state_.probe_depth = 0;
    if (accepted == drafted && drafted < limit_) {
      if (drafted >= state_.explored_depth || state_.probe_delay == 0) {
        state_.probe_depth = std::min<std::uint32_t>(2 * drafted, limit_);
        state_.probe_delay = 16;
      } else {
        --state_.probe_delay;
      }
    }
    state_.explored_depth =
        std::max<std::uint32_t>(state_.explored_depth, observed);
    if (accepted < drafted)
      state_.failed_depths |= 1U << accepted;
    if (BestLength(limit_, context, concurrency, sampled_subset) == 0)
      state_.retry_tokens = 16;
    else if (recover_backoff)
      // A jointly planned greedy batch can keep observing neural proposals
      // while the session's older AR backoff is active. Profitable new
      // evidence supersedes that decision before the session decodes alone.
      // Ordinary and sampled callers retain their established AR interval.
      state_.retry_tokens = 0;
  }

  void ObserveArToken() noexcept {
    if (state_.retry_tokens != 0)
      --state_.retry_tokens;
  }

  void Reset() noexcept {
    state_.successes.fill(1.5F);
    state_.failures.fill(0.5F);
    state_.retry_tokens = 0;
    state_.probe_depth = 0;
    state_.explored_depth = 0;
    state_.probe_delay = 0;
    state_.failed_depths = 0;
  }

  [[nodiscard]] std::uint32_t Limit() const noexcept { return limit_; }

  [[nodiscard]] MtpLengthState State() const noexcept { return state_; }

  [[nodiscard]] bool Restore(const MtpLengthState& state) noexcept {
    if (state.retry_tokens > 16 || state.probe_depth > limit_ ||
        state.explored_depth > limit_ || state.probe_delay > 16 ||
        state.failed_depths >= (1U << limit_))
      return false;
    for (std::size_t depth = 0; depth < kProposalRows; ++depth) {
      const float success = state.successes[depth];
      const float failure = state.failures[depth];
      if (!std::isfinite(success) || !std::isfinite(failure) ||
          success < 0.0F || failure < 0.0F ||
          !std::isfinite(success + failure) || success + failure <= 0.0F)
        return false;
    }
    state_ = state;
    return true;
  }

private:
  [[nodiscard]] float Probability(unsigned depth) const noexcept {
    return depth < state_.explored_depth &&
                   (state_.failed_depths & (1U << depth)) == 0
               ? 1.0F
               : state_.successes[depth] /
                     (state_.successes[depth] + state_.failures[depth]);
  }
  [[nodiscard]] std::uint32_t BestLength(std::uint32_t cap,
                                         std::uint32_t context,
                                         std::uint32_t concurrency,
                                         bool sampled_subset) const noexcept {
    const auto costs = MtpCycleCosts(
        *costs_, context, concurrency == 0 ? concurrency_ : concurrency,
        sampled_subset);
    float survival = 1.0F;
    float expected_tokens = 1.0F;  // The sampled target anchor.
    float best_score = 1.0F;       // Ordinary target decoding.
    std::uint32_t best = 0;
    for (std::uint32_t length = 1; length <= cap; ++length) {
      const auto depth = length - 1;
      // An explored depth with no actual rejection remains optimistic.
      // Otherwise the prior alone shortens perfect chains and prevents
      // their less frequently sampled tails from collecting evidence.
      const float probability = Probability(depth);
      survival *= probability;
      expected_tokens += survival;
      const float cost = costs[length] / costs[0];
      const float score = expected_tokens / cost;
      if (score > best_score) {
        best_score = score;
        best = length;
      }
    }
    return best;
  }

  const MtpCostTable* costs_;
  std::uint32_t limit_;
  std::uint32_t concurrency_;
  MtpLengthState state_{};
};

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
struct MtpDraftStep {
  bool keep;  ///< verify this draft
  bool more;  ///< draft another one after it
};
class MtpConfidenceRule {
public:
  static constexpr double kContinue = 0.6;
  static constexpr double kKeep = 0.3;
  static constexpr double kDeepContinue = 0.9;
  static constexpr double kDeepKeep = 0.4;
  static constexpr std::uint32_t kShallowDepths = 3;

  /// `depth` counts drafts from 0; `probability` is DraftConfidence.
  [[nodiscard]] MtpDraftStep Step(std::uint32_t depth,
                                  double probability) noexcept {
    reach_ *= probability;
    const std::uint32_t drafts = depth + 1;
    if (depth > 0 && reach_ < (drafts <= kShallowDepths ? kKeep : kDeepKeep))
      return {false, false};
    return {true,
            !(reach_ < (drafts < kShallowDepths ? kContinue : kDeepContinue))};
  }

private:
  double reach_{1.0};
};

/// A serial greedy or sampled decode cycle, as MtpConfidenceRuleApplies sees
/// it. Named fields keep call sites from swapping the flags.
struct MtpCycleScope {
  bool sampled{false};
  bool planned_batch{false};  ///< a jointly planned greedy batch
  bool deferred_head{false};  ///< drafted later in a batched cycle
  std::uint32_t occupancy{1};
  bool explored{false};  ///< the request has observed acceptance
};

/// Whether a cycle ends its chain by draft confidence (MtpConfidenceRule):
/// a greedy cycle decoded serially (no deferred head, no jointly planned
/// batch) at occupancy <= 1, once the request has observed acceptance. The
/// session count does not matter. The serve path's serial step always
/// reports occupancy 1 (QwenFlashNextTextRunner::DecodeStep), so every
/// decoder without a batched plan gets the rule, and a queued, prefilling or
/// capturing peer does not turn it off (it only disables wide copies). This
/// is upstream's scope for its lone gate (kMtpAloneGateProbability, #1459).
/// The first cycle keeps the length controller's width: widening a short
/// reply's first cycle slowed it (plan W9 ABBA, a 9-token reply +12.9 ms).
/// Sampled requests and planned batches keep the length controller.
[[nodiscard]] constexpr bool MtpConfidenceRuleApplies(
    const MtpCycleScope& cycle) noexcept {
  return !cycle.sampled && !cycle.planned_batch && !cycle.deferred_head &&
         cycle.occupancy <= 1 && cycle.explored;
}

// Runtime costs belong to a physical batch, not an individual sequence.
// Separate occupancy/context bins avoid applying shallow C1 timings to C8.
// Greedy output is independent of the chosen width; sampled requests keep
// the deterministic per-session policy to preserve seeded replay.
class MtpBatchController {
public:
  /// `costs` is the loaded profile's table (ProfileTraits::mtp_costs).
  explicit MtpBatchController(const MtpCostTable& costs) noexcept
      : costs_(&costs) {}

  struct Row {
    const MtpLengthController* acceptance;
    std::uint32_t budget;
  };

  [[nodiscard]] std::uint32_t Choose(std::span<const Row> rows,
                                     std::uint32_t context) const noexcept {
    if (rows.empty() || rows.size() > 8)
      return 0;
    const auto& cell = CellFor(rows.size(), context);
    std::uint32_t cap = kProposalRows;
    for (const auto& row : rows)
      cap = std::min(cap, row.budget);
    if (cap == 0)
      return 0;
    // Periodic headless cycles measure the actual AR alternative, including
    // predictor catch-up. The next cycle can then resume speculation.
    const bool stable = last_concurrency_ == rows.size() &&
                        last_context_bin_ == ContextBin(context) &&
                        stable_cycles_ >= 2;
    if (stable && (cell.samples[0] == 0 || cell.cycles % 32 < 2))
      return 0;
    // Copies may leave all neural costs unmeasured. Qualify the cheapest
    // width before widening: transitions include the previous catch-up,
    // and the first usable sample can still contain lazy allocation work.
    if (stable && cell.samples[0] != 0 && cell.samples[1] < 2)
      return 1;
    auto costs = MtpCycleCosts(*costs_, context, rows.size());
    const float scale = cell.samples[0] ? cell.ms[0] / costs[0] : 1.0F;
    for (unsigned width = 0; width <= cap; ++width)
      costs[width] =
          cell.samples[width] >= 2 ? cell.ms[width] : costs[width] * scale;
    float best_score = rows.size() / costs[0];
    unsigned best = 0;
    for (unsigned width = 1; width <= cap; ++width) {
      float expected = 0;
      for (const auto& row : rows)
        expected += row.acceptance->ExpectedTokens(width);
      const float score = expected / costs[width];
      if (score > best_score * 1.01F) {
        best_score = score;
        best = width;
      }
    }
    // Bounded exploration learns wider costs and conditional acceptance;
    // it also lets an AR-only batch detect a change in the workload.
    if (cell.cycles % 16 == 2)
      return std::min(cap, std::max(1U, best + 1));
    // The transition's catch-up is excluded by Observe. Hold a new probe
    // for two usable samples so its measured cost can inform the next choice.
    const auto probe_phase = cell.cycles % 16;
    if (stable && (probe_phase == 3 || probe_phase == 4) &&
        cell.last_drafts != 0 && cell.samples[cell.last_drafts] < 2)
      return std::min(cap, cell.last_drafts);
    return best;
  }

  /// Lookup can widen verification and shorten neural drafting. Neither
  /// that cycle nor its following catch-up measures a neural width's cost.
  void SkipCycle() noexcept {
    last_concurrency_ = 0;
    stable_cycles_ = 0;
  }

  void Observe(std::size_t concurrency, std::uint32_t context,
               std::uint32_t drafts, float ms) noexcept {
    if (concurrency == 0 || concurrency > 8 || drafts > kProposalRows ||
        !std::isfinite(ms) || ms <= 0)
      return;
    const auto bin = ContextBin(context);
    const bool same_cohort =
        last_concurrency_ == concurrency && last_context_bin_ == bin;
    stable_cycles_ = same_cohort ? std::min(stable_cycles_ + 1, 1000000U) : 1;
    last_concurrency_ = concurrency;
    last_context_bin_ = bin;
    auto& cell = CellFor(concurrency, context);
    // Catch-up belongs to the preceding chain. A transition from seven
    // proposals to three still replays the longer chain, so it cannot
    // measure the steady cost of three proposals (or of plain decoding).
    if (!same_cohort || drafts != cell.last_drafts) {
      cell.last_drafts = drafts;
      ++cell.cycles;
      return;
    }
    cell.last_drafts = drafts;
    auto& count = cell.samples[drafts];
    auto& estimate = cell.ms[drafts];
    // Drop first-use graph/allocation cost once a warmed sample arrives.
    if (count < 2)
      estimate = ms;
    else
      estimate += 0.25F * (ms - estimate);
    count = std::min(count + 1, 1000000U);
    ++cell.cycles;
  }

private:
  struct Cell {
    std::array<float, 8> ms{};
    std::array<unsigned, 8> samples{};
    std::uint64_t cycles{0};
    std::uint32_t last_drafts{0};
  };
  static unsigned ContextBin(std::uint32_t context) noexcept {
    unsigned bin = 0;
    for (unsigned bound = 4096; context >= bound && bin < 7; bound *= 2)
      ++bin;
    return bin;
  }
  Cell& CellFor(std::size_t concurrency, std::uint32_t context) noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  const Cell& CellFor(std::size_t concurrency,
                      std::uint32_t context) const noexcept {
    return cells_[concurrency - 1][ContextBin(context)];
  }
  const MtpCostTable* costs_;
  std::array<std::array<Cell, 8>, 8> cells_{};
  std::size_t last_concurrency_{0};
  unsigned last_context_bin_{0};
  unsigned stable_cycles_{0};
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_MODELS_QWEN4EXP_MTP_POLICY_HPP_
