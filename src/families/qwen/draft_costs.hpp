#pragma once
#include "src/core/speculative/draft_policy.hpp"

namespace gufo::speculative {
struct BlockCosts {
  static constexpr unsigned kMeasuredDepths = 7;
  static constexpr unsigned kMeasuredCohort = 8;
  // Q8 C2 complete cycles cost 158/161/161/172/178/211/187 ms.
  // The fourteen-row verification at six drafts is slower than sixteen rows.
  static constexpr std::array<float, kMeasuredDepths> kQ8PairedRelativeCost{
      1.0F, 1.015F, 1.020F, 1.089F, 1.127F, 1.333F, 1.182F};
  // Q8_K_XL C4 complete cycles cost 171/181/197/327/325/357/316 ms.
  // Four through six drafts split verification into separate launches;
  // seven fills two adjacent sixteen-row groups and reuses their weights.
  // The same attention geometry uses the measured absolute per-request
  // context delta below, normalized to this cohort's one-draft cycle.
  static constexpr std::array<float, kMeasuredDepths>
      kQ8FourRequestRelativeCost{1.0F,   1.06F,  1.153F, 1.914F,
                                 1.907F, 2.089F, 1.853F};
  // C6 complete cycles cost 189/333/334/405/445/474/455 ms.
  // A short twelve-row tile avoids the wider target projection launches.
  static constexpr std::array<float, kMeasuredDepths> kQ8SixRequestRelativeCost{
      1.0F, 1.760F, 1.763F, 2.141F, 2.352F, 2.505F, 2.404F};
  // C8 complete cycles cost 209/337/326/467/457/596/589 ms for 1–7 drafts.
  // Ragged 24/40/56-row projections cost more than their adjacent full tiles.
  // These selector-to-selector spans include target verification, context
  // injection, the next draft and host acceptance work.
  static constexpr std::array<float, kMeasuredDepths>
      kQ8EightRequestRelativeCost{1.0F,   1.610F, 1.561F, 2.231F,
                                  2.183F, 2.850F, 2.813F};
  static constexpr std::array<float, kMeasuredDepths> kQ4RelativeCost{
      1.0F, 1.02F, 1.045F, 1.08F, 1.14F, 1.20F, 1.29F};
  // Two greedy requests verify 4–16 rows together. Crossing eight rows has a
  // large projection cost that the C1 estimate misses. Complete-cycle release
  // controls normalize to 104 ms at one draft; the paired context multiplier
  // is 2 * 100 / 104, using the existing per-request attention calibration.
  static constexpr std::array<float, kMeasuredDepths> kQ4PairedRelativeCost{
      1.0F, 1.04F, 1.10F, 1.48F, 1.45F, 1.50F, 1.50F};
  // Four-request cycles cross another projection cliff above sixteen rows.
  // One fixed-width profile per point gives 125/163/167/246/265/286/289 ms.
  // The context multiplier is 4 * 100 / 125.
  static constexpr std::array<float, kMeasuredDepths>
      kQ4FourRequestRelativeCost{1.0F,  1.30F, 1.33F, 1.97F,
                                 2.12F, 2.29F, 2.32F};
  // Six requests verify 12–48 rows. Measured complete cycles cost
  // 171/247/273/323/378/416/423 ms; the context multiplier is 6 * 100 / 171.
  static constexpr std::array<float, kMeasuredDepths> kQ4SixRequestRelativeCost{
      1.0F, 1.44F, 1.59F, 1.89F, 2.21F, 2.43F, 2.47F};
  // Eight requests verify 16–64 rows. Measured complete cycles cost
  // 181/276/304/400/430/523/558 ms; the context multiplier is 8 * 100 / 181.
  static constexpr std::array<float, kMeasuredDepths>
      kQ4EightRequestRelativeCost{1.0F,  1.52F, 1.68F, 2.21F,
                                  2.38F, 2.89F, 3.08F};
  // Extra cost from 2K to 32K for the target's 16 full-attention layers,
  // relative to the roughly 100 ms shallow draft/verification cycle. These
  // cold-KV measurements include the anchor plus 1–7 proposals and preserve
  // the actual row-tile boundaries. Position is deterministic on replay;
  // request timings and sampled proposals never enter the decision.
  static constexpr std::array<float, kMeasuredDepths> kQ4ContextCost{
      0.11F, 0.14F, 0.21F, 0.23F, 0.25F, 0.31F, 0.35F};
  static float Cycle(bool q8_target_, std::size_t greedy_batch_size,
                     unsigned position, unsigned length) {
    const float context_scale =
        static_cast<float>(position > 2048 ? position - 2048 : 0) / 30720.0F;
    const auto* relative_costs = &kQ4RelativeCost;
    float context_multiplier = 1.0F;
    switch (greedy_batch_size) {
      case 2:
        relative_costs = &kQ4PairedRelativeCost;
        context_multiplier = 1.92F;
        break;
      // A finishing request does not make the remaining weight reads cheap.
      // Use the next measured capacity for odd cohorts too.
      case 3:
      case 4:
        relative_costs = &kQ4FourRequestRelativeCost;
        context_multiplier = 3.20F;
        break;
      case 5:
      case 6:
        relative_costs = &kQ4SixRequestRelativeCost;
        context_multiplier = 3.50F;
        break;
      case 7:
      case 8:
        relative_costs = &kQ4EightRequestRelativeCost;
        context_multiplier = 4.42F;
        break;
    }
    if (q8_target_ && greedy_batch_size == 4) {
      relative_costs = &kQ8FourRequestRelativeCost;
      context_multiplier = 4.0F * 100.0F / 170.66F;
    }
    const float attention_cost_scale = context_scale * context_multiplier;
    return q8_target_ && greedy_batch_size != 4
               ? 1.0F + 0.02F * length
               : (*relative_costs)[length - 1] +
                     attention_cost_scale * kQ4ContextCost[length - 1];
  }
  struct Cohort {
    const std::array<float, kMeasuredDepths>* rates{};
    double base_ms{};
    unsigned probe{};
    double Cost(unsigned length, double attention) const {
      return (*rates)[length - 1] + attention * kQ4ContextCost[length - 1];
    }
  };
  static Cohort Batch(std::size_t users) {
    const auto* relative_costs = &kQ8FourRequestRelativeCost;
    double base_ms = 170.66;
    std::uint32_t probe_width = 3;
    // Odd cohorts use the next measured capacity's costs. A finishing request
    // must not send its remaining peers back to C1's cheap-wide-block estimate.
    switch (users) {
      case 2:
        relative_costs = &kQ8PairedRelativeCost;
        base_ms = 158.26;
        break;
      case 3:
      case 4:
        break;
      case 5:
      case 6:
        relative_costs = &kQ8SixRequestRelativeCost;
        base_ms = 189.32;
        probe_width = 1;
        break;
      case 7:
      case 8:
        relative_costs = &kQ8EightRequestRelativeCost;
        base_ms = 209.20;
        probe_width = 1;
        break;
      default:
        return {};
    }
    return {relative_costs, base_ms, probe_width};
  }
};
using BlockAcceptance =
    core::speculative::WidthPolicy::BlockHistory<BlockCosts>;
}  // namespace gufo::speculative
