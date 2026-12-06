// Adaptive DSpark verification width for Inkling 2 Mini (host only).
//
// A cycle drafts up to seven tokens (the drafter's block; cheap: about a tenth
// of a decode step for the block and a twentieth per chained token, stopping
// once a longer width cannot pay), then verifies the anchor plus the first W
// of them in one Engine::Verify step, whose cost grows with W.
// The width maximises the expected emitted tokens per cost: the drafter's own
// probability for each proposal, mapped through an acceptance calibration
// that keeps learning from the outcomes, gives the chance that a prefix
// survives. Requests whose drafts stop paying back fall back to plain decoding
// for a while and probe again. None of this changes any token: Verify is
// exact.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>

#include "src/core/speculative/draft_policy.hpp"

namespace gufo::models::inkling2 {

/// P(accepted | the drafter's probability), as running counts that start from
/// a measured prior (16 chat prompts, greedy and sampled). The drafter is
/// over-confident and most of its proposals sit above 0.9, where acceptance
/// still spans 0.6 to 0.95: tenths below 0.9, then bins by how close to 1.
class DsparkCalibration {
public:
  DsparkCalibration() {
    constexpr std::array<double, kBins> prior{0.03, 0.08, 0.1,  0.15, 0.25,
                                              0.3,  0.36, 0.48, 0.5,  0.65,
                                              0.66, 0.82, 0.84, 0.95};
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr std::size_t kBins = 14;
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p < 0.9f)
      return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

/// Cycle costs in milliseconds, as running averages of the measured times.
class DsparkCosts {
public:
  static constexpr int kMaxRows = 16;
  [[nodiscard]] double Verify(int rows) const { return verify_[rows]; }
  /// Starting costs of steps whose rows belong to several sessions (their
  /// rows route to more distinct experts than one session's).
  static DsparkCosts Batched() {
    DsparkCosts c;
    c.start_ = {0,    21.9, 29.3, 35.5, 42.8, 47.8, 53.0, 58.0, 63.0,
                67.5, 72.0, 76.5, 81.0, 85.5, 90.0, 94.5, 99.0};
    c.verify_ = c.start_;
    return c;
  }
  [[nodiscard]] double Draft(int tokens) const {
    return draft_base_ + draft_step_ * tokens;
  }
  /// One sample moves an estimate by at most 5%: a step that something else
  /// stalled (a cache spill, a long prefill beside it) can't by itself make
  /// a width look unaffordable. A width the policy doesn't choose is never
  /// timed again, so a pessimistic estimate would stay for the server's life:
  /// estimates not refreshed for kStale steps relax towards the starting
  /// table scaled by the one-row cost (which follows the context depth), until
  /// the width is chosen and measured again.
  void ObserveVerify(int rows, double ms) {
    Ema(verify_[rows], std::min(ms, 2 * verify_[rows]));
    age_[rows] = 0;
    const double scale = verify_[1] / start_[1];
    for (int r = 2; r <= kMaxRows; ++r) {
      if (r == rows || ++age_[r] < kStale)
        continue;
      if (verify_[r] > start_[r] * scale)
        Ema(verify_[r], start_[r] * scale);
    }
  }
  void ObserveDraft(int tokens, double ms) {
    // the per-token part from the known base, the base from the rest
    if (tokens > 0)
      Ema(draft_step_, std::max(0.0, (ms - draft_base_) / tokens));
    Ema(draft_base_, std::max(0.0, ms - draft_step_ * tokens));
  }

private:
  static constexpr int kStale = 256;
  static void Ema(double& v, double x) { v += 0.05 * (x - v); }
  // Strix Halo, short context (inkling2_bench --spec / --dspark)
  std::array<double, kMaxRows + 1> start_{0,    20.2, 26.2, 31.0, 35.5, 40.5,
                                          45.3, 50.0, 54.9, 58.0, 60.5, 63.0,
                                          65.5, 67.5, 69.5, 71.5, 73.5};
  std::array<double, kMaxRows + 1> verify_ = start_;
  std::array<int, kMaxRows + 1> age_{};
  double draft_base_ = 2.8, draft_step_ = 0.25;
};

using CopyBackoff = core::speculative::WidthPolicy::CopyHistory;
using DsparkBackoff = core::speculative::WidthPolicy::RateHistory;

}  // namespace gufo::models::inkling2
