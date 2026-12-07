#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace gufo::core::speculative {

// Calibration bins are properties of the measured provider. An observation
// updates its bin's empirical mean without changing the other probabilities.
template<class Profile>
class AcceptanceHistogram {
  struct Bin {
    double probability;
    double weight;
  };
  std::array<Bin, Profile::prior.size()> bins_{};

  static size_t Bucket(float confidence) {
    return std::upper_bound(Profile::edges.begin(), Profile::edges.end(),
                            confidence) -
           Profile::edges.begin();
  }

public:
  AcceptanceHistogram() {
    static_assert(Profile::prior.size() == Profile::edges.size() + 1);
    for (size_t i = 0; i < bins_.size(); ++i)
      bins_[i] = {Profile::prior[i], Profile::prior_weight};
  }
  [[nodiscard]] double Estimate(float confidence) const {
    return bins_[Bucket(confidence)].probability;
  }
  void Observe(float confidence, bool accepted) {
    auto& [p, weight] = bins_[Bucket(confidence)];
    ++weight;
    p += (double(accepted) - p) / weight;
    if (weight > Profile::history_weight)
      weight *= 0.5;
  }
};

// Online cost of a target pass by row count and of drafting by chain depth.
// A row shape which is priced out still gets to compete after the transient
// load subsides: decay its excess above the profile at the current depth.
template<class Profile>
class RowCostHistory {
  static constexpr size_t kShapes = Profile::single.size();
  using Table = std::array<double, kShapes>;
  explicit RowCostHistory(const Table& reference)
      : baseline_(&reference), verify_(reference) {}
  const Table* baseline_;
  Table verify_;
  std::array<std::uint64_t, kShapes> last_{};
  std::uint64_t cycles_{};
  double intercept_ = Profile::draft_base, slope_ = Profile::draft_token;
  static void Update(double& value, double sample) {
    value += Profile::rate * (sample - value);
  }

public:
  static constexpr int kMaxRows = kShapes - 1;
  RowCostHistory() : RowCostHistory(Profile::single) {}
  static RowCostHistory Batched() { return RowCostHistory(Profile::batch); }
  [[nodiscard]] double Verify(int rows) const { return verify_[rows]; }
  [[nodiscard]] double Draft(int tokens) const {
    return intercept_ + slope_ * tokens;
  }
  void ObserveVerify(int rows, double elapsed) {
    last_[rows] = ++cycles_;
    double& cost = verify_[rows];
    Update(cost, std::min(elapsed, cost * Profile::max_sample_ratio));
    const double depth_factor = Verify(1) / (*baseline_)[1];
    for (size_t r = 2; r < kShapes; ++r) {
      if (cycles_ - last_[r] < Profile::stale_cycles)
        continue;
      const double reference = (*baseline_)[r] * depth_factor;
      if (verify_[r] > reference)
        Update(verify_[r], reference);
    }
  }
  void ObserveDraft(int tokens, double elapsed) {
    if (tokens > 0)
      Update(slope_, std::max(0.0, (elapsed - intercept_) / tokens));
    Update(intercept_, std::max(0.0, elapsed - tokens * slope_));
  }
};
}  // namespace gufo::core::speculative
