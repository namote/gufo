#pragma once

#include <array>

#include "src/core/speculative/draft_policy.hpp"
#include "src/core/speculative/measurement_history.hpp"

namespace gufo::models::inkling2 {

// The recorded greedy/sampled acceptance on 16 prompts and short-context
// profile on Strix Halo. Single-lane verification and mixed-session batches
// have different expert traffic at the same row count.
struct DraftMeasurements {
  static constexpr std::array<float, 13> edges{0.1F,  0.2F,  0.3F,  0.4F, 0.5F,
                                               0.6F,  0.7F,  0.8F,  0.9F, 0.95F,
                                               0.98F, 0.99F, 0.998F};
  static constexpr std::array<double, 14> prior{0.03, 0.08, 0.10, 0.15, 0.25,
                                                0.30, 0.36, 0.48, 0.50, 0.65,
                                                0.66, 0.82, 0.84, 0.95};
  static constexpr double prior_weight = 16, history_weight = 1024;
  static constexpr std::array<double, 17> single{
      0,  20.2, 26.2, 31,   35.5, 40.5, 45.3, 50,  54.9,
      58, 60.5, 63,   65.5, 67.5, 69.5, 71.5, 73.5};
  static constexpr std::array<double, 17> batch{
      0,    21.9, 29.3, 35.5, 42.8, 47.8, 53,   58, 63,
      67.5, 72,   76.5, 81,   85.5, 90,   94.5, 99};
  static constexpr double draft_base = 2.8, draft_token = 0.25;
  static constexpr double rate = 0.05, max_sample_ratio = 2;
  static constexpr unsigned stale_cycles = 256;
};
using DsparkCalibration =
    core::speculative::AcceptanceHistogram<DraftMeasurements>;
using DsparkCosts = core::speculative::RowCostHistory<DraftMeasurements>;
using CopyBackoff = core::speculative::WidthPolicy::CopyHistory;
using DsparkBackoff = core::speculative::WidthPolicy::RateHistory;
}  // namespace gufo::models::inkling2
