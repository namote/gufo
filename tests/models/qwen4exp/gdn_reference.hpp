#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"

namespace gufo::tests::gdn {
// The model's linear-attention geometry: 16 key heads, 48 value heads,
// 128-wide state, kernel-4 causal conv.

constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kVHeads = 48;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kKernel = 4;
constexpr std::uint32_t kChannels = 2 * kKHeads * kDim + kVHeads * kDim;
constexpr std::uint32_t kZ = kVHeads * kDim;
constexpr float kEps = 1e-6F;

/// Worst absolute difference over the reference's RMS: the chunked route
/// rounds its operands to F16, so near-zero elements carry the row's
/// rounding noise. A non-finite candidate element is an infinite error.
inline double WorstOverRms(std::span<const float> reference,
                           std::span<const float> candidate) {
  double ss = 0.0;
  double worst = 0.0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    ss += static_cast<double>(reference[i]) * reference[i];
    if (!std::isfinite(candidate[i]) || !std::isfinite(reference[i]))
      return std::numeric_limits<double>::infinity();
    worst = std::max(
        worst, std::abs(static_cast<double>(reference[i]) - candidate[i]));
  }
  if (ss == 0)
    return worst == 0 ? 0 : std::numeric_limits<double>::infinity();
  return worst / std::sqrt(ss / static_cast<double>(reference.size()));
}

struct StableResult {
  std::vector<float> out, state, conv;
};

inline StableResult StableReference(
    std::span<const float> qkv, std::span<const float> z,
    std::span<const float> ab, const std::vector<float>& conv_w,
    const std::vector<float>& a, const std::vector<float>& dt,
    const std::vector<float>& norm_w, const std::vector<float>& state,
    const std::vector<float>& history) {
  gufo::models::qwen4exp::Config config;
  config.ssm_num_k_heads = kKHeads;
  config.ssm_num_v_heads = kVHeads;
  config.ssm_head_dim = kDim;
  config.ssm_conv_kernel = kKernel;
  config.rms_eps = kEps;
  gufo::models::qwen4exp::LayerWeights weights{};
  weights.ssm_conv1d.data = conv_w.data();
  weights.ssm_a.data = a.data();
  weights.ssm_dt.data = dt.data();
  weights.ssm_norm.data = norm_w.data();
  StableResult ref{std::vector<float>(z.size()), state, history};
  for (std::size_t t = 0; t < z.size() / kZ; ++t) {
    gufo::models::qwen4exp::cpu::GatedDeltaNetRow(
        config, weights, qkv.subspan(t * kChannels, kChannels),
        z.subspan(t * kZ, kZ), ab.subspan(t * 2 * kVHeads, kVHeads),
        ab.subspan((2 * t + 1) * kVHeads, kVHeads), ref.conv, ref.state,
        std::span(ref.out).subspan(t * kZ, kZ));
  }
  return ref;
}

inline void CheckStableReference(const StableResult& ref,
                                 const StableResult& got) {
  const auto grouped = [](std::span<const float> a, std::span<const float> b,
                          std::size_t width) {
    double worst = 0;
    for (std::size_t i = 0; i < a.size(); i += width)
      worst = std::max(worst,
                       WorstOverRms(a.subspan(i, width), b.subspan(i, width)));
    return worst;
  };
  const double out = grouped(ref.out, got.out, kDim);
  const double state = grouped(ref.state, got.state, kDim * kDim);
  std::cout << "stable GDN max error / reference RMS: output " << out
            << ", state " << state << '\n';
  // The independent recurrence check in RunCase uses the same precision bound.
  if (!(out <= 1e-3 && state <= 1e-3) || ref.conv != got.conv)
    throw std::runtime_error(
        "stable GDN differs from CPU recurrence or history");
}

}  // namespace gufo::tests::gdn
