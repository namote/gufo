#pragma once
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "tests/support/attention_reference.hpp"
namespace gufo::tests::attention {
// The model's full-attention geometry: 24 query heads over 2 KV heads,
// head_dim 256, 4-token selection blocks.
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kQWidth = kHeads * kDim;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;
/// Scalar attention with an optional output gate over the keys each row can
/// see: every key below pos + 1, or with a mask the selected complete blocks
/// plus the incomplete tail block. An independent formula for the per-token
/// kernel.
template<typename Real>
inline std::vector<Real> ReferenceAttention(
    std::span<const float> qv, std::span<const float> gate,
    const std::vector<__half>& kh, const std::vector<__half>& vh,
    const std::uint32_t* mask, std::uint32_t mask_words, std::uint32_t n_tokens,
    std::uint32_t start_pos, std::uint32_t ratio = kRatio,
    std::uint32_t heads = kHeads, std::uint32_t kv_heads = kKvHeads,
    unsigned dim = kDim) {
  const std::size_t q_width = heads * dim, kv_width = kv_heads * dim;
  std::vector<Real> out(static_cast<std::size_t>(n_tokens) * q_width);
  const Real scale = Real{1} / std::sqrt(static_cast<Real>(dim));
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const auto end = start_pos + t + 1;
    const auto tail = end / ratio * ratio;
    const auto visible = [&](unsigned j) {
      const auto block = j / ratio;
      return !mask || j >= tail ||
             (block / 32 < mask_words &&
              (mask[std::size_t{t} * mask_words + block / 32] &
               (1U << (block % 32))));
    };
    std::vector<unsigned> selected;
    if (mask) {
      for (unsigned j = 0; j < end; ++j)
        if (visible(j))
          selected.push_back(j);
    }
    const auto logical = [&](unsigned j) { return mask ? selected[j] : j; };
    for (unsigned h = 0; h < heads; ++h) {
      const auto offset = (std::size_t{t} * heads + h) * dim;
      const auto kv = (h / (heads / kv_heads)) * dim;
      auto output = std::span(out).subspan(offset, dim);
      ReferenceRow<Real>(
          qv.subspan(offset, dim), mask ? selected.size() : end, scale,
          [&](unsigned j) { return kh.data() + logical(j) * kv_width + kv; },
          [&](unsigned j) { return vh.data() + logical(j) * kv_width + kv; },
          [](unsigned) { return true; }, output);
      if (!gate.empty())
        for (unsigned d = 0; d < dim; ++d)
          output[d] /= Real{1} + std::exp(-Real(gate[offset + d]));
    }
  }
  return out;
}

template<typename Real>
inline double CpuError(const std::vector<Real>& expected,
                       std::span<const float> actual, std::size_t first = 0,
                       float guard = 0) {
  if (expected.size() != actual.size() || first > actual.size())
    throw std::runtime_error("attention reference shape mismatch");
  double worst = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (i < first) {
      if (actual[i] != guard)
        throw std::runtime_error("attention overwrote guard row");
    } else {
      if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
        throw std::runtime_error("nonfinite attention");
      worst = std::max(worst, std::abs(double(actual[i]) - float(expected[i])));
    }
  }
  return worst;
}

}  // namespace gufo::tests::attention
