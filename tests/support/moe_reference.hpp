#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace gufo::test::moe {
inline void Near(std::span<const float> actual, std::span<const float> expected,
                 const char* message, double limit = 1e-5) {
  if (actual.size() != expected.size())
    throw std::runtime_error("comparison size mismatch");
  double error = 0, energy = 0;
  for (std::size_t i = 0; i < actual.size(); ++i) {
    if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
      throw std::runtime_error(std::string(message) + " nonfinite stage");
    const double delta = double(actual[i]) - expected[i];
    error += delta * delta;
    energy += double(expected[i]) * expected[i];
  }
  const double relative =
      energy == 0 ? std::sqrt(error) : std::sqrt(error / energy);
  if (!(relative <= limit))
    throw std::runtime_error(std::string(message) +
                             " relative L2=" + std::to_string(relative));
}

inline std::vector<float> Combine(std::span<const float> outputs,
                                  std::span<const float> weights,
                                  std::span<const float> shared,
                                  std::span<const float> logits,
                                  unsigned stride, unsigned used, unsigned k) {
  auto result = std::vector<float>(shared.size());
  for (unsigned r = 0; r < result.size() / k; ++r) {
    for (unsigned j = 0; j < k; ++j) {
      float sum = 0;
      for (unsigned slot = 0; slot < used; ++slot)
        sum = std::fma(weights[r * used + slot],
                       outputs[(r * used + slot) * k + j], sum);
      result[r * k + j] =
          sum + shared[r * k + j] / (1.F + std::exp(-logits[r * stride]));
    }
  }
  return result;
}

inline std::vector<float> Residual(std::vector<float> res,
                                   std::span<const float> block,
                                   std::span<const float> inject,
                                   unsigned parts, unsigned width,
                                   unsigned streams,
                                   std::span<const float> prior = {},
                                   std::span<const float> prior_weight = {}) {
  for (unsigned row = 0; row < res.size() / width; ++row) {
    auto logits = inject.subspan(row * parts, parts);
    const float gate =
        2.F /
        (1.F + std::exp(-std::accumulate(logits.begin(), logits.end(), 0.F) /
                        streams));
    for (unsigned c = 0; c < width; ++c) {
      auto& v = res[row * width + c];
      const auto i = row / streams * width + c;
      if (!prior.empty())
        v = std::fma(prior[i], prior_weight[row], v);
      v = std::fma(block[i], gate, v);
    }
  }
  return res;
}

inline std::vector<float> Normalize(std::vector<float> res,
                                    std::span<const float> gamma,
                                    unsigned width,
                                    std::span<float> scales = {}) {
  for (unsigned r = 0; r < res.size() / width; ++r) {
    auto row = std::span(res).subspan(r * width, width);
    const float ss =
        std::inner_product(row.begin(), row.end(), row.begin(), 0.F);
    const float inv = 1.F / std::sqrt(ss / width + 1.e-6F);
    if (!scales.empty())
      scales[r] = inv;
    for (unsigned c = 0; c < width; ++c)
      row[c] *= inv * gamma[(r * width + c) % gamma.size()];
  }
  return res;
}

}  // namespace gufo::test::moe
