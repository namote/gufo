#ifndef GUFO_CORE_CPU_OPS_HPP_
#define GUFO_CORE_CPU_OPS_HPP_

// Scalar CPU operators shared by the F32 reference models. Correctness
// oracles only: sums accumulate in double, nothing here is tuned.

#include <cmath>
#include <cstddef>
#include <span>

namespace gufo::core::cpu {

[[nodiscard]] inline float Sigmoid(float x) noexcept {
  return 1.0F / (1.0F + std::exp(-x));
}

[[nodiscard]] inline float Silu(float x) noexcept {
  return x * Sigmoid(x);
}

/// log(1 + e^x), linear above 20.
[[nodiscard]] inline float Softplus(float x) noexcept {
  return x > 20.0F ? x : std::log1p(std::exp(x));
}

/// x * rsqrt(mean(x^2) + eps) * w in place; a null `w` keeps the raw scale.
inline void RmsNorm(std::span<float> x, const float* w, float eps) {
  double ss = 0.0;
  for (const float v : x)
    ss += static_cast<double>(v) * v;
  const float scale =
      1.0F /
      std::sqrt(static_cast<float>(ss / static_cast<double>(x.size())) + eps);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = x[i] * scale * (w != nullptr ? w[i] : 1.0F);
}

/// x / sqrt(sum x^2 + eps) in place.
inline void L2Norm(std::span<float> x, float eps) {
  double ss = 0.0;
  for (const float v : x)
    ss += static_cast<double>(v) * v;
  const float scale = 1.0F / std::sqrt(static_cast<float>(ss) + eps);
  for (float& v : x)
    v *= scale;
}

/// (x - mean) / sqrt(var + eps) * w + b in place, biased variance.
inline void LayerNorm(std::span<float> x, const float* w, const float* b,
                      float eps) {
  double sum = 0.0;
  for (const float v : x)
    sum += v;
  const double mean = sum / static_cast<double>(x.size());
  double ss = 0.0;
  for (const float v : x)
    ss += (v - mean) * (v - mean);
  const float scale =
      1.0F /
      std::sqrt(static_cast<float>(ss / static_cast<double>(x.size())) + eps);
  for (std::size_t i = 0; i < x.size(); ++i)
    x[i] = static_cast<float>(x[i] - mean) * scale * w[i] + b[i];
}

}  // namespace gufo::core::cpu

#endif  // GUFO_CORE_CPU_OPS_HPP_
