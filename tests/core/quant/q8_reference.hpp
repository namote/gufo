#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::test {
// Decode both K16 payload halves, the scale and the sum sidecar independently.
inline bool Q8TileMatchesCpu(std::span<const std::uint8_t> bytes,
                             std::size_t batch, std::size_t dim,
                             std::size_t token, std::size_t block,
                             std::span<const float> values,
                             bool with_sum = true) {
  const auto blocks = dim / 32, tiles = (batch + 15) / 16;
  const auto tile = token / 16 * blocks + block, slot = token % 16;
  float scale, sum;
  std::memcpy(&scale, bytes.data() + tile * 576 + 512 + 4 * slot,
              sizeof(float));
  float peak = 0;
  for (const float x : values)
    peak = std::max(peak, std::abs(x));
  const float slack = 1e-5F * peak;
  if (!(std::abs(scale * 127 - peak) <= slack))
    return false;
  int code_sum = 0;
  for (unsigned j = 0; j < 32; ++j) {
    const int code = static_cast<std::int8_t>(
        bytes[tile * 576 + (j / 16) * 256 + slot * 16 + j % 16]);
    const float value = values.empty() ? 0.f : values[j];
    if (!(std::abs(code * scale - value) <= scale * .5F + slack) ||
        (scale == 0 && code != 0))
      return false;
    code_sum += code;
  }
  if (!with_sum)
    return true;
  std::memcpy(&sum,
              bytes.data() + tiles * blocks * 576 + 4 * (tile * 16 + slot),
              sizeof(float));
  return sum == scale * code_sum;
}

inline bool Q8TilesMatchCpu(std::span<const std::uint8_t> bytes,
                            std::span<const float> expected, std::size_t batch,
                            std::size_t dim) {
  const auto padded = (batch + 15) / 16 * 16;
  for (std::size_t t = 0; t < padded; ++t)
    for (std::size_t b = 0; b < dim / 32; ++b)
      if (!Q8TileMatchesCpu(bytes, batch, dim, t, b,
                            t < batch ? expected.subspan(t * dim + b * 32, 32)
                                      : std::span<const float>{}))
        return false;
  return true;
}
struct Q8Reference {
  double value;
  double error;
  bool Covers(float output) const {
    return std::isfinite(output) && std::abs(output - value) <= error;
  }
};

inline Q8Reference Q8CpuDot(core::GgmlType type, const void* weight_row,
                            std::span<const float> x,
                            std::span<float> decoded) {
  if (type == core::GgmlType::kQ8_0)
    quant::DequantizeQ8_0(weight_row, decoded.data(), x.size());
  else
    quant::DequantizeQ8_K(weight_row, decoded.data(), x.size());
  float ref = 0;
  double magnitude = 0;
  for (std::size_t first = 0; first < x.size(); first += 32) {
    float dot = 0;
    for (std::size_t j = first; j < first + 32; ++j) {
      dot = std::fma(decoded[j], x[j], dot);
      magnitude += std::abs(static_cast<double>(decoded[j]) * x[j]);
    }
    ref += dot;
  }
  // Existing F32 projection tolerance relative to sum |w*x|.
  return {ref, 1e-6 * magnitude};
}

inline Q8Reference Q8SwiGLU(Q8Reference gate, Q8Reference up) {
  const double silu = gate.value / (1 + std::exp(-gate.value));
  // |SiLU'| <= 1.1. Propagate the two projection errors and F32 activation
  // rounding.
  const double value = silu * up.value;
  return {value,
          1.1 * gate.error * (std::abs(up.value) + up.error) +
              std::abs(silu) * up.error +
              4 * std::numeric_limits<float>::epsilon() * std::abs(value)};
}

// Score boundaries, rotating samples and every difference on full-size
// matrices.
inline bool Q8DotMatchesCpu(core::GgmlType type, const void* weight_row,
                            std::span<const float> x, std::span<float> decoded,
                            float scalar, float batched, std::size_t row,
                            std::size_t rows, std::size_t token) {
  if (!std::isfinite(scalar) || !std::isfinite(batched))
    return false;
  if (rows > 256 && scalar == batched && row != 0 && row + 1 != rows &&
      row % 256 != token % 256)
    return true;
  const auto cpu = Q8CpuDot(type, weight_row, x, decoded);
  return cpu.Covers(scalar) && cpu.Covers(batched);
}
}  // namespace gufo::test
