#pragma once

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"

namespace gufo::tests::q8_projection {

inline float HcDown(float projected) {
  const float x = projected * 0.25F;
  return x / (1.0F + std::exp(-x));
}

// Check independent F32 dots for every differing result and one rotating
// output per token even when both launches agree. Inspect every live value.
template<typename T>
void CheckRows(std::span<const std::uint8_t> weights,
               std::span<const float> inputs, std::span<const T> first,
               std::span<const T> second, std::size_t rows, std::size_t k,
               const char* label, bool hc_down = false,
               std::span<const float> second_inputs = {}) {
  double squared_error = 0, energy = 0;
  float peak_error = 0, peak_reference = 0;
  for (std::size_t i = 0; i < first.size(); ++i) {
    const float a = static_cast<float>(first[i]);
    const float b = static_cast<float>(second[i]);
    if (!std::isfinite(a) || !std::isfinite(b))
      throw std::runtime_error(std::string(label) + " nonfinite output");
    const auto token = i / rows;
    const auto row = i % rows;
    if (a == b && token != 0 && row != token % rows)
      continue;
    const auto cpu = [&](std::span<const float> input) {
      float v = quant::DotProductQ8_0(weights.data() + row * (k / 32) * 34,
                                      input.subspan(token * k, k), k);
      return hc_down ? HcDown(v) : v;
    };
    const float ref = cpu(inputs),
                other = second_inputs.empty() ? ref : cpu(second_inputs);
    const float error = std::max(std::abs(ref - a), std::abs(other - b));
    squared_error += double(error) * error;
    const float peak = std::max(std::abs(ref), std::abs(other));
    energy += double(peak) * peak;
    peak_error = std::max(peak_error, error);
    peak_reference = std::max(peak_reference, peak);
  }
  std::cout << label << " versus F32, relative L2 "
            << std::sqrt(squared_error / std::max(energy, 1e-30)) << '\n';
  // Existing 1% full-scale projection quality budget.
  if (peak_error > 0.01F * peak_reference)
    throw std::runtime_error(std::string(label) +
                             " exceeds F32 projection budget");
}

// Whether `got` is the half nearest to `v` or one of its neighbours (one
// half ulp; both share the sign).
inline bool WithinHalfUlp(__half got, float v) {
  const __half want = __float2half(v);
  std::uint16_t a = 0, b = 0;
  std::memcpy(&a, &got, sizeof(a));
  std::memcpy(&b, &want, sizeof(b));
  if ((a & 0x7fff) == 0 && (b & 0x7fff) == 0)
    return true;
  return (a & 0x8000) == (b & 0x8000) && std::abs(int{a} - int{b}) <= 1;
}

// Check the active Q8_1 scale, sum and nearest code against the float row.
// The stored d * sum may be one half ulp from the reference rounding: at a
// round-to-even tie, the device's fast-math step lands on either neighbour.
inline std::vector<float> CheckPacked(std::span<const float> values,
                                      std::span<const std::uint8_t> packed,
                                      std::size_t width, std::size_t stride,
                                      std::uint8_t poison) {
  std::vector<float> decoded(values.size());
  for (std::size_t t = 0; t < values.size() / width; ++t) {
    for (std::size_t col = 0; col < width; col += 32) {
      const auto* b = packed.data() + t * stride + col / 32 * 36;
      __half header[2];
      std::memcpy(header, b, sizeof(header));
      float peak = 0;
      int sum = 0;
      for (std::size_t j = 0; j < 32; ++j) {
        const float v = values[t * width + col + j];
        if (!std::isfinite(v))
          throw std::runtime_error("nonfinite Q8 activation");
        peak = std::max(peak, std::abs(v));
        sum += static_cast<std::int8_t>(b[4 + j]);
      }
      const float step = peak / 127;
      if (__half2float(header[0]) != __half2float(__float2half(step)) ||
          !WithinHalfUlp(header[1], sum * step))
        throw std::runtime_error("incorrect Q8_1 scale or sum");
      for (std::size_t j = 0; j < 32; ++j) {
        const auto code = static_cast<std::int8_t>(b[4 + j]);
        if ((step == 0 && code != 0) || std::abs(values[t * width + col + j] -
                                                 code * step) > step * 0.50002F)
          throw std::runtime_error("incorrect Q8_1 code");
        decoded[t * width + col + j] = __half2float(header[0]) * code;
      }
    }
    auto padding =
        packed.subspan(t * stride + width / 32 * 36, stride - width / 32 * 36);
    if (std::ranges::any_of(padding,
                            [poison](auto value) { return value != poison; }))
      throw std::runtime_error("overwrote Q8_1 padding");
  }
  return decoded;
}

inline void CheckDecodeMix(
    std::span<const float> xn, std::span<const float> gate,
    std::span<const float> mixed, std::size_t hidden,
    std::span<const float> weight, std::span<const float> inject,
    float mix_roundoff = 16 * std::numeric_limits<float>::epsilon(),
    size_t chunk = 256) {
  for (std::size_t t = 0; t < mixed.size() / hidden; ++t) {
    for (std::size_t h = 0; h < hidden; ++h) {
      float ref = 0, magnitude = 0;
      for (std::size_t stream = 0; stream < 4; ++stream) {
        const auto i = (t * 4 + stream) * hidden + h;
        ref += xn[i] / (1.0F + std::exp(-gate[i]));
        magnitude += std::abs(xn[i]);
      }
      const auto v = mixed[t * hidden + h];
      if (!std::isfinite(v) || std::abs(v - ref / 4) > mix_roundoff * magnitude)
        throw std::runtime_error("incorrect HC mixed activation");
    }
    const auto parts = (hidden + chunk - 1) / chunk;
    for (std::size_t o = 0; o < 4 && !inject.empty(); ++o)
      for (std::size_t p = 0; p < parts; ++p) {
        float ref = 0;
        double magnitude = 0;
        for (std::size_t s = 0; s < 4; ++s)
          for (std::size_t h = p * chunk; h < std::min(hidden, (p + 1) * chunk);
               ++h) {
            const float term =
                xn[(t * 4 + s) * hidden + h] * weight[(o * 4 + s) * hidden + h];
            ref += term;
            magnitude += std::abs(term);
          }
        const auto v = inject[(t * 4 + o) * parts + p];
        if (!std::isfinite(v) ||
            std::abs(v - ref) >
                32 * std::numeric_limits<float>::epsilon() * magnitude)
          throw std::runtime_error("incorrect HC decode inject partial");
      }
  }
}

inline void CheckInject(std::span<const __half> norm,
                        std::span<const float> inject_weights,
                        std::size_t hidden, std::span<const float> inject) {
  const auto tokens = norm.size() / (4 * hidden), dim = 4 * hidden;
  const auto parts = (hidden + 1023) / 1024;
  if (inject.size() != tokens * 4 * parts || inject_weights.size() != 4 * dim)
    throw std::runtime_error("invalid HC inject shape");
  for (std::size_t t = 0; t < tokens; ++t)
    for (std::size_t o = 0; o < 4; ++o)
      for (std::size_t p = 0; p < parts; ++p) {
        float ref = 0;
        double magnitude = 0;
        for (std::size_t s = 0; s < 4; ++s)
          for (std::size_t h = p * 1024; h < std::min(hidden, (p + 1) * 1024);
               ++h) {
            const auto col = s * hidden + h;
            const float term = inject_weights[o * dim + col] *
                               __half2float(norm[t * dim + col]);
            ref += term;
            magnitude += std::abs(term);
          }
        const float v = inject[(t * 4 + o) * parts + p];
        if (!std::isfinite(v) ||
            std::abs(v - ref) >
                32 * std::numeric_limits<float>::epsilon() * magnitude)
          throw std::runtime_error("incorrect HC inject partial");
      }
}

// Four-stream HC mixer. Compare the gate projections with the model's F32
// dots and verify each requested output representation against its own row.
inline void CheckMix(std::span<const std::uint8_t> weights,
                     std::span<const __half> low, std::span<const __half> norm,
                     std::span<const float> inject_weights, std::size_t hidden,
                     std::size_t rank, std::span<const float> baseline,
                     std::span<const float> mixed, std::span<const __half> half,
                     std::span<const std::uint8_t> tiled,
                     std::span<const float> inject) {
  const std::vector<float> input(low.begin(), low.end());
  const auto tokens = low.size() / rank;
  const auto dim = 4 * hidden;
  double squared_error = 0, energy = 0;
  for (std::size_t t = 0; t < tokens; ++t) {
    for (std::size_t b = 0; b < hidden; b += 32) {
      float peak = 0;
      for (std::size_t j = 0; j < 32; ++j) {
        const auto i = t * hidden + b + j;
        if (!std::isfinite(mixed[i]) || !std::isfinite(baseline[i]))
          throw std::runtime_error("nonfinite HC mixed output");
        if (!half.empty() && !(std::abs(__half2float(half[i]) - mixed[i]) <=
                               std::ldexp(std::abs(mixed[i]), -11) + 0x1p-25F))
          throw std::runtime_error("incorrect HC narrowed output");
        peak = std::max(peak, std::abs(mixed[i]));
        if (mixed[i] == baseline[i] && t != 0 && b + j != t % hidden)
          continue;
        float ref = 0;
        for (std::size_t s = 0; s < 4; ++s) {
          const auto row = s * hidden + b + j;
          const float gate = quant::DotProductQ8_0(
              weights.data() + row * (rank / 32) * 34,
              std::span(input).subspan(t * rank, rank), rank);
          ref += __half2float(norm[t * dim + row]) / (1.0F + std::exp(-gate));
        }
        ref *= 0.25F;
        float error =
            std::max(std::abs(mixed[i] - ref), std::abs(baseline[i] - ref));
        if (!half.empty()) {
          const float rounding = std::ldexp(std::abs(ref), -11) + 0x1p-25F;
          error =
              std::max(error, std::abs(__half2float(half[i]) - ref) - rounding);
        }
        squared_error += double(error) * error;
        energy += double(ref) * ref;
      }
      if (!tiled.empty()) {
        const auto* tile =
            tiled.data() + ((t / 16) * (hidden / 32) + b / 32) * 576;
        float step;
        std::memcpy(&step, tile + 512 + t % 16 * 4, sizeof(step));
        if (!std::isfinite(step) ||
            std::abs(step * 127 - peak) >
                2 * std::numeric_limits<float>::epsilon() * peak)
          throw std::runtime_error("invalid HC tiled Q8 scale");
        for (std::size_t j = 0; j < 32; ++j) {
          const auto q = static_cast<std::int8_t>(
              tile[j / 16 * 256 + t % 16 * 16 + j % 16]);
          if (std::abs(q * step - mixed[t * hidden + b + j]) > step * 0.50002F)
            throw std::runtime_error("invalid HC tiled Q8 code");
        }
      }
    }
  }
  if (!inject.empty())
    CheckInject(norm, inject_weights, hidden, inject);
  if (squared_error > 1e-4 * energy)
    throw std::runtime_error("HC mix exceeds F32 projection budget");
}

}  // namespace gufo::tests::q8_projection
