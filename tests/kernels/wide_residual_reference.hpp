#pragma once
// Scalar oracle of the wide residual, written from its definition (Mistral 5
// Nano, DEFINITION.md section b). It shares no code with the kernels or the
// load-time coefficient builder: the GPU operator tests compare against it.
//
// Per row, `streams` copies S_s of the hidden state of `width` values:
//   Read:  mix = sum_s sigmoid(read_logit[s]) * S_s, rounded to BF16, then
//          RMSNorm(mix) * weight = mix / sqrt(mean(mix^2) + eps) * weight.
//   Write: S_s <- S_s * (1 - max_forget * sigmoid(-retention_logit[s]))
//                 + 2 * sigmoid(write_logit[s]) * u,
//          computed exactly and rounded once to the stream storage.
// Arithmetic is double; streams hold values representable in their storage.
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include "src/core/quant/host_convert.hpp"

namespace gufo::tests::wide {

enum class Storage { kBF16, kF16, kF32 };

inline double Sigmoid(double x) {
  return 1.0 / (1.0 + std::exp(-x));
}

/// IEEE binary16 bits as a float (exact).
inline float HalfToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h & 0x8000U) << 16;
  const std::uint32_t exponent = (h >> 10) & 0x1FU;
  const std::uint32_t mantissa = h & 0x3FFU;
  if (exponent == 0) {
    const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
    return sign ? -magnitude : magnitude;
  }
  if (exponent == 31)
    return std::bit_cast<float>(sign | 0x7F800000U | (mantissa << 13));
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) |
                              (mantissa << 13));
}

/// `v` rounded to nearest even in the storage type, as a float.
inline float Round(Storage storage, double v) {
  const auto f = static_cast<float>(v);
  switch (storage) {
    case Storage::kBF16:
      return quant::Bf16ToFloat(quant::FloatToBf16Rne(f));
    case Storage::kF16:
      return HalfToFloat(quant::FloatToHalfRne(f));
    case Storage::kF32:
      return f;
  }
  throw std::invalid_argument("storage");
}

/// One row's streams, [stream][width].
struct Row {
  std::size_t streams, width;
  std::vector<float> values;
  float At(std::size_t s, std::size_t c) const {
    return values.at(s * width + c);
  }
};

/// The normalized read of one row.
inline std::vector<double> Read(const Row& row,
                                std::span<const float> read_logit,
                                std::span<const float> weight, double eps) {
  if (read_logit.size() != row.streams || weight.size() != row.width)
    throw std::invalid_argument("wide read operands");
  std::vector<double> mix(row.width);
  double energy = 0;
  for (std::size_t c = 0; c < row.width; ++c) {
    double sum = 0;
    for (std::size_t s = 0; s < row.streams; ++s)
      sum += Sigmoid(read_logit[s]) * row.At(s, c);
    mix[c] = Round(Storage::kBF16, sum);
    energy += mix[c] * mix[c];
  }
  const double inv = 1.0 / std::sqrt(energy / row.width + eps);
  for (std::size_t c = 0; c < row.width; ++c)
    mix[c] *= inv * weight[c];
  return mix;
}

/// Writes u into the row's streams in place.
inline void Write(Row& row, std::span<const float> retention_logit,
                  std::span<const float> write_logit, double max_forget,
                  std::span<const double> u, Storage storage) {
  if (retention_logit.size() != row.streams ||
      write_logit.size() != row.streams || u.size() != row.width)
    throw std::invalid_argument("wide write operands");
  for (std::size_t s = 0; s < row.streams; ++s) {
    const double keep = 1.0 - max_forget * Sigmoid(-retention_logit[s]);
    const double gain = 2.0 * Sigmoid(write_logit[s]);
    for (std::size_t c = 0; c < row.width; ++c) {
      auto& v = row.values.at(s * row.width + c);
      v = Round(storage, v * keep + gain * u[c]);
    }
  }
}

}  // namespace gufo::tests::wide
