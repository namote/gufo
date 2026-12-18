// EncodeScaledE4m3RowsQ8_0 against an oracle written from the definition:
// every value takes the nearest E4M3 value of w / s (ties to the even code,
// saturating at +-448), times s; each 32-value block is then Q8_0 with
// d = amax / 127 (one F16 rounding) and codes round(x / d). The E4M3 grid is
// enumerated here, not taken from the encoder's converters.

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/weights/reencode.hpp"

namespace {

using gufo::core::weights::EncodeScaledE4m3RowsQ8_0;

void Require(bool ok, const std::string& what) {
  if (!ok)
    throw std::runtime_error(what);
}

// Finite E4M3 ("fn") magnitudes by code 0..126, exponent bias 7.
std::vector<double> E4m3Grid() {
  std::vector<double> grid;
  for (unsigned code = 0; code < 127; ++code) {
    const unsigned e = code >> 3, m = code & 7;
    grid.push_back(e == 0 ? std::ldexp(double(m), -9)
                          : std::ldexp(8.0 + m, int(e) - 10));
  }
  return grid;
}

double RoundE4m3(double x, const std::vector<double>& grid) {
  const double a = std::min(std::fabs(x), 448.0);
  std::size_t best = 0;
  for (std::size_t c = 1; c < grid.size(); ++c) {
    const double d = std::fabs(grid[c] - a), b = std::fabs(grid[best] - a);
    if (d < b || (d == b && c % 2 == 0))
      best = c;
  }
  return std::copysign(grid[best], x);
}

std::uint16_t Bf16(float v) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
  bits += 0x7FFFU + ((bits >> 16) & 1U);
  return static_cast<std::uint16_t>(bits >> 16);
}

float FromBf16(std::uint16_t b) {
  return std::bit_cast<float>(std::uint32_t{b} << 16);
}

}  // namespace

int main() {
  try {
    const auto grid = E4m3Grid();
    constexpr std::size_t rows = 5, cols = 128, block = 32;
    std::mt19937 rng(7);
    std::normal_distribution<float> normal(0.F, 1.F);
    std::vector<std::uint16_t> values(rows * cols);
    std::vector<float> scales(rows * cols / block);
    for (std::size_t i = 0; i < scales.size(); ++i)
      scales[i] = std::ldexp(1.F, int(i % 7) - 9);  // 2^-9 .. 2^-3
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < cols; ++c) {
        float v = normal(rng) * scales[r * (cols / block) + c / block] * 60.F;
        if (c == 3)
          v = scales[r * (cols / block)] * 900.F;  // saturates at 448 s
        if (c == 5)
          v = scales[r * (cols / block)] * std::ldexp(3.F, -11);  // subnormal
        values[r * cols + c] = Bf16(v);
      }
    // A padded source stride: rows are 8 bytes apart beyond their values.
    constexpr std::size_t stride = cols * 2 + 8;
    std::vector<std::uint8_t> src(rows * stride, 0xEE);
    for (std::size_t r = 0; r < rows; ++r)
      std::memcpy(src.data() + r * stride, values.data() + r * cols, cols * 2);
    const auto bytes = gufo::core::weights::Q8_0Bytes(rows, cols);
    std::vector<std::uint8_t> one(bytes), many(bytes);
    EncodeScaledE4m3RowsQ8_0(src.data(), stride, scales.data(), block, rows,
                             cols, one.data(), 1);
    EncodeScaledE4m3RowsQ8_0(src.data(), stride, scales.data(), block, rows,
                             cols, many.data(), 3);
    Require(one == many, "worker split changes the encoding");

    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t b = 0; b < cols / 32; ++b) {
        double want[32], amax = 0;
        for (std::size_t j = 0; j < 32; ++j) {
          const std::size_t c = b * 32 + j;
          const double s = scales[r * (cols / block) + c / block];
          want[j] = RoundE4m3(FromBf16(values[r * cols + c]) / s, grid) * s;
          amax = std::max(amax, std::fabs(want[j]));
        }
        const std::uint8_t* q = one.data() + (r * (cols / 32) + b) * 34;
        std::uint16_t d_bits = 0;
        std::memcpy(&d_bits, q, 2);
        const double d = gufo::quant::Fp16ToFloat(d_bits);
        const double d_want = gufo::quant::Fp16ToFloat(
            gufo::core::weights::FloatToFp16Bits(float(amax / 127.0)));
        Require(d == d_want, "Q8_0 scale of row " + std::to_string(r));
        for (std::size_t j = 0; j < 32; ++j) {
          const auto code = static_cast<std::int8_t>(q[2 + j]);
          const double inv = amax > 0 ? 1.0 / float(amax / 127.0) : 0.0;
          const double rounded = std::nearbyint(float(want[j]) * float(inv));
          Require(std::fabs(code - rounded) <= 1.0,
                  "Q8_0 code of row " + std::to_string(r));
          // The decoded value carries the E4M3 rounding up to the Q8 step.
          Require(std::fabs(code * d - want[j]) <= 0.51 * d + 1e-12,
                  "decoded value of row " + std::to_string(r));
        }
      }
    // Saturation: column 3 of every row decodes near 448 s.
    for (std::size_t r = 0; r < rows; ++r) {
      const double s = scales[r * (cols / block)];
      const std::uint8_t* q = one.data() + r * (cols / 32) * 34;
      std::uint16_t d_bits = 0;
      std::memcpy(&d_bits, q, 2);
      const double v =
          static_cast<std::int8_t>(q[2 + 3]) * gufo::quant::Fp16ToFloat(d_bits);
      Require(std::fabs(v - 448.0 * s) <= 448.0 * s / 100.0,
              "saturated value of row " + std::to_string(r));
    }
    bool refused = false;
    try {
      EncodeScaledE4m3RowsQ8_0(src.data(), stride, scales.data(), 48, rows,
                               cols, one.data(), 1);
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Require(refused, "a block that does not divide the row is refused");
    std::cout << "scaled_e4m3_reencode_test: ok\n";
  } catch (const std::exception& e) {
    std::cerr << "scaled_e4m3_reencode_test: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
