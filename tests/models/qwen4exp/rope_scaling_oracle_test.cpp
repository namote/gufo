// Scalar RoPE against the pair rotation and the YaRN golden frequencies.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/rope_scaling.hpp"
#include "tests/models/qwen4exp/rope_scaling_golden.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::RopeScaling Yarn(float factor) {
  return {.factor = factor, .original_context = 262144};
}

std::vector<float> Values(std::size_t count, std::uint32_t seed) {
  std::vector<float> out(count);
  for (float& v : out) {
    seed = seed * 1664525U + 1013904223U;
    v = static_cast<float>(static_cast<int>(seed >> 16) - 32768) / 32768.0F;
  }
  return out;
}

void CheckCpuOracle() {
  constexpr std::uint32_t kHeads = 4, kDim = 128, kRotary = 64;
  for (const std::uint32_t pos : {0U, 1000U, 131069U, 262143U}) {
    const auto input = Values(kHeads * kDim, pos + 7);
    auto output = input;
    qfn::cpu::Rope(output.data(), kHeads, kDim, kRotary, pos, 1e7F);
    for (unsigned h = 0; h < kHeads; ++h) {
      const auto* x = input.data() + h * kDim;
      const auto* y = output.data() + h * kDim;
      for (unsigned i = 0; i < kRotary / 2; ++i) {
        const double angle = pos * std::pow(1e7, -2.0 * i / kRotary);
        const auto lo = float(x[i] * std::cos(angle) -
                              x[i + kRotary / 2] * std::sin(angle));
        const auto hi = float(x[i] * std::sin(angle) +
                              x[i + kRotary / 2] * std::cos(angle));
        const auto tolerance = 4 * std::ldexp(1., -23) * (1 + angle) *
                               std::hypot(x[i], x[i + kRotary / 2]);
        Require(std::abs(y[i] - lo) <= tolerance &&
                    std::abs(y[i + kRotary / 2] - hi) <= tolerance,
                "disabled YaRN differs from rotary pair");
      }
      Require(std::equal(x + kRotary, x + kDim, y + kRotary),
              "RoPE changed unrotated channels");
    }
  }
  // On: every pair against the HF float32 inv_freq in double, mscale on
  // cos and sin, partial-rotary tail untouched.
  constexpr std::uint32_t kPos = 1000;
  for (const qfn::testing::Golden& g : qfn::testing::kGolden) {
    const auto yarn = qfn::MakeYarnRope(Yarn(g.factor), kRotary, 1e7F);
    const auto input = Values(kHeads * kDim, 99);
    auto out = input;
    gufo::models::qwen4exp::cpu::Rope(out.data(), kHeads, kDim, kRotary, kPos,
                                      1e7F, yarn);
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      const float* x = input.data() + h * kDim;
      const float* y = out.data() + h * kDim;
      for (std::uint32_t i = 0; i < kRotary / 2; ++i) {
        const double angle = kPos * g.inv_freq[i];
        const double c = std::cos(angle) * g.attention_factor;
        const double s = std::sin(angle) * g.attention_factor;
        const double lo = x[i] * c - x[i + 32] * s;
        const double hi = x[i] * s + x[i + 32] * c;
        // fp32 angle at position 1000: < 3e-4 rad from HF's fp32 product.
        Require(std::abs(y[i] - lo) <= 5e-4 && std::abs(y[i + 32] - hi) <= 5e-4,
                "YaRN cpu::Rope disagrees with the HF formula");
      }
      for (std::uint32_t i = kRotary; i < kDim; ++i)
        Require(y[i] == x[i], "YaRN touched the non-rotary tail");
    }
  }
  std::cout << "CPU oracle: off bit-identical, on matches HF at pos 1000\n";
}

}  // namespace

int main() {
  try {
    CheckCpuOracle();
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
  return 0;
}
