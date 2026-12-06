// Stable prefill projection against the scalar dot product of the stored
// weights and F32 activations, at every output position and tile offset.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/ops/plain_prefill_stable.hpp"

namespace {

using gufo::core::GgmlType;

int failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::cerr << "FAIL: " << what << "\n";
    ++failures;
  }
}

void Check(hipError_t e) {
  if (e != hipSuccess) {
    std::cerr << "hip error: " << hipGetErrorString(e) << "\n";
    std::abort();
  }
}

float WeightValue(const std::vector<std::uint16_t>& w16,
                  const std::vector<float>& w32, GgmlType type, std::size_t i) {
  switch (type) {
    case GgmlType::kF32:
      return w32[i];
    case GgmlType::kBF16:
      return std::bit_cast<float>(static_cast<std::uint32_t>(w16[i]) << 16);
    default:
      return static_cast<float>(std::bit_cast<_Float16>(w16[i]));
  }
}

void TestShape(GgmlType type, std::uint32_t n, std::uint32_t k,
               std::mt19937& rng) {
  constexpr std::uint32_t kMaxRows = 2048;
  std::normal_distribution<float> normal;
  std::vector<std::uint16_t> w16;
  std::vector<float> w32;
  if (type == GgmlType::kF32) {
    w32.resize(std::size_t(n) * k);
    for (auto& v : w32)
      v = normal(rng) * 0.05F;
  } else {
    w16.resize(std::size_t(n) * k);
    for (auto& v : w16) {
      const float f = normal(rng) * 0.05F;
      v = type == GgmlType::kBF16
              ? static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(f) >>
                                           16)
              : std::bit_cast<std::uint16_t>(static_cast<_Float16>(f));
    }
  }
  std::vector<float> x(std::size_t(kMaxRows) * k);
  for (auto& v : x)
    v = normal(rng);
  void* d_w = nullptr;
  float *d_x = nullptr, *d_got = nullptr;
  const std::size_t w_bytes =
      type == GgmlType::kF32 ? w32.size() * 4 : w16.size() * 2;
  Check(hipMalloc(&d_w, w_bytes));
  Check(hipMemcpy(d_w,
                  type == GgmlType::kF32 ? static_cast<const void*>(w32.data())
                                         : static_cast<const void*>(w16.data()),
                  w_bytes, hipMemcpyHostToDevice));
  Check(hipMalloc(&d_x, x.size() * 4));
  Check(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  Check(hipMalloc(&d_got, std::size_t(kMaxRows) * n * 4));
  // Decode each weight once. Widen the sum and round the reference output to
  // float so its error is independent of the GPU reduction order.
  std::vector<float> weights(std::size_t(n) * k);
  for (std::size_t i = 0; i < weights.size(); ++i)
    weights[i] = WeightValue(w16, w32, type, i);
  std::vector<float> expected(std::size_t(kMaxRows) * n),
      magnitude(expected.size());
  for (std::size_t r = 0; r < kMaxRows; ++r) {
    for (std::size_t j = 0; j < n; ++j) {
      double dot = 0.0, mag = 0.0;
      for (std::size_t i = 0; i < k; ++i) {
        const double product = double(weights[j * k + i]) * x[r * k + i];
        dot += product;
        mag += std::abs(product);
      }
      expected[r * n + j] = static_cast<float>(dot);
      magnitude[r * n + j] = static_cast<float>(mag);
    }
  }
  const char* tname = type == GgmlType::kF32    ? "F32"
                      : type == GgmlType::kBF16 ? "BF16"
                                                : "F16";
  for (std::uint32_t rows : {1U, 8U, 9U, 64U, 65U, 2048U}) {
    // Offset by one row: the tile position of every row shifts.
    for (std::uint32_t offset : {0U, 1U}) {
      if (rows + offset > kMaxRows)
        continue;
      const float* xs = d_x + std::size_t(offset) * k;
      Check(hipMemset(d_got, 0xff, std::size_t(kMaxRows) * n * 4));
      gufo::hip::LaunchPlainPrefillStable(type, d_w, xs, d_got, rows, n, k,
                                          nullptr);
      Check(hipDeviceSynchronize());
      std::vector<float> got(std::size_t(kMaxRows) * n);
      Check(
          hipMemcpy(got.data(), d_got, got.size() * 4, hipMemcpyDeviceToHost));
      const std::size_t count = std::size_t(rows) * n;
      std::size_t past = 0;
      double worst = 0.0;
      bool finite = true;
      for (std::size_t i = 0; i < count; ++i) {
        const std::size_t j = std::size_t(offset) * n + i;
        finite = finite && std::isfinite(got[i]);
        worst = std::max(worst,
                         std::abs(double(got[i]) - expected[j]) / magnitude[j]);
      }
      for (std::size_t i = count; i < got.size(); ++i)
        past += std::bit_cast<std::uint32_t>(got[i]) != 0xffffffffU;
      const std::string name = std::string(tname) + " n=" + std::to_string(n) +
                               " k=" + std::to_string(k) +
                               " rows=" + std::to_string(rows) +
                               " offset=" + std::to_string(offset);
      Expect(past == 0, name + ": wrote past the rows");
      Expect(finite, name + ": non-finite output");
      // FP32 chains of k / 32 terms plus a 32-way tree: |err| <= (k/32 + 5)
      // * 2^-24 * sum |w x| (first order), with margin.
      const double bound = (k / 32.0 + 5.0) * std::ldexp(1.0, -23);
      Expect(worst < bound,
             name + ": normalized dot error " + std::to_string(worst));
      std::cout << name << ": worst |error| / sum |wx| " << worst << " (bound "
                << bound << ")\n";
    }
  }
  Check(hipFree(d_w));
  Check(hipFree(d_x));
  Check(hipFree(d_got));
}

// This input underflows to zero in F32. Poison the output to detect a missing
// store.
void TestNegativeZero() {
  constexpr std::uint32_t n = 3, k = 132, rows = 5;
  const std::vector<float> w(n * k, -0x1p-100F);
  const std::vector<float> x(rows * k, 0x1p-100F);
  float *d_w = nullptr, *d_x = nullptr, *d_got = nullptr;
  Check(hipMalloc(&d_w, w.size() * 4));
  Check(hipMalloc(&d_x, x.size() * 4));
  Check(hipMalloc(&d_got, rows * n * 4));
  Check(hipMemcpy(d_w, w.data(), w.size() * 4, hipMemcpyHostToDevice));
  Check(hipMemcpy(d_x, x.data(), x.size() * 4, hipMemcpyHostToDevice));
  Check(hipMemset(d_got, 0xff, rows * n * 4));
  gufo::hip::LaunchPlainPrefillStable(GgmlType::kF32, d_w, d_x, d_got, rows, n,
                                      k, nullptr);
  Check(hipDeviceSynchronize());
  std::vector<float> got(rows * n);
  Check(hipMemcpy(got.data(), d_got, got.size() * 4, hipMemcpyDeviceToHost));
  for (const float value : got)
    Expect(value == 0.0F, "underflowed dot product");
  for (float* p : {d_w, d_x, d_got})
    Check(hipFree(p));
}

}  // namespace

int main() {
  std::cout << std::unitbuf;
  std::mt19937 rng(20261031);
  TestShape(GgmlType::kF16, 320, 10240, rng);  // HC down
  TestShape(GgmlType::kBF16, 67, 2597, rng);   // ragged n and k
  TestShape(GgmlType::kF32, 40, 300, rng);     // F32, k < one 512 pass
  TestShape(GgmlType::kF16, 512, 2560, rng);   // router-like
  TestNegativeZero();
  if (failures != 0) {
    std::cerr << failures << " failure(s)\n";
    return 1;
  }
  std::cout << "all plain stable checks passed\n";
  return 0;
}
