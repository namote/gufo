// Fused query and gated context rows against the scalar attention definition,
// with and without the KVarN rotation and YaRN.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/qwen4exp/cpu_ops.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/support/kvarn_fake_quant.hpp"

namespace cpu = gufo::models::qwen4exp::cpu;
namespace q = gufo::models::qwen4exp::rocm;
namespace {

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

template<typename T>
struct Buffer {
  explicit Buffer(std::size_t n) : count(n) {
    CheckHip(hipMalloc(&data, n * sizeof(T) + 256), "malloc");
  }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Upload(const std::vector<T>& v) {
    CheckHip(
        hipMemcpy(data, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice),
        "upload");
  }
  std::vector<T> Download() const {
    std::vector<T> v(count);
    CheckHip(
        hipMemcpy(v.data(), data, count * sizeof(T), hipMemcpyDeviceToHost),
        "download");
    return v;
  }
  T* data{nullptr};
  std::size_t count;
};

std::vector<float> Normal(std::size_t n, std::uint32_t seed, float scale) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d;
  std::vector<float> v(n);
  for (auto& x : v)
    x = d(rng) * scale;
  return v;
}

void CheckRows(std::span<const float> reference, std::span<const float> actual,
               const char* label, float bound) {
  if (reference.size() != actual.size() || actual.empty())
    throw std::runtime_error(std::string(label) + " row shape mismatch");
  double max_abs = 0, sum_squared = 0;
  for (std::size_t i = 0; i < reference.size(); ++i) {
    const double error = std::abs(double(actual[i]) - reference[i]);
    if (!std::isfinite(error))
      throw std::runtime_error(std::string(label) + " nonfinite output");
    sum_squared += error * error;
    max_abs = std::max(max_abs, error);
  }
  std::cout << label << " vs F32: RMSE "
            << std::sqrt(sum_squared / reference.size()) << ", max abs "
            << max_abs << '\n';
  if (max_abs > bound)
    throw std::runtime_error(std::string(label) + " exceeds F32 roundoff");
}

}  // namespace

int main() {
  try {
    constexpr std::uint32_t kHeads = 24, kDim = 256, kRotary = 64;
    constexpr std::uint32_t kTokens = 37;
    constexpr std::uint32_t kStride = 2 * kHeads * kDim;
    constexpr float kTheta = 10000000.0F, kEps = 1e-6F;
    Buffer<float> qg(std::size_t{kTokens} * kStride);
    Buffer<float> gamma(kDim);
    Buffer<std::uint32_t> pos(1);
    const auto input = Normal(qg.count, 1, 1.0F);
    const auto weights = Normal(kDim, 2, 0.3F);
    qg.Upload(input);
    gamma.Upload(weights);
    pos.Upload({1234});
    const std::size_t rows = std::size_t{kTokens} * kHeads * kDim;
    std::vector<float> queries(rows), gates(rows);
    for (std::size_t base = 0; base < rows; base += kDim) {
      std::copy_n(input.data() + 2 * base, kDim, queries.data() + base);
      std::copy_n(input.data() + 2 * base + kDim, kDim, gates.data() + base);
    }
    for (const bool yarn_on : {false, true}) {
      gufo::models::qwen4exp::YarnRope yarn{};
      if (yarn_on) {
        yarn.enabled = 1;
        yarn.inv_factor = 0.25F;
        yarn.low = 4.0F;
        yarn.high = 24.0F;
        yarn.mscale = 1.1F;
      }
      for (const bool rotate : {false, true}) {
        auto reference = queries;
        for (std::size_t base = 0; base < rows; base += kDim) {
          auto head = std::span(reference).subspan(base, kDim);
          cpu::RmsNorm(head, weights.data(), kEps);
          cpu::Rope(head.data(), 1, kDim, kRotary,
                    1234 + base / (kHeads * kDim), kTheta, yarn);
          if (rotate)
            gufo::testing::kvarn::Hadamard(head);
        }
        Buffer<float> q_new(rows), gate_new(rows);
        if (!q::AttentionQueryRows(qg.data, kStride, gamma.data, q_new.data,
                                   gate_new.data, kTokens, kHeads, kDim,
                                   kRotary, pos.data, kTheta, kEps, rotate,
                                   nullptr, nullptr, yarn))
          throw std::runtime_error("AttentionQueryRows refused the shape");
        CheckHip(hipDeviceSynchronize(), "sync");
        // Float frequency rounding is amplified by the absolute rotary
        // position.
        const float eps = std::numeric_limits<float>::epsilon();
        CheckRows(reference, q_new.Download(), "query",
                  4 * (1234 + kTokens) * eps);
        CheckRows(gates, gate_new.Download(), "unpacked gate", 0.F);
      }
    }
    // Context: rotate out of the KVarN frame, then the output gate.
    Buffer<float> ctx_new(rows);
    auto ctx = Normal(rows, 3, 1.0F);
    ctx_new.Upload(ctx);
    for (std::size_t base = 0; base < rows; base += kDim) {
      auto head = std::span(ctx).subspan(base, kDim);
      gufo::testing::kvarn::Hadamard(head);
      for (std::size_t i = 0; i < kDim; ++i)
        head[i] *= cpu::Sigmoid(gates[base + i]);
    }
    q::GateRotatedContext(ctx_new.data, qg.data, kStride, kTokens, kHeads,
                          nullptr);
    CheckHip(hipDeviceSynchronize(), "sync");
    // Eight butterfly stages and one sigmoid/product on unit-scale inputs.
    CheckRows(ctx, ctx_new.Download(), "gated context",
              32 * std::numeric_limits<float>::epsilon());
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
