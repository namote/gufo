#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "src/kernels/rocm/gemm/hipblaslt.hpp"
#include "src/kernels/rocm/gemm/prefill_fp16.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"
#include "tests/core/dense_reference.hpp"

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void Check(hipError_t status) {
  Require(status == hipSuccess, hipGetErrorString(status));
}

float AsFloat(std::uint16_t value, hipDataType type) {
  return type == HIP_R_16BF
             ? std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16)
             : __half2float(std::bit_cast<__half>(value));
}

struct Buffer {
  void* data{nullptr};
  explicit Buffer(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

}  // namespace

int main() {
  try {
    using gufo::hip::HipblasLtGemm;
    HipblasLtGemm warmed({.ignore_environment = true});
    constexpr int max_n = 4096;
    for (const auto [type, m, k] :
         {std::tuple{HIP_R_16F, 96, 2560}, std::tuple{HIP_R_16F, 513, 2560},
          std::tuple{HIP_R_16F, 17, 2560}, std::tuple{HIP_R_16F, 33, 96},
          std::tuple{HIP_R_16F, 33, 48}, std::tuple{HIP_R_16BF, 35, 67},
          std::tuple{HIP_R_16BF, 64, 2560}, std::tuple{HIP_R_16BF, 128, 2560},
          std::tuple{HIP_R_16BF, 256, 2560},
          std::tuple{HIP_R_16BF, 512, 2560}}) {
      std::vector<std::uint16_t> weights(static_cast<std::size_t>(m) * k);
      std::vector<std::uint16_t> input(static_cast<std::size_t>(max_n) * k);
      unsigned rng = 123;
      for (auto* values : {&weights, &input}) {
        for (auto& v : *values) {
          rng ^= rng << 13;
          rng ^= rng >> 17;
          rng ^= rng << 5;
          const float value =
              static_cast<float>(int(rng % 8193) - 4096) / 4096.0F;
          // Independent round-to-nearest-even for these finite BF16 inputs.
          const auto bits = std::bit_cast<std::uint32_t>(value);
          v = type == HIP_R_16BF
                  ? static_cast<std::uint16_t>(
                        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16)
                  : std::bit_cast<std::uint16_t>(__float2half_rn(value));
        }
      }
      Buffer a(weights.size() * sizeof(__half));
      Buffer b(input.size() * sizeof(__half));
      Buffer c(static_cast<std::size_t>(m) * max_n * sizeof(float));
      Check(hipMemcpy(a.data, weights.data(), weights.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
      Check(hipMemcpy(b.data, input.data(), input.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
      const auto score = [&](const std::vector<float>& lhs,
                             const std::vector<float>& rhs) {
        return gufo::test::CheckDenseProjection(
            lhs, rhs, m, k,
            [&](std::size_t row, std::size_t j) {
              return AsFloat(weights[row * k + j], type);
            },
            [&](std::size_t t, std::size_t j) {
              return AsFloat(input[t * k + j], type);
            },
            "prepared 16-bit projection");
      };
      const auto own = [&](int off, int tokens) {
        const auto* src = static_cast<__half*>(b.data) + std::size_t(off) * k;
        auto* dst = static_cast<float*>(c.data) + std::size_t(off) * m;
        namespace q = gufo::models::qwen4exp::rocm;
        return type == HIP_R_16BF
                   ? q::DenseBf16Gemm(a.data, src, dst, tokens, m, k, nullptr)
                   : gufo::hip::UnquantizedF16Gemm(a.data, src, dst, tokens, m,
                                                   k, nullptr);
      };
      if (k == 2560) {
        for (const auto [total, boundary] :
             {std::pair{136, 94}, std::pair{2048, 1025}, std::pair{3487, 777},
              std::pair{1619, 1612}, std::pair{1619, 1618},
              std::pair{1619, 1523}, std::pair{300, 293}}) {
          std::vector<float> bulk(std::size_t(m) * total), split(bulk.size());
          Check(hipMemset(c.data, 0xff, bulk.size() * sizeof(float)));
          Require(own(0, total), "own GEMM rejected");
          Check(hipMemcpy(bulk.data(), c.data, bulk.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          Check(hipMemset(c.data, 0xff, split.size() * sizeof(float)));
          for (const auto [off, n] : {std::pair{0, boundary},
                                      std::pair{boundary, total - boundary}}) {
            Require(own(off, n), "partial GEMM rejected");
          }
          Check(hipMemcpy(split.data(), c.data, split.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          score(bulk, split);
        }
      }
      // Vary shape order and use ragged sizes between the calibrated widths.
      for (int n : {4096, 2048, 9, 1024, 512, 129, 128, 513, 256}) {
        HipblasLtGemm fresh({.ignore_environment = true});
        std::vector<float> reference(static_cast<std::size_t>(m) * n);
        std::vector<float> actual(reference.size());
        auto* first = warmed.PrepareExact(type, n, m, k);
        auto* second = fresh.PrepareExact(type, n, m, k);
        Require(bool(first) == bool(second), "inconsistent preparation");
        if (k == 96)
          Require(first != nullptr, "missing workspace-free library plan");
        for (int pass = 0; pass < 3; ++pass) {
          auto& blas = pass == 1 ? fresh : warmed;
          Check(hipMemset(c.data, 0xff, actual.size() * sizeof(float)));
          if (first)
            blas.RunExact(pass == 1 ? *second : *first, a.data, b.data,
                          static_cast<float*>(c.data), nullptr);
          else
            Require(own(0, n), "native plan rejected");
          Check(hipMemcpy(actual.data(), c.data, actual.size() * sizeof(float),
                          hipMemcpyDeviceToHost));
          if (pass == 0)
            reference = actual;
          score(reference, actual);
        }
      }
    }
    std::cout << "PASS: F16/BF16 prepared projection replay, F16/BF16 "
                 "chunk boundaries, ragged shapes and F32 dots\n";
  } catch (const std::exception& error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
