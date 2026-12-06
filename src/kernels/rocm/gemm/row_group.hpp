#pragma once
#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
namespace gufo::hip::gemm {
struct RowMatrix {
  const void* weight;
  core::GgmlType type;
  float* output;
  std::size_t rows;
  template<unsigned Tokens>
  __device__ void Dots(const float* input, unsigned row, unsigned count,
                       unsigned k, float (&sums)[Tokens]) const {
    const auto off = std::size_t(row) * k;
    switch (type) {
      case core::GgmlType::kBF16:
        RowDots(static_cast<const hip_bfloat16*>(weight) + off, input, k, k,
                count, sums);
        break;
      case core::GgmlType::kF16:
        RowDots(static_cast<const __half*>(weight) + off, input, k, k, count,
                sums);
        break;
      case core::GgmlType::kF32:
        RowDots(static_cast<const float*>(weight) + off, input, k, k, count,
                sums);
        break;
      default:
        for (unsigned t = 0; t < count; ++t)
          sums[t] =
              QuantWarpBlockDot(type, weight, row, input + std::size_t(t) * k,
                                k, threadIdx.x % 32, 0, 1);
    }
  }
};
template<unsigned Count>
struct RowGroup {
  RowMatrix matrices[Count];
  const float* input;
  template<unsigned Tokens>
  __device__ void Project(unsigned row, unsigned first, unsigned count,
                          unsigned k) const {
    for (const auto& matrix : matrices) {
      if (row < matrix.rows) {
        float sums[Tokens];
        matrix.Dots(input + std::size_t(first) * k, row, count, k, sums);
        if (threadIdx.x % 32 == 0)
          for (unsigned t = 0; t < count; ++t)
            matrix.output[(std::size_t(first) + t) * matrix.rows + row] =
                sums[t];
        return;
      }
      row -= matrix.rows;
    }
  }
};
struct SwiGluRows {
  RowMatrix gate, up;
  const float* input;
  float* output;
  template<unsigned>
  __device__ void Project(unsigned row, unsigned, unsigned, unsigned k) const {
    float g[1], u[1];
    gate.Dots(input, row, 1, k, g);
    up.Dots(input, row, 1, k, u);
    if (threadIdx.x % 32 == 0)
      output[row] = activation::GatedValue(g[0], g[0]) * u[0];
  }
};
}  // namespace gufo::hip::gemm
