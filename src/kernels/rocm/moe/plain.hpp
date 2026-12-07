#pragma once
#include "src/kernels/rocm/gemm/row_dot.hpp"

namespace gufo::hip::moe {
template<class T>
struct ScalarWeight {
  using Value = T;
};

struct FloatInputs {
  const float* x;
  template<class Weight>
  __device__ float Dot(Weight, const void* w, size_t row, unsigned k,
                       unsigned token, size_t ldx) const {
    using T = typename Weight::Value;
    float sum[1];
    gemm::RowDots<1, 1, 16 / sizeof(T), false>(
        static_cast<const T*>(w) + row * k, x + size_t(token) * ldx, k, ldx, 1,
        sum);
    return sum[0];
  }
};
}  // namespace gufo::hip::moe
