#pragma once
#include "src/kernels/rocm/gemm/row_dot.hpp"

namespace gufo::hip::norm {
template<class T>
__global__ void SquaredRows(const T* table, unsigned rows, unsigned width,
                            float* out) {
  const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows)
    return;
  const T* x = table + size_t(row) * width;
  const float ss = gemm::RowDot(x, x, width);
  if (threadIdx.x % 32 == 0)
    out[row] = ss;
}
}  // namespace gufo::hip::norm
