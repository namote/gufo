#pragma once

#include <hip/hip_runtime.h>

#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {
// Per-row symmetric scale. The dictionary is consumed across rows at each
// rank, so store the codes transposed during the initial upload.
template<class T>
__global__ void QuantizeTransposedRows(const T* src, unsigned rows,
                                       unsigned width, int8_t* out,
                                       float* scales) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  const T* x = src + size_t(row) * width;
  float mx = 0.f;
  for (unsigned j = 0; j < width; ++j)
    mx = fmaxf(mx, fabsf(float(x[j])));
  for (unsigned j = 0; j < width; ++j)
    out[size_t(j) * rows + row] = QuantizeQ8Value<true>(float(x[j]), mx).code;
  scales[row] = mx > 0 ? mx / 127.F : 1.F;
}
}  // namespace gufo::hip::w8a8
