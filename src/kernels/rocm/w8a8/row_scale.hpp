#pragma once
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::w8a8 {
template<class T>
__global__ void QuantizeRowScale(const T* input, unsigned rows,
                                 unsigned columns, int8_t* output,
                                 float* scales) {
  const unsigned row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (row >= rows)
    return;
  const unsigned lane = threadIdx.x % 32;
  const size_t base = size_t(row) * columns;
  float peak = 0.F;
  for (unsigned j = lane; j < columns; j += 32)
    peak = fmaxf(peak, fabsf(float(input[base + j])));
  for (unsigned step = 16; step; step /= 2)
    peak = fmaxf(peak, __shfl_xor(peak, step, 32));
  for (unsigned j = lane; j < columns; j += 32)
    output[base + j] = QuantizeQ8Value<true>(float(input[base + j]), peak).code;
  if (!lane)
    scales[row] = peak ? peak / 127.F : 1.F;
}
}  // namespace gufo::hip::w8a8
