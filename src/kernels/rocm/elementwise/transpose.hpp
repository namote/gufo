#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::elementwise {
// out[c][r] = in[r][c] for a rows x cols matrix.
static __global__ void TransposeKernel(const float* in, float* out,
                                       unsigned rows, unsigned cols) {
  __shared__ float tile[32][33];
  const unsigned c = blockIdx.x * 32 + threadIdx.x;
  const unsigned r0 = blockIdx.y * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    if (r0 + i < rows && c < cols)
      tile[i][threadIdx.x] = in[std::size_t{r0 + i} * cols + c];
  __syncthreads();
  const unsigned r = r0 + threadIdx.x;
  const unsigned c0 = blockIdx.x * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    if (c0 + i < cols && r < rows)
      out[std::size_t{c0 + i} * rows + r] = tile[threadIdx.x][i];
}

}  // namespace gufo::hip::elementwise
