#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::elementwise {
// out[c][r] = in[r][c] for a rows x cols matrix.
template<class T>
__global__ void TransposeKernel(const T* in, T* out, unsigned rows,
                                unsigned cols, unsigned stride = 0) {
  if (!stride)
    stride = rows;
  __shared__ T tile[32][33];
  const unsigned c = blockIdx.x * 32 + threadIdx.x;
  const unsigned r0 = blockIdx.y * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    tile[i][threadIdx.x] =
        r0 + i < rows && c < cols ? in[std::size_t{r0 + i} * cols + c] : T{};
  __syncthreads();
  const unsigned r = r0 + threadIdx.x;
  const unsigned c0 = blockIdx.x * 32;
  for (unsigned i = threadIdx.y; i < 32; i += blockDim.y)
    if (c0 + i < cols && r < stride)
      out[std::size_t{c0 + i} * stride + r] = tile[threadIdx.x][i];
}

}  // namespace gufo::hip::elementwise
