#pragma once
#include "src/kernels/rocm/norm/rms.hpp"

namespace gufo::hip::norm {
// Read may also store a residual. Each element is visited exactly once.
template<class Read>
__global__ void RowInverses(unsigned width, float eps, float* inverse,
                            Read read) {
  __shared__ float waves[8];
  float energy = 0;
  for (unsigned c = threadIdx.x; c < width; c += blockDim.x) {
    const float x = read(blockIdx.x, c);
    energy = fmaf(x, x, energy);
  }
  const float value = InverseRms(energy, width, eps, waves);
  if (!threadIdx.x)
    inverse[blockIdx.x] = value;
}
template<class Read>
void InverseRows(unsigned rows, unsigned width, float eps, float* output,
                 hipStream_t stream, Read read) {
  if (rows && width)
    RowInverses<<<rows, 256, 0, stream>>>(width, eps, output, read);
}
}  // namespace gufo::hip::norm
