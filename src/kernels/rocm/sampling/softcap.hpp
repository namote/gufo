#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::logits {
__device__ inline float Softcap(float x, float cap) {
  return cap > 0.F ? cap * tanhf(x / cap) : x;
}
static __global__ void CapRows(float* x, size_t n, float cap) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    x[i] = Softcap(x[i], cap);
}
}  // namespace gufo::hip::logits
