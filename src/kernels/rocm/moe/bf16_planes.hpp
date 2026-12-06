#pragma once
#include <hip/hip_runtime.h>
namespace gufo::hip::moe {
__device__ __forceinline__ float bf2f(uint32_t b) {
  return __uint_as_float(b << 16);
}
__device__ __forceinline__ uint32_t f2bf_rne(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// x = t[0] + ... + t[NT - 1]: every term but the last truncated (exact
// remainders), the last rounded to nearest even. Three terms are exact for
// normal x (each truncated term takes 8 significant bits, the remainder after
// two has at most 8); one term is the nearest BF16.
template<int NT>
__device__ __forceinline__ void split_terms(float x, uint32_t (&t)[NT]) {
  float r = x;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
    t[j] = j + 1 < NT ? __float_as_uint(r) >> 16 : f2bf_rne(r);
    if (j + 1 < NT)
      r = r - bf2f(t[j]);
  }
}

template<int Terms>
__global__ void SplitPlanes(const float* x, unsigned stride, unsigned rows,
                            unsigned width, uint16_t* out) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= size_t(rows) * (width / 4))
    return;
  const size_t r = i / (width / 4), c = i % (width / 4) * 4;
  float v[4];
  __builtin_memcpy(v, x + r * stride + c, sizeof(v));
  uint16_t packed[Terms][4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    uint32_t terms[Terms];
    split_terms<Terms>(v[j], terms);
    for (unsigned s = 0; s < Terms; ++s)
      packed[s][j] = terms[s];
  }
  for (unsigned s = 0; s < Terms; ++s)
    __builtin_memcpy(out + (s * size_t(rows) + r) * width + c, packed[s],
                     sizeof(packed[s]));
}
}  // namespace gufo::hip::moe
