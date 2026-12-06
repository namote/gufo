#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::activation {
// A numerator of one yields sigmoid, a numerator equal to the gate yields SiLU.
// Fused epilogues retain their original exponential and division rounding.
template<bool FastExp = false>
__device__ inline float GatedValue(float numerator, float gate) {
  const float e = FastExp ? __expf(-gate) : expf(-gate);
  return numerator / (1.F + e);
}
__device__ inline float SigmoidF(float x) {
  return GatedValue<true>(1.F, x);
}
__device__ inline float SiluF(float x) {
  return x * SigmoidF(x);
}
}  // namespace gufo::hip::activation
