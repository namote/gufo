#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::activation {
template<bool FastExp>
__device__ inline float GateDenominator(float gate) {
  return 1.F + (FastExp ? __expf(-gate) : expf(-gate));
}

// Fused epilogues retain their original exponential and division rounding.
template<bool FastExp = false>
__device__ inline float GatedValue(float numerator, float gate) {
  return numerator / GateDenominator<FastExp>(gate);
}
__device__ inline float SigmoidF(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_rcpf(GateDenominator<true>(x));
#else
  return GatedValue<true>(1.F, x);
#endif
}
__device__ inline float SiluF(float x, float up = 1.F) {
#pragma clang fp reassociate(off) contract(off)
  return (x * up) * SigmoidF(x);
}
}  // namespace gufo::hip::activation
