#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::activation {
template<bool FastExp>
__device__ inline float GateExp(float x) {
  return FastExp ? __expf(x) : expf(x);
}

// Below the tail bound, 1 + e^-g exceeds 2^115 and fast math's reciprocal and
// exponential flush their subnormal results (SiLU gave -0 at -87.5 and NaN
// below -1.7e38). There sigmoid(g) = e^g / (1 + e^g) = e^g in FP32, so the
// tail takes e^(g + 64 ln 2) and scales the product by 2^-64 with an IEEE
// multiply. Above the bound the arithmetic is unchanged.
inline constexpr float kGateTail = -80.F;
inline constexpr float kGateTailShift = 0x1.62e430p+5F;  // 64 ln 2
inline constexpr float kGateTailScale = 0x1p-64F;

// Fused epilogues retain their original exponential and division rounding.
template<bool FastExp = false>
__device__ inline float GatedValue(float numerator, float gate) {
#pragma clang fp reassociate(off)
  const bool tail = gate < kGateTail;
  const float e = GateExp<FastExp>(tail ? gate + kGateTailShift : -gate);
  return tail ? (numerator * e) * kGateTailScale : numerator / (1.F + e);
}
__device__ inline float SigmoidF(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  const bool tail = x < kGateTail;
  const float e = __expf(tail ? x + kGateTailShift : -x);
  return tail ? e * kGateTailScale : __builtin_amdgcn_rcpf(1.F + e);
#else
  return GatedValue<true>(1.F, x);
#endif
}
__device__ inline float SiluF(float x, float up = 1.F) {
#pragma clang fp reassociate(off)
#if defined(__HIP_DEVICE_COMPILE__)
  const bool tail = x < kGateTail;
  const float e = __expf(tail ? x + kGateTailShift : -x);
  return tail ? ((x * e) * up) * kGateTailScale
              : (x * up) * __builtin_amdgcn_rcpf(1.F + e);
#else
  return (x * up) * SigmoidF(x);
#endif
}
}  // namespace gufo::hip::activation
