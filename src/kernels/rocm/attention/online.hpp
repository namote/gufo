#pragma once

#include <cmath>

#if defined(__HIPCC__)
#define GUFO_ATTENTION_INLINE __host__ __device__ __forceinline__
#else
#define GUFO_ATTENTION_INLINE inline
#endif

namespace gufo::hip::attention {

GUFO_ATTENTION_INLINE float SoftmaxScale(float previous, float maximum) {
  return previous == -INFINITY ? 0.F : expf(previous - maximum);
}

#if defined(__HIPCC__)
// SoftmaxScale on the hardware exp2, without expf's denormal-range rescale
// (a compare, subtract and select per weight): scales below 2^-126 flush to
// zero. For weights rounded to F16 afterwards.
__device__ __forceinline__ float FastSoftmaxScale(float previous,
                                                  float maximum) {
  return previous == -INFINITY ? 0.F : __expf(previous - maximum);
}
#endif

GUFO_ATTENTION_INLINE float SoftmaxUpdate(float score, float& maximum,
                                          float& denominator,
                                          float& correction) {
  const float next = fmaxf(maximum, score);
  correction = SoftmaxScale(maximum, next);
  const float weight = SoftmaxScale(score, next);
  maximum = next;
  denominator = fmaf(denominator, correction, weight);
  return weight;
}

}  // namespace gufo::hip::attention

#undef GUFO_ATTENTION_INLINE
