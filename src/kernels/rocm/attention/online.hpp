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
