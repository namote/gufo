#pragma once
#include <hip/hip_runtime.h>
namespace gufo::hip::recurrent {
__device__ __forceinline__ float Decay(float projected, float weight,
                                       float bias) {
  const float x = projected + bias;
  return expf(weight * (x > 20.0F ? x : log1pf(expf(x))));
}
__device__ __forceinline__ float Beta(float projected) {
  return 1.0F / (1.0F + expf(-projected));
}
}  // namespace gufo::hip::recurrent
