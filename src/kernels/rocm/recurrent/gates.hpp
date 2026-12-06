#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"
namespace gufo::hip::recurrent {
__device__ __forceinline__ float Decay(float projected, float weight,
                                       float bias) {
  const float x = projected + bias;
  return expf(weight * (x > 20.0F ? x : log1pf(expf(x))));
}
__device__ __forceinline__ float Beta(float projected) {
  return activation::GatedValue(1.0F, projected);
}
}  // namespace gufo::hip::recurrent
