#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"
namespace gufo::hip::recurrent {
/// log(decay) = a * softplus(alpha + dt) (a < 0): the chunked prefill sums
/// it over sub-steps instead of multiplying decays.
__device__ __forceinline__ float LogDecay(float projected, float weight,
                                          float bias) {
  const float x = projected + bias;
  return weight * (x > 20.0F ? x : log1pf(expf(x)));
}
__device__ __forceinline__ float Decay(float projected, float weight,
                                       float bias) {
  return expf(LogDecay(projected, weight, bias));
}
__device__ __forceinline__ float Beta(float projected) {
  return activation::GatedValue(1.0F, projected);
}
}  // namespace gufo::hip::recurrent
