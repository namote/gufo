#pragma once
#include "src/kernels/rocm/activation/sigmoid.hpp"

namespace gufo::hip::activation {
__device__ inline float GeluTanh(float x) {
  return 0.5F * x *
         (1.F + tanhf(0.7978845608028654F * (x + 0.044715F * x * x * x)));
}
__device__ inline float GeluErf(float x) {
  return 0.5F * x * (1.F + erff(0.7071067811865475F * x));
}
}  // namespace gufo::hip::activation
