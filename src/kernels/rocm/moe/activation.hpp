#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"

namespace gufo::hip::moe {
__device__ inline float Situ(float gate, float up, float beta,
                             float linear_beta) {
  return activation::GatedValue(beta * tanhf(gate / beta), gate) *
         (linear_beta * tanhf(up / linear_beta));
}
}  // namespace gufo::hip::moe
