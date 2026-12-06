#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::moe {
__device__ inline float Situ(float gate, float up, float beta,
                             float linear_beta) {
  return beta * tanhf(gate / beta) / (1.f + expf(-gate)) *
         (linear_beta * tanhf(up / linear_beta));
}
}  // namespace gufo::hip::moe
