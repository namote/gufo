#pragma once
#include <hip/hip_runtime.h>
namespace gufo::hip::activation {
__device__ inline float SnakeBeta(float x, float alpha, float beta,
                                  float epsilon) {
  const float s = sinf(alpha * x);
  return x + s * s / (beta + epsilon);
}
}  // namespace gufo::hip::activation
