#pragma once
#include <hip/hip_runtime.h>

namespace gufo::hip::logits {
__device__ inline float Softcap(float x, float cap) {
  return cap > 0.F ? cap * tanhf(x / cap) : x;
}
}  // namespace gufo::hip::logits
