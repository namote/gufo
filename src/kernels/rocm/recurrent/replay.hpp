#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::recurrent {
// Projection replay logs are [layer, position modulo capacity, channel].
__host__ __device__ constexpr std::size_t ReplaySlot(unsigned layer,
                                                     std::size_t capacity,
                                                     std::size_t position) {
  return layer * capacity + position % capacity;
}
struct ReplayInputs {
  const float *qkv, *alpha, *beta;
};
}  // namespace gufo::hip::recurrent
