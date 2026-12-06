#pragma once

#include <hip/hip_runtime.h>

namespace gufo::hip::elementwise {

// Ranges are passed by value so this launch needs no device allocation.
template<class Ranges>
__global__ __launch_bounds__(256) void Prefetch(Ranges ranges, unsigned* sink) {
  unsigned acc = 0;
  for (int r = 0; r < ranges.n; ++r) {
    const auto* data = static_cast<const uint4*>(ranges.p[r]);
    const auto count = ranges.bytes[r] / sizeof(uint4);
    constexpr unsigned items = 4;
    for (std::size_t base = std::size_t(blockIdx.x) * blockDim.x * items;
         base < count; base += std::size_t(gridDim.x) * blockDim.x * items) {
#pragma unroll
      for (unsigned j = 0; j < items; ++j) {
        const auto i = base + j * blockDim.x + threadIdx.x;
        if (i < count) {
          const auto v = data[i];
          acc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
      }
    }
  }
  // The cache fill is the effect even when the caller supplies no sink.
  asm volatile("" : : "v"(acc));
  if (acc == 0x9e3779b9U && sink)
    *sink = acc;
}
}  // namespace gufo::hip::elementwise
