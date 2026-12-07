#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::hip::elementwise {
template<bool Check>
__global__ void PackBf16(const uint32_t* x, uint16_t* out, unsigned* bad,
                         size_t n, unsigned width = 0) {
  const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if constexpr (Check) {
    if (x[i] & 0xffffU)
      atomicOr(bad, 1u);
  } else {
    const size_t row = width ? i / width : 0;
    const unsigned channel = width ? i % width : 0;
    const auto dst =
        width ? ((channel / 4) * (n / width) + row) * 4 + channel % 4 : i;
    out[dst] = uint16_t(x[i] >> 16);
  }
}
}  // namespace gufo::hip::elementwise
