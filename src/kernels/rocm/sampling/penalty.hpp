#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::hip {
template<class Real>
__device__ inline Real AdjustPenalty(Real x, bool repeated, std::uint32_t count,
                                     Real repeat, Real frequency,
                                     Real presence) {
  if (repeated && repeat != 1)
    x = x <= 0 ? x * repeat : x / repeat;
  x -= frequency * Real(count);
  return count ? x - presence : x;
}
}  // namespace gufo::hip
