#pragma once

#include "src/kernels/rocm/attention/device.hpp"

namespace gufo::hip::attention {

// A block owns one possibly strided row of scores. Reuse the input storage
// for exponentials before applying the requested probability precision.
template<class Element, class Round>
__device__ void SoftmaxInPlace(size_t count, float* waves, Element at,
                               Round round) {
  float maximum = -INFINITY;
  for (size_t i = threadIdx.x; i < count; i += blockDim.x)
    maximum = fmaxf(maximum, at(i));
  maximum = BlockMax(maximum, waves);
  float sum = 0.F;
  for (size_t i = threadIdx.x; i < count; i += blockDim.x) {
    auto& value = at(i);
    value = expf(value - maximum);
    sum += value;
  }
  sum = BlockSum(sum, waves);
  for (size_t i = threadIdx.x; i < count; i += blockDim.x)
    at(i) = round(at(i) / sum);
}
}  // namespace gufo::hip::attention
