#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip::recurrent {
// Last 'depth' samples of [old history; input] for one channel. Reading the
// older indices first permits updating the source in place for short passes.
__device__ __forceinline__ void StoreHistory(
    const float* input, std::size_t stride, const float* history, float* output,
    std::size_t pitch, unsigned depth, std::size_t tokens) {
  for (unsigned j = 0; j < depth; ++j) {
    const auto source = tokens + j;
    output[j * pitch] = source < depth ? history[source * pitch]
                                       : input[(source - depth) * stride];
  }
}
}  // namespace gufo::hip::recurrent
