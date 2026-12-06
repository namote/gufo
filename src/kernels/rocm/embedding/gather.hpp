#pragma once

#include <hip/hip_runtime.h>

namespace gufo::hip::embedding {
// Packed formats and dense rows share this byte-preserving gather. With no
// index vector each row broadcasts the same source (the masked input row).
template<class T>
__global__ void GatherRows(const T* source, const int* ids, T* output,
                           size_t width) {
  const auto row = blockIdx.x;
  const auto* input = source + size_t(ids ? ids[row] : 0) * width;
  for (size_t c = threadIdx.x; c < width; c += blockDim.x)
    output[size_t(row) * width + c] = input[c];
}
}  // namespace gufo::hip::embedding
