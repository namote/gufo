#pragma once

#include <hip/hip_runtime.h>

#include <type_traits>

namespace gufo::hip::embedding {
// Packed formats and dense rows share this byte-preserving gather. With no
// index vector each row broadcasts the same source (the masked input row).
template<class T, class Id = int>
__global__ void GatherRows(const T* source, const std::type_identity_t<Id>* ids,
                           T* output, size_t width, size_t count = size_t(-1)) {
  const auto row = blockIdx.x;
  const size_t id = ids ? size_t(ids[row]) : 0;
  for (size_t c = threadIdx.x; c < width; c += blockDim.x)
    output[size_t(row) * width + c] = id < count ? source[id * width + c] : T{};
}
}  // namespace gufo::hip::embedding
