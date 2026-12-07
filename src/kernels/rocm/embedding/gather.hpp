#pragma once

#include <hip/hip_runtime.h>

#include <type_traits>

namespace gufo::hip::embedding {
// Copy packed or dense rows through an index vector. Without indices, gather
// broadcasts source row zero. Scatter accepts a permutation of destination
// rows.
template<class T, class Id = int, bool Scatter = false>
__global__ void CopyIndexedRows(const T* source,
                                const std::type_identity_t<Id>* ids, T* output,
                                size_t width, size_t count = size_t(-1)) {
  const auto row = blockIdx.x;
  const size_t id = ids ? size_t(ids[row]) : 0;
  for (size_t c = threadIdx.x; c < width; c += blockDim.x) {
    const size_t plain = size_t(row) * width + c;
    const size_t indexed = id * width + c;
    if constexpr (Scatter) {
      if (id < count)
        output[indexed] = source[plain];
    } else {
      output[plain] = id < count ? source[indexed] : T{};
    }
  }
}
}  // namespace gufo::hip::embedding
