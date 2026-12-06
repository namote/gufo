#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace gufo::hip::elementwise {
template<class T>
__global__ void SelectRowRange(const T* base, const T* alternate,
                               const std::int32_t* row, T* output,
                               std::uint32_t width) {
  const std::size_t t = blockIdx.x;
  const unsigned column = blockIdx.y * blockDim.x + threadIdx.x;
  if (column < width)
    output[t * width + column] =
        *row < 0 ? alternate[t * width + column]
                 : base[(std::size_t(*row) + t) * width + column];
}

}  // namespace gufo::hip::elementwise
