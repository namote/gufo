#pragma once

#include "src/core/hip/detail/hadamard.hpp"

namespace gufo::hip::elementwise {

template<class Load, class Store>
__global__ __launch_bounds__(256) void RotateSegmentsKernel(
    std::size_t segments, std::size_t row_segments, const std::uint32_t* signs,
    Load load, Store store) {
  const auto segment = std::size_t(blockIdx.x) * 8 + threadIdx.x / 32;
  if (segment >= segments)
    return;
  const unsigned lane = threadIdx.x % 32;
  const auto first = segment * hadamard::kSegment + 4 * lane;
  float v[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    v[j] = load(first + j);
  hadamard::RotateSegmentLanes<4>(
      v, signs + (segment % row_segments) * hadamard::kSignWordsPerSegment,
      lane);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    store(first + j, v[j]);
}

template<class Load, class Store>
void RotateSegments(std::size_t width, std::size_t rows,
                    const std::uint32_t* signs, Load load, Store store,
                    hipStream_t stream) {
  const auto row_segments = width / hadamard::kSegment;
  const auto segments = rows * row_segments;
  if (segments)
    RotateSegmentsKernel<<<(segments + 7) / 8, 256, 0, stream>>>(
        segments, row_segments, signs, load, store);
}
}  // namespace gufo::hip::elementwise
