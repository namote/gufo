#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace gufo::hip {

inline constexpr unsigned kRowArgmaxThreads = 256;

struct IndexedScore {
  float score;
  std::uint32_t index;

  __device__ void Include(IndexedScore other) {
    if (other.score > score || (other.score == score && other.index < index))
      *this = other;
  }
};

// Each lane supplies the winner of its strided scan. The whole block sees the
// lowest winning index, so its epilogue can also update a vector in parallel.
template<class Rows>
__global__ void RowArgmaxKernel(Rows rows) {
  __shared__ IndexedScore winners[kRowArgmaxThreads];
  const unsigned lane = threadIdx.x;
  winners[lane] = rows.Scan();
  __syncthreads();
  for (unsigned step = kRowArgmaxThreads / 2; step; step /= 2) {
    if (lane < step)
      winners[lane].Include(winners[lane + step]);
    __syncthreads();
  }
  rows.Store(winners[0]);
}

}  // namespace gufo::hip
