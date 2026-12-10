#pragma once

#include <hip/hip_bfloat16.h>

#include "src/kernels/rocm/activation/swiglu.hpp"
#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/attention/selected.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/kv/cell.hpp"
#include "src/kernels/rocm/sync.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::attention {

constexpr unsigned kThreads = 256;
using activation::SigmoidF;

/// Block-wide sum over kThreads threads; every thread receives the total.
template<bool Reused = true>
__device__ inline float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  if constexpr (Reused)
    __syncthreads();
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = 0.0f;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total += shared[w];
  }
  return total;
}

// The caller provides fresh scratch or synchronizes its previous readers.
__device__ inline float BlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  if (lane == 0) {
    shared[warp] = v;
  }
  __syncthreads();
  float total = -INFINITY;
  for (int w = 0; w < static_cast<int>(blockDim.x / warpSize); ++w) {
    total = fmaxf(total, shared[w]);
  }
  return total;
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

template<WeightType Type>
using DenseWeight = std::conditional_t<
    Type == WeightType::kF32, float,
    std::conditional_t<Type == WeightType::kF16, __half, hip_bfloat16>>;

// The fused consumers reserve one wave per output row.
template<WeightType Type, unsigned Tokens, unsigned Strips = 1,
         unsigned Width = 8, bool Staged = false>
__device__ void ProjectRow(const void* weights, const float* x, float* out,
                           unsigned m, unsigned k, unsigned row,
                           unsigned lane) {
  const auto* w =
      static_cast<const DenseWeight<Type>*>(weights) + std::size_t{row} * k;
  float sums[Tokens];
  ::gufo::hip::gemm::RowDots<Tokens, Strips, Width, Width == 4, false, Staged>(
      w, x, k, k, Tokens, sums);
  if (!lane)
    for (unsigned t = 0; t < Tokens; ++t)
      out[std::size_t{t} * m + row] = sums[t];
}

/// One weight row's dot with one input row on the calling wave, every lane
/// receiving the sum: ProjectRow's one-token instance (same strips, order).
template<WeightType Type, unsigned Strips = 4, unsigned Width = 4>
__device__ float ProjectDot(const void* weights, const float* x, unsigned k,
                            unsigned row) {
  const auto* w =
      static_cast<const DenseWeight<Type>*>(weights) + std::size_t{row} * k;
  float sum[1];
  ::gufo::hip::gemm::RowDots<1, Strips, Width, Width == 4, false, false>(
      w, x, k, k, 1, sum);
  return sum[0];
}

/// Block-range fusion (one launch running consecutive phases as block
/// ranges): a producer block publishes its writes, then counts itself done.
__device__ __forceinline__ void FusedDone(unsigned* counter) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_fetch_add(counter, 1u, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_AGENT);
  }
}

/// Waits for `count` done producer blocks, then reads their writes from L2.
/// Producers occupy lower block indices and never wait, so they always run.
__device__ __forceinline__ void FusedWait(unsigned* counter, unsigned count) {
  if (threadIdx.x == 0) {
    while (__hip_atomic_load(counter, __ATOMIC_ACQUIRE,
                             __HIP_MEMORY_SCOPE_AGENT) < count) {
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
}

/// Zeroes a counter no other block of this launch uses any more.
__device__ __forceinline__ void FusedClear(unsigned* counter) {
  __hip_atomic_store(counter, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

}  // namespace gufo::hip::attention
