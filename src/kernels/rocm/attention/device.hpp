#pragma once

#include <hip/hip_bfloat16.h>

#include <stdexcept>

#include "src/kernels/rocm/attention/per_query.hpp"
#include "src/kernels/rocm/attention/selected.hpp"
#include "src/kernels/rocm/gemm/row_dot.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

namespace gufo::hip::attention {

constexpr unsigned kThreads = 256;
__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

/// Block-wide sum over kThreads threads; every thread receives the total.
__device__ inline float BlockSum(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += XorLane(v, offset);
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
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

__device__ inline float BlockMax(float v, float* shared) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, XorLane(v, offset));
  }
  const int lane = threadIdx.x % warpSize;
  const int warp = threadIdx.x / warpSize;
  __syncthreads();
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

// YarnRope travels to the kernels by value as a plain 20-byte argument.
// Every rope kernel is instantiated with and without YaRN (`kYarn`) and the
// launcher picks one on the host: a runtime branch in the default kernel let
// fast-math contract its rotation differently, so the default instantiation
// keeps the original code and only the YaRN one carries the extra work.
static_assert(std::is_trivially_copyable_v<YarnRope> && sizeof(YarnRope) == 20);

// YaRN frequency. The product is kept opaque so every rope site rounds the
// angle identically: fast-math may otherwise reassociate position * freq *
// multiplier differently per kernel and break cross-site byte identity.
__device__ __forceinline__ float YarnFrequency(float freq, std::uint32_t pair,
                                               const YarnRope& yarn) {
  float scaled = freq * YarnPairMultiplier(yarn, pair);
  asm volatile("" : "+v"(scaled));
  return scaled;
}

// YaRN attention factor on cos and sin, opaque for the same reason: the
// sites rotate with different expressions (explicit FMA or fast-math
// contraction), which must all see the same rounded scaled values.
__device__ __forceinline__ void YarnScale(float& sine, float& cosine,
                                          const YarnRope& yarn) {
  sine *= yarn.mscale;
  cosine *= yarn.mscale;
  asm volatile("" : "+v"(sine), "+v"(cosine));
}

template<class Launch>
inline void DispatchKvarnBits(int bits, Launch launch) {
  switch (bits) {
    case 4:
      return launch.template operator()<4>();
    case 6:
      return launch.template operator()<6>();
    case 8:
      return launch.template operator()<8>();
    default:
      throw std::invalid_argument("KVarN bits must be 4, 6 or 8");
  }
}

inline unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

template<WeightType Type>
using DenseWeight = std::conditional_t<
    Type == WeightType::kF32, float,
    std::conditional_t<Type == WeightType::kF16, __half, hip_bfloat16>>;

// The fused consumers reserve one wave per output row.
template<WeightType Type, unsigned Tokens>
__device__ void ProjectRow(const void* weights, const float* x, float* out,
                           unsigned m, unsigned k, unsigned row,
                           unsigned lane) {
  const auto* w =
      static_cast<const DenseWeight<Type>*>(weights) + std::size_t{row} * k;
  float sums[Tokens];
  ::gufo::hip::gemm::RowDots(w, x, k, k, Tokens, sums);
  if (!lane)
    for (unsigned t = 0; t < Tokens; ++t)
      out[std::size_t{t} * m + row] = sums[t];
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
