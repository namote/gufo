#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>

namespace gufo::hip {
// Immediate XOR masks avoid the lane-address calculation of __shfl_xor.
// Keep the descending butterfly order identical to scalar decoding.
template<int Offset = 16>
__device__ __forceinline__ float ReduceKQuantWave(float value) {
  const int other = __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, value),
                                                (Offset << 10) | 31);
  const float sum = value + __builtin_bit_cast(float, other);
  if constexpr (Offset > 1) {
    return ReduceKQuantWave<Offset / 2>(sum);
  } else {
    return sum;
  }
}

// Assign different token columns to the lanes as their K partials merge.
// Each output keeps the descending butterfly tree of scalar decoding, while
// successive stages need half as many shuffles and additions per lane.
template<std::size_t Columns, int Offset>
__device__ __forceinline__ float ReduceKQuantColumns(
    const float (&values)[Columns]) {
  static_assert(Columns > 0 && (Columns & (Columns - 1)) == 0);
  static_assert(Offset >= 0);
  static_assert(Columns == 1 ||
                Columns <= 2 * static_cast<std::size_t>(Offset));
  if constexpr (Columns > 1) {
    constexpr std::size_t kHalf = Columns / 2;
    const bool high = (threadIdx.x & static_cast<unsigned>(Offset)) != 0;
    float next[kHalf];
#pragma unroll
    for (std::size_t j = 0; j < kHalf; ++j) {
      const float own = high ? values[j + kHalf] : values[j];
      const float other = high ? values[j] : values[j + kHalf];
      const int partner = __builtin_amdgcn_ds_swizzle(
          __builtin_bit_cast(int, other), (Offset << 10) | 31);
      next[j] = own + __builtin_bit_cast(float, partner);
    }
    return ReduceKQuantColumns<kHalf, Offset / 2>(next);
  } else if constexpr (Offset > 0) {
    return ReduceKQuantWave<Offset>(values[0]);
  } else {
    return values[0];
  }
}

// These GEMMs exchange data through LDS only. Global inputs are read-only,
// and output stores follow the final tile. Complete LDS traffic and preserve
// compiler memory ordering without invalidating the global read cache.
__device__ __forceinline__ __attribute__((convergent)) void SyncKQuantTile() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

}  // namespace gufo::hip
