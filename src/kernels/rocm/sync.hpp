#pragma once

#include <hip/hip_runtime.h>

namespace gufo::hip {
// Workgroups that exchange only LDS data can leave global traffic in flight.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

/// Lane i receives lane (i ^ offset)'s value, as __shfl_xor(v, offset) does
/// across a wave32. On gfx1151 it is a DPP row_xmask (offsets below 16) or
/// v_permlanex16 (16): a register move instead of an LDS crossbar round trip
/// (ds_bpermute). Only the transport differs, so reductions stay bitwise;
/// every lane must be active, as the shuffle's callers already require.
__device__ __forceinline__ int XorLane(int v, int offset) {
#if defined(__gfx1151__)
  switch (offset) {
    case 1:
      return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
    case 2:
      return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
    case 4:
      return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
    case 8:
      return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
    case 16:
      return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                          false);
  }
#endif
  return __shfl_xor(v, offset);
}

template<class T>
__device__ __forceinline__ T XorLane(T v, int offset) {
  return __builtin_bit_cast(T, XorLane(__builtin_bit_cast(int, v), offset));
}

template<int Width = 32>
__device__ __forceinline__ float WaveSum(float sum) {
#pragma clang fp reassociate(off) contract(off)
#pragma unroll
  for (int step = Width / 2; step; step >>= 1)
    sum += XorLane(sum, step);
  // A peeled zero-seeded FMA can become a multiply under device fast math.
  const auto bits = __float_as_uint(sum);
  return __uint_as_float((bits << 1) ? bits : 0U);
}

}  // namespace gufo::hip
