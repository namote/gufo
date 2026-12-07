#pragma once

namespace gufo::hip {
// Workgroups that exchange only LDS data can leave global traffic in flight.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}
}  // namespace gufo::hip
