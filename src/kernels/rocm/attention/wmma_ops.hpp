#pragma once
#include "src/kernels/rocm/gemm/tiled.hpp"

namespace gufo::hip::attention {
using Fragment = gemm::HalfFragment;
using Accumulator = gemm::Fragment;

__device__ __forceinline__ Accumulator Wmma(Fragment a, Fragment b,
                                            Accumulator c) {
  return gemm::Accumulate<false>(a, b, c);
}

// A fragment is 16 contiguous halves = 32 bytes. Reading it element by element
// costs 16 ds_read_u16 plus 16 __half -> _Float16 conversions; the two formats
// are bit-identical, so two 16-byte loads and a bitcast do the same work in two
// instructions. Every fragment base here is 16-byte aligned by construction.
__device__ __forceinline__ Fragment LoadFragment(const __half* p) {
  union {
    Fragment f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

template<unsigned Steps, bool LimitLive = false>
__device__ __forceinline__ Accumulator QkTile(const Fragment* query,
                                              const __half* key,
                                              Accumulator sum = {}) {
#pragma unroll
  for (unsigned k = 0; k < Steps; ++k) {
    sum = Wmma(query[k], LoadFragment(key + 16 * k), sum);
    if constexpr (LimitLive)
      if ((k + 1) % 2 == 0)
        __builtin_amdgcn_sched_barrier(0);
  }
  return sum;
}
}  // namespace gufo::hip::attention
