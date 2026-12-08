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

// A causal tail uses the visible keys in order. Full tiles keep the WMMA
// result. Load each partial row's probabilities before applying its mask.
template<unsigned Stride>
__device__ __forceinline__ void CausalWmmaTail(
    Accumulator& next, Accumulator prior, Fragment values,
    const __half (*probability)[Stride], unsigned first_key,
    unsigned first_query, int half) {
  constexpr int keys = sizeof(Fragment) / sizeof(_Float16);
  if (first_key + keys - 1 <= first_query)
    return;
  const int relative_key =
      static_cast<int>(first_key) - static_cast<int>(first_query);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int row = 2 * i + half;
    const int visible = row - relative_key + 1;
    if (visible >= keys)
      continue;
    auto p = LoadFragment(probability[row]);
    asm("" : "+v"(p));
    float tail = prior[i];
#pragma unroll
    for (int key = 0; key < keys; ++key)
      if (key < visible)
        tail = fmaf(float(p[key]), float(values[key]), tail);
    next[i] = tail;
  }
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
