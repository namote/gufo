#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/moe/rows.hpp"
namespace gufo::hip::moe {
struct Pair {
  unsigned input, output;
  int expert;
};

__device__ inline bool ValidBounds(const Rows& map) {
  return map.offsets[0] == 0 &&
         unsigned(map.offsets[map.experts]) <= map.entries;
}
__device__ inline unsigned Destination(const Rows& map, unsigned i) {
  return map.destination ? unsigned(map.destination[i]) : i;
}
__device__ inline unsigned Source(const Rows& map, unsigned i) {
  return map.source ? unsigned(map.source[i])
                    : Destination(map, i) / map.input_divisor;
}

__device__ inline Pair Locate(const Rows& map, unsigned i) {
  int expert = 0;
  if (map.offsets) {
    if (!ValidBounds(map) || i >= unsigned(map.offsets[map.experts]))
      return {0, i, -1};
    unsigned lo = 0, hi = map.experts;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (unsigned(map.offsets[mid + 1]) <= i)
        lo = mid + 1;
      else
        hi = mid;
    }
    expert = int(lo);
  } else if (map.ids) {
    const std::size_t padding = map.ids_stride - map.used;
    expert = map.ids[padding ? i + (i / map.used) * padding : i];
  }
  return {Source(map, i), Destination(map, i), expert};
}

__device__ inline float FiniteOrZero(float value) {
  return (__float_as_uint(value) & 0x7f800000U) == 0x7f800000U ? 0.F : value;
}

template<class Weight, class InputRows>
struct MappedProjection {
  static constexpr bool kIndexed = true;
  const void *w, *other;
  InputRows input;
  float *y, *second;
  unsigned m;
  Rows map;
  Weight format{};
  unsigned Channels(unsigned k) const {
    return other && map.ids && !map.offsets && k / 4 >= m ? 2 : 8;
  }
  __device__ void ProjectIndexed(unsigned base, unsigned job,
                                 unsigned k) const {
    __shared__ Pair pair;
    if (threadIdx.x == 0)
      pair = Locate(map, job);
    __syncthreads();
    const unsigned r = base + threadIdx.x / 32;
    if (r >= m || pair.output >= map.pairs || pair.input >= map.source_rows)
      return;
    const bool valid = unsigned(pair.expert) < map.experts;
    if (!valid && (map.offsets || !map.zero_invalid))
      return;
    float first = 0, next = 0;
    if (valid) {
      const auto row = std::size_t(pair.expert) * m + r;
      if constexpr (requires {
                      input.DotPair(format, w, other, row, k, pair.input,
                                    map.ldx, first, next);
                    }) {
        if (other)
          input.DotPair(format, w, other, row, k, pair.input, map.ldx, first,
                        next);
        else
          first = input.Dot(format, w, row, k, pair.input, map.ldx);
      } else {
        first = input.Dot(format, w, row, k, pair.input, map.ldx);
        if (other)
          next = input.Dot(format, other, row, k, pair.input, map.ldx);
      }
      if (map.scale) {
        first *= map.scale[pair.expert];
        next *= map.scale[pair.expert];
      }
    }
    if (threadIdx.x % 32 == 0) {
      if (map.zero_invalid) {
        first = FiniteOrZero(first);
        next = FiniteOrZero(next);
      }
      const auto off = std::size_t(pair.output) * map.ldy + r;
      y[off] = other && !second
                   ? activation::GatedValue<true>(first, first) * next
                   : first;
      if (second)
        second[off] = next;
    }
  }
};
}  // namespace gufo::hip::moe
