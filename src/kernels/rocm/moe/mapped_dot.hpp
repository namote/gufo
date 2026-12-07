#pragma once
#include <hip/hip_runtime.h>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/moe/rows.hpp"
namespace gufo::hip::moe {
struct Pair {
  unsigned input, output;
  int expert;
};

__device__ inline unsigned InputCount(const Rows& map) {
  return map.source_rows ? map.source_rows
                         : 1 + (map.pairs - 1) / map.input_divisor;
}
__device__ inline bool ValidBounds(const Rows& map) {
  return map.offsets[0] == 0 &&
         unsigned(map.offsets[map.experts]) <= map.entries;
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
    expert = map.ids[std::size_t(i / map.used) * map.ids_stride + i % map.used];
  }
  const unsigned dst = map.destination ? unsigned(map.destination[i]) : i;
  return {map.source ? unsigned(map.source[i]) : dst / map.input_divisor, dst,
          expert};
}

__device__ inline float FiniteOrZero(float value) {
  return (__float_as_uint(value) & 0x7f800000U) == 0x7f800000U ? 0.F : value;
}

template<class Weight, class InputRows, bool Active = false>
__global__ __launch_bounds__(256) void MappedRows(
    const void* w, const void* other, InputRows input, float* y, float* second,
    unsigned m, unsigned k, Rows map, Weight format = {},
    ActiveGroups groups = {}) {
  const auto r = blockIdx.y * 8 + threadIdx.x / 32;
  if (r >= m)
    return;
  if constexpr (Active) {
    // Four routed tokens share a decoded weight strip, as in the
    // four-token dense GEMV. A larger group uses consecutive strips of rows.
    const unsigned g = blockIdx.x, count = *groups.count;
    if (count > min(map.experts, map.pairs) || g >= count)
      return;
    const unsigned expert = groups.expert[g], first = groups.first[g],
                   rows = groups.size[g];
    if (expert >= map.experts || first > map.pairs || rows > map.pairs - first)
      return;
    const float scale = map.scale ? map.scale[expert] : 1.f;
    for (unsigned base = 0; base < rows; base += 4) {
      const unsigned n = min(4u, rows - base);
      unsigned dst[4]{}, src[4]{};
#pragma unroll
      for (unsigned j = 0; j < 4; ++j)
        if (j < n) {
          dst[j] = groups.sorted[first + base + j];
          const auto token = dst[j] / map.input_divisor;
          if (dst[j] >= map.pairs || token >= InputCount(map))
            dst[j] = map.pairs;
          else
            src[j] = token;
        }
      float sums[4]{};
      input.DotRows(format, w, std::size_t(expert) * m + r, k, src, n, map.ldx,
                    sums);
      if (threadIdx.x % 32 == 0)
#pragma unroll
        for (unsigned j = 0; j < 4; ++j)
          if (j < n && dst[j] < map.pairs)
            y[std::size_t(dst[j]) * map.ldy + r] = sums[j] * scale;
    }
  } else {
    const auto pair = Locate(map, blockIdx.x);
    if (pair.output >= map.pairs || pair.input >= InputCount(map))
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
}
}  // namespace gufo::hip::moe
