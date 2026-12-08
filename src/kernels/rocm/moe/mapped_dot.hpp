#pragma once
#include <hip/hip_runtime.h>

#include <cstdint>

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
__device__ inline int ExpertId(const Rows& map, unsigned i) {
  const std::size_t padding = map.ids_stride - map.used;
  return map.ids[padding ? i + (i / map.used) * padding : i];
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
  } else if (map.ids)
    expert = ExpertId(map, i);
  return {Source(map, i), Destination(map, i), expert};
}

__device__ inline float FiniteOrZero(float value) {
  return (__float_as_uint(value) & 0x7f800000U) == 0x7f800000U ? 0.F : value;
}

template<class Weight, class InputRows, unsigned Stripe = 1>
struct MappedProjection {
  static constexpr bool kIndexed = true;
  static constexpr unsigned kRowsPerWave = Stripe;
  const void *w, *other;
  InputRows input;
  float *y, *second;
  unsigned m;
  Rows map;
  Weight format{};
  unsigned Channels(unsigned k) const {
    return other && map.ids && !map.offsets && k / 4 >= m ? 2 : 8;
  }
  template<unsigned Tokens>
  static constexpr bool kPair =
      requires(InputRows input, Weight type, const void* w,
               unsigned (&tokens)[Tokens], float (&sums)[2][Tokens]) {
        input.template Dots<2>(type, w, w, 0, 0, tokens, 0, 0, sums);
      };
  template<unsigned Tokens>
    requires(kPair<Tokens>)
  bool Shares() const {
    return other && map.ids && !map.offsets && !map.source &&
           !map.destination && map.pairs > map.used &&
           map.source_rows > (map.pairs - 1) / map.input_divisor;
  }
  template<unsigned Tokens>
  __device__ void ProjectIndexed(unsigned base, unsigned job,
                                 unsigned k) const {
    static_assert(Stripe == 1 || Tokens == 1);
    constexpr unsigned Width = Stripe == 1 ? Tokens : Stripe;
    const Pair pair = Locate(map, job);
    const unsigned r = (base + threadIdx.x / 32) * Stripe;
    if (r >= m || pair.output >= map.pairs || pair.input >= map.source_rows)
      return;
    const bool valid = unsigned(pair.expert) < map.experts;
    if (!valid && (map.offsets || !map.zero_invalid))
      return;
    unsigned source[Tokens]{pair.input}, destination[Tokens]{pair.output};
    unsigned count = 1;
    float sums[2][Width]{};
    if (valid) {
      if constexpr (Tokens > 1) {
        constexpr unsigned tile = 2 * 32;
        const unsigned start = job / tile * tile;
        const unsigned lane = start + threadIdx.x % 32, high = lane + 32;
        const unsigned a =
            __ballot(lane < map.pairs && ExpertId(map, lane) == pair.expert);
        const unsigned b =
            __ballot(high < map.pairs && ExpertId(map, high) == pair.expert);
        auto matches = (std::uint64_t{b} << 32) | a;
        const auto earlier = matches & ((std::uint64_t{1} << (job % tile)) - 1);
        if (__popcll(earlier) % Tokens)
          return;
        matches &= ~earlier;
        count = min(Tokens, unsigned(__popcll(matches)));
#pragma unroll
        for (unsigned t = 1; t < Tokens; ++t) {
          matches &= matches - 1;
          if (t < count) {
            destination[t] = start + __builtin_ctzll(matches);
            source[t] = destination[t] / map.input_divisor;
          }
        }
      }
      const auto row = std::size_t(pair.expert) * m + r;
      if constexpr (Stripe > 1) {
        input.StripeDot(format, w, row, k, pair.input, map.ldx,
                        min(Stripe, m - r), sums[0]);
      } else if constexpr (kPair<Tokens>) {
        if (other)
          input.template Dots<2>(format, w, other, row, k, source, count,
                                 map.ldx, sums);
        else
          sums[0][0] = input.Dot(format, w, row, k, pair.input, map.ldx);
      } else {
        sums[0][0] = input.Dot(format, w, row, k, pair.input, map.ldx);
        if (other)
          sums[1][0] = input.Dot(format, other, row, k, pair.input, map.ldx);
      }
    }
    if (threadIdx.x % 32 == 0) {
      const float scale = map.scale && valid ? map.scale[pair.expert] : 1.F;
#pragma unroll
      for (unsigned t = 0; t < Width; ++t) {
        if (Stripe == 1 ? t >= count : t >= m - r)
          continue;
        float first = scale * sums[0][t], next = scale * sums[1][t];
        if (map.zero_invalid) {
          first = FiniteOrZero(first);
          next = FiniteOrZero(next);
        }
        const auto off = Stripe == 1
                             ? std::size_t(destination[t]) * map.ldy + r
                             : std::size_t(pair.output) * map.ldy + r + t;
        y[off] = other && !second
                     ? activation::GatedValue<true>(first, first) * next
                     : first;
        if (second)
          second[off] = next;
      }
    }
  }
};
}  // namespace gufo::hip::moe
