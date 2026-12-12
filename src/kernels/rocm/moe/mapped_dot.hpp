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
    // Sorted destinations still index the original routing IDs. Confirm
    // the bucket before using the hint. Padded leads need the offset search
    // so the other slots in their group can still produce output.
    if (map.ids && map.destination) {
      const unsigned dst = Destination(map, i);
      if (dst < map.pairs) {
        const int id = ExpertId(map, dst);
        if (unsigned(id) < map.experts && unsigned(map.offsets[id]) <= i &&
            i < unsigned(map.offsets[id + 1]))
          return {Source(map, i), dst, id};
      }
    }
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
  unsigned band = 1;  // row blocks per job and band (RowGemm raster)
  unsigned Channels(unsigned k) const {
    return other && (map.ids || map.offsets) && k / 4 >= m ? 2 : 8;
  }
  template<unsigned Tokens>
  static constexpr bool kPair =
      requires(InputRows input, Weight type, const void* w,
               unsigned (&tokens)[Tokens], float (&sums)[2][Tokens]) {
        input.template Dots<2>(type, w, w, 0, 0, tokens, 0, 0, sums);
      };
  // Rows whose input supplies a multi-token dot reuse each decoded weight
  // strip across those tokens, each token in its one-token order.
  template<unsigned Tokens>
  static constexpr bool kRows =
      Tokens > 1 && Stripe == 1 &&
      requires(InputRows input, Weight type, const void* w,
               unsigned (&tokens)[Tokens], float (&sums)[2][Tokens]) {
        input.template Dots<1>(type, w, w, 0, 0, tokens, 0, 0, sums);
      };
  // Unmapped rows all read the one weight matrix: a job owns Tokens rows.
  template<unsigned Tokens>
    requires kRows<Tokens>
  __host__ __device__ bool Groups() const {
    return !other && Unmapped() && map.pairs > 1;
  }
  __host__ __device__ bool Unmapped() const {
    return !map.ids && !map.offsets && !map.source && !map.destination;
  }
  // Bytes of dynamic LDS a Tokens-row launch stages its shared inputs in:
  // grouped rows (every wave of a block dots the same tokens) whose input
  // stages them (InputRows::StagedBytes and StagedDots); 0 otherwise.
  template<unsigned Tokens>
  __host__ __device__ std::size_t StagedBytes(unsigned k) const {
    if constexpr (kRows<Tokens> && requires(InputRows input, Weight type,
                                            float (&sums)[2][Tokens]) {
                    InputRows::template StagedBytes<Tokens>(k);
                    input.template StagedDots<1>(
                        type, nullptr, 0, 0, [](unsigned t) { return t; }, 0, 0,
                        sums, true);
                  })
      return Groups<Tokens>() ? InputRows::template StagedBytes<Tokens>(k) : 0;
    return 0;
  }
  template<unsigned Tokens>
    requires(Stripe > 1 || kPair<Tokens>)
  bool Shares() const {
    const bool sorted = map.offsets && map.source && map.destination;
    const bool unsorted = map.ids && !map.offsets && !map.source &&
                          !map.destination &&
                          map.source_rows > (map.pairs - 1) / map.input_divisor;
    return bool(other) == (Stripe == 1) && (sorted || unsorted) &&
           map.pairs > map.used;
  }
  template<unsigned Tokens>
  __device__ void ProjectIndexed(unsigned base, unsigned job,
                                 unsigned k) const {
#pragma clang fp reassociate(off) contract(off)
    constexpr unsigned Width = Stripe * Tokens;
    // Grouped launches pass one job per Tokens unmapped rows.
    const bool grouped = Tokens > 1 && !other && Unmapped();
    const unsigned lead = grouped ? job * Tokens : job;
    Pair pair = Locate(map, lead);
    const unsigned r = (base + threadIdx.x / 32) * Stripe;
    // A staged input is written by every wave of the block (one job per
    // block) before any wave dots it; a wave past the last row still stages.
    constexpr bool staged = requires { InputRows::kStaged; };
    // Grouped rows staging their shared inputs: every wave stages.
    const bool stages = grouped && StagedBytes<Tokens>(k) != 0;
    if (!staged && !stages && r >= m)
      return;
    if (pair.output >= map.pairs || pair.input >= map.source_rows) {
      if (Tokens == 1 || !map.offsets)
        return;
      // A sorted group may start with padding. Keep its other slots live.
      pair.input = 0;
      pair.output = map.pairs;
    }
    const bool valid = unsigned(pair.expert) < map.experts;
    if (!valid && (map.offsets || !map.zero_invalid))
      return;
    unsigned source[Tokens], destination[Tokens]{pair.output};
    // Unused slots repeat the first input row: multi-token dots load them.
#pragma unroll
    for (unsigned t = 0; t < Tokens; ++t)
      source[t] = pair.input;
    unsigned count = 1;
    float sums[2][Width]{};
    if (valid) {
      if (Tokens > 1 && grouped) {
        count = min(Tokens, map.pairs - lead);
#pragma unroll
        for (unsigned t = 1; t < Tokens; ++t)
          if (t < count) {
            destination[t] = Destination(map, lead + t);
            source[t] = Source(map, lead + t);
          }
      } else if constexpr (Tokens > 1) {
        if (map.offsets) {
          const unsigned start = unsigned(map.offsets[pair.expert]);
          const unsigned end = unsigned(map.offsets[pair.expert + 1]);
          if (job < start || job >= end || end > map.entries ||
              (job - start) % Tokens)
            return;
          // Padded bucket slots (-1) read the lead input and skip the store;
          // static slot indices keep the arrays in registers.
          count = min(Tokens, end - job);
#pragma unroll
          for (unsigned t = 1; t < Tokens; ++t)
            if (t < count) {
              const unsigned d = Destination(map, job + t);
              const unsigned s = Source(map, job + t);
              const bool ok = d < map.pairs && s < map.source_rows;
              destination[t] = ok ? d : map.pairs;
              source[t] = ok ? s : pair.input;
            }
        } else {
          constexpr unsigned tile = 2 * 32;
          const unsigned start = job / tile * tile;
          const unsigned lane = start + threadIdx.x % 32, high = lane + 32;
          const unsigned a =
              __ballot(lane < map.pairs && ExpertId(map, lane) == pair.expert);
          const unsigned b =
              __ballot(high < map.pairs && ExpertId(map, high) == pair.expert);
          auto matches = (std::uint64_t{b} << 32) | a;
          const auto earlier =
              matches & ((std::uint64_t{1} << (job % tile)) - 1);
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
      }
      const auto row = std::size_t(pair.expert) * m + r;
      if constexpr (Stripe > 1) {
        input.template StripeDots<Stripe>(
            format, w, row, k, source, count, map.ldx,
            r < m ? min(Stripe, m - r) : 0, sums[0]);
      } else if (kRows<Tokens> && !other) {
        // Grouped slot t reads input row Source(map, lead + t).
        const auto slot = [&](unsigned t) { return Source(map, lead + t); };
        // StagedBytes is nonzero only where StagedDots exists.
        if constexpr (requires {
                        input.template StagedDots<1>(format, w, row, k, slot,
                                                     count, map.ldx, sums,
                                                     true);
                      }) {
          if (stages)
            input.template StagedDots<1>(format, w, row, k, slot, count,
                                         map.ldx, sums, r < m);
          else
            input.template Dots<1>(format, w, nullptr, row, k, source, count,
                                   map.ldx, sums);
        } else if constexpr (kRows<Tokens>) {
          input.template Dots<1>(format, w, nullptr, row, k, source, count,
                                 map.ldx, sums);
        }
      } else if (!other || !kPair<Tokens>) {
        sums[0][0] = input.Dot(format, w, row, k, pair.input, map.ldx);
        if (other)
          sums[1][0] = input.Dot(format, other, row, k, pair.input, map.ldx);
      } else if constexpr (kPair<Tokens>) {
        // In a verify wider than this instance, an expert group with one
        // token takes the one-token instance, which loads only that token's
        // input (measured: a gain from 5 tokens, a loss at 2-3; KNOWHOW).
        if (count == 1 && map.pairs > Tokens * map.used) {
          float one[2][1]{};
          input.template Dots<2>(format, w, other, row, k, {pair.input}, 1,
                                 map.ldx, one);
          sums[0][0] = one[0][0];
          sums[1][0] = one[1][0];
        } else {
          input.template Dots<2>(format, w, other, row, k, source, count,
                                 map.ldx, sums);
        }
      }
    }
    if (threadIdx.x % 32 == 0 && r < m) {
      const float scale = map.scale && valid ? map.scale[pair.expert] : 1.F;
#pragma unroll
      for (unsigned i = 0; i < Width; ++i) {
        const unsigned t = i % Tokens, channel = i / Tokens;
        if (t >= count || channel >= m - r || destination[t] >= map.pairs)
          continue;
        float first = scale * sums[0][i], next = scale * sums[1][i];
        if (map.zero_invalid) {
          first = FiniteOrZero(first);
          next = FiniteOrZero(next);
        }
        const auto off = std::size_t(destination[t]) * map.ldy + r + channel;
        y[off] = other && !second ? activation::SiluF(first, next) : first;
        if (second)
          second[off] = next;
      }
    }
  }
};
}  // namespace gufo::hip::moe
