#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::moe {

using HalfFragment = _Float16 __attribute__((ext_vector_type(16)));
using FloatFragment = float __attribute__((ext_vector_type(8)));

struct HalfItem {
  int expert, first;
  unsigned rows;
};

// All waves share the gathered activation panel. A paired wave places
// gate and up in the lower and upper eight matrix columns, respectively,
// so both projections consume the same activation fragment.
template<unsigned Rows, class Items, class Output, class Weights>
__global__ __launch_bounds__(256) void RoutedF16Product(Items items, Output out,
                                                        unsigned channels,
                                                        unsigned k,
                                                        Weights load) {
  constexpr unsigned products = Output::kProducts;
  constexpr unsigned wave_cols = 16 / products, block_cols = 8 * wave_cols;
  constexpr unsigned panels = Rows / 16;
  constexpr unsigned blocks = Weights::kBlocks;
  static_assert(Rows % 16 == 0 && products >= 1 && products <= 2);
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned col =
      blockIdx.x * block_cols + wave * wave_cols + lane % wave_cols;
  const unsigned product = (lane % 16) / wave_cols;
  const unsigned first_half = lane / 16;
  constexpr unsigned strips = 4, threads = 256;
  constexpr unsigned loads = (Rows * strips + threads - 1) / threads;
  // Give each wave two rows per panel and retain all four strips per row.
  const unsigned writer_row = lane / 8 * 16 + wave * 2 + lane % 8 / strips;
  __shared__ uint4 activation[2][strips][Rows + 2];
  unsigned slot = 0;  // Each K barrier retires the other slot.

  for (unsigned index = blockIdx.y, end = items.Size(); index < end;
       index += gridDim.y) {
    const auto item = items(index);
    const auto* weights = static_cast<const std::uint8_t*>(items.weights) +
                          item.expert * items.expert_stride;
    const auto* weight_row =
        load.Row(weights, min(col, channels - 1), k, product);
    // The weight row's scale (1 unless the format keeps row-relative
    // scales) multiplies the F32 sums before the gate or activation.
    const float row_scale = load.RowScale(weight_row);
    for (unsigned row0 = 0; row0 < item.rows; row0 += Rows) {
      const unsigned count = min(Rows, item.rows - row0);
      const unsigned live_panels = (count + 15) / 16;
      const unsigned first = item.first + row0;
      using GlobalHalf = const _Float16 __attribute__((address_space(1)));
      GlobalHalf* source[loads]{};
      uint4 next_a[loads];
#pragma unroll
      for (unsigned i = 0; i < loads; ++i) {
        const unsigned row = writer_row + i * (threads / strips);
        const int index = row < count ? items.input_index[first + row] : -1;
        if (index >= 0)
          source[i] = (GlobalHalf*)(items.input + std::size_t(index) * k +
                                    lane % strips * 8);
      }
      const auto fetch_activation = [](GlobalHalf* src, unsigned block) {
        uint4 value{};
        if (src)
          __builtin_memcpy(&value, (const void*)(src + block * 32),
                           sizeof(value));
        return value;
      };
#pragma unroll
      for (unsigned i = 0; i < loads; ++i)
        next_a[i] = fetch_activation(source[i], 0);
      auto next_w = load.Fetch(weight_row, 0, first_half);
      FloatFragment sums[panels]{};
      const unsigned groups = k / (32 * blocks);
      for (unsigned group = 0; group < groups; ++group) {
#pragma unroll
        for (unsigned step = 0; step < blocks; ++step, slot ^= 1) {
#pragma unroll
          for (unsigned i = 0; i < loads; ++i) {
            const unsigned row = writer_row + i * (threads / strips);
            if (row < live_panels * 16)
              activation[slot][lane % strips][row] = next_a[i];
          }
          // WMMA duplicates the K16 fragment from (lane & 15) | (h << 4).
          using Bits = unsigned __attribute__((ext_vector_type(8)));
          const auto bits =
              __builtin_bit_cast(Bits, load.Decode(next_w, step, first_half));
          SyncLds();
          if (step == blocks - 1 && group + 1 < groups)
            next_w = load.Fetch(weight_row, group + 1, first_half);
          if (step < blocks - 1 || group + 1 < groups)
#pragma unroll
            for (unsigned i = 0; i < loads; ++i)
              next_a[i] =
                  fetch_activation(source[i], group * blocks + step + 1);
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (unsigned h = 0; h < 2; ++h) {
            Bits words;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
              words[i] = h ? __builtin_amdgcn_ds_swizzle(bits[i], 0x20f)
                           : __builtin_amdgcn_ds_swizzle(bits[i], 0x00f);
            const auto w = __builtin_bit_cast(HalfFragment, words);
            unsigned bound = live_panels;
            asm volatile("" : "+s"(bound));  // Avoid hoisted lane masks.
#pragma unroll
            for (unsigned t = 0; t < panels && (!t || t < bound); ++t) {
              const unsigned input = t * 16 + lane % 16;
              const uint4 x[2]{activation[slot][2 * h][input],
                               activation[slot][2 * h + 1][input]};
              sums[t] = gemm::Accumulate<false>(
                  __builtin_bit_cast(HalfFragment, x), w, sums[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      }
      const auto store = [&]<class Value, class Staged>() {
        constexpr unsigned width = sizeof(uint4) / sizeof(Value);
        constexpr unsigned chunks = block_cols / width;
        constexpr unsigned slab_rows =
            2 * strips * Rows * sizeof(uint4) / (block_cols * sizeof(Staged));
        static_assert(slab_rows % 2 == 0 && Rows % slab_rows == 0);
        auto* stage = reinterpret_cast<unsigned char*>(&activation);
        // The epilogue writers in each half-wave use distinct banks.
        const unsigned stage_col = col % block_cols ^ (first_half * wave_cols);
        const unsigned chunk_col = (tid % chunks) * width;
        const unsigned dst_col = blockIdx.x * block_cols + chunk_col;
#pragma unroll
        for (unsigned base = 0; base < Rows && base < count;
             base += slab_rows) {
          __syncthreads();
#pragma unroll
          for (unsigned r = 0; r < slab_rows; r += 2) {
            const unsigned tile_row = base + r;
            float value = sums[tile_row / 16][tile_row % 16 / 2] * row_scale;
            if constexpr (products == 2)
              value = activation::GatedValue<true>(value, value) *
                      XorLane(value, wave_cols);
            unsigned word = __builtin_bit_cast(unsigned, value);
            if constexpr (sizeof(Staged) == 2) {
              const auto pair = __floats2half2_rn(value, XorLane(value, 1));
              word = __builtin_bit_cast(unsigned, pair);
            }
            if (product == 0 && (sizeof(Staged) == 4 || col % 2 == 0)) {
              const unsigned i =
                  ((r + first_half) * block_cols + stage_col) * sizeof(Staged);
              auto* dst = __builtin_assume_aligned(stage + i, sizeof(word));
              __builtin_memcpy(dst, &word, sizeof(word));
            }
          }
          __syncthreads();
          if (dst_col < channels) {
            const unsigned valid = min(width, channels - dst_col);
            const unsigned rows = min(slab_rows, count - base);
            for (unsigned r = tid / chunks; r < rows; r += 256 / chunks) {
              const int dest = __shfl(
                  chunk_col == 0 ? out.dest[first + base + r] : -1, 0, chunks);
              if (dest >= 0) {
                const unsigned staged_col = chunk_col ^ (r % 2 * wave_cols);
                out.template StoreChunk<Value, Staged>(
                    dest, dst_col,
                    stage + (r * block_cols + staged_col) * sizeof(Staged),
                    valid);
              }
            }
          }
        }
      };
      if constexpr (products == 2)
        store.template operator()<_Float16, _Float16>();
      else if (out.out)
        store.template operator()<float, float>();
      else if (out.Activates())
        store.template operator()<_Float16, float>();
      else
        store.template operator()<_Float16, _Float16>();
      if (item.rows - row0 > Rows || end - index > gridDim.y)
        __syncthreads();
    }
  }
}
}  // namespace gufo::hip::moe
