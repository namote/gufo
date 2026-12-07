#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/w8a8/tiled_q8.hpp"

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
  __shared__ HalfFragment activation[2][2][Rows];
  // Carry the write slot across row tiles and items, including odd K32
  // counts. Each barrier publishes this slot and retires reads of the other.
  unsigned slot = 0;

  for (unsigned index = blockIdx.y, end = items.Size(); index < end;
       index += gridDim.y) {
    const auto item = items(index);
    const auto* weights = static_cast<const std::uint8_t*>(items.weights) +
                          item.expert * items.expert_stride;
    const auto* weight_row =
        load.Row(weights, min(col, channels - 1), k, product);
    for (unsigned row0 = 0; row0 < item.rows; row0 += Rows) {
      const unsigned count = min(Rows, item.rows - row0);
      const unsigned live_panels = (count + 15) / 16;
      const unsigned first = item.first + row0;
      const _Float16* source = nullptr;
      const unsigned row = tid % Rows;
      if (tid < 2 * Rows && row < count) {
        const int index = items.input_index ? items.input_index[first + row]
                                            : int(first + row);
        if (index >= 0)
          source = items.input + std::size_t(index) * k + (tid / Rows) * 16;
      }
      const auto fetch_activation = [&](unsigned block) {
        HalfFragment value{};
        if (source)
          __builtin_memcpy(&value, source + block * 32, sizeof(value));
        return value;
      };
      auto next_w = load.Fetch(weight_row, 0, first_half);
      auto next_a = fetch_activation(0);
      FloatFragment sums[panels]{};
      const unsigned groups = k / (32 * blocks);
      for (unsigned group = 0; group < groups; ++group) {
#pragma unroll
        for (unsigned step = 0; step < blocks; ++step, slot ^= 1) {
          if (tid < 2 * Rows && row < live_panels * 16)
            activation[slot][tid / Rows][row] = next_a;
          // The two half-waves load different halves of each column, then
          // exchange them so each K16 contribution enters the same F32 chain.
          using Bits = unsigned __attribute__((ext_vector_type(8)));
          const HalfFragment own = load.Decode(next_w, step, first_half);
          const Bits bits = __builtin_bit_cast(Bits, own);
          Bits other;
#pragma unroll
          for (unsigned i = 0; i < 8; ++i)
            other[i] = XorLane(bits[i], 16);
          const HalfFragment peer = __builtin_bit_cast(HalfFragment, other);
          const HalfFragment lo = first_half ? peer : own;
          const HalfFragment hi = first_half ? own : peer;
          __syncthreads();
          if (step == blocks - 1 && group + 1 < groups)
            next_w = load.Fetch(weight_row, group + 1, first_half);
          if (step < blocks - 1 || group + 1 < groups) {
            next_a = fetch_activation(group * blocks + step + 1);
          }
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (unsigned t = 0; t < panels; ++t) {
            if (t < live_panels) {
              const unsigned input = t * 16 + lane % 16;
              sums[t] = gemm::Accumulate<false>(activation[slot][0][input], lo,
                                                sums[t]);
              sums[t] = gemm::Accumulate<false>(activation[slot][1][input], hi,
                                                sums[t]);
            }
          }
        }
      }
      // Reuse both activation slots. Wider output tiles fit in row slabs.
      const auto store = [&]<class Value, class Staged>() {
        constexpr unsigned width = sizeof(uint4) / sizeof(Value);
        constexpr unsigned chunks = block_cols / width;
        constexpr unsigned slab_rows =
            sizeof(activation) / (block_cols * sizeof(Staged));
        static_assert(slab_rows % 2 == 0 && Rows % slab_rows == 0);
        auto* stage = reinterpret_cast<unsigned char*>(&activation);
        const unsigned col0 = blockIdx.x * block_cols;
        const unsigned chunk_col = (tid % chunks) * width;
        const unsigned dst_col = col0 + chunk_col;
#pragma unroll
        for (unsigned base = 0; base < Rows; base += slab_rows) {
          if (base >= count)
            break;
          __syncthreads();
#pragma unroll
          for (unsigned r = 0; r < slab_rows; r += 2) {
            const unsigned tile_row = base + r;
            float value = sums[tile_row / 16][tile_row % 16 / 2];
            float up = 0;
            if constexpr (products == 2)
              up = XorLane(value, 8);
            if (product == 0) {
              if constexpr (products == 2)
                value = activation::GatedValue<true>(value, value) * up;
              const Staged result = Staged(value);
              const unsigned i =
                  ((r + first_half) * block_cols + col - col0) * sizeof(Staged);
              __builtin_memcpy(stage + i, &result, sizeof(result));
            }
          }
          __syncthreads();
          if (dst_col < channels) {
            const unsigned valid = min(width, channels - dst_col);
            const unsigned rows = min(slab_rows, count - base);
            for (unsigned r = tid / chunks; r < rows; r += 256 / chunks) {
              int dest = -1;
              if (chunk_col == 0)
                dest = out.dest[first + base + r];
              dest = __shfl(dest, 0, chunks);
              if (dest >= 0)
                out.template StoreChunk<Value, Staged>(
                    dest, dst_col,
                    stage + (r * block_cols + chunk_col) * sizeof(Staged),
                    valid);
            }
          }
        }
        __syncthreads();
      };
      if constexpr (products == 2)
        store.template operator()<_Float16, _Float16>();
      else if (out.out)
        store.template operator()<float, float>();
      else if (out.gate)
        store.template operator()<_Float16, float>();
      else
        store.template operator()<_Float16, _Float16>();
    }
  }
}
}  // namespace gufo::hip::moe
