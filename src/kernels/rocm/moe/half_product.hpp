#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/gemm/tiled.hpp"
#include "src/kernels/rocm/sync.hpp"

namespace gufo::hip::moe {

using gemm::HalfFragment;

// Paired waves share activation fragments across their gate and up columns.
template<unsigned Rows, unsigned Tile, bool Full, unsigned Step, class Items,
         class Output, class Weights>
__global__ __launch_bounds__(256) void RoutedF16Product(Items items, Output out,
                                                        unsigned channels,
                                                        unsigned k,
                                                        Weights load) {
  constexpr unsigned products = Output::kProducts;
  constexpr unsigned wave_cols = 16 / products, block_cols = 8 * wave_cols;
  constexpr unsigned panels = Rows / 16;
  constexpr unsigned blocks = Weights::kBlocks;
  static_assert(Rows % 16 == 0 && (!Full || Rows == Tile) &&
                (Step == 32 || Step == 64));
  const unsigned tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  const unsigned col =
      blockIdx.x * block_cols + wave * wave_cols + lane % wave_cols;
  const unsigned product = (lane % 16) / wave_cols;
  const unsigned first_half = lane / 16;
  constexpr unsigned strips = 4, threads = 256, stages = Step / 32;
  constexpr unsigned loads = (Rows * strips + threads - 1) / threads;
  // Pad each LDS strip by two 16-byte bank groups.
  __shared__ uint4 activation[stages][strips][Rows + 2];

  for (unsigned i = blockIdx.y, end = items.Size(); i < end; i += gridDim.y) {
    const auto item = items(i);
    const unsigned full_rows = item.count / (Tile ? Tile : 1) * Tile;
    const unsigned end_row = Full ? full_rows : item.count;
    const unsigned begin = Full ? 0 : full_rows;
    const auto* weights = static_cast<const std::uint8_t*>(items.weights) +
                          item.expert * items.expert_stride;
    const auto* weight_row =
        load.Row(weights, min(col, channels - 1), k, product);
    for (unsigned row0 = begin; row0 < end_row; row0 += Rows) {
      const unsigned count = Full ? Rows : min(Rows, end_row - row0);
      const unsigned live_panels = (count + 15) / 16;
      const unsigned first = item.first + row0;
      const _Float16* source[loads];
      bool valid[loads];
      uint4 next_a[stages][loads];
#pragma unroll
      for (unsigned i = 0; i < loads; ++i) {
        const unsigned strip = tid + i * threads, row = strip / strips;
        const int index =
            (Full && Rows % (threads / strips) == 0) || row < count
                ? items.map.gather[first + row]
                : -1;
        valid[i] = index >= 0;
        source[i] =
            items.input + std::size_t(max(index, 0)) * k + strip % strips * 8;
      }
      const auto fetch_panel = [&](unsigned block) {
#pragma unroll
        for (unsigned j = 0; j < stages; ++j)
#pragma unroll
          for (unsigned i = 0; i < loads; ++i) {
            uint4 value{};
            if (Full || valid[i])
              __builtin_memcpy(&value, source[i] + (block + j) * 32,
                               sizeof(value));
            next_a[j][i] = value;
          }
      };
      constexpr unsigned group_blocks = blocks < stages ? stages : blocks;
      decltype(load.Fetch(weight_row, 0,
                          first_half)) next_w[group_blocks / blocks];
      const auto fetch_weights = [&](unsigned group) {
#pragma unroll
        for (unsigned j = 0; j < group_blocks / blocks; ++j)
          next_w[j] = load.Fetch(
              weight_row, group * (group_blocks / blocks) + j, first_half);
      };
      fetch_panel(0);
      fetch_weights(0);
      gemm::Fragment sums[panels]{};
      const unsigned groups = k / (32 * group_blocks);
      for (unsigned group = 0; group < groups; ++group) {
#pragma unroll
        for (unsigned step = 0; step < group_blocks; step += stages) {
#pragma unroll
          for (unsigned i = 0; i < loads; ++i) {
            const unsigned strip = tid + i * threads, row = strip / strips;
            if ((Full && Rows % (threads / strips) == 0) ||
                row < live_panels * 16)
#pragma unroll
              for (unsigned j = 0; j < stages; ++j)
                activation[j][strip % strips][row] =
                    valid[i] ? next_a[j][i] : uint4{};
          }
          SyncLds();
          const bool more = group + 1 < groups;
          if (step + stages < group_blocks || more)
            fetch_panel(group * group_blocks + step + stages);
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (unsigned j = 0; j < stages; ++j) {
            using Bits = unsigned __attribute__((ext_vector_type(8)));
            const unsigned block = step + j;
            const Bits own = __builtin_bit_cast(
                Bits, load.Decode(next_w[block / blocks], block % blocks,
                                  first_half));
            Bits other;
#pragma unroll
            for (unsigned i = 0; i < 8; ++i)
              other[i] = XorLane(own[i], 16);
#pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
              const auto w = __builtin_bit_cast(HalfFragment,
                                                first_half == h ? own : other);
#pragma unroll
              for (unsigned t = 0; t < panels; ++t) {
                if (t < live_panels) {
                  const unsigned input = t * 16 + lane % 16;
                  const uint4 x[2]{activation[j][2 * h][input],
                                   activation[j][2 * h + 1][input]};
                  sums[t] = gemm::Accumulate<false>(
                      __builtin_bit_cast(HalfFragment, x), w, sums[t]);
                }
                // Consume two panels before issuing the next pair of LDS reads.
                if (Full && t % 2 == 1)
                  asm volatile("" : "+v"(sums[t - 1]), "+v"(sums[t])::"memory");
              }
              __builtin_amdgcn_sched_barrier(0);
            }
          }
          if (step + stages == group_blocks && more)
            fetch_weights(group + 1);
#if defined(__HIP_DEVICE_COMPILE__)
          // Wait for the next gathered vectors together.
          using Panel =
              unsigned __attribute__((ext_vector_type(4 * stages * loads)));
          asm volatile("" ::"v"(__builtin_bit_cast(Panel, next_a)) : "memory");
#endif
          SyncLds();
        }
      }
      // Reuse the activation panel. Wider output tiles fit in row slabs.
      const auto store = [&]<class Value, class Staged>() {
        constexpr unsigned width = sizeof(uint4) / sizeof(Value);
        constexpr unsigned chunks = block_cols / width;
        constexpr unsigned slab_rows = stages * strips * Rows * sizeof(uint4) /
                                       (block_cols * sizeof(Staged));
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
