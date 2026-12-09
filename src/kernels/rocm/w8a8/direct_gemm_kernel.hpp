#pragma once

#include <type_traits>

#include "src/kernels/rocm/quant/wave_reduce.hpp"
#include "src/kernels/rocm/w8a8/direct_gemm.hpp"

namespace gufo::hip {
template<std::uint32_t WavesPerBlock, std::size_t Batch,
         std::size_t RowsPerWave, bool NarrowIndex = false,
         bool XorStage = false, std::uint32_t HardwareWaveSize = 32,
         std::size_t TokenGroups = 1, std::size_t TokensPerStep = Batch,
         bool DistributedOutput = false, bool Ragged = false,
         class Input = float, bool Strided = false>
__launch_bounds__(WavesPerBlock * 32, 1) __global__
    void SmallBatchQ8_0ExactFp32VecGEMMKernel(
        const void* __restrict__ w, const Input* __restrict__ x,
        float* __restrict__ y, std::size_t wide_m, std::size_t wide_k,
        std::size_t valid_rows = 0, std::size_t ldx = 0, std::size_t ldy = 0) {
  static_assert(HardwareWaveSize == 32 || HardwareWaveSize == 64);
  static_assert(TokenGroups > 0 && TokensPerStep > 0 &&
                Batch % TokensPerStep == 0);
  using Index = std::conditional_t<NarrowIndex, std::uint32_t, std::size_t>;
  const Index m = static_cast<Index>(wide_m);
  const Index k = static_cast<Index>(wide_k);
  // Adjacent workgroups reuse a weight row across independent token groups.
  // The second grid dimension still distributes narrow projections by token.
  const Index token_group =
      static_cast<Index>(blockIdx.y) * TokenGroups + blockIdx.x % TokenGroups;
  const Index xs = Strided ? static_cast<Index>(ldx) : k;
  const Index ys = Strided ? static_cast<Index>(ldy) : m;
  x += token_group * Batch * xs;
  y += token_group * Batch * ys;
  constexpr Index kBlocksPerTile = 32;
  constexpr Index kVectorsPerBlock = kQ8_0BlockSize / 4;
  // Transpose the vector groups and XOR their block indices to fit sixteen
  // activation rows in 64 KiB of LDS without changing the dot-product order.
  constexpr Index kStride = kQ8_0BlockSize + (XorStage ? 0 : 4);
  constexpr Index kTileStride = kBlocksPerTile * kStride;
  __shared__ float staged_x[Batch * kTileStride];

  const Index lane = threadIdx.x & 31u;
  const Index warp_id = threadIdx.x >> 5u;
  const Index row_base =
      (((blockIdx.x / TokenGroups) * WavesPerBlock) + warp_id) * RowsPerWave;
  const Index num_blocks = k / kQ8_0BlockSize;
  const auto* base = static_cast<const Q8_0Block*>(w);
  float sums[RowsPerWave][Batch] = {};

  for (Index tile_base = 0; tile_base < num_blocks;
       tile_base += kBlocksPerTile) {
    constexpr Index kTileVectors = Batch * kBlocksPerTile * kVectorsPerBlock;
    for (Index flat = threadIdx.x; flat < kTileVectors; flat += blockDim.x) {
      const Index token = flat / (kBlocksPerTile * kVectorsPerBlock);
      const Index within = flat % (kBlocksPerTile * kVectorsPerBlock);
      const Index block = within / kVectorsPerBlock;
      const Index vector = within % kVectorsPerBlock;
      const Index source_block = tile_base + block;
      float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
      if ((!Ragged || token_group * Batch + token < valid_rows) &&
          source_block < num_blocks) {
        const Input* src =
            x + token * xs + source_block * kQ8_0BlockSize + vector * 4;
        if constexpr (std::is_same_v<Input, float> && !Strided)
          value = *reinterpret_cast<const float4*>(src);
        else
          value = {float(src[0]), float(src[1]), float(src[2]), float(src[3])};
      }
      *reinterpret_cast<float4*>(staged_x + (token * kTileStride) +
                                 (XorStage ? vector * 128 + (block ^ vector) * 4
                                           : block * kStride + vector * 4)) =
          value;
    }
    if constexpr (NarrowIndex) {
      SyncKQuantTile();
    } else {
      __syncthreads();
    }

    const Index block = tile_base + lane;
    if (block < num_blocks) {
      const Q8_0Block* rows[RowsPerWave];
      float scale[RowsPerWave];
#pragma unroll
      for (Index r = 0; r < RowsPerWave; ++r) {
        const Index row = row_base + r;
        const Index safe_row = row < m ? row : m - 1;
        rows[r] = &base[(safe_row * num_blocks) + block];
        scale[r] = __half2float(rows[r]->d);
      }
      constexpr bool kPreloadWeights = TokensPerStep < Batch;
      constexpr Index kPackedGroups = kPreloadWeights ? kVectorsPerBlock : 1;
      std::uint32_t packed[RowsPerWave][kPackedGroups];
      if constexpr (kPreloadWeights) {
#pragma unroll
        for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
          for (Index group = 0; group < kVectorsPerBlock; ++group) {
            __builtin_memcpy(&packed[r][group], rows[r]->qs + group * 4,
                             sizeof(std::uint32_t));
          }
        }
      }
#pragma unroll
      for (Index token_base = 0; token_base < Batch;
           token_base += TokensPerStep) {
        if constexpr (kPreloadWeights) {
          // Finish a few independent dots at a time to bound register use.
          __builtin_amdgcn_sched_barrier(0);
        }
        float block_dots[RowsPerWave][TokensPerStep] = {};
#pragma unroll
        for (Index group = 0; group < kVectorsPerBlock; ++group) {
          if constexpr (DistributedOutput && TokensPerStep == Batch) {
            // Keep one coefficient group live through its token dots.
            __builtin_amdgcn_sched_barrier(0);
          }
          if constexpr (!kPreloadWeights) {
#pragma unroll
            for (Index r = 0; r < RowsPerWave; ++r) {
              __builtin_memcpy(&packed[r][0], rows[r]->qs + group * 4,
                               sizeof(std::uint32_t));
            }
          }
#pragma unroll
          for (Index local_token = 0; local_token < TokensPerStep;
               ++local_token) {
            const Index token = token_base + local_token;
            const float4 xv = *reinterpret_cast<const float4*>(
                staged_x + token * kTileStride +
                (XorStage ? group * 128 + (lane ^ group) * 4
                          : lane * kStride + group * 4));
#pragma unroll
            for (Index r = 0; r < RowsPerWave; ++r) {
              const std::uint32_t p = packed[r][kPreloadWeights ? group : 0];
              // The one-row Q8BlockLaneDot chain: explicit FMAs, in order.
              float& dot = block_dots[r][local_token];
              dot = __builtin_fmaf(
                  static_cast<float>(static_cast<std::int8_t>(p & 0xFFU)), xv.x,
                  dot);
              dot = __builtin_fmaf(
                  static_cast<float>(static_cast<std::int8_t>(p >> 8U)), xv.y,
                  dot);
              dot = __builtin_fmaf(
                  static_cast<float>(static_cast<std::int8_t>(p >> 16U)), xv.z,
                  dot);
              dot = __builtin_fmaf(
                  static_cast<float>(static_cast<std::int8_t>(p >> 24U)), xv.w,
                  dot);
            }
          }
        }
#pragma unroll
        for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
          for (Index local_token = 0; local_token < TokensPerStep;
               ++local_token) {
            sums[r][token_base + local_token] =
                __builtin_fmaf(scale[r], block_dots[r][local_token],
                               sums[r][token_base + local_token]);
            if constexpr (Batch == 16 && HardwareWaveSize == 64)
              asm volatile("" : "+v"(sums[r][token_base + local_token]));
          }
        }
      }
    }
    if constexpr (NarrowIndex) {
      SyncKQuantTile();
    } else {
      __syncthreads();
    }
  }

  if constexpr (DistributedOutput) {
    static_assert(Batch == 16);
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
      const float value = ReduceKQuantColumns<Batch, 16>(sums[r]);
      const Index row = row_base + r;
      if ((lane & 1U) == 0 && row < m &&
          (!Ragged || token_group * Batch + lane / 2 < valid_rows))
        y[(lane / 2) * ys + row] = value;
    }
  } else {
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
      for (Index token = 0; token < Batch; ++token) {
        if constexpr (NarrowIndex) {
          sums[r][token] = ReduceKQuantWave(sums[r][token]);
        } else {
          for (int offset = 16; offset > 0; offset >>= 1) {
            sums[r][token] += __shfl_xor(sums[r][token], offset);
          }
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (Index r = 0; r < RowsPerWave; ++r) {
        const Index row = row_base + r;
        if (row >= m) {
          continue;
        }
#pragma unroll
        for (Index token = 0; token < Batch; ++token) {
          if (!Ragged || token_group * Batch + token < valid_rows)
            y[(token * ys) + row] = sums[r][token];
        }
      }
    }
  }
}

}  // namespace gufo::hip
