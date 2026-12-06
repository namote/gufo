#ifndef GUFO_MODELS_QWEN_HIP_KERNELS_SMALL_BATCH_GEMM_HPP_
#define GUFO_MODELS_QWEN_HIP_KERNELS_SMALL_BATCH_GEMM_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "src/kernels/rocm/w8a8/direct_gemm_kernel.hpp"

namespace gufo::hip {

// Bound weight byte offsets and activation/output element offsets before
// selecting 32-bit device indexing. Division avoids overflow in the check.
// Batch >= 2 also leaves room for the rounded-up final row/tile indices.
constexpr bool FitsSmallBatch32BitIndices(std::size_t batch, std::size_t m,
                                          std::size_t k,
                                          std::size_t row_bytes) noexcept {
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  return batch >= 2 && batch <= 8 && m != 0 && k != 0 && row_bytes != 0 &&
         m <= limit / batch && k <= limit / batch && m <= limit / row_bytes;
}

// Exact FP32-activation kernels shared by decoding, speculative verification,
// DFlash2 and the focused microbenchmark. Each lane visits its input groups in
// the same order at every batch width; tile geometry never changes arithmetic.
// Float4-aligned LDS rows amortize activation loads across output rows.
template<std::uint32_t WavesPerBlock, std::size_t Batch,
         std::size_t RowsPerWave, bool StreamWeights = true,
         std::uint32_t HardwareWaveSize = 32, std::size_t TokenGroups = 1,
         bool GroupedGrid = false>
__launch_bounds__(WavesPerBlock * 32, 1) __global__
    void BatchedExactBf16GEMMFp32VecKernel(const hip_bfloat16* __restrict__ A,
                                           const float* __restrict__ X,
                                           float* __restrict__ Y, std::size_t M,
                                           std::size_t K) {
  static_assert(HardwareWaveSize == 32 || HardwareWaveSize == 64);
  static_assert(TokenGroups > 0);
  const auto group = GroupedGrid ? blockIdx.x : blockIdx.x % TokenGroups;
  const auto row_block = GroupedGrid ? blockIdx.y : blockIdx.x / TokenGroups;
  X += group * Batch * K;
  Y += group * Batch * M;
  constexpr std::size_t kValuesPerVector = 8;
  constexpr std::size_t kVectorsPerTile = 32;
  constexpr std::size_t kStride = kValuesPerVector + 4;
  constexpr std::size_t kTileStride = kVectorsPerTile * kStride;
  __shared__ float staged_x[Batch * kTileStride];

  const std::size_t lane = threadIdx.x & 31u;
  const std::size_t warp_id = threadIdx.x >> 5u;
  const std::size_t row_base =
      ((row_block * WavesPerBlock) + warp_id) * RowsPerWave;
  const std::size_t vector_count = K / kValuesPerVector;
  float sums[RowsPerWave][Batch] = {};

  for (std::size_t tile_base = 0; tile_base < vector_count;
       tile_base += kVectorsPerTile) {
    constexpr std::size_t kTileHalves = Batch * kVectorsPerTile * 2;
    for (std::size_t flat = threadIdx.x; flat < kTileHalves;
         flat += blockDim.x) {
      const std::size_t token = flat / (kVectorsPerTile * 2);
      const std::size_t within = flat % (kVectorsPerTile * 2);
      const std::size_t vector = within >> 1U;
      const std::size_t half = within & 1U;
      const std::size_t source_vector = tile_base + vector;
      float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
      if (source_vector < vector_count) {
        value = *reinterpret_cast<const float4*>(
            X + (token * K) + (source_vector * kValuesPerVector) + (half * 4));
      }
      *reinterpret_cast<float4*>(staged_x + (token * kTileStride) +
                                 (vector * kStride) + (half * 4)) = value;
    }
    if constexpr (Batch == 16)
      SyncKQuantTile();
    else
      __syncthreads();

    const std::size_t vector = tile_base + lane;
    if (vector < vector_count) {
      uint4 packed[RowsPerWave];
#pragma unroll
      for (std::size_t r = 0; r < RowsPerWave; ++r) {
        const std::size_t row = row_base + r;
        const std::size_t safe_row = row < M ? row : M - 1;
        // Select the cache hint at dispatch: a runtime branch here makes
        // the large feature projection slower, even when it is uniform.
        if constexpr (!StreamWeights) {
          packed[r] =
              reinterpret_cast<const uint4*>(A + (safe_row * K))[vector];
        } else {
          typedef std::uint32_t PackedWeights
              __attribute__((ext_vector_type(4), may_alias));
          const auto words = __builtin_nontemporal_load(
              reinterpret_cast<const PackedWeights*>(A + (safe_row * K)) +
              vector);
          packed[r] = {words[0], words[1], words[2], words[3]};
        }
      }
#pragma unroll
      for (std::size_t token = 0; token < Batch; ++token) {
        const float* input =
            staged_x + (token * kTileStride) + (lane * kStride);
        const float4 x0 = *reinterpret_cast<const float4*>(input);
        const float4 x1 = *reinterpret_cast<const float4*>(input + 4);
#pragma unroll
        for (std::size_t r = 0; r < RowsPerWave; ++r) {
          const auto* weights =
              reinterpret_cast<const hip_bfloat16*>(&packed[r]);
          sums[r][token] += (static_cast<float>(weights[0]) * x0.x) +
                            (static_cast<float>(weights[1]) * x0.y) +
                            (static_cast<float>(weights[2]) * x0.z) +
                            (static_cast<float>(weights[3]) * x0.w) +
                            (static_cast<float>(weights[4]) * x1.x) +
                            (static_cast<float>(weights[5]) * x1.y) +
                            (static_cast<float>(weights[6]) * x1.z) +
                            (static_cast<float>(weights[7]) * x1.w);
        }
      }
    }
    if constexpr (Batch == 16)
      SyncKQuantTile();
    else
      __syncthreads();
  }

  // Tail elements outside the vectorized span, matching the GEMV epilogue.
  for (std::size_t k = (vector_count * kValuesPerVector) + lane; k < K;
       k += 32) {
#pragma unroll
    for (std::size_t r = 0; r < RowsPerWave; ++r) {
      const std::size_t row = row_base + r;
      const std::size_t safe_row = row < M ? row : M - 1;
      const float weight = static_cast<float>(A[(safe_row * K) + k]);
#pragma unroll
      for (std::size_t token = 0; token < Batch; ++token) {
        sums[r][token] += weight * X[(token * K) + k];
      }
    }
  }

  if constexpr (Batch == 16) {
#pragma unroll
    for (std::size_t r = 0; r < RowsPerWave; ++r) {
      const float value = ReduceKQuantColumns<Batch, 16>(sums[r]);
      const std::size_t row = row_base + r;
      if ((lane & 1U) == 0 && row < M)
        Y[(lane / 2) * M + row] = value;
    }
  } else {
#pragma unroll
    for (std::size_t r = 0; r < RowsPerWave; ++r) {
#pragma unroll
      for (std::size_t token = 0; token < Batch; ++token) {
        for (int offset = 16; offset > 0; offset >>= 1) {
          sums[r][token] += __shfl_xor(sums[r][token], offset);
        }
      }
    }
    if (lane == 0) {
#pragma unroll
      for (std::size_t r = 0; r < RowsPerWave; ++r) {
        const std::size_t row = row_base + r;
        if (row >= M) {
          continue;
        }
#pragma unroll
        for (std::size_t token = 0; token < Batch; ++token) {
          Y[(token * M) + row] = sums[r][token];
        }
      }
    }
  }
}

template<std::uint32_t WavesPerBlock, std::size_t Batch,
         std::size_t RowsPerWave, core::GgmlType WType,
         std::size_t TilesPerStage = 1, std::uint32_t MinWaves = 12,
         std::size_t TokenGroups = 1, bool NarrowIndex = false,
         std::size_t TokensPerStep = Batch, std::uint32_t HardwareWaveSize = 32,
         std::uint32_t LogicalLanes = 32,
         bool DistributedOutput = HardwareWaveSize == 64 &&
                                  (Batch == 14 || Batch == 16 ||
                                   (Batch == 8 &&
                                    (WType == core::GgmlType::kQ4_K ||
                                     WType == core::GgmlType::kQ5_K ||
                                     WType == core::GgmlType::kIQ4_XS))),
         bool FusedSwiGLU = false, bool Ragged = false>
__launch_bounds__(WavesPerBlock * 32, (MinWaves * 32 / HardwareWaveSize > 0
                                           ? MinWaves * 32 / HardwareWaveSize
                                           : 1)) __global__
    void SmallBatchKQuantExactFp32GEMMKernel(const void* __restrict__ w,
                                             const float* __restrict__ x,
                                             float* __restrict__ y,
                                             std::size_t wide_m,
                                             std::size_t wide_k,
                                             std::size_t valid_rows = 0) {
  static_assert(TokensPerStep > 0 && Batch % TokensPerStep == 0);
  static_assert(HardwareWaveSize == 32 || HardwareWaveSize == 64);
  static_assert(LogicalLanes == 16 || LogicalLanes == 32);
  static_assert(LogicalLanes == 32 || TilesPerStage == 1);
  static_assert(!FusedSwiGLU || (DistributedOutput && RowsPerWave % 2 == 0));
  // Sixteen-lane groups keep both original lane partials independently, then
  // combine them in the same descending butterfly order as scalar decoding.
  // Only the occupancy hint counts hardware waves.
  using Index = std::conditional_t<NarrowIndex, std::uint32_t, std::size_t>;
  const Index m = static_cast<Index>(wide_m);
  const Index k = static_cast<Index>(wide_k);
  x += (blockIdx.x % TokenGroups) * Batch * k;
  const Index output_rows = FusedSwiGLU ? m / 2 : m;
  y += (blockIdx.x % TokenGroups) * Batch * output_rows;
  // A ragged launch masks the final group's missing token rows: their staged
  // inputs are zero and their outputs are never stored. Every live row keeps
  // the same per-lane accumulation and reduction order as a complete group.
  const Index live_tokens =
      Ragged ? static_cast<Index>(valid_rows) -
                   static_cast<Index>(blockIdx.x % TokenGroups) * Batch
             : Batch;
  constexpr Index kSubElems = 16;
  constexpr Index kPhases = 32 / LogicalLanes;
  constexpr Index kSubsPerTile = LogicalLanes * TilesPerStage;
  constexpr Index kVectorsPerSub = kSubElems / 4;
  constexpr bool kCompact =
      (WType == core::GgmlType::kQ4_K && Batch >= 3 && RowsPerWave == 4 &&
       TilesPerStage == 2 && NarrowIndex) ||
      (Batch == 8 && TilesPerStage == 1 &&
       (WType == core::GgmlType::kQ5_K ||
        (WType == core::GgmlType::kIQ4_XS && RowsPerWave == 4 && NarrowIndex)));
  constexpr Index kStride = kSubElems + (kCompact ? 0 : 4);
  constexpr Index kTileStride = kSubsPerTile * kStride;
  constexpr bool kHasOffset =
      WType == core::GgmlType::kQ4_K || WType == core::GgmlType::kQ5_K;
  __shared__ float staged_x[Batch * kTileStride];
  // Affine formats use the same activation sum for every output row.
  // Compute it once during staging, in the decode GEMV's left-to-right order.
  __shared__ float staged_sums[kHasOffset ? Batch * kSubsPerTile : 1];

  const Index lane = threadIdx.x % LogicalLanes;
  const Index warp_id = threadIdx.x / LogicalLanes;
  const Index row_base =
      (((blockIdx.x / TokenGroups) * WavesPerBlock * kPhases) + warp_id) *
      RowsPerWave;
  const Index num_sub = k / kSubElems;
  const Index row_bytes = QuantRowBytes(WType, k);
  float sums[kPhases][RowsPerWave][Batch] = {};

  for (Index tile_base = 0; tile_base < num_sub;
       tile_base += 32 * TilesPerStage) {
#pragma unroll
    for (Index phase = 0; phase < kPhases; ++phase) {
      // One thread stages a whole (token, sub-block) so it can accumulate that
      // sub-block's activation sum sequentially while it has the values.
      for (Index flat = threadIdx.x; flat < Batch * kSubsPerTile;
           flat += blockDim.x) {
        const Index token = flat / kSubsPerTile;
        const Index sub = flat % kSubsPerTile;
        const Index source_sub = tile_base + phase * LogicalLanes + sub;
        float* dst = staged_x + (token * kTileStride) + (sub * kStride);
        float total = 0.0F;
#pragma unroll
        for (Index vector = 0; vector < kVectorsPerSub; ++vector) {
          float4 value = {0.0F, 0.0F, 0.0F, 0.0F};
          if (source_sub < num_sub && (!Ragged || token < live_tokens)) {
            value = *reinterpret_cast<const float4*>(
                x + (token * k) + (source_sub * kSubElems) + (vector * 4));
          }
          // Compact staging removes per-sub-block padding. Both reads and
          // writes permute float4 groups; arithmetic is unchanged.
          const Index group = kCompact ? vector ^ ((sub >> 1U) & 3U) : vector;
          *reinterpret_cast<float4*>(dst + (group * 4)) = value;
          if constexpr (kHasOffset) {
            // Left to right, term by term, matching the GEMV's scalar loop.
            total += value.x;
            total += value.y;
            total += value.z;
            total += value.w;
          }
        }
        if constexpr (kHasOffset) {
          staged_sums[(token * kSubsPerTile) + sub] = total;
        }
      }
      SyncKQuantTile();

      for (Index tile = 0; tile < TilesPerStage; ++tile) {
        const Index slot = tile * 32 + lane;
        const Index sub = tile_base + phase * LogicalLanes + slot;
        if (sub < num_sub) {
          QuantSub16 decoded[RowsPerWave];
#pragma unroll
          for (Index r = 0; r < RowsPerWave; ++r) {
            const Index row =
                FusedSwiGLU
                    ? (row_base + r) / 2 + ((row_base + r) % 2) * output_rows
                    : row_base + r;
            const Index safe_row = row < m ? row : m - 1;
            DecodeQuantSub16<NarrowIndex>(
                WType,
                static_cast<const std::uint8_t*>(w) + (safe_row * row_bytes),
                sub, decoded[r]);
          }
          // Group independent token dots without reordering an output's sums.
#pragma unroll
          for (Index token_base = 0; token_base < Batch;
               token_base += TokensPerStep) {
            if constexpr (LogicalLanes == 16 ||
                          (RowsPerWave == 6 && HardwareWaveSize == 64 &&
                           ((Batch == 16 && (WType == core::GgmlType::kQ4_K ||
                                             WType == core::GgmlType::kQ5_K)) ||
                            (WType == core::GgmlType::kQ6_K &&
                             (Batch == 14 || Batch == 16))))) {
              // Bound live token loads to avoid spilling the output partials.
              // This fence preserves every dot and reduction order.
              __builtin_amdgcn_sched_barrier(0);
            }
            float dots[RowsPerWave][TokensPerStep] = {};
            if constexpr (RowsPerWave == 4 && NarrowIndex &&
                          ((WType == core::GgmlType::kQ5_K && Batch == 8 &&
                            TokensPerStep == 1) ||
                           (WType == core::GgmlType::kQ4_K && Batch == 4 &&
                            TilesPerStage == 2 && TokensPerStep == 4))) {
              // Convert each row's four coefficients before its dependent FMAs.
              // This schedule helps batch-eight Q5 and batch-four Q4 FFNs;
              // each output retains the scalar dot product's accumulation
              // order.
#pragma unroll
              for (Index group = 0; group < kVectorsPerSub; ++group) {
#pragma unroll
                for (Index r = 0; r < RowsPerWave; ++r) {
                  const std::int8_t* q = decoded[r].q + group * 4;
                  const float q0 = static_cast<float>(q[0]);
                  const float q1 = static_cast<float>(q[1]);
                  const float q2 = static_cast<float>(q[2]);
                  const float q3 = static_cast<float>(q[3]);
#pragma unroll
                  for (Index local_token = 0; local_token < TokensPerStep;
                       ++local_token) {
                    const Index token = token_base + local_token;
                    const Index input_group =
                        kCompact ? group ^ ((slot >> 1U) & 3U) : group;
                    const float4 xv = *reinterpret_cast<const float4*>(
                        staged_x + token * kTileStride + slot * kStride +
                        input_group * 4);
                    // Alternating operand positions helps paired FMA issue on
                    // gfx1151 without changing products or accumulation order.
                    const bool swap = ((r ^ token) & 1U) != 0U;
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.x, q0, dots[r][local_token])
                             : __builtin_fmaf(q0, xv.x, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.y, q1, dots[r][local_token])
                             : __builtin_fmaf(q1, xv.y, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.z, q2, dots[r][local_token])
                             : __builtin_fmaf(q2, xv.z, dots[r][local_token]);
                    dots[r][local_token] =
                        swap ? __builtin_fmaf(xv.w, q3, dots[r][local_token])
                             : __builtin_fmaf(q3, xv.w, dots[r][local_token]);
                  }
                }
              }
            } else {
#pragma unroll
              for (Index group = 0; group < kVectorsPerSub; ++group) {
#pragma unroll
                for (Index local_token = 0; local_token < TokensPerStep;
                     ++local_token) {
                  const Index token = token_base + local_token;
                  const Index input_group =
                      kCompact ? group ^ ((slot >> 1U) & 3U) : group;
                  const float4 xv = *reinterpret_cast<const float4*>(
                      staged_x + (token * kTileStride) + (slot * kStride) +
                      (input_group * 4));
#pragma unroll
                  for (Index r = 0; r < RowsPerWave; ++r) {
                    const std::int8_t* q = decoded[r].q + (group * 4);
                    dots[r][local_token] += static_cast<float>(q[0]) * xv.x;
                    dots[r][local_token] += static_cast<float>(q[1]) * xv.y;
                    dots[r][local_token] += static_cast<float>(q[2]) * xv.z;
                    dots[r][local_token] += static_cast<float>(q[3]) * xv.w;
                  }
                }
              }
            }
#pragma unroll
            for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
              for (Index local_token = 0; local_token < TokensPerStep;
                   ++local_token) {
                const Index token = token_base + local_token;
                if constexpr (kHasOffset) {
                  sums[phase][r][token] +=
                      (decoded[r].scale * dots[r][local_token]) -
                      (decoded[r].offset *
                       staged_sums[(token * kSubsPerTile) + slot]);
                } else {
                  // Decode rounds the scaled dot before accumulating it. Keep
                  // its explicit rounding local to that product.
                  const float contribution =
                      __fmul_rn(decoded[r].scale, dots[r][local_token]);
                  sums[phase][r][token] += contribution;
                }
              }
            }
          }
        }
      }
      SyncKQuantTile();
    }
  }

  if constexpr (DistributedOutput) {
    static_assert(Batch == 5 || Batch == 8 || Batch == 14 || Batch == 16);
    constexpr Index kColumns = Batch <= 8 ? 8 : 16;
    constexpr Index kLanesPerToken = LogicalLanes / kColumns;
    float final[RowsPerWave];
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
      float values[kColumns] = {};
#pragma unroll
      for (Index token = 0; token < Batch; ++token) {
        values[token] = sums[0][r][token];
        if constexpr (kPhases == 2) {
          values[token] += sums[1][r][token];
        }
      }
      final[r] = ReduceKQuantColumns<kColumns, LogicalLanes / 2>(values);
    }
    const Index token = lane / kLanesPerToken;
    if (lane % kLanesPerToken == 0 && token < Batch &&
        (!Ragged || token < live_tokens)) {
      if constexpr (FusedSwiGLU) {
#pragma unroll
        for (Index r = 0; r < RowsPerWave / 2; ++r) {
          const Index row = row_base / 2 + r;
          if (row < output_rows) {
            const float gate = final[2 * r];
            const float up = final[2 * r + 1];
            const float sigmoid = 1.0F / (1.0F + expf(-gate));
            y[token * output_rows + row] = (gate * sigmoid) * up;
          }
        }
      } else {
#pragma unroll
        for (Index r = 0; r < RowsPerWave; ++r) {
          const Index row = row_base + r;
          if (row < m) {
            y[token * m + row] = final[r];
          }
        }
      }
    }
  } else {
#pragma unroll
    for (Index r = 0; r < RowsPerWave; ++r) {
#pragma unroll
      for (Index token = 0; token < Batch; ++token) {
        if constexpr (kPhases == 2) {
          sums[0][r][token] += sums[1][r][token];
        }
        sums[0][r][token] =
            ReduceKQuantWave<LogicalLanes / 2>(sums[0][r][token]);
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
          if (!Ragged || token < live_tokens)
            y[(token * m) + row] = sums[0][r][token];
        }
      }
    }
  }
}

}  // namespace gufo::hip

#endif  // GUFO_MODELS_QWEN_HIP_KERNELS_SMALL_BATCH_GEMM_HPP_
