#ifndef GUFO_KERNELS_ROCM_GGML_GROUPED_KERNEL_HPP_
#define GUFO_KERNELS_ROCM_GGML_GROUPED_KERNEL_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "src/kernels/rocm/activation/sigmoid.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/w8a8/direct_gemm_kernel.hpp"

namespace gufo::hip {

// Bound weight byte offsets and activation/output element offsets before
// selecting 32-bit device indexing. Division avoids overflow in the check.
// Batch >= 2 also leaves room for the rounded-up final row/tile indices.
constexpr bool FitsSmallBatch32BitIndices(std::size_t batch, std::size_t m,
                                          std::size_t k,
                                          std::size_t row_bytes) noexcept {
  constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
  return batch >= 2 && m != 0 && k != 0 && row_bytes != 0 &&
         m <= limit / batch && k <= limit / batch && m <= limit / row_bytes;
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
#pragma clang fp reassociate(off) contract(off)
  static_assert(TokensPerStep > 0 && Batch % TokensPerStep == 0);
  static_assert(HardwareWaveSize == 32 || HardwareWaveSize == 64);
  static_assert(LogicalLanes == 16 || LogicalLanes == 32);
  static_assert(LogicalLanes == 32 || TilesPerStage == 1);
  static_assert(!FusedSwiGLU || (DistributedOutput && RowsPerWave % 2 == 0));
  // Formats whose one-row dot is a sequence of K16 steps (AffineSub16Step,
  // ScaledSub16Step); not Q5_1's carried chain, Q8_0's or Q8_K's block dots.
  static_assert(
      WType == core::GgmlType::kQ4_K || WType == core::GgmlType::kQ5_K ||
      WType == core::GgmlType::kQ6_K || WType == core::GgmlType::kQ3_K ||
      WType == core::GgmlType::kIQ4_XS || WType == core::GgmlType::kIQ4_NL ||
      WType == core::GgmlType::kQ5_0 || WType == core::GgmlType::kIQ3_S);
  // Verification row i equals the AR row (QuantWarpBlockDot) bit for bit:
  // logical lane L takes the one-row GEMV's sub-blocks in its order
  // (LaneSub16), forms each K16 dot as the same explicit FMA chain (affine
  // formats then subtract min * sum(x), AddAffineSub16), adds it to the lane
  // sum and reduces the lanes in the wave sum's butterfly. Sixteen-lane groups
  // keep both original lane partials independently, then combine them in that
  // order. Only the occupancy hint counts hardware waves.
  using Index = std::conditional_t<NarrowIndex, std::uint32_t, std::size_t>;
  const Index m = static_cast<Index>(wide_m);
  const Index k = static_cast<Index>(wide_k);
  Index token_group = blockIdx.y, row_tile = blockIdx.x;
  if constexpr (TokenGroups != 0) {
    token_group = row_tile % TokenGroups;
    row_tile /= TokenGroups;
  }
  x += token_group * Batch * k;
  const Index output_rows = FusedSwiGLU ? m / 2 : m;
  y += token_group * Batch * output_rows;
  // A ragged launch masks the final group's missing token rows: their staged
  // inputs are zero and their outputs are never stored. Every live row keeps
  // the same per-lane accumulation and reduction order as a complete group.
  const Index live_tokens =
      Ragged ? static_cast<Index>(valid_rows) - token_group * Batch : Batch;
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
  constexpr Sub16Order kOrder = Sub16OrderOf(WType);
  // The sub-block at stage position `pos` (phase-major, then tile, then
  // lane) of the 32 * TilesPerStage sub-blocks from `tile_base`.
  const auto sub_at = [](Index tile_base, Index pos) {
    return static_cast<Index>(
        LaneSub16(kOrder, static_cast<unsigned>(tile_base / 32 + pos / 32),
                  static_cast<unsigned>(pos % 32)));
  };
  __shared__ float staged_x[Batch * kTileStride];
  // Affine formats use the same activation sum for every output row.
  // Compute it once during staging, in the decode GEMV's left-to-right order.
  __shared__ float staged_sums[kHasOffset ? Batch * kSubsPerTile : 1];

  const Index lane = threadIdx.x % LogicalLanes;
  const Index warp_id = threadIdx.x / LogicalLanes;
  const Index row_base =
      ((row_tile * WavesPerBlock * kPhases) + warp_id) * RowsPerWave;
  const Index num_sub = k / kSubElems;
  const Index row_bytes = QuantRowBytes(WType, k);
  float sums[kPhases][RowsPerWave][Batch] = {};
  // A strip lane's second sub-block (LaneSub16 at the next, odd step).
  constexpr Index kSecondSub =
      LaneSub16(kOrder, 1, 0) - LaneSub16(kOrder, 0, 0);
  QuantSub16 carry[kPhases][kOrder == Sub16Order::kLinear ? 1 : RowsPerWave];

  // A strip lane's second sub-block lies in the next 32-sub step: finish a
  // partial final 64-sub group.
  const Index sub_end =
      kOrder == Sub16Order::kLinear ? num_sub : (num_sub + 63) / 64 * 64;
  for (Index tile_base = 0; tile_base < sub_end;
       tile_base += 32 * TilesPerStage) {
#pragma unroll
    for (Index phase = 0; phase < kPhases; ++phase) {
      // Slot `sub` holds the sub-block that the lane computing that slot
      // reads in the one-row order.
      for (Index flat = threadIdx.x; flat < Batch * kSubsPerTile;
           flat += blockDim.x) {
        const Index token = flat / kSubsPerTile;
        const Index sub = flat % kSubsPerTile;
        const Index source_sub = sub_at(tile_base, phase * LogicalLanes + sub);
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
            // Left to right, term by term, as AffineSub16Step.
            total += value.x;
            total += value.y;
            total += value.z;
            total += value.w;
          }
        }
        if constexpr (kHasOffset)
          staged_sums[(token * kSubsPerTile) + sub] = total;
      }
      SyncKQuantTile();

      for (Index tile = 0; tile < TilesPerStage; ++tile) {
        const Index slot = tile * 32 + lane;
        const Index sub = sub_at(tile_base, phase * LogicalLanes + slot);
        // A strip lane's two sub-blocks share their packed bytes: decode
        // both in the even step and keep the second for the odd step.
        const bool carried =
            kOrder != Sub16Order::kLinear && (tile_base / 32 + tile) % 2 != 0;
        if (sub < num_sub) {
          QuantSub16 decoded[RowsPerWave];
#pragma unroll
          for (Index r = 0; r < RowsPerWave; ++r) {
            const Index row =
                FusedSwiGLU
                    ? (row_base + r) / 2 + ((row_base + r) % 2) * output_rows
                    : row_base + r;
            const Index safe_row = row < m ? row : m - 1;
            const auto* weights =
                static_cast<const std::uint8_t*>(w) + (safe_row * row_bytes);
            if constexpr (kOrder == Sub16Order::kLinear) {
              DecodeQuantSub16<NarrowIndex>(WType, weights, sub, decoded[r]);
            } else if (carried) {
              decoded[r] = carry[phase][r];
            } else {
              DecodeQuantSub16<NarrowIndex>(WType, weights, sub, decoded[r]);
              DecodeQuantSub16<NarrowIndex>(WType, weights, sub + kSecondSub,
                                            carry[phase][r]);
            }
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
                    float& dot = dots[r][local_token];
                    dot = __builtin_fmaf(static_cast<float>(q[0]), xv.x, dot);
                    dot = __builtin_fmaf(static_cast<float>(q[1]), xv.y, dot);
                    dot = __builtin_fmaf(static_cast<float>(q[2]), xv.z, dot);
                    dot = __builtin_fmaf(static_cast<float>(q[3]), xv.w, dot);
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
                // The one-row GEMV's K16 step (AffineSub16Step or
                // ScaledSub16Step).
                if constexpr (kHasOffset)
                  sums[phase][r][token] = AddAffineSub16(
                      sums[phase][r][token], decoded[r], dots[r][local_token],
                      staged_sums[(token * kSubsPerTile) + slot]);
                else
                  sums[phase][r][token] = AddScaledSub16(
                      sums[phase][r][token], decoded[r], dots[r][local_token]);
                if constexpr (Batch == 16 && HardwareWaveSize == 64)
                  asm volatile("" : "+v"(sums[phase][r][token]));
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
      // WaveSum's +0 normalization: a -0 sum stores +0, as one-row decode.
      asm("v_add_f32 %0, 0, %0" : "+v"(final[r]));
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
            y[token * output_rows + row] = activation::SiluF(gate, up);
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
        asm("v_add_f32 %0, 0, %0" : "+v"(sums[0][r][token]));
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

#endif  // GUFO_KERNELS_ROCM_GGML_GROUPED_KERNEL_HPP_
