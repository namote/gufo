#ifndef GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_
#define GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>

#include "src/kernels/rocm/adapt/lora_types.hpp"

namespace gufo::kernels::rocm::adapt {

LoraSpans PackLoraSpans(std::span<const LoraSpan> spans);

/// t ([rows][kMaxSessionLoras * t_rank]) = each row's stacked A x, scaled;
/// x F32 or F16 rows. Launches nothing when no span carries words.
/// `row_map` picks each launch row's source row, x row and expert pair
/// (LoraRows; {} for a dense matrix).
void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map = {},
                std::uint32_t t_rank = kDefaultRankStride);
void LoraShrink(const __half* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map = {},
                std::uint32_t t_rank = kDefaultRankStride);
/// y[row][c] += sum_j B_j[brow(c)] . t[row][j] for c in [0, cols): brow(c)
/// = map[c] (negative skips) or col_base + c; `row_map` as LoraShrink's.
/// y F32 or F16 rows.
void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map = {},
                std::uint32_t t_rank = kDefaultRankStride);
void LoraExpand(__half* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map = {},
                std::uint32_t t_rank = kDefaultRankStride);
/// Disjoint output view for one projection of the common input. The by-value
/// spans carry device word pointers so a captured graph follows each session.
struct LoraDecodeProjection {
  LoraSpans spans;
  float* y;
  __half* y_half;
  std::uint32_t ldy, cols;
  const std::int32_t* map;
  std::uint32_t col_base;
};

/// Two launches per group. Returns false before launching when the row
/// geometry, argument packet or supplied scratch requires the general path.
/// `compute_units` is the device's multiProcessorCount, queried at upload.
bool TryLoraDecode(const float* x, const __half* x_half, std::uint32_t ldx,
                   const LoraSlot* slots,
                   std::span<const LoraDecodeProjection> projections,
                   std::uint32_t rows, LoraRows row_map, std::uint32_t t_rank,
                   std::uint32_t compute_units, std::span<float> scratch,
                   hipStream_t stream);

/// Loads the LoRA code object (once adapters are uploaded, never during a
/// graph capture).
hipError_t LoadLoraCodeObject() noexcept;

}  // namespace gufo::kernels::rocm::adapt

#endif  // GUFO_KERNELS_ROCM_ADAPT_LORA_HPP_
