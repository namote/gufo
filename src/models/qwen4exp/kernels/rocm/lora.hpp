#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_LORA_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_LORA_HPP_

// The model's instances of the shared multi-LoRA kernels
// (src/kernels/rocm/adapt/lora.hpp), compiled in lora.hip.cpp.

#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>

#include "src/kernels/rocm/adapt/lora_types.hpp"

namespace gufo::models::qwen4exp::rocm {

using LoraSlot = kernels::rocm::adapt::LoraSlot;
using LoraWord = kernels::rocm::adapt::LoraWord;
using LoraSpan = kernels::rocm::adapt::LoraSpan;
using LoraRows = kernels::rocm::adapt::LoraRows;

/// t ([rows][kTRowFloats]) = each row's stacked A x, scaled. Launches
/// nothing when no span carries words. `row_map` picks each row's x row and
/// expert pair (LoraRows; {} for a dense matrix).
void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map = {});
/// y[row][c] += sum_j B_j[brow(c)] . t[row][j] for c in [0, cols): brow(c)
/// = map[c] (negative skips) or col_base + c; `row_map` as LoraShrink's.
void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map = {});
/// Loads the LoRA code object (once adapters are uploaded, never during a
/// graph capture).
hipError_t LoadLoraCodeObject() noexcept;

}  // namespace gufo::models::qwen4exp::rocm

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_LORA_HPP_
