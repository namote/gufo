#include "src/models/qwen4exp/kernels/rocm/lora.hpp"

#include "src/kernels/rocm/adapt/lora.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace lora = kernels::rocm::adapt;

void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  lora::LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map,
                         t_rank);
}

void LoraShrink(const __half* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map, std::uint32_t t_rank) {
  lora::LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map,
                         t_rank);
}

void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map, std::uint32_t t_rank) {
  lora::LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows,
                         stream, row_map, t_rank);
}

void LoraExpand(__half* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map, std::uint32_t t_rank) {
  lora::LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows,
                         stream, row_map, t_rank);
}

// Not a CodeObjectAnchor: models without adapters never load this unit.
hipError_t LoadLoraCodeObject() noexcept {
  return lora::LoadLoraKernels();
}

}  // namespace gufo::models::qwen4exp::rocm
