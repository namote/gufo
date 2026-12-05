#include "src/models/qwen4exp/kernels/rocm/lora.hpp"

#include "src/kernels/rocm/adapt/lora.hpp"

namespace gufo::models::qwen4exp::rocm {

namespace lora = kernels::rocm::adapt;

void LoraShrink(const float* x, std::uint32_t ldx, const LoraSlot* slots,
                std::span<const LoraSpan> spans, float* t, std::uint32_t rows,
                hipStream_t stream, LoraRows row_map) {
  lora::LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, row_map);
}

void LoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                const std::int32_t* map, std::uint32_t col_base,
                const LoraSlot* slots, std::span<const LoraSpan> spans,
                const float* t, std::uint32_t rows, hipStream_t stream,
                LoraRows row_map) {
  lora::LaunchLoraExpand(y, ldy, cols, map, col_base, slots, spans, t, rows,
                         stream, row_map);
}

// Not a CodeObjectAnchor: models without adapters never load this unit.
hipError_t LoadLoraCodeObject() noexcept {
  hipFuncAttributes attributes{};
  if (const auto status = hipFuncGetAttributes(
          &attributes, reinterpret_cast<const void*>(lora::LoraShrinkKernel));
      status != hipSuccess)
    return status;
  return hipFuncGetAttributes(
      &attributes, reinterpret_cast<const void*>(lora::LoraExpandKernel));
}

}  // namespace gufo::models::qwen4exp::rocm
