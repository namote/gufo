#if defined(ENGINE_ENABLE_HIP)
// The Qwen 27B instances of the shared multi-LoRA kernels. Models without
// adapters never launch them; QwenLoraDevice::Upload loads this unit's code
// object before any decode graph capture.
#include "src/kernels/rocm/adapt/lora.hpp"
#include "src/models/qwen/hip/lora.hpp"

namespace gufo::hip {

namespace lora = kernels::rocm::adapt;

void LaunchQwenLoraShrink(const float* x, std::uint32_t ldx,
                          const QwenLoraSlot* slots,
                          std::span<const QwenLoraSpan> spans, float* t,
                          std::uint32_t rows, hipStream_t stream,
                          std::uint32_t t_rank) {
  lora::LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, {}, t_rank);
}

void LaunchQwenLoraShrink(const __half* x, std::uint32_t ldx,
                          const QwenLoraSlot* slots,
                          std::span<const QwenLoraSpan> spans, float* t,
                          std::uint32_t rows, hipStream_t stream,
                          std::uint32_t t_rank) {
  lora::LaunchLoraShrink(x, ldx, slots, spans, t, rows, stream, {}, t_rank);
}

void LaunchQwenLoraExpand(float* y, std::uint32_t ldy, std::uint32_t cols,
                          const QwenLoraSlot* slots,
                          std::span<const QwenLoraSpan> spans, const float* t,
                          std::uint32_t rows, hipStream_t stream,
                          std::uint32_t t_rank) {
  lora::LaunchLoraExpand(y, ldy, cols, nullptr, 0, slots, spans, t, rows,
                         stream, {}, t_rank);
}

hipError_t LoadQwenLoraCodeObject() noexcept {
  return lora::LoadLoraKernels();
}

}  // namespace gufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
