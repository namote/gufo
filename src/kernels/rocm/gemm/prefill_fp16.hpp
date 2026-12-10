#ifndef GUFO_KERNELS_ROCM_GEMM_PREFILL_FP16_HPP_
#define GUFO_KERNELS_ROCM_GEMM_PREFILL_FP16_HPP_
#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/core/quant/exl3/prefill_gemm.hpp"
#include "src/kernels/rocm/gemm/half_fragments.hpp"
namespace gufo::hip {
template<core::GgmlType... Extra, class Launch>
bool DispatchHalfWeights(core::GgmlType type, Launch launch) {
  using enum core::GgmlType;
  return [&]<core::GgmlType... Types>() {
    return ((type == Types && (launch.template operator()<Types>(), true)) ||
            ...);
  }.template operator()<kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, Extra...>();
}
/// The register-token instance (paired gate/up and wide projections) holds
/// fragment-major token tiles in K64 stages: k % 64 == 0.
inline constexpr std::size_t kHalfTokenFragmentK = 64;
/// Shape rule for the register-token instance of an unpaired projection:
/// at least 6144 weight rows and at most 8192 inner, K64-aligned. Below or
/// past that the LDS-fed instance reading the same fragments is as fast or
/// faster (KNOWHOW "C07").
constexpr bool HalfRegisterTokens(std::size_t m, std::size_t k) {
  return m >= 6144 && k <= 8192 && k % kHalfTokenFragmentK == 0;
}
template<class Launch>
bool DispatchDualHalfGate(core::GgmlType gate_type, core::GgmlType up_type,
                          Launch launch) {
  using core::GgmlType;
  using enum GgmlType;
  if (gate_type == up_type)
    return DispatchHalfWeights(gate_type, launch);
  // Only qualified mixed pairs share the input with independent decoders.
  const auto pair = [&]<GgmlType Gate, GgmlType Up>() {
    if (gate_type != Gate || up_type != Up)
      return false;
    launch.template operator()<Gate, Up>();
    return true;
  };
  return pair.template operator()<kQ4_K, kQ5_K>() ||
         pair.template operator()<kIQ4_XS, kQ5_K>() ||
         pair.template operator()<kQ4_K, kIQ4_XS>() ||
         pair.template operator()<kIQ4_XS, kQ4_K>() ||
         pair.template operator()<kQ6_K, kQ5_K>() ||
         pair.template operator()<kIQ4_XS, kQ3_K>() ||
         pair.template operator()<kQ3_K, kIQ4_XS>() ||
         pair.template operator()<kIQ4_NL, kIQ4_XS>() ||
         pair.template operator()<kIQ4_NL, kQ5_K>() ||
         pair.template operator()<kQ5_K, kIQ4_NL>();
}
inline bool SupportsDualHalfGate(core::GgmlType gate, core::GgmlType up,
                                 std::size_t k) {
  return k % kHalfTokenFragmentK == 0 &&
         DispatchDualHalfGate(gate, up,
                              []<core::GgmlType, core::GgmlType...>() {});
}
}  // namespace gufo::hip
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
namespace gufo::hip {
/// UnquantizedF16Gemm's split rule: fewer than kF16SplitMaxBlocks / 2 output
/// tiles of kF16SplitTile squared split K into at most kF16SplitMaxBlocks
/// blocks in all, so their partial sums fit kF16SplitPartialFloats.
inline constexpr std::size_t kF16SplitMaxBlocks = 80, kF16SplitTile = 64;
inline constexpr std::size_t kF16SplitPartialFloats =
    kF16SplitMaxBlocks * kF16SplitTile * kF16SplitTile;
/// Only passes of at most this many rows (two 64-row token tiles) split K:
/// a row's projection depends on whether its pass is this short, so a pass
/// that must keep a longer pass's row arithmetic keeps more rows.
inline constexpr std::size_t kF16SplitMaxRows = 2 * 64;
/// Deep-K, few-tile shapes split K over `split_partials`
/// (kF16SplitPartialFloats, private to the stream) and add the slices in
/// slice order, so a call's bits never depend on block scheduling. Without
/// that scratch the unsplit kernel runs.
bool UnquantizedF16Gemm(const void* w, const __half* x, float* y,
                        std::size_t rows, std::size_t m, std::size_t k,
                        hipStream_t stream, float* split_partials,
                        std::size_t input_stride = 0,
                        std::size_t output_stride = 0);
// The half buffers contain IEEE FP16, not BF16. Callers reuse the existing
// scratch allocations after their BF16 contents are no longer live.
void LaunchFloatToFp16(const float* input, void* output, std::size_t elements,
                       hipStream_t stream);
/// FP32 [rows][k] as FP16 fragment-major rows (HalfFragmentBytes), k % 16 == 0.
void LaunchFloatToHalfFragments(const float* input, void* output,
                                std::size_t rows, std::size_t k,
                                hipStream_t stream);
// silu(gate) * up of `elements` FP32 values as FP16 (an adapted FFN's
// gate and up rows, kept apart for their LoRA deltas). Same per-element
// arithmetic as LaunchBatchedSwiGLURotateFp16 before its rotation.
void LaunchBatchedSwiGLUFp16(const float* gate, const float* up, void* output,
                             std::size_t elements, hipStream_t stream);
// Optional residual and sum_out preserve the FP32 residual link; sum_out may
// alias input. The normalization reduction matches LaunchBatchedRMSNorm.
// The FP16 output must be disjoint from the FP32 inputs and weights.
void LaunchBatchedRMSNormFp16(const float* input, const float* residual,
                              const float* weight, float* sum_out, void* output,
                              std::size_t batch, std::size_t dim, float eps,
                              hipStream_t stream,
                              const std::uint32_t* signs = nullptr,
                              HalfLayout layout = HalfLayout::kRowMajor);
// Packed GGUF weights are scaled in FP32, rounded to FP16 inside the kernel,
// then multiplied by FP16 activations with FP32 accumulation in K16 order.
// K must be divisible by 256 for K-quant weights. FP16 inputs and FP16
// outputs are in `layout`; FP32 outputs and the FP32 gate are row-major.
void LaunchBatchedQuantGEMMFp16(core::GgmlType type, const void* weights,
                                const void* input, float* output,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream,
                                HalfLayout layout = HalfLayout::kRowMajor);
// Fuses the up projection and SwiGLU. gate is FP32; output is FP16 and must
// not alias input. Its storage may reuse the otherwise dead FP32 up buffer.
void LaunchBatchedQuantGEMMSwiGLUFp16(
    core::GgmlType type, const void* weights, const void* input,
    const float* gate, void* output, std::size_t batch, std::size_t m,
    std::size_t k, hipStream_t stream,
    HalfLayout layout = HalfLayout::kRowMajor);
// Adds the completed FP32 dot product to residual in place. Input and residual
// must not alias; accumulation starts at zero, as in the standalone GEMM.
void LaunchBatchedQuantGEMMResidualFp16(
    core::GgmlType type, const void* weights, const void* input,
    float* residual, std::size_t batch, std::size_t m, std::size_t k,
    hipStream_t stream, HalfLayout layout = HalfLayout::kRowMajor);
// Qualified gate/up weight pairs share a kernel that emits FP16 SwiGLU
// directly. Returns false without launching for pairs or k that
// SupportsDualHalfGate rejects or an m that is not a HalfFragmentWidth. Input
// and output are fragment-major (HalfFragmentBytes); the output may reuse the
// dead FP32 up allocation.
bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    core::GgmlType gate_type, core::GgmlType up_type, const void* gate_weights,
    const void* up_weights, const void* input, void* output, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream);
/// SiLU(gate) * up, rotated, then rounded to FP16 [batch, k] in `layout` (the
/// half prefill ffn_down input).
void LaunchBatchedSwiGLURotateFp16(const float* gate, const float* up,
                                   void* out_fp16, std::size_t batch,
                                   std::size_t k, const std::uint32_t* signs,
                                   hipStream_t stream = nullptr,
                                   HalfLayout layout = HalfLayout::kRowMajor);

}  // namespace gufo::hip
#endif
#endif
