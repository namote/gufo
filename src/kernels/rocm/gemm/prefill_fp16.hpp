#ifndef GUFO_KERNELS_ROCM_GEMM_PREFILL_FP16_HPP_
#define GUFO_KERNELS_ROCM_GEMM_PREFILL_FP16_HPP_
#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/exl3/prefill_gemm.hpp"
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>
namespace gufo::hip {
// The half buffers contain IEEE FP16, not BF16. Callers reuse the existing
// scratch allocations after their BF16 contents are no longer live.
void LaunchFloatToFp16(const float* input, void* output, std::size_t elements,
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
                              hipStream_t stream);
// Packed GGUF weights are scaled in FP32, rounded to FP16 inside the kernel,
// then multiplied by FP16 activations with FP32 accumulation in K16 order.
// K must be divisible by 256 for K-quant weights.
void LaunchBatchedQuantGEMMFp16(core::GgmlType type, const void* weights,
                                const void* input, float* output,
                                std::size_t batch, std::size_t m, std::size_t k,
                                hipStream_t stream);
// Fuses the up projection and SwiGLU. gate is FP32; output is FP16 and must
// not alias input. Its storage may reuse the otherwise dead FP32 up buffer.
void LaunchBatchedQuantGEMMSwiGLUFp16(core::GgmlType type, const void* weights,
                                      const void* input, const float* gate,
                                      void* output, std::size_t batch,
                                      std::size_t m, std::size_t k,
                                      hipStream_t stream);
// Adds the completed FP32 dot product to residual in place. Input and residual
// must not alias; accumulation starts at zero, as in the standalone GEMM.
void LaunchBatchedQuantGEMMResidualFp16(core::GgmlType type,
                                        const void* weights, const void* input,
                                        float* residual, std::size_t batch,
                                        std::size_t m, std::size_t k,
                                        hipStream_t stream);
// Qualified gate/up weight pairs share a kernel that emits FP16 SwiGLU
// directly. Returns false without launching for other pairs.
// All buffers are disjoint; the output may reuse the dead FP32 up allocation.
bool TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
    core::GgmlType gate_type, core::GgmlType up_type, const void* gate_weights,
    const void* up_weights, const void* input, void* output, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream);
/// LaunchBatchedRMSNormFp16 (no residual) with the row rotated before the
/// FP16 conversion.
void LaunchBatchedRMSNormRotatedFp16(const float* x, const float* weight,
                                     void* out, std::size_t batch,
                                     std::size_t dim, float eps,
                                     const std::uint32_t* signs,
                                     hipStream_t stream = nullptr);

/// SiLU(gate) * up, rotated, then rounded to FP16 [batch, k] (the half
/// prefill ffn_down input).
void LaunchBatchedSwiGLURotateFp16(const float* gate, const float* up,
                                   void* out_fp16, std::size_t batch,
                                   std::size_t k, const std::uint32_t* signs,
                                   hipStream_t stream = nullptr);

}  // namespace gufo::hip
#endif
#endif
