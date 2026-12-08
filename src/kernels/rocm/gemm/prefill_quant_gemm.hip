#if defined(ENGINE_ENABLE_HIP)
#include <stdexcept>

#include "src/core/hip/detail/hadamard.hpp"
#include "src/kernels/rocm/activation/tiled.hpp"
#include "src/kernels/rocm/gemm/prefill_formats.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/kernels/rocm/ggml/prefill.hpp"
#include "src/kernels/rocm/ggml/projection.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/kernels/rocm/rotation/ops.hpp"
#include "src/kernels/rocm/w8a8/gemm.hpp"
#include "src/kernels/rocm/w8a8/quantize.hpp"

namespace gufo::hip {

void LaunchQuantizeActivationQ8_1(const void* bf16_x, void* q8_1_out,
                                  std::size_t batch, std::size_t k,
                                  hipStream_t stream) {
  w8a8::QuantizeTiled<w8a8::Layout::kInlineWithSum>(
      static_cast<const hip_bfloat16*>(bf16_x), q8_1_out, batch, k, stream);
}

bool IsFusedRMSNormQuantizeQ8_1Supported(std::size_t dim) noexcept {
  // The normed row is staged in LDS, so the row has to fit the 32 KiB a block
  // can hold alongside the reduction scratch, and the quantizer needs whole
  // 32-element blocks.
  return dim != 0 && (dim % 32) == 0 && (dim * sizeof(float)) <= 32768;
}

void LaunchBatchedFusedRMSNormQuantizeQ8_1(
    const float* x, const float* residual, const float* weight, float* sum_out,
    void* q8_1_out, std::size_t batch_size, std::size_t dim, float eps,
    hipStream_t stream) {
  norm::RmsRows<true>(x, dim, weight, nullptr, dim, dim, batch_size, eps,
                      stream, nullptr, nullptr, 1, nullptr, residual,
                      residual ? sum_out : nullptr, q8_1_out);
}

void LaunchBatchedFusedRMSNormRotateQuantizeQ8_1(
    const float* x, const float* residual, const float* weight, float* sum_out,
    void* q8_1_out, std::size_t batch_size, std::size_t dim, float eps,
    const std::uint32_t* signs, hipStream_t stream) {
  norm::RmsRows<true>(x, dim, weight, nullptr, dim, dim, batch_size, eps,
                      stream, nullptr, nullptr, 1, signs, residual,
                      residual ? sum_out : nullptr, q8_1_out);
}

void LaunchQuantizeActivationQ8_1FromFp32(const float* fp32_x, void* q8_1_out,
                                          std::size_t batch, std::size_t k,
                                          hipStream_t stream) {
  w8a8::QuantizeTiled<w8a8::Layout::kInlineWithSum>(fp32_x, q8_1_out, batch, k,
                                                    stream);
}

void LaunchBatchedFusedSwiGLUQuantizeQ8_1(const float* gate, const float* up,
                                          void* q8_1_out, std::size_t batch,
                                          std::size_t k, hipStream_t stream) {
  activation::SwiGluTiled<true>(gate, up, q8_1_out, batch, k, stream);
}

void LaunchBatchedFusedSwiGLURotateQuantizeQ8_1(
    const float* gate, const float* up, void* q8_1_out, std::size_t batch,
    std::size_t k, const std::uint32_t* signs, hipStream_t stream) {
  activation::SwiGluRotatedTiled(gate, up, q8_1_out, batch, k, signs, stream);
}

std::size_t QuantizedActivationBytes(std::size_t batch, std::size_t k) {
  return Q8ActTiledBytes(batch, k) + Q8ActSumBytes(batch, k);
}

void LaunchBatchedQuantGEMMPreQuantized(core::GgmlType type, const void* w,
                                        const void* q8_1_x, float* y,
                                        std::size_t batch, std::size_t m,
                                        std::size_t k, hipStream_t stream) {
  ggml::PrefillTiled(type, w, q8_1_x, y, batch, m, k, stream);
}

void LaunchBatchedDualQuantGEMMPreQuantized(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, float* y_up, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  // The fused 16-row dual kernel shared one activation stage between the two
  // weight matrices, which mattered when a block owned only 16 rows. With the
  // 128-row blocked macro tile the activation panel is already cheap, and two
  // blocked launches measured faster than a blocked dual (23.0 vs 24.4 ms for
  // the FFN shape at batch 2048) because the dual doubles LDS and halves
  // occupancy. See opt-c163-blocked-dual in
  // docs/models/qwen3.8-27b/BENCHMARKS.md.
  LaunchBatchedQuantGEMMPreQuantized(type, w_gate, q8_1_x, y_gate, batch, m, k,
                                     stream);
  LaunchBatchedQuantGEMMPreQuantized(type, w_up, q8_1_x, y_up, batch, m, k,
                                     stream);
}

bool FitsFusedSwiGluGemmEpilogue(std::size_t batch, std::size_t m,
                                 std::size_t q8_out_bytes) noexcept {
  return w8a8::SwiGluTiledShape(batch, m) &&
         Q8ActTiledBytes(batch, m) + Q8ActSumBytes(batch, m) <= q8_out_bytes;
}

bool IsFusedSwiGluGemmEpilogueSupported(core::GgmlType type, std::size_t batch,
                                        std::size_t m,
                                        std::size_t q8_out_bytes) noexcept {
  return detail::SupportsTiledSwiGluWeights(type, 0) &&
         FitsFusedSwiGluGemmEpilogue(batch, m, q8_out_bytes);
}

void LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
    core::GgmlType type, const void* w_gate, const void* w_up,
    const void* q8_1_x, float* y_gate, void* q8_1_out, std::size_t batch,
    std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0) {
    return;
  }
  LaunchBatchedQuantGEMMPreQuantized(type, w_gate, q8_1_x, y_gate, batch, m, k,
                                     stream);
  w8a8::SwiGluTiledGemm(w_up, q8_1_x, y_gate, q8_1_out, batch, m, k, stream);
}

void LaunchBatchedQuantGEMMBf16(core::GgmlType type, const void* w,
                                const void* x, float* y, std::size_t n,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (!ggml::ProjectRows(type, w, static_cast<const hip_bfloat16*>(x), y, n, m,
                         k, k, m, stream))
    throw std::invalid_argument("unsupported GGML BF16 projection");
}
void LaunchBatchedQuantGEMMFp32(core::GgmlType type, const void* w,
                                const float* x, float* y, std::size_t n,
                                std::size_t m, std::size_t k,
                                hipStream_t stream) {
  if (!ggml::ProjectRows(type, w, x, y, n, m, k, k, m, stream))
    throw std::invalid_argument("unsupported GGML F32 projection");
}
void LaunchQ8KBlockGEMV(const void* w, core::GgmlType type, const float* x,
                        float* y, std::size_t m, std::size_t k,
                        hipStream_t stream) {
  LaunchBatchedQuantGEMMFp32(type, w, x, y, 1, m, k, stream);
}
}  // namespace gufo::hip
#endif
