#pragma once

#include "src/kernels/rocm/gemm/projection_ops.hpp"
#include "src/models/qwen/gemm_route.hpp"

#if defined(ENGINE_ENABLE_HIP)
namespace gufo::hip {

/// Computes Matrix-Vector Multiplication: y = A * x
/// Supports both F32 and BF16 weights A
void LaunchGEMV(
    const void* A, core::GgmlType a_type, const float* x, float* y,
    std::size_t M, std::size_t K, hipStream_t stream = nullptr,
    models::qwen::QwenGemmMode mode = models::qwen::QwenGemmMode::kHipDecode);

}  // namespace gufo::hip
#endif
