#ifndef GUFO_MODELS_QWEN_HIP_OPS_SSM_HPP_
#define GUFO_MODELS_QWEN_HIP_OPS_SSM_HPP_

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/recurrent/ssm.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

namespace gufo::hip {

using QwenRecurrentStateIo = RecurrentStateIo;
using QwenBatchSequence = RecurrentSequence;

/// Computes Fused SSM Input Projections (QKV, Gate, Alpha, Beta) in a single
/// kernel
void LaunchFusedSSMInputProjections(
    const void* qkv_w, core::GgmlType qkv_type, const void* gate_w,
    core::GgmlType gate_type, const void* alpha_w, core::GgmlType alpha_type,
    const void* beta_w, core::GgmlType beta_type, const float* x,
    float* qkv_out, float* gate_out, float* alpha_out, float* beta_out,
    std::size_t hidden_size, std::size_t qkv_size, std::size_t inner_size,
    std::size_t time_step_rank, hipStream_t stream = nullptr);

/// Batched Fused SSM Input Projections across B tokens
void LaunchBatchedFusedSSMInputProjections(
    const void* qkv_w, bool qkv_is_bf16, const void* gate_w, bool gate_is_bf16,
    const void* alpha_w, bool alpha_is_bf16, const void* beta_w,
    bool beta_is_bf16, const float* X, float* qkv_out, float* gate_out,
    float* alpha_out, float* beta_out, std::size_t batch_size,
    std::size_t hidden_size, std::size_t qkv_size, std::size_t inner_size,
    std::size_t time_step_rank, hipStream_t stream = nullptr);

}  // namespace gufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_MODELS_QWEN_HIP_OPS_SSM_HPP_
