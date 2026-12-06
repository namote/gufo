#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#if defined(__HIPCC__)
#include "src/kernels/rocm/quant/quant_ops.hpp"
#endif

namespace gufo::hip {
/// Direct (unquantized activation) Q8_0 projection. Leading dimensions count
/// elements.
void LaunchQ8BlockGemm(const void* weights, const float* x, float* y,
                       std::size_t batch, std::size_t m, std::size_t k,
                       std::size_t ldx, std::size_t ldy, hipStream_t stream);
void LaunchQ8BlockGemm(const void* weights, const hip_bfloat16* x, float* y,
                       std::size_t batch, std::size_t m, std::size_t k,
                       std::size_t ldx, std::size_t ldy, hipStream_t stream);

/// Indexed Q8_0 projections for sorted pairs grouped by expert.
void LaunchIndexedQ8BlockGemm(const void* weights, const float* x, float* y,
                              int experts, int m, int k, int ldx, int ldy,
                              int gather_div, const int* sorted,
                              const int* offsets, const float* expert_scale,
                              hipStream_t stream);

/// Q8_K uses one F32 scale for 256 codes per row block.
template<class Input>
void LaunchQ8KGemm(const void* weights, const Input* x, float* y,
                   std::size_t batch, std::size_t m, std::size_t k,
                   hipStream_t stream);

namespace detail {
[[nodiscard]] bool TryLaunchQ8SmallBatchWave64(const void* w, const float* x,
                                               float* y, std::size_t batch,
                                               std::size_t m, std::size_t k,
                                               hipStream_t stream,
                                               std::size_t groups = 1);
}
}  // namespace gufo::hip
