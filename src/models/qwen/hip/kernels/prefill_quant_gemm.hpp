#ifndef GUFO_MODELS_QWEN_HIP_KERNELS_PREFILL_QUANT_GEMM_HPP_
#define GUFO_MODELS_QWEN_HIP_KERNELS_PREFILL_QUANT_GEMM_HPP_
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime.h>

#include <cstddef>

#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/w8a8/blocked_gemm.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/kernels/small_batch_gemm.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace gufo::hip {

namespace detail {
[[nodiscard]] bool TryLaunchQuantPrefillWave64(core::GgmlType type,
                                               const void* w, const void* x,
                                               float* y, std::size_t batch,
                                               std::size_t m, std::size_t k,
                                               hipStream_t stream);
}  // namespace detail

}  // namespace gufo::hip
#endif
#endif
