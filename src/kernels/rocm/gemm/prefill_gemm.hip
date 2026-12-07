#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/kernels/rocm/gemm/projection_ops.hpp"

namespace gufo::hip {

void LaunchBatchedGEMM(const void* A, bool is_bf16, const float* X, float* Y,
                       std::size_t batch, std::size_t m, std::size_t k,
                       hipStream_t stream) {
  gemm::ProjectFp32(is_bf16 ? core::GgmlType::kBF16 : core::GgmlType::kF32, A,
                    X, Y, batch, m, k, stream);
}
void LaunchExactBf16GEMMFp32SmallBatch(const void* A, const float* X, float* Y,
                                       std::size_t batch, std::size_t m,
                                       std::size_t k, hipStream_t stream) {
  gemm::ProjectFp32(core::GgmlType::kBF16, A, X, Y, batch, m, k, stream);
}

void LaunchFloatToBfloat16(const float* in, void* out, std::size_t num_elements,
                           hipStream_t stream) {
  elementwise::Convert(in, static_cast<hip_bfloat16*>(out), num_elements,
                       stream);
}

}  // namespace gufo::hip
#endif
