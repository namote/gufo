#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/kernels/rocm/gemm/fp32_projection.hpp"
#include "src/kernels/rocm/ggml/decode.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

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

__global__ void FloatToBfloat16Kernel(const float* __restrict__ in,
                                      hip_bfloat16* __restrict__ out,
                                      std::size_t num_elements) {
  const std::size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x;
  if (idx < num_elements) {
    out[idx] = hip_bfloat16(in[idx]);
  }
}

void LaunchFloatToBfloat16(const float* in, void* out, std::size_t num_elements,
                           hipStream_t stream) {
  if (num_elements == 0) {
    return;
  }
  const unsigned int block_size = 256;
  const unsigned int num_blocks =
      static_cast<unsigned int>((num_elements + block_size - 1) / block_size);
  FloatToBfloat16Kernel<<<num_blocks, block_size, 0, stream>>>(
      in, static_cast<hip_bfloat16*>(out), num_elements);
}

}  // namespace gufo::hip
#endif
