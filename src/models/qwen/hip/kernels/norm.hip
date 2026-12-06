#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/elementwise/rows.hpp"
#include "src/kernels/rocm/norm/rows.hpp"
#include "src/models/qwen/hip/ops/hadamard.hpp"
#include "src/models/qwen/hip/ops/norm_residual.hpp"

namespace gufo::hip {
void LaunchRMSNorm(const float* x, const float* weight, float* out,
                   std::size_t dim, float eps, hipStream_t stream) {
  norm::RmsRows(x, dim, weight, out, dim, dim, 1, eps, stream);
}

void LaunchRMSNormRotated(const float* x, const float* weight, float* out,
                          std::size_t dim, float eps,
                          const std::uint32_t* signs, hipStream_t stream) {
  norm::RmsRows(x, dim, weight, out, dim, dim, 1, eps, stream, nullptr, nullptr,
                1, signs);
}

void LaunchPerHeadRMSNorm(const float* x, const float* weight, float* out,
                          std::uint32_t num_heads, std::uint32_t head_dim,
                          float eps, hipStream_t stream) {
  norm::RmsRows(x, head_dim, weight, out, head_dim, head_dim, num_heads, eps,
                stream);
}

void LaunchBatchedRMSNorm(const float* x, const float* weight, float* out,
                          void* out_bf16, std::size_t batch_size,
                          std::size_t dim, float eps, hipStream_t stream) {
  norm::RmsRows(x, dim, weight, out, dim, dim, batch_size, eps, stream, nullptr,
                static_cast<hip_bfloat16*>(out_bf16));
}

void LaunchBatchedRMSNormRotated(const float* x, const float* weight,
                                 float* out, void* out_bf16,
                                 std::size_t batch_size, std::size_t dim,
                                 float eps, const std::uint32_t* signs,
                                 hipStream_t stream) {
  norm::RmsRows(x, dim, weight, out, dim, dim, batch_size, eps, stream, nullptr,
                static_cast<hip_bfloat16*>(out_bf16), 1, signs);
}

void LaunchBatchedPerHeadRMSNorm(const float* x, const float* weight,
                                 float* out, std::size_t batch_size,
                                 std::uint32_t num_heads,
                                 std::uint32_t head_dim, float eps,
                                 hipStream_t stream) {
  norm::RmsRows(x, head_dim, weight, out, head_dim, head_dim,
                batch_size * num_heads, eps, stream);
}

void LaunchResidualAdd(const float* a, const float* b, float* out,
                       std::size_t dim, hipStream_t stream) {
  elementwise::Add(a, b, out, dim, stream);
}

void LaunchBatchedResidualAdd(const float* a, const float* b, float* out,
                              std::size_t batch_size, std::size_t dim,
                              hipStream_t stream) {
  elementwise::Add(a, b, out, batch_size * dim, stream);
}

}  // namespace gufo::hip
#endif
