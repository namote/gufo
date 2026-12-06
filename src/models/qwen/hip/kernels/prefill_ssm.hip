#include "src/kernels/rocm/gemm/row_group.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
namespace gufo::hip {
void LaunchBatchedFusedSSMInputProjections(
    const void* qkv_w, bool qkv_is_bf16, const void* gate_w, bool gate_is_bf16,
    const void* alpha_w, bool alpha_is_bf16, const void* beta_w,
    bool beta_is_bf16, const float* X, float* qkv_out, float* gate_out,
    float* alpha_out, float* beta_out, std::size_t batch_size,
    std::size_t hidden_size, std::size_t qkv_size, std::size_t inner_size,
    std::size_t time_step_rank, hipStream_t stream) {
  const std::size_t total_rows = qkv_size + inner_size + (2 * time_step_rank);
  const auto type = [](bool bf16) {
    return bf16 ? core::GgmlType::kBF16 : core::GgmlType::kF32;
  };
  const gemm::RowGroup<4> group{
      {{qkv_w, type(qkv_is_bf16), qkv_out, qkv_size},
       {gate_w, type(gate_is_bf16), gate_out, inner_size},
       {alpha_w, type(alpha_is_bf16), alpha_out, time_step_rank},
       {beta_w, type(beta_is_bf16), beta_out, time_step_rank}},
      X};
  gemm::LaunchRowMap(group, batch_size, total_rows, hidden_size, stream);
}
}  // namespace gufo::hip
