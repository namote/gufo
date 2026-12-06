#include "src/kernels/rocm/gemm/row_group.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
namespace gufo::hip {
void LaunchFusedSSMInputProjections(
    const void* qkv_w, core::GgmlType qkv_type, const void* gate_w,
    core::GgmlType gate_type, const void* alpha_w, core::GgmlType alpha_type,
    const void* beta_w, core::GgmlType beta_type, const float* x,
    float* qkv_out, float* gate_out, float* alpha_out, float* beta_out,
    std::size_t hidden_size, std::size_t qkv_size, std::size_t inner_size,
    std::size_t time_step_rank, hipStream_t stream) {
  const std::size_t total_rows = qkv_size + inner_size + (2 * time_step_rank);
  const gemm::RowGroup<4> group{
      {{qkv_w, qkv_type, qkv_out, qkv_size},
       {gate_w, gate_type, gate_out, inner_size},
       {alpha_w, alpha_type, alpha_out, time_step_rank},
       {beta_w, beta_type, beta_out, time_step_rank}},
      x};
  gemm::LaunchRowMap(group, 1, total_rows, hidden_size, stream);
}
}  // namespace gufo::hip
