#include "src/kernels/rocm/gemm/row_group.hpp"
#include "src/models/qwen/hip/ops.hpp"
namespace gufo::hip {
void LaunchFusedQKVProjections(const void* q_w, core::GgmlType q_type,
                               const void* k_w, core::GgmlType k_type,
                               const void* v_w, core::GgmlType v_type,
                               const float* x, float* q_out, float* k_out,
                               float* v_out, std::size_t q_dim,
                               std::size_t kv_dim, std::size_t hidden_size,
                               hipStream_t stream) {
  const std::size_t total_rows = q_dim + (2 * kv_dim);
  const gemm::RowGroup<3> group{{{q_w, q_type, q_out, q_dim},
                                 {k_w, k_type, k_out, kv_dim},
                                 {v_w, v_type, v_out, kv_dim}},
                                x};
  gemm::LaunchRowMap(group, 1, total_rows, hidden_size, stream);
}
}  // namespace gufo::hip
