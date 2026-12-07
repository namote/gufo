#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/attention/selected.hpp"
#include "src/families/qwen/vision/token_ops.hpp"

namespace gufo::hip {
void LaunchUnpackQG(const float* qg_interleaved, float* q_out, float* gate_out,
                    std::uint32_t num_heads, std::uint32_t head_dim,
                    hipStream_t stream) {
  LaunchBatchedUnpackQG(qg_interleaved, q_out, gate_out, 1, num_heads, head_dim,
                        stream);
}

void LaunchBatchedUnpackQG(const float* qg_interleaved, float* q_out,
                           float* gate_out, std::size_t batch_size,
                           std::uint32_t num_heads, std::uint32_t head_dim,
                           hipStream_t stream) {
  attention::UnpackQGate(qg_interleaved, 2 * std::size_t(num_heads) * head_dim,
                         q_out, gate_out, nullptr, nullptr, batch_size,
                         num_heads, head_dim, 0, stream);
}

}  // namespace gufo::hip
#endif
