#if defined(ENGINE_ENABLE_HIP)
#include "src/kernels/rocm/attention/rotate_heads.hpp"
#include "src/families/qwen/vision/token_ops.hpp"

namespace gufo::hip {
void LaunchRoPE(float* q, float* k, std::uint32_t num_heads,
                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                std::uint32_t rotary_dim, std::uint32_t pos, float rope_theta,
                hipStream_t stream,
                const models::qwen::vision::DeviceRope* rope) {
  attention::RotateHeads(q, k, 1, num_heads, num_kv_heads, head_dim, rotary_dim,
                         pos, nullptr, rope_theta, stream, rope);
}
void LaunchRoPE(float* q, float* k, std::uint32_t num_heads,
                std::uint32_t num_kv_heads, std::uint32_t head_dim,
                std::uint32_t rotary_dim, const std::uint32_t* d_pos,
                float rope_theta, hipStream_t stream,
                const models::qwen::vision::DeviceRope* rope) {
  attention::RotateHeads(q, k, 1, num_heads, num_kv_heads, head_dim, rotary_dim,
                         0, d_pos, rope_theta, stream, rope);
}
void LaunchBatchedRoPE(float* q, float* k, std::size_t batch_size,
                       std::uint32_t num_heads, std::uint32_t num_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rotary_dim,
                       std::uint32_t start_pos, float rope_theta,
                       hipStream_t stream,
                       const models::qwen::vision::DeviceRope* rope) {
  attention::RotateHeads(q, k, batch_size, num_heads, num_kv_heads, head_dim,
                         rotary_dim, start_pos, nullptr, rope_theta, stream,
                         rope);
}

}  // namespace gufo::hip
#endif
