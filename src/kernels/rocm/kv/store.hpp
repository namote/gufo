#pragma once
#include <hip/hip_fp16.h>

#include "src/core/hip/kv_block_table.hpp"
#include "src/kernels/rocm/attention/rope.hpp"
namespace gufo::hip {
void WritePagedKv(const float* k, const float* v, float* kc, float* vc,
                  void* kh, void* vh, KvBlockTable table, unsigned layer,
                  unsigned start, const unsigned* device_pos, unsigned rows,
                  unsigned capacity, unsigned heads, unsigned width,
                  hipStream_t stream);

void ConvertKvPrefix(const float* k, const float* v, void* kh, void* vh,
                     KvBlockTable table, unsigned layer, unsigned rows,
                     unsigned capacity, unsigned heads, unsigned width,
                     hipStream_t stream);
void NormalizeRotaryQK(float* q, float* k, const float* q_gamma,
                       const float* k_gamma, const unsigned* position,
                       unsigned rows, unsigned heads, unsigned kv_heads,
                       unsigned width, float theta, float eps,
                       hipStream_t stream);
void WriteRopeRingKv(const float* k, const float* v, const float* k_gamma,
                     __half* kc, __half* vc, unsigned k_stride,
                     unsigned v_stride, unsigned start, unsigned capacity,
                     unsigned rows, unsigned kv_heads, unsigned width,
                     float theta, float eps, hipStream_t stream);
/// Fuses per-head Q/K RMSNorm, RoPE, and the KV-cache write for a single decode
/// token into one launch (opt-c010-qk-rope-kv). Writes the normed+roped Q into
/// q_out and the normed+roped K into k_out, and K/V into every non-null cache
/// representation supplied by the caller.
void LaunchFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    std::uint32_t layer_idx, const std::uint32_t* d_pos,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps = 1e-6F,
    hipStream_t stream = nullptr, const attention::DeviceRope* rope = nullptr);

/// Batched fuse of per-head Q/K RMSNorm, RoPE, and the KV-cache write across B
/// tokens into one launch (opt-c010-qk-rope-kv). Writes the normed+roped Q into
/// q_out and the normed+roped K into k_out, and K/V into every non-null cache
/// representation supplied by the caller.
void LaunchBatchedFusedQKNormRoPEKvWrite(
    const float* q, const float* k, const float* v, const float* q_weight,
    const float* k_weight, float* q_out, float* k_out, float* k_cache,
    float* v_cache, void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    std::uint32_t layer_idx, std::uint32_t start_pos, std::size_t batch_size,
    std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary_dim, float rope_theta, float eps = 1e-6F,
    hipStream_t stream = nullptr, const attention::DeviceRope* rope = nullptr);

}  // namespace gufo::hip

namespace gufo::hip::kv {
/// Stores f32 rows into the f16 cache at positions start_pos + t:
/// cache[(start_pos + t)][row_dim].
void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream, const std::uint32_t* kv_blocks = nullptr);
void StoreHalfRows(const float* k, const float* v, __half* kc, __half* vc,
                   unsigned rows, unsigned width, const unsigned* start_pos,
                   hipStream_t stream, const unsigned* blocks);
}  // namespace gufo::hip::kv
