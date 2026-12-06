#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/hip/kv_block_table.hpp"
namespace gufo::hip {
namespace attention {
[[nodiscard]] bool LaunchDenseRows(const float* q, const float* gate,
                                   unsigned gate_stride, const __half* k,
                                   const __half* v, KvBlockTable pages,
                                   float* out, unsigned pos, unsigned rows,
                                   unsigned heads, unsigned kv_heads,
                                   unsigned first_query, hipStream_t stream);
void PrepareDenseRows();
}  // namespace attention
void WritePagedKv(const float* k, const float* v, float* kc, float* vc,
                  void* kh, void* vh, KvBlockTable table, unsigned layer,
                  unsigned start, const unsigned* device_pos, unsigned rows,
                  unsigned capacity, unsigned heads, unsigned width,
                  hipStream_t stream);

/// Computes Grouped-Query Softmax Attention with KV-cache and optional gating
/// on GPU. Production supplies canonical FP16 K/V; the independent validation
/// fallback supplies FP32 K/V. Tests may supply both representations. When
/// skip_kv_write is true the selected KV cache is assumed already written
/// (e.g. by the fused QK norm+RoPE kernel, opt-c010-qk-rope-kv).
void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16,
                     KvBlockTable kv_table, float* out_context,
                     std::uint32_t layer_idx, std::uint32_t pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream = nullptr,
                     float* split_k_scratch = nullptr,
                     bool skip_kv_write = false);

/// Runs consecutive verification queries with scalar decode arithmetic.
/// The selected KV cache must already contain all rows. Each row sees only
/// its causal prefix. Scratch for batch_size rows batches split-K too; a
/// smaller span retains the scalar split-K fallback. Without scratch,
/// supported GQA heads use bounded online attention at every causal depth.
void LaunchCausalDecodeAttention(
    const float* q, const float* gate, float* k_cache, float* v_cache,
    void* k_cache_f16, void* v_cache_f16, KvBlockTable kv_table,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context, std::uint32_t num_heads,
    std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, std::span<float> split_k_scratch = {});

/// Computes Grouped-Query Softmax Attention reading position from device memory
void LaunchAttention(const float* q, const float* k, const float* v,
                     const float* gate, float* k_cache, float* v_cache,
                     void* k_cache_f16, void* v_cache_f16,
                     KvBlockTable kv_table, float* out_context,
                     std::uint32_t layer_idx, const std::uint32_t* d_pos,
                     std::uint32_t max_context, std::uint32_t num_heads,
                     std::uint32_t num_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream = nullptr, bool skip_kv_write = false);

/// Batched Causal Attention for B tokens with KV Cache. When skip_kv_write is
/// true the KV cache is assumed already written by the fused prefill kernel
/// (opt-c010-qk-rope-kv). When out_context_bf16 is non-null the context is also
/// written as BF16, which saves the caller a conversion launch when the next
/// projection consumes BF16. Score rows exceeding the gfx1151 LDS budget
/// use bounded online attention for supported 256-element GQA heads.
void LaunchBatchedAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    KvBlockTable kv_table, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, bool skip_kv_write = false,
    void* out_context_bf16 = nullptr);
/// Per-query causal GQA using paged FP16 keys and values.
/// Returns false when the cache shape is unsupported.
/// `lse_out`, when non-null, makes this one half of a split attention: the
/// kernel starts at `key_begin`, writes the partial log-sum-exp per
/// [head, token], and leaves the SiLU gate to the merge step. `skip_kv_write`
/// suppresses the KV-cache pack/sync when another half already did it.
[[nodiscard]] bool LaunchBatchedAttentionTile(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    KvBlockTable kv_table, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, float* lse_out = nullptr,
    std::uint32_t key_begin = 0, bool skip_kv_write = false);

/// Masked prefill attention on the WMMA matrix cores.
/// Same contract as LaunchBatchedAttentionTile: it
/// packs the FP16 K/V cache unless `skip_kv_write`, masks keys in
/// [`key_begin`, min(context_end, query position]), and emits the partial
/// log-sum-exp into `lse_out` (suppressing the gate) when that is non-null.
/// Optional workspace spans hold temporary KV layouts and must not alias live
/// inputs, outputs or each other. Heads reuse the workspace in bounded groups
/// when the full layout does not fit. Persistent KV storage is unchanged.
/// first_query skips output tiles only; all KV rows are still written. It
/// must be a multiple of 32 below batch_size. Skipped output/LSE rows are
/// untouched, and retained rows use the full call's original arithmetic.
/// Returns false when the shape is unsupported, so the caller can fall back.
[[nodiscard]] bool LaunchPagedWmmaAttention(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    KvBlockTable kv_table, float* out_context, std::uint32_t layer_idx,
    std::uint32_t start_pos, std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t head_dim,
    hipStream_t stream = nullptr, float* lse_out = nullptr,
    std::uint32_t key_begin = 0, bool skip_kv_write = false,
    std::span<float> packed_k_workspace = {},
    std::span<float> packed_v_workspace = {}, std::size_t first_query = 0);

}  // namespace gufo::hip
#endif
