// Masked causal prefill attention on the WMMA matrix cores for 16 query
// heads over two KV heads (Qwen4-35B-A3B): the 16-head instance of the shared
// body (../wmma_attention.hpp), in its own unit so only models whose route
// policy takes route::WmmaPrefill::kHeads16 load its code object.

#include "src/models/qwen4exp/kernels/rocm/wmma_attention.hpp"

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/qwen4/kernels.hpp"

namespace gufo::models::qwen4exp::rocm::qwen4 {

bool WmmaCausalAttention16(const float* q, const float* gate,
                           const __half* k_cache, const __half* v_cache,
                           const std::uint32_t* mask, std::uint32_t mask_words,
                           float* out, std::uint32_t n_tokens,
                           std::uint32_t start_pos, std::uint32_t heads,
                           std::uint32_t kv_heads, std::uint32_t d,
                           std::uint32_t ratio, hipStream_t stream,
                           bool last_only, const std::uint32_t* kv_blocks,
                           const KvarnReadView* kvarn,
                           std::uint32_t gate_stride) {
  return wmma_attention::LaunchWmmaCausalAttention<
      16, route::WmmaPrefill::kHeads16>(
      q, gate, k_cache, v_cache, mask, mask_words, out, n_tokens, start_pos,
      heads, kv_heads, d, ratio, stream, last_only, kv_blocks, kvarn,
      gate_stride);
}

// Loaded at executor creation (code_objects.hpp) when the route takes it.
const CodeObjectAnchor kCodeObject{wmma_attention::WmmaCausalAttentionKernel<
                                       16, wmma_attention::kWmmaQueryRows,
                                       wmma_attention::kWmmaKeys, false, 0>,
                                   CodeObjectUse::kWmmaPrefillHeads16};

}  // namespace gufo::models::qwen4exp::rocm::qwen4
