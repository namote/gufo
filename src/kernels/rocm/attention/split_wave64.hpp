#ifndef GUFO_KERNELS_ROCM_ATTENTION_KERNELS_ATTENTION_DECODE_VERIFY_WAVE64_HPP_
#define GUFO_KERNELS_ROCM_ATTENTION_KERNELS_ATTENTION_DECODE_VERIFY_WAVE64_HPP_

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/core/hip/kv_block_table.hpp"

namespace gufo::hip::detail {

using hip::KvBlockTable;

// Split-K fp16 attention partials for verification rows > 1, packaged as
// three wave64 per pair of KV heads. Requires num_heads == 6 * num_kv_heads,
// an even num_kv_heads and head_dim 256. Writes the scratch layout of
// DecodeSplitKAttentionHalfPartialsKernel<true, 16> with the same
// per-head arithmetic, so DecodeSplitKAttentionReduceKernel follows.
void LaunchVerifySplitKAttentionHalfPartialsWave64(
    const float* q, const __half* k_cache, const __half* v_cache,
    KvBlockTable kv_table, float* scratch, std::uint32_t layer_idx,
    std::uint32_t start_pos, unsigned rows, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads, std::uint32_t splits,
    hipStream_t stream);

}  // namespace gufo::hip::detail
#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // GUFO_KERNELS_ROCM_ATTENTION_KERNELS_ATTENTION_DECODE_VERIFY_WAVE64_HPP_
