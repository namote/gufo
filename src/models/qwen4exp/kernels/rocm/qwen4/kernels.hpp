#ifndef GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_QWEN4_KERNELS_HPP_
#define GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_QWEN4_KERNELS_HPP_

// Launchers of the Qwen4-35B-A3B profile kernels in this directory (see
// README.md). Each takes the same arguments as the shared launcher of the
// same operation in ../kernels.hpp, so the executor picks one or the other
// from a route_policy.hpp decision; each returns false, launching nothing,
// for a shape its kernel is not written for.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/qwen4exp/kernels/rocm/kernels.hpp"

namespace gufo::models::qwen4exp::rocm::qwen4 {

/// WmmaCausalAttention (../kernels.hpp) for 16 x 256 query heads over two KV
/// heads, ratio 4: the same contract, the same 262,144-token union-mask
/// limit, and the same four-query packing of the sparse window.
bool WmmaCausalAttention16(
    const float* q, const float* gate, const __half* k_cache,
    const __half* v_cache, const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, std::uint32_t n_tokens, std::uint32_t start_pos,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, hipStream_t stream, bool last_only = false,
    const std::uint32_t* kv_blocks = nullptr,
    const KvarnReadView* kvarn = nullptr, std::uint32_t gate_stride = 0);

/// RoutedF16Gemm's 128-token down route (../kernels.hpp, tile_rows 128) for
/// Q5_K weights: F16 rows in and out, k % 256 == 0. Each row keeps
/// RoutedF16Gemm's Q5_K values at 16 and 48 rows (the same F16 weights and
/// K16 product chain).
bool RoutedDownQ5KF16Gemm(const void* w, const __half* x,
                          const std::int32_t* tiles, std::uint32_t n_tiles,
                          const std::int32_t* pad_bounds,
                          const std::int32_t* rows_in,
                          const std::int32_t* rows_out, __half* out,
                          std::size_t m, std::size_t k, hipStream_t stream);

}  // namespace gufo::models::qwen4exp::rocm::qwen4

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_QWEN4_KERNELS_HPP_
