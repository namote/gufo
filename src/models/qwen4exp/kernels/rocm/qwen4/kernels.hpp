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

/// AttentionF16Gemm (../kernels.hpp) for 16 query heads: the stacked Q8_0
/// [q|gate|k|v] projection (Qwen4: [9216, 2048]) with head norm and RoPE
/// (route::QkvEpilogue::kHeads16; K any multiple of 32). Same contract and
/// rounding.
bool AttentionF16Gemm16(const void* weights, const __half* input,
                        const float* q_gamma, const float* k_gamma,
                        float* query, float* gate, __half* keys, __half* values,
                        std::uint32_t n_tokens, const std::uint32_t* position,
                        float theta, float eps, hipStream_t stream,
                        const qwen::vision::DeviceRope* rope,
                        const YarnRope& yarn, const std::uint32_t* kv_blocks,
                        std::uint32_t heads, std::uint32_t kv_heads,
                        std::uint32_t hidden);

/// HcMixF16Gemm (../kernels.hpp) in groups of 32 row tiles of a token tile
/// in launch order (route::HcProjection::kRowGroup32; Qwen4-35B-A3B's 32
/// tiles at hidden 2048). The launch order is the only difference: outputs
/// are identical.
bool HcMixF16Gemm32(const void* up, const __half* low_rank, const __half* xn,
                    const float* inject_w, float* mixed, __half* mixed_half,
                    void* mixed_q8, float* inject, std::uint32_t n_tokens,
                    std::uint32_t hidden, std::uint32_t rank,
                    hipStream_t stream);

/// The SSM output projection (Qwen4: [2048, 4096]) over padded F16 rows
/// (`input_stride` elements apart, a multiple of 8 and at least k) for at
/// least 1024 tokens: DenseF16Gemm's strided route with four row tiles per
/// token tile (route::SsmOutF16::kRowGroup4). Same values as the plain tile.
bool SsmOutF16Gemm(const void* w, const __half* x, float* out,
                   std::size_t batch, std::size_t m, std::size_t k,
                   hipStream_t stream, std::size_t input_stride);

/// DenseF16SsmGemm (../kernels.hpp) over 8192 conv channels (Qwen4:
/// [12288 = 8192 qkv + 4096 z, 2048]; route::SsmConv::kQwen4).
bool DenseF16SsmGemm8192(const void* w, const __half* x, const float* conv_w,
                         const float* history, float* qkvz, float* convolved,
                         std::uint32_t n_tokens, std::uint32_t m,
                         std::uint32_t k, std::uint32_t channels,
                         std::uint32_t kernel, hipStream_t stream,
                         std::uint32_t checkpoint_tokens, hipStream_t z_stream,
                         hipEvent_t z_start);

}  // namespace gufo::models::qwen4exp::rocm::qwen4

#endif  // GUFO_MODELS_QWEN4EXP_KERNELS_ROCM_QWEN4_KERNELS_HPP_
