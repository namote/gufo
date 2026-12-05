// The dense F16 WMMA GEMM (DenseF16GEMMKernel) at the Qwen4-35B-A3B widths:
// the stacked QKV projection with head norm and RoPE for 16 query heads, the
// SSM projection with its convolution over 8192 channels, the HC up
// projection with its mixer in 32-row-tile groups, and the strided SSM output
// projection in four-row-tile groups.
//
// Imported from upstream gufo
// src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp@816c2f8a
// (DenseF16GEMMKernel's attention and conv epilogues, AttentionF16Gemm,
// HcMixF16Gemm, DenseF16Gemm's strided route and DenseF16SsmGemm). Upstream
// made the epilogues' head count and conv channels run-time values of its
// one kernel; here they are template parameters of the shared body
// (../dense_gemm.hpp), instantiated in this unit with the Qwen4 values
// (kQueryHeads 16, so 32 query/gate tiles and 4,096-wide rows; kConvChannels
// 8192). The launchers add upstream's Qwen4 tile orders: HC up with all 32
// row tiles of a token tile in launch order (kRowGroup 32) and the SSM
// output projection's four row tiles (kRowGroup 4).
// HIP kernels follow the layouts and operator formulas in reference.cpp.

#include "src/models/qwen4exp/kernels/rocm/dense_gemm.hpp"

#include "src/models/qwen4exp/kernels/rocm/code_objects.hpp"
#include "src/models/qwen4exp/kernels/rocm/kernels_internal.hpp"
#include "src/models/qwen4exp/kernels/rocm/qwen4/kernels.hpp"
#include "src/models/qwen4exp/route_policy.hpp"

namespace gufo::models::qwen4exp::rocm::qwen4 {

/// Query heads of the stacked QKV projection and its [query | gate] tiles.
constexpr unsigned kQueryHeads =
    route::QkvEpilogueDims(route::QkvEpilogue::kHeads16).heads;
constexpr unsigned kGatedTiles = 2 * kQueryHeads;
/// Convolved q|k|v channels of the SSM projection.
constexpr std::uint32_t kConvChannels =
    route::SsmConvChannels(route::SsmConv::kQwen4);
static_assert(kQueryHeads == 16 && kConvChannels == 8192);

using dense_gemm::AttentionProjectionOutput;
using dense_gemm::kSsmProjectionTileTokens;
using dense_gemm::SsmConvBoundaryKernel;

bool AttentionF16Gemm16(const void* weights, const __half* input,
                        const float* q_gamma, const float* k_gamma,
                        float* query, float* gate, __half* keys, __half* values,
                        std::uint32_t n_tokens, const std::uint32_t* position,
                        float theta, float eps, hipStream_t stream,
                        const qwen::vision::DeviceRope* rope,
                        const YarnRope& yarn, const std::uint32_t* kv_blocks,
                        std::uint32_t heads, std::uint32_t kv_heads,
                        std::uint32_t hidden) {
  if (n_tokens == 0 || weights == nullptr || input == nullptr ||
      q_gamma == nullptr || k_gamma == nullptr || query == nullptr ||
      gate == nullptr || keys == nullptr || values == nullptr ||
      position == nullptr)
    return false;
  // The epilogue's tile roles (32 query/gate tiles, two key, two value).
  if (route::AttentionQkvEpilogueKernel(2 * (heads + kv_heads) * 256, hidden,
                                        heads, kv_heads, 256,
                                        64) != route::QkvEpilogue::kHeads16)
    return false;
  const AttentionProjectionOutput output{q_gamma, k_gamma, query,    gate,
                                         keys,    values,  position, kv_blocks,
                                         theta,   eps,     rope,     yarn};
  // One 256-row tile per query, gate, key or value head (36), four row tiles
  // per token tile in launch order, one K block per LDS stage: the
  // Flash-Next tile plan (../dense_gemm.hip.cpp AttentionF16Gemm).
  constexpr unsigned kRowTiles = kGatedTiles + 4;
  constexpr std::size_t kRows = std::size_t{kRowTiles} * 256;
  if (yarn.enabled != 0) {
    hipLaunchKernelGGL(
        (dense_gemm::DenseF16GEMMKernel<
            256, 128, 1, 8, 1, 4, false, false, true, false, false, false, true,
            WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
        dim3((n_tokens + 127) / 128, kRowTiles), dim3(kThreads), 0, stream,
        weights, input, nullptr, n_tokens, kRows, hidden, nullptr, nullptr,
        nullptr, nullptr, nullptr, output);
    return true;
  }
  hipLaunchKernelGGL(
      (dense_gemm::DenseF16GEMMKernel<
          256, 128, 1, 8, 1, 4, false, false, true, false, false, false, false,
          WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
      dim3((n_tokens + 127) / 128, kRowTiles), dim3(kThreads), 0, stream,
      weights, input, nullptr, n_tokens, kRows, hidden, nullptr, nullptr,
      nullptr, nullptr, nullptr, output);
  return true;
}

bool HcMixF16Gemm32(const void* up, const __half* low_rank, const __half* xn,
                    const float* inject_w, float* mixed, __half* mixed_half,
                    void* mixed_q8, float* inject, std::uint32_t n_tokens,
                    std::uint32_t hidden, std::uint32_t rank,
                    hipStream_t stream) {
  if (n_tokens < 96 ||
      route::HcFusedProjectionKernel(4, hidden, rank) !=
          route::HcProjection::kRowGroup32 ||
      up == nullptr || low_rank == nullptr || xn == nullptr ||
      (mixed == nullptr && mixed_half == nullptr && mixed_q8 == nullptr) ||
      (inject_w != nullptr && inject == nullptr)) {
    return false;
  }
  // All 32 row tiles of a token tile in launch order share its activation
  // tile. Only the launch order differs from the eight-tile groups.
  const dim3 grid((n_tokens + 127) / 128, 4 * hidden / 256);
  hipLaunchKernelGGL(
      (dense_gemm::DenseF16GEMMKernel<
          256, 128, 1, 4, 2, 32, true, false, false, false, false, false, false,
          WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
      grid, dim3(kThreads), 0, stream, up, low_rank, mixed, n_tokens,
      4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (inject_w != nullptr) {
    HcMixInjectF16(xn, inject_w, inject, n_tokens, hidden, stream);
  }
  return true;
}

bool SsmOutF16Gemm(const void* w, const __half* x, float* out,
                   std::size_t batch, std::size_t m, std::size_t k,
                   hipStream_t stream, std::size_t input_stride) {
  // The strided F16 rows GatedDeltaNet writes for at least 1024 tokens.
  if (batch < 1024 || k % 32 != 0 ||
      route::SsmOutF16Kernel(static_cast<std::uint32_t>(m),
                             static_cast<std::uint32_t>(k)) !=
          route::SsmOutF16::kRowGroup4 ||
      input_stride < k || input_stride % 8 != 0)
    return false;
  // Four row tiles per token tile in launch order share each activation
  // tile's read (Flash-Next: five).
  hipLaunchKernelGGL(
      (dense_gemm::DenseF16GEMMKernel<
          256, 128, 2, 8, 1, 4, false, false, false, false, false, true, false,
          WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
      dim3((batch + 127) / 128, (m + 255) / 256), dim3(kThreads), 0, stream, w,
      x, out, batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
      AttentionProjectionOutput{}, 0, input_stride);
  return true;
}

bool DenseF16SsmGemm8192(const void* w, const __half* x, const float* conv_w,
                         const float* history, float* qkvz, float* convolved,
                         std::uint32_t n_tokens, std::uint32_t m,
                         std::uint32_t k, std::uint32_t channels,
                         std::uint32_t kernel, hipStream_t stream,
                         std::uint32_t checkpoint_tokens, hipStream_t z_stream,
                         hipEvent_t z_start) {
  if (n_tokens == 0 ||
      route::SsmFusedConvKernel(m, k, channels) != route::SsmConv::kQwen4 ||
      kernel != kSsmConvTaps) {
    return false;
  }
  // Row-tile pairs per token tile in launch order, as for Flash-Next.
  const unsigned token_tiles = (n_tokens + 127) / 128;
  const unsigned qkv_tiles = z_stream != nullptr ? channels / 256 : m / 256;
  hipLaunchKernelGGL(
      (dense_gemm::DenseF16GEMMKernel<
          256, 128, 2, 8, 1, 2, false, true, false, false, false, false, false,
          WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
      dim3(token_tiles, qkv_tiles), dim3(kThreads), 0, stream, w, x, qkvz,
      n_tokens, m, k, nullptr, nullptr, nullptr, conv_w, convolved,
      AttentionProjectionOutput{}, checkpoint_tokens);
  if (z_stream != nullptr) {
    // Start after the QKV tiles: both GEMMs are compute bound, the
    // recurrence that follows them is not. If the fork cannot be ordered,
    // the Z tiles stay on `stream`.
    if (hipEventRecord(z_start, stream) != hipSuccess ||
        hipStreamWaitEvent(z_stream, z_start, 0) != hipSuccess)
      z_stream = stream;
    hipLaunchKernelGGL(
        (dense_gemm::DenseF16GEMMKernel<
            256, 128, 2, 8, 1, 2, false, true, false, false, false, false,
            false, WeightType::kF16, false, false, kQueryHeads, kConvChannels>),
        dim3(token_tiles, m / 256 - qkv_tiles), dim3(kThreads), 0, z_stream, w,
        x, qkvz, n_tokens, m, k, nullptr, nullptr, nullptr, conv_w, convolved,
        AttentionProjectionOutput{}, checkpoint_tokens, 0, qkv_tiles);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(Blocks(channels / 4), (n_tokens + kSsmProjectionTileTokens - 1) /
                                     kSsmProjectionTileTokens),
      dim3(kThreads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}

// Loaded at executor creation (code_objects.hpp).
const CodeObjectAnchor kCodeObject{SsmConvBoundaryKernel,
                                   CodeObjectUse::kDenseGemmQwen4};

}  // namespace gufo::models::qwen4exp::rocm::qwen4
