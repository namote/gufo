#ifndef GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_

// Which shape-specialized kernel routes a size profile may take. Several HIP
// kernels were written and qualified for the Flash-Next dimensions only (a
// fixed hidden size, HC rank, head count or tensor shape in the kernel body).
// Each predicate below is the exact dimension test the code applied before
// this header existed, so Flash-Next takes the same route in every case; for
// any other dimensions the specialized route is off and the generic route
// that already runs the same operation (named per predicate) takes over.
// A route is enabled for another profile only after its kernel has been read
// and qualified for those dimensions; keep the constants here equal to the
// ones in the kernels (static_asserts in the .hip.cpp files check it).
// Pure host code: no HIP, so the CPU test can cover every decision.
//
// Two kinds of decision, and where each is taken:
//
// * Config-level: the answer depends on the Config only. RoutePolicyFor
//   evaluates them once; Executor::Create stores the result and call sites
//   read Executor::routes():
//     fused_hc_mixer       executor_hc.cpp (one-launch decode HC mixer)
//     hc_projection        executor_hc.cpp (wide prefill HC pair)
//     wmma_prefill         executor_attention.cpp (which WMMA prefill kernel)
//     wmma_context_limit   executor_attention.cpp (last-query masks),
//                          engine.cpp (checkpoint split at the WMMA limit)
//     wide_batch           executor_batch.cpp (WideBatchChunk's rule)
// * Shape-level: the predicate takes the actual tensor rows/cols, token or
//   batch count of one launch, so it stays a call at the launch site:
//     DenseF16WideTile, RowTilesDivide   dense_gemm.hip.cpp
//     HcDownTiles                        small_gemm/w8a8.hip.cpp
//     HcDownF16Tiles, HcMixRowGroup32    w8a8.hip.cpp, qwen4/dense_gemm
//     HcDownDeepF16                      executor_hc.cpp, executor_batch.cpp
//     HcDownSiluQ8                       executor_hc.cpp
//     HcDownMmqSpecial, WideBatchChunk   executor_batch.cpp
//     AttentionQkvEpilogue(Kernel)       executor_attention.cpp,
//                                        dense_gemm.hip.cpp
//     SsmFusedConv(Kernel)               executor_gdn.cpp, dense_gemm.hip.cpp
//     SsmOutHalf, SsmOutF16Kernel        executor_gdn.cpp
//     W8A8Wave64OutProjection            w8a8.hip.cpp W8A8Gemm
//     RoutedWmmaDown                     executor_moe.cpp (WMMA experts)
//     BlasLtOwnsHiddenK                  blaslt.cpp
//   RoutePolicy also records the value each takes on the tensors the loader
//   binds for the Config (tests and logging). RoutedDownByExpert is not called:
//   the mmq kernels test K == 640 / 512 themselves (vendored code), and it
//   records that condition here.
//
// Profile-level facts (precision, MTP costs, kernels qualified) are not
// routes: they live in profiles.hpp.

#include <array>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen4exp/config.hpp"

namespace gufo::models::qwen4exp::route {

/// Flash-Next dimensions the specialized kernels are written for.
inline constexpr std::uint32_t kHiddenFlash = 2560;
inline constexpr std::uint32_t kRankFlash = 320;
inline constexpr std::uint32_t kHcDimFlash = 4 * kHiddenFlash;  // 10240
inline constexpr std::uint32_t kQueryHeadsFlash = 24;
inline constexpr std::uint32_t kKvHeadsFlash = 2;
inline constexpr std::uint32_t kHeadDimFlash = 256;
inline constexpr std::uint32_t kRotaryFlash = 64;
inline constexpr std::uint32_t kQkvRowsFlash = 13312;  // (2*24 + 2*2) * 256
inline constexpr std::uint32_t kSsmInRowsFlash = 16384;
inline constexpr std::uint32_t kSsmChannelsFlash = 10240;
inline constexpr std::uint32_t kSsmValueDimFlash = 6144;
inline constexpr std::uint32_t kExpertFfFlash = 640;
/// Qwen4-35B-A3B dimensions of the kernels under kernels/rocm/qwen4/.
inline constexpr std::uint32_t kHiddenQwen4 = 2048;
inline constexpr std::uint32_t kRankQwen4 = 256;
inline constexpr std::uint32_t kHcDimQwen4 = 4 * kHiddenQwen4;  // 8192
inline constexpr std::uint32_t kQueryHeadsQwen4 = 16;
inline constexpr std::uint32_t kQkvRowsQwen4 = 9216;  // (2*16 + 2*2) * 256
inline constexpr std::uint32_t kSsmInRowsQwen4 = 12288;
inline constexpr std::uint32_t kSsmChannelsQwen4 = 8192;
inline constexpr std::uint32_t kSsmValueDimQwen4 = 4096;
inline constexpr std::uint32_t kExpertFfQwen4 = 512;
/// WmmaCausalAttentionKernel's union mask: 2048 words of 32 blocks of four
/// tokens (attention.hip.cpp kWmmaMaxMaskWords).
inline constexpr std::uint32_t kWmmaMaskTokens = 2048U * 32U * 4U;  // 262144

/// DenseF16Gemm's tile plan for a wide (>= 96 token) projection over more
/// than 512 rows. Anything not named is `kGeneric`: the plain 256x128 tile
/// with one row group, correct for every m and k with k % 32 == 0.
enum class DenseF16Tile : std::uint8_t {
  kGeneric,
  kHcUpGrouped8,       ///< m 10240, k 320: eight row tiles per token tile
  kOutProjGrouped5,    ///< m 2560, k 6144: five row tiles (also strided input)
  kSsmQkvTile,         ///< m 16384 or 13312, k 2560: BK 2, eight row waves
  kSharedDownGrouped2  ///< any other m 2560: pairs of row tiles
};

/// Row tiles of 256 rows divide into groups of `group` exactly. The grouped
/// raster order (DenseF16GEMMKernel, kRowGroup) assigns tiles by
/// `row_tile / group` and has no remainder handling.
[[nodiscard]] constexpr bool RowTilesDivide(std::uint64_t m,
                                            std::uint32_t group) noexcept {
  return group != 0 && m != 0 && m % 256 == 0 && (m / 256) % group == 0;
}

/// Old chain (dense_gemm.hip.cpp DenseF16Gemm, HcUpF16Gemm):
///   m == 10240 && k == 320 && batch >= 1024          -> kRowGroup 8
///   batch >= 1024 && m == 2560 && k == 6144          -> kRowGroup 5
///   batch >= 1024 && (m == 16384 || m == 13312) && k == 2560 -> BK 2 tile
///   batch >= 1024 && m == 2560                       -> kRowGroup 2
/// The divisibility terms are true for every shape named there; they only
/// keep a group from ever meeting a tile count it does not divide.
[[nodiscard]] constexpr DenseF16Tile DenseF16WideTile(
    std::uint64_t m, std::uint64_t k, std::uint64_t batch) noexcept {
  if (m == 10240 && k == 320 && batch >= 1024 && RowTilesDivide(m, 8))
    return DenseF16Tile::kHcUpGrouped8;
  if (batch >= 1024 && m == 2560 && k == 6144 && RowTilesDivide(m, 5))
    return DenseF16Tile::kOutProjGrouped5;
  if (batch >= 1024 && (m == 16384 || m == 13312) && k == 2560)
    return DenseF16Tile::kSsmQkvTile;
  if (batch >= 1024 && m == 2560 && RowTilesDivide(m, 2))
    return DenseF16Tile::kSharedDownGrouped2;
  return DenseF16Tile::kGeneric;
}

/// The one-launch decode HC mixer, one kernel per geometry (each hard-codes
/// its hidden size, rank and lane mapping).
enum class FusedHcMixerKernel : std::uint8_t {
  kNone,  ///< HcCombineQ8_1 plus the separate HC projections
  /// hc.hip.cpp HcMixQ8FusedKernel: hidden 2560, rank 320 (a rank row of ten
  /// Q8_0 blocks mapped onto lanes as 8 + 2)
  kHidden2560Rank320,
  /// qwen4/hc_mix_fused.hip.cpp HcMixQ8FusedQwen4Kernel: hidden 2048, rank
  /// 256 (eight blocks, one per four lanes)
  kHidden2048Rank256,
};

[[nodiscard]] constexpr FusedHcMixerKernel FusedHcMixer(
    std::uint32_t hc_count, std::uint32_t hidden, std::uint32_t rank) noexcept {
  if (hc_count != 4)
    return FusedHcMixerKernel::kNone;
  if (hidden == kHiddenFlash && rank == kRankFlash)
    return FusedHcMixerKernel::kHidden2560Rank320;
  if (hidden == kHiddenQwen4 && rank == kRankQwen4)
    return FusedHcMixerKernel::kHidden2048Rank256;
  return FusedHcMixerKernel::kNone;
}

/// Wide prefill HC projection pair HcDownF16Gemm + HcMixF16Gemm (fixed
/// 320 x 10240 down tiles and 2560/320 mixer epilogue). Fallback: W8A8Gemm
/// down, Dense up, HcMixEpilogueVec4F16.
[[nodiscard]] constexpr bool HcFusedProjection(std::uint32_t hc_count,
                                               std::uint32_t hidden,
                                               std::uint32_t rank) noexcept {
  return hc_count == 4 && hidden == kHiddenFlash && rank == kRankFlash;
}

/// The wide prefill HC projection pair by geometry. Both take HcDownF16Gemm
/// (w8a8.hip.cpp, HcDownF16Tiles) for the down projection; the up projection
/// and mixer are HcMixF16Gemm (dense_gemm.hip.cpp, eight-row-tile groups) for
/// kRowGroup8 and qwen4/dense_gemm.hip.cpp HcMixF16Gemm32 (all 32 row tiles
/// of a token tile in launch order) for kRowGroup32. Fallback for kNone:
/// W8A8Gemm down, Dense up, HcMixEpilogueVec4F16.
enum class HcProjection : std::uint8_t { kNone, kRowGroup8, kRowGroup32 };

/// HcMixF16Gemm32's geometry: Qwen4's 2048 x rank 256 (32 row tiles of the
/// 8192-row up projection).
[[nodiscard]] constexpr bool HcMixRowGroup32(std::uint32_t hidden,
                                             std::uint32_t rank) noexcept {
  return hidden == kHiddenQwen4 && rank == kRankQwen4 &&
         RowTilesDivide(4 * hidden, 32);
}

[[nodiscard]] constexpr HcProjection HcFusedProjectionKernel(
    std::uint32_t hc_count, std::uint32_t hidden, std::uint32_t rank) noexcept {
  if (HcFusedProjection(hc_count, hidden, rank))
    return HcProjection::kRowGroup8;
  if (hc_count == 4 && HcMixRowGroup32(hidden, rank))
    return HcProjection::kRowGroup32;
  return HcProjection::kNone;
}

/// HcDownF16Tiles: the shapes HcDownF16Gemm (w8a8.hip.cpp) launches, whole
/// 64-row tiles of a W8A8 tile shape written for any rank: Flash-Next
/// 320 x 10240 and Qwen4 256 x 8192 (upstream
/// src/models/qwen4_35b_a3b/kernels/rocm/kernels.hip.cpp@816c2f8a).
[[nodiscard]] constexpr bool HcDownF16Tiles(std::uint32_t rows,
                                            std::uint32_t cols) noexcept {
  return (rows == kRankFlash && cols == kHcDimFlash) ||
         (rows == kRankQwen4 && cols == kHcDimQwen4);
}

/// HcDownTiles: the decode kernels written for exactly 320 rows over K 10240
/// (HcDownSiluF16, HcDownSiluQ8, the mmq HC down).
[[nodiscard]] constexpr bool HcDownTiles(std::uint32_t rows,
                                         std::uint32_t cols) noexcept {
  return rows == kRankFlash && cols == kHcDimFlash;
}

/// F16 down + SiLU deep-step GEMV (small_gemm.hip.cpp HcDownSiluF16, steps
/// sized for K 10240) and the EXL3 batch variant. Fallback: SmallGemmStable
/// at the actual shape, then SiluScale (HcDownSiluF16 does it itself),
/// or DenseBatch.
[[nodiscard]] constexpr bool HcDownDeepF16(std::uint32_t hc_count,
                                           std::uint32_t rank,
                                           std::uint32_t down_rows,
                                           std::uint32_t down_cols) noexcept {
  return hc_count == 4 && rank == kRankFlash &&
         HcDownTiles(down_rows, down_cols);
}

/// Decode HC down + SiLU + Q8_1 in one launch (w8a8.hip.cpp
/// HcDownSiluQ8Kernel: 320 rows, K 10240). Fallback: Dense down, then
/// SiluScaleQ8_1.
[[nodiscard]] constexpr bool HcDownSiluQ8(std::uint32_t hc_count,
                                          std::uint32_t rank,
                                          std::uint32_t down_rows,
                                          std::uint32_t down_cols) noexcept {
  return hc_count == 4 && rank == kRankFlash &&
         HcDownTiles(down_rows, down_cols);
}

/// mmq 320 x 10240 HC down kernels and their wide-N argument exception
/// (qfn_mmq.hip.cpp qfn_q8_hc_down_kernel). Fallback: eight-row chunks of
/// the generic Q8_0 vector/matrix route, valid for every M >= 1, K % 32 == 0.
[[nodiscard]] constexpr bool HcDownMmqSpecial(std::uint32_t rows,
                                              std::uint32_t cols) noexcept {
  return HcDownTiles(rows, cols);
}

/// Which Q8_0 batch projections (executor_batch.cpp DenseBatch) take the
/// 32-row integer matrix tiles instead of eight-row vector chunks.
enum class WideBatch : std::uint8_t {
  /// Only the shapes tuned for Flash-Next: K 2560 with at least 1024 rows,
  /// and the 320 x 10240 HC down projection.
  kFlashNextShapes,
  /// Every matrix of at least 256 rows (upstream gufo
  /// qwen4_35b_a3b/kernels/rocm/batch.cpp@816c2f8a DenseBatch): the eight-row
  /// launches re-read the weights once per eight rows, which made the MTP
  /// block's catch-up over a Qwen4 prompt 2553 launches.
  kTallMatrices,
};

/// Hidden 2048 (Qwen4) takes upstream's rule; anything else keeps the
/// Flash-Next shape list.
[[nodiscard]] constexpr WideBatch WideBatchRule(std::uint32_t hidden) noexcept {
  return hidden == kHiddenQwen4 ? WideBatch::kTallMatrices
                                : WideBatch::kFlashNextShapes;
}

/// Rows of a Q8_0 batch projection chunk (executor_batch.cpp DenseBatch):
/// 32 (48 for a 33..48 row batch of a matrix with K = hidden and at least
/// 8192 rows) where `rule` takes the matrix tiles, else `decode_rows`. Every
/// value is a legal chunk for M >= 256, so the generic value is correct
/// everywhere.
[[nodiscard]] constexpr std::uint32_t WideBatchChunk(
    WideBatch rule, std::uint32_t hidden, std::uint32_t w_rows,
    std::uint32_t w_cols, std::uint32_t batch_rows,
    std::uint32_t decode_rows) noexcept {
  bool tiles = false;
  switch (rule) {
    case WideBatch::kFlashNextShapes:
      tiles = (w_cols == kHiddenFlash && w_rows >= 1024) ||
              (w_cols == kRankFlash && w_rows == kHcDimFlash);
      break;
    case WideBatch::kTallMatrices:
      tiles = w_rows >= 256;
      break;
  }
  if (!tiles)
    return decode_rows;
  return w_cols == hidden && w_rows >= 8192 && batch_rows > 32 &&
                 batch_rows <= 48
             ? 48U
             : 32U;
}

/// AttentionF16Gemm: stacked Q8_0 [q|gate|k|v] projection with the head norm
/// and RoPE epilogue; the kernel hard-codes 24 query heads (52 tiles of 256
/// rows: 48 q/gate, 2 key, 2 value), two KV heads, 256 dims, K 2560.
/// Fallback: Dense + PrepareAttention (or UnpackQGate).
[[nodiscard]] constexpr bool AttentionQkvEpilogue(
    std::uint32_t rows, std::uint32_t cols, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary) noexcept {
  return rows == kQkvRowsFlash && cols == kHiddenFlash &&
         heads == kQueryHeadsFlash && kv_heads == kKvHeadsFlash &&
         head_dim == kHeadDimFlash && rotary == kRotaryFlash;
}

/// The fused QKV projection kernel by geometry: kHeads24 AttentionF16Gemm
/// (dense_gemm.hip.cpp, AttentionQkvEpilogue), kHeads16
/// qwen4/dense_gemm.hip.cpp AttentionF16Gemm16 (36 tiles: 32 q/gate, 2 key,
/// 2 value; K 2048). Fallback for kNone: Dense + PrepareAttention.
enum class QkvEpilogue : std::uint8_t { kNone, kHeads24, kHeads16 };

[[nodiscard]] constexpr QkvEpilogue AttentionQkvEpilogueKernel(
    std::uint32_t rows, std::uint32_t cols, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary) noexcept {
  if (AttentionQkvEpilogue(rows, cols, heads, kv_heads, head_dim, rotary))
    return QkvEpilogue::kHeads24;
  if (rows == kQkvRowsQwen4 && cols == kHiddenQwen4 &&
      heads == kQueryHeadsQwen4 && kv_heads == kKvHeadsFlash &&
      head_dim == kHeadDimFlash && rotary == kRotaryFlash)
    return QkvEpilogue::kHeads16;
  return QkvEpilogue::kNone;
}

/// DenseF16SsmGemm: stacked qkv|z projection with the fused causal
/// convolution; the epilogue hard-codes 10240 conv channels (kSsmConv).
/// Fallback: Dense + the separate SsmConv kernels.
[[nodiscard]] constexpr bool SsmFusedConv(std::uint64_t m, std::uint64_t k,
                                          std::uint64_t channels) noexcept {
  return m == kSsmInRowsFlash && k == kHiddenFlash &&
         channels == kSsmChannelsFlash;
}

/// The fused SSM projection kernel by geometry: kFlash DenseF16SsmGemm
/// (dense_gemm.hip.cpp, SsmFusedConv), kQwen4 qwen4/dense_gemm.hip.cpp
/// DenseF16SsmGemm8192 (12288 = 8192 conv + 4096 z rows, K 2048). Fallback
/// for kNone: Dense + the separate SsmConv kernels.
enum class SsmConv : std::uint8_t { kNone, kFlash, kQwen4 };

[[nodiscard]] constexpr SsmConv SsmFusedConvKernel(
    std::uint64_t m, std::uint64_t k, std::uint64_t channels) noexcept {
  if (SsmFusedConv(m, k, channels))
    return SsmConv::kFlash;
  if (m == kSsmInRowsQwen4 && k == kHiddenQwen4 &&
      channels == kSsmChannelsQwen4)
    return SsmConv::kQwen4;
  return SsmConv::kNone;
}

/// SSM output projection through the padded-row F16 GEMM (kRowGroup 5).
/// Fallback: W8A8Gemm over the tiled Q8 activations.
[[nodiscard]] constexpr bool SsmOutHalf(std::uint32_t rows,
                                        std::uint32_t cols) noexcept {
  return rows == kHiddenFlash && cols == kSsmValueDimFlash;
}

/// The SSM output projection over F16 rows by geometry (executor_gdn.cpp:
/// GatedDeltaNet writes F16 rows, padded for 1024 tokens or more).
/// kRowGroup5: DenseF16Gemm (Flash-Next 2560 x 6144, SsmOutHalf; five row
/// tiles per token tile on padded rows). kRowGroup4: Qwen4 2048 x 4096,
/// qwen4/dense_gemm.hip.cpp SsmOutF16Gemm on padded rows (four row tiles),
/// DenseF16Gemm's plain tile below 1024 tokens. Fallback for kNone:
/// W8A8Gemm over the tiled Q8 activations.
enum class SsmOutF16 : std::uint8_t { kNone, kRowGroup5, kRowGroup4 };

[[nodiscard]] constexpr SsmOutF16 SsmOutF16Kernel(std::uint32_t rows,
                                                  std::uint32_t cols) noexcept {
  if (SsmOutHalf(rows, cols))
    return SsmOutF16::kRowGroup5;
  if (rows == kHiddenQwen4 && cols == kSsmValueDimQwen4 &&
      RowTilesDivide(rows, 4))
    return SsmOutF16::kRowGroup4;
  return SsmOutF16::kNone;
}

/// Native wave64 W8A8 output projection (w8a8.hip.cpp W8A8Gemm). Fallback:
/// the generic blocked WMMA tiles of the same function.
[[nodiscard]] constexpr bool W8A8Wave64OutProjection(std::uint64_t batch,
                                                     std::uint64_t m,
                                                     std::uint64_t k) noexcept {
  return batch >= 1024 && m == kHiddenFlash && k == kSsmValueDimFlash;
}

/// The WMMA prefill attention kernel for a head geometry. Both kernels pack
/// the query heads of one KV head over two KV heads of 256 dims at ratio 4:
/// kHeads24 attention.hip.cpp WmmaCausalAttention (GQA 12, Flash-Next),
/// kHeads16 qwen4/wmma_attention.hip.cpp WmmaCausalAttention16 (GQA 8,
/// Qwen4-35B-A3B). Fallback for kNone: Attention (the per-query kernel).
enum class WmmaPrefill : std::uint8_t { kNone, kHeads24, kHeads16 };

[[nodiscard]] constexpr WmmaPrefill WmmaPrefillKernel(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  if (kv_heads != kKvHeadsFlash || head_dim != kHeadDimFlash || ratio != 4)
    return WmmaPrefill::kNone;
  if (heads == kQueryHeadsFlash)
    return WmmaPrefill::kHeads24;
  if (heads == kQueryHeadsQwen4)
    return WmmaPrefill::kHeads16;
  return WmmaPrefill::kNone;
}

/// Token limit of the WMMA prefill attention (both kernels' union mask spans
/// at most kWmmaMaskTokens visible tokens; attention.hip.cpp
/// WmmaCausalAttentionContextLimit for 24 heads), 0 when no kernel applies.
/// Fallback beyond the limit: Attention.
[[nodiscard]] constexpr std::uint32_t WmmaPrefillContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  return WmmaPrefillKernel(heads, kv_heads, head_dim, ratio) !=
                 WmmaPrefill::kNone
             ? kWmmaMaskTokens
             : 0U;
}

/// hipBLASLt-bypassing own kernels (blaslt.cpp OwnF16/OwnBf16): the
/// projections whose K is the hidden size (router, GDN alpha/beta, indexer)
/// must not depend on the pass width. K is the model's own hidden size.
[[nodiscard]] constexpr bool BlasLtOwnsHiddenK(std::uint32_t k,
                                               std::uint32_t hidden) noexcept {
  return hidden != 0 && k == hidden;
}

/// Down projection of the routed experts takes the by-expert slot route
/// (mmq K == 640 specializations, and K == 512 from upstream gufo
/// qwen4_35b_a3b mmq@816c2f8a with its Q5_K banks). Fallback: the default
/// launch_moe.
[[nodiscard]] constexpr bool RoutedDownByExpert(std::uint32_t k) noexcept {
  return k == kExpertFfFlash || k == kExpertFfQwen4;
}

/// Down projection of the routed experts on the F16 WMMA route
/// (executor_moe.cpp MoeExperts), by the bank's stored format. kShared:
/// RoutedF16Gemm at every tile height (Q5_1, Q8_0). kQ5K: RoutedF16Gemm at
/// 16 and 48 rows, the 128-row tiles of prefill on
/// qwen4/routed_down.hip.cpp RoutedDownQ5KF16Gemm. kNone: the layer's
/// experts take the mmq route (GatedExperts, Experts).
enum class RoutedDown : std::uint8_t { kNone, kShared, kQ5K };

[[nodiscard]] constexpr RoutedDown RoutedWmmaDown(
    core::GgmlType down) noexcept {
  using core::GgmlType;
  switch (down) {
    case GgmlType::kQ5_1:
    case GgmlType::kQ8_0:
      return RoutedDown::kShared;
    case GgmlType::kQ5_K:
      return RoutedDown::kQ5K;
    default:
      return RoutedDown::kNone;
  }
}

/// Tensor roles whose stored format the upload may change. The role selects
/// the kernels that read the tensor, so the same format can be handled
/// differently per role.
enum class UploadRole : std::uint8_t {
  kTokenEmbedding,  ///< embedding gather (Q8_0, BF16, F16, F32 kernels)
  kOutputHead,      ///< logits projection (the same formats)
  kRoutedExperts,   ///< gate/up/down expert banks (Q4_K, Q5_K, Q5_1, Q8_0)
  /// Every other weight matrix: attention, DeltaNet, indexer, PLE and shared
  /// expert projections, the HC mixer down/up rows and the MTP block's
  /// eh_proj (the dense GEMV/GEMM kernels: Q8_0, BF16, F16, F32)
  kDenseMatrix,
  /// The HC mixer's inject rows ([hc_dim -> hc_count]): the fused inject
  /// kernels (the combines, HcMixEpilogue, the fused decode mixer) read F32
  /// rows only. Any other format would take a separate Dense projection per
  /// mixer, with its own norm and activation quantization (upstream gufo
  /// `device_model.cpp@816c2f8a` CopyF32 / HcInjectUploadFor likewise expands
  /// Q8_0 and BF16 inject rows to F32).
  kHcInject
};

/// How a tensor is placed on the device.
enum class UploadEncoding : std::uint8_t {
  kAsStored,  ///< the file's bytes, unchanged
  /// Re-encoded to Q8_0 on the host while uploading. IQ4_NL is exact (same
  /// 32-element blocks and F16 scale, the int8 code book is the value); Q6_K
  /// rounds once more (host_reencode.hpp states the bound).
  kQ8_0,
  /// Output head only: the Q6_K bytes as stored, read by the native Q6_K
  /// dense kernel in launches of up to eight rows (a row's logits do not
  /// depend on the batch width). Draft-side tables need a Q8_0 head; see
  /// NeedsQ8DraftHeadCopy.
  kNativeQ6K,
  /// Decoded to F32 on the host while uploading (host_reencode.hpp
  /// DecodeRowsF32): the values the format stores, no further rounding.
  kF32,
  /// No kernel reads this format in this role: the upload is refused.
  kUnsupported
};

/// Whether the kernels of `role` read `type` as stored.
[[nodiscard]] constexpr bool KernelsRead(UploadRole role,
                                         core::GgmlType type) noexcept {
  using core::GgmlType;
  switch (role) {
    case UploadRole::kTokenEmbedding:
    case UploadRole::kOutputHead:
      return type == GgmlType::kQ8_0 || type == GgmlType::kBF16 ||
             type == GgmlType::kF16 || type == GgmlType::kF32;
    case UploadRole::kRoutedExperts:
      return type == GgmlType::kQ4_K || type == GgmlType::kQ5_K ||
             type == GgmlType::kQ5_1 || type == GgmlType::kQ8_0;
    case UploadRole::kDenseMatrix:
      return type == GgmlType::kQ8_0 || type == GgmlType::kBF16 ||
             type == GgmlType::kF16 || type == GgmlType::kF32;
    case UploadRole::kHcInject:
      return type == GgmlType::kF32;
  }
  return false;
}

/// The upload of a tensor, decided by its role and stored format only (no
/// profile check): a format the role's kernels read is uploaded as stored.
/// Except for the HC inject rows (F32 always; GGUF files store them Q8_0 or
/// Q5_K), files without IQ4_NL, Q5_K or Q6_K outside the routed banks
/// (Flash-Next packs, Qwen4 UD-Q8_K_XL and the Q8_0 MTP file) upload byte for
/// byte. UD-Q4_K_XL: IQ4_NL token_embd, Q6_K output head and Q6_K
/// ffn_down_exps of layers 16-39, and its MTP block (blk.40) with Q5_K dense
/// and HC down/up matrices, which upstream gufo also re-encodes to Q8_0 at
/// upload; UD-Q6_K_XL: Q6_K expert banks.
[[nodiscard]] constexpr UploadEncoding UploadEncodingFor(
    UploadRole role, core::GgmlType type) noexcept {
  using core::GgmlType;
  if (KernelsRead(role, type))
    return UploadEncoding::kAsStored;
  switch (role) {
    case UploadRole::kTokenEmbedding:
      return type == GgmlType::kIQ4_NL || type == GgmlType::kQ6_K
                 ? UploadEncoding::kQ8_0
                 : UploadEncoding::kUnsupported;
    case UploadRole::kOutputHead:
      if (type == GgmlType::kQ6_K)
        return UploadEncoding::kNativeQ6K;
      return type == GgmlType::kIQ4_NL ? UploadEncoding::kQ8_0
                                       : UploadEncoding::kUnsupported;
    case UploadRole::kRoutedExperts:
      return type == GgmlType::kQ6_K ? UploadEncoding::kQ8_0
                                     : UploadEncoding::kUnsupported;
    case UploadRole::kDenseMatrix:
      // Bounded: one more rounding (host_reencode.hpp states the bound).
      return type == GgmlType::kQ5_K || type == GgmlType::kQ6_K
                 ? UploadEncoding::kQ8_0
                 : UploadEncoding::kUnsupported;
    case UploadRole::kHcInject:
      // Exact: the stored values, decoded once (a few rows per mixer).
      return type == GgmlType::kQ8_0 || type == GgmlType::kBF16 ||
                     type == GgmlType::kF16 || type == GgmlType::kQ5_K ||
                     type == GgmlType::kQ6_K
                 ? UploadEncoding::kF32
                 : UploadEncoding::kUnsupported;
  }
  return UploadEncoding::kUnsupported;
}

/// A native Q6_K head also needs a Q8_0 re-encoding, but only for the MTP
/// draft side: the per-session draft tables (rows copied by AppendDraftRows,
/// projected through DraftTable), the Q4_K draft-prefix copy and its sketch
/// (SetDraftVocab), and the in-place prefix without that copy. Every target
/// logit reads the Q6_K head. Without a draft head nothing reads the copy.
[[nodiscard]] constexpr bool NeedsQ8DraftHeadCopy(
    UploadEncoding head, bool draft_head_loaded) noexcept {
  return head == UploadEncoding::kNativeQ6K && draft_head_loaded;
}

/// Formats the binder accepts for token_embd and output.weight (the vocabulary
/// matrices), and for the routed expert banks; each maps to an upload
/// encoding other than kUnsupported for its role.
inline constexpr std::array<core::GgmlType, 6> kVocabMatrixFormats = {
    core::GgmlType::kQ8_0, core::GgmlType::kQ6_K, core::GgmlType::kIQ4_NL,
    core::GgmlType::kBF16, core::GgmlType::kF16,  core::GgmlType::kF32};
inline constexpr std::array<core::GgmlType, 5> kRoutedExpertFormats = {
    core::GgmlType::kQ4_K, core::GgmlType::kQ5_K, core::GgmlType::kQ6_K,
    core::GgmlType::kQ5_1, core::GgmlType::kQ8_0};
/// Formats the binder accepts for the dense and HC mixer matrices
/// (kDenseMatrix).
inline constexpr std::array<core::GgmlType, 6> kDenseMatrixFormats = {
    core::GgmlType::kQ8_0, core::GgmlType::kBF16, core::GgmlType::kF16,
    core::GgmlType::kF32,  core::GgmlType::kQ5_K, core::GgmlType::kQ6_K};

/// Every decision for one Config. Executor::Create stores it; the
/// config-level fields (see the top of this file) are what the runtime reads,
/// the others are the values the shape-level predicates take on the tensors
/// the loader binds for `c` (tests and logging).
struct RoutePolicy {
  FusedHcMixerKernel fused_hc_mixer{FusedHcMixerKernel::kNone};
  HcProjection hc_projection{HcProjection::kNone};
  bool hc_down_deep_f16{false};
  bool hc_down_silu_q8{false};
  bool hc_down_mmq_special{false};
  WideBatch wide_batch{WideBatch::kFlashNextShapes};
  DenseF16Tile hc_up_tile{DenseF16Tile::kGeneric};
  QkvEpilogue attention_qkv_epilogue{QkvEpilogue::kNone};
  SsmConv ssm_fused_conv{SsmConv::kNone};
  SsmOutF16 ssm_out_half{SsmOutF16::kNone};
  DenseF16Tile ssm_out_tile{DenseF16Tile::kGeneric};
  DenseF16Tile shared_down_tile{DenseF16Tile::kGeneric};
  bool w8a8_wave64_out_projection{false};
  WmmaPrefill wmma_prefill{WmmaPrefill::kNone};
  std::uint32_t wmma_context_limit{0};
  bool blaslt_owns_hidden_k{false};
  bool routed_down_by_expert{false};
};

[[nodiscard]] inline RoutePolicy RoutePolicyFor(const Config& c) noexcept {
  RoutePolicy p;
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t qkv_rows = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  p.fused_hc_mixer = FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_projection =
      HcFusedProjectionKernel(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_down_deep_f16 =
      HcDownDeepF16(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim);
  p.hc_down_silu_q8 =
      HcDownSiluQ8(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim);
  p.hc_down_mmq_special = HcDownMmqSpecial(c.hc_low_rank, hc_dim);
  p.wide_batch = WideBatchRule(c.hidden_size);
  p.hc_up_tile = DenseF16WideTile(hc_dim, c.hc_low_rank, 1024);
  p.attention_qkv_epilogue =
      AttentionQkvEpilogueKernel(qkv_rows, c.hidden_size, c.num_heads,
                                 c.num_kv_heads, c.head_dim, c.rotary_dim);
  p.ssm_fused_conv = SsmFusedConvKernel(c.SsmConvChannels() + c.SsmValueDim(),
                                        c.hidden_size, c.SsmConvChannels());
  p.ssm_out_half = SsmOutF16Kernel(c.hidden_size, c.SsmValueDim());
  p.ssm_out_tile = DenseF16WideTile(c.hidden_size, c.SsmValueDim(), 1024);
  p.shared_down_tile =
      DenseF16WideTile(c.hidden_size, c.shared_expert_ff, 1024);
  p.w8a8_wave64_out_projection =
      W8A8Wave64OutProjection(1024, c.hidden_size, c.SsmValueDim());
  p.wmma_prefill = WmmaPrefillKernel(c.num_heads, c.num_kv_heads, c.head_dim,
                                     c.compress_ratio);
  p.wmma_context_limit = WmmaPrefillContextLimit(c.num_heads, c.num_kv_heads,
                                                 c.head_dim, c.compress_ratio);
  p.blaslt_owns_hidden_k = BlasLtOwnsHiddenK(c.hidden_size, c.hidden_size);
  p.routed_down_by_expert = RoutedDownByExpert(c.expert_ff);
  return p;
}

}  // namespace gufo::models::qwen4exp::route

#endif  // GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
