#ifndef GUFO_MODELS_QWEN38_FLASH_NEXT_ROUTE_POLICY_HPP_
#define GUFO_MODELS_QWEN38_FLASH_NEXT_ROUTE_POLICY_HPP_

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

#include <array>
#include <cstdint>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen38_flash_next/config.hpp"

namespace gufo::models::qwen38_flash_next::route {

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

/// One-launch decode HC mixer (hc.hip.cpp HcMixQ8FusedKernel: kFusedHidden
/// 2560, kFusedRank 320, a rank row of ten Q8_0 blocks mapped onto lanes as
/// 8 + 2). Fallback: HcCombineQ8_1 plus the separate HC projections.
[[nodiscard]] constexpr bool FusedHcMixer(std::uint32_t hc_count,
                                          std::uint32_t hidden,
                                          std::uint32_t rank) noexcept {
  return hc_count == 4 && hidden == kHiddenFlash && rank == kRankFlash;
}

/// Wide prefill HC projection pair HcDownF16Gemm + HcMixF16Gemm (fixed
/// 320 x 10240 down tiles and 2560/320 mixer epilogue). Fallback: W8A8Gemm
/// down, Dense up, HcMixEpilogueVec4F16.
[[nodiscard]] constexpr bool HcFusedProjection(std::uint32_t hc_count,
                                               std::uint32_t hidden,
                                               std::uint32_t rank) noexcept {
  return hc_count == 4 && hidden == kHiddenFlash && rank == kRankFlash;
}

/// HcDownF16Gemm (w8a8.hip.cpp) tiles exactly 320 rows over K 10240.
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

/// Rows of a Q8_0 batch projection chunk (executor_batch.cpp DenseBatch):
/// 32 (48 for a 33..48 row batch of a tall K 2560 matrix) where the shape was
/// tuned for Flash-Next, else `decode_rows`. Every value is a legal chunk
/// for M >= 256, so the generic value is correct everywhere.
[[nodiscard]] constexpr std::uint32_t WideBatchChunk(
    std::uint32_t w_rows, std::uint32_t w_cols, std::uint32_t batch_rows,
    std::uint32_t decode_rows) noexcept {
  const bool tuned = (w_cols == kHiddenFlash && w_rows >= 1024) ||
                     (w_cols == kRankFlash && w_rows == kHcDimFlash);
  if (!tuned)
    return decode_rows;
  return w_cols == kHiddenFlash && w_rows >= 8192 && batch_rows > 32 &&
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

/// DenseF16SsmGemm: stacked qkv|z projection with the fused causal
/// convolution; the epilogue hard-codes 10240 conv channels (kSsmConv).
/// Fallback: Dense + the separate SsmConv kernels.
[[nodiscard]] constexpr bool SsmFusedConv(std::uint64_t m, std::uint64_t k,
                                          std::uint64_t channels) noexcept {
  return m == kSsmInRowsFlash && k == kHiddenFlash &&
         channels == kSsmChannelsFlash;
}

/// SSM output projection through the padded-row F16 GEMM (kRowGroup 5).
/// Fallback: W8A8Gemm over the tiled Q8 activations.
[[nodiscard]] constexpr bool SsmOutHalf(std::uint32_t rows,
                                        std::uint32_t cols) noexcept {
  return rows == kHiddenFlash && cols == kSsmValueDimFlash;
}

/// Native wave64 W8A8 output projection (w8a8.hip.cpp W8A8Gemm). Fallback:
/// the generic blocked WMMA tiles of the same function.
[[nodiscard]] constexpr bool W8A8Wave64OutProjection(std::uint64_t batch,
                                                     std::uint64_t m,
                                                     std::uint64_t k) noexcept {
  return batch >= 1024 && m == kHiddenFlash && k == kSsmValueDimFlash;
}

/// WMMA prefill attention (attention.hip.cpp WmmaCausalAttentionContextLimit):
/// packs twelve query heads per KV head, 24 heads, 256 dims, ratio 4; its
/// union mask spans at most kWmmaMaskTokens visible tokens. Returns the
/// token limit, 0 when the kernel does not apply. Fallback: Attention (the
/// per-query kernel), also used beyond the limit.
[[nodiscard]] constexpr std::uint32_t WmmaPrefillContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  return heads == kQueryHeadsFlash && kv_heads == kKvHeadsFlash &&
                 head_dim == kHeadDimFlash && ratio == 4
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
/// (mmq K == 640 specializations). Fallback: the default launch_moe.
[[nodiscard]] constexpr bool RoutedDownByExpert(std::uint32_t k) noexcept {
  return k == kExpertFfFlash;
}

/// mtp_costs.hpp holds cycle times measured on Flash-Next; for another
/// profile they only mistune the draft width (never correctness).
[[nodiscard]] inline bool MtpCostsMeasured(const Config& c) noexcept {
  return c.hidden_size == kHiddenFlash && c.num_layers == 48 &&
         c.num_experts == 512 && c.num_experts_used == 10;
}

/// Numeric choices the device upload makes per size profile. They are
/// independent of the shape routes above and of each other.
struct PrecisionPolicy {
  /// The router matrix (and the shared-expert gate stacked with it) stays F32
  /// on the device. Narrowing it to F16 flips near-tied top-k expert choices.
  bool router_f32{false};
  /// BF16 weight matrices are converted to F16 in place after upload, so the
  /// wide GEMM rounds activations to F16 (11 mantissa bits) rather than BF16
  /// (8). Matrices only: BF16 vectors are read as F32 and are never touched.
  bool bf16_matrices_as_f16{false};
};

/// The numerics each profile ships with. An exhaustive switch with no
/// default: a new `Geometry` fails to compile (-Wswitch) until its precision
/// is decided here, instead of silently inheriting another profile's.
[[nodiscard]] constexpr PrecisionPolicy PrecisionPolicyFor(
    Geometry geometry) noexcept {
  switch (geometry) {
    case Geometry::kFlashNext:
      // The deployed numerics (F16 router, no BF16 conversion). Pinned by
      // route_policy_test: changing them changes production output.
      return {.router_f32 = false, .bf16_matrices_as_f16 = false};
    case Geometry::kQwen4_35bA3b:
      // Qwen4 stores attention, DeltaNet and shared experts in BF16 and has
      // 256 near-tied routing choices; both fixes were needed to match
      // llama.cpp (docs/GFX1151-KNOWHOW.md, Qwen4 accuracy bring-up).
      return {.router_f32 = true, .bf16_matrices_as_f16 = true};
  }
  return {};
}

/// Tensor roles whose stored format the upload may change. The role selects
/// the kernels that read the tensor, so the same format can be handled
/// differently per role.
enum class UploadRole : std::uint8_t {
  kTokenEmbedding,  ///< embedding gather (Q8_0, BF16, F16, F32 kernels)
  kOutputHead,      ///< logits projection (the same formats)
  kRoutedExperts    ///< gate/up/down expert banks (Q4_K, Q5_K, Q5_1, Q8_0)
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
  }
  return false;
}

/// The upload of a tensor, decided by its role and stored format only (no
/// profile check): a format the role's kernels read is uploaded as stored, so
/// files without IQ4_NL or Q6_K (Flash-Next packs, Qwen4 UD-Q8_K_XL) upload
/// byte for byte. UD-Q4_K_XL: IQ4_NL token_embd, Q6_K output head and Q6_K
/// ffn_down_exps of layers 16-39; UD-Q6_K_XL: Q6_K expert banks.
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

/// Every Config-level decision, for tests and logging. The executor applies
/// the predicates above to the actual tensor shapes; these are the values
/// they take on the tensors the loader binds for `c`.
struct RoutePolicy {
  PrecisionPolicy precision;
  bool fused_hc_mixer{false};
  bool hc_fused_projection{false};
  bool hc_down_deep_f16{false};
  bool hc_down_silu_q8{false};
  bool hc_down_mmq_special{false};
  DenseF16Tile hc_up_tile{DenseF16Tile::kGeneric};
  bool attention_qkv_epilogue{false};
  bool ssm_fused_conv{false};
  bool ssm_out_half{false};
  DenseF16Tile ssm_out_tile{DenseF16Tile::kGeneric};
  DenseF16Tile shared_down_tile{DenseF16Tile::kGeneric};
  bool w8a8_wave64_out_projection{false};
  std::uint32_t wmma_context_limit{0};
  bool blaslt_owns_hidden_k{false};
  bool routed_down_by_expert{false};
  bool mtp_costs_measured{false};
};

[[nodiscard]] inline RoutePolicy RoutePolicyFor(const Config& c) noexcept {
  RoutePolicy p;
  p.precision = PrecisionPolicyFor(c.geometry);
  const std::uint32_t hc_dim = c.HcDim();
  const std::uint32_t qkv_rows = 2 * c.AttentionQDim() + 2 * c.AttentionKvDim();
  p.fused_hc_mixer = FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_fused_projection =
      HcFusedProjection(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_down_deep_f16 =
      HcDownDeepF16(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim);
  p.hc_down_silu_q8 =
      HcDownSiluQ8(c.hc_count, c.hc_low_rank, c.hc_low_rank, hc_dim);
  p.hc_down_mmq_special = HcDownMmqSpecial(c.hc_low_rank, hc_dim);
  p.hc_up_tile = DenseF16WideTile(hc_dim, c.hc_low_rank, 1024);
  p.attention_qkv_epilogue =
      AttentionQkvEpilogue(qkv_rows, c.hidden_size, c.num_heads, c.num_kv_heads,
                           c.head_dim, c.rotary_dim);
  p.ssm_fused_conv = SsmFusedConv(c.SsmConvChannels() + c.SsmValueDim(),
                                  c.hidden_size, c.SsmConvChannels());
  p.ssm_out_half = SsmOutHalf(c.hidden_size, c.SsmValueDim());
  p.ssm_out_tile = DenseF16WideTile(c.hidden_size, c.SsmValueDim(), 1024);
  p.shared_down_tile =
      DenseF16WideTile(c.hidden_size, c.shared_expert_ff, 1024);
  p.w8a8_wave64_out_projection =
      W8A8Wave64OutProjection(1024, c.hidden_size, c.SsmValueDim());
  p.wmma_context_limit = WmmaPrefillContextLimit(c.num_heads, c.num_kv_heads,
                                                 c.head_dim, c.compress_ratio);
  p.blaslt_owns_hidden_k = BlasLtOwnsHiddenK(c.hidden_size, c.hidden_size);
  p.routed_down_by_expert = RoutedDownByExpert(c.expert_ff);
  p.mtp_costs_measured = MtpCostsMeasured(c);
  return p;
}

}  // namespace gufo::models::qwen38_flash_next::route

#endif  // GUFO_MODELS_QWEN38_FLASH_NEXT_ROUTE_POLICY_HPP_
