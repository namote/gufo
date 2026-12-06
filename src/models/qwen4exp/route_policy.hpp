#ifndef GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_

// Which specialized kernel route a shape may take, stated as what each kernel
// requires. Pure host code: no HIP, so the CPU test covers every decision.
// No rule names a profile: a model whose shapes meet a rule takes the route.
// Dense projection epilogues express their layout constraints below.

#include <array>
#include <cstdint>

#include "src/core/adapt/schema.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/kernels/rocm/w8a8/shape.hpp"
#include "src/models/qwen4exp/config.hpp"

namespace gufo::models::qwen4exp::route {

/// WmmaCausalAttentionKernel's union mask: 2048 words of 32 blocks of four
/// tokens (attention.hip.cpp kWmmaMaxMaskWords), both instances.
inline constexpr std::uint32_t kWmmaMaskTokens = 2048U * 32U * 4U;  // 262144

// The HC mixer.

/// Hidden size and HC rank of a mixer.
struct HcGeometry {
  std::uint32_t hidden;
  std::uint32_t rank;
};

/// Compiled geometries of the four-stream decode mixer.
enum class FusedHcMixerKernel : std::uint8_t {
  kNone,
  kHidden2560Rank320,
  kHidden2048Rank256,
};

struct FusedHcMixerInstance {
  HcGeometry dims;
  FusedHcMixerKernel kernel;
};

/// The compiled fused decode mixers (four HC streams each).
inline constexpr std::array<FusedHcMixerInstance, 2> kFusedHcMixers = {{
    {{2560, 320}, FusedHcMixerKernel::kHidden2560Rank320},
    {{2048, 256}, FusedHcMixerKernel::kHidden2048Rank256},
}};

[[nodiscard]] constexpr FusedHcMixerKernel FusedHcMixer(
    std::uint32_t hc_count, std::uint32_t hidden, std::uint32_t rank) noexcept {
  if (hc_count != 4)
    return FusedHcMixerKernel::kNone;
  for (const FusedHcMixerInstance& i : kFusedHcMixers)
    if (hidden == i.dims.hidden && rank == i.dims.rank)
      return i.kernel;
  return FusedHcMixerKernel::kNone;
}

/// HcDownF16Gemm (w8a8.hip.cpp): W8A8BlockedWmmaGEMMKernel's F16 SiLU
/// epilogue over 32-row (narrow) or 64-row tiles of the actual rows and K.
/// The grid takes rows / 32 and rows / 64 without a remainder; stores are
/// bounds-checked per row and K blocks past the end contribute zero.
[[nodiscard]] constexpr bool HcDownF16Tiles(std::uint32_t rows,
                                            std::uint32_t cols) noexcept {
  return gufo::hip::w8a8::SiluHalfShape(rows, cols);
}

/// Four streams are interleaved by output channel and quantized in 32s.
[[nodiscard]] constexpr bool HcFusedProjectionSupported(
    std::uint32_t streams, std::uint32_t hidden, std::uint32_t rank) noexcept {
  return streams == 4 && hidden && hidden % 32 == 0 &&
         HcDownF16Tiles(rank, streams * hidden);
}

/// Four HC streams are projected onto the rank before the SiLU scale.
[[nodiscard]] constexpr bool HcDownSiluF16Supported(
    std::uint32_t streams, std::uint32_t rank, std::uint32_t rows,
    std::uint32_t cols) noexcept {
  return streams == 4 && rank && rows == rank && cols && cols % streams == 0;
}

/// Decode HC down + SiLU + Q8_1 in one launch (w8a8.hip.cpp
/// HcDownSiluQ8Kernel). Fallback: Dense down, then SiluScaleQ8_1.
[[nodiscard]] constexpr bool HcDownSiluQ8(std::uint32_t hc_count,
                                          std::uint32_t rank,
                                          std::uint32_t down_rows,
                                          std::uint32_t down_cols) noexcept {
  return hc_count != 0 && rank == down_rows &&
         gufo::hip::w8a8::SiluQ8Shape(down_rows, down_cols);
}

// ---------------------------------------------------------------------------
// Attention.

/// A projection tile covers one 256-dimensional head. Its first 64
/// coordinates take the paired rotary transform.
[[nodiscard]] constexpr bool AttentionQkvEpilogueSupported(
    std::uint64_t rows, std::uint64_t cols, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t dim, std::uint32_t rotary) noexcept {
  return cols && cols % 32 == 0 && heads && kv_heads && dim == 256 &&
         rotary == 64 && rows == 2 * (std::uint64_t{heads} + kv_heads) * dim;
}

/// The WMMA prefill attention kernel for a head geometry. Both kernels pack
/// the query heads of one KV head over two KV heads of 256 dims at
/// compression ratio 4 (the packed sparse window and the register-held mask
/// words are compiled for these constants): kHeads24 attention.hip.cpp
/// WmmaCausalAttention (GQA 12), kHeads16 wmma_heads16.hip.cpp
/// WmmaCausalAttention16 (GQA 8). Fallback for kNone: Attention (the
/// per-query kernel).
enum class WmmaPrefill : std::uint8_t { kNone, kHeads24, kHeads16 };

// The two-row decode group, sparse index-list compaction and split merge
// identify the compiled per-query launch sequence.
constexpr unsigned PerQueryClass(bool pair, bool compact, bool merge) {
  return unsigned(pair) | unsigned(compact) * 2 | unsigned(merge) * 4;
}
constexpr unsigned kPerQueryClasses = PerQueryClass(true, true, true) + 1;

struct WmmaPrefillInstance {
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t ratio;
  WmmaPrefill kernel;
};

inline constexpr std::array<WmmaPrefillInstance, 2> kWmmaPrefills = {{
    {24, 2, 256, 4, WmmaPrefill::kHeads24},
    {16, 2, 256, 4, WmmaPrefill::kHeads16},
}};

[[nodiscard]] constexpr WmmaPrefill WmmaPrefillKernel(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  for (const WmmaPrefillInstance& i : kWmmaPrefills)
    if (heads == i.heads && kv_heads == i.kv_heads && head_dim == i.head_dim &&
        ratio == i.ratio)
      return i.kernel;
  return WmmaPrefill::kNone;
}

/// Token limit of the WMMA prefill attention (both kernels' union mask spans
/// at most kWmmaMaskTokens visible tokens; the launcher in
/// kernels/rocm/wmma_attention.hpp checks it), 0 when no kernel applies.
/// Fallback beyond the limit: Attention.
[[nodiscard]] constexpr std::uint32_t WmmaPrefillContextLimit(
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t ratio) noexcept {
  return WmmaPrefillKernel(heads, kv_heads, head_dim, ratio) !=
                 WmmaPrefill::kNone
             ? kWmmaMaskTokens
             : 0U;
}

// ---------------------------------------------------------------------------
// DeltaNet.

/// Convolved channels end on a tile boundary where the independent z
/// projection can begin. Boundary repair processes four channels per thread.
[[nodiscard]] constexpr bool SsmFusedConvSupported(
    std::uint64_t rows, std::uint64_t cols, std::uint64_t channels) noexcept {
  return cols && cols % 32 == 0 && channels && channels % 128 == 0 &&
         channels < rows && rows % 4 == 0;
}

[[nodiscard]] constexpr bool SsmOutF16Supported(std::uint64_t rows,
                                                std::uint64_t cols) noexcept {
  return rows && cols && cols % 32 == 0;
}

// Projections of the hidden row and the routed experts.

/// Expert FF widths (the routed down projection's K) where that projection
/// takes the by-expert slot route (expert-ordered Q8_1 rows, four or eight
/// rows per wave; any K in whole blocks). Measured: K 640 (Flash-Next) and
/// K 512 (Qwen4-35B-A3B, from upstream gufo qwen4_35b_a3b mmq@816c2f8a with
/// its Q5_K banks; MTP tg128 +0.5-1 %). The vendored mmq (qfn_mmq.hip.cpp,
/// mmvq.hip.cpp) tests these values itself. Fallback: the default
/// launch_moe.
inline constexpr std::array<std::uint32_t, 2> kRoutedDownByExpertK = {640, 512};

[[nodiscard]] constexpr bool RoutedDownByExpert(std::uint32_t k) noexcept {
  for (const std::uint32_t t : kRoutedDownByExpertK)
    if (k == t)
      return true;
  return false;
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
  kHcInject,
  /// The DeltaNet alpha/beta rows, stacked into one F16 matrix
  /// (DeviceModel's StackStorage::kHalf): the fused GGUF decode launch
  /// projects them only from F32, F16 or BF16 rows, and the wide prefill
  /// shares the F16 input of the stacked SSM in-projection only with F16
  /// alpha/beta. F16 rows are stacked as stored and F32 rows narrowed on the
  /// device; every other format is decoded to F32 on the host first, then
  /// narrowed like F32 (upstream gufo `device_model.cpp@816c2f8a` stacks
  /// them the same way, `expand_q8`).
  kSsmGate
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
    case UploadRole::kSsmGate:
      return type == GgmlType::kF32 || type == GgmlType::kF16;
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
    case UploadRole::kSsmGate:
      // Exact: the stored values, decoded once (a few rows per layer).
      return type == GgmlType::kQ8_0 || type == GgmlType::kBF16 ||
                     type == GgmlType::kF16 || type == GgmlType::kQ5_K ||
                     type == GgmlType::kQ6_K
                 ? UploadEncoding::kF32
                 : UploadEncoding::kUnsupported;
  }
  return UploadEncoding::kUnsupported;
}

/// Whether the binder accepts a tensor of `type` read in `role`: the upload
/// has an encoding for it. The one source of every accepted-format list
/// (weights.cpp binds by role; a tensor read in two roles, such as the HC
/// mixer's combined down|inject rows, must be accepted by both).
[[nodiscard]] constexpr bool UploadAccepts(UploadRole role,
                                           core::GgmlType type) noexcept {
  return UploadEncodingFor(role, type) != UploadEncoding::kUnsupported;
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

/// The config-level decisions (see the top of this file), stored once by
/// Executor::Create. Shape-level predicates stay calls at their launch sites
/// (route_policy_test.cpp evaluates them on every bound tensor shape).
struct RoutePolicy {
  FusedHcMixerKernel fused_hc_mixer{FusedHcMixerKernel::kNone};
  bool hc_projection{};
  WmmaPrefill wmma_prefill{WmmaPrefill::kNone};
  std::uint32_t wmma_context_limit{0};
  /// The vendored mmq by-expert routed down route (RoutedDownByExpert at the
  /// expert FF width).
  bool routed_down_by_expert{false};
};

[[nodiscard]] inline RoutePolicy RoutePolicyFor(const Config& c) noexcept {
  RoutePolicy p;
  p.fused_hc_mixer = FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_projection =
      HcFusedProjectionSupported(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.wmma_prefill = WmmaPrefillKernel(c.num_heads, c.num_kv_heads, c.head_dim,
                                     c.compress_ratio);
  p.wmma_context_limit = WmmaPrefillContextLimit(c.num_heads, c.num_kv_heads,
                                                 c.head_dim, c.compress_ratio);
  p.routed_down_by_expert = RoutedDownByExpert(c.expert_ff);
  return p;
}

// ===========================================================================
// Executor shape rules (cleanup track X). Host-side legality the executor
// tests before it picks an HC combine, HC epilogue or dense GEMM route.
// Shape rules only; no profile names.
//
//   rule                 kernel / caller
//   HcFourLaneCombine    hc.hip.cpp HcCombine (four-lane, one block per
//                        token); executor_hc.cpp fused EXL3 MoE epilogue and
//                        deferred residual
//   HcVec4Epilogue       HcMixEpilogueVec4*, HcNormFromRes; executor_hc.cpp
//   HcWideMixerGeometry  executor.cpp wide_mixer_ (F16 / tiled Q8 norm)
//   DenseF16Shape        executor_dense.cpp DenseF16Route
// ===========================================================================

/// HcCombine's four-lane kernel: four streams, 128-wide lanes and the hidden
/// row held in registers (at most 2560). Only it fuses a deferred residual
/// or an EXL3 MoE down epilogue into the combine.
[[nodiscard]] constexpr bool HcFourLaneCombine(std::uint32_t hc_count,
                                               std::uint32_t hidden) noexcept {
  return hc_count == 4 && hidden % 128 == 0 && hidden <= 2560;
}

/// Twelve floats per thread fit the combined half expert / HC epilogue.
constexpr bool HcHalfExpertCombine(unsigned streams, unsigned hidden) {
  return streams == 4 && hidden % 128 == 0 && hidden <= 12 * 256;
}

/// The vectorized four-stream HC epilogues read and write float4 rows.
[[nodiscard]] constexpr bool HcVec4Epilogue(std::uint32_t hc_count,
                                            std::uint32_t hidden) noexcept {
  return hc_count == 4 && hidden % 4 == 0;
}

/// The wide mixer route (F16 norm for the epilogue, tiled Q8 norm for the
/// W8A8 down projection): four streams and 32-wide Q8 blocks of the hidden
/// row. The caller also requires a Q8_0 down projection.
[[nodiscard]] constexpr bool HcWideMixerGeometry(
    std::uint32_t hc_count, std::uint32_t hidden) noexcept {
  return hc_count == 4 && hidden % 32 == 0;
}

/// Wide dense Q8_0 projections take the F16 WMMA GEMM (F16 activation rows,
/// weights dequantized as they are staged, no per-block scaling) when its
/// 256-row tiles fill the device and the K sweep is short enough that the
/// F16 rows stay cache-resident: measured per shape at 2048 tokens
/// (W8A8 -> F16 ms): 16384x2560 5.7 -> 4.6, 13312x2560 4.3 -> 3.9,
/// 10240x320 1.02 -> 0.79, 2560x2560 0.81 -> 0.74, 2560x640 0.24 -> 0.21;
/// against 2560x6144 1.8 -> 2.1+, 640x2560 0.19 -> 0.23 and 320x10240
/// 0.40 -> 1.3, which keep the int8 route.
/// TEMPORARY(unmeasured): the thresholds come from Flash-Next shapes only.
/// Qwen4's Q8_0 matrices that pass them were not measured against the int8
/// route: attention QKV 9216x2048 (Q 4096x2048 when split), SSM in
/// 12288x2048 (q|k|v 8192x2048, z 4096x2048), HC up 8192x256, MTP eh_proj
/// halves 2048x2048, shared expert down 2048x512 (route_policy_test
/// CheckDenseF16Unmeasured pins this list; KNOWHOW "Executor shape rules
/// into route_policy.hpp").
inline constexpr std::uint32_t kDenseF16MinRows = 2048;
inline constexpr std::uint32_t kDenseF16MaxCols = 2560;
[[nodiscard]] constexpr bool DenseF16Shape(std::uint32_t rows,
                                           std::uint32_t cols) noexcept {
  return rows >= kDenseF16MinRows && cols <= kDenseF16MaxCols;
}

// ---------------------------------------------------------------------------
// Roles whose projection outputs the resident adapter bank consumes.
using AdaptedRoles = std::uint32_t;
static_assert(static_cast<unsigned>(adapt::MatrixRole::kCount) <= 32);
[[nodiscard]] constexpr AdaptedRoles RoleBit(adapt::MatrixRole role) noexcept {
  return AdaptedRoles{1} << static_cast<unsigned>(role);
}

using R = adapt::MatrixRole;
constexpr auto kQkvTerms =
    RoleBit(R::kAttnQ) | RoleBit(R::kAttnK) | RoleBit(R::kAttnV);
constexpr auto kIndexTerms = RoleBit(R::kIndexerK) | RoleBit(R::kIndexerQ);
constexpr auto kSsmInputTerms = RoleBit(R::kAttnQkv) | RoleBit(R::kAttnGate);
constexpr auto kAlphaTerms = RoleBit(R::kSsmAlpha) | RoleBit(R::kSsmBeta);
constexpr auto kSharedGateTerms =
    RoleBit(R::kSharedGate) | RoleBit(R::kSharedUp);
constexpr auto kExpertGateTerms =
    RoleBit(R::kExpertGate) | RoleBit(R::kExpertUp);
constexpr auto kExpertTerms = kExpertGateTerms | RoleBit(R::kExpertDown);

}  // namespace gufo::models::qwen4exp::route

#endif  // GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
