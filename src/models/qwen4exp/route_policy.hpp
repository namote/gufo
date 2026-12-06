#ifndef GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
#define GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_

// Which specialized kernel route a shape may take, stated as what each kernel
// requires. Pure host code: no HIP, so the CPU test covers every decision.
// No rule names a profile: a model whose shapes meet a rule takes the route.
// Three kinds of rule, each written once here:
//
// * Legality rules: the kernel body is written for any shape that meets them
//   (whole 256-row tiles, K in 32-element blocks, a tile count the raster
//   group divides). HcDownF16Tiles, HcFusedProjectionKernel, SsmOutF16Kernel,
//   and the free dimensions of the instances below.
// * Instance tables: the kernel is compiled for fixed dimensions (a hidden
//   size, rank, head count or channel count is a constant of its body). The
//   rule is "an instance exists for these dimensions" plus the legality
//   rules of the dimensions it does not fix; each kernel file
//   static_asserts that the table maps its compiled constants to itself.
//   kFusedHcMixers, kHcDownDecodeShapes, kQkvEpilogues, kSsmConvs,
//   kWmmaPrefills.
// * Measured choices: launch orders and tile shapes that compute the same
//   values as the generic route, taken for the shapes where they were
//   measured faster. Generic is correct for every shape; a shape gains an
//   entry after it is measured. kDenseF16Tiles, kWave64OutProjections,
//   kWideBatchTuned, kRoutedDownByExpertK, kSmallGemmTailVectorK.
//
// Where each decision is taken:
// * Config-level: RoutePolicyFor evaluates them once; Executor::Create stores
//   the result and call sites read Executor::routes():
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
//     HcDownF16Tiles                     w8a8.hip.cpp, executor_hc.cpp
//     HcFusedProjectionKernel            dense_gemm (both copies)
//     HcDownDeepF16                      executor_hc.cpp, executor_batch.cpp
//     HcDownSiluQ8                       executor_hc.cpp
//     HcDownMmqSpecial, WideBatchChunk   executor_batch.cpp
//     AttentionQkvEpilogueKernel         executor_attention.cpp, dense_gemm
//     SsmFusedConvKernel                 executor_gdn.cpp, dense_gemm
//     SsmOutF16Kernel                    executor_gdn.cpp, dense_gemm
//     W8A8Wave64OutProjection            w8a8.hip.cpp W8A8Gemm
//     SmallGemmTailVector                small_gemm.hip.cpp
//     RoutedWmmaDown                     executor_moe.cpp (WMMA experts)
//     BlasLtOwnsHiddenK, BlasLtOwnsBf16  blaslt.cpp
//   route_policy_test.cpp evaluates each on the tensors the loader binds.
// * Pass-level: LoraAllows(route, adapted roles of the layer) is false when
//   a fused route hides a projection a running session's LoRA adapts; the
//   call site then takes its materialising fallback (executor_lora.cpp).
//   Unadapted passes keep every route. Sites: executor_attention.cpp,
//   executor_gdn.cpp, executor_dense.cpp, executor_moe.cpp,
//   executor_batch.cpp, executor_forward.cpp.
//   The vendored mmq kernels (C++17, outside this header) test their own
//   conditions: M == 320 && K == 10240 (kHcDownDecodeShapes) and
//   K == 640 || 512 (kRoutedDownByExpertK); the tables here record them,
//   and RoutePolicy stores both decisions for the mmq launch glue.
//
// Profile-level facts (precision, MTP costs, kernels qualified) are not
// routes: they live in profiles.hpp.

#include <array>
#include <cstdint>

#include "src/core/adapt/schema.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen4exp/config.hpp"

namespace gufo::models::qwen4exp::route {

/// WmmaCausalAttentionKernel's union mask: 2048 words of 32 blocks of four
/// tokens (attention.hip.cpp kWmmaMaxMaskWords), both instances.
inline constexpr std::uint32_t kWmmaMaskTokens = 2048U * 32U * 4U;  // 262144

/// A weight matrix shape: output rows x K.
struct MatrixShape {
  std::uint32_t rows;
  std::uint32_t cols;
};

/// Row tiles of 256 rows divide into groups of `group` exactly. The grouped
/// raster order (DenseF16GEMMKernel, kRowGroup) assigns tiles by
/// `row_tile / group` and has no remainder handling.
[[nodiscard]] constexpr bool RowTilesDivide(std::uint64_t m,
                                            std::uint32_t group) noexcept {
  return group != 0 && m != 0 && m % 256 == 0 && (m / 256) % group == 0;
}

// ---------------------------------------------------------------------------
// Measured choices of the dense GEMMs.

/// DenseF16Gemm's tile plan for a wide (>= 96 token) projection over more
/// than 512 rows. Anything not named is `kGeneric`: the plain 256x128 tile
/// with one row group, correct for every m and k with k % 32 == 0. Every
/// named plan computes the same values (only the launch order or the BK
/// staging differs).
enum class DenseF16Tile : std::uint8_t {
  kGeneric,
  kHcUpGrouped8,       ///< eight row tiles per token tile
  kOutProjGrouped5,    ///< five row tiles (also the strided input)
  kSsmQkvTile,         ///< BK 2, eight row waves
  kSharedDownGrouped2  ///< pairs of row tiles
};

/// One measured DenseF16Gemm tile plan: `rows` x `cols` (cols 0: any K) at
/// >= 1024 tokens, legal where the row group divides the tile count.
struct DenseF16TileChoice {
  std::uint32_t rows;
  std::uint32_t cols;
  DenseF16Tile tile;
  std::uint32_t row_group;
};

/// Measured on Flash-Next prefill (first match wins): HC up 10240 x 320,
/// output projection 2560 x 6144 (5.7 -> 3.4 ms at 4,096 tokens), SSM and
/// attention QKV 16384 / 13312 x 2560, shared-expert down 2560 x any K
/// (-11 %).
inline constexpr std::array<DenseF16TileChoice, 5> kDenseF16Tiles = {{
    {10240, 320, DenseF16Tile::kHcUpGrouped8, 8},
    {2560, 6144, DenseF16Tile::kOutProjGrouped5, 5},
    {16384, 2560, DenseF16Tile::kSsmQkvTile, 1},
    {13312, 2560, DenseF16Tile::kSsmQkvTile, 1},
    {2560, 0, DenseF16Tile::kSharedDownGrouped2, 2},
}};

[[nodiscard]] constexpr DenseF16Tile DenseF16WideTile(
    std::uint64_t m, std::uint64_t k, std::uint64_t batch) noexcept {
  if (batch < 1024)
    return DenseF16Tile::kGeneric;
  for (const DenseF16TileChoice& t : kDenseF16Tiles)
    if (m == t.rows && (t.cols == 0 || k == t.cols) &&
        RowTilesDivide(m, t.row_group))
      return t.tile;
  return DenseF16Tile::kGeneric;
}

/// Native wave64 W8A8 output projection (w8a8_wave64.hip.cpp; any m and
/// k % 32 == 0). Measured faster at Flash-Next's 2560 x 6144 at >= 1024
/// tokens; upstream measured Qwen4's 2048 x 4096 and rejected it. Fallback:
/// the generic blocked WMMA tiles of W8A8Gemm.
inline constexpr std::array<MatrixShape, 1> kWave64OutProjections = {
    {{2560, 6144}}};

[[nodiscard]] constexpr bool W8A8Wave64OutProjection(std::uint64_t batch,
                                                     std::uint64_t m,
                                                     std::uint64_t k) noexcept {
  if (batch < 1024)
    return false;
  for (const MatrixShape& s : kWave64OutProjections)
    if (m == s.rows && k == s.cols)
      return true;
  return false;
}

/// SmallGemm's F16 stable route with vector loads of a partial four-step
/// pass (kTailVector; legal for k % 4 == 0, the same products in the same
/// order as the element route). Taken at the K it was measured for: the
/// Flash-Next HC up (K 320).
inline constexpr std::array<std::uint32_t, 1> kSmallGemmTailVectorK = {320};

[[nodiscard]] constexpr bool SmallGemmTailVector(std::uint32_t k) noexcept {
  for (const std::uint32_t t : kSmallGemmTailVectorK)
    if (k == t)
      return true;
  return false;
}

// ---------------------------------------------------------------------------
// The HC mixer.

/// Hidden size and HC rank of a mixer.
struct HcGeometry {
  std::uint32_t hidden;
  std::uint32_t rank;
};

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
  return rows != 0 && rows % 64 == 0 && cols != 0 && cols % 32 == 0;
}

/// The wide prefill HC projection pair by its up projection's row group.
/// Both take HcDownF16Gemm for the down projection; the up projection and
/// mixer are DenseF16GEMMKernel's kHcMix epilogue (hidden = m / 4, each
/// 256-row tile mixes 64 hidden values of four streams; K = rank in 32
/// blocks) launched in row groups: kRowGroup8 dense_gemm.hip.cpp
/// HcMixF16Gemm, kRowGroup32 qwen4/dense_gemm.hip.cpp HcMixF16Gemm32 (the
/// same epilogue). Fallback for kNone: W8A8Gemm down, Dense up,
/// HcMixEpilogueVec4F16.
enum class HcProjection : std::uint8_t { kNone, kRowGroup8, kRowGroup32 };

/// Legal for four streams, hidden % 64 == 0 (whole 256-row up tiles) and a
/// down projection HcDownF16Tiles takes (rank % 64 == 0, K = 4 * hidden).
/// Row group: all 32 row tiles of a token tile in launch order when 32
/// divides the tile count (upstream's Qwen4 order), else groups of eight
/// (Flash-Next's 40 tiles), else no fused pair.
[[nodiscard]] constexpr HcProjection HcFusedProjectionKernel(
    std::uint32_t hc_count, std::uint32_t hidden, std::uint32_t rank) noexcept {
  if (hc_count != 4 || hidden == 0 || hidden % 64 != 0 ||
      !HcDownF16Tiles(rank, hc_count * hidden))
    return HcProjection::kNone;
  const std::uint64_t up_rows = std::uint64_t{hc_count} * hidden;
  if (RowTilesDivide(up_rows, 32))
    return HcProjection::kRowGroup32;
  if (RowTilesDivide(up_rows, 8))
    return HcProjection::kRowGroup8;
  return HcProjection::kNone;
}

/// Decode kernels whose body fixes the HC down shape (rows x K):
/// w8a8.hip.cpp HcDownSiluQ8Kernel (kRows 320, kBlocks 10240 / 32),
/// small_gemm.hip.cpp HcDownSiluF16 (m 320, step counts for K 10240) and
/// the vendored mmq qfn_q8_hc_down_kernel (tests M == 320 && K == 10240).
inline constexpr std::array<MatrixShape, 1> kHcDownDecodeShapes = {
    {{320, 10240}}};

[[nodiscard]] constexpr bool HcDownTiles(std::uint32_t rows,
                                         std::uint32_t cols) noexcept {
  for (const MatrixShape& s : kHcDownDecodeShapes)
    if (rows == s.rows && cols == s.cols)
      return true;
  return false;
}

/// A decode HC down instance applies: the down projection of four streams
/// onto the rank at a compiled shape (kHcDownDecodeShapes).
[[nodiscard]] constexpr bool HcDownDecodeInstance(
    std::uint32_t hc_count, std::uint32_t rank, std::uint32_t down_rows,
    std::uint32_t down_cols) noexcept {
  return hc_count == 4 && down_rows == rank &&
         HcDownTiles(down_rows, down_cols);
}

/// F16 down + SiLU deep-step GEMV (small_gemm.hip.cpp HcDownSiluF16) and the
/// EXL3 batch variant. Fallback: SmallGemmStable at the actual shape, then
/// SiluScale (or DenseBatch).
[[nodiscard]] constexpr bool HcDownDeepF16(std::uint32_t hc_count,
                                           std::uint32_t rank,
                                           std::uint32_t down_rows,
                                           std::uint32_t down_cols) noexcept {
  return HcDownDecodeInstance(hc_count, rank, down_rows, down_cols);
}

/// Decode HC down + SiLU + Q8_1 in one launch (w8a8.hip.cpp
/// HcDownSiluQ8Kernel). Fallback: Dense down, then SiluScaleQ8_1.
[[nodiscard]] constexpr bool HcDownSiluQ8(std::uint32_t hc_count,
                                          std::uint32_t rank,
                                          std::uint32_t down_rows,
                                          std::uint32_t down_cols) noexcept {
  return HcDownDecodeInstance(hc_count, rank, down_rows, down_cols);
}

/// mmq HC down kernels and their wide-N argument exception (qfn_mmq.hip.cpp
/// qfn_q8_hc_down_kernel). Fallback: eight-row chunks of the generic Q8_0
/// vector/matrix route, valid for every M >= 1, K % 32 == 0.
[[nodiscard]] constexpr bool HcDownMmqSpecial(std::uint32_t rows,
                                              std::uint32_t cols) noexcept {
  return HcDownTiles(rows, cols);
}

// ---------------------------------------------------------------------------
// Q8_0 batch projections (executor_batch.cpp DenseBatch).

/// Which Q8_0 batch projections take the 32-row integer matrix tiles (mmq's
/// matrix route: M >= 256, K % 32 == 0) instead of eight-row vector chunks.
enum class WideBatch : std::uint8_t {
  /// The shapes measured on Flash-Next: K = hidden with at least 1024 rows,
  /// and the HC down projection (rank x hc_dim).
  kHiddenRowsAndHcDown,
  /// Every matrix of at least 256 rows (upstream gufo
  /// qwen4_35b_a3b/kernels/rocm/batch.cpp@816c2f8a DenseBatch): the eight-row
  /// launches re-read the weights once per eight rows, which made the MTP
  /// block's catch-up over a Qwen4 prompt 2553 launches.
  kTallMatrices,
};

struct WideBatchTuning {
  HcGeometry dims;
  WideBatch rule;
};

/// Geometries whose batch chunks were measured with the narrower shape list;
/// every other geometry takes kTallMatrices, legal for every matrix the mmq
/// tiles accept.
inline constexpr std::array<WideBatchTuning, 1> kWideBatchTuned = {
    {{{2560, 320}, WideBatch::kHiddenRowsAndHcDown}}};

[[nodiscard]] constexpr WideBatch WideBatchRule(std::uint32_t hidden,
                                                std::uint32_t rank) noexcept {
  for (const WideBatchTuning& t : kWideBatchTuned)
    if (hidden == t.dims.hidden && rank == t.dims.rank)
      return t.rule;
  return WideBatch::kTallMatrices;
}

/// Rows of a Q8_0 batch projection chunk: 32 (48 for a 33..48 row batch of
/// a matrix with K = hidden and at least 8192 rows) where `rule` takes the
/// matrix tiles, else `decode_rows`. Every value is a legal chunk for
/// M >= 256, so the generic value is correct everywhere.
[[nodiscard]] constexpr std::uint32_t WideBatchChunk(
    WideBatch rule, std::uint32_t hidden, std::uint32_t rank,
    std::uint32_t hc_dim, std::uint32_t w_rows, std::uint32_t w_cols,
    std::uint32_t batch_rows, std::uint32_t decode_rows) noexcept {
  bool tiles = false;
  switch (rule) {
    case WideBatch::kHiddenRowsAndHcDown:
      tiles = (w_cols == hidden && w_rows >= 1024) ||
              (w_cols == rank && w_rows == hc_dim);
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

// ---------------------------------------------------------------------------
// Attention.

/// The fused QKV projection kernel: stacked Q8_0 [q|gate|k|v] projection with
/// the head norm and RoPE epilogue, whose tile roles fix the head counts,
/// head dim and rotary dim; K (the hidden size) is any multiple of 32.
/// kHeads24 dense_gemm.hip.cpp AttentionF16Gemm (52 tiles of 256 rows: 48
/// q/gate, 2 key, 2 value), kHeads16 qwen4/dense_gemm.hip.cpp
/// AttentionF16Gemm16 (36 tiles). Fallback for kNone: Dense +
/// PrepareAttention.
enum class QkvEpilogue : std::uint8_t { kNone, kHeads24, kHeads16 };

struct AttentionHeads {
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t rotary;
};

struct QkvEpilogueInstance {
  AttentionHeads dims;
  QkvEpilogue kernel;
};

inline constexpr std::array<QkvEpilogueInstance, 2> kQkvEpilogues = {{
    {{24, 2, 256, 64}, QkvEpilogue::kHeads24},
    {{16, 2, 256, 64}, QkvEpilogue::kHeads16},
}};

[[nodiscard]] constexpr QkvEpilogue AttentionQkvEpilogueKernel(
    std::uint32_t rows, std::uint32_t cols, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t head_dim,
    std::uint32_t rotary) noexcept {
  if (cols == 0 || cols % 32 != 0 ||
      std::uint64_t{rows} !=
          2ULL * (std::uint64_t{heads} + kv_heads) * head_dim)
    return QkvEpilogue::kNone;
  for (const QkvEpilogueInstance& i : kQkvEpilogues)
    if (heads == i.dims.heads && kv_heads == i.dims.kv_heads &&
        head_dim == i.dims.head_dim && rotary == i.dims.rotary)
      return i.kernel;
  return QkvEpilogue::kNone;
}

/// The dimensions compiled as `kernel` (static_asserts in the kernel files).
[[nodiscard]] constexpr AttentionHeads QkvEpilogueDims(
    QkvEpilogue kernel) noexcept {
  for (const QkvEpilogueInstance& i : kQkvEpilogues)
    if (i.kernel == kernel)
      return i.dims;
  return {};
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

/// The fused SSM projection: stacked qkv|z projection with the causal
/// convolution in its epilogue, whose body fixes the conv channel count
/// (rows below it are convolved, rows from it on are z). Legal for channels
/// and rows in whole 256-row tiles with z rows after the channels
/// (rows > channels), an even tile count in each part (the launches take
/// pairs of row tiles) and K % 32 == 0. kFlash dense_gemm.hip.cpp
/// DenseF16SsmGemm (10240 channels), kQwen4 qwen4/dense_gemm.hip.cpp
/// DenseF16SsmGemm8192 (8192). Fallback for kNone: Dense + the separate
/// SsmConv kernels.
enum class SsmConv : std::uint8_t { kNone, kFlash, kQwen4 };

struct SsmConvInstance {
  std::uint32_t channels;
  SsmConv kernel;
};

inline constexpr std::array<SsmConvInstance, 2> kSsmConvs = {{
    {10240, SsmConv::kFlash},
    {8192, SsmConv::kQwen4},
}};

[[nodiscard]] constexpr SsmConv SsmFusedConvKernel(
    std::uint64_t m, std::uint64_t k, std::uint64_t channels) noexcept {
  // Both launches (the convolved channels, then the z rows) take pairs of
  // row tiles (kRowGroup 2), so each part's tile count must be even.
  if (k == 0 || k % 32 != 0 || m <= channels || !RowTilesDivide(channels, 2) ||
      !RowTilesDivide(m - channels, 2))
    return SsmConv::kNone;
  for (const SsmConvInstance& i : kSsmConvs)
    if (channels == i.channels)
      return i.kernel;
  return SsmConv::kNone;
}

/// The channels compiled as `kernel` (static_asserts in the kernel files).
[[nodiscard]] constexpr std::uint32_t SsmConvChannels(SsmConv kernel) noexcept {
  for (const SsmConvInstance& i : kSsmConvs)
    if (i.kernel == kernel)
      return i.channels;
  return 0;
}

/// The SSM output projection over the F16 rows GatedDeltaNet writes (padded
/// for 1024 tokens or more; executor_gdn.cpp), by the row group of its
/// strided route; below 1024 tokens both take DenseF16Gemm's plain tile.
/// kRowGroup5: DenseF16Gemm's strided tile, five row tiles per token tile;
/// kRowGroup4: qwen4/dense_gemm.hip.cpp SsmOutF16Gemm, four (the same kernel
/// body, another launch order). Legal for whole 256-row tiles the group
/// divides and K % 32 == 0; five (measured on Flash-Next) where it divides,
/// else four. Fallback for kNone: W8A8Gemm over the tiled Q8 activations.
enum class SsmOutF16 : std::uint8_t { kNone, kRowGroup5, kRowGroup4 };

[[nodiscard]] constexpr SsmOutF16 SsmOutF16Kernel(std::uint32_t rows,
                                                  std::uint32_t cols) noexcept {
  if (cols == 0 || cols % 32 != 0)
    return SsmOutF16::kNone;
  if (RowTilesDivide(rows, 5))
    return SsmOutF16::kRowGroup5;
  if (RowTilesDivide(rows, 4))
    return SsmOutF16::kRowGroup4;
  return SsmOutF16::kNone;
}

// ---------------------------------------------------------------------------
// Projections of the hidden row and the routed experts.

/// hipBLASLt-bypassing own kernels (blaslt.cpp OwnF16/OwnBf16): the
/// projections whose K is the hidden size (router, GDN alpha/beta, indexer)
/// must not depend on the pass width. K is the model's own hidden size.
[[nodiscard]] constexpr bool BlasLtOwnsHiddenK(std::uint32_t k,
                                               std::uint32_t hidden) noexcept {
  return hidden != 0 && k == hidden;
}

/// Output rows of the BF16 hidden-row projections that bypass hipBLASLt
/// (blaslt.cpp OwnBf16, DenseBf16Gemm): the indexer query (4 heads x 128)
/// and key (128) projections of both profiles, and a TP2 rank's halves.
/// The library's BF16 tiles made an indexer score depend on the token's
/// position in the chunk; these are the shapes qualified on the own kernel.
inline constexpr std::array<std::uint32_t, 4> kBlasLtOwnBf16Rows = {512, 256,
                                                                    128, 64};

[[nodiscard]] constexpr bool BlasLtOwnsBf16(std::uint32_t m, std::uint32_t k,
                                            std::uint32_t hidden) noexcept {
  if (!BlasLtOwnsHiddenK(k, hidden))
    return false;
  for (const std::uint32_t rows : kBlasLtOwnBf16Rows)
    if (m == rows)
      return true;
  return false;
}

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
  HcProjection hc_projection{HcProjection::kNone};
  /// The vendored mmq HC down kernel (HcDownMmqSpecial at rank x hc_dim).
  bool hc_down_mmq_special{false};
  WideBatch wide_batch{WideBatch::kTallMatrices};
  WmmaPrefill wmma_prefill{WmmaPrefill::kNone};
  std::uint32_t wmma_context_limit{0};
  /// The vendored mmq by-expert routed down route (RoutedDownByExpert at the
  /// expert FF width).
  bool routed_down_by_expert{false};
  /// Kernels whose code object only these routes use (code_object_routes.hpp
  /// preloads by them).
  QkvEpilogue attention_qkv_epilogue{QkvEpilogue::kNone};
  SsmConv ssm_fused_conv{SsmConv::kNone};
  SsmOutF16 ssm_out_half{SsmOutF16::kNone};
};

[[nodiscard]] inline RoutePolicy RoutePolicyFor(const Config& c) noexcept {
  RoutePolicy p;
  p.fused_hc_mixer = FusedHcMixer(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_projection =
      HcFusedProjectionKernel(c.hc_count, c.hidden_size, c.hc_low_rank);
  p.hc_down_mmq_special = HcDownMmqSpecial(c.hc_low_rank, c.HcDim());
  p.wide_batch = WideBatchRule(c.hidden_size, c.hc_low_rank);
  p.wmma_prefill = WmmaPrefillKernel(c.num_heads, c.num_kv_heads, c.head_dim,
                                     c.compress_ratio);
  p.wmma_context_limit = WmmaPrefillContextLimit(c.num_heads, c.num_kv_heads,
                                                 c.head_dim, c.compress_ratio);
  p.routed_down_by_expert = RoutedDownByExpert(c.expert_ff);
  p.attention_qkv_epilogue = AttentionQkvEpilogueKernel(
      2 * c.AttentionQDim() + 2 * c.AttentionKvDim(), c.hidden_size,
      c.num_heads, c.num_kv_heads, c.head_dim, c.rotary_dim);
  p.ssm_fused_conv = SsmFusedConvKernel(c.SsmConvChannels() + c.SsmValueDim(),
                                        c.hidden_size, c.SsmConvChannels());
  p.ssm_out_half = SsmOutF16Kernel(c.hidden_size, c.SsmValueDim());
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
// Per-session LoRA. The after-matrix hook
// (Executor::LoraAfter) adds a matrix's delta to its F32 output rows from its
// plain F32 input rows, so an adapted matrix must take a route that
// materialises both. Each fused route below names the matrix roles whose
// input or output it does not materialise; a pass whose sessions adapt one
// of them in that layer takes the route's fallback (named beside it), which
// materialises them. With no adapted role every rule allows the route:
// unadapted passes launch today's kernels.

/// The matrix roles a pass adapts in one layer, one bit per
/// adapt::MatrixRole.
using AdaptedRoles = std::uint32_t;
static_assert(static_cast<unsigned>(adapt::MatrixRole::kCount) <= 32);
[[nodiscard]] constexpr AdaptedRoles RoleBit(adapt::MatrixRole role) noexcept {
  return AdaptedRoles{1} << static_cast<unsigned>(role);
}

enum class LoraFusedRoute : std::uint8_t {
  /// AttentionF16Gemm: the stacked q|gate, k, v leave the GEMM normed,
  /// rotated and stored. Fallback: Dense(attn_qkv) + PrepareAttention.
  kQkvEpilogue,
  /// IndexerDecodeFused with its projections. Fallback: Dense indexer_k and
  /// indexer_q, then the unfused tail.
  kIndexerDecode,
  /// DenseF16SsmGemm: q|k|v convolved inside the GEMM tile.
  /// Fallback: Dense(ssm_in) and the separate convolution.
  kSsmConvGemm,
  /// HalfOnlyMixer: the attention mixer writes the linear layer's input as
  /// F16 rows only. Fallback: the F32 mix.
  kSsmHalfMixer,
  /// GatedDeltaNet projects alpha/beta in its own launch.
  /// Fallback: Dense(ssm_alpha_beta).
  kAlphaBetaInGdn,
  /// GatedDeltaNet leaves ssm_out's input only staged (F16, tiled Q8, Q8_1
  /// rows or rotated slabs). Fallback: its F32 rows and Dense(ssm_out).
  kSsmOutStaged,
  /// RouterFused: router GEMV and top-k in one launch.
  /// Fallback: Dense(router) + RouterTopK.
  kRouterFused,
  /// The gated Q8_0 GEMV (gate and up into SwiGLU in one launch, single or
  /// batched). Fallback: Dense gate, Dense up, Swiglu.
  kSharedGatedQ8,
  /// SwiGLU written only as the shared down projection's staged input (F16
  /// or tiled Q8). Fallback: F32 Swiglu + Dense(shexp_down).
  kSharedDownStaged,
  /// Exl3SharedMlp: gate, up and down in fused EXL3 launches.
  /// Fallback: GatedDense + Dense.
  kSharedExl3Mlp,
  /// The EXL3 prefill shared expert on the side stream with its own
  /// workspace. Fallback: the in-order shared expert.
  kSharedSideStream,
  /// no_f32: the FFN mixer writes the MoE input as F16 and tiled Q8 rows
  /// only. Fallback: the F32 mix.
  kFfnHalfMix,
  /// Routed experts with SwiGLU inside the gate/up launch (the gated vector
  /// GEMV, the paired 128-row WMMA tiles). Fallback: the routes that write
  /// gate and up rows (the vector and Q4_K pairs, Experts per projection,
  /// or WmmaAdaptedExperts on the narrow WMMA map), each with its delta,
  /// then SwiGLU and the down projection with its delta.
  kRoutedFused,
  /// EXL3 routed experts (Exl3Experts): the X3 prefill buckets keep gate/up
  /// as FP16 raw dots in bucket order, and the decode route folds the down
  /// scaling into the restore, leaving no activation rows. Fallback:
  /// Exl3AdaptedExperts (the routed GEMV route with the deltas added to the
  /// raw dots between its stages, the activation stored).
  kExl3Routed,
};

/// The roles whose input or output `route` does not materialise.
[[nodiscard]] constexpr AdaptedRoles LoraHiddenRoles(
    LoraFusedRoute route) noexcept {
  using R = adapt::MatrixRole;
  switch (route) {
    case LoraFusedRoute::kQkvEpilogue:
      return RoleBit(R::kAttnQ) | RoleBit(R::kAttnK) | RoleBit(R::kAttnV);
    case LoraFusedRoute::kIndexerDecode:
      return RoleBit(R::kIndexerQ) | RoleBit(R::kIndexerK);
    case LoraFusedRoute::kSsmConvGemm:
      return RoleBit(R::kAttnQkv) | RoleBit(R::kAttnGate);
    case LoraFusedRoute::kSsmHalfMixer:
      return RoleBit(R::kAttnQkv) | RoleBit(R::kAttnGate) |
             RoleBit(R::kSsmAlpha) | RoleBit(R::kSsmBeta);
    case LoraFusedRoute::kAlphaBetaInGdn:
      return RoleBit(R::kSsmAlpha) | RoleBit(R::kSsmBeta);
    case LoraFusedRoute::kSsmOutStaged:
      return RoleBit(R::kSsmOut);
    case LoraFusedRoute::kRouterFused:
      return RoleBit(R::kRouter);
    case LoraFusedRoute::kSharedGatedQ8:
      return RoleBit(R::kSharedGate) | RoleBit(R::kSharedUp);
    case LoraFusedRoute::kSharedDownStaged:
      return RoleBit(R::kSharedDown);
    case LoraFusedRoute::kSharedExl3Mlp:
    case LoraFusedRoute::kSharedSideStream:
      return RoleBit(R::kSharedGate) | RoleBit(R::kSharedUp) |
             RoleBit(R::kSharedDown);
    case LoraFusedRoute::kFfnHalfMix:
      return RoleBit(R::kRouter) | RoleBit(R::kExpertGate) |
             RoleBit(R::kExpertUp) | RoleBit(R::kSharedGate) |
             RoleBit(R::kSharedUp);
    case LoraFusedRoute::kRoutedFused:
    case LoraFusedRoute::kExl3Routed:
      return RoleBit(R::kExpertGate) | RoleBit(R::kExpertUp) |
             RoleBit(R::kExpertDown);
  }
  return ~AdaptedRoles{0};
}

/// Whether a pass adapting `adapted` in the layer may take `route`.
[[nodiscard]] constexpr bool LoraAllows(LoraFusedRoute route,
                                        AdaptedRoles adapted) noexcept {
  return (LoraHiddenRoles(route) & adapted) == 0;
}

}  // namespace gufo::models::qwen4exp::route

#endif  // GUFO_MODELS_QWEN4EXP_ROUTE_POLICY_HPP_
