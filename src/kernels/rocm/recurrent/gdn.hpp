#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "src/core/quant/exl3/input_slabs.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"
#include "src/kernels/rocm/recurrent/state_format.hpp"

namespace gufo::hip::recurrent {
using exl3::Exl3InputSlabs;
using gemm::WeightType;
hipError_t PrepareGdnModule();

/// Stable per-prefix rollback addresses. Growing the depth does not move
/// existing buffers or invalidate graphs captured for a smaller batch.
struct RollbackRows {
  float** rows{};  ///< mapped host address for building the table
  float** device{};
  std::uint32_t count{};
  __host__ __device__ float* At(std::uint32_t row) const {
    if (row >= count)
      return nullptr;
#if defined(__HIP_DEVICE_COMPILE__)
    return device[row];
#else
    return rows[row];
#endif
  }
};

// Recurrent rollback of an n-token speculative batch (n > 1): the batch
// leaves the live state at its value before the batch and records each
// token's exact FP32 keys/decays/betas/errors (record t in row t, the last
// token's record after row 0's); RestoreGdnState then replays the kept
// prefix in place. No inverse, quantization or full-state snapshot.
constexpr std::size_t GdnRollbackRecordFloats(std::uint32_t k_heads,
                                              std::uint32_t v_heads,
                                              std::uint32_t dim) {
  return std::size_t{k_heads} * dim + v_heads * (dim + 2);
}
constexpr std::size_t GdnRollbackRowFloats(std::uint32_t row,
                                           std::uint32_t k_heads,
                                           std::uint32_t v_heads,
                                           std::uint32_t dim) {
  return (row == 0 ? 2 : 1) * GdnRollbackRecordFloats(k_heads, v_heads, dim);
}
/// Commits `keep` (1..n) tokens of a deferred n-token speculative batch to
/// `state` (stored as `format`), the arithmetic of the recurrence (bit for
/// bit its final state for keep == n). A non-null `src` (same format and
/// size, not overlapping `state` unless equal) is the starting state
/// instead: the result is that of copying src to state first; keep == 0
/// then copies its bits.
void RestoreGdnState(void* state, GdnStateFormat format, RollbackRows snapshots,
                     std::uint32_t keep, std::uint32_t n, std::uint32_t k_heads,
                     std::uint32_t v_heads, hipStream_t stream,
                     const void* src = nullptr);
/// Every linear-attention layer's commit of one speculative batch
/// (RestoreGdnLayers): RestoreGdnState's inputs per layer, and the
/// convolution history row to copy back (conv_src to conv) when a proper
/// prefix is kept, or null.
struct GdnRestoreLayer {
  void* state{};
  const void* src{};
  RollbackRows rows{};
  float* conv{};
  const float* conv_src{};
};
/// One grid row per layer in the resident device descriptor table.
void RestoreGdnLayers(std::span<const GdnRestoreLayer> layers,
                      GdnStateFormat format, std::uint32_t keep,
                      std::uint32_t n, std::uint32_t k_heads,
                      std::uint32_t v_heads, std::size_t conv_elems,
                      hipStream_t stream);
void CopyGdnHistories(std::span<const GdnRestoreLayer> layers,
                      std::size_t conv_elems, hipStream_t stream);

/// Chained recurrent state. A decode pass leaves its update
/// rows (keys, decays, betas and errors in the GdnRollbackRecordFloats layout)
/// in a per-layer ring of kGdnChainSlots instead of storing the state. The
/// state in memory then lacks the `rows` rows from ring slot `start`; the next
/// chained pass replays them with RestoreGdnState's arithmetic before its own
/// rows, and ApplyGdnChains stores them for every other reader. The host
/// flushes (the pass stores the replayed state first) before a pass would take
/// the chain past kGdnChainRows, so a pass never overwrites a slot it replays.
inline constexpr std::uint32_t kGdnChainSlots = 24;
inline constexpr std::uint32_t kGdnChainRows = 16;
static_assert(kGdnChainSlots >= kGdnChainRows + kRecurrentTileRows);
static_assert(kGdnChainSlots <= 32);  // GdnChainWords::round
struct GdnChainWords {
  std::uint32_t start;  ///< first ring slot of the chain
  std::uint32_t rows;   ///< update rows the state in memory still lacks
  std::uint32_t flush;  ///< nonzero: store the replayed state first
  /// Bit s: an FP16 state rounds after the row in slot s (the end of a pass
  /// or of a kept verification prefix), as storing it would have.
  std::uint32_t round;
};
/// GatedDeltaNet's chain of one layer: chained only when both are set.
struct GdnChain {
  const GdnChainWords* words = nullptr;  ///< device, read at run time
  float* ring = nullptr;  ///< [kGdnChainSlots][GdnRollbackRecordFloats]
  /// Unchained speculative pass only: write the update records and still
  /// store the end state in place (a wide verification's inner segment,
  /// which the next segment starts from). The recurrence's arithmetic is
  /// RestoreGdnState's, so the stored state equals the records' replay.
  bool store = false;
  /// With `store`: the end state goes here (same format and size as the
  /// pass's state, not overlapping it) instead of in place; the pass's state
  /// keeps its start (a wide verification's last segment writes the live
  /// state from wide_state_).
  void* store_to = nullptr;
};
/// Every linear-attention layer's chain (ApplyGdnChains).
struct GdnChainLayer {
  void* state;
  const float* ring;
};
/// Stores every layer's state followed by `rows` update rows from ring slot
/// `start` (with the FP16 roundings of `round`), RestoreGdnState's
/// arithmetic, one launch. False, with nothing queued, when there are more rows
/// than ring slots.
bool ApplyGdnChains(std::span<const GdnChainLayer> layers,
                    GdnStateFormat format, std::uint32_t start,
                    std::uint32_t rows, std::uint32_t round,
                    std::uint32_t k_heads, std::uint32_t v_heads,
                    hipStream_t stream);

/// Dilated depthwise causal conv over tokens with SiLU:
/// out[t][c] = silu(sum_k w[c*kernel+k] * in[t - (kernel-1-k)*dilation][c]),
/// where tokens before the chunk come from `history` ([hist][channels],
/// oldest first). `history` is then advanced past the chunk.
/// `snapshots`, when populated, receives the history as it stands after
/// each proper prefix: [n_tokens-1][hist][channels]. The full batch's
/// history remains in `history`.
void PleConv(const float* in, const float* w, float* history, float* out,
             RollbackRows snapshots, std::uint32_t n_tokens,
             std::uint32_t channels, std::uint32_t kernel,
             std::uint32_t dilation, hipStream_t stream);

/// Copies rolling history at a prefix without advancing the live history.
void HistoryPrefix(const float* in, std::uint32_t stride, const float* history,
                   float* destination, std::uint32_t tokens,
                   std::uint32_t channels, std::uint32_t history_rows,
                   hipStream_t stream);

struct GdnCheckpoint {
  void* state = nullptr;  ///< in the pass's GdnStateFormat
  float* history = nullptr;
  std::uint32_t tokens = 0;
};

/// The alpha/beta projection GatedDeltaNet runs itself:
/// out [t][2 * v_heads] = SmallGemm(w [2 * v_heads][k], x [t][k]); `out` is
/// the call's `alpha_beta`.
struct GdnAlphaBeta {
  const void* w = nullptr;
  WeightType type = WeightType::kF32;
  const float* x = nullptr;
  std::uint32_t k = 0;
  float* out = nullptr;
};
/// The fused decode launch's alpha/beta dots (`rows` weight rows per token,
/// one wave per dot, ProjectDot's order) for `tokens` input rows of a pass
/// that projects them on their own: a batched row equals the fused one.
bool GdnAlphaBetaRows(const GdnAlphaBeta& projection, std::uint32_t tokens,
                      std::uint32_t rows, hipStream_t stream);
/// Bytes of the zeroed device state GatedDeltaNet's fused decode launch takes.
std::size_t GdnFusedStateBytes();

/// Gated DeltaNet over a chunk of tokens for one layer. Runs the causal
/// conv (with rolling `conv_state`, [kernel-1][channels]) and the recurrence
/// on `state` ([v_heads][d][d]) sequentially over tokens, parallel over heads
/// and value dims. `alpha_beta` holds both projections per token:
/// [t][alpha(v_heads) | beta(v_heads)]. Outputs the normalized,
/// sigmoid-gated attention rows [tokens][v_heads*d] ready for the output
/// projection.
/// `conv_snapshots` ([n_tokens-1][(kernel-1)*channels]), when populated,
/// receive the convolution history after each proper prefix; the live
/// history holds the full batch. Populated `state_snapshots` (rows of
/// GdnRollbackRowFloats, n_tokens > 1) receive every token's update record
/// instead, and the live recurrent state keeps its value before the batch
/// until RestoreGdnState commits the kept prefix.
/// Scratch: `conv_scratch` (n_tokens * channels), `qn`/`kn`
/// (n_tokens * k_heads * d), `raw` (n_tokens * v_heads * d). The tiled prefill
/// route uses the beginning of `qn` for three normalization factors per
/// token/key head. Both routes use `z` to gate the recurrent output.
/// `state` and `checkpoint.state` are stored as
/// `state_format`. `qkv` rows are `qkv_stride` floats apart and `z` rows
/// `z_stride`, so a stacked [qkv|z] projection feeds both without unpacking. A
/// non-null `out_q8` receives the rows quantized into the W8A8 tiled layout (K
/// = v_heads * d) instead of `out`. With null `out_q8`, a non-null `out_half`
/// receives F16 rows instead of `out`. With both null, a non-null `out_q8_1`
/// also receives the rows' unpadded Q8_1 rows (as
/// ::gufo::hip::ggml::PackRows writes them; d == 128). `convolved`
/// consumes projection-tiled convolution rows in conv_scratch and
/// fills their remaining boundaries from qkv. It requires null speculative
/// snapshots and the fused row-split route for multiple projection groups.
/// A non-null `out_slabs` with one consumer (F32 `out` rows, d == 128,
/// k == v_heads * d) also receives the rows rotated
/// for the EXL3 output projection; its count is zeroed when it does not.
/// A non-null `fused_state` (GdnFusedStateBytes of zeroed device memory,
/// zero again after) runs a decode pass of one to eight rows with F32 rows
/// (no `out_q8`/`out_half`, slabs, checkpoint or `stable_conv`) in one
/// launch with the same values. A non-null `projection.w` computes
/// `alpha_beta` first (F32/F16/BF16 weights; `projection.out` must be
/// `alpha_beta`): inside that launch when it runs, else as SmallGemm. A
/// non-null `fused_route` reports whether the fused launch ran.
/// A `chain` with both pointers set chains the state (GdnChainWords): the
/// pass replays the chain, stores the state only on a flush, writes its
/// update rows to the ring (not to `state_snapshots`, which must be empty)
/// and leaves the state otherwise as it was. Only decode passes of one to
/// eight rows without checkpoint, prefill route or wider convolution take
/// it; for any other pass the call returns false before launching anything.
/// A `chain` with only `store` set keeps a speculative pass's records and
/// also stores its end state (GdnChain::store). Every kernel takes 128-wide
/// heads: any other `d` returns false before launching anything.
bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, void* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   std::uint32_t d, std::uint32_t kernel, bool row_split,
                   bool convolved, float eps, hipStream_t stream,
                   __half* out_half = nullptr, GdnCheckpoint checkpoint = {},
                   std::uint32_t out_half_stride = 0, void* out_q8_1 = nullptr,
                   bool stable_conv = false,
                   Exl3InputSlabs* out_slabs = nullptr,
                   GdnStateFormat state_format = GdnStateFormat::kFp32,
                   void* fused_state = nullptr, GdnAlphaBeta projection = {},
                   bool* fused_route = nullptr, GdnChain chain = {});

/// Private rows for one request in a decode batch. Scratch regions and all
/// recurrent/history/rollback buffers must be disjoint between requests.
struct GdnBatchItem {
  const float* qkv;
  const float* z;
  const float* alpha_beta;
  float* conv_state;
  float* conv_scratch;
  float* qn;
  float* kn;
  float* raw;
  void* state;  ///< in the batch's GdnStateFormat
  float* out;
  RollbackRows state_snapshots;
  RollbackRows conv_snapshots;
  std::uint32_t n_tokens;
};

/// Runs independent sequences selected by the active bit mask. Each sequence
/// supplies its own token count, rollback rows and four-tap history. `items` is
/// device-accessible; inactive requests are untouched. The caller zeros their
/// output rows.
bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, float eps, hipStream_t stream,
                        bool stable_conv = false,
                        GdnStateFormat state_format = GdnStateFormat::kFp32);

}  // namespace gufo::hip::recurrent
