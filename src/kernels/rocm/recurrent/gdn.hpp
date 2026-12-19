#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "src/core/quant/exl3/input_slabs.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/recurrent/epilogue.hpp"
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

/// The heads of a gated delta mixer. Per token and value head the FP32 state
/// S [values][keys] decays once, then takes `steps` delta updates
/// S += beta_s (v_s - S k_s) k_s^T, each with its own L2-normalized key,
/// value and beta (Gated DeltaProduct; one step is Gated DeltaNet), and the
/// output row is S q / sqrt(keys) after the last. Per token the convolved
/// row is [q (k_heads x keys) | k (k_heads x steps x keys) |
/// v (v_heads x steps x values)] and the alpha/beta row
/// [alpha (v_heads) | beta (v_heads x steps)]. The output row is gated with
/// `gate` before or after its per-head RMSNorm (`order`), whose weights are
/// one row shared by every head or, with `head_weights`, one per head.
struct GdnHeads {
  std::uint32_t keys = kDeltaHeadTile, values = kDeltaHeadTile, steps = 1;
  GateActivation gate = GateActivation::kSigmoid;
  GateOrder order = GateOrder::kNormFirst;
  bool head_weights = false;
  /// The head RMSNorm's epsilon; unset, the call's key/query epsilon.
  std::optional<float> norm_eps;
  /// A square Gated DeltaNet head of width `d` (the form every caller had
  /// before the value width and step count became parameters).
  constexpr GdnHeads(std::uint32_t d = kDeltaHeadTile) : keys(d), values(d) {}
  constexpr GdnHeads(std::uint32_t keys, std::uint32_t values,
                     std::uint32_t steps, GateActivation gate, GateOrder order,
                     bool head_weights, std::optional<float> norm_eps)
      : keys(keys),
        values(values),
        steps(steps),
        gate(gate),
        order(order),
        head_weights(head_weights),
        norm_eps(norm_eps) {}
  [[nodiscard]] constexpr std::uint32_t Channels(std::uint32_t k_heads,
                                                 std::uint32_t v_heads) const {
    return (1 + steps) * k_heads * keys + steps * v_heads * values;
  }
  /// Alpha/beta projection rows per token.
  [[nodiscard]] constexpr std::uint32_t GateRows(std::uint32_t v_heads) const {
    return (1 + steps) * v_heads;
  }
};

/// Recurrent rollback of an n-token speculative batch (n > 1): the batch
/// leaves the live state at its value before the batch and records each
/// token's exact FP32 update (record t in row t, the last token's record
/// after row 0's); RestoreGdnState then replays the kept prefix in place.
/// No inverse, quantization or full-state snapshot. A record holds the
/// normalized keys [k_heads][steps][keys], the decays [v_heads], the betas
/// [v_heads][steps] and the errors v - S k [v_heads][steps][values].
struct GdnRecordLayout {
  std::uint32_t k_heads, v_heads, keys, values, steps;
  constexpr GdnRecordLayout(std::uint32_t k_heads, std::uint32_t v_heads,
                            const GdnHeads& heads)
      : k_heads(k_heads),
        v_heads(v_heads),
        keys(heads.keys),
        values(heads.values),
        steps(heads.steps) {}
  __host__ __device__ constexpr std::size_t Key(std::uint32_t kh,
                                                std::uint32_t step) const {
    return (std::size_t{kh} * steps + step) * keys;
  }
  __host__ __device__ constexpr std::size_t Decay(std::uint32_t h) const {
    return std::size_t{k_heads} * steps * keys + h;
  }
  __host__ __device__ constexpr std::size_t Beta(std::uint32_t h,
                                                 std::uint32_t step) const {
    return Decay(v_heads) + std::size_t{h} * steps + step;
  }
  __host__ __device__ constexpr std::size_t Error(std::uint32_t h,
                                                  std::uint32_t step,
                                                  std::uint32_t row) const {
    return Beta(v_heads, 0) + (std::size_t{h} * steps + step) * values + row;
  }
  __host__ __device__ constexpr std::size_t Floats() const {
    return Error(v_heads, 0, 0);
  }
};
constexpr std::size_t GdnRollbackRecordFloats(std::uint32_t k_heads,
                                              std::uint32_t v_heads,
                                              const GdnHeads& heads) {
  return GdnRecordLayout(k_heads, v_heads, heads).Floats();
}
constexpr std::size_t GdnRollbackRowFloats(std::uint32_t row,
                                           std::uint32_t k_heads,
                                           std::uint32_t v_heads,
                                           const GdnHeads& heads) {
  return (row == 0 ? 2 : 1) * GdnRollbackRecordFloats(k_heads, v_heads, heads);
}
// One step keeps the Gated DeltaNet record: keys, decays, betas, errors.
static_assert(GdnRollbackRecordFloats(16, 48, 128) == 16 * 128 + 48 * 130);
/// Commits `keep` (1..n) tokens of a deferred n-token speculative batch to
/// `state` (stored as `format`), the arithmetic of the recurrence (bit for
/// bit its final state for keep == n). A non-null `src` (same format and
/// size, not overlapping `state` unless equal) is the starting state
/// instead: the result is that of copying src to state first; keep == 0
/// then copies its bits. Heads outside GdnHeadShape (or of zero steps)
/// throw std::invalid_argument here and in RestoreGdnLayers; ApplyGdnChains
/// returns false for them.
void RestoreGdnState(void* state, GdnStateFormat format, RollbackRows snapshots,
                     std::uint32_t keep, std::uint32_t n, std::uint32_t k_heads,
                     std::uint32_t v_heads, const GdnHeads& heads,
                     hipStream_t stream, const void* src = nullptr);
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
                      std::uint32_t v_heads, const GdnHeads& heads,
                      std::size_t conv_elems, hipStream_t stream);
void CopyGdnHistories(std::span<const GdnRestoreLayer> layers,
                      std::size_t conv_elems, hipStream_t stream);

/// Chained recurrent state. A decode pass leaves its update
/// rows (one token's record each, GdnRecordLayout)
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
                    const GdnHeads& heads, hipStream_t stream);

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
/// out [t][GateRows] = SmallGemm(w [GateRows][k], x [t][k]); `out` is the
/// call's `alpha_beta`.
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

/// A gated delta mixer (GdnHeads) over a chunk of tokens for one layer. Runs
/// the causal conv (with rolling `conv_state`, [kernel-1][channels]) and the
/// recurrence on `state` ([v_heads][values][keys]) sequentially over tokens,
/// parallel over heads and value rows. `alpha_beta` holds both projections
/// per token ([t][GateRows]). Outputs the normalized, gated attention rows
/// [tokens][v_heads*values] ready for the output projection. `eps` is the
/// key/query normalization's epsilon.
/// `conv_snapshots` ([n_tokens-1][(kernel-1)*channels]), when populated,
/// receive the convolution history after each proper prefix; the live
/// history holds the full batch. Populated `state_snapshots` (rows of
/// GdnRollbackRowFloats, n_tokens > 1) receive every token's update record
/// instead, and the live recurrent state keeps its value before the batch
/// until RestoreGdnState commits the kept prefix.
/// Scratch: `conv_scratch` (n_tokens * channels), `qn`
/// (n_tokens * k_heads * keys), `kn` (n_tokens * k_heads * steps * keys),
/// `raw` (n_tokens * v_heads * values). The tiled prefill
/// route uses the beginning of `qn` for three normalization factors per
/// token/key head. Both routes use `z` to gate the recurrent output.
/// `state` and `checkpoint.state` are stored as
/// `state_format`. `qkv` rows are `qkv_stride` floats apart and `z` rows
/// `z_stride`, so a stacked [qkv|z] projection feeds both without unpacking. A
/// non-null `out_q8` receives the rows quantized into the W8A8 tiled layout (K
/// = v_heads * values) instead of `out`. With null `out_q8`, a non-null
/// `out_half` receives F16 rows instead of `out`. With both null, a non-null
/// `out_q8_1` also receives the rows' unpadded Q8_1 rows (as
/// ::gufo::hip::ggml::PackRows writes them). `convolved`
/// consumes projection-tiled convolution rows in conv_scratch and
/// fills their remaining boundaries from qkv. It requires null speculative
/// snapshots and the fused row-split route for multiple projection groups.
/// A non-null `out_slabs` with one consumer (F32 `out` rows, 128 values,
/// k == v_heads * values) also receives the rows rotated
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
/// also stores its end state (GdnChain::store). Every kernel takes heads of
/// GdnHeadShape. A `row_split` (prefill) pass without records or chain
/// takes the row-split tile for whole square one-step heads
/// (RowSplitDeltaShape); for other heads a pass of ChunkedDeltaRoute
/// sub-steps runs chunked (LaunchGdnChunks, also for `convolved` rows, whose
/// tile boundaries it convolves first), and any other pass the token-serial
/// route. Other heads return false before launching anything.
bool GatedDeltaNet(const float* qkv, std::uint32_t qkv_stride, const float* z,
                   std::uint32_t z_stride, const float* alpha_beta,
                   const float* conv_w, const float* a, const float* dt,
                   const float* norm_w, float* conv_state, float* conv_scratch,
                   float* qn, float* kn, float* raw, void* state, float* out,
                   void* out_q8, RollbackRows state_snapshots,
                   RollbackRows conv_snapshots, std::uint32_t n_tokens,
                   std::uint32_t k_heads, std::uint32_t v_heads,
                   const GdnHeads& heads, std::uint32_t kernel, bool row_split,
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

/// Sequences one GatedDeltaNetBatch launch takes (one bit of its active
/// mask each) for a convolution of `conv_taps` taps: its four-tap kernel
/// only, so one (no batch) for any other width.
constexpr std::uint32_t GdnBatchLanes(std::uint32_t conv_taps) noexcept {
  return conv_taps == kSsmConvTaps ? 32U : 1U;
}

/// Runs independent sequences selected by the active bit mask. Each sequence
/// supplies its own token count, rollback rows and four-tap history. `items` is
/// device-accessible; inactive requests are untouched. The caller zeros their
/// output rows.
bool GatedDeltaNetBatch(const GdnBatchItem* items, std::uint32_t count,
                        std::uint32_t max_tokens, std::uint32_t active,
                        std::uint32_t qkv_stride, std::uint32_t z_stride,
                        const float* conv_w, const float* a, const float* dt,
                        const float* norm_w, std::uint32_t k_heads,
                        std::uint32_t v_heads, const GdnHeads& heads, float eps,
                        hipStream_t stream, bool stable_conv = false,
                        GdnStateFormat state_format = GdnStateFormat::kFp32);

}  // namespace gufo::hip::recurrent
