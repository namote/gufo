#pragma once

#include <hip/hip_runtime.h>

#include <span>

#include "src/core/quant/exl3/input_slabs.hpp"
#include "src/kernels/rocm/attention/rope.hpp"
#include "src/kernels/rocm/attention/selected_shape.hpp"
#include "src/kernels/rocm/gemm/weight_type.hpp"
#include "src/kernels/rocm/kv/kvarn_shape.hpp"
#include "src/kernels/rocm/kv/kvarn_view.hpp"

namespace gufo::hip::attention {

using exl3::Exl3InputSlabs;
using gemm::WeightType;

/// Indexer keys are stored one row per `ratio` tokens (the selection block;
/// ratio 1 keeps one key per token). K/V rows (one per token) and key rows
/// share a session's block table (src/core/hip/kv_block_table.hpp): logical
/// block b holds tokens [256 b, 256 b + 256) and key rows
/// [256 b / ratio, 256 (b + 1) / ratio). Every `kv_blocks`
/// argument below is that table, or null for contiguous rows indexed by
/// position. IndexerKeyRatio (selected_shape.hpp) is the ratio's rule.

/// Rotates the K and V rows of positions [*start_pos, *start_pos + n_tokens)
/// in a KVarN FP16 sink/tail ring (KvarnPlaneRow, rows of kv_heads x width
/// halves) in place by the normalized Hadamard.
/// With `staging_first` other than kKvarnRingRows the rows are a contiguous
/// staging buffer whose row 0 holds that position. Each block rotates up to
/// four KV heads.
void RotateKvRows(__half* k_rows, __half* v_rows, std::uint32_t n_tokens,
                  std::uint32_t kv_heads, const std::uint32_t* start_pos,
                  hipStream_t stream,
                  std::uint32_t staging_first = kKvarnRingRows,
                  unsigned width = KvarnTileWidth(8));

/// Rotates `rows` FP32 rows of the resident head width in place by the
/// normalized Hadamard: the queries into, and the attention context out of, the
/// KVarN frame.
void RotateHeadRows(float* x, std::uint32_t rows, hipStream_t stream,
                    unsigned width = KvarnTileWidth(8));

/// UnpackQGate's query half, RmsNormRows (gamma), Rope and, with `rotate`,
/// RotateHeadRows of every (token, head) row in one pass, each in
/// the separate kernel's arithmetic: q[t][h] from the packed [q | gate] head
/// pairs of qg. Non-null `gate` also receives the gate half. Returns false
/// (launching nothing) for unsupported head/rotary geometry.
bool SupportsAttentionQuery(const float* gamma, std::uint32_t rows,
                            std::uint32_t d, std::uint32_t rotary_dim);
bool AttentionQueryRows(const float* qg, std::uint32_t qg_stride,
                        const float* gamma, float* q, float* gate,
                        std::uint32_t n_tokens, std::uint32_t heads,
                        std::uint32_t d, std::uint32_t rotary_dim,
                        const std::uint32_t* start_pos, float theta, float eps,
                        bool rotate, hipStream_t stream, const DeviceRope* rope,
                        const YarnRope& yarn);
/// RotateHeadRows of the context rows, then SigmoidMul by the gate half of
/// the packed qg rows (UnpackQGate's layout), in one pass.
/// Non-empty `slabs` (one consumer, k == heads * 256) also receive the
/// gated context rotated for the EXL3 output projection; returns whether
/// they were written.
bool GateRotatedContext(float* ctx, const float* qg, std::uint32_t qg_stride,
                        std::uint32_t n_tokens, std::uint32_t heads,
                        hipStream_t stream, const Exl3InputSlabs& slabs = {},
                        unsigned width = KvarnTileWidth(8));

/// Splits the interleaved [q|gate] projection (rows `qg_stride` apart) into
/// q [t][heads][d] and gate [t][heads*d]. With non-null `k`, the row
/// continues with k and v (`kv_width` each), copied out contiguously. A null
/// `gate` reads ungated rows (query heads d wide, then k and v).
void UnpackQGate(const float* qg, std::size_t qg_stride, float* q, float* gate,
                 float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream);

/// Unpacks a stacked Q/gate/K/V projection, normalizes and rotates Q/K,
/// and writes the F16 caches. Returns false for heads wider than 256.
/// With zero query heads, packed contains only K/V and q/gate may be null.
/// A null `gate` (`gated` false) reads ungated rows: query heads d wide
/// instead of [q | gate] pairs. A zero `rotary_dim` leaves Q/K unrotated.
/// With yarn enabled, applies static YaRN (see rope_scaling.hpp).
/// Non-null `k_src` and `v_src` ([t][kv_heads * d] rows, both or neither)
/// supply K/V from split projections; packed then holds only [q|gate].
bool SupportsAttentionPrep(std::uint32_t stride, std::uint32_t heads,
                           std::uint32_t kv_heads, std::uint32_t d,
                           std::uint32_t rotary_dim, bool split,
                           bool gated = true);
bool PrepareAttention(
    const float* packed, std::uint32_t stride, const float* q_gamma,
    const float* k_gamma, float* q, float* gate, __half* k_cache,
    __half* v_cache, std::uint32_t n_tokens, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t rotary_dim,
    const std::uint32_t* start_pos, float theta, float eps, hipStream_t stream,
    const DeviceRope* rope = nullptr, bool prefill = false,
    const YarnRope& yarn = {}, const std::uint32_t* kv_blocks = nullptr,
    const float* k_src = nullptr, const float* v_src = nullptr);

/// NEOX partial rotary on x [t][heads][d] at positions start_pos + t.
/// Positions are read from device memory (`start_pos` points at the
/// session's control block) so a captured decode graph replays at any
/// position.
/// With yarn enabled, applies static YaRN (see rope_scaling.hpp).
void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const DeviceRope* rope = nullptr, const YarnRope& yarn = {});

/// Stores raw indexer rows in a power-of-two ring of `capacity` rows.
void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream);

/// Stores indexer key rows of the keys the batch completes,
/// [*first_block, (*start_pos + n_tokens) / ratio): mean over `ratio` raw
/// keys, the caller's normalization (RMSNorm with gamma; with a non-null
/// `beta`, the centred affine LayerNorm of the norm family: gamma and bias),
/// rotary at the block start position (none for a zero rotary_dim), then one
/// rounding to F16 for scoring.
/// Raw keys are a power-of-two ring ([pos % capacity][dim] f32). A zero
/// `capacity` (ratio 1 only) reads them as produced: this pass's rows,
/// [pos - *start_pos][dim], and the blocks stored are the pass's own
/// positions (`first_block` is not read).
/// `grid_blocks` bounds how many blocks one launch
/// can pool (a device-side bound is not available at launch time).
/// With yarn enabled, applies static YaRN (see rope_scaling.hpp).
void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const DeviceRope* rope = nullptr,
                       const YarnRope& yarn = {},
                       const std::uint32_t* kv_blocks = nullptr,
                       const float* beta = nullptr);

/// Bytes of the zeroed device state IndexerDecodeFused takes.
std::size_t IndexerFusedStateBytes();

struct IndexerFusedArgs {
  const void* wk;  ///< key projection [dim][k]
  const void* wq;  ///< query projection [heads * dim][k], same type
  WeightType type;
  const float* x;  ///< [n_tokens][k]
  std::uint32_t k;
  float* ik;    ///< raw keys [n_tokens][dim]
  float* iq;    ///< normalized, rotated queries [n_tokens][heads][dim]
  float* ring;  ///< raw key ring [capacity][dim]
  const float* q_gamma;
  const float* k_gamma;
  __half* blocks;  ///< pooled block keys (PooledRow through kv_blocks)
  const std::uint32_t* first_block;
  const std::uint32_t* start_pos;
  std::uint32_t n_tokens, heads, dim, ratio, rotary_dim;
  float theta, eps;
  std::uint32_t capacity;     ///< ring rows, a power of two
  std::uint32_t pool_blocks;  ///< PoolIndexerBlocks' grid_blocks
  const DeviceRope* rope;
  YarnRope yarn;
  const std::uint32_t* kv_blocks;  ///< PoolIndexerBlocks' kv_blocks
  void* state;  ///< IndexerFusedStateBytes() of zeroed device memory
  /// False: ik and iq already hold the raw projections (wk, wq, type, x and
  /// k are unused) and the launch runs only the store, norm/RoPE and pool.
  bool project{true};
};

/// One launch for a sparse decode pass's indexer: the key
/// and query projections (SmallGemm's whole-pass rows), StoreRows of the
/// keys, RmsNormRows and Rope of the queries and PoolIndexerBlocks, with the
/// same values; with project false, the same launch without the
/// projections (EXL3 models, whose index_qk_proj runs before it). Each
/// stream that launches it needs its own state. Returns false without
/// launching for a shape it does not cover. Blocks of a range wait on the
/// previous range's counter and assume in-order block dispatch, as
/// RouterFused does.
inline constexpr unsigned kIndexerRowVariants = 8;
using IndexerLaunch = bool (*)(const IndexerFusedArgs&, hipStream_t);
IndexerLaunch ResolveIndexer(const IndexerFusedArgs& args);
bool IndexerDecodeFused(const IndexerFusedArgs& args, hipStream_t stream);

/// Per query t (position *start_pos + first_token + t): scores every
/// complete block below its own tail, keeps the `budget` highest, and
/// writes a visibility bitmap (`mask_words` uint32 per query, bit b = block
/// b visible). Every block is visible when the count fits the budget.
/// A block's score is sum_h w_h ReLU(q_h . k_b): w_h = 1 for null
/// `weights`, else weights[t][h] (any sign, F32). Equal scores keep the
/// lower block. Ratio 1 selects single tokens: the query's own position is
/// then a complete block, selected like any other.
/// Queries retain F32 precision; cache keys are F16. Scores
/// still accumulate in FP32. `scores` holds n_tokens * max_blocks floats;
/// blocks past max_blocks are neither scored nor selected, whatever the
/// device position (`mask_words` * 32 must cover max_blocks).
/// `live_blocks`, when nonzero, bounds the complete blocks of the last
/// query (eager launches only: a captured graph must cover max_blocks).
/// One wave scores each key of a general head geometry.
void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream,
                  std::uint32_t live_blocks = 0,
                  const std::uint32_t* kv_blocks = nullptr,
                  const float* weights = nullptr);

using SelectionLaunch = decltype(&SelectBlocks);
struct SelectionPlan {
  SelectionLaunch narrow, wide;
  SelectionLaunch For(unsigned rows) const { return rows <= 4 ? narrow : wide; }
};
SelectionPlan ResolveSelection(unsigned heads, unsigned dim);
/// Per-token attention (decode and narrow batches). With `partials`
/// (n_tokens * heads * splits * (d + 2) floats) the key tiles are split
/// across `splits` blocks per row and merged in a second launch.
/// With `lists` (n_tokens * list_capacity entries), `counts` (n_tokens) and a
/// mask, each row's selected blocks are first compacted once into `lists`;
/// `list_capacity` is the selection budget (blocks per row). The key sweep
/// then reads the budget, not the mask row (at ratio 1 and 1M positions a
/// mask row is 128 KiB, its list 8 KiB). Null lists use the mask walk.
/// Complete blocks past a row's `mask_words` * 32 bits are not selected,
/// whatever the device position; keys up to the position must exist.
/// Nonzero dense_prefix forces queries at earlier absolute positions through
/// the dense sweep even if this chunk also contains sparse queries (EXL3).
/// KVarN reads records at the head width validated at load.
void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream, std::uint32_t* lists = nullptr,
               std::uint32_t* counts = nullptr, std::uint32_t list_capacity = 0,
               const std::uint32_t* kv_blocks = nullptr,
               const KvarnReadView* kvarn = nullptr,
               std::uint32_t dense_prefix = 0);

/// Causal WMMA over dense keys, selected tokens or selected four-token
/// blocks. KVarN query tiles must not cross a read window. With last_only,
/// only the last query tile is written. A nonzero gate_stride reads packed
/// [query,gate] head pairs from the token rows.
bool WmmaCausalAttention(
    const float* q, const float* gate, const __half* k_cache,
    const __half* v_cache, const std::uint32_t* mask, std::uint32_t mask_words,
    float* out, std::uint32_t n_tokens, std::uint32_t start_pos,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t d,
    std::uint32_t ratio, hipStream_t stream, bool last_only = false,
    const std::uint32_t* kv_blocks = nullptr,
    const KvarnReadView* kvarn = nullptr, std::uint32_t gate_stride = 0);

/// One session's rows of a gathered per-query launch: its query rows
/// ([row][heads][d]), context rows, mask rows ([row][mask_words]; null when
/// the session attends densely), positions (`*start_pos`) and cache (FP16
/// planes with their block table, or the KVarN view), as its own Attention
/// launch takes them. `shape` is that launch's PerQueryClass.
struct GatheredQueries {
  const float* q{};
  float* out{};
  const std::uint32_t* mask{};
  const std::uint32_t* start_pos{};
  const __half* k_cache{};
  const __half* v_cache{};
  const std::uint32_t* kv_blocks{};
  KvarnReadView kvarn{};
  std::uint32_t rows{};
  unsigned shape{};
};
/// Items one gathered launch carries (its descriptor array, which sets the
/// launch granularity: a packed pass's kBatchSessions sessions fill one
/// launch); more items launch again, so it bounds no pass.
inline constexpr unsigned kGatheredQueryItems = 8;

/// Attention of several sessions' rows (decode or verification rows of one
/// packed pass) in one launch per run of consecutive items of one shape (at
/// most kGatheredQueryItems items) plus its split merge. Every row computes
/// what its session's own Attention launch of that shape computes, to the
/// bit. Items take consecutive rows of the gathered scratch in order:
/// `partials` holds rows * heads * splits * (d + 2) floats, and for compact
/// shapes `lists` rows * list_capacity and `counts` rows entries, rows
/// being the items' total. Requires TiledPerQueryShape, splits > 1 and the
/// merge bit in every shape; throws std::invalid_argument otherwise.
void GatheredAttention(std::span<const GatheredQueries> items,
                       std::uint32_t mask_words, float* partials,
                       std::uint32_t splits, std::uint32_t* lists,
                       std::uint32_t* counts, std::uint32_t list_capacity,
                       std::uint32_t heads, std::uint32_t kv_heads,
                       std::uint32_t d, std::uint32_t ratio, int kvarn_bits,
                       std::uint32_t dense_prefix, hipStream_t stream);

using PerQueryLaunch = decltype(&Attention);
PerQueryLaunch ResolvePerQuery(unsigned shape, int kvarn_bits,
                               std::uint32_t heads, std::uint32_t kv_heads,
                               std::uint32_t dim);

using WmmaLaunch = decltype(&WmmaCausalAttention);
// Select the compiled head count, mask and KV representation at plan creation.
// A zero bit width selects FP16. A profile without a WMMA family returns null.
WmmaLaunch ResolveWmmaAttention(WmmaPrefill profile, bool masked,
                                int kvarn_bits);

hipError_t PrepareSelected();
hipError_t PrepareSelection();
hipError_t PrepareInputs();

}  // namespace gufo::hip::attention
