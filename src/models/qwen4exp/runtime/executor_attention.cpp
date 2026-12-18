// Full attention layers: FP16 K/V and KVarN.

#include "src/families/decoder/operands.hpp"
#include "src/kernels/rocm/attention/paged.hpp"
#include "src/kernels/rocm/kv/ring_copy.hpp"
#include "src/models/qwen4exp/kernels/rocm/attention_launch.hpp"
#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

void PrepareAttentionKv(float* k, const float* v, const float* k_gamma,
                        __half* k_cache, __half* v_cache,
                        std::uint32_t n_tokens, std::uint32_t kv_heads,
                        std::uint32_t d, std::uint32_t rotary_dim,
                        const std::uint32_t* start_pos, float theta, float eps,
                        hipStream_t stream,
                        const qwen::vision::DeviceRope* rope,
                        const YarnRope& yarn, const std::uint32_t* kv_blocks) {
  RmsNormRows(k, k_gamma, k, n_tokens * kv_heads, d, 1, eps, stream);
  Rope(k, n_tokens, kv_heads, d, rotary_dim, start_pos, theta, stream, rope,
       yarn);
  hip::kv::StoreHalfRows(k, v, k_cache, v_cache, n_tokens, kv_heads * d,
                         start_pos, stream, kv_blocks);
}

using core::plan::BoundLaunch;
using core::plan::Shape;

struct Executor::AttentionLayer {
  std::shared_ptr<const route::AttentionPrograms> programs;
  Exl3InputSlabs decode_slabs;
  std::array<std::array<hip::attention::IndexerLaunch,
                        hip::attention::kIndexerRowVariants>,
             2>
      index{};
  hip::attention::SelectionPlan selection{};
  IndexerFusedArgs index_args;
  std::array<WmmaLaunch, 2> wmma;
  std::array<PerQueryLaunch, route::kPerQueryClasses> query;
  KvarnQuantizers quantizers;
  unsigned term_key{};
  bool stacked{};
  std::uint32_t stride{};
};

struct Executor::AttentionCall {
  Executor& exec;
  const DeviceLayer& l;
  Session::AttentionState& s;
  const AttentionLayer& layer;
  const route::AttentionProgram& program;
  const route::AttentionPass pass;
  const float* x;
  float* out;
  const std::uint32_t *pos, *first_block;
  std::uint32_t pool_grid, max_context;
  std::string* error_msg;
  const std::uint16_t* mixed_rotated;
  ConvertedRows mixed;
  AttentionGather* gather;
  const Config& c = exec.config();
  const Scratch& b = exec.s_;
  const bool stage = program.layout.staged, stacked = layer.stacked,
             packed_gate = program.layout.packed_gate,
             split = !MatrixRows(pass.rows);
  const hip::attention::KvarnCellPass* kvarn = s.kvarn_pass;
  const std::uint32_t n_tokens = pass.rows, start_pos = pass.start,
                      end = start_pos + n_tokens, q_dim = c.AttentionQDim(),
                      kv_row = c.AttentionKvDim(),
                      index_capacity = s.index_capacity, stride = layer.stride;
  const std::size_t count = std::size_t{n_tokens} * q_dim;
  const std::size_t stage_offset =
      stage ? std::size_t{kvarn->staging_first} * kv_row : 0;
  __half* write_k = stage   ? exec.kvarn_staging_k_ - stage_offset
                    : kvarn ? s.kvarn_k
                            : s.k_cache;
  __half* write_v = stage   ? exec.kvarn_staging_v_ - stage_offset
                    : kvarn ? s.kvarn_v
                            : s.v_cache;
  const std::uint32_t* write_rows = stage   ? nullptr
                                    : kvarn ? KvarnFp16Rows()
                                            : s.kv_blocks;
  const std::uint32_t* mask = program.layout.sparse ? b.mask : nullptr;
  const hipStream_t istream =
      program.layout.side ? exec.runtime_.projection.stream() : exec.stream_;
  const ProjectionLaunch ilaunch{
      istream, program.layout.side ? exec.exl3_side_ : exec.exl3_, nullptr,
      mixed};
  const ProjectionLaunch main{exec.stream_, exec.exl3_, nullptr, mixed};
  Exl3InputSlabs slabs = layer.decode_slabs;
  const ProjectionLaunch output{exec.stream_, exec.exl3_,
                                program.layout.rotated ? slabs.out : nullptr};
  const KvarnReadView view{.k_fp16 = s.kvarn_k,
                           .v_fp16 = s.kvarn_v,
                           .k_staging = stage ? exec.kvarn_staging_k_ : nullptr,
                           .v_staging = stage ? exec.kvarn_staging_v_ : nullptr,
                           .staging_first = kvarn ? kvarn->staging_first : 0,
                           .records = s.kvarn_records,
                           .blocks = s.kv_blocks,
                           .quant_end = 0,
                           .kv_heads = c.num_kv_heads,
                           .bits = exec.options_.kvarn_bits,
                           .cells = stage};
  Q8Input xq{x, nullptr, n_tokens, c.hidden_size};
  std::array<Shape, 4> tiles{};
  MixerProjection input() const {
    return {exec, l, main, x, xq, n_tokens, error_msg};
  }
  bool load_staging_lead(const BoundLaunch&) {
    return Check(
        hip::kv::CopyRingRows(
            s.kvarn_k, s.kvarn_v, exec.kvarn_staging_k_, exec.kvarn_staging_v_,
            kv_row, kvarn->staging_first, kKvarnRingTokens,
            {kvarn->staging_first, start_pos}, {}, false, exec.stream_),
        "KVarN staging lead", error_msg);
  }
  bool project_shared_index(const BoundLaunch&) {
    return exec.Exl3DensePrefill({&l.indexer_q, &l.indexer_k}, {b.iq, b.ik}, x,
                                 n_tokens, error_msg);
  }
  bool project_index_slices(const BoundLaunch&) {
    return exec.DenseSharedSlices(ilaunch, l.indexer_k, b.ik, l.indexer_q, b.iq,
                                  x, n_tokens, error_msg);
  }
  void store_index_keys(const BoundLaunch&) {
    StoreRows(b.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, istream);
  }
  bool project_index_query(const BoundLaunch&) {
    return exec.Dense(ilaunch, l.indexer_q, x, b.iq, n_tokens, error_msg);
  }
  void norm_index_query(const BoundLaunch&) {
    RmsNormRows(b.iq, l.indexer_q_norm.f32(), b.iq, n_tokens * c.indexer_heads,
                c.indexer_head_dim, 1, c.rms_eps, istream);
  }
  void rope_index_query(const BoundLaunch&) {
    Rope(b.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim, pos,
         c.rope_theta, istream, s.rope, exec.yarn_);
  }
  void pool_index_keys(const BoundLaunch&) {
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, istream, s.rope, exec.yarn_, s.kv_blocks);
  }
  void select_blocks(const BoundLaunch&) {
    // Align score rows to full cache lines. The selector still
    // considers only complete causal blocks, so padding cannot change
    // the ranking. Wide prefill is never captured: compact score rows
    // to the populated context. Graphs retain the maximum stride for
    // replay at later positions.
    const auto score_context =
        n_tokens > kVecBatch ? start_pos + n_tokens : max_context;
    const std::uint32_t blocks =
        (score_context + c.compress_ratio - 1) / c.compress_ratio;
    const std::uint32_t max_blocks = (blocks + 31) / 32 * 32;
    // Query rows are independent; rounding down to a power of two
    // wasted up to half the bounded scratch and doubled launches above
    // 160K.
    const auto select_chunk = static_cast<std::uint32_t>(
        std::min(std::size_t{512}, exec.select_score_floats_ / max_blocks));
    // Catch-up consumes only the final attention tile. Cover its masks
    // even when the dense/sparse boundary shifts the four-query sparse
    // groups.
    const auto first_query =
        pass.last_only && n_tokens > 16 ? n_tokens - 16 : 0U;
    for (std::uint32_t t0 = first_query; t0 < n_tokens; t0 += select_chunk) {
      const std::uint32_t n = std::min(select_chunk, n_tokens - t0);
      // Batches wider than kVecBatch are never captured, so the host
      // position bounds the scored range (a replayed graph must cover
      // max_blocks).
      const std::uint32_t live =
          n_tokens > kVecBatch ? (start_pos + t0 + n) / c.compress_ratio : 0;
      layer.selection.For(n)(
          b.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                     c.indexer_head_dim,
          s.block_k, b.mask + static_cast<std::size_t>(t0) * exec.mask_words_,
          b.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
          c.compress_ratio, c.indexer_top_k / c.compress_ratio,
          exec.mask_words_, max_blocks, istream, live, s.kv_blocks, nullptr);
    }
  }
  void prepare_half_input(const BoundLaunch&) {
    if (!mixed.half) {
      exec.PrepareHalfInput(exec.stream_, x, n_tokens, l.attn_qkv.cols);
      mixed.half = static_cast<const __half*>(b.x_half);
    }
  }
  bool fused_qkv(const BoundLaunch&) {
    if (AttentionF16Gemm(l.attn_qkv.data, mixed.half, l.attn_q_norm.f32(),
                         l.attn_k_norm.f32(), b.q, b.attn_gate, write_k,
                         write_v, n_tokens, pos, c.rope_theta, c.rms_eps,
                         exec.stream_, s.rope, exec.yarn_, write_rows,
                         c.num_heads, c.num_kv_heads, l.attn_qkv.cols))
      return true;
    AssignError(error_msg, "fused attention projection failed");
    return false;
  }
  bool stacked_qkv(const BoundLaunch&) {
    return exec.Dense(main, l.attn_qkv, x, b.qg, n_tokens, error_msg);
  }
  bool grouped_qkv(const BoundLaunch&) {
    return exec.Exl3Group({&l.attn_q, &l.attn_k, &l.attn_v}, {b.qg, b.k, b.v},
                          x, n_tokens, error_msg, 0, mixed_rotated);
  }
  bool quantize_input(const BoundLaunch&) {
    return exec.Quantize(exec.stream_, x, n_tokens, c.hidden_size, &xq,
                         error_msg, mixed.q8);
  }
  bool add_qkv_terms(const BoundLaunch&) {
    return exec.ProjectionTerms(exec.stream_, exec.InputTermWeights(l),
                                {b.qg, b.k, b.v}, x, n_tokens, error_msg);
  }
  bool prepare_queries(const BoundLaunch&) {
    return AttentionQueryRows(b.qg, stride, l.attn_q_norm.f32(), b.q,
                              packed_gate ? nullptr : b.attn_gate, n_tokens,
                              c.num_heads, c.head_dim, c.rotary_dim, pos,
                              c.rope_theta, c.rms_eps, kvarn != nullptr,
                              exec.stream_, s.rope, exec.yarn_);
  }
  bool prepare_qkv(const BoundLaunch&) {
    return PrepareAttention(
        b.qg, stride, l.attn_q_norm.f32(), l.attn_k_norm.f32(), b.q,
        b.attn_gate, write_k, write_v, n_tokens, c.num_heads, c.num_kv_heads,
        c.head_dim, c.rotary_dim, pos, c.rope_theta, c.rms_eps, exec.stream_,
        s.rope, prefill_phase, exec.yarn_, write_rows, stacked ? nullptr : b.k,
        stacked ? nullptr : b.v);
  }
  void unpack(const BoundLaunch&) {
    UnpackQGate(b.qg, stride, b.q, b.attn_gate, stacked ? b.k : nullptr,
                stacked ? b.v : nullptr, n_tokens, c.num_heads, c.head_dim,
                stacked ? kv_row : 0, exec.stream_);
  }
  void prefetch(const BoundLaunch&) {
    exec.PrefetchWeights(n_tokens, &exec.DecodeMixerDown(l.hc_ffn),
                         kPrefetchMixerBytes, &l.attn_out,
                         kPrefetchOutputBytes);
  }
  families::decoder::QkOperands heads() const {
    return {{b.q, l.attn_q_norm.f32(), c.num_heads},
            {b.k, l.attn_k_norm.f32(), c.num_kv_heads}};
  }
  template<bool Key>
  void norm_head() {
    const auto h = heads().Head<Key>();
    RmsNormRows(h.values, h.scale, h.values, n_tokens * h.heads, c.head_dim, 1,
                c.rms_eps, exec.stream_);
  }
  template<bool Key>
  void rope_head() {
    const auto h = heads().Head<Key>();
    Rope(h.values, n_tokens, h.heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, exec.stream_, s.rope, exec.yarn_);
  }
  void store_keys(const BoundLaunch&) {
    StoreKv(b.k, write_k, n_tokens, kv_row, pos, exec.stream_, write_rows);
  }
  void store_values(const BoundLaunch&) {
    StoreKv(b.v, write_v, n_tokens, kv_row, pos, exec.stream_, write_rows);
  }
  void rotate_kv(const BoundLaunch&) {
    RotateKvRows(stage ? exec.kvarn_staging_k_ : s.kvarn_k,
                 stage ? exec.kvarn_staging_v_ : s.kvarn_v, n_tokens,
                 c.num_kv_heads, pos, exec.stream_,
                 stage ? kvarn->staging_first : kKvarnRingRows, c.head_dim);
  }
  void quantize_boundary(const BoundLaunch&) {
    layer.quantizers.boundary(s.kvarn_k, s.kvarn_v, s.kvarn_records,
                              s.kv_blocks, c.num_kv_heads, pos, n_tokens,
                              exec.stream_);
  }
  bool clear_context(const BoundLaunch&) {
    return Check(hipMemsetAsync(b.ctx, 0, count * sizeof(float), exec.stream_),
                 "partial attention output initialization", error_msg);
  }
  void rotate_queries(const BoundLaunch&) {
    RotateHeadRows(b.q, n_tokens * c.num_heads, exec.stream_, c.head_dim);
  }
  void quantize_groups(const BoundLaunch&) {
    const std::uint32_t first =
        std::max(1U, kvarn->quant_first >> hip::kKvarnGroupShift);
    const std::uint32_t complete = end >> hip::kKvarnGroupShift;
    if (complete > first)
      layer.quantizers.groups(exec.kvarn_staging_k_, exec.kvarn_staging_v_, 0,
                              s.kvarn_records, 0, s.kv_blocks, c.num_kv_heads,
                              1, first, complete - first, exec.stream_,
                              kvarn->staging_first);
  }
  template<bool SparseTile>
  bool wmma_tile(const Shape& tile, const std::uint32_t* tile_mask) {
    const auto first = tile.first_row;
    const auto gate_stride = !kvarn && packed_gate ? 2 * q_dim : 0;
    const families::decoder::AttentionOperands ports{b.q, nullptr, nullptr,
                                                     kvarn ? nullptr
                                                     : gate_stride
                                                         ? b.qg + c.head_dim
                                                         : b.attn_gate,
                                                     b.ctx};
    const auto row =
        ports.Rows(first, q_dim, kv_row, gate_stride ? gate_stride : q_dim);
    return layer.wmma[SparseTile](
        row.q, row.gate, kvarn ? nullptr : s.k_cache,
        kvarn ? nullptr : s.v_cache, tile_mask, exec.mask_words_, row.out,
        tile.rows, start_pos + first, c.num_heads, c.num_kv_heads, c.head_dim,
        c.compress_ratio, exec.stream_, pass.last_only && !pass.checkpoint,
        s.kv_blocks, kvarn ? &view : nullptr, gate_stride);
  }
  template<unsigned Class>
  void per_query(const BoundLaunch&) {
    layer.query[Class](
        b.q, kvarn ? nullptr : s.k_cache, kvarn ? nullptr : s.v_cache, mask,
        exec.mask_words_, b.ctx, split ? b.attn_partials : nullptr, kAttnSplits,
        n_tokens, pos, c.num_heads, c.num_kv_heads, c.head_dim,
        c.compress_ratio, exec.stream_, split ? b.attn_lists : nullptr,
        split ? b.attn_counts : nullptr,
        c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
        s.kv_blocks, kvarn ? &view : nullptr,
        exec.format_.dense_attention_prefix ? c.indexer_top_k : 0);
  }
  // per_query's operands, recorded for the pass's gathered launch.
  template<unsigned Class>
  bool gather_query(const BoundLaunch&) {
    if (gather == nullptr || gather->count == gather->items.size()) {
      AssignError(error_msg, "gathered attention record unavailable");
      return false;
    }
    gather->items[gather->count++] = {.q = b.q,
                                      .out = b.ctx,
                                      .mask = mask,
                                      .start_pos = pos,
                                      .k_cache = kvarn ? nullptr : s.k_cache,
                                      .v_cache = kvarn ? nullptr : s.v_cache,
                                      .kv_blocks = s.kv_blocks,
                                      .kvarn = kvarn ? view : KvarnReadView{},
                                      .rows = n_tokens,
                                      .shape = Class};
    return true;
  }
  void rotate_context(const BoundLaunch&) {
    RotateHeadRows(b.ctx, n_tokens * c.num_heads, exec.stream_, c.head_dim);
  }
  bool save_kv(const BoundLaunch&) {
    const hip::kv::TokenRange sink{
        0, kvarn->staging_first == 0 && start_pos < hip::kKvarnSinkTokens
               ? std::min(end, hip::kKvarnSinkTokens)
               : 0u};
    // The ring keeps every row a later pass may rewind into
    // (hip::PlanKvarnPass) or read in FP16 (its cell): the groups
    // starting within one ring of the end. Rows before the chunk's
    // group are there already. The copy kernel maps each physical row.
    constexpr std::uint32_t kGroup = hip::kKvarnGroupTokens;
    const std::uint32_t reach =
        end > kKvarnRingTokens
            ? (end - kKvarnRingTokens + kGroup - 1) / kGroup * kGroup
            : 0;
    const auto first =
        std::max({hip::kKvarnSinkTokens, start_pos / kGroup * kGroup, reach});
    return Check(hip::kv::CopyRingRows(
                     exec.kvarn_staging_k_, exec.kvarn_staging_v_, s.kvarn_k,
                     s.kvarn_v, kv_row, kvarn->staging_first, kKvarnRingTokens,
                     sink, {first, end}, true, exec.stream_),
                 "KVarN chunk rows", error_msg);
  }
  void packed_context_gate(const BoundLaunch&) {
    GateRotatedContext(b.ctx, b.qg, stride, n_tokens, c.num_heads, exec.stream_,
                       {}, c.head_dim);
  }
  bool q8_context_gate(const BoundLaunch&) {
    return SigmoidMulQ8_1(b.ctx, b.attn_gate, count, b.ctx_q8_1, exec.stream_);
  }
  bool rotating_context_gate(const BoundLaunch&) {
    return SigmoidMulRotate(b.ctx, b.attn_gate, n_tokens, q_dim, slabs,
                            exec.stream_);
  }
  void context_gate(const BoundLaunch&) {
    SigmoidMul(b.ctx, b.attn_gate, count, exec.stream_);
  }
  bool project_q8_context(const BoundLaunch&) {
    return exec.Dense(output, l.attn_out,
                      Q8Input{b.ctx, b.ctx_q8_1, n_tokens, q_dim}, out,
                      error_msg);
  }
  bool project_context(const BoundLaunch&) {
    return exec.Dense(output, l.attn_out, b.ctx, out, n_tokens, error_msg);
  }

  bool index_key(const BoundLaunch&) {
    return exec.Dense(ilaunch, l.indexer_k, x, b.ik, n_tokens, error_msg);
  }
  bool index_key_batch(const BoundLaunch&) {
    return exec.DenseBatch(l.indexer_k, x, b.ik, n_tokens, error_msg, mixed);
  }
  template<bool Project>
  bool index_fused(const BoundLaunch&) {
    auto args = layer.index_args;
    args.x = x;
    args.ik = b.ik;
    args.iq = b.iq;
    args.ring = s.index_k;
    args.blocks = s.block_k;
    args.first_block = first_block;
    args.start_pos = pos;
    args.n_tokens = n_tokens;
    args.capacity = index_capacity;
    args.pool_blocks = pool_grid;
    args.rope = s.rope;
    args.kv_blocks = s.kv_blocks;
    args.project = Project;
    args.state = program.layout.side ? exec.indexer_side_fused_state_
                                     : exec.indexer_fused_state_;
    return layer.index[Project][args.n_tokens - 1](args, istream);
  }
  template<bool SparseTile>
  bool attend_tile(const BoundLaunch& op) {
    const auto& tile = tiles[op.shape.range];
    if (!tile.rows)
      return true;
    return wmma_tile<SparseTile>(
        tile, SparseTile ? mask + std::size_t{tile.first_row} * exec.mask_words_
                         : nullptr);
  }
  static core::plan::KernelTable Kernels() {
    using core::plan::FamilyKernel;
    core::plan::KernelTable kernels{
        {"load_staging", FamilyKernel<&AttentionCall::load_staging_lead>},
        {"index_shared", FamilyKernel<&AttentionCall::project_shared_index>},
        {"index_slices", FamilyKernel<&AttentionCall::project_index_slices>},
        {"index_project_fused",
         FamilyKernel<&AttentionCall::index_fused<true>>},
        {"index_tail", FamilyKernel<&AttentionCall::index_fused<false>>},
        {"index_key", FamilyKernel<&AttentionCall::index_key>},
        {"index_key_batch", FamilyKernel<&AttentionCall::index_key_batch>},
        {"store_index", FamilyKernel<&AttentionCall::store_index_keys>},
        {"index_query", FamilyKernel<&AttentionCall::project_index_query>},
        {"norm_index", FamilyKernel<&AttentionCall::norm_index_query>},
        {"rope_index", FamilyKernel<&AttentionCall::rope_index_query>},
        {"pool_index", FamilyKernel<&AttentionCall::pool_index_keys>},
        {"select", FamilyKernel<&AttentionCall::select_blocks>},
        {"half_input", FamilyKernel<&AttentionCall::prepare_half_input>},
        {"fused_qkv", FamilyKernel<&AttentionCall::fused_qkv>},
        {"stacked_qkv", FamilyKernel<&AttentionCall::stacked_qkv>},
        {"grouped_qkv", FamilyKernel<&AttentionCall::grouped_qkv>},
        {"quantize", FamilyKernel<&AttentionCall::quantize_input>},
        {"qkv_terms", FamilyKernel<&AttentionCall::add_qkv_terms>},
        {"prepare_queries", FamilyKernel<&AttentionCall::prepare_queries>},
        {"prepare_qkv", FamilyKernel<&AttentionCall::prepare_qkv>},
        {"unpack", FamilyKernel<&AttentionCall::unpack>},
        {"prefetch", FamilyKernel<&AttentionCall::prefetch>},
        {"norm_q", FamilyKernel<&AttentionCall::norm_head<false>>},
        {"norm_k", FamilyKernel<&AttentionCall::norm_head<true>>},
        {"rope_q", FamilyKernel<&AttentionCall::rope_head<false>>},
        {"rope_k", FamilyKernel<&AttentionCall::rope_head<true>>},
        {"store_k", FamilyKernel<&AttentionCall::store_keys>},
        {"store_v", FamilyKernel<&AttentionCall::store_values>},
        {"rotate_kv", FamilyKernel<&AttentionCall::rotate_kv>},
        {"quant_boundary", FamilyKernel<&AttentionCall::quantize_boundary>},
        {"clear_context", FamilyKernel<&AttentionCall::clear_context>},
        {"rotate_q", FamilyKernel<&AttentionCall::rotate_queries>},
        {"quant_groups", FamilyKernel<&AttentionCall::quantize_groups>},
        {"wmma_dense", FamilyKernel<&AttentionCall::attend_tile<false>>},
        {"wmma_sparse", FamilyKernel<&AttentionCall::attend_tile<true>>},
        {"rotate_context", FamilyKernel<&AttentionCall::rotate_context>},
        {"save_kv", FamilyKernel<&AttentionCall::save_kv>},
        {"packed_gate", FamilyKernel<&AttentionCall::packed_context_gate>},
        {"q8_gate", FamilyKernel<&AttentionCall::q8_context_gate>},
        {"rotating_gate", FamilyKernel<&AttentionCall::rotating_context_gate>},
        {"gate", FamilyKernel<&AttentionCall::context_gate>},
        {"q8_output", FamilyKernel<&AttentionCall::project_q8_context>},
        {"output", FamilyKernel<&AttentionCall::project_context>},
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (kernels.emplace(route::kQueryFamilies[I],
                       FamilyKernel<&AttentionCall::per_query<I>>),
       ...);
      (kernels.emplace(route::kGatherFamilies[I],
                       FamilyKernel<&AttentionCall::gather_query<I>>),
       ...);
    }(std::make_index_sequence<route::kPerQueryClasses>{});
    MixerProjection::Bind<&AttentionCall::input, &DeviceLayer::attn_q,
                          &Scratch::qg>(kernels, "project_q", "project_q8_q");
    MixerProjection::Bind<&AttentionCall::input, &DeviceLayer::attn_k,
                          &Scratch::k>(kernels, "project_k", "project_q8_k");
    MixerProjection::Bind<&AttentionCall::input, &DeviceLayer::attn_v,
                          &Scratch::v>(kernels, "project_v", "project_q8_v");
    return kernels;
  }
};

void Executor::PrepareAttentionPlans() {
  if (routes_.wmma_prefill != route::WmmaPrefill::kNone)
    hip::attention::PrepareDenseRows();
  const auto& c = config();
  const auto kernels = AttentionCall::Kernels();
  std::map<route::AttentionFeatures,
           std::shared_ptr<const route::AttentionPrograms>>
      profiles;
  plans_.attention.resize(model_->layers().size() + model_->has_mtp());
  const auto prepare = [&](const DeviceLayer& l) {
    auto loaded = std::make_shared<AttentionLayer>();
    auto& f = *loaded;
    f.stacked = !l.attn_qkv.empty();
    const auto epilogue = route::AttentionQkvEpilogueSupported(
        l.attn_qkv.rows, l.attn_qkv.cols, c.num_heads, c.num_kv_heads,
        c.head_dim, c.rotary_dim);
    const bool kvarn = options_.kvarn && &l != &model_->mtp();
    const int bits = kvarn ? options_.kvarn_bits : 0;
    if (kvarn)
      f.quantizers = ResolveKvarnQuantizers(bits, c.head_dim);
    for (unsigned shape = 0; shape < f.query.size(); ++shape)
      f.query[shape] =
          ResolvePerQuery(shape, bits, c.num_heads, c.num_kv_heads, c.head_dim);
    for (bool masked : {false, true})
      f.wmma[masked] = ResolveWmmaAttention(routes_.wmma_prefill, masked, bits);
    f.stride = f.stacked ? l.attn_qkv.rows : 2 * c.AttentionQDim();
    const DeviceTensor* const out_consumer[]{&l.attn_out};
    f.decode_slabs = Exl3Slabs(out_consumer, 1);
    const auto side_view = [&](const DeviceTensor& w) {
      return SideBranchAvailable() && w.exl3 && w.cols == c.hidden_size &&
             gufo::hip::Exl3FastSupported(*w.exl3) &&
             w.exl3->n / 128 <= exl3_side_.projection.fast_counter_count;
    };
    auto& a = f.index_args;
    const auto index_format = l.indexer_k.row_format();
    const bool index_pair =
        index_format && index_format == l.indexer_q.row_format();
    a.wk = index_pair ? l.indexer_k.data : nullptr;
    a.wq = index_pair ? l.indexer_q.data : nullptr;
    a.type = static_cast<WeightType>(index_format.value_or(core::GgmlType{}));
    a.x = s_.mixed;
    a.k = l.indexer_k.cols;
    a.q_gamma = l.indexer_q_norm.f32();
    a.k_gamma = l.indexer_k_norm.f32();
    a.heads = c.indexer_heads;
    a.dim = c.indexer_head_dim;
    a.ratio = c.compress_ratio;
    a.rotary_dim = c.rotary_dim;
    a.theta = c.rope_theta;
    a.eps = c.rms_eps;
    a.yarn = yarn_;
    a.capacity = 1;
    a.n_tokens = 1;
    a.state = indexer_fused_state_;
    for (bool project : {false, true}) {
      a.project = project;
      for (a.n_tokens = 1; a.n_tokens <= f.index[project].size(); ++a.n_tokens)
        f.index[project][a.n_tokens - 1] = hip::attention::ResolveIndexer(a);
    }
    a.n_tokens = 1;
    const bool tail = f.index[false][0] != nullptr;
    f.selection = hip::attention::ResolveSelection(a.heads, a.dim);
    const auto terms = ResidentTerms(l);
    f.term_key =
        (terms & route::kQkvTerms ? route::AdaptQkv | route::Terms : 0U) |
        (terms & route::kIndexTerms ? route::AdaptIndex : 0U);
    route::AttentionFeatures features{
        .stacked = f.stacked,
        .exl3 = l.attn_q.has_descriptor(),
        .fused_qkv =
            f.stacked && epilogue && DenseF16Route(l.attn_qkv, kVecBatch + 1),
        .query_rows = format_.fixed_width_prefill &&
                      SupportsAttentionQuery(l.attn_q_norm.f32(), 1, c.head_dim,
                                             c.rotary_dim),
        .prepare_packed =
            SupportsAttentionPrep(f.stride, c.num_heads, c.num_kv_heads,
                                  c.head_dim, c.rotary_dim, false),
        .prepare_split =
            format_.decode_prepare_attention &&
            SupportsAttentionPrep(f.stride, c.num_heads, c.num_kv_heads,
                                  c.head_dim, c.rotary_dim, true),
        .wmma = routes_.wmma_prefill != route::WmmaPrefill::kNone,
        .q8 = ActivationStorage(l.attn_out).packed_rows &&
              l.attn_out.cols == c.AttentionQDim() &&
              UnpaddedQ8(c.AttentionQDim()),
        .rotate =
            f.decode_slabs.count == 1 && f.decode_slabs.k == c.AttentionQDim(),
        .shared_index =
            l.indexer_q.exl3 && l.indexer_q.exl3 == l.indexer_k.exl3,
        .index_slices = SharedSlices(l.indexer_k, l.indexer_q),
        .fused_index =
            format_.fused_decode_kernels && f.index[true][0] &&
            l.indexer_k.rows == c.indexer_head_dim &&
            l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim &&
            l.indexer_k.cols == l.indexer_q.cols,
        .fused_tail = tail,
        .side_key = side_view(l.indexer_k),
        .side_query = side_view(l.indexer_q),
        .kvarn = kvarn,
        .compact_lists =
            c.compress_ratio == 4 && c.indexer_top_k >= c.compress_ratio,
        .gathered = GatheredAttentionScratch().rows != 0,
        .q8_inputs =
            format_.stable_projections
                ? 0U
                : unsigned(ActivationStorage(l.attn_q).packed_rows) |
                      (unsigned(ActivationStorage(l.attn_k).packed_rows) << 1) |
                      (unsigned(ActivationStorage(l.attn_v).packed_rows) << 2),
        .widths = {c.hidden_size, c.AttentionQDim(), c.AttentionKvDim(),
                   c.indexer_head_dim, c.indexer_heads * c.indexer_head_dim,
                   f.stride}};
    auto& programs = profiles[features];
    if (!programs)
      programs = std::make_shared<route::AttentionPrograms>(features, kernels);
    f.programs = programs;
    plans_.attention[LayerIndex(l)] = std::move(loaded);
  };
  for (auto i : c.Decoder().StateLayers(false))
    prepare(model_->layers()[i]);
  if (model_->has_mtp())
    prepare(model_->mtp());
}

bool Executor::Attention(const DeviceLayer& l, Session::AttentionState& s,
                         const float* x, float* out, std::uint32_t n_tokens,
                         const std::uint32_t* pos,
                         const std::uint32_t* first_block,
                         std::uint32_t start_pos, std::uint32_t pool_grid,
                         std::uint32_t max_context, bool sparse,
                         std::string* error_msg, bool last_only,
                         bool projections_ready, bool project_output,
                         std::uint32_t checkpoint_tokens,
                         const std::uint16_t* mixed_rotated,
                         ConvertedRows mixed, AttentionGather* gather) {
  using namespace route;
  const auto& layer = *lora_pass_.plans->attention[LayerIndex(l)];
  const bool staged = s.kvarn_pass && s.kvarn_pass->prefill;
  const bool split_checkpoint =
      checkpoint_tokens && checkpoint_tokens < n_tokens;
  const unsigned mask_extent =
      AttentionMaskExtent(start_pos, n_tokens, config().indexer_top_k,
                          config().compress_ratio, mask_words_, sparse);
  const unsigned key =
      prefill_phase * Prefill | MatrixRows(n_tokens) * Wide |
      (n_tokens <= 2) * Pair | staged * Staged | sparse * Sparse | mask_extent |
      split_checkpoint * Checkpoint | last_only * Last |
      projections_ready * Ready | project_output * Output | layer.term_key |
      bool(s.index_k) * IndexRing |
      (n_tokens <= scratch_rows_) * FitsWorkspace |
      (gather != nullptr && batch_attention_ != nullptr) * Gathered;
  const auto& program = (*layer.programs)[key];
  if (s.kvarn_pass && checkpoint_tokens) {
    AssignError(error_msg, "KVarN sessions take no in-pass checkpoints");
    return false;
  }
  if (split_checkpoint && !program.layout.wmma) {
    AssignError(error_msg, "checkpoint attention geometry is unsupported");
    return false;
  }
  const auto pass =
      BindAttentionRows(program.layout, start_pos, n_tokens,
                        config().indexer_top_k, checkpoint_tokens);
  AttentionCall call{
      *this,     l,           s,         layer,         program,
      pass,      x,           out,       pos,           first_block,
      pool_grid, max_context, error_msg, mixed_rotated, mixed,
      gather};
  call.slabs.pass_rows = gufo::hip::Exl3FastPassRows(n_tokens);
  call.tiles = AttentionTileShapes(pass);
  return RunLayerPlan(program.launches, &call, error_msg);
}

Executor::GatheredScratch Executor::GatheredAttentionScratch() const {
  const auto& c = config();
  if (!route::GatheredAttentionShape(c.num_heads, c.num_kv_heads, c.head_dim,
                                     c.compress_ratio, kAttnSplits))
    return {};
  // Gathered rows are vector rows (!MatrixRows): at most kVecBatch a lane.
  const std::size_t rows = std::size_t{kBatchSessions} * kVecBatch;
  const std::size_t budget =
      c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0;
  return {.partials = rows * c.num_heads * kAttnSplits * (c.head_dim + 2),
          .lists = rows * budget,
          .rows = rows};
}

bool Executor::AttendGathered(const DeviceLayer& l, AttentionGather& gather,
                              const Scratch& base, std::string* error) {
  const auto& c = config();
  const auto items = std::span(gather.items).first(gather.count);
  gather.count = 0;
  if (items.empty())
    return true;
  // The context rows each session's program would have rotated and gated,
  // as runs of consecutive pass rows.
  std::array<std::pair<std::uint32_t, std::uint32_t>, kBatchSessions> runs{};
  std::size_t n_runs = 0;
  for (const auto& item : items)
    runs[n_runs++] = {
        static_cast<std::uint32_t>((item.out - base.ctx) / c.AttentionQDim()),
        item.rows};
  std::sort(runs.begin(), runs.begin() + n_runs);
  std::size_t merged = 0;
  for (std::size_t i = 1; i < n_runs; ++i) {
    if (runs[merged].first + runs[merged].second == runs[i].first)
      runs[merged].second += runs[i].second;
    else
      runs[++merged] = runs[i];
  }
  n_runs = merged + 1;
  // One launch per shape present (its head grouping follows each session's
  // own row count).
  std::stable_sort(items.begin(), items.end(),
                   [](const GatheredQueries& a, const GatheredQueries& b) {
                     return a.shape < b.shape;
                   });
  const bool kvarn = options_.kvarn && &l != &model_->mtp();
  // Launch in chunks whose rows fit the gathered scratch; every item is a
  // vector run (at most kVecBatch rows), which always fits alone.
  const std::size_t capacity = GatheredAttentionScratch().rows;
  try {
    for (std::size_t begin = 0; begin < items.size();) {
      std::size_t end = begin, rows = 0;
      for (; end < items.size() && rows + items[end].rows <= capacity; ++end)
        rows += items[end].rows;
      if (end == begin)
        throw std::length_error("gathered attention rows exceed scratch");
      GatheredAttention(
          items.subspan(begin, end - begin), mask_words_, batch_attention_,
          kAttnSplits, batch_attention_lists_, batch_attention_counts_,
          c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
          c.num_heads, c.num_kv_heads, c.head_dim, c.compress_ratio,
          kvarn ? options_.kvarn_bits : 0,
          format_.dense_attention_prefix ? c.indexer_top_k : 0, stream_);
      begin = end;
    }
  } catch (const std::exception& ex) {
    AssignError(error, ex.what());
    return false;
  }
  for (std::size_t i = 0; i < n_runs; ++i) {
    const auto [row, rows] = runs[i];
    float* ctx = base.ctx + std::size_t{row} * c.AttentionQDim();
    if (kvarn)
      RotateHeadRows(ctx, rows * c.num_heads, stream_, c.head_dim);
    SigmoidMul(ctx, base.attn_gate + std::size_t{row} * c.AttentionQDim(),
               std::size_t{rows} * c.AttentionQDim(), stream_);
  }
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
