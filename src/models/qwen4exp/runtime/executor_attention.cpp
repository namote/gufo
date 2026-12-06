// Full attention layers: FP16 K/V and KVarN.

#include "src/models/qwen4exp/kernels/rocm/attention_launch.hpp"
#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

using core::plan::BoundLaunch;
using core::plan::Shape;

struct Executor::AttentionLayer {
  std::shared_ptr<const route::AttentionPrograms> programs;
  Exl3InputSlabs decode_slabs;
  IndexerFusedArgs index_args;
  decltype(&AttentionF16Gemm) qkv_gemm;
  std::array<WmmaLaunch, 2> wmma;
  std::array<PerQueryLaunch, route::kPerQueryClasses> query;
  KvarnQuantizers quantizers;
  bool stacked{};
  std::uint32_t stride{};
};

struct Executor::AttentionCall {
  const Executor& exec;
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
  const Config& c = exec.config();
  const Scratch& b = exec.s_;
  const bool stage = program.layout.staged, stacked = layer.stacked,
             packed_gate = program.layout.packed_gate,
             split = !MatrixRows(pass.rows);
  const KvarnPass* kvarn = s.kvarn_pass;
  const std::uint32_t n_tokens = pass.rows, start_pos = pass.start,
                      end = start_pos + n_tokens, q_dim = c.AttentionQDim(),
                      kv_row = c.AttentionKvDim(),
                      index_capacity = s.index_capacity, stride = layer.stride;
  const std::size_t count = std::size_t{n_tokens} * q_dim,
                    row_bytes = std::size_t{kv_row} * sizeof(__half);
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
      program.layout.side ? exec.side_stream_ : exec.stream_;
  const ProjectionLaunch ilaunch{
      istream, program.layout.side ? exec.exl3_side_ : exec.exl3_};
  const ProjectionLaunch main{exec.stream_, exec.exl3_};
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
  bool copy_kv(const __half* k, const __half* v, __half* dest_k, __half* dest_v,
               std::size_t from, std::size_t to, std::uint32_t rows,
               const char* operation) {
    return Check(hipMemcpyAsync(dest_k + to * kv_row, k + from * kv_row,
                                rows * row_bytes, hipMemcpyDeviceToDevice,
                                exec.stream_),
                 operation, error_msg) &&
           Check(hipMemcpyAsync(dest_v + to * kv_row, v + from * kv_row,
                                rows * row_bytes, hipMemcpyDeviceToDevice,
                                exec.stream_),
                 operation, error_msg);
  }
  template<auto Weight, auto Destination, bool Quantized>
  bool project() {
    const LoraNest nest(exec);
    if constexpr (Quantized)
      return exec.DenseImpl(main, l.*Weight, xq, b.*Destination, error_msg);
    return exec.DenseImpl(main, l.*Weight, x, b.*Destination, n_tokens,
                          error_msg);
  }
  bool load_staging_lead(const BoundLaunch&) {
    for (std::uint32_t p = kvarn->staging_first; p < start_pos;) {
      const auto next =
          p < hip::kKvarnSinkTokens
              ? std::min(start_pos, hip::kKvarnSinkTokens)
              : std::min(start_pos, (p / hip::kKvarnGroupTokens + 1) *
                                        hip::kKvarnGroupTokens);
      if (!copy_kv(s.kvarn_k, s.kvarn_v, exec.kvarn_staging_k_,
                   exec.kvarn_staging_v_, KvarnPlaneRow(p),
                   p - kvarn->staging_first, next - p, "KVarN staging lead"))
        return false;
      p = next;
    }
    return true;
  }
  bool project_shared_index(const BoundLaunch&) {
    return exec.Exl3DensePrefill({&l.indexer_q, &l.indexer_k}, {b.iq, b.ik}, x,
                                 n_tokens, error_msg);
  }
  bool project_index_slices(const BoundLaunch&) {
    return exec.DenseSharedSlices(ilaunch, l.indexer_k, b.ik, l.indexer_q, b.iq,
                                  x, n_tokens, error_msg);
  }
  bool store_index_keys(const BoundLaunch&) {
    StoreRows(b.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, istream);
    return true;
  }
  bool project_index_query(const BoundLaunch&) {
    return exec.Dense(ilaunch, l.indexer_q, x, b.iq, n_tokens, error_msg);
  }
  bool norm_index_query(const BoundLaunch&) {
    RmsNormRows(b.iq, l.indexer_q_norm.f32(), b.iq, n_tokens * c.indexer_heads,
                c.indexer_head_dim, 1, c.rms_eps, istream);
    return true;
  }
  bool rope_index_query(const BoundLaunch&) {
    Rope(b.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim, pos,
         c.rope_theta, istream, s.rope, exec.yarn_);
    return true;
  }
  bool pool_index_keys(const BoundLaunch&) {
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, istream, s.rope, exec.yarn_, s.kv_blocks);
    return true;
  }
  bool select_blocks(const BoundLaunch&) {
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
      SelectBlocks(b.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                              c.indexer_head_dim,
                   s.block_k,
                   b.mask + static_cast<std::size_t>(t0) * exec.mask_words_,
                   b.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   exec.mask_words_, max_blocks, istream, live, s.kv_blocks);
    }
    return true;
  }
  bool prepare_half_input(const BoundLaunch&) {
    exec.PrepareHalfInput(exec.stream_, x, n_tokens, l.attn_qkv.cols);
    return true;
  }
  bool fused_qkv(const BoundLaunch&) {
    if (layer.qkv_gemm(l.attn_qkv.data, static_cast<const __half*>(b.x_half),
                       l.attn_q_norm.f32(), l.attn_k_norm.f32(), b.q,
                       b.attn_gate, write_k, write_v, n_tokens, pos,
                       c.rope_theta, c.rms_eps, exec.stream_, s.rope,
                       exec.yarn_, write_rows, c.num_heads, c.num_kv_heads,
                       l.attn_qkv.cols))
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
                         error_msg);
  }
  bool add_qkv_terms(const BoundLaunch&) {
    return exec.LoraAfterGroup(exec.stream_, {&l.attn_q, &l.attn_k, &l.attn_v},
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
  bool unpack(const BoundLaunch&) {
    UnpackQGate(b.qg, stride, b.q, b.attn_gate, stacked ? b.k : nullptr,
                stacked ? b.v : nullptr, n_tokens, c.num_heads, c.head_dim,
                stacked ? kv_row : 0, exec.stream_);
    return true;
  }
  bool prefetch(const BoundLaunch&) {
    exec.PrefetchWeights(n_tokens, &exec.DecodeMixerDown(l.hc_ffn),
                         kPrefetchMixerBytes, &l.attn_out,
                         kPrefetchOutputBytes);
    return true;
  }
  bool norm_queries(const BoundLaunch&) {
    RmsNormRows(b.q, l.attn_q_norm.f32(), b.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, exec.stream_);
    return true;
  }
  bool norm_keys(const BoundLaunch&) {
    RmsNormRows(b.k, l.attn_k_norm.f32(), b.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, exec.stream_);
    return true;
  }
  bool rope_queries(const BoundLaunch&) {
    Rope(b.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, exec.stream_, s.rope, exec.yarn_);
    return true;
  }
  bool rope_keys(const BoundLaunch&) {
    Rope(b.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, exec.stream_, s.rope, exec.yarn_);
    return true;
  }
  bool store_keys(const BoundLaunch&) {
    StoreKv(b.k, write_k, n_tokens, kv_row, pos, exec.stream_, write_rows);
    return true;
  }
  bool store_values(const BoundLaunch&) {
    StoreKv(b.v, write_v, n_tokens, kv_row, pos, exec.stream_, write_rows);
    return true;
  }
  bool rotate_kv(const BoundLaunch&) {
    RotateKvRows(stage ? exec.kvarn_staging_k_ : s.kvarn_k,
                 stage ? exec.kvarn_staging_v_ : s.kvarn_v, n_tokens,
                 c.num_kv_heads, pos, exec.stream_,
                 stage ? kvarn->staging_first : kKvarnRingRows);
    return true;
  }
  bool quantize_boundary(const BoundLaunch&) {
    layer.quantizers.boundary(s.kvarn_k, s.kvarn_v, s.kvarn_records,
                              s.kv_blocks, c.num_kv_heads, pos, n_tokens,
                              exec.stream_);
    return true;
  }
  bool clear_context(const BoundLaunch&) {
    return Check(hipMemsetAsync(b.ctx, 0, count * sizeof(float), exec.stream_),
                 "partial attention output initialization", error_msg);
  }
  bool rotate_queries(const BoundLaunch&) {
    RotateHeadRows(b.q, n_tokens * c.num_heads, exec.stream_);
    return true;
  }
  bool quantize_groups(const BoundLaunch&) {
    const std::uint32_t first =
        std::max(1U, kvarn->quant_first >> hip::kKvarnGroupShift);
    const std::uint32_t complete = end >> hip::kKvarnGroupShift;
    if (complete > first)
      layer.quantizers.groups(exec.kvarn_staging_k_, exec.kvarn_staging_v_, 0,
                              s.kvarn_records, 0, s.kv_blocks, c.num_kv_heads,
                              1, first, complete - first, exec.stream_,
                              kvarn->staging_first);
    return true;
  }
  template<bool SparseTile>
  bool wmma_tile(const Shape& tile, const std::uint32_t* tile_mask) {
    const auto first = tile.first_row;
    const auto at = std::size_t{first} * q_dim;
    const auto gate_stride = !kvarn && packed_gate ? 2 * q_dim : 0;
    auto* gates = kvarn ? nullptr
                  : gate_stride
                      ? b.qg + std::size_t{first} * gate_stride + c.head_dim
                      : b.attn_gate + at;
    return layer.wmma[SparseTile](
        b.q + at, gates, kvarn ? nullptr : s.k_cache,
        kvarn ? nullptr : s.v_cache, tile_mask, exec.mask_words_, b.ctx + at,
        tile.rows, start_pos + first, c.num_heads, c.num_kv_heads, c.head_dim,
        c.compress_ratio, exec.stream_, pass.last_only && !pass.checkpoint,
        s.kv_blocks, kvarn ? &view : nullptr, gate_stride);
  }
  template<unsigned Class>
  bool per_query(const BoundLaunch&) {
    layer.query[Class](
        b.q, kvarn ? nullptr : s.k_cache, kvarn ? nullptr : s.v_cache, mask,
        exec.mask_words_, b.ctx, split ? b.attn_partials : nullptr, kAttnSplits,
        n_tokens, pos, c.num_heads, c.num_kv_heads, c.head_dim,
        c.compress_ratio, exec.stream_, split ? b.attn_lists : nullptr,
        split ? b.attn_counts : nullptr,
        c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
        s.kv_blocks, kvarn ? &view : nullptr,
        exec.format_.dense_attention_prefix ? c.indexer_top_k : 0);
    return true;
  }
  bool rotate_context(const BoundLaunch&) {
    RotateHeadRows(b.ctx, n_tokens * c.num_heads, exec.stream_);
    return true;
  }
  bool save_kv(const BoundLaunch&) {
    const auto copy = [&](std::size_t to, std::uint32_t from,
                          std::uint32_t rows) {
      return copy_kv(exec.kvarn_staging_k_, exec.kvarn_staging_v_, s.kvarn_k,
                     s.kvarn_v, from - kvarn->staging_first, to, rows,
                     "KVarN chunk rows");
    };
    if (kvarn->staging_first == 0 && start_pos < hip::kKvarnSinkTokens &&
        !copy(0, 0, std::min(end, hip::kKvarnSinkTokens)))
      return false;
    // The ring keeps every row a later pass may rewind into
    // (hip::PlanKvarnPass) or read in FP16 (its cell): the groups
    // starting within one ring of the end. Rows before the chunk's
    // group are there already. Pieces split at group starts, where the
    // ring may wrap.
    constexpr std::uint32_t kGroup = hip::kKvarnGroupTokens;
    const std::uint32_t reach =
        end > kKvarnRingTokens
            ? (end - kKvarnRingTokens + kGroup - 1) / kGroup * kGroup
            : 0;
    for (std::uint32_t p = std::max(
             {hip::kKvarnSinkTokens, start_pos / kGroup * kGroup, reach});
         p < end;) {
      const std::uint32_t piece = std::min(end, (p / kGroup + 1) * kGroup);
      if (!copy(KvarnPlaneRow(p), p, piece - p))
        return false;
      p = piece;
    }
    return true;
  }
  bool packed_context_gate(const BoundLaunch&) {
    GateRotatedContext(b.ctx, b.qg, stride, n_tokens, c.num_heads, exec.stream_,
                       {});
    return true;
  }
  bool q8_context_gate(const BoundLaunch&) {
    return SigmoidMulQ8_1(b.ctx, b.attn_gate, count, b.ctx_q8_1, exec.stream_);
  }
  bool rotating_context_gate(const BoundLaunch&) {
    return SigmoidMulRotate(b.ctx, b.attn_gate, n_tokens, q_dim, slabs,
                            exec.stream_);
  }
  bool context_gate(const BoundLaunch&) {
    SigmoidMul(b.ctx, b.attn_gate, count, exec.stream_);
    return true;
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
    return exec.DenseBatch(l.indexer_k, x, b.ik, n_tokens, error_msg);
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
    return IndexerDecodeFused(args, istream);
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
        {"load_staging",
         FamilyKernel<AttentionCall, &AttentionCall::load_staging_lead>},
        {"index_shared",
         FamilyKernel<AttentionCall, &AttentionCall::project_shared_index>},
        {"index_slices",
         FamilyKernel<AttentionCall, &AttentionCall::project_index_slices>},
        {"index_project_fused",
         FamilyKernel<AttentionCall, &AttentionCall::index_fused<true>>},
        {"index_tail",
         FamilyKernel<AttentionCall, &AttentionCall::index_fused<false>>},
        {"index_key", FamilyKernel<AttentionCall, &AttentionCall::index_key>},
        {"index_key_batch",
         FamilyKernel<AttentionCall, &AttentionCall::index_key_batch>},
        {"store_index",
         FamilyKernel<AttentionCall, &AttentionCall::store_index_keys>},
        {"index_query",
         FamilyKernel<AttentionCall, &AttentionCall::project_index_query>},
        {"norm_index",
         FamilyKernel<AttentionCall, &AttentionCall::norm_index_query>},
        {"rope_index",
         FamilyKernel<AttentionCall, &AttentionCall::rope_index_query>},
        {"pool_index",
         FamilyKernel<AttentionCall, &AttentionCall::pool_index_keys>},
        {"select", FamilyKernel<AttentionCall, &AttentionCall::select_blocks>},
        {"half_input",
         FamilyKernel<AttentionCall, &AttentionCall::prepare_half_input>},
        {"fused_qkv", FamilyKernel<AttentionCall, &AttentionCall::fused_qkv>},
        {"stacked_qkv",
         FamilyKernel<AttentionCall, &AttentionCall::stacked_qkv>},
        {"grouped_qkv",
         FamilyKernel<AttentionCall, &AttentionCall::grouped_qkv>},
        {"quantize",
         FamilyKernel<AttentionCall, &AttentionCall::quantize_input>},
        {"project_q",
         FamilyKernel<AttentionCall,
                      &AttentionCall::project<&DeviceLayer::attn_q,
                                              &Scratch::qg, false>>},
        {"project_q8_q",
         FamilyKernel<AttentionCall,
                      &AttentionCall::project<&DeviceLayer::attn_q,
                                              &Scratch::qg, true>>},
        {"project_k",
         FamilyKernel<AttentionCall,
                      &AttentionCall::project<&DeviceLayer::attn_k, &Scratch::k,
                                              false>>},
        {"project_q8_k",
         FamilyKernel<
             AttentionCall,
             &AttentionCall::project<&DeviceLayer::attn_k, &Scratch::k, true>>},
        {"project_v",
         FamilyKernel<AttentionCall,
                      &AttentionCall::project<&DeviceLayer::attn_v, &Scratch::v,
                                              false>>},
        {"project_q8_v",
         FamilyKernel<
             AttentionCall,
             &AttentionCall::project<&DeviceLayer::attn_v, &Scratch::v, true>>},
        {"qkv_terms",
         FamilyKernel<AttentionCall, &AttentionCall::add_qkv_terms>},
        {"prepare_queries",
         FamilyKernel<AttentionCall, &AttentionCall::prepare_queries>},
        {"prepare_qkv",
         FamilyKernel<AttentionCall, &AttentionCall::prepare_qkv>},
        {"unpack", FamilyKernel<AttentionCall, &AttentionCall::unpack>},
        {"prefetch", FamilyKernel<AttentionCall, &AttentionCall::prefetch>},
        {"norm_q", FamilyKernel<AttentionCall, &AttentionCall::norm_queries>},
        {"norm_k", FamilyKernel<AttentionCall, &AttentionCall::norm_keys>},
        {"rope_q", FamilyKernel<AttentionCall, &AttentionCall::rope_queries>},
        {"rope_k", FamilyKernel<AttentionCall, &AttentionCall::rope_keys>},
        {"store_k", FamilyKernel<AttentionCall, &AttentionCall::store_keys>},
        {"store_v", FamilyKernel<AttentionCall, &AttentionCall::store_values>},
        {"rotate_kv", FamilyKernel<AttentionCall, &AttentionCall::rotate_kv>},
        {"quant_boundary",
         FamilyKernel<AttentionCall, &AttentionCall::quantize_boundary>},
        {"clear_context",
         FamilyKernel<AttentionCall, &AttentionCall::clear_context>},
        {"rotate_q",
         FamilyKernel<AttentionCall, &AttentionCall::rotate_queries>},
        {"quant_groups",
         FamilyKernel<AttentionCall, &AttentionCall::quantize_groups>},
        {"wmma_dense",
         FamilyKernel<AttentionCall, &AttentionCall::attend_tile<false>>},
        {"wmma_sparse",
         FamilyKernel<AttentionCall, &AttentionCall::attend_tile<true>>},
        {"rotate_context",
         FamilyKernel<AttentionCall, &AttentionCall::rotate_context>},
        {"save_kv", FamilyKernel<AttentionCall, &AttentionCall::save_kv>},
        {"packed_gate",
         FamilyKernel<AttentionCall, &AttentionCall::packed_context_gate>},
        {"q8_gate",
         FamilyKernel<AttentionCall, &AttentionCall::q8_context_gate>},
        {"rotating_gate",
         FamilyKernel<AttentionCall, &AttentionCall::rotating_context_gate>},
        {"gate", FamilyKernel<AttentionCall, &AttentionCall::context_gate>},
        {"q8_output",
         FamilyKernel<AttentionCall, &AttentionCall::project_q8_context>},
        {"output",
         FamilyKernel<AttentionCall, &AttentionCall::project_context>},
    };
    [&]<std::size_t... I>(std::index_sequence<I...>) {
      (kernels.emplace(
           route::kQueryFamilies[I],
           FamilyKernel<AttentionCall, &AttentionCall::per_query<I>>),
       ...);
    }(std::make_index_sequence<route::kPerQueryClasses>{});
    return kernels;
  }
};

void Executor::PrepareAttentionPlans() {
  const auto& c = config();
  const auto kernels = AttentionCall::Kernels();
  std::map<route::AttentionFeatures,
           std::shared_ptr<const route::AttentionPrograms>>
      profiles;
  attention_plans_.resize(model_->layers().size() + model_->has_mtp());
  const auto prepare = [&](const DeviceLayer& l) {
    if (l.linear)
      return;
    auto loaded = std::make_shared<AttentionLayer>();
    auto& f = *loaded;
    f.stacked = !l.attn_qkv.empty();
    const auto epilogue = route::AttentionQkvEpilogueKernel(
        l.attn_qkv.rows, l.attn_qkv.cols, c.num_heads, c.num_kv_heads,
        c.head_dim, c.rotary_dim);
    f.qkv_gemm = epilogue == route::QkvEpilogue::kHeads16
                     ? qwen4::AttentionF16Gemm16
                     : AttentionF16Gemm;
    const bool kvarn = options_.kvarn && &l != &model_->mtp();
    const int bits = kvarn ? options_.kvarn_bits : 0;
    if (kvarn)
      f.quantizers = ResolveKvarnQuantizers(bits);
    for (unsigned shape = 0; shape < f.query.size(); ++shape)
      f.query[shape] =
          ResolvePerQuery(shape, bits, c.num_heads, c.num_kv_heads, c.head_dim);
    for (bool masked : {false, true})
      f.wmma[masked] = ResolveWmmaAttention(routes_.wmma_prefill, masked, bits);
    f.stride = f.stacked ? l.attn_qkv.rows : 2 * c.AttentionQDim();
    const DeviceTensor* const out_consumer[]{&l.attn_out};
    f.decode_slabs = Exl3Slabs(out_consumer, 1);
    const auto small = [](const DeviceTensor& w) {
      return !w.exl3 && (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
                         w.type == GgmlType::kBF16);
    };
    const auto side_view = [&](const DeviceTensor& w) {
      return SideBranchAvailable() && w.exl3 && w.cols == c.hidden_size &&
             gufo::hip::Exl3FastSupported(*w.exl3) &&
             w.exl3->n / 128 <= exl3_side_.projection.fast_counter_count;
    };
    auto& a = f.index_args;
    a.wk = l.indexer_k.data;
    a.wq = l.indexer_q.data;
    a.type =
        small(l.indexer_k) ? SmallType(l.indexer_k.type) : WeightType::kF32;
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
    a.project = false;
    const bool tail = SupportsIndexerDecode(a);
    a.project = true;
    route::AttentionFeatures features{
        .stacked = f.stacked,
        .exl3 = bool(l.attn_q.exl3),
        .fused_qkv = f.stacked && epilogue != route::QkvEpilogue::kNone &&
                     DenseF16Route(l.attn_qkv, kVecBatch + 1),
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
        .q8 = l.attn_out.type == GgmlType::kQ8_0 &&
              l.attn_out.cols == c.AttentionQDim() &&
              UnpaddedQ8(c.AttentionQDim()),
        .rotate =
            f.decode_slabs.count == 1 && f.decode_slabs.k == c.AttentionQDim(),
        .shared_index =
            l.indexer_q.exl3 && l.indexer_q.exl3 == l.indexer_k.exl3,
        .index_slices = SharedSlices(l.indexer_k, l.indexer_q),
        .fused_index =
            format_.fused_decode_kernels && small(l.indexer_k) &&
            small(l.indexer_q) && l.indexer_k.type == l.indexer_q.type &&
            l.indexer_k.rows == c.indexer_head_dim &&
            l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim &&
            l.indexer_k.cols == l.indexer_q.cols && SupportsIndexerDecode(a),
        .fused_tail = tail,
        .side_key = side_view(l.indexer_k),
        .side_query = side_view(l.indexer_q),
        .kvarn = kvarn,
        .compact_lists =
            c.compress_ratio == 4 && c.indexer_top_k >= c.compress_ratio,
        .q8_inputs =
            format_.stable_projections
                ? 0U
                : unsigned(l.attn_q.type == GgmlType::kQ8_0) |
                      (unsigned(l.attn_k.type == GgmlType::kQ8_0) << 1) |
                      (unsigned(l.attn_v.type == GgmlType::kQ8_0) << 2),
        .widths = {c.hidden_size, c.AttentionQDim(), c.AttentionKvDim(),
                   c.indexer_head_dim, c.indexer_heads * c.indexer_head_dim,
                   f.stride}};
    auto& programs = profiles[features];
    if (!programs)
      programs = std::make_shared<route::AttentionPrograms>(features, kernels);
    f.programs = programs;
    attention_plans_[LayerIndex(l)] = std::move(loaded);
  };
  for (const auto& l : model_->layers())
    prepare(l);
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
                         const std::uint16_t* mixed_rotated) const {
  using namespace route;
  const auto& layer = *attention_plans_[LayerIndex(l)];
  const auto roles = lora_pass_.active ? LoraRoles(l) : 0;
  const bool staged = s.kvarn_pass && s.kvarn_pass->prefill;
  const bool split_checkpoint =
      checkpoint_tokens && checkpoint_tokens < n_tokens;
  const unsigned mask_extent =
      AttentionMaskExtent(start_pos, n_tokens, config().indexer_top_k,
                          config().compress_ratio, mask_words_, sparse);
  const unsigned key =
      prefill_phase * Prefill | (n_tokens > kVecBatch) * Wide |
      (n_tokens <= 2) * Pair | staged * Staged | sparse * Sparse | mask_extent |
      split_checkpoint * Checkpoint | last_only * Last |
      projections_ready * Ready | project_output * Output |
      (!route::LoraAllows(LoraFusedRoute::kQkvEpilogue, roles)) * AdaptQkv |
      (!route::LoraAllows(LoraFusedRoute::kIndexerDecode, roles)) * AdaptIndex |
      (lora_depth_ == 0 && lora_pass_.active) * Terms |
      bool(s.index_k) * IndexRing | (n_tokens <= scratch_rows_) * FitsWorkspace;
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
      *this,     l,           s,         layer,        program,
      pass,      x,           out,       pos,          first_block,
      pool_grid, max_context, error_msg, mixed_rotated};
  call.slabs.pass_rows = gufo::hip::Exl3FastPassRows(n_tokens);
  call.tiles = AttentionTileShapes(pass);
  return RunLayerPlan(program.launches, &call, error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
