// Full attention layers: FP16 K/V and KVarN.

#include "src/models/qwen4exp/runtime/attention_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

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
  using core::plan::Shape;
  using core::plan::Step;
  const Config& c = config();
  const KvarnPass* kvarn = s.kvarn_pass;
  const bool stage = kvarn && kvarn->prefill;
  const bool split = !MatrixRows(n_tokens);
  const auto pass = route::PlanAttention(
      routes_.wmma_prefill, start_pos, n_tokens, c.indexer_top_k,
      c.compress_ratio, mask_words_, sparse, !split, kvarn != nullptr, stage,
      last_only, checkpoint_tokens);
  if ((kvarn && checkpoint_tokens) || (pass.checkpoint && !pass.wmma)) {
    AssignError(error_msg,
                kvarn ? "KVarN sessions take no in-pass checkpoints"
                      : "checkpoint attention geometry is unsupported");
    return false;
  }
  const auto kv_row = c.AttentionKvDim();
  const auto q_dim = c.AttentionQDim();
  const auto end = start_pos + n_tokens;
  const auto count = std::size_t{n_tokens} * q_dim;
  const auto row_bytes = std::size_t{kv_row} * sizeof(__half);
  const auto stage_offset =
      stage ? std::size_t{kvarn->staging_first} * kv_row : 0;
  auto* write_k = stage   ? kvarn_staging_k_ - stage_offset
                  : kvarn ? s.kvarn_k
                          : s.k_cache;
  auto* write_v = stage   ? kvarn_staging_v_ - stage_offset
                  : kvarn ? s.kvarn_v
                          : s.v_cache;
  const auto* write_rows = stage   ? nullptr
                           : kvarn ? KvarnFp16Rows()
                                   : s.kv_blocks;
  const auto* mask = sparse ? s_.mask : nullptr;
  const auto index_capacity = s.index_capacity;
  const auto exl3_view = [&](const DeviceTensor& w) {
    return w.exl3 != nullptr && w.cols == c.hidden_size &&
           gufo::hip::Exl3FastSupported(*w.exl3) &&
           w.exl3->n / 128 <= exl3_side_.projection.fast_counter_count;
  };
  const bool side_indexer =
      !projections_ready && l.attn_qkv.empty() && l.attn_q.exl3 != nullptr &&
      (s.index_k != nullptr || sparse) && n_tokens <= kVecBatch &&
      (s.index_k == nullptr || exl3_view(l.indexer_k)) &&
      (!sparse || exl3_view(l.indexer_q)) && SideBranchAvailable();
  const auto istream = side_indexer ? side_stream_ : stream_;
  const ProjectionLaunch ilaunch{istream, side_indexer ? exl3_side_ : exl3_};
  const bool stacked = !l.attn_qkv.empty();
  const bool shared_indexer = prefill_phase && sparse && s.index_k &&
                              l.indexer_q.exl3 &&
                              l.indexer_q.exl3 == l.indexer_k.exl3;
  const bool slices = !shared_indexer && !projections_ready && s.index_k &&
                      sparse && SharedSlices(l.indexer_k, l.indexer_q);
  const auto small = [](const DeviceTensor& w) {
    return !w.exl3 && (w.type == GgmlType::kF32 || w.type == GgmlType::kF16 ||
                       w.type == GgmlType::kBF16);
  };
  const bool project_index =
      sparse && s.index_k && !shared_indexer &&
      LoraAllows(route::LoraFusedRoute::kIndexerDecode, l) &&
      format_.fused_decode_kernels && !projections_ready && split &&
      !side_indexer && small(l.indexer_k) && small(l.indexer_q) &&
      l.indexer_k.type == l.indexer_q.type &&
      l.indexer_k.rows == c.indexer_head_dim &&
      l.indexer_q.rows == c.indexer_heads * c.indexer_head_dim &&
      l.indexer_k.cols == l.indexer_q.cols;
  const IndexerFusedArgs index_args{
      .wk = l.indexer_k.data,
      .wq = l.indexer_q.data,
      .type = project_index ? SmallType(l.indexer_k.type) : WeightType::kF32,
      .x = x,
      .k = l.indexer_k.cols,
      .ik = s_.ik,
      .iq = s_.iq,
      .ring = s.index_k,
      .q_gamma = l.indexer_q_norm.f32(),
      .k_gamma = l.indexer_k_norm.f32(),
      .blocks = s.block_k,
      .first_block = first_block,
      .start_pos = pos,
      .n_tokens = n_tokens,
      .heads = c.indexer_heads,
      .dim = c.indexer_head_dim,
      .ratio = c.compress_ratio,
      .rotary_dim = c.rotary_dim,
      .theta = c.rope_theta,
      .eps = c.rms_eps,
      .capacity = index_capacity,
      .pool_blocks = pool_grid,
      .rope = s.rope,
      .yarn = yarn_,
      .kv_blocks = s.kv_blocks,
      .state = side_indexer ? indexer_side_fused_state_ : indexer_fused_state_,
      .project = project_index};
  const bool index_fused =
      (project_index || (slices && split)) && SupportsIndexerDecode(index_args);
  const bool separate_index = !shared_indexer && !slices && !index_fused;
  const auto epilogue = stacked
                            ? route::AttentionQkvEpilogueKernel(
                                  l.attn_qkv.rows, l.attn_qkv.cols, c.num_heads,
                                  c.num_kv_heads, c.head_dim, c.rotary_dim)
                            : route::QkvEpilogue::kNone;
  const bool qkv_fused = !projections_ready && WidePrefill(n_tokens) &&
                         n_tokens <= scratch_rows_ &&
                         epilogue != route::QkvEpilogue::kNone &&
                         DenseF16Route(l.attn_qkv, n_tokens) &&
                         LoraAllows(route::LoraFusedRoute::kQkvEpilogue, l);
  const auto qkv_gemm = epilogue == route::QkvEpilogue::kHeads16
                            ? qwen4::AttentionF16Gemm16
                            : AttentionF16Gemm;
  const auto stride = stacked ? l.attn_qkv.rows : 2 * q_dim;
  const bool query_rows = !stacked && prefill_phase &&
                          format_.fixed_width_prefill &&
                          SupportsAttentionQuery(l.attn_q_norm.f32(), n_tokens,
                                                 c.head_dim, c.rotary_dim);
  const bool packed_gate = query_rows && (kvarn || pass.wmma);
  const bool prepare =
      !qkv_fused &&
      (stacked || (!prefill_phase && format_.decode_prepare_attention)) &&
      SupportsAttentionPrep(stride, c.num_heads, c.num_kv_heads, c.head_dim,
                            c.rotary_dim, !stacked);
  const bool separate_kv = !qkv_fused && !prepare;
  const auto wmma = routes_.wmma_prefill == route::WmmaPrefill::kHeads16
                        ? qwen4::WmmaCausalAttention16
                        : WmmaCausalAttention;
  const KvarnReadView view{.k_fp16 = s.kvarn_k,
                           .v_fp16 = s.kvarn_v,
                           .k_staging = stage ? kvarn_staging_k_ : nullptr,
                           .v_staging = stage ? kvarn_staging_v_ : nullptr,
                           .staging_first = kvarn ? kvarn->staging_first : 0,
                           .records = s.kvarn_records,
                           .blocks = s.kv_blocks,
                           .quant_end = 0,
                           .kv_heads = c.num_kv_heads,
                           .bits = options_.kvarn_bits,
                           .cells = stage};
  const bool gate = !pass.wmma || kvarn;
  const bool q8_gate = gate && !(kvarn && query_rows) && project_output &&
                       split && l.attn_out.type == GgmlType::kQ8_0 &&
                       l.attn_out.cols == q_dim && UnpaddedQ8(q_dim) && count;
  const DeviceTensor* const out_consumer[] = {&l.attn_out};
  const auto slabs = gate && project_output ? Exl3Slabs(out_consumer, n_tokens)
                                            : Exl3InputSlabs{};
  // Exl3Slabs accepts only FastSupported weights (whole rotation segments).
  const bool rotate_output =
      slabs.count == 1 && slabs.k == q_dim && n_tokens <= slabs.pass_rows;
  const ProjectionLaunch output{stream_, exl3_,
                                rotate_output ? slabs.out : nullptr};

  const auto copy_kv = [&](const __half* k, const __half* v, __half* dest_k,
                           __half* dest_v, std::size_t from, std::size_t to,
                           std::uint32_t rows, const char* operation) {
    return Check(hipMemcpyAsync(dest_k + to * kv_row, k + from * kv_row,
                                rows * row_bytes, hipMemcpyDeviceToDevice,
                                stream_),
                 operation, error_msg) &&
           Check(hipMemcpyAsync(dest_v + to * kv_row, v + from * kv_row,
                                rows * row_bytes, hipMemcpyDeviceToDevice,
                                stream_),
                 operation, error_msg);
  };
  const ProjectionLaunch main{stream_, exl3_};
  const bool split_qkv =
      !projections_ready && !stacked && l.attn_q.exl3 == nullptr;
  Q8Input xq{};
  const auto project = [&](const DeviceTensor& w, float* dst) {
    const LoraNest nest(*this);
    return DenseImpl(main, w, xq, dst, error_msg);
  };
  const auto load_staging_lead = [&] {
    for (std::uint32_t p = kvarn->staging_first; p < start_pos;) {
      const auto next =
          p < hip::kKvarnSinkTokens
              ? std::min(start_pos, hip::kKvarnSinkTokens)
              : std::min(start_pos, (p / hip::kKvarnGroupTokens + 1) *
                                        hip::kKvarnGroupTokens);
      if (!copy_kv(s.kvarn_k, s.kvarn_v, kvarn_staging_k_, kvarn_staging_v_,
                   KvarnPlaneRow(p), p - kvarn->staging_first, next - p,
                   "KVarN staging lead"))
        return false;
      p = next;
    }
    return true;
  };
  const auto project_shared_index = [&] {
    return Exl3DensePrefill({&l.indexer_q, &l.indexer_k}, {s_.iq, s_.ik}, x,
                            n_tokens, error_msg);
  };
  const auto project_index_slices = [&] {
    return DenseSharedSlices(ilaunch, l.indexer_k, s_.ik, l.indexer_q, s_.iq, x,
                             n_tokens, error_msg);
  };
  const auto fused_index = [&] {
    return IndexerDecodeFused(index_args, istream);
  };
  const auto project_index_key = [&] {
    return projections_ready
               ? DenseBatch(l.indexer_k, x, s_.ik, n_tokens, error_msg)
               : Dense(ilaunch, l.indexer_k, x, s_.ik, n_tokens, error_msg);
  };
  const auto store_index_keys = [&] {
    StoreRows(s_.ik, s.index_k, n_tokens, c.indexer_head_dim, pos,
              index_capacity, istream);
    return true;
  };
  const auto project_index_query = [&] {
    return Dense(ilaunch, l.indexer_q, x, s_.iq, n_tokens, error_msg);
  };
  const auto norm_index_query = [&] {
    RmsNormRows(s_.iq, l.indexer_q_norm.f32(), s_.iq,
                n_tokens * c.indexer_heads, c.indexer_head_dim, 1, c.rms_eps,
                istream);
    return true;
  };
  const auto rope_index_query = [&] {
    Rope(s_.iq, n_tokens, c.indexer_heads, c.indexer_head_dim, c.rotary_dim,
         pos, c.rope_theta, istream, s.rope, yarn_);
    return true;
  };
  const auto pool_index_keys = [&] {
    PoolIndexerBlocks(s.index_k, l.indexer_k_norm.f32(), s.block_k, first_block,
                      pos, n_tokens, pool_grid, c.compress_ratio,
                      c.indexer_head_dim, c.rotary_dim, c.rope_theta, c.rms_eps,
                      index_capacity, istream, s.rope, yarn_, s.kv_blocks);
    return true;
  };
  const auto select_blocks = [&] {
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
        std::min(std::size_t{512}, select_score_floats_ / max_blocks));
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
      SelectBlocks(s_.iq + static_cast<std::size_t>(t0) * c.indexer_heads *
                               c.indexer_head_dim,
                   s.block_k,
                   s_.mask + static_cast<std::size_t>(t0) * mask_words_,
                   s_.scores, n, pos, t0, c.indexer_heads, c.indexer_head_dim,
                   c.compress_ratio, c.indexer_top_k / c.compress_ratio,
                   mask_words_, max_blocks, istream, live, s.kv_blocks);
    }
    return true;
  };
  const auto prepare_half_input = [&] {
    PrepareHalfInput(stream_, x, n_tokens, l.attn_qkv.cols);
    return true;
  };
  const auto fused_qkv = [&] {
    if (qkv_gemm(l.attn_qkv.data, static_cast<const __half*>(s_.x_half),
                 l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q, s_.attn_gate,
                 write_k, write_v, n_tokens, pos, c.rope_theta, c.rms_eps,
                 stream_, s.rope, yarn_, write_rows, c.num_heads,
                 c.num_kv_heads, l.attn_qkv.cols))
      return true;
    AssignError(error_msg, "fused attention projection failed");
    return false;
  };
  const auto stacked_qkv = [&] {
    return Dense(main, l.attn_qkv, x, s_.qg, n_tokens, error_msg);
  };
  const auto grouped_qkv = [&] {
    return Exl3Group({&l.attn_q, &l.attn_k, &l.attn_v}, {s_.qg, s_.k, s_.v}, x,
                     n_tokens, error_msg, 0, mixed_rotated);
  };
  const auto quantize_input = [&] {
    return Quantize(stream_, x, n_tokens, c.hidden_size, &xq, error_msg);
  };
  const auto project_queries = [&] { return project(l.attn_q, s_.qg); };
  const auto project_keys = [&] { return project(l.attn_k, s_.k); };
  const auto project_values = [&] { return project(l.attn_v, s_.v); };
  const auto add_qkv_terms = [&] {
    return LoraAfterGroup(stream_, {&l.attn_q, &l.attn_k, &l.attn_v},
                          {s_.qg, s_.k, s_.v}, x, n_tokens, error_msg);
  };
  const auto prepare_queries = [&] {
    return AttentionQueryRows(s_.qg, stride, l.attn_q_norm.f32(), s_.q,
                              packed_gate ? nullptr : s_.attn_gate, n_tokens,
                              c.num_heads, c.head_dim, c.rotary_dim, pos,
                              c.rope_theta, c.rms_eps, kvarn != nullptr,
                              stream_, s.rope, yarn_);
  };
  const auto prepare_qkv = [&] {
    return PrepareAttention(
        s_.qg, stride, l.attn_q_norm.f32(), l.attn_k_norm.f32(), s_.q,
        s_.attn_gate, write_k, write_v, n_tokens, c.num_heads, c.num_kv_heads,
        c.head_dim, c.rotary_dim, pos, c.rope_theta, c.rms_eps, stream_, s.rope,
        prefill_phase, yarn_, write_rows, stacked ? nullptr : s_.k,
        stacked ? nullptr : s_.v);
  };
  const auto unpack = [&] {
    UnpackQGate(s_.qg, stride, s_.q, s_.attn_gate, stacked ? s_.k : nullptr,
                stacked ? s_.v : nullptr, n_tokens, c.num_heads, c.head_dim,
                stacked ? kv_row : 0, stream_);
    return true;
  };
  const auto prefetch = [&] {
    PrefetchWeights(n_tokens, &DecodeMixerDown(l.hc_ffn), kPrefetchMixerBytes,
                    &l.attn_out, kPrefetchOutputBytes);
    return true;
  };
  const auto norm_queries = [&] {
    RmsNormRows(s_.q, l.attn_q_norm.f32(), s_.q, n_tokens * c.num_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    return true;
  };
  const auto norm_keys = [&] {
    RmsNormRows(s_.k, l.attn_k_norm.f32(), s_.k, n_tokens * c.num_kv_heads,
                c.head_dim, 1, c.rms_eps, stream_);
    return true;
  };
  const auto rope_queries = [&] {
    Rope(s_.q, n_tokens, c.num_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    return true;
  };
  const auto rope_keys = [&] {
    Rope(s_.k, n_tokens, c.num_kv_heads, c.head_dim, c.rotary_dim, pos,
         c.rope_theta, stream_, s.rope, yarn_);
    return true;
  };
  const auto store_keys = [&] {
    StoreKv(s_.k, write_k, n_tokens, kv_row, pos, stream_, write_rows);
    return true;
  };
  const auto store_values = [&] {
    StoreKv(s_.v, write_v, n_tokens, kv_row, pos, stream_, write_rows);
    return true;
  };
  const auto rotate_kv = [&] {
    RotateKvRows(stage ? kvarn_staging_k_ : s.kvarn_k,
                 stage ? kvarn_staging_v_ : s.kvarn_v, n_tokens, c.num_kv_heads,
                 pos, stream_, stage ? kvarn->staging_first : kKvarnRingRows);
    return true;
  };
  const auto quantize_boundary = [&] {
    KvarnQuantizePassBoundary(s.kvarn_k, s.kvarn_v, s.kvarn_records,
                              s.kv_blocks, c.num_kv_heads, pos, n_tokens,
                              stream_, options_.kvarn_bits);
    return true;
  };
  const auto clear_context = [&] {
    return Check(hipMemsetAsync(s_.ctx, 0, count * sizeof(float), stream_),
                 "partial attention output initialization", error_msg);
  };
  const auto rotate_queries = [&] {
    RotateHeadRows(s_.q, n_tokens * c.num_heads, stream_);
    return true;
  };
  const auto quantize_groups = [&] {
    const std::uint32_t first =
        std::max(1U, kvarn->quant_first >> hip::kKvarnGroupShift);
    const std::uint32_t complete = end >> hip::kKvarnGroupShift;
    if (complete > first)
      KvarnQuantizeGroups(kvarn_staging_k_, kvarn_staging_v_, 0,
                          s.kvarn_records, 0, s.kv_blocks, c.num_kv_heads, 1,
                          first, complete - first, stream_,
                          kvarn->staging_first, options_.kvarn_bits);
    return true;
  };
  const auto wmma_tile = [&](const Shape& tile,
                             const std::uint32_t* tile_mask) {
    const auto first = tile.first_row;
    const auto at = std::size_t{first} * q_dim;
    const auto gate_stride = !kvarn && packed_gate ? 2 * q_dim : 0;
    auto* gates = kvarn ? nullptr
                  : gate_stride
                      ? s_.qg + std::size_t{first} * gate_stride + c.head_dim
                      : s_.attn_gate + at;
    return wmma(s_.q + at, gates, kvarn ? nullptr : s.k_cache,
                kvarn ? nullptr : s.v_cache, tile_mask, mask_words_,
                s_.ctx + at, tile.rows, start_pos + first, c.num_heads,
                c.num_kv_heads, c.head_dim, c.compress_ratio, stream_,
                pass.last_only && !pass.checkpoint, s.kv_blocks,
                kvarn ? &view : nullptr, gate_stride);
  };
  const auto wmma_dense = [&](const Shape& tile) {
    return wmma_tile(tile, nullptr);
  };
  const auto wmma_sparse = [&](const Shape& tile) {
    return wmma_tile(tile, mask + std::size_t{tile.first_row} * mask_words_);
  };
  const auto per_query = [&] {
    rocm::Attention(
        s_.q, kvarn ? nullptr : s.k_cache, kvarn ? nullptr : s.v_cache, mask,
        mask_words_, s_.ctx, split ? s_.attn_partials : nullptr, kAttnSplits,
        n_tokens, pos, c.num_heads, c.num_kv_heads, c.head_dim,
        c.compress_ratio, stream_, split ? s_.attn_lists : nullptr,
        split ? s_.attn_counts : nullptr,
        c.compress_ratio > 0 ? c.indexer_top_k / c.compress_ratio : 0,
        s.kv_blocks, kvarn ? &view : nullptr,
        format_.dense_attention_prefix ? c.indexer_top_k : 0);
    return true;
  };
  const auto rotate_context = [&] {
    RotateHeadRows(s_.ctx, n_tokens * c.num_heads, stream_);
    return true;
  };
  const auto save_kv = [&] {
    const auto copy = [&](std::size_t to, std::uint32_t from,
                          std::uint32_t rows) {
      return copy_kv(kvarn_staging_k_, kvarn_staging_v_, s.kvarn_k, s.kvarn_v,
                     from - kvarn->staging_first, to, rows, "KVarN chunk rows");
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
  };
  const auto packed_context_gate = [&] {
    GateRotatedContext(s_.ctx, s_.qg, stride, n_tokens, c.num_heads, stream_,
                       slabs);
    return true;
  };
  const auto q8_context_gate = [&] {
    return SigmoidMulQ8_1(s_.ctx, s_.attn_gate, count, s_.ctx_q8_1, stream_);
  };
  const auto rotating_context_gate = [&] {
    return SigmoidMulRotate(s_.ctx, s_.attn_gate, n_tokens, q_dim, slabs,
                            stream_);
  };
  const auto context_gate = [&] {
    SigmoidMul(s_.ctx, s_.attn_gate, count, stream_);
    return true;
  };
  const auto project_q8_context = [&] {
    return Dense(output, l.attn_out,
                 Q8Input{s_.ctx, s_.ctx_q8_1, n_tokens, q_dim}, out, error_msg);
  };
  const auto project_context = [&] {
    return Dense(output, l.attn_out, s_.ctx, out, n_tokens, error_msg);
  };
  const auto bind = [&](auto& call, bool enabled, std::uint32_t cols = 0,
                        std::uint32_t inner = 0) {
    return enabled ? Step::Bind(call, {n_tokens, cols, inner}) : Step{};
  };
  const route::AttentionFamilies<Step> families{
      .stage = bind(load_staging_lead,
                    stage && kvarn->staging_first < start_pos, kv_row),
      .index_shared = bind(project_shared_index, shared_indexer,
                           l.indexer_q.rows + l.indexer_k.rows, c.hidden_size),
      .index_slices =
          bind(project_index_slices, slices && !(project_index && index_fused),
               l.indexer_q.rows + l.indexer_k.rows, c.hidden_size),
      .index_fused =
          bind(fused_index, index_fused, c.indexer_head_dim, c.indexer_heads),
      .index_k = bind(project_index_key, s.index_k && separate_index,
                      l.indexer_k.rows, l.indexer_k.cols),
      .store_index =
          bind(store_index_keys, s.index_k && !index_fused, c.indexer_head_dim),
      .index_q = bind(project_index_query, sparse && separate_index,
                      l.indexer_q.rows, l.indexer_q.cols),
      .norm_index = bind(norm_index_query, sparse && !index_fused,
                         c.indexer_head_dim, c.indexer_heads),
      .rope_index = bind(rope_index_query, sparse && !index_fused,
                         c.indexer_head_dim, c.indexer_heads),
      .pool_index = bind(pool_index_keys, sparse && !index_fused,
                         c.indexer_head_dim, c.compress_ratio),
      .select =
          bind(select_blocks, sparse, c.indexer_head_dim, c.indexer_heads),
      .half_input = bind(prepare_half_input, qkv_fused, l.attn_qkv.cols),
      .project_qkv =
          projections_ready ? Step{}
          : qkv_fused ? bind(fused_qkv, true, l.attn_qkv.rows, l.attn_qkv.cols)
          : stacked ? bind(stacked_qkv, true, l.attn_qkv.rows, l.attn_qkv.cols)
                    : bind(grouped_qkv, l.attn_q.exl3 != nullptr,
                           l.attn_q.rows + l.attn_k.rows + l.attn_v.rows,
                           c.hidden_size),
      .quantize = bind(quantize_input, split_qkv, c.hidden_size),
      .project_q =
          bind(project_queries, split_qkv, l.attn_q.rows, l.attn_q.cols),
      .project_k = bind(project_keys, split_qkv, l.attn_k.rows, l.attn_k.cols),
      .project_v =
          bind(project_values, split_qkv, l.attn_v.rows, l.attn_v.cols),
      .qkv_terms = bind(add_qkv_terms,
                        split_qkv && lora_depth_ == 0 && lora_pass_.active),
      .prepare = query_rows ? bind(prepare_queries, true, q_dim, stride)
                            : bind(prepare_qkv, prepare, q_dim, stride),
      .unpack = bind(unpack, separate_kv && !query_rows, q_dim, stride),
      .prefetch = bind(prefetch, project_output && !sparse, c.hidden_size),
      .norm_q = bind(norm_queries, separate_kv && !query_rows, c.head_dim,
                     c.num_heads),
      .norm_k = bind(norm_keys, separate_kv, c.head_dim, c.num_kv_heads),
      .rope_q = bind(rope_queries, separate_kv && !query_rows, c.head_dim,
                     c.num_heads),
      .rope_k = bind(rope_keys, separate_kv, c.head_dim, c.num_kv_heads),
      .store_k = bind(store_keys, separate_kv, kv_row),
      .store_v = bind(store_values, separate_kv, kv_row),
      .rotate_kv = bind(rotate_kv, kvarn != nullptr, kv_row),
      .quant_boundary = bind(quantize_boundary, kvarn && !stage, kv_row),
      .clear_ctx = bind(clear_context, pass.last_only, q_dim),
      .rotate_q =
          bind(rotate_queries, kvarn && !query_rows, c.head_dim, c.num_heads),
      .quant_groups = bind(quantize_groups, stage, kv_row),
      .wmma_dense = bind(wmma_dense, pass.wmma, q_dim, kv_row),
      .wmma_sparse = bind(wmma_sparse, pass.wmma && sparse, q_dim, kv_row),
      .per_query = bind(per_query, !pass.wmma, q_dim, kv_row),
      .rotate_ctx =
          bind(rotate_context, kvarn && !query_rows, c.head_dim, c.num_heads),
      .save_kv = bind(save_kv, stage, kv_row),
      .gate = !gate ? Step{}
              : kvarn && query_rows
                  ? bind(packed_context_gate, true, q_dim, stride)
              : q8_gate       ? bind(q8_context_gate, true, q_dim)
              : rotate_output ? bind(rotating_context_gate, true, q_dim)
                              : bind(context_gate, true, q_dim),
      .output =
          q8_gate
              ? bind(project_q8_context, project_output, l.attn_out.rows, q_dim)
              : bind(project_context, project_output, l.attn_out.rows, q_dim)};
  // Each family occurs at most once, except WMMA, which can split both
  // checkpoint ranges at the dense/sparse boundary (up to four tiles).
  std::array<Step, sizeof(families) / sizeof(Step) + 3> steps;
  std::size_t size = 0;
  route::ScheduleAttention(families, pass, side_indexer,
                           [&](Step op, core::plan::Lane lane, bool join,
                               route::AttentionTile tile) {
                             op.shape.rows = tile.rows;
                             op.shape.first_row = tile.first;
                             op.lane = lane;
                             op.join_before = join;
                             steps.at(size++) = op;
                           });
  return RunLayerPlan(std::span(steps).first(size), error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
