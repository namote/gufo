// Gated DeltaNet (linear attention) layers and their state commit.

#include "src/models/qwen4exp/runtime/executor_internal.hpp"
#include "src/models/qwen4exp/runtime/gdn_plan.hpp"

namespace gufo::models::qwen4exp::rocm {

struct Executor::GdnPrograms {
  struct Layer {
    const GdnPlanSet* plans{};
    bool packed{};
    Exl3InputSlabs decode_slab{};
    const std::uint16_t* prefill_suh{};
    WeightType alpha_type{};
    decltype(&DenseF16SsmGemm) conv{};
  };
  std::map<GdnGeometry, GdnPlanSet> shapes;
  std::vector<Layer> layers;
};

struct Executor::GdnRun {
  const Executor& e;
  const DeviceLayer& l;
  Session::LinearState& state;
  const GdnPrograms::Layer& layer;
  const GdnRecipe& recipe;
  const float* x;
  float* out;
  std::uint32_t n_tokens;
  bool speculative;
  std::string* error_msg;
  GdnCheckpoint checkpoint;
  GdnChain chain;
  const std::uint16_t* mixed_rotated;
  std::uint16_t* prefill_slab;
  ConvertedRows mixed;
  Q8Input xq{};
  hipEvent_t z_ready{};
  Exl3InputSlabs out_slabs{};

  ~GdnRun() {
    if (z_ready)
      (void)hipStreamWaitEvent(e.stream_, z_ready, 0);
  }
  const auto& c() const { return e.config(); }
  ProjectionLaunch main() const { return {e.stream_, e.exl3_, nullptr, mixed}; }

  bool alpha_side() {
    return e.Dense({e.side_stream_, e.exl3_side_, nullptr, mixed},
                   l.ssm_alpha_beta, x, e.s_.alpha_beta, n_tokens, error_msg);
  }
  bool half_input() {
    if (!mixed.half) {
      e.PrepareHalfInput(e.stream_, x, n_tokens, l.ssm_in.cols);
      mixed.half = static_cast<const __half*>(e.s_.x_half);
    }
    return true;
  }
  bool convolve() {
    if (!layer.conv(l.ssm_in.data, mixed.half, l.ssm_conv1d.f32(),
                    state.conv_state, e.s_.qkvz, e.s_.conv_scratch, n_tokens,
                    l.ssm_in.rows, l.ssm_in.cols, c().SsmConvChannels(),
                    c().ssm_conv_kernel, e.stream_, checkpoint.tokens,
                    e.side_stream_, e.side_start_)) {
      AssignError(error_msg, "fused SSM convolution launch failed");
      return false;
    }
    if (!Check(hipEventRecord(e.side_done_, e.side_stream_), "side stream join",
               error_msg)) {
      (void)hipStreamSynchronize(e.side_stream_);
      return false;
    }
    z_ready = e.side_done_;
    return true;
  }
  bool packed_projection() {
    const LoraNest nest(e);
    return e.DenseImpl(main(), l.ssm_in, x, e.s_.qkvz, n_tokens, error_msg);
  }
  bool grouped() {
    const LoraNest nest(e);
    return e.Exl3GroupImpl({&l.ssm_qkv, &l.ssm_gate}, {e.s_.qkv, e.s_.z}, x,
                           n_tokens, error_msg, 0, mixed_rotated);
  }
  bool quantize() {
    return e.Quantize(e.stream_, x, n_tokens, c().hidden_size, &xq, error_msg,
                      mixed.q8);
  }
  template<auto W, auto Y, bool Quantized>
  bool project_input() {
    const LoraNest nest(e);
    if constexpr (Quantized)
      return e.DenseImpl(main(), l.*W, xq, e.s_.*Y, error_msg);
    return e.DenseImpl(main(), l.*W, x, e.s_.*Y, n_tokens, error_msg);
  }
  bool prefetch() {
    e.PrefetchWeights(n_tokens, &e.DecodeMixerDown(l.hc_ffn),
                      kPrefetchMixerBytes, &l.ssm_out, kPrefetchOutputBytes);
    return true;
  }
  bool alpha_main() {
    const LoraNest nest(e);
    return e.DenseImpl(main(), l.ssm_alpha_beta, x, e.s_.alpha_beta, n_tokens,
                       error_msg);
  }
  bool terms() {
    return e.LoraAfterGroup(
        e.stream_, {&l.ssm_in, &l.ssm_qkv, &l.ssm_gate, &l.ssm_alpha_beta},
        {layer.packed && recipe.input != GdnInput::kConvolved ? e.s_.qkvz
                                                              : nullptr,
         layer.packed ? nullptr : e.s_.qkv, layer.packed ? nullptr : e.s_.z,
         recipe.alpha == GdnAlpha::kMain ? e.s_.alpha_beta : nullptr},
        x, n_tokens, error_msg);
  }

  unsigned half_stride() const {
    return recipe.output == GdnOutput::kHalfPadded ? l.ssm_out.cols + 32 : 0;
  }
  bool recur(bool fused_alpha) {
    const auto channels = c().SsmConvChannels(), value_dim = c().SsmValueDim();
    const bool half = recipe.output == GdnOutput::kHalf ||
                      recipe.output == GdnOutput::kHalfPadded;
    const bool tiled = recipe.output == GdnOutput::kTiled;
    if (recipe.output == GdnOutput::kRotated) {
      out_slabs = layer.decode_slab;
      out_slabs.pass_rows = gufo::hip::Exl3FastPassRows(n_tokens);
    } else if (recipe.output == GdnOutput::kPrefillRotated) {
      out_slabs.suh[0] = layer.prefill_suh;
      out_slabs.out = prefill_slab;
      out_slabs.count = 1;
      out_slabs.pass_rows = n_tokens;
      out_slabs.k = value_dim;
      out_slabs.row_major = 1;
    }
    const auto& sc = e.s_;
    const auto& ab = l.ssm_alpha_beta;
    if (!GatedDeltaNet(
            layer.packed ? sc.qkvz : sc.qkv,
            layer.packed ? l.ssm_in.rows : channels,
            layer.packed ? sc.qkvz + channels : sc.z,
            layer.packed ? l.ssm_in.rows : value_dim, sc.alpha_beta,
            l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(),
            state.conv_state, sc.conv_scratch, sc.qn, sc.kn, sc.gdn_raw,
            state.state, sc.gdn_out, tiled ? sc.x_q8t : nullptr,
            speculative && !chain.ring ? state.state_snapshots : RollbackRows{},
            speculative ? state.conv_snapshots : RollbackRows{}, n_tokens,
            c().ssm_num_k_heads, c().ssm_num_v_heads, c().ssm_head_dim,
            c().ssm_conv_kernel, recipe.row_split,
            recipe.input == GdnInput::kConvolved, c().rms_eps, e.stream_,
            half ? reinterpret_cast<__half*>(sc.gdn_out) : nullptr, checkpoint,
            half_stride(),
            recipe.output == GdnOutput::kQ8 ? sc.gdn_q8_1 : nullptr, z_ready,
            e.format_.stable_conv, out_slabs.count ? &out_slabs : nullptr,
            e.options_.recurrent_state,
            e.stream_ != e.side_stream_ ? e.gdn_fused_state_ : nullptr,
            fused_alpha ? GdnAlphaBeta{ab.data, layer.alpha_type, x, ab.cols,
                                       sc.alpha_beta}
                        : GdnAlphaBeta{},
            nullptr, chain)) {
      AssignError(error_msg, "DeltaNet launch failed");
      return false;
    }
    z_ready = nullptr;
    return true;
  }
  bool recurrence() { return recur(false); }
  bool recurrence_alpha() { return recur(true); }
  template<auto Gemm>
  bool project_half() {
    if (Gemm(l.ssm_out.data, reinterpret_cast<__half*>(e.s_.gdn_out), out,
             n_tokens, l.ssm_out.rows, l.ssm_out.cols, e.stream_,
             half_stride()))
      return true;
    AssignError(error_msg, "SSM output F16 GEMM failed");
    return false;
  }
  bool project_tiled() {
    if (W8A8Gemm(l.ssm_out.data, e.s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                 l.ssm_out.cols, e.stream_))
      return true;
    AssignError(error_msg, "W8A8 GEMM failed");
    return false;
  }
  bool project_q8() {
    return e.Dense(
        {e.stream_, e.exl3_}, l.ssm_out,
        Q8Input{e.s_.gdn_out, e.s_.gdn_q8_1, n_tokens, c().SsmValueDim()}, out,
        error_msg);
  }
  bool project_float() {
    return e.Dense(
        {e.stream_, e.exl3_, out_slabs.count ? out_slabs.out : nullptr},
        l.ssm_out, e.s_.gdn_out, out, n_tokens, error_msg);
  }

  static core::plan::KernelTable Kernels() {
    using G = GdnRun;
    using core::plan::FamilyKernel;
    return {
        {"side_alpha", FamilyKernel<G, &G::alpha_side>},
        {"half_input", FamilyKernel<G, &G::half_input>},
        {"convolve", FamilyKernel<G, &G::convolve>},
        {"packed", FamilyKernel<G, &G::packed_projection>},
        {"grouped", FamilyKernel<G, &G::grouped>},
        {"quantize", FamilyKernel<G, &G::quantize>},
        {"qkv", FamilyKernel<G, &G::project_input<&DeviceLayer::ssm_qkv,
                                                  &Scratch::qkv, false>>},
        {"qkv_q8",
         FamilyKernel<
             G, &G::project_input<&DeviceLayer::ssm_qkv, &Scratch::qkv, true>>},
        {"gate",
         FamilyKernel<
             G, &G::project_input<&DeviceLayer::ssm_gate, &Scratch::z, false>>},
        {"gate_q8",
         FamilyKernel<
             G, &G::project_input<&DeviceLayer::ssm_gate, &Scratch::z, true>>},
        {"prefetch", FamilyKernel<G, &G::prefetch>},
        {"alpha", FamilyKernel<G, &G::alpha_main>},
        {"terms", FamilyKernel<G, &G::terms>},
        {"recurrence", FamilyKernel<G, &G::recurrence>},
        {"recurrence_alpha", FamilyKernel<G, &G::recurrence_alpha>},
        {"out_half", FamilyKernel<G, &G::project_half<DenseF16Gemm>>},
        {"out_half4", FamilyKernel<G, &G::project_half<qwen4::SsmOutF16Gemm>>},
        {"out_q8", FamilyKernel<G, &G::project_q8>},
        {"out_tiled", FamilyKernel<G, &G::project_tiled>},
        {"out", FamilyKernel<G, &G::project_float>}};
  }
};

void Executor::PrepareGdnPlans() {
  const auto& c = config();
  auto programs = std::make_shared<GdnPrograms>();
  const auto kernels = GdnRun::Kernels();
  const auto& layers = model_->layers();
  programs->layers.resize(layers.size());
  for (std::size_t i = 0; i < layers.size(); ++i) {
    const auto& l = layers[i];
    if (!l.linear)
      continue;
    auto& loaded = programs->layers[i];
    const auto& ab = l.ssm_alpha_beta;
    const auto& w = l.ssm_out;
    const auto output = w.exl3;
    loaded.packed = !l.ssm_in.empty();
    const DeviceTensor* const consumer[]{&w};
    loaded.decode_slab = Exl3Slabs(consumer, 1);
    const bool plain =
        !ab.exl3 && (ab.type == GgmlType::kF32 || ab.type == GgmlType::kF16 ||
                     ab.type == GgmlType::kBF16);
    if (plain)
      loaded.alpha_type = SmallType(ab.type);
    const bool packed_f16 =
        l.ssm_in.type == GgmlType::kQ8_0 &&
        route::DenseF16Shape(l.ssm_in.rows, l.ssm_in.cols) &&
        l.ssm_in.cols <= model_->max_half_cols() &&
        c.ssm_conv_kernel == kSsmConvTaps;
    GdnGeometry geometry{
        .hidden = c.hidden_size,
        .channels = c.SsmConvChannels(),
        .value = c.SsmValueDim(),
        .alpha_rows = ab.rows,
        .out_rows = w.rows,
        .input = loaded.packed    ? GdnInput::kPacked
                 : l.ssm_qkv.exl3 ? GdnInput::kGroup
                                  : GdnInput::kSeparate,
        .conv = packed_f16
                    ? route::SsmFusedConvKernel(l.ssm_in.rows, l.ssm_in.cols,
                                                c.SsmConvChannels())
                    : route::SsmConv::kNone,
        .half = route::SsmOutF16Kernel(w.rows, w.cols),
        .plain_alpha = !ab.exl3,
        .fused_alpha = plain && format_.fused_decode_kernels &&
                       ab.rows == 2 * c.ssm_num_v_heads,
        .tiled = w.type == GgmlType::kQ8_0,
        .q8 = w.type == GgmlType::kQ8_0 && c.ssm_head_dim == 128 &&
              w.cols == c.SsmValueDim() && UnpaddedQ8(c.SsmValueDim()),
        .decode_rotate =
            loaded.decode_slab.count && loaded.decode_slab.k == c.SsmValueDim(),
        .prefill_rotate = exl3_producer_rotation_ && output && w.experts == 1 &&
                          w.output_begin == 0 && w.rows == output->n &&
                          w.cols == output->k && output->k == c.SsmValueDim() &&
                          gufo::hip::Exl3PrefillSupported(*output),
        .side = SideBranchAvailable(),
        .q8_inputs =
            format_.stable_projections
                ? 0U
                : unsigned(l.ssm_qkv.type == GgmlType::kQ8_0) |
                      (unsigned(l.ssm_gate.type == GgmlType::kQ8_0) << 1)};
    loaded.conv = geometry.conv == route::SsmConv::kQwen4
                      ? qwen4::DenseF16SsmGemm8192
                      : DenseF16SsmGemm;
    if (geometry.prefill_rotate) {
      loaded.prefill_suh = output->suh;
      // A row offset preserves the required alignment whenever the
      // corresponding row stride satisfies SelectGdnPrefill's float2/float4
      // predicate.
      for (const bool convolved : {false, true})
        geometry.prefill_unrotated[convolved] =
            SelectGdnPrefill(
                true, false, format_.stable_conv, convolved, c.ssm_conv_kernel,
                false, true, loaded.packed ? s_.qkvz : s_.qkv,
                loaded.packed ? l.ssm_in.rows : geometry.channels,
                loaded.packed ? s_.qkvz + geometry.channels : s_.z,
                loaded.packed ? l.ssm_in.rows : geometry.value, s_.conv_scratch,
                geometry.channels) != GdnPrefillRoute::kDecode;
    }
    loaded.plans = &programs->shapes.try_emplace(geometry, geometry, kernels)
                        .first->second;
  }
  gdn_programs_ = std::move(programs);
}

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output, GdnCheckpoint checkpoint,
                               GdnChain chain,
                               const std::uint16_t* mixed_rotated,
                               ConvertedRows mixed) const {
  const auto& layer = gdn_programs_->layers[LayerIndex(l)];
  const auto [slab, capacity] = Exl3DenseRotationSlab();
  const auto roles = lora_pass_.active ? LoraRoles(l) : 0;
  using F = route::LoraFusedRoute;
  const unsigned key =
      (prefill_phase ? kGdnPrefill : 0U) |
      (n_tokens > kVecBatch ? kGdnWide : 0U) |
      (n_tokens >= 1024 ? kGdnPadded : 0U) |
      (n_tokens <= scratch_rows_ ? kGdnFits : 0U) |
      (speculative ? kGdnVerify : 0U) | (projections_ready ? kGdnReady : 0U) |
      (project_output ? kGdnProject : 0U) |
      (slab && n_tokens <= scratch_rows_ &&
               std::uint64_t{n_tokens} * config().SsmValueDim() <= capacity
           ? kGdnRotationSpace
           : 0U) |
      (lora_depth_ == 0 && lora_pass_.active ? kGdnTerms : 0U) |
      (roles & route::LoraHiddenRoles(F::kSsmConvGemm) ? kGdnAdaptInput : 0U) |
      (roles & route::LoraHiddenRoles(F::kAlphaBetaInGdn) ? kGdnAdaptAlpha
                                                          : 0U) |
      (roles & route::LoraHiddenRoles(F::kSsmOutStaged) ? kGdnAdaptOutput : 0U);
  const auto& [recipe, launches] = (*layer.plans)[key];
  GdnRun run{*this,         l,        s,           layer,     recipe,     x,
             out,           n_tokens, speculative, error_msg, checkpoint, chain,
             mixed_rotated, slab,     mixed};
  return RunLayerPlan(launches, &run, error_msg);
}

bool Executor::MaterializeGdn(const Session& session, std::string* error_msg,
                              MaterializeOn on) const {
  const std::lock_guard lock(session.gdn_chain_mutex_);
  if (session.chain_broken_) {
    AssignError(error_msg,
                "a failed decode pass left the recurrent state inconsistent");
    return false;
  }
  if (session.chain_rows_ == 0)
    return true;
  if (session.chain_spec_) {
    AssignError(error_msg,
                "recurrent state read before its verification rolled back");
    return false;
  }
  const Config& c = config();
  const hipStream_t stream =
      on == MaterializeOn::kIdle ? chain_stream_ : stream_;
  if (!ApplyGdnChains(session.chain_layers_, session.state_format_,
                      session.chain_start_, session.chain_rows_,
                      session.chain_round_, c.ssm_num_k_heads,
                      c.ssm_num_v_heads, stream) ||
      !Check(hipGetLastError(), "recurrent chain", error_msg) ||
      (on == MaterializeOn::kIdle &&
       !Check(hipStreamSynchronize(stream), "recurrent chain", error_msg))) {
    // Unknown how much ran: the next reader must not trust the states.
    session.chain_broken_ = true;
    return false;
  }
  session.chain_start_ =
      (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
  session.chain_rows_ = 0;
  session.chain_round_ = 0;
  return true;
}

bool Executor::CommitGdnStates(Session& session, std::uint32_t keep,
                               std::uint32_t n, std::string* error_msg,
                               bool* conv_restored) const {
#ifndef NDEBUG
  // Only unchained verifications commit, from materialized states.
  if (n > 1) {
    const std::lock_guard lock(session.gdn_chain_mutex_);
    assert(session.chain_rows_ == 0);
  }
#endif
  if (conv_restored != nullptr)
    *conv_restored = false;
  if (n <= 1)
    return true;  // a one-token batch updates its state in place
  if (n > kWideSegmentRows)
    return RollbackWide(session, keep, n, error_msg);
  const Config& c = config();
  const bool conv = conv_restored && keep < n;
  const auto batch = session.GatherGdnLayers(
      stream_, error_msg, [&](auto& entry, std::size_t, const auto& l) {
        entry = {l.state, nullptr, l.state_snapshots, l.conv_state,
                 conv ? l.conv_snapshots.rows[keep - 1] : nullptr};
      });
  if (!batch)
    return false;
  RestoreGdnLayers(*batch, options_.recurrent_state, keep, n, c.ssm_num_k_heads,
                   c.ssm_num_v_heads, c.ConvHistoryElements(), stream_);
  if (conv_restored)
    *conv_restored = conv;
  return Check(hipGetLastError(), "state commit", error_msg);
}

bool Executor::RollbackWide(Session& session, std::uint32_t keep,
                            std::uint32_t n, std::string* error_msg) const {
  // ForwardWide ran consecutive segments of kWideSegmentRows rows (the last
  // may be shorter). Segment 0 used the session's rollback rows, segment
  // s >= 1 wide_segments_[s - 1]. After the pass the live state holds every
  // row, wide_state_ the last segment's start and wide_base_ the state
  // before the pass (ForwardBatchImpl).
  // Keeping every row leaves the states and histories as the pass left
  // them: nothing to commit, whatever owns the wide rows now.
  if (keep == n && n > kWideSegmentRows) {
    if (wide_owner_ == &session)
      wide_owner_ = nullptr;
    return true;
  }
  constexpr std::uint32_t kRows = kWideSegmentRows;
  const std::uint32_t last = (n - 1) / kRows;
  if (wide_owner_ != &session || keep == 0 || keep > n ||
      wide_segments_.size() < last || wide_state_.empty()) {
    AssignError(error_msg, "rollback outside the wide verification");
    return false;
  }
  wide_owner_ = nullptr;
  const Config& c = config();
  const std::uint32_t segment = (keep - 1) / kRows;
  const std::uint32_t local = keep - segment * kRows;
  const auto count = [&](std::uint32_t s) {
    return std::min(kRows, n - s * kRows);
  };
  const auto records = [&](std::uint32_t s, std::size_t il) -> RollbackRows {
    return s == 0 ? session.linear_[il].state_snapshots
                  : wide_segments_[s - 1].state[il];
  };
  // Whole kept segment: its end history is the next segment's start, or
  // the live history after the last one. Otherwise that segment's row.
  const bool whole = local == count(segment);
  const auto conv_source = [&](std::size_t il) -> const float* {
    return whole ? (segment == last ? nullptr
                                    : wide_segments_[segment].conv_start[il])
                 : (segment == 0 ? session.linear_[il].conv_snapshots
                                 : wide_segments_[segment - 1].conv[il])
                       .rows[local - 1];
  };
  // Keeping every row leaves the live state and histories as the pass left
  // them. Otherwise the commit starts from the kept segment's start:
  // wide_state_ for the last segment, wide_base_ (then every earlier
  // segment in full) before it.
  if (keep < n) {
    const std::uint32_t first = segment == last ? last : 0;
    const auto& from = segment == last ? wide_state_ : wide_base_;
    const std::size_t conv_elems = c.ConvHistoryElements();
    for (std::uint32_t s = first; s <= segment; ++s) {
      const std::uint32_t rows = s < segment ? kRows : local;
      const auto batch = session.GatherGdnLayers(
          stream_, error_msg, [&](auto& entry, std::size_t il, const auto& l) {
            entry = {l.state, s == first ? from[il] : nullptr, records(s, il),
                     l.conv_state, s == segment ? conv_source(il) : nullptr};
          });
      if (!batch)
        return false;
      RestoreGdnLayers(*batch, options_.recurrent_state, rows, count(s),
                       c.ssm_num_k_heads, c.ssm_num_v_heads, conv_elems,
                       stream_);
      if (!Check(hipGetLastError(), "wide state commit", error_msg))
        return false;
    }
  }
  if (session.ple_history_ != nullptr) {
    const float* ple =
        whole ? (segment == last ? nullptr : wide_segments_[segment].ple_start)
              : (segment == 0 ? session.ple_snapshots_
                              : wide_segments_[segment - 1].ple)
                    .rows[local - 1];
    if (ple != nullptr &&
        !Check(hipMemcpyAsync(
                   session.ple_history_, ple,
                   std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float),
                   hipMemcpyDeviceToDevice, stream_),
               "wide PLE rollback", error_msg))
      return false;
  }
  return true;
}

bool Executor::UndoWidePass(Session& session, const NgramHistory& ngram,
                            const WideProgress& progress,
                            std::string* error_msg) const {
  // Positions, pooled blocks and the MTP frontier advance only when the pass
  // succeeds; KV rows past the position are unread. What the pass may have
  // advanced in place: the recurrent states (each layer's last segment),
  // the convolution and PLE histories, and the host n-gram history.
  // Nothing changes when the undo is refused.
  if (progress.hidden_written) {
    AssignError(error_msg,
                "the pass already overwrote the MTP target hidden rows");
    return false;
  }
  // KVarN: the tail (flushed_end, written_end) advances only in FinishKvarn,
  // on success; kvarn_pass_ is replanned by the next pass. PlanKvarn's flush
  // quantizes groups before group_floor(start) from committed ring rows (none
  // while flushed_end >= group_floor(position), which every committed state
  // keeps). The pass's FP16 rows land in ring slots of positions
  // [start - kKvarnRingTokens, end - kKvarnRingTokens), all before the cell
  // of `start` (the ring holds a cell plus two groups, a pass at most 64
  // rows): no reader and no capture (cell rows from the cell start) reads
  // them. A pass crossing a group end quantizes the group holding `start`
  // in place, rows past `start` included. When that group was already
  // flushed (a rollback rewound into it), its records no longer match the
  // committed rows: reopen it as the next pass would (flushed_end at its
  // floor, as a restore sets it); its committed rows are in the ring.
  if (session.kvarn_ && !session.kvarn_pass_.prefill &&
      session.kvarn_pass_.start == session.spec_base_ &&
      session.kvarn_pass_.start < session.kvarn_tail_.flushed_end) {
    session.kvarn_tail_.flushed_end =
        std::max(hip::kKvarnSinkTokens,
                 session.kvarn_pass_.start >> hip::kKvarnGroupShift
                                                  << hip::kKvarnGroupShift);
  }
  const Config& c = config();
  if (progress.bases_taken) {
    // Every linear layer, reached or not: an unreached one copies its own
    // value back. One launch when it fits.
    const std::size_t conv_elems = c.ConvHistoryElements();
    const auto live = session.GatherGdnLayers(
        stream_, error_msg, [&](auto& entry, std::size_t il, const auto& l) {
          entry = {
              l.state, wide_base_[il], {}, l.conv_state, wide_conv_base_[il]};
        });
    if (!live)
      return false;
    RestoreGdnLayers(*live, options_.recurrent_state, 0, 1, c.ssm_num_k_heads,
                     c.ssm_num_v_heads, conv_elems, stream_);
    if (!Check(hipGetLastError(), "wide pass undo", error_msg) ||
        (session.ple_history_ != nullptr &&
         !Check(hipMemcpyAsync(
                    session.ple_history_, wide_ple_base_,
                    std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float),
                    hipMemcpyDeviceToDevice, stream_),
                "wide pass undo", error_msg)))
      return false;
  }
  if (!Check(hipStreamSynchronize(stream_), "wide pass undo", error_msg))
    return false;
  session.ngram_ = ngram;
  session.spec_tokens_ = 0;
  if (wide_owner_ == &session)
    wide_owner_ = nullptr;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
