// Gated DeltaNet (linear attention) layers and their state commit.

#include "src/models/qwen4exp/runtime/executor_internal.hpp"
#include "src/models/qwen4exp/runtime/gdn_plan.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output, GdnCheckpoint checkpoint,
                               GdnChain chain,
                               const std::uint16_t* mixed_rotated) const {
  using core::plan::Lane;
  using core::plan::Shape;
  using core::plan::Step;
  const Config& c = config();
  const auto channels = c.SsmConvChannels();
  const auto value_dim = c.SsmValueDim();
  const bool packed = !l.ssm_in.empty();
  const auto conv_kernel =
      route::SsmFusedConvKernel(l.ssm_in.rows, l.ssm_in.cols, channels);
  const bool convolved =
      !projections_ready && packed && !speculative && WidePrefill(n_tokens) &&
      n_tokens <= scratch_rows_ && DenseF16Route(l.ssm_in, n_tokens) &&
      LoraAllows(route::LoraFusedRoute::kSsmConvGemm, l) &&
      conv_kernel != route::SsmConv::kNone && c.ssm_conv_kernel == kSsmConvTaps;
  const auto input = projections_ready ? GdnInput::kReady
                     : convolved       ? GdnInput::kConvolved
                     : packed          ? GdnInput::kPacked
                     : l.ssm_qkv.exl3  ? GdnInput::kGroup
                                       : GdnInput::kSeparate;
  const auto& ab = l.ssm_alpha_beta;
  const bool side_alpha = input == GdnInput::kGroup && ab.exl3 == nullptr &&
                          n_tokens <= kVecBatch && SideBranchAvailable();
  const bool fused_alpha =
      !projections_ready && !side_alpha && ab.exl3 == nullptr &&
      format_.fused_decode_kernels && !MatrixRows(n_tokens) &&
      LoraAllows(route::LoraFusedRoute::kAlphaBetaInGdn, l) &&
      ab.rows == 2 * c.ssm_num_v_heads &&
      (ab.type == GgmlType::kF32 || ab.type == GgmlType::kF16 ||
       ab.type == GgmlType::kBF16);
  const auto alpha = projections_ready ? GdnAlpha::kReady
                     : side_alpha      ? GdnAlpha::kSide
                     : fused_alpha     ? GdnAlpha::kFused
                                       : GdnAlpha::kMain;
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // An adapted ssm_out reads GatedDeltaNet's F32 rows: no staged input.
  const bool out_staged = LoraAllows(route::LoraFusedRoute::kSsmOutStaged, l);
  const bool tiled = project_output && out_staged && MatrixRows(n_tokens) &&
                     l.ssm_out.type == GgmlType::kQ8_0 &&
                     n_tokens <= scratch_rows_;
  const auto out_f16 = route::SsmOutF16Kernel(l.ssm_out.rows, l.ssm_out.cols);
  const bool half_output = tiled && out_f16 != route::SsmOutF16::kNone;
  auto* out_half =
      half_output ? reinterpret_cast<__half*>(s_.gdn_out) : nullptr;
  // Shift successive rows off the 12 KiB pitch while retaining every half.
  // The existing F32 scratch has room for these slightly padded F16 rows.
  const std::uint32_t half_stride =
      half_output && n_tokens >= 1024 ? l.ssm_out.cols + 32 : 0;
  // A decode batch's output projection reads the epilogue's Q8_1 rows.
  const bool out_q8_1 = out_staged && project_output && !tiled &&
                        !MatrixRows(n_tokens) && c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  const auto* qkv_rows = packed ? s_.qkvz : s_.qkv;
  const auto qkv_stride = packed ? l.ssm_in.rows : channels;
  const auto* z_rows = packed ? s_.qkvz + channels : s_.z;
  const auto z_stride = packed ? l.ssm_in.rows : value_dim;
  const bool row_split = MatrixRows(n_tokens) && !speculative;
  // EXL3 decode: the epilogue also rotates its rows for ssm_out.
  const DeviceTensor* const out_consumer[] = {&l.ssm_out};
  auto out_slabs = out_staged && project_output && !tiled
                       ? Exl3Slabs(out_consumer, n_tokens)
                       : Exl3InputSlabs{};
  if (out_slabs.k != value_dim)
    out_slabs = {};
  // EXL3 prefill: the epilogue rotates its rows into the dense prefill slab
  // the fused ssm_out projection reads (Exl3DensePrefill skips its own
  // rotation): the same FP16 rows, one pass over them fewer.
  const auto* out_linear = l.ssm_out.exl3;
  if (out_staged && exl3_producer_rotation_ && prefill_phase &&
      project_output && !tiled && out_linear != nullptr &&
      l.ssm_out.experts == 1 && l.ssm_out.output_begin == 0 &&
      l.ssm_out.rows == out_linear->n && l.ssm_out.cols == out_linear->k &&
      out_linear->k == value_dim &&
      gufo::hip::Exl3PrefillSupported(*out_linear) &&
      SelectGdnPrefill(row_split, false, format_.stable_conv, convolved,
                       c.ssm_conv_kernel, false, !out_q8_1, qkv_rows,
                       qkv_stride, z_rows, z_stride, s_.conv_scratch,
                       channels) == GdnPrefillRoute::kDecode) {
    const auto [slab, capacity] = Exl3DenseRotationSlab();
    const auto piece =
        std::min<std::size_t>(scratch_rows_, capacity / value_dim);
    if (slab != nullptr && n_tokens <= piece) {
      out_slabs = {};
      out_slabs.suh[0] = out_linear->suh;
      out_slabs.out = slab;
      out_slabs.count = 1;
      out_slabs.pass_rows = n_tokens;
      out_slabs.k = value_dim;
      out_slabs.row_major = 1;
    }
  }
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event{};
    ~ZJoin() {
      if (event)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};  // Also order scratch reuse on an error before recurrence.
  const ProjectionLaunch main{stream_, exl3_};
  Q8Input xq;
  auto alpha_side = [&] {
    return Dense({side_stream_, exl3_side_}, ab, x, s_.alpha_beta, n_tokens,
                 error_msg);
  };
  auto half_input = [&] {
    PrepareHalfInput(stream_, x, n_tokens, l.ssm_in.cols);
    return true;
  };
  const auto conv_gemm = conv_kernel == route::SsmConv::kQwen4
                             ? qwen4::DenseF16SsmGemm8192
                             : DenseF16SsmGemm;
  auto convolve = [&] {
    if (!conv_gemm(l.ssm_in.data, static_cast<const __half*>(s_.x_half),
                   l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch,
                   n_tokens, l.ssm_in.rows, l.ssm_in.cols, channels,
                   c.ssm_conv_kernel, stream_, checkpoint.tokens, side_stream_,
                   side_start_)) {
      AssignError(error_msg, "fused SSM convolution launch failed");
      return false;
    }
    if (!Check(hipEventRecord(side_done_, side_stream_), "side stream join",
               error_msg)) {
      (void)hipStreamSynchronize(side_stream_);
      return false;
    }
    z_join.event = side_done_;
    return true;
  };
  auto packed_projection = [&] {
    const LoraNest nest(*this);
    return DenseImpl(main, l.ssm_in, x, s_.qkvz, n_tokens, error_msg);
  };
  auto grouped = [&] {
    const LoraNest nest(*this);
    return Exl3GroupImpl({&l.ssm_qkv, &l.ssm_gate}, {s_.qkv, s_.z}, x, n_tokens,
                         error_msg, 0, mixed_rotated);
  };
  auto quantize = [&] {
    return Quantize(stream_, x, n_tokens, c.hidden_size, &xq, error_msg);
  };
  auto qkv = [&] {
    const LoraNest nest(*this);
    return DenseImpl(main, l.ssm_qkv, xq, s_.qkv, error_msg);
  };
  auto gate = [&] {
    const LoraNest nest(*this);
    return DenseImpl(main, l.ssm_gate, xq, s_.z, error_msg);
  };
  auto prefetch = [&] {
    PrefetchWeights(n_tokens, &DecodeMixerDown(l.hc_ffn), kPrefetchMixerBytes,
                    &l.ssm_out, kPrefetchOutputBytes);
    return true;
  };
  auto alpha_main = [&] {
    const LoraNest nest(*this);
    return DenseImpl(main, ab, x, s_.alpha_beta, n_tokens, error_msg);
  };
  auto terms = [&] {
    return LoraAfterGroup(stream_, {&l.ssm_in, &l.ssm_qkv, &l.ssm_gate, &ab},
                          {packed && !convolved ? s_.qkvz : nullptr,
                           packed ? nullptr : s_.qkv, packed ? nullptr : s_.z,
                           alpha == GdnAlpha::kMain ? s_.alpha_beta : nullptr},
                          x, n_tokens, error_msg);
  };
  auto recurrence = [&] {
    // The tiled route writes x_q8t: no cached entry may name it after this.
    if (tiled && !half_output)
      staging_.q8 = {};
    if (!GatedDeltaNet(
            qkv_rows, qkv_stride, z_rows, z_stride, s_.alpha_beta,
            l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(),
            s.conv_state, s_.conv_scratch, s_.qn, s_.kn, s_.gdn_raw, s.state,
            s_.gdn_out, tiled && !half_output ? s_.x_q8t : nullptr,
            speculative && chain.ring == nullptr ? s.state_snapshots
                                                 : RollbackRows{},
            speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
            c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
            c.ssm_conv_kernel, row_split, convolved, c.rms_eps, stream_,
            out_half, checkpoint, half_stride, out_q8_1 ? s_.gdn_q8_1 : nullptr,
            z_join.event, format_.stable_conv,
            out_slabs.count != 0 ? &out_slabs : nullptr,
            options_.recurrent_state,
            // One counter block: the fused launch runs on the main
            // stream only.
            stream_ != side_stream_ ? gdn_fused_state_ : nullptr,
            fused_alpha ? GdnAlphaBeta{ab.data, SmallType(ab.type), x, ab.cols,
                                       s_.alpha_beta}
                        : GdnAlphaBeta{},
            nullptr, chain)) {
      AssignError(error_msg, "DeltaNet launch failed");
      return false;
    }
    z_join.event = nullptr;
    return true;
  };
  const auto half_gemm = out_f16 == route::SsmOutF16::kRowGroup4 && half_stride
                             ? qwen4::SsmOutF16Gemm
                             : DenseF16Gemm;
  auto project_half = [&] {
    if (half_gemm(l.ssm_out.data, out_half, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_, half_stride))
      return true;
    AssignError(error_msg, "SSM output F16 GEMM failed");
    return false;
  };
  auto project_tiled = [&] {
    if (W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                 l.ssm_out.cols, stream_))
      return true;
    AssignError(error_msg, "W8A8 GEMM failed");
    return false;
  };
  auto project_q8 = [&] {
    return Dense(main, l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  };
  auto project_float = [&] {
    return Dense({stream_, exl3_, out_slabs.count ? out_slabs.out : nullptr},
                 l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
  };
  auto bind = [&](auto& op, std::uint32_t cols, std::uint32_t inner = 0) {
    return Step::Bind(op, Shape{n_tokens, cols, inner});
  };
  const auto output = [&](auto& op) {
    return bind(op, l.ssm_out.rows, l.ssm_out.cols);
  };
  const GdnKernels<Step> kernels{
      .alpha_side = bind(alpha_side, ab.rows, ab.cols),
      .half_input = bind(half_input, l.ssm_in.cols),
      .convolve = bind(convolve, l.ssm_in.rows, l.ssm_in.cols),
      .packed = bind(packed_projection, l.ssm_in.rows, l.ssm_in.cols),
      .grouped = bind(grouped, l.ssm_qkv.rows + l.ssm_gate.rows, c.hidden_size),
      .quantize = bind(quantize, c.hidden_size),
      .qkv = bind(qkv, l.ssm_qkv.rows, l.ssm_qkv.cols),
      .gate = bind(gate, l.ssm_gate.rows, l.ssm_gate.cols),
      .prefetch = bind(prefetch, c.hidden_size),
      .alpha_main = bind(alpha_main, ab.rows, ab.cols),
      .input_terms = bind(terms, c.hidden_size),
      .recurrence = bind(recurrence, value_dim, channels),
      .output = half_output ? output(project_half)
                : tiled     ? output(project_tiled)
                : out_q8_1  ? output(project_q8)
                            : output(project_float)};
  // Each bound stage occurs at most once in a layer's schedule.
  std::array<Step, sizeof(kernels) / sizeof(Step)> steps;
  std::size_t count = 0;
  BuildGdnPlan(input, alpha, lora_depth_ == 0 && lora_pass_.active,
               project_output, kernels,
               [&](Step op, Lane lane = Lane::kMain, bool join = false) {
                 op.lane = lane;
                 op.join_before = join;
                 steps[count++] = op;
               });
  return RunLayerPlan(std::span(steps).first(count), error_msg);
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
