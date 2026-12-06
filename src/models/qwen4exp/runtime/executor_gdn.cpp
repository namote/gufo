// Gated DeltaNet (linear attention) layers and their state commit.

#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::LinearAttention(const DeviceLayer& l, Session::LinearState& s,
                               const float* x, float* out,
                               std::uint32_t n_tokens, bool speculative,
                               std::string* error_msg, bool projections_ready,
                               bool project_output,
                               GdnCheckpoint checkpoint) const {
  const Config& c = config();
  const std::uint32_t channels = c.SsmConvChannels();
  const float* qkv = s_.qkv;
  const float* z = s_.z;
  std::uint32_t qkv_stride = channels;
  std::uint32_t z_stride = c.SsmValueDim();
  bool convolved = false;
  hipEvent_t z_ready = nullptr;
  // Until GatedDeltaNet queues its wait for the Z rows, every exit orders
  // the main stream after them: the side stream still writes s_.qkvz.
  struct ZJoin {
    hipStream_t stream;
    hipEvent_t event = nullptr;
    ~ZJoin() {
      if (event != nullptr)
        (void)hipStreamWaitEvent(stream, event, 0);
    }
  } z_join{stream_};
  // EXL3 decode/verify: the alpha/beta projection reads only x, so a side
  // branch runs it beside the qkv+z GEMV; GatedDeltaNet joins it first.
  struct JoinGuard {
    const Executor* executor;
    ~JoinGuard() { (void)executor->JoinSide(nullptr); }
  } join_guard{this};
  const bool side_alpha_beta = !projections_ready && l.ssm_in.empty() &&
                               l.ssm_qkv.exl3 != nullptr &&
                               l.ssm_alpha_beta.exl3 == nullptr &&
                               n_tokens <= kVecBatch && SideBranchAvailable();
  if (side_alpha_beta) {
    if (!ForkSide(
            [&](hipStream_t stream) {
              ++side_branches_;
              return Dense({stream, exl3_side_}, l.ssm_alpha_beta, x,
                           s_.alpha_beta, n_tokens, error_msg);
            },
            error_msg))
      return false;
  }
  // A GGUF decode pass projects alpha/beta inside GatedDeltaNet's fused
  // launch (the SmallGemm rows Dense would launch here).
  const auto& ab = l.ssm_alpha_beta;
  const bool ab_in_gdn =
      !projections_ready && !side_alpha_beta && ab.exl3 == nullptr &&
      format_.fused_decode_kernels && !MatrixRows(n_tokens) &&
      LoraAllows(route::LoraFusedRoute::kAlphaBetaInGdn, l) &&
      ab.rows == 2 * c.ssm_num_v_heads &&
      (ab.type == GgmlType::kF32 || ab.type == GgmlType::kF16 ||
       ab.type == GgmlType::kBF16);
  {
    const LoraNest nest(*this);
    if (!l.ssm_in.empty()) {
      // Wide prefill convolves QKV in the projection's LDS tile. The raw
      // boundary rows remain available for the rolling history update.
      if (!projections_ready && !speculative && WidePrefill(n_tokens) &&
          n_tokens <= scratch_rows_ && DenseF16Route(l.ssm_in, n_tokens) &&
          LoraAllows(route::LoraFusedRoute::kSsmConvGemm, l) &&
          route::SsmFusedConvKernel(l.ssm_in.rows, l.ssm_in.cols, channels) !=
              route::SsmConv::kNone) {
        PrepareHalfInput(stream_, x, n_tokens, l.ssm_in.cols);
        // The Z rows feed only the output norm: the side stream computes them
        // beside the convolution boundary and the alpha/beta GEMM. The fused
        // prefill kernel reads z from its first token, so GatedDeltaNet waits
        // for them before that launch (the recurrence no longer overlaps
        // them). Historical, before the fused kernel, when the recurrence
        // also overlapped: pp512 1,287 -> 1,330 tok/s, pp2048 and pp4096
        // within 1 % (shared-expert overlap on ROCm 10.1).
        // DenseF16SsmGemm (10240 channels) or qwen4::DenseF16SsmGemm8192:
        // the same arguments.
        const auto ssm_gemm =
            route::SsmFusedConvKernel(l.ssm_in.rows, l.ssm_in.cols, channels) ==
                    route::SsmConv::kQwen4
                ? qwen4::DenseF16SsmGemm8192
                : DenseF16SsmGemm;
        convolved = ssm_gemm(
            l.ssm_in.data, static_cast<const __half*>(s_.x_half),
            l.ssm_conv1d.f32(), s.conv_state, s_.qkvz, s_.conv_scratch,
            n_tokens, l.ssm_in.rows, l.ssm_in.cols, channels, c.ssm_conv_kernel,
            stream_, checkpoint.tokens, side_stream_, side_start_);
        if (convolved) {
          if (!Check(hipEventRecord(side_done_, side_stream_),
                     "side stream join", error_msg)) {
            (void)hipStreamSynchronize(side_stream_);
            return false;
          }
          z_ready = side_done_;
          z_join.event = side_done_;
        }
      }
      if (!projections_ready && !convolved &&
          !DenseImpl({stream_, exl3_}, l.ssm_in, x, s_.qkvz, n_tokens,
                     error_msg)) {
        return false;
      }
      qkv = s_.qkvz;
      z = s_.qkvz + channels;
      qkv_stride = z_stride = l.ssm_in.rows;
    } else if (!projections_ready && l.ssm_qkv.exl3 != nullptr) {
      if (!Exl3Group({&l.ssm_qkv, &l.ssm_gate}, {s_.qkv, s_.z}, x, n_tokens,
                     error_msg))
        return false;
    } else if (!projections_ready) {
      Q8Input xq;
      if (!Quantize(stream_, x, n_tokens, c.hidden_size, &xq, error_msg) ||
          !DenseImpl({stream_, exl3_}, l.ssm_qkv, xq, s_.qkv, error_msg) ||
          !DenseImpl({stream_, exl3_}, l.ssm_gate, xq, s_.z, error_msg)) {
        return false;
      }
    }
    // The output projection and the FFN mixer's down projection follow the
    // recurrence (upstream #1433).
    if (project_output)
      PrefetchWeights(n_tokens, &DecodeMixerDown(l.hc_ffn), kPrefetchMixerBytes,
                      &l.ssm_out, kPrefetchOutputBytes);
    if (!projections_ready && !side_alpha_beta && !ab_in_gdn &&
        !DenseImpl({stream_, exl3_}, ab, x, s_.alpha_beta, n_tokens,
                   error_msg)) {
      return false;
    }
    if (nest.outer && !projections_ready && lora_pass_.active) {
      const bool packed = !l.ssm_in.empty();
      if (!LoraAfterGroup(
              stream_, {&l.ssm_in, &l.ssm_qkv, &l.ssm_gate, &ab},
              {packed && !convolved ? s_.qkvz : nullptr,
               packed ? nullptr : s_.qkv, packed ? nullptr : s_.z,
               (side_alpha_beta || ab_in_gdn) ? nullptr : s_.alpha_beta},
              x, n_tokens, error_msg))
        return false;
    }
  }
  if (side_alpha_beta && !JoinSide(error_msg))
    return false;
  // Keep the same activation precision across prefill chunk boundaries.
  // The F16 epilogue reuses the F32 output allocation. Switching this
  // projection to Q8 for a short tail changes every subsequent layer.
  // An adapted ssm_out reads GatedDeltaNet's F32 rows: no staged input.
  const bool out_staged = LoraAllows(route::LoraFusedRoute::kSsmOutStaged, l);
  const bool tiled = out_staged && MatrixRows(n_tokens) &&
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
  const std::uint32_t value_dim = c.SsmValueDim();
  const bool out_q8_1 = out_staged && project_output && !tiled &&
                        !MatrixRows(n_tokens) && c.ssm_head_dim == 128 &&
                        l.ssm_out.type == GgmlType::kQ8_0 &&
                        l.ssm_out.cols == value_dim && UnpaddedQ8(value_dim);
  // EXL3 decode: the epilogue also rotates its rows for ssm_out.
  const DeviceTensor* const out_consumer[] = {&l.ssm_out};
  auto out_slabs = out_staged && project_output && !tiled
                       ? Exl3Slabs(out_consumer, n_tokens)
                       : Exl3InputSlabs{};
  // EXL3 prefill: the epilogue rotates its rows into the dense prefill slab
  // the fused ssm_out projection reads (Exl3DensePrefill skips its own
  // rotation): the same FP16 rows, one pass over them fewer.
  const auto* out_linear = l.ssm_out.exl3;
  if (out_staged && exl3_producer_rotation_ && prefill_phase &&
      project_output && !tiled && out_linear != nullptr &&
      l.ssm_out.experts == 1 && l.ssm_out.output_begin == 0 &&
      l.ssm_out.rows == out_linear->n && l.ssm_out.cols == out_linear->k &&
      out_linear->k == value_dim &&
      gufo::hip::Exl3PrefillSupported(*out_linear)) {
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
  // A chained Forward (gdn_chain_ set) chains the state: its rows go to the
  // ring, not to the records; the history rows stay (Rollback copies them).
  // Every other caller (batch, wide segments, score packs) passes none; a
  // wide verification's inner segment asks for its end state as well.
  const GdnChain chain =
      gdn_chain_ != nullptr && s.ring != nullptr
          ? GdnChain{gdn_chain_, s.ring}
          : GdnChain{.store = speculative && gdn_store_records_,
                     .store_to = speculative && gdn_store_records_
                                     ? gdn_store_to_
                                     : nullptr};
  // The tiled route writes x_q8t: no cached entry may name it after this.
  if (tiled && !half_output)
    staging_.q8 = {};
  if (!GatedDeltaNet(
          qkv, qkv_stride, z, z_stride, s_.alpha_beta, l.ssm_conv1d.f32(),
          l.ssm_a.f32(), l.ssm_dt.f32(), l.ssm_norm.f32(), s.conv_state,
          s_.conv_scratch, s_.qn, s_.kn, s_.gdn_raw, s.state, s_.gdn_out,
          tiled && !half_output ? s_.x_q8t : nullptr,
          speculative && chain.ring == nullptr ? s.state_snapshots
                                               : RollbackRows{},
          speculative ? s.conv_snapshots : RollbackRows{}, n_tokens,
          c.ssm_num_k_heads, c.ssm_num_v_heads, c.ssm_head_dim,
          c.ssm_conv_kernel, MatrixRows(n_tokens) && !speculative, convolved,
          c.rms_eps, stream_, out_half, checkpoint, half_stride,
          out_q8_1 ? s_.gdn_q8_1 : nullptr, z_ready, format_.stable_conv,
          out_slabs.count != 0 ? &out_slabs : nullptr, options_.recurrent_state,
          // One counter block: the fused launch runs on the main
          // stream only.
          stream_ != side_stream_ ? gdn_fused_state_ : nullptr,
          ab_in_gdn ? GdnAlphaBeta{ab.data, SmallType(ab.type), x, ab.cols,
                                   s_.alpha_beta}
                    : GdnAlphaBeta{},
          nullptr, chain)) {
    AssignError(error_msg, "DeltaNet launch failed");
    return false;
  }
  if (out_slabs.row_major != 0) {
    staging_.exl3_prefill_rotated = {};
    if (out_slabs.count != 0)
      staging_.exl3_prefill_rotated = {s_.gdn_out, n_tokens, out_linear};
  } else {
    NoteExl3Rotated(out_slabs, s_.gdn_out, n_tokens, out_consumer);
  }
  z_join.event = nullptr;  // GatedDeltaNet waited for the Z rows
  if (!project_output) {
    return true;
  }
  if (half_output) {
    // Padded rows of Qwen4's [2048, 4096] take its four-row-tile kernel;
    // every other case DenseF16Gemm.
    const bool four_tiles =
        out_f16 == route::SsmOutF16::kRowGroup4 && half_stride != 0;
    if (!(four_tiles ? qwen4::SsmOutF16Gemm(
                           l.ssm_out.data, out_half, out, n_tokens,
                           l.ssm_out.rows, l.ssm_out.cols, stream_, half_stride)
                     : DenseF16Gemm(l.ssm_out.data, out_half, out, n_tokens,
                                    l.ssm_out.rows, l.ssm_out.cols, stream_,
                                    half_stride))) {
      AssignError(error_msg, "SSM output F16 GEMM failed");
      return false;
    }
    return true;
  }
  if (tiled) {
    staging_.q8 = {};
    if (!W8A8Gemm(l.ssm_out.data, s_.x_q8t, out, n_tokens, l.ssm_out.rows,
                  l.ssm_out.cols, stream_)) {
      AssignError(error_msg, "W8A8 GEMM failed");
      return false;
    }
    return true;
  }
  if (out_q8_1) {
    return Dense({stream_, exl3_}, l.ssm_out,
                 Q8Input{s_.gdn_out, s_.gdn_q8_1, n_tokens, value_dim}, out,
                 error_msg);
  }
  const bool projected =
      Dense({stream_, exl3_}, l.ssm_out, s_.gdn_out, out, n_tokens, error_msg);
  // Consumed by that call or no longer valid.
  staging_.exl3_prefill_rotated = {};
  return projected;
}

bool Executor::MaterializeGdn(const Session& session, std::string* error_msg,
                              MaterializeOn on) const {
  const std::lock_guard lock(session.gdn_chain_mutex_);
  if (session.chain_rows_ == 0)
    return true;
  if (session.chain_broken_) {
    AssignError(error_msg,
                "a failed decode pass left the recurrent state inconsistent");
    return false;
  }
  if (session.chain_spec_) {
    AssignError(error_msg,
                "recurrent state read before its verification rolled back");
    return false;
  }
  const Config& c = config();
  GdnChainLayers layers;
  for (const auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    if (layers.count == GdnChainLayers::kMax) {
      AssignError(error_msg, "too many recurrent layers to chain");
      return false;
    }
    layers.state[layers.count] = l.state;
    layers.ring[layers.count++] = l.ring;
  }
  const hipStream_t stream =
      on == MaterializeOn::kIdle ? chain_stream_ : stream_;
  if (!ApplyGdnChains(layers, session.state_format_, session.chain_start_,
                      session.chain_rows_, session.chain_round_,
                      c.ssm_num_k_heads, c.ssm_num_v_heads, stream) ||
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
  // One launch commits every layer (and copies the kept prefix's convolution
  // history) when it can (upstream #1433): about 60 launches fewer per
  // verification, the same arithmetic.
  {
    GdnRestoreLayers batch;
    const bool conv = conv_restored != nullptr && keep < n;
    const bool fits = GatherGdnLayers(
        session.linear_, batch, [&](int i, std::size_t, auto& l) {
          batch.state[i] = l.state;
          batch.rows[i] = l.state_snapshots;
          batch.conv[i] = l.conv_state;
          batch.conv_src[i] = conv ? l.conv_snapshots.rows[keep - 1] : nullptr;
        });
    const std::size_t conv_elems = c.ConvHistoryElements();
    if (fits && conv_elems <= std::numeric_limits<std::uint32_t>::max() &&
        RestoreGdnLayers(batch, options_.recurrent_state, keep, n,
                         c.ssm_num_k_heads, c.ssm_num_v_heads,
                         static_cast<std::uint32_t>(conv_elems), stream_)) {
      if (!Check(hipGetLastError(), "state commit", error_msg))
        return false;
      if (conv_restored != nullptr)
        *conv_restored = conv;
      return true;
    }
  }
  for (auto& l : session.linear_) {
    if (l.state == nullptr)
      continue;
    RestoreGdnState(l.state, options_.recurrent_state, l.state_snapshots, keep,
                    n, c.ssm_num_k_heads, c.ssm_num_v_heads, stream_);
    if (!Check(hipGetLastError(), "state commit", error_msg))
      return false;
  }
  return true;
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
  const std::size_t conv_bytes = c.ConvHistoryElements() * sizeof(float);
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
      // One launch per segment for every layer's commit (and, with the
      // kept segment, its history copy) when it fits.
      GdnRestoreLayers batch;
      const bool fits =
          conv_elems <= std::numeric_limits<std::uint32_t>::max() &&
          GatherGdnLayers(
              session.linear_, batch, [&](int i, std::size_t il, auto& l) {
                batch.state[i] = l.state;
                batch.src[i] = s == first ? from[il] : nullptr;
                batch.rows[i] = records(s, il);
                batch.conv[i] = l.conv_state;
                batch.conv_src[i] = s == segment ? conv_source(il) : nullptr;
              });
      if (fits &&
          RestoreGdnLayers(batch, options_.recurrent_state, rows, count(s),
                           c.ssm_num_k_heads, c.ssm_num_v_heads,
                           static_cast<std::uint32_t>(conv_elems), stream_)) {
        if (!Check(hipGetLastError(), "wide state commit", error_msg))
          return false;
        continue;
      }
      for (std::size_t il = 0; il < session.linear_.size(); ++il) {
        auto& l = session.linear_[il];
        if (l.state == nullptr)
          continue;
        RestoreGdnState(l.state, options_.recurrent_state, records(s, il), rows,
                        count(s), c.ssm_num_k_heads, c.ssm_num_v_heads, stream_,
                        s == first ? from[il] : nullptr);
        if (!Check(hipGetLastError(), "wide state commit", error_msg))
          return false;
        const float* conv = s == segment ? conv_source(il) : nullptr;
        if (conv != nullptr &&
            !Check(hipMemcpyAsync(l.conv_state, conv, conv_bytes,
                                  hipMemcpyDeviceToDevice, stream_),
                   "wide conv rollback", error_msg))
          return false;
      }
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
                            std::string* error_msg) const {
  // Positions, pooled blocks and the MTP frontier advance only when the pass
  // succeeds; KV rows past the position are unread. What the pass may have
  // advanced in place: the recurrent states (each layer's last segment),
  // the convolution and PLE histories, and the host n-gram history.
  // Nothing changes when the undo is refused.
  if (wide_hidden_written_) {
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
  if (wide_bases_taken_) {
    // Every linear layer, reached or not: an unreached one copies its own
    // value back. One launch when it fits.
    const std::size_t conv_elems = c.ConvHistoryElements();
    GdnRestoreLayers live;
    const bool fits = conv_elems <= std::numeric_limits<std::uint32_t>::max() &&
                      GatherGdnLayers(session.linear_, live,
                                      [&](int i, std::size_t il, auto& l) {
                                        live.state[i] = l.state;
                                        live.src[i] = wide_base_[il];
                                        live.conv[i] = l.conv_state;
                                        live.conv_src[i] = wide_conv_base_[il];
                                      });
    if (!fits ||
        !RestoreGdnLayers(live, options_.recurrent_state, 0, 1,
                          c.ssm_num_k_heads, c.ssm_num_v_heads,
                          static_cast<std::uint32_t>(conv_elems), stream_)) {
      for (std::size_t il = 0; il < session.linear_.size(); ++il) {
        auto& l = session.linear_[il];
        if (l.state != nullptr &&
            (!Check(hipMemcpyAsync(l.state, wide_base_[il], GdnStateBytes(),
                                   hipMemcpyDeviceToDevice, stream_),
                    "wide pass undo", error_msg) ||
             !Check(hipMemcpyAsync(l.conv_state, wide_conv_base_[il],
                                   conv_elems * sizeof(float),
                                   hipMemcpyDeviceToDevice, stream_),
                    "wide pass undo", error_msg)))
          return false;
      }
    }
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
  wide_bases_taken_ = false;
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
