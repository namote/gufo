// The forward pass: Run (graph capture and replay), Forward and its
// per-layer body, speculative commit and rollback, and output-head replay.

#include "src/families/decoder/trunk_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// Ring slots [first, first + count) (GdnChainWords::round bits).
std::uint32_t ChainSlots(std::uint32_t first, std::uint32_t count) {
  std::uint32_t mask = 0;
  for (std::uint32_t t = 0; t < count; ++t)
    mask |= 1U << ((first + t) % kGdnChainSlots);
  return mask;
}

}  // namespace

bool Executor::CopyTrunkHidden(const Session& session, std::span<float> hidden,
                               std::string* error_msg) const {
  if (!session.mtp_enabled_ || session.owner_ != this ||
      session.position_ == 0 || hidden.empty() ||
      hidden.size() % config().HcDim() != 0 ||
      hidden.size() / config().HcDim() >
          std::min(session.position_,
                   std::max(options_.max_speculative, max_copy_rows()))) {
    AssignError(error_msg, "invalid trunk hidden diagnostic input");
    return false;
  }
  return Check(hipMemcpyAsync(hidden.data(), session.mtp_.target_hidden,
                              hidden.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "trunk hidden download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "trunk hidden", error_msg);
}

bool Executor::Run(Session& session, std::uint64_t key, bool graph,
                   const std::function<bool()>& pass, std::string* error_msg,
                   bool synchronize) {
  // Every pass (and so every capture) ends with its weight prefetches
  // joined, however it exits.
  const auto body = [&] {
    struct Join {
      Executor* executor;
      ~Join() { executor->JoinWeightPrefetch(); }
    } join{this};
    return pass();
  };
  // Host counters must observe each executed operation. Captured/replayed
  // bodies would either duplicate or omit them, as with MtpTrace copies.
  graph = graph && !diagnostics_active_ && !session.activation_observer_;
  // A detecting graph captured the detector list; after a profile update
  // changed it (PublishAbliteration), record this session's graphs again.
  if (session.detector_generation_ != detector_generation_) {
    if (session.GraphCount()) {
      if (!Check(hipStreamSynchronize(stream_), "graph reset", error_msg))
        return false;
      session.graphs_.Discard([](auto) { return true; });
    }
    session.detector_generation_ = detector_generation_;
  }
  hip::SessionGraphs::Slot* slot = nullptr;
  if (graph) {
    // Target keys store row count, selected tail and independent graph
    // flags. Draft keys share the row count but have no selected tail.
    const unsigned n = key & 0xffffU, selected = (key >> 16) & 0xffffU;
    const unsigned variant =
        key & (std::uint64_t{1} << 40)
            ? 256U + ((key >> 40) & 0xfeU) + ((key >> 32) & 1U)
            : (key >> 32) & 0xffU;
    slot = &session.graphs_.Bind(variant, n * (n + 1) / 2 - 1 + selected, key);
  }
  return runtime_.Run(
      slot, synchronize && (key & (std::uint64_t{1} << 40)) == 0, synchronize,
      body, [&] { ResetFusedCounters(); },
      [&](hipError_t status, const char* what) {
        return Check(status, what, error_msg);
      });
}

bool Executor::EnsureScoreBuffers(std::string* error_msg) {
  const Config& c = config();
  const auto fail = [&] {
    // A failed allocation must not leave a sticky error for the next launch.
    (void)hipGetLastError();
    return false;
  };
  const std::size_t rows = options_.max_batch;
  if (score_logits_ == nullptr &&
      !Check(
          hip::AllocateDevice(&score_logits_, std::size_t{max_score_rows()} *
                                                  c.vocab_size * sizeof(float)),
          "scoring logits", error_msg))
    return fail();
  if (score_targets_ == nullptr &&
      !Check(hip::AllocateDevice(&score_targets_, rows * sizeof(std::int32_t)),
             "scoring targets", error_msg))
    return fail();
  if (score_results_ == nullptr &&
      !Check(hip::AllocateDevice(&score_results_, rows * sizeof(ScoredLogprob)),
             "scoring results", error_msg))
    return fail();
  if (score_targets_host_ == nullptr) {
    void* host = nullptr;
    if (!Check(host_allocations_.Allocate(&host, rows * sizeof(std::int32_t)),
               "pinned scoring targets", error_msg))
      return fail();
    score_targets_host_ = static_cast<std::int32_t*>(host);
  }
  if (score_results_host_ == nullptr) {
    void* host = nullptr;
    if (!Check(host_allocations_.Allocate(&host, rows * sizeof(ScoredLogprob)),
               "pinned scoring results", error_msg))
      return fail();
    score_results_host_ = static_cast<ScoredLogprob*>(host);
  }
  return true;
}

bool Executor::UploadScoreTargets(unsigned count, std::string* error) const {
  return Check(hipMemcpyAsync(score_targets_, score_targets_host_,
                              std::size_t{count} * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "scoring target upload", error);
}
bool Executor::DownloadScores(unsigned count, std::string* error) const {
  return Check(hipMemcpyAsync(score_results_host_, score_results_,
                              std::size_t{count} * sizeof(ScoredLogprob),
                              hipMemcpyDeviceToHost, stream_),
               "scoring results download", error);
}

bool Executor::ScoreHeadRows(std::uint32_t first, std::uint32_t rows,
                             std::string* error_msg) const {
  // The device reduces each row to its target's log-softmax: a row's full
  // logits (about 1 MB) never leave the device, and the reduction runs at
  // device bandwidth instead of on host threads after the pass.
  ScoreLogprobs(score_logits_, score_targets_ + first, score_results_ + first,
                rows, config().vocab_size, stream_);
  return Check(hipGetLastError(), "scoring log-softmax", error_msg);
}

bool Executor::ForwardScoreRows(Session& session,
                                std::span<const std::int32_t> tokens,
                                std::span<const std::int32_t> targets,
                                std::span<const ScoredLogprob>* results,
                                float* last_logits, std::string* error_msg) {
  *results = {};
  if (!Sequence({&session, tokens, targets}, last_logits, ForwardMode::kPrefill,
                error_msg, nullptr, {}, true))
    return false;
  *results = {score_results_host_, targets.size()};
  return true;
}

bool Executor::ForwardMixer(families::decoder::Mixer mixer, Session& session,
                            const MixerPass& pass, HcMixed mixed,
                            const std::uint16_t* rotated, std::string* error) {
  const auto il = pass.layer;
  const auto& layer = model_->layers()[il];
  const auto* checkpoint = pass.checkpoint;
  const auto recurrent = [&] {
    const auto capture =
        checkpoint ? GdnCheckpoint{checkpoint->state->linear_[il].state,
                                   checkpoint->state->linear_[il].conv_state,
                                   checkpoint->tokens}
                   : GdnCheckpoint{};
    const auto& state = session.linear_[il];
    const GdnChain chain = pass.chain && state.ring
                               ? GdnChain{pass.chain, state.ring}
                               : GdnChain{};
    return LinearAttention(layer, session.linear_[il], s_.mixed, s_.block_out,
                           pass.rows, pass.speculative, error, false, true,
                           capture, chain, rotated, mixed);
  };
  return mixer.Select(
      [&] {
        return Attention(
            layer, session.attention_[il], s_.mixed, s_.block_out, pass.rows,
            &session.control_->position, &session.control_->blocks, pass.start,
            pass.pool, session.max_context_, pass.sparse, error, pass.last,
            false, true, checkpoint ? checkpoint->tokens : 0, rotated, mixed);
      },
      recurrent);
}

bool Executor::TargetOperands::Embed(
    std::span<const LaneRequest> requests) const {
  for (std::size_t i = 0; i < requests.size(); ++i)
    if (!Check(hipMemcpyAsync(requests[i].session->control_, controls + i,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream),
               "control upload", error_msg))
      return false;
  if (!Check(hipMemcpyAsync(scratch.tokens, tokens,
                            std::size_t{frame.rows} * sizeof(*tokens),
                            hipMemcpyHostToDevice, stream),
             "token upload", error_msg))
    return false;
  const auto& embedding = weights.token_embd();
  EmbedTokens(embedding.data, SmallType(embedding.type), scratch.tokens,
              scratch.res, frame.rows, c.hidden_size, c.hc_count, stream);
  return true;
}

struct Executor::TrunkCall : TargetOperands {
  const LaneRequest& request;
  Session& session;
  unsigned pool_grid;
  bool sparse, speculative, detect;
  unsigned detect_rows;
  const GdnChainWords* chain_words;
  PrefillCheckpoint* checkpoint;
  bool download_logits;
  float* score_logits;
  const std::vector<DeviceLayer>& layers = weights.layers();
  HcNorm xn_input{};
  HcMixed mixed{};
  const unsigned n = frame.rows, n_logits = frame.outputs,
                 start_pos = frame.lanes.front().start;

  bool Input(Executor&) {
    if (!Embed(std::span(&request, 1)))
      return false;
    session.vision_input_.Inject(scratch.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream);
    return true;
  }

  bool Output(Executor& e) {
    if (checkpoint) {
      if (checkpoint->hidden_rows != 0 &&
          !Check(hipMemcpyAsync(
                     checkpoint->state->mtp_.target_hidden,
                     scratch.res + std::size_t{checkpoint->tokens -
                                               checkpoint->hidden_rows} *
                                       c.HcDim(),
                     std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                         sizeof(float),
                     hipMemcpyDeviceToDevice, stream),
                 "checkpoint hidden rows", error_msg))
        return false;
      PrefillPhase head_phase(false);
      if (!e.HcMix(
              weights.hc_head(),
              scratch.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(),
              scratch.mixed, nullptr, 1, error_msg, false, false, {}, nullptr,
              {}, &mixed) ||
          !e.Dense({stream, e.exl3_, nullptr, mixed}, weights.output(),
                   scratch.mixed, scratch.logits, 1, error_msg) ||
          !e.HeadLora(session, scratch.mixed, scratch.logits, 1, error_msg) ||
          !Check(hipMemcpyAsync(checkpoint->logits.data(), scratch.logits,
                                std::size_t{c.vocab_size} * sizeof(float),
                                hipMemcpyDeviceToHost, stream),
                 "checkpoint logits", error_msg))
        return false;
    }
    // Prefill catches up immediately from shared scratch. Only the short tail
    // needed across calls belongs to this session.
    const auto kept = std::min(
        checkpoint && checkpoint->tokens < n ? n - checkpoint->tokens : n,
        e.options_.max_speculative);
    if (session.mtp_enabled_ &&
        !Check(hipMemcpyAsync(
                   session.mtp_.target_hidden,
                   scratch.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                   static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                   hipMemcpyDeviceToDevice, stream),
               "hidden keep", error_msg)) {
      return false;
    }
    if (n_logits > 0) {
      PrefillPhase head_phase(false);
      // Only the requested tail needs the head's normalization.
      const std::size_t skip = frame.lanes.front().head_first();
      const DeviceMixer& head = weights.hc_head();
      float* output = score_logits ? score_logits : scratch.logits;
      if (!e.HcMix(head, scratch.res + skip * c.HcDim(), scratch.mixed, nullptr,
                   n_logits, error_msg, false, false, {}, nullptr, {},
                   &mixed) ||
          !e.Dense({stream, e.exl3_, nullptr, mixed}, weights.output(),
                   scratch.mixed, output, n_logits, error_msg) ||
          !e.HeadLora(session, scratch.mixed, output, n_logits, error_msg)) {
        return false;
      }
      if (score_logits && (!e.UploadScoreTargets(n_logits, error_msg) ||
                           !e.ScoreHeadRows(0, n_logits, error_msg) ||
                           !e.DownloadScores(n_logits, error_msg)))
        return false;
      const auto downloaded = score_logits ? 1U : n_logits;
      if (download_logits &&
          !Check(hipMemcpyAsync(
                     e.logits_host_,
                     output + std::size_t{n_logits - downloaded} * c.vocab_size,
                     static_cast<std::size_t>(downloaded) * c.vocab_size *
                         sizeof(float),
                     hipMemcpyDeviceToHost, stream),
                 "logits download", error_msg)) {
        return false;
      }
    }
    // On the same stream as the logits: the pass's own synchronization
    // covers it.
    return !detect || e.DownloadDetectorScores(detect_rows, error_msg);
  }

  template<bool recurrent>
  bool Mix(Executor& e, const core::plan::BoundLaunch& op) {
    const auto il = op.reads.front().index;
    constexpr families::decoder::Mixer mixer{recurrent};
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il) && !e.Ple(l, session, n, scratch.res, speculative,
                                   error_msg, checkpoint)) {
      return false;
    }
    const bool every_row = session.observe_all_rows_;
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input
    // directly.
    const bool half_only = n <= e.scratch_rows_ && e.HalfOnlyMixer(l, n);
    // The mixer's EXL3 decode projections of `mixed`.
    const auto mixer_rotate = mixer.Select(
        [&] { return MixerRotate{{&l.attn_q, &l.attn_k, &l.attn_v}, 3}; },
        [&] {
          return MixerRotate{{&l.ssm_qkv, &l.ssm_gate},
                             l.ssm_in.empty() ? 2U : 0U};
        });
    const std::uint16_t* mixed_rotated = nullptr;
    const bool mixed_ok =
        e.HcMix(l.hc_attn, scratch.res, scratch.mixed, scratch.inject, n,
                error_msg, half_only, false, mixer_rotate.span(),
                &mixed_rotated, xn_input, &mixed);
    if (!mixed_ok)
      return false;
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile. An
    // all-rows observer (answer collection) reads every row of every layer:
    // no shortcut computes only the last ones.
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                checkpoint == nullptr && !every_row;
    return e.ForwardMixer(mixer, session,
                          {il, n, start_pos, pool_grid, sparse, last_attention,
                           speculative, checkpoint, chain_words},
                          mixed, mixed_rotated, error_msg);
  }
  bool Feed(Executor& e, const core::plan::BoundLaunch& op) {
    const auto il = op.reads.front().index;
    const auto& l = layers[il];
    const bool every_row = session.observe_all_rows_;
    const bool tap = session.dflash_taps_ && e.DFlashTapSlot(il).has_value();
    // Nonzero residual strengths project the post-layer residual after the
    // FFN combine. That combine then forms no norm (nor inject partials) of
    // the next mixer, as before a PLE layer: the next mixer normalizes the
    // projected residual itself.
    const float* const residual_settings = e.ResidualAbliteration(session);
    const auto* next_norm = e.NextMixer(il, residual_settings != nullptr);
    // The next layer's attention mixer, when it follows this layer's last
    // combine in this pass with nothing reading the residual in between:
    // a decode combine (and MoE epilogue) then joins its fused launch.
    // A DFlash-2 tap reads the residual after this layer too.
    const DeviceMixer* const next_mixer =
        next_norm != nullptr && il + 1 < frame.visit_end &&
                !session.activation_observer_ && !detect && !tap
            ? &layers[il + 1].hc_attn
            : nullptr;
    // Cache updates precede the FFN. Without MTP, only requested head rows
    // and the checkpoint frontier consume the final layer's residual.
    // Keep aligned tiles and at least 96 rows to retain the wide arithmetic.
    const auto needed =
        std::max({96U, n_logits, checkpoint ? n - checkpoint->tokens + 1 : 0U});
    // An all-rows observer reads every row of the last layer too.
    const auto skipped = prefill_phase && !session.mtp_enabled_ && !every_row &&
                                 il + 1 == c.num_layers && n > needed
                             ? (n - needed) / 128 * 128
                             : 0U;
    const auto finish = [&](std::uint32_t rows) {
      const auto ffn = e.FfnRoutesFor(l, rows, next_mixer);
      const std::uint16_t* shared_rotated = nullptr;
      MoeOutput moe_output{};
      const auto norm = [&] {
        const DeviceTensor* const rotate[]{&l.shexp_gate, &l.shexp_up};
        return e.Combine(xn_input, error_msg, scratch.res, mixed.inject_parts,
                         &l.hc_ffn, rows, ffn.defer_residual,
                         e.AbliterationAt(session, il, false), true) &&
               e.HcMix(l.hc_ffn, scratch.res, scratch.mixed, scratch.inject,
                       rows, error_msg, false, ffn.half_mix, rotate,
                       &shared_rotated, xn_input, &mixed);
      };
      const auto experts = [&] {
        return e.Moe(l, scratch.mixed, scratch.block_out, rows, error_msg,
                     false, ffn.defer_epilogue, shared_rotated, &moe_output,
                     mixed);
      };
      return families::decoder::Normalized(norm, experts, [&] {
        // The next layer's attention mixer follows the MoE epilogue (upstream
        // #1433).
        if (il + 1 < frame.visit_end)
          e.PrefetchWeights(rows, &e.DecodeMixerDown(layers[il + 1].hc_attn),
                            kPrefetchMixerBytes);
        if (!e.Combine(xn_input, error_msg, scratch.res, mixed.inject_parts,
                       next_norm, rows, false,
                       e.AbliterationAt(session, il, true),
                       next_mixer != nullptr, moe_output, xn_input))
          return false;
        if (residual_settings != nullptr) {
          e.ProjectResidual(scratch.res, session, il, rows);
        }
        return true;
      });
    };
    if (skipped != 0) {
      struct RestoreScratch {
        Scratch& live;
        Scratch saved;
        ~RestoreScratch() { live = saved; }
      } restore{scratch, scratch};
      auto tail = e.RowScratch(scratch, skipped);
      tail.inject = scratch.inject +
                    std::size_t{skipped} * c.hc_count * mixed.inject_parts;
      scratch = tail;
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n))
      return false;
    if (session.activation_observer_) {
      const std::uint32_t observed = session.observe_all_rows_ ? n : 1;
      std::vector<float> row(std::size_t{observed} * c.HcDim());
      if (!Check(hipMemcpyAsync(
                     row.data(),
                     scratch.res + std::size_t{n - observed} * c.HcDim(),
                     row.size() * sizeof(float), hipMemcpyDeviceToHost, stream),
                 "activation collection", error_msg) ||
          !Check(hipStreamSynchronize(stream), "activation collection",
                 error_msg))
        return false;
      session.activation_observer_(il, row);
    }
    if (tap) {
      // A drafter attends one window: keep the pass's last rows.

      const auto rows = std::min(n, e.options_.dflash_rows);
      e.CaptureDFlashTaps(il, scratch.res, n - rows, rows);
    }
    if (detect)
      e.ScoreDetectors(il,
                       scratch.res + std::size_t{n - detect_rows} * c.HcDim(),
                       0, detect_rows);
    return true;
  }
};

struct Executor::PrefixCommit {
  Executor& e;
  Session& session;
  unsigned keep, rows;
  bool chained;
  std::string* error;

  float* logits{};

  bool InvalidPrefix() const {
    AssignError(error, "rollback outside the pending speculative batch");
    return false;
  }
  bool Prepare() {
    // A chained batch's rows are the chain's last n: drop the rejected ones
    // (no state write) before the hook below, whose captures may read the
    // states, and mark the kept prefix's end for the FP16 rounding.
    {
      const std::lock_guard lock(session.chain_.mutex);
      // A failed or cancelled wide pass left mixed per-layer states
      // (ForwardWide): nothing can be committed from them.
      if (session.chain_.broken) {
        AssignError(
            error,
            "a failed decode pass left the recurrent state inconsistent");
        return false;
      }
      chained = std::exchange(session.chain_.speculative, false);
      if (chained) {
        if (session.chain_.rows < rows) {
          session.chain_.broken = true;
          AssignError(error, "chained rollback outside its pass");
          return false;
        }
        const std::uint32_t first =
            (session.chain_.start + session.chain_.rows - rows) %
            kGdnChainSlots;
        session.chain_.rows -= rows - keep;
        session.chain_.round |= 1U << ((first + keep - 1) % kGdnChainSlots);
        // No record of this batch exists to commit later, whatever happens
        // below.
        session.spec_tokens_ = 0;
      }
    }
    return true;
  }
  void Protect(std::uint32_t end) const {
    if (session.continuation_hooks_)
      session.continuation_hooks_->BeforeWrite(
          false, end, session.position_,
          std::min(session.blocks_, end / e.config().compress_ratio),
          session.blocks_);
  }
  bool Finish() const {
    const auto& c = e.config();
    if (logits &&
        !Check(
            hipMemcpyAsync(
                e.logits_host_,
                e.VerificationLogits() + std::size_t{keep - 1} * c.vocab_size,
                c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, e.stream_),
            "frontier download", error))
      return false;
    if (keep == rows && !logits)
      return rows <= 1 || chained ||
             Check(hipStreamSynchronize(e.stream_), "rollback commit", error);
    if (!Check(hipStreamSynchronize(e.stream_), "rollback", error))
      return false;
    if (logits)
      std::copy_n(e.logits_host_, c.vocab_size, logits);
    if (keep < rows)
      session.blocks_ = std::min(
          session.blocks_, (session.spec_base_ + keep) / c.compress_ratio);
    return true;
  }
  void Invalidate() const {
    const std::lock_guard lock(session.chain_.mutex);
    session.chain_.broken = true;
  }

  bool Recurrent() const {
    if (!chained)
      return e.CommitGdnStates(session, keep, rows, error);
    if (keep == rows)
      return true;
    const auto histories = session.GatherGdnLayers(
        e.stream_, error, [&](auto& entry, std::size_t, const auto& l) {
          entry.conv = l.conv_state;
          entry.conv_src = l.conv_snapshots.rows[keep - 1];
        });
    if (!histories)
      return false;
    CopyGdnHistories(*histories, e.config().ConvHistoryElements(), e.stream_);
    return Check(hipGetLastError(), "history rollback", error);
  }

  bool Ple() const {
    if (keep < rows && session.ple_history_) {
      const auto& c = e.config();
      if (!session.segmented_speculation_ &&
          !Check(
              hipMemcpyAsync(
                  session.ple_history_, session.ple_snapshots_.rows[keep - 1],
                  std::size_t{c.PleConvHistory()} * c.HcDim() * sizeof(float),
                  hipMemcpyDeviceToDevice, e.stream_),
              "PLE rollback", error))
        return false;
      session.ngram_ = session.ngram_snapshots_[keep - 1];
    }
    return true;
  }
};

void Executor::BindTargetIO(core::plan::BlockList& graph, bool packed) const {
  graph.input_visit = config().ple_layer;
  const core::plan::Buffer tokens{"tokens", 0, core::plan::Format::kI32},
      control{"control", 0, core::plan::Format::kBytes}, residual{"residual"},
      output{packed ? "scores" : "head output"};
  // The input launch produces the residual which a bare trunk receives.
  std::erase(graph.graph.inputs, residual);
  graph.graph.inputs.insert(graph.graph.inputs.end(), {tokens, control});
  auto reads = std::vector{residual};
  if (packed)
    reads.push_back({"expert output"});
  for (auto read : reads)
    std::erase(graph.graph.outputs, read);
  graph.graph.outputs.push_back(output);
  graph.graph.launches.insert(graph.graph.launches.begin(),
                              {"embed input",
                               core::plan::Shape::PassRows(),
                               {tokens, control},
                               {residual}});
  for (auto& offset : graph.boundaries)
    if (offset != 0)
      ++offset;
  graph.graph.Add("output head", std::move(reads), {output});
}

void Executor::BindTrunk() {
  using core::plan::FamilyKernel;
  auto graph = families::decoder::TrunkPlan(config().Decoder());
  const core::plan::BlockTable packed{
      {"attention", FamilyKernel<&PackedTrunk::Mix<false>>},
      {"recurrent", FamilyKernel<&PackedTrunk::Mix<true>>},
      {"feed forward", FamilyKernel<&PackedTrunk::Feed>}};
  hip::DecoderExecutor::Programs programs;
  programs.packed_decode = {graph, packed};
  programs.packed_prefill = BindScoreProgram();
  BindTargetIO(graph, false);
  auto bindings = TrunkBindings(
      core::plan::ResidentKernel<Executor, &TrunkCall::Mix<false>>,
      core::plan::ResidentKernel<Executor, &TrunkCall::Mix<true>>,
      core::plan::ResidentKernel<Executor, &TrunkCall::Feed>);
  bindings.emplace("embed input",
                   core::plan::ResidentKernel<Executor, &TrunkCall::Input>);
  bindings.emplace("output head",
                   core::plan::ResidentKernel<Executor, &TrunkCall::Output>);
  BindSnapshotSlots(bindings);
  bindings.at("recurrent").state.commit = [](void* frame) {
    return static_cast<PrefixCommit*>(frame)->Recurrent();
  };
  bindings.at("embed input").state.commit = [](void* frame) {
    return static_cast<PrefixCommit*>(frame)->Ple();
  };
  programs.sequence = {std::move(graph), bindings, this};
  runtime_.Bind(std::move(programs));
}

Executor::TargetWorkspace::~TargetWorkspace() {
  if (dirty_chain) {
    const std::lock_guard lock(dirty_chain->chain_.mutex);
    dirty_chain->chain_.broken = true;
  }
  if (drain) {
    if (e.ple_pending_)
      (void)e.WaitPle(nullptr);
    e.FinishPrefetch();
    (void)hipStreamSynchronize(e.stream_);
  }
  if (restore)
    e.s_ = *restore;
  if (wide)
    e.UseRows(e.narrow_s_, e.narrow_extras_, e.options_.max_batch);
}

bool Executor::StageTargetInput(std::span<const LaneRequest> requests,
                                const core::plan::PassFrame& frame,
                                Session::Control* controls, bool provisional,
                                std::string* error) {
  for (const auto& request : requests)
    request.session->PreserveSnapshots(request.expected,
                                       request.session->mtp_.position);
  if (!frame.Arm(provisional)) {
    AssignError(error, "target submission is stale");
    return false;
  }
  for (std::size_t i = 0; i < requests.size(); ++i) {
    const auto& request = requests[i];
    const auto& row = frame.lanes[i];
    request.session->StageInput(request.tokens, tokens_host_ + row.first,
                                controls[i]);
    if (!request.targets.empty())
      std::ranges::copy(request.targets, score_targets_host_ + row.output);
  }
  return true;
}

bool Executor::BindLanes(std::span<const LaneRequest> requests,
                         core::plan::PassFrame& frame, unsigned capacity,
                         std::string* error) const {
  using Error = core::BatchRows::Error;
  const auto status = frame.Bind(
      requests, capacity,
      [](Session& session) -> core::plan::DecoderFrontier& { return session; });
  if (status != Error::None) {
    AssignError(error, status == Error::Duplicate
                           ? "submission names a session twice"
                       : status == Error::Capacity
                           ? "token batch exceeds the batch limit"
                           : "invalid session or rows in submission");
    return false;
  }
  const auto valid_token = [vocab = config().vocab_size](auto token) {
    return token >= 0 && static_cast<unsigned>(token) < vocab;
  };
  for (const auto& lane : requests) {
    if (lane.session->owner_ != this ||
        !core::BatchRows::FitsContext(lane.expected, lane.tokens.size(),
                                      lane.session->max_context_)) {
      AssignError(error, "invalid session or context is full");
      return false;
    }
    if (!std::ranges::all_of(lane.tokens, valid_token) ||
        !std::ranges::all_of(lane.targets, valid_token)) {
      AssignError(error, "token out of range");
      return false;
    }
    if (!lane.session->CheckCancellation(error))
      return false;
  }
  return true;
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       unsigned n_logits, float* logits, ForwardMode mode,
                       std::string* error, PrefillCheckpoint* checkpoint,
                       std::span<const std::int32_t> next) {
  return Sequence({&session, tokens, {}, session.position_, n_logits}, logits,
                  mode, error, checkpoint, next, false);
}

bool Executor::Sequence(const LaneRequest& request, float* logits,
                        ForwardMode mode, std::string* error,
                        PrefillCheckpoint* checkpoint,
                        std::span<const std::int32_t> next, bool scoring) {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kTarget);
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  core::plan::LaneRows row;
  core::plan::PassFrame frame{std::span(&row, 1)};
  if (!BindLanes(std::span(&request, 1), frame, pass_rows(), error))
    return false;
  auto& session = *request.session;
  const auto n = frame.rows;
  const auto& c = config();
  const bool speculative = mode == ForwardMode::kVerify;
  const bool wide = n > options_.max_batch;
  const bool detect = !scoring && Detects(session);
  const unsigned detect_rows = prefill_phase ? 1U : n;
  if ((wide && (!prefill_phase || scoring)) ||
      (speculative && n > options_.max_speculative) ||
      frame.outputs > (scoring ? max_score_rows() : options_.max_logit_rows)) {
    AssignError(error, "requested rows exceed the pass limit");
    return false;
  }
  if (detect)
    session.detect_scores_.reserve(std::size_t{detect_rows} * kDetectorColumns);
  if (scoring && !EnsureScoreBuffers(error))
    return false;
  if (checkpoint &&
      (!prefill_phase || checkpoint->source != &session ||
       checkpoint->tokens > n ||
       checkpoint->state->position_ != row.start + checkpoint->tokens ||
       session.kvarn_ || session.kv_pool_)) {
    AssignError(error, "prefill checkpoint does not match this pass");
    return false;
  }
  if (session.mtp_enabled_ && prefill_phase &&
      session.mtp_.position != row.start) {
    AssignError(error,
                "MTP must consume the preceding frontier before prefill");
    return false;
  }
  if (!CommitPendingSpeculation(session, error) ||
      (speculative && !EnsureRollback(session, n - 1, error)))
    return false;

  TargetWorkspace work{*this, nullptr, wide};
  if (wide)
    UseRows(wide_s_, wide_extras_, wide_pass_rows_);
  const bool chain = gdn_chain_enabled_ && !prefill_phase && !checkpoint &&
                     n <= kRecurrentTileRows && !scoring;
  if (!chain && !MaterializeGdn(session, error, MaterializeOn::kStream))
    return false;
  if (chain) {
    const std::lock_guard lock(session.chain_.mutex);
    if (session.chain_.broken) {
      AssignError(error,
                  "a failed decode pass left the recurrent state inconsistent");
      return false;
    }
  }
  session.BeforeAppend(false, n);
  if (session.kvarn_ && !PlanKvarn(session, row.start, n, error))
    return false;
  const auto previous = session.ngram_;
  if (c.ple_layer >= 0 &&
      (!ngram_ || !PleFetch(session, request.tokens, speculative, error))) {
    if (!ngram_)
      AssignError(error, "n-gram table is not open");
    session.ngram_ = previous;
    return false;
  }
  try {
    if (!StageTargetInput(std::span(&request, 1), frame, control_host_,
                          speculative, error)) {
      session.ngram_ = previous;
      return false;
    }
  } catch (...) {
    session.ngram_ = previous;
    throw;
  }
  unsigned first_slot = 0;
  bool flush = false;
  if (chain) {
    const std::lock_guard lock(session.chain_.mutex);
    const auto& state = session.chain_;
    flush = state.rows + n > kGdnChainRows;
    first_slot = (state.start + state.rows) % kGdnChainSlots;
    control_host_->gdn_chain = {state.start, state.rows, flush ? 1U : 0U,
                                state.round};
    work.dirty_chain = &session;
  }

  const auto pooled = PooledBlocksAt(c, row.start + n, session.blocks_);
  row.counter = {&session.blocks_, pooled.after};
  const auto grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = !diagnostics_active_ && !prefill_phase && n <= kVecBatch &&
                     pooled.pool <= grid &&
                     row.start >= session.VisionLayout().PrefixLength();
  const auto key = std::uint64_t{n} | (std::uint64_t{frame.outputs} << 16) |
                   (std::uint64_t{speculative} << 32) |
                   (std::uint64_t{pooled.sparse} << 33) |
                   (std::uint64_t{logits != nullptr} << 34) |
                   (std::uint64_t{scoring} << 36) |
                   (std::uint64_t{detect} << 38) | (std::uint64_t{chain} << 39);
  TrunkCall operands{
      {frame, *model_, s_, stream_, tokens_host_, control_host_, error},
      request,
      session,
      graph ? grid : pooled.pool,
      pooled.sparse,
      speculative,
      detect,
      detect_rows,
      chain ? &session.control_->gdn_chain : nullptr,
      checkpoint,
      logits != nullptr,
      scoring ? score_logits_ : nullptr};
  dflash_tap_rows_ = 0;
  auto receipt = runtime_.Submit<1>(
      runtime_.programs().sequence, frame, &operands, graph,
      [&] { return session.CheckCancellation(error); },
      [&] {
        if (!WaitPle(error))
          return false;
        if (prefill_phase && !next.empty())
          PrefetchPle(session, next);
        return true;
      },
      [&](bool prefix, auto&& body) {
        const auto playback = [&] {
          operands.xn_input = {};
          operands.mixed = {};
          const LoraPassScope lora(*this, session);
          return body();
        };
        return Run(session, key | (std::uint64_t{prefix} << 35), graph,
                   std::cref(playback), error, !prefix);
      });
  if (!receipt || (session.kvarn_ && !FinishKvarn(session, error)))
    return false;
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Catch up on this pass's hidden rows before publishing either frontier.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, request.tokens.subspan(1), 0, {.kv_only = true},
                    error, s_.res, &row))
      return false;
  }
  if (!std::move(*receipt).Resolve()) {
    AssignError(error, "target submission is stale");
    return false;
  }
  if (chain) {
    const std::lock_guard lock(session.chain_.mutex);
    auto& state = session.chain_;
    if (flush) {
      state.start = first_slot;
      state.rows = 0;
    }
    state.rows += n;
    state.round = (state.round & ~ChainSlots(first_slot, n)) |
                  1U << ((first_slot + n - 1) % kGdnChainSlots);
    state.speculative = speculative;
    work.dirty_chain = nullptr;
  }
  if (session.dflash_taps_ && dflash_taps_) {
    dflash_tap_rows_ = std::min(n, options_.dflash_rows);
    dflash_tap_first_ = n - dflash_tap_rows_;
  }
  if (logits && frame.outputs)
    std::copy_n(logits_host_,
                std::size_t{scoring ? 1U : frame.outputs} * c.vocab_size,
                logits);
  if (detect)
    KeepDetectorScores(session, 0, operands.detect_rows,
                       prefill_phase ? row.start + n - 1 : row.start,
                       prefill_phase);
  if (diagnostics_active_ && speculative)
    cycle_diagnostics_.verify_rows += n;

  work.drain = false;
  return true;
}

bool Executor::CommitPendingSpeculation(Session& session,
                                        std::string* error_msg) {
  // A pending batch nobody rolled back keeps every token, as the in-place
  // recurrence did before deferral.
  const auto n = std::exchange(session.spec_tokens_, 0U);
  {
    // A chained batch's rows are already in the chain.
    const std::lock_guard lock(session.chain_.mutex);
    if (std::exchange(session.chain_.speculative, false))
      return true;
    // A failed chained verification left no records to commit.
    if (session.chain_.broken) {
      AssignError(error_msg,
                  "a failed decode pass left the recurrent state inconsistent");
      return false;
    }
  }
  if (!n)
    return true;
  PrefixCommit commit{*this, session, n, n, false, error_msg};
  if (runtime_.programs().sequence.CommitState(&commit))
    return true;
  const std::lock_guard lock(session.chain_.mutex);
  session.chain_.broken = true;
  return false;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) {
  if (session.owner_ != this) {
    AssignError(error_msg, "session belongs to another executor");
    return false;
  }
  PrefixCommit slots{*this, session,   keep,  session.spec_tokens_,
                     false, error_msg, logits};
  return session.CommitPrefix(runtime_.programs().sequence, keep, slots);
}

bool Executor::ReplayOutputHead(std::uint32_t batch_rows,
                                std::span<float> logits,
                                std::string* error_msg) {
  const auto& c = config();
  const auto rows = logits.size() / c.vocab_size;
  if (batch_rows == 0 || batch_rows > options_.max_batch || rows == 0 ||
      rows > batch_rows || rows > options_.max_logit_rows ||
      logits.size() % c.vocab_size != 0) {
    AssignError(error_msg, "invalid output head replay rows");
    return false;
  }
  PrefillPhase head_phase(false);
  return HcMix(model_->hc_head(), s_.res + (batch_rows - rows) * c.HcDim(),
               s_.mixed, nullptr, static_cast<std::uint32_t>(rows),
               error_msg) &&
         Dense({stream_, exl3_}, model_->output(), s_.mixed, s_.logits,
               static_cast<std::uint32_t>(rows), error_msg) &&
         Check(hipMemcpyAsync(logits.data(), s_.logits, logits.size_bytes(),
                              hipMemcpyDeviceToHost, stream_),
               "output head replay download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "output head replay", error_msg);
}

bool Executor::ReadVerificationRows(std::uint32_t row, std::span<float> logits,
                                    std::string* error_msg) const {
  const auto vocab = config().vocab_size;
  const auto rows = std::max(options_.max_speculative, wide_rows_);
  if (row >= rows || logits.empty() || logits.size() % vocab != 0 ||
      logits.size() / vocab > rows - row) {
    AssignError(error_msg, "invalid verification row");
    return false;
  }
  return Check(hipMemcpyAsync(logits.data(), VerificationLogits() + row * vocab,
                              logits.size_bytes(), hipMemcpyDeviceToHost,
                              stream_),
               "constrained verification row download", error_msg) &&
         Check(hipStreamSynchronize(stream_), "constrained verification",
               error_msg);
}

}  // namespace gufo::models::qwen4exp::rocm
