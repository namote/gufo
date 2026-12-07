// The forward pass: Run (graph capture and replay), Forward and its
// per-layer body, speculative commit and rollback, and output-head replay.

#include "src/core/text/batch_rows.hpp"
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
    if (!session.graphs_.captured.empty()) {
      if (!Check(hipStreamSynchronize(stream_), "graph reset", error_msg))
        return false;
      session.graphs_.captured.clear();
    }
    session.detector_generation_ = detector_generation_;
  }
  return runtime_.Run(
      session.graphs_, key, graph,
      synchronize && (key & (std::uint64_t{1} << 40)) == 0, synchronize, body,
      [&] { ResetFusedCounters(); },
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
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  const auto logit_rows = static_cast<std::uint32_t>(targets.size());
  if (n == 0 || n > options_.max_batch || logit_rows > n ||
      logit_rows > max_score_rows()) {
    AssignError(error_msg, "scoring pass is empty or exceeds its row limit");
    return false;
  }
  if (!EnsureScoreBuffers(error_msg))
    return false;
  std::copy(targets.begin(), targets.end(), score_targets_host_);
  if (!ForwardImpl(session, tokens, logit_rows, nullptr, ForwardMode::kPrefill,
                   error_msg, nullptr, {}, score_logits_))
    return false;
  if (logit_rows == 0)
    return true;
  if (!Check(hipMemcpyAsync(score_targets_, score_targets_host_,
                            logit_rows * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             "scoring target upload", error_msg) ||
      !ScoreHeadRows(0, logit_rows, error_msg) ||
      !Check(hipMemcpyAsync(score_results_host_, score_results_,
                            logit_rows * sizeof(ScoredLogprob),
                            hipMemcpyDeviceToHost, stream_),
             "scoring results download", error_msg) ||
      (last_logits != nullptr &&
       !Check(hipMemcpyAsync(
                  logits_host_,
                  score_logits_ + std::size_t{logit_rows - 1} * c.vocab_size,
                  std::size_t{c.vocab_size} * sizeof(float),
                  hipMemcpyDeviceToHost, stream_),
              "scoring frontier download", error_msg)) ||
      !Check(hipStreamSynchronize(stream_), "scoring", error_msg))
    return false;
  if (last_logits != nullptr)
    std::copy_n(logits_host_, c.vocab_size, last_logits);
  *results = std::span<const ScoredLogprob>(score_results_host_, logit_rows);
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

struct Executor::TrunkCall {
  Executor& e;
  Session& session;
  unsigned n, n_logits, start_pos, pool_grid, end_layer;
  bool sparse, speculative, embeddings_ready, detect;
  unsigned detect_rows;
  const GdnChainWords* chain_words;
  PrefillCheckpoint* checkpoint;
  std::span<const std::int32_t> next;
  std::string* error_msg;
  bool download_logits;
  float* score_logits;
  const Config& c = e.config();
  const std::vector<DeviceLayer>& layers = e.model_->layers();
  HcNorm xn_input{};
  HcMixed mixed{};
  LoraPassScope lora{e, session};

  bool Input() {
    if (!Check(hipMemcpyAsync(session.control_, e.control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              e.stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(e.s_.tokens, e.tokens_host_,
                              n * sizeof(std::int32_t), hipMemcpyHostToDevice,
                              e.stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(e.model_->token_embd().data,
                SmallType(e.model_->token_embd().type), e.s_.tokens, e.s_.res,
                n, c.hidden_size, c.hc_count, e.stream_);
    session.vision_input_.Inject(e.s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, e.stream_);
    return true;
  }

  bool Output() {
    if (checkpoint) {
      if (checkpoint->hidden_rows != 0 &&
          !Check(
              hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                             e.s_.res + std::size_t{checkpoint->tokens -
                                                    checkpoint->hidden_rows} *
                                            c.HcDim(),
                             std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                 sizeof(float),
                             hipMemcpyDeviceToDevice, e.stream_),
              "checkpoint hidden rows", error_msg))
        return false;
      PrefillPhase head_phase(false);
      if (!e.HcMix(e.model_->hc_head(),
                   e.s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(),
                   e.s_.mixed, nullptr, 1, error_msg, false, false, {}, nullptr,
                   {}, &mixed) ||
          !e.Dense({e.stream_, e.exl3_, nullptr, mixed}, e.model_->output(),
                   e.s_.mixed, e.s_.logits, 1, error_msg) ||
          !e.HeadLora(session, e.s_.mixed, e.s_.logits, 1, error_msg) ||
          !Check(hipMemcpyAsync(checkpoint->logits.data(), e.s_.logits,
                                std::size_t{c.vocab_size} * sizeof(float),
                                hipMemcpyDeviceToHost, e.stream_),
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
                   e.s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                   static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                   hipMemcpyDeviceToDevice, e.stream_),
               "hidden keep", error_msg)) {
      return false;
    }
    if (n_logits > 0) {
      PrefillPhase head_phase(false);
      // Only the requested tail needs the head's normalization.
      const std::size_t skip = static_cast<std::size_t>(n - n_logits);
      const DeviceMixer& head = e.model_->hc_head();
      float* output = score_logits ? score_logits : e.s_.logits;
      if (!e.HcMix(head, e.s_.res + skip * c.HcDim(), e.s_.mixed, nullptr,
                   n_logits, error_msg, false, false, {}, nullptr, {},
                   &mixed) ||
          !e.Dense({e.stream_, e.exl3_, nullptr, mixed}, e.model_->output(),
                   e.s_.mixed, output, n_logits, error_msg) ||
          !e.HeadLora(session, e.s_.mixed, output, n_logits, error_msg)) {
        return false;
      }
      if (download_logits &&
          !Check(hipMemcpyAsync(e.logits_host_, e.s_.logits,
                                static_cast<std::size_t>(n_logits) *
                                    c.vocab_size * sizeof(float),
                                hipMemcpyDeviceToHost, e.stream_),
                 "logits download", error_msg)) {
        return false;
      }
    }
    // On the same stream as the logits: the pass's own synchronization
    // covers it.
    return !detect || e.DownloadDetectorScores(detect_rows, error_msg);
  }

  template<bool recurrent>
  bool Mix(const core::plan::BoundLaunch& op) {
    const auto il = op.reads.front().index;
    constexpr families::decoder::Mixer mixer{recurrent};
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il) &&
        !e.Ple(l, session, n, e.s_.res, speculative, error_msg,
               embeddings_ready, checkpoint, next)) {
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
    const bool mixed_ok = e.HcMix(
        l.hc_attn, e.s_.res, e.s_.mixed, e.s_.inject, n, error_msg, half_only,
        false, mixer_rotate.span(), &mixed_rotated, xn_input, &mixed);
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
  bool Feed(const core::plan::BoundLaunch& op) {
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
        next_norm != nullptr && il + 1 < end_layer &&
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
        return e.Combine(xn_input, error_msg, e.s_.res, mixed.inject_parts,
                         &l.hc_ffn, rows, ffn.defer_residual,
                         e.AbliterationAt(session, il, false), true) &&
               e.HcMix(l.hc_ffn, e.s_.res, e.s_.mixed, e.s_.inject, rows,
                       error_msg, false, ffn.half_mix, rotate, &shared_rotated,
                       xn_input, &mixed);
      };
      const auto experts = [&] {
        return e.Moe(l, e.s_.mixed, e.s_.block_out, rows, error_msg, false,
                     ffn.defer_epilogue, shared_rotated, &moe_output, mixed);
      };
      return families::decoder::Normalized(norm, experts, [&] {
        // The next layer's attention mixer follows the MoE epilogue (upstream
        // #1433).
        if (il + 1 < end_layer)
          e.PrefetchWeights(rows, &e.DecodeMixerDown(layers[il + 1].hc_attn),
                            kPrefetchMixerBytes);
        if (!e.Combine(xn_input, error_msg, e.s_.res, mixed.inject_parts,
                       next_norm, rows, false,
                       e.AbliterationAt(session, il, true),
                       next_mixer != nullptr, moe_output, xn_input))
          return false;
        if (residual_settings != nullptr) {
          e.ProjectResidual(e.s_.res, session, il, rows);
        }
        return true;
      });
    };
    if (skipped != 0) {
      struct RestoreScratch {
        Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->s_ = scratch; }
      } restore{&e, e.s_};
      auto tail = e.RowScratch(e.s_, skipped);
      tail.inject =
          e.s_.inject + std::size_t{skipped} * c.hc_count * mixed.inject_parts;
      e.s_ = tail;
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n))
      return false;
    if (session.activation_observer_) {
      const std::uint32_t observed = session.observe_all_rows_ ? n : 1;
      std::vector<float> row(std::size_t{observed} * c.HcDim());
      if (!Check(
              hipMemcpyAsync(
                  row.data(), e.s_.res + std::size_t{n - observed} * c.HcDim(),
                  row.size() * sizeof(float), hipMemcpyDeviceToHost, e.stream_),
              "activation collection", error_msg) ||
          !Check(hipStreamSynchronize(e.stream_), "activation collection",
                 error_msg))
        return false;
      session.activation_observer_(il, row);
    }
    if (tap) {
      // A drafter attends one window: keep the pass's last rows.

      const auto rows = std::min(n, e.options_.dflash_rows);
      e.CaptureDFlashTaps(il, e.s_.res, n - rows, rows);
    }
    if (detect)
      e.ScoreDetectors(il, e.s_.res + std::size_t{n - detect_rows} * c.HcDim(),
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

void Executor::BindTrunk() {
  using core::plan::FamilyKernel;
  auto graph = families::decoder::TrunkPlan(config().Decoder());
  const core::plan::BlockTable packed{
      {"attention", FamilyKernel<&PackedTrunk::Mix<false>>},
      {"recurrent", FamilyKernel<&PackedTrunk::Mix<true>>},
      {"feed forward", FamilyKernel<&PackedTrunk::Feed>}};
  hip::DecoderExecutor::Programs programs;
  programs.packed_decode = {graph, packed};
  programs.packed_prefill = {
      families::decoder::TrunkPlan<families::decoder::FeedOutput::Deferred>(
          config().Decoder()),
      packed};
  const core::plan::Buffer tokens{"tokens", 0, core::plan::Format::kI32},
      control{"control", 0, core::plan::Format::kBytes}, residual{"residual"},
      logits{"head output"};
  // The input launch produces the residual which a bare trunk receives.
  std::erase(graph.graph.inputs, residual);
  graph.graph.inputs.insert(graph.graph.inputs.end(), {tokens, control});
  graph.graph.outputs.push_back(logits);
  graph.graph.launches.insert(graph.graph.launches.begin(),
                              {"embed input",
                               core::plan::Shape::PassRows(),
                               {tokens, control},
                               {residual}});
  for (auto& offset : graph.boundaries)
    if (offset != 0)
      ++offset;
  graph.graph.Add("output head", {residual}, {logits});
  auto bindings = TrunkBindings(FamilyKernel<&TrunkCall::Mix<false>>,
                                FamilyKernel<&TrunkCall::Mix<true>>,
                                FamilyKernel<&TrunkCall::Feed>);
  bindings.emplace("embed input", FamilyKernel<&TrunkCall::Input>);
  bindings.emplace("output head", FamilyKernel<&TrunkCall::Output>);
  BindSnapshotSlots(bindings);
  bindings.at("recurrent").state.commit = [](void* frame) {
    return static_cast<PrefixCommit*>(frame)->Recurrent();
  };
  bindings.at("embed input").state.commit = [](void* frame) {
    return static_cast<PrefixCommit*>(frame)->Ple();
  };
  programs.sequence = {std::move(graph), bindings};
  runtime_.Bind(std::move(programs));
}

// Invocation-local bindings. The shared executor owns the sequencing and
// captured segments; only the model knows how to stage its control words.
struct Executor::TargetPass {
  Executor& e;
  Session& session;
  std::span<const std::int32_t> tokens;
  unsigned n_logits;
  float* logits;
  ForwardMode mode;
  std::string* error_msg;
  PrefillCheckpoint* checkpoint;
  std::span<const std::int32_t> next;
  float* score_logits;

  const Config& c = e.config();
  const unsigned visits = c.num_layers, start_pos = session.position_;
  const unsigned n = static_cast<unsigned>(tokens.size());
  const bool scoring = score_logits != nullptr,
             speculative = mode == ForwardMode::kVerify;
  DiagnosticPhase diagnostic{e, DiagnosticStage::kTarget};
  PrefillPhase phase{mode == ForwardMode::kPrefill};
  bool restore_rows{}, drain{}, invalidate_chain{};
  bool chain{}, flush{}, sparse{}, graph{};
  unsigned first_slot{}, complete{}, pool_rows{}, split{};
  std::uint64_t key{};

  ~TargetPass() {
    if (invalidate_chain) {
      const std::lock_guard lock(session.chain_.mutex);
      session.chain_.broken = true;
    }
    if (drain)
      (void)hipStreamSynchronize(e.stream_);
    if (restore_rows)
      e.UseRows(e.narrow_s_, e.narrow_extras_, e.options_.max_batch);
  }
  bool Prepare() {
    e.selected_logits_ = nullptr;
    e.wide_rows_ = 0;
    if (checkpoint &&
        (mode != ForwardMode::kPrefill || checkpoint->source != &session ||
         checkpoint->tokens > n ||
         checkpoint->state->position_ !=
             session.position_ + checkpoint->tokens)) {
      AssignError(error_msg, "prefill checkpoint does not match this pass");
      return false;
    }
    // A prompt pass wider than max_batch runs on the wide scratch set, which
    // only AcquireWidePasses() maps (upstream #1265).
    const bool wide_pass = n > e.options_.max_batch;
    if (tokens.empty() || tokens.size() > e.pass_rows() ||
        (wide_pass && (mode != ForwardMode::kPrefill || scoring)) ||
        (speculative && n > e.options_.max_speculative)) {
      AssignError(error_msg, "token batch is empty or exceeds the batch limit");
      return false;
    }
    if (wide_pass) {
      restore_rows = true;
      e.UseRows(e.wide_s_, e.wide_extras_, e.wide_pass_rows_);
    }
    if (n_logits > n ||
        n_logits > (scoring ? e.max_score_rows() : e.options_.max_logit_rows)) {
      AssignError(error_msg, "requested logit rows exceed the batch or limit");
      return false;
    }
    if (session.owner_ != &e ||
        !core::BatchRows::FitsContext(session.position_, n,
                                      session.max_context_)) {
      AssignError(error_msg, "session context is full");
      return false;
    }
    for (auto t : tokens) {
      if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
        AssignError(error_msg, "token out of range");
        return false;
      }
    }
    if (!session.CheckCancellation(error_msg))
      return false;
    if ((session.kvarn_ || session.kv_pool_) && checkpoint) {
      AssignError(error_msg,
                  "KVarN or shared KV sessions take no in-pass checkpoints");
      return false;
    }
    if (session.mtp_enabled_ && prefill_phase &&
        session.mtp_.position != start_pos) {
      AssignError(error_msg,
                  "MTP must consume the preceding frontier before prefill");
      return false;
    }
    // A pending batch nobody rolled back is kept whole before anything
    // reuses its records or rollback rows.
    if (!e.CommitPendingSpeculation(session, error_msg))
      return false;
    if (speculative && !e.EnsureRollback(session, n - 1, error_msg))
      return false;
    // Failed eager/captured work can still be reading pinned inputs. Drain it
    // before another request reuses those buffers; successful forwards already
    // synchronize below and need no additional wait.
    drain = true;
    // A decode pass chains its recurrent state (GdnChainWords, FN-F item 6);
    // every other pass reads the states as they are, so the chain is stored
    // first (ordered on the stream before this pass).
    chain = e.gdn_chain_enabled_ && !prefill_phase && checkpoint == nullptr &&
            n <= kRecurrentTileRows && !scoring;
    if (!chain && !e.MaterializeGdn(session, error_msg, MaterializeOn::kStream))
      return false;
    if (chain) {
      const std::lock_guard lock(session.chain_.mutex);
      if (session.chain_.broken) {
        AssignError(
            error_msg,
            "a failed decode pass left the recurrent state inconsistent");
        return false;
      }
    }
    session.BeforeAppend(false, n);
    if (session.kvarn_ && !e.PlanKvarn(session, start_pos, n, error_msg))
      return false;
    const auto ngram = session.ngram_;
    if (c.ple_layer >= 0) {
      if (e.ngram_ == nullptr) {
        AssignError(error_msg, "n-gram table is not open");
        return false;
      }
      if (!e.PleFetch(session, tokens, speculative, error_msg)) {
        // e.PleFetch hashed the window forward before its read failed. The
        // session is untouched (its epoch has not moved) and may be retried.
        session.ngram_ = ngram;
        return false;
      }
    }
    try {
      session.PreserveSnapshots(session.position_, session.mtp_.position);
    } catch (...) {
      // The forward never ran; leave the n-gram window where it was.
      (void)e.WaitPle(nullptr);
      session.ngram_ = ngram;
      throw;
    }
    session.BeginTarget(speculative ? n : 0);
    session.StageInput(tokens, e.tokens_host_, *e.control_host_);
    // The chain words this pass uploads with its control (only this pass reads
    // them). The pass stores the replayed state first (a flush) when its rows
    // would take the chain past kGdnChainRows; its rows go to the slots after
    // the chain.
    if (chain) {
      const std::lock_guard lock(session.chain_.mutex);
      flush = session.chain_.rows + n > kGdnChainRows;
      first_slot =
          (session.chain_.start + session.chain_.rows) % kGdnChainSlots;
      e.control_host_->gdn_chain = {session.chain_.start, session.chain_.rows,
                                    flush ? 1U : 0U, session.chain_.round};
    }
    invalidate_chain = chain;
    // Sparse selection only changes the result once a query can see more
    // than the token budget; every layer of this model shares one ratio.
    const auto pooled = PooledBlocksAt(c, start_pos + n, session.blocks_);
    sparse = pooled.sparse;
    complete = pooled.complete;
    const std::uint32_t pool_grid = pooled.pool;
    // Decode-sized batches replay as graphs; a pooling backlog (the first
    // batch past the budget) needs the wider eager grid.
    const std::uint32_t graph_pool_grid =
        n / std::max(c.compress_ratio, 1u) + 1;
    graph = !e.diagnostics_active_ && !prefill_phase && n <= kVecBatch &&
            pool_grid <= graph_pool_grid &&
            session.position_ >= session.VisionLayout().PrefixLength();
    pool_rows = graph ? graph_pool_grid : pool_grid;
    key = static_cast<std::uint64_t>(n) |
          (static_cast<std::uint64_t>(n_logits) << 16) |
          (static_cast<std::uint64_t>(speculative) << 32) |
          (static_cast<std::uint64_t>(sparse) << 33) |
          (std::uint64_t{logits != nullptr} << 34) |
          (std::uint64_t{scoring} << 36) |
          (std::uint64_t{(!scoring && e.Detects(session))} << 38) |
          (std::uint64_t{chain} << 39);
    // PLE first consumes the disk rows at its injection layer. Queue the
    // preceding layers before waiting, including on captured graph replay.
    // Both pieces use the same stream and arithmetic as the unsplit graph.
    split =
        graph && c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
    return true;
  }

  TrunkCall Bind(unsigned end, bool prefix) const {
    return {e,
            session,
            n,
            prefix ? 0U : n_logits,
            start_pos,
            pool_rows,
            end,
            sparse,
            speculative,
            graph && !prefix,
            !scoring && e.Detects(session),
            prefill_phase ? 1U : n,
            chain ? &session.control_->gdn_chain : nullptr,
            prefix ? nullptr : checkpoint,
            prefix ? std::span<const std::int32_t>{} : next,
            error_msg,
            !prefix && logits,
            score_logits};
  }

  bool Record(bool prefix, const std::function<bool()>& body) const {
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    return e.Run(session, prefix ? key | kPrefixKey : key, graph, body,
                 error_msg, !prefix);
  }
  bool AwaitInputs() const {
    if (graph && e.ple_pending_ && !e.WaitPle(error_msg))
      return false;
    e.dflash_tap_rows_ = 0;
    return true;
  }
  bool Complete() {
    if (session.dflash_taps_ && e.dflash_taps_ != nullptr) {
      // The trunk captured the pass's last rows (also on graph replay).
      e.dflash_tap_rows_ = std::min(n, e.options_.dflash_rows);
      e.dflash_tap_first_ = n - e.dflash_tap_rows_;
    }
    if (chain) {
      // The rows now follow the chain (after the flushed state's, if any);
      // their slots' FP16 roundings are this pass's: one after its last row.
      const std::lock_guard lock(session.chain_.mutex);
      if (flush) {
        session.chain_.start = first_slot;
        session.chain_.rows = 0;
      }
      session.chain_.rows += n;
      session.chain_.round =
          (session.chain_.round & ~ChainSlots(first_slot, n)) |
          1U << ((first_slot + n - 1) % kGdnChainSlots);
      session.chain_.speculative = speculative;
      invalidate_chain = false;
    }
    if (n_logits > 0 && logits != nullptr) {
      std::copy_n(e.logits_host_,
                  static_cast<std::size_t>(n_logits) * c.vocab_size, logits);
    }
    // The pass downloaded its detector scores with its logits: a prefill pass
    // scores its last row, any other pass every row.
    if (!scoring && e.Detects(session)) {
      const bool prefill = mode == ForwardMode::kPrefill;
      e.KeepDetectorScores(session, 0, prefill ? 1 : n,
                           prefill ? start_pos + n - 1 : start_pos, prefill);
    }

    session.position_ += n;
    if (e.diagnostics_active_ && speculative)
      e.cycle_diagnostics_.verify_rows += n;
    if (sparse) {
      session.blocks_ = complete;
    }
    if (session.kvarn_ && !e.FinishKvarn(session, error_msg))
      return false;
    if (session.mtp_enabled_ && prefill_phase && n > 1) {
      // Every successor except the last one is already known. Consume it while
      // the trunk residual is still in shared scratch. MtpBody reads that
      // residual into xn before reusing res for the predictor output.
      PrefillPhase draft_phase(false);
      if (!e.MtpForward(session, tokens.subspan(1), 0, {.kv_only = true},
                        error_msg, e.s_.res))
        return false;
    }
    drain = false;
    return true;
  }
};

bool Executor::ForwardImpl(Session& session,
                           std::span<const std::int32_t> tokens,
                           std::uint32_t n_logits, float* logits,
                           ForwardMode mode, std::string* error_msg,
                           PrefillCheckpoint* checkpoint,
                           std::span<const std::int32_t> next,
                           float* score_logits) {
  TargetPass pass{*this, session,   tokens,     n_logits, logits,
                  mode,  error_msg, checkpoint, next,     score_logits};
  return runtime_.RunSequence(pass);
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
