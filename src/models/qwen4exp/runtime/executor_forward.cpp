// The forward pass: Run (graph capture and replay), Forward and its
// per-layer body, speculative commit and rollback, and output-head replay.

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
                   bool synchronize) const {
  // Every pass (and so every capture) ends with its weight prefetches
  // joined, however it exits.
  const auto body = [&] {
    // Nor does a pass inherit or leave a fused-mixer combine or deferred
    // MoE epilogue (a cancelled pass can return between Combine and HcMix):
    // dropped, never run, also when the pass throws.
    struct Join {
      const Executor* executor;
      bool outer;
      ~Join() {
        executor->JoinWeightPrefetch();
        executor->weight_prefetch_scope_ = outer;
        executor->DropPendingDispatch();
      }
    } join{this, std::exchange(weight_prefetch_scope_, true)};
    DropPendingDispatch();
    return pass();
  };
  // Host counters must observe each executed operation. Captured/replayed
  // bodies would either duplicate or omit them, as with MtpTrace copies.
  graph = graph && !diagnostics_active_ && !session.activation_observer_;
  // A detecting graph captured the detector list; after a profile update
  // changed it (PublishAbliteration), record this session's graphs again.
  if (session.detector_generation_ != detector_generation_) {
    if (!session.graphs_.empty()) {
      if (!Check(hipStreamSynchronize(stream_), "graph reset", error_msg))
        return false;
      for (const auto& [recorded, exec] : session.graphs_)
        (void)hipGraphExecDestroy(exec);
      session.graphs_.clear();
    }
    session.detector_generation_ = detector_generation_;
  }
  // A batch shape runs eagerly once before it is captured: the first pass
  // grows the GEMM tier's arena, which capture forbids.
  if (graph && session.warmed_.contains(key)) {
    hipGraphExec_t exec = nullptr;
    bool enqueued = false;
    if (const auto it = session.graphs_.find(key);
        it != session.graphs_.end()) {
      exec = it->second;
    } else {
      // A warmed target shape may need its first graph or a replacement
      // after rollback storage was released. Queue this pass first, then
      // record identical commands while the GPU executes it. Short prefix
      // and draft graphs keep their existing route. No second pass is launched.
      if (synchronize && (key & (std::uint64_t{1} << 40)) == 0) {
        auto dispatch = DispatchState();
        const auto before = SavedDispatch();
        if (!body()) {
          ResetFusedCounters();
          return false;
        }
        // Producer readiness and alternating scratch addresses must match
        // the executed pass when the graph records its kernel arguments.
        dispatch = before;
        enqueued = true;
      }
      hipGraph_t captured = nullptr;
      // Frozen peer sessions can copy snapshots on independent nonblocking
      // streams while the scheduler records this session's decode graph.
      if (!Check(
              hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
              "graph capture", error_msg)) {
        return false;
      }
      // An exception from the body must end the HIP capture too, or later
      // requests inherit a live capture on this stream.
      struct CaptureScope {
        hipStream_t origin;
        bool active{true};
        ~CaptureScope() {
          if (active) {
            hipGraph_t abandoned = nullptr;
            (void)hipStreamEndCapture(origin, &abandoned);
            if (abandoned != nullptr)
              (void)hipGraphDestroy(abandoned);
          }
        }
      } capture_scope{stream_};
      const bool ok = body();
      const auto capture_status =
          hipStreamEndCapture(capture_scope.origin, &captured);
      capture_scope.active = false;
      if (!Check(capture_status, "graph capture end", error_msg) || !ok) {
        if (captured != nullptr) {
          (void)hipGraphDestroy(captured);
        }
        ResetFusedCounters();
        return false;
      }
      const bool instantiated =
          Check(hipGraphInstantiate(&exec, captured, nullptr, nullptr, 0),
                "graph instantiate", error_msg);
      (void)hipGraphDestroy(captured);
      if (!instantiated) {
        return false;
      }
      session.graphs_.emplace(key, exec);
    }
    if (!enqueued &&
        !Check(hipGraphLaunch(exec, stream_), "graph launch", error_msg)) {
      return false;
    }
  } else {
    if (!body()) {
      ResetFusedCounters();
      return false;
    }
    session.warmed_.insert(key);
  }
  return !synchronize ||
         Check(hipStreamSynchronize(stream_), "forward", error_msg);
}

bool Executor::Forward(Session& session, std::span<const std::int32_t> tokens,
                       std::uint32_t n_logits, float* logits, ForwardMode mode,
                       std::string* error_msg, PrefillCheckpoint* checkpoint,
                       std::span<const std::int32_t> next) const {
  DiagnosticPhase diagnostic(*this, DiagnosticStage::kTarget);
  // Only this call's PLE layer may start the prefetch of `next`.
  struct NextHint {
    std::span<const std::int32_t>& hint;
    ~NextHint() { hint = {}; }
  } next_hint{prefetch_next_};
  if (mode == ForwardMode::kPrefill) {
    prefetch_next_ = next;
  }
  const bool speculative = mode == ForwardMode::kVerify;
  PrefillPhase phase(mode == ForwardMode::kPrefill);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  DropReadyQ8();
  const Config& c = config();
  const auto n = static_cast<std::uint32_t>(tokens.size());
  if (checkpoint && (mode != ForwardMode::kPrefill ||
                     checkpoint->source != &session || checkpoint->tokens > n ||
                     checkpoint->state->position_ !=
                         session.position_ + checkpoint->tokens)) {
    AssignError(error_msg, "prefill checkpoint does not match this pass");
    return false;
  }
  // A prompt pass wider than max_batch runs on the wide scratch set, which
  // only AcquireWidePasses() maps (upstream #1265).
  const bool wide_pass = n > options_.max_batch;
  if (n == 0 || n > pass_rows() ||
      (wide_pass && (mode != ForwardMode::kPrefill || score_pass_)) ||
      (speculative && n > options_.max_speculative)) {
    AssignError(error_msg, "token batch is empty or exceeds the batch limit");
    return false;
  }
  // Declared before every guard that drains the stream on failure, so the
  // narrow set returns only after this pass's work is done or drained;
  // ReleaseWidePasses() leaves the set mapped while the flag is set.
  struct WidePassScope {
    const Executor* executor;
    bool wide;
    ~WidePassScope() {
      if (wide) {
        executor->UseRows(executor->narrow_s_, executor->narrow_extras_,
                          executor->options_.max_batch);
        executor->wide_pass_running_ = false;
      }
    }
  } wide_scope{this, wide_pass};
  if (wide_pass) {
    wide_pass_running_ = true;
    UseRows(wide_s_, wide_extras_, wide_pass_rows_);
  }
  if (n_logits > n ||
      n_logits > (score_pass_ ? max_score_rows() : options_.max_logit_rows)) {
    AssignError(error_msg, "requested logit rows exceed the batch or limit");
    return false;
  }
  if (session.owner_ != this || session.position_ + n > session.max_context_) {
    AssignError(error_msg, "session context is full");
    return false;
  }
  for (auto t : tokens) {
    if (t < 0 || static_cast<std::uint32_t>(t) >= c.vocab_size) {
      AssignError(error_msg, "token out of range");
      return false;
    }
  }
  const std::uint32_t start_pos = session.position_;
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
  if (!CommitPendingSpeculation(session, error_msg))
    return false;
  if (speculative && !EnsureRollback(session, n - 1, error_msg))
    return false;
  // Failed eager/captured work can still be reading pinned inputs. Drain it
  // before another request reuses those buffers; successful forwards already
  // synchronize below and need no additional wait.
  struct PinnedInputGuard {
    hipStream_t stream;
    bool completed{false};
    ~PinnedInputGuard() {
      if (!completed)
        (void)hipStreamSynchronize(stream);
    }
  } pinned_inputs{stream_};
  // A decode pass chains its recurrent state (GdnChainWords, FN-F item 6);
  // every other pass reads the states as they are, so the chain is stored
  // first (ordered on the stream before this pass).
  const bool chain = gdn_chain_enabled_ && !prefill_phase &&
                     checkpoint == nullptr && n <= kVecBatch && !score_pass_;
  if (!chain && !MaterializeGdn(session, error_msg, MaterializeOn::kStream))
    return false;
  if (chain) {
    const std::lock_guard lock(session.gdn_chain_mutex_);
    if (session.chain_broken_) {
      AssignError(error_msg,
                  "a failed decode pass left the recurrent state inconsistent");
      return false;
    }
  }
  session.EnsureKvRows(start_pos + n);
  // Start the disk rows before protecting checkpoint rows, which can commit
  // device pages: layer 0 alone cannot hide the whole read.
  if (session.continuation_hooks_) {
    const auto end =
        session.position_ + static_cast<std::uint32_t>(tokens.size());
    session.continuation_hooks_->BeforeWrite(
        false, session.position_, end, session.blocks_,
        PooledBlocksAt(c, end, session.blocks_).after);
  }
  if (session.kvarn_ && !PlanKvarn(session, start_pos, n, error_msg))
    return false;
  const auto ngram = session.ngram_;
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    if (!PleFetch(session, tokens, speculative, error_msg)) {
      // PleFetch hashed the window forward before its read failed. The
      // session is untouched (its epoch has not moved) and may be retried.
      session.ngram_ = ngram;
      return false;
    }
  }
  try {
    session.PreserveSnapshots(session.position_, session.mtp_.position);
  } catch (...) {
    // The forward never ran; leave the n-gram window where it was.
    (void)WaitPle(nullptr);
    session.ngram_ = ngram;
    throw;
  }
  ++session.mutation_epoch_;
  session.spec_base_ = start_pos;
  session.spec_tokens_ = speculative ? n : 0;
  // Everything the launched work reads from the host sits in pinned
  // buffers the graph nodes point at: tokens, the control block (positions
  // the kernels read on the device) and the n-gram rows.
  std::copy(tokens.begin(), tokens.end(), tokens_host_);
  control_host_->position = start_pos;
  control_host_->blocks = session.blocks_;
  control_host_->mtp_position = session.mtp_.position;
  control_host_->mtp_blocks = session.mtp_.blocks;
  control_host_->hidden_row = -1;
  // The chain words this pass uploads with its control (only this pass reads
  // them). The pass stores the replayed state first (a flush) when its rows
  // would take the chain past kGdnChainRows; its rows go to the slots after
  // the chain.
  bool flush = false;
  std::uint32_t first_slot = 0;
  if (chain) {
    const std::lock_guard lock(session.gdn_chain_mutex_);
    flush = session.chain_rows_ + n > kGdnChainRows;
    first_slot = (session.chain_start_ + session.chain_rows_) % kGdnChainSlots;
    control_host_->gdn_chain = {session.chain_start_, session.chain_rows_,
                                flush ? 1U : 0U, session.chain_round_};
  } else {
    control_host_->gdn_chain = {};
  }
  const auto* chain_words = chain ? &session.control_->gdn_chain : nullptr;
  // A chained pass that fails or throws may have flushed or appended in
  // some layers only: the session refuses chained passes and readers until
  // a reset or restore drops the chain.
  struct ChainFailure {
    const Session& session;
    bool armed;
    ~ChainFailure() {
      if (armed) {
        const std::lock_guard lock(session.gdn_chain_mutex_);
        session.chain_broken_ = true;
      }
    }
  } chain_failure{session, chain};
  // Sparse selection only changes the result once a query can see more
  // than the token budget; every layer of this model shares one ratio.
  const auto pooled = PooledBlocksAt(c, start_pos + n, session.blocks_);
  const bool sparse = pooled.sparse;
  const std::uint32_t complete = pooled.complete;
  const std::uint32_t pool_grid = pooled.pool;
  // Decode-sized batches replay as graphs; a pooling backlog (the first
  // batch past the budget) needs the wider eager grid.
  const std::uint32_t graph_pool_grid = n / std::max(c.compress_ratio, 1u) + 1;
  const bool graph = !diagnostics_active_ && !prefill_phase && n <= kVecBatch &&
                     pool_grid <= graph_pool_grid &&
                     session.position_ >= session.VisionLayout().PrefixLength();
  const std::uint64_t key = static_cast<std::uint64_t>(n) |
                            (static_cast<std::uint64_t>(n_logits) << 16) |
                            (static_cast<std::uint64_t>(speculative) << 32) |
                            (static_cast<std::uint64_t>(sparse) << 33) |
                            (std::uint64_t{logits != nullptr} << 34) |
                            (std::uint64_t{score_pass_} << 36) |
                            (std::uint64_t{Detects(session)} << 38) |
                            (std::uint64_t{chain} << 39);
  // PLE first consumes the disk rows at its injection layer. Queue the
  // preceding layers before waiting, including on captured graph replay.
  // Both pieces use the same stream and arithmetic as the unsplit graph.
  const std::uint32_t first_layer =
      graph && c.ple_layer > 0 ? static_cast<std::uint32_t>(c.ple_layer) : 0;
  if (first_layer > 0) {
    const auto prefix = [&] {
      return ForwardBody(session, n, 0, false, speculative, sparse, start_pos,
                         graph_pool_grid, 0, first_layer, chain_words,
                         error_msg);
    };
    constexpr std::uint64_t kPrefixKey = std::uint64_t{1} << 35;
    if (!Run(session, key | kPrefixKey, graph, prefix, error_msg, false)) {
      return false;
    }
  }
  const auto body = [&] {
    return ForwardBody(session, n, n_logits, logits != nullptr, speculative,
                       sparse, start_pos, graph ? graph_pool_grid : pool_grid,
                       first_layer, c.num_layers, chain_words, error_msg,
                       checkpoint, graph);
  };
  // The prefix is already queued. Wait once before the suffix so recording
  // its graph can reuse these pinned rows while the eager pass executes.
  if (graph && ple_pending_ && !WaitPle(error_msg)) {
    return false;
  }
  dflash_tap_rows_ = 0;
  if (!Run(session, key, graph, body, error_msg)) {
    return false;
  }
  if (session.dflash_taps_ && dflash_taps_ != nullptr) {
    // ForwardBody captured the pass's last rows (also on graph replay).
    dflash_tap_rows_ = std::min(n, options_.dflash_rows);
    dflash_tap_first_ = n - dflash_tap_rows_;
  }
  if (chain) {
    // The rows now follow the chain (after the flushed state's, if any);
    // their slots' FP16 roundings are this pass's: one after its last row.
    const std::lock_guard lock(session.gdn_chain_mutex_);
    if (flush) {
      session.chain_start_ = first_slot;
      session.chain_rows_ = 0;
    }
    session.chain_rows_ += n;
    session.chain_round_ = (session.chain_round_ & ~ChainSlots(first_slot, n)) |
                           1U << ((first_slot + n - 1) % kGdnChainSlots);
    session.chain_spec_ = speculative;
    chain_failure.armed = false;
  }
  if (n_logits > 0 && logits != nullptr) {
    std::copy_n(logits_host_, static_cast<std::size_t>(n_logits) * c.vocab_size,
                logits);
  }
  // The pass downloaded its detector scores with its logits: a prefill pass
  // scores its last row, any other pass every row.
  if (Detects(session)) {
    const bool prefill = mode == ForwardMode::kPrefill;
    KeepDetectorScores(session, 0, prefill ? 1 : n,
                       prefill ? start_pos + n - 1 : start_pos, prefill);
  }

  session.position_ += n;
  if (diagnostics_active_ && speculative)
    cycle_diagnostics_.verify_rows += n;
  if (sparse) {
    session.blocks_ = complete;
  }
  if (session.kvarn_ && !FinishKvarn(session, error_msg))
    return false;
  if (session.mtp_enabled_ && prefill_phase && n > 1) {
    // Every successor except the last one is already known. Consume it while
    // the trunk residual is still in shared scratch. MtpBody reads that
    // residual into xn before reusing res for the predictor output.
    PrefillPhase draft_phase(false);
    if (!MtpForward(session, tokens.subspan(1), 0, {.kv_only = true}, error_msg,
                    s_.res))
      return false;
  }
  pinned_inputs.completed = true;
  return true;
}

bool Executor::EnsureScoreBuffers(std::string* error_msg) const {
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
                                float* last_logits,
                                std::string* error_msg) const {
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
  {
    struct ScorePass {
      bool& flag;
      explicit ScorePass(bool& f) : flag(f) { flag = true; }
      ~ScorePass() { flag = false; }
    } pass{score_pass_};
    if (!Forward(session, tokens, logit_rows, nullptr, ForwardMode::kPrefill,
                 error_msg))
      return false;
  }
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

bool Executor::ForwardBody(Session& session, std::uint32_t n,
                           std::uint32_t n_logits, bool download_logits,
                           bool speculative, bool sparse,
                           std::uint32_t start_pos, std::uint32_t pool_grid,
                           std::uint32_t first_layer, std::uint32_t end_layer,
                           const GdnChainWords* chain_words,
                           std::string* error_msg,
                           PrefillCheckpoint* checkpoint,
                           bool embeddings_ready) const {
  const Config& c = config();
  // The session's LoRA hooks for every row of this pass.
  const LoraPassScope lora_scope(*this, session);
  if (first_layer == 0) {
    // A whole pass inherits nothing an earlier (possibly failed) one left.
    ResetPassState();
  } else {
    // The suffix after a PLE split continues the prefix's staging and
    // hand-offs; only a failed prefix can leave these.
    handoff_.exl3_res_pending = {};
    DropPendingDispatch();
  }
  // Dynamic-abliteration detectors read the residual exactly where the
  // collector does (the observer below): after the layer's last combine and
  // any residual projection, the last row of a prefill pass, every row
  // otherwise.
  const bool detect = Detects(session);
  const std::uint32_t detect_rows = prefill_phase ? 1 : n;
  if (first_layer == 0) {
    if (!Check(hipMemcpyAsync(session.control_, control_host_,
                              sizeof(Session::Control), hipMemcpyHostToDevice,
                              stream_),
               "control upload", error_msg) ||
        !Check(hipMemcpyAsync(s_.tokens, tokens_host_, n * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "token upload", error_msg)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                s_.tokens, s_.res, n, c.hidden_size, c.hc_count, stream_);
    session.vision_input_.Inject(s_.res, start_pos, n, c.hidden_size,
                                 c.hc_count, stream_);
  }
  const auto& layers = model_->layers();
  bool normed = false;  ///< xn holds the next mixer's grouped norm of res
  for (std::uint32_t il = first_layer; il < end_layer; ++il) {
    if (!session.CheckCancellation(error_msg))
      return false;
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, speculative, error_msg,
                                 embeddings_ready, checkpoint)) {
      return false;
    }
    // Both stacked SSM projections consume the same F16 input. Avoid writing
    // unused F32/Q8 copies when the wide mixer can supply that input directly.
    const bool half_only = n <= scratch_rows_ && HalfOnlyMixer(l, n);
    // The mixer's EXL3 decode projections of `mixed`.
    const auto mixer_rotate = MixerRotateOf(l);
    const std::uint16_t* mixed_rotated = nullptr;
    // The fused decode mixer warms the first projection that reads `mixed`.
    const auto* next_weight =
        l.linear ? (l.ssm_in.empty() ? &l.ssm_qkv : &l.ssm_in)
                 : (l.attn_qkv.empty() ? &l.attn_q : &l.attn_qkv);
    const bool mixed_ok = HcMix(
        l.hc_attn, s_.res, normed, s_.mixed, s_.inject, n, error_msg, half_only,
        false, mixer_rotate.span(), next_weight, &mixed_rotated);
    if (!mixed_ok)
      return false;
    // The last target layer's query outputs have no later cache consumer.
    // Preserve all K/V/indexer rows and the final query's original tile. An
    // all-rows observer (answer collection) reads every row of every layer:
    // no shortcut computes only the last ones.
    const bool every_row = session.observe_all_rows_;
    const bool last_attention = WidePrefill(n) && !session.mtp_enabled_ &&
                                il + 1 == c.num_layers && n_logits == 1 &&
                                checkpoint == nullptr && !every_row;
    if (l.linear) {
      const auto capture =
          checkpoint ? GdnCheckpoint{checkpoint->state->linear_[il].state,
                                     checkpoint->state->linear_[il].conv_state,
                                     checkpoint->tokens}
                     : GdnCheckpoint{};
      const auto& state = session.linear_[il];
      const GdnChain chain = chain_words && state.ring
                                 ? GdnChain{chain_words, state.ring}
                                 : GdnChain{};
      if (!LinearAttention(l, session.linear_[il], s_.mixed, s_.block_out, n,
                           speculative, error_msg, false, true, capture, chain,
                           mixed_rotated)) {
        return false;
      }
    } else if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                          &session.control_->position,
                          &session.control_->blocks, start_pos, pool_grid,
                          session.max_context_, sparse, error_msg,
                          last_attention, false, true,
                          checkpoint ? checkpoint->tokens : 0, mixed_rotated)) {
      return false;
    }

    // Nonzero residual strengths project the post-layer residual after the
    // FFN combine. That combine then forms no norm (nor inject partials) of
    // the next mixer, as before a PLE layer: the next mixer normalizes the
    // projected residual itself.
    const float* const residual_settings = ResidualAbliteration(session);
    const float* next_norm = NextMixerNorm(il, residual_settings != nullptr);
    const float* next_inject =
        next_norm != nullptr ? InjectWeights(layers[il + 1].hc_attn) : nullptr;
    // The next layer's attention mixer, when it follows this layer's last
    // combine in this pass with nothing reading the residual in between:
    // a decode combine (and MoE epilogue) then joins its fused launch.
    // A DFlash-2 tap reads the residual after this layer too.
    const bool tap = session.dflash_taps_ && DFlashTapSlot(il).has_value();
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
      // Deferring the combine's residual store pays only when nothing reads
      // the residual before the MoE combine: a mixer whose inject projection
      // is not F32 normalizes the residual again (HcMix).
      const bool defer_wmma_residual =
          WmmaExperts(l, rows) &&
          (l.hc_ffn.inject.empty() || l.hc_ffn.inject.type == GgmlType::kF32);
      // The wide FFN reads the mix only through its F16 rows (router, routed
      // experts) and tiled Q8 rows (shared expert).
      const bool no_f32 = prefill_phase && defer_wmma_residual &&
                          rows <= scratch_rows_ &&
                          LoraAllows(route::LoraFusedRoute::kFfnHalfMix, l) &&
                          l.router.type == GgmlType::kF16 &&
                          l.shexp_gate.type == GgmlType::kQ8_0 &&
                          l.shexp_up.type == GgmlType::kQ8_0;
      // EXL3 experts settle or consume the deferred update before writing
      // block_out.
      Combine(s_.res, l.hc_ffn.norm.f32(), rows, InjectWeights(l.hc_ffn),
              l.ffn_gate_exps.exl3 != nullptr,
              AbliterationAt(session, il, false), &l.hc_ffn,
              defer_wmma_residual);
      const DeviceTensor* const shared_rotate[] = {&l.shexp_gate, &l.shexp_up};
      const std::uint16_t* shared_rotated = nullptr;
      const bool mixed_ok =
          HcMix(l.hc_ffn, s_.res, true, s_.mixed, s_.inject, rows, error_msg,
                false, no_f32, shared_rotate, &l.router, &shared_rotated);
      if (!mixed_ok)
        return false;
      // Only the combine below reads this MoE output: EXL3 prefill folds the
      // expert sum into it. A decode MoE epilogue runs in the next layer's
      // fused mixer when the combine below joins it.
      const bool defer_epilogue =
          l.ffn_gate_exps.exl3 != nullptr
              ? prefill_phase
              : (next_mixer != nullptr && FusedMixer(*next_mixer, rows));
      if (!Moe(l, s_.mixed, s_.block_out, rows, error_msg, false,
               defer_epilogue, shared_rotated))
        return false;
      // The next layer's attention mixer follows the MoE epilogue (upstream
      // #1433).
      if (il + 1 < end_layer)
        PrefetchWeights(rows, &DecodeMixerDown(layers[il + 1].hc_attn),
                        kPrefetchMixerBytes);
      Combine(s_.res, next_norm, rows, next_inject, false,
              AbliterationAt(session, il, true), next_mixer);
      if (residual_settings != nullptr) {
        // A residual projection leaves this combine without a next norm and
        // it is called with defer_res false, so it defers nothing; settle any
        // update still pending regardless, so the projection reads the
        // materialized residual of every HC stream.
        ApplyPendingResidual();
        ProjectResidual(s_.res, session, il, rows);
      }
      return true;
    };
    if (skipped != 0) {
      struct RestoreScratch {
        const Executor* executor;
        Scratch scratch;
        ~RestoreScratch() { executor->UseScratch(scratch); }
      } restore{this, s_};
      auto tail = RowScratch(s_, skipped);
      tail.inject =
          s_.inject + std::size_t{skipped} * c.hc_count * handoff_.inject_parts;
      UseScratch(tail);
      if (!finish(n - skipped))
        return false;
    } else if (!finish(n)) {
      return false;
    }
    if (session.activation_observer_) {
      ApplyPendingResidual();
      const std::uint32_t observed = session.observe_all_rows_ ? n : 1;
      std::vector<float> row(std::size_t{observed} * c.HcDim());
      if (!Check(hipMemcpyAsync(row.data(),
                                s_.res + std::size_t{n - observed} * c.HcDim(),
                                row.size() * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 "activation collection", error_msg) ||
          !Check(hipStreamSynchronize(stream_), "activation collection",
                 error_msg))
        return false;
      session.activation_observer_(il, row);
    }
    if (tap) {
      // A drafter attends one window: keep the pass's last rows.
      ApplyPendingResidual();
      const auto rows = std::min(n, options_.dflash_rows);
      CaptureDFlashTaps(il, s_.res, n - rows, rows);
    }
    if (detect)
      ScoreDetectors(il, s_.res + std::size_t{n - detect_rows} * c.HcDim(), 0,
                     detect_rows);
    normed = next_norm != nullptr;
  }
  // Every layer's FFN combine consumes its deferred update; never leave one
  // across a split forward or to the head.
  ApplyPendingResidual();
  FlushPendingCombine();
  if (end_layer < c.num_layers) {
    return true;
  }
  if (checkpoint) {
    if (checkpoint->hidden_rows != 0 &&
        !Check(hipMemcpyAsync(checkpoint->state->mtp_.target_hidden,
                              s_.res + std::size_t{checkpoint->tokens -
                                                   checkpoint->hidden_rows} *
                                           c.HcDim(),
                              std::size_t{checkpoint->hidden_rows} * c.HcDim() *
                                  sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "checkpoint hidden rows", error_msg))
      return false;
    PrefillPhase head_phase(false);
    if (!HcMix(model_->hc_head(),
               s_.res + std::size_t{checkpoint->tokens - 1} * c.HcDim(), false,
               s_.mixed, nullptr, 1, error_msg) ||
        !Dense({stream_, exl3_}, model_->output(), s_.mixed, s_.logits, 1,
               error_msg) ||
        !HeadLora(session, s_.mixed, s_.logits, 1, error_msg) ||
        !Check(hipMemcpyAsync(checkpoint->logits.data(), s_.logits,
                              std::size_t{c.vocab_size} * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "checkpoint logits", error_msg))
      return false;
  }
  // Prefill catches up immediately from shared scratch. Only the short tail
  // needed across calls belongs to this session.
  const auto kept = std::min(
      checkpoint && checkpoint->tokens < n ? n - checkpoint->tokens : n,
      options_.max_speculative);
  if (session.mtp_enabled_ &&
      !Check(hipMemcpyAsync(
                 session.mtp_.target_hidden,
                 s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                 static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                 hipMemcpyDeviceToDevice, stream_),
             "hidden keep", error_msg)) {
    return false;
  }
  if (n_logits > 0) {
    PrefillPhase head_phase(false);
    // Only the requested tail needs the head's normalization.
    const std::size_t skip = static_cast<std::size_t>(n - n_logits);
    const DeviceMixer& head = model_->hc_head();
    if (!HcMix(head, s_.res + skip * c.HcDim(), false, s_.mixed, nullptr,
               n_logits, error_msg) ||
        !Dense({stream_, exl3_}, model_->output(), s_.mixed,
               score_pass_ ? score_logits_ : s_.logits, n_logits, error_msg) ||
        !HeadLora(session, s_.mixed, score_pass_ ? score_logits_ : s_.logits,
                  n_logits, error_msg)) {
      return false;
    }
    if (download_logits &&
        !Check(hipMemcpyAsync(logits_host_, s_.logits,
                              static_cast<std::size_t>(n_logits) *
                                  c.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               "logits download", error_msg)) {
      return false;
    }
  }
  // On the same stream as the logits: the pass's own synchronization
  // covers it.
  return !detect || DownloadDetectorScores(detect_rows, error_msg);
}

bool Executor::CommitPendingSpeculation(Session& session,
                                        std::string* error_msg) const {
  // A pending batch nobody rolled back keeps every token, as the in-place
  // recurrence did before deferral.
  const auto n = std::exchange(session.spec_tokens_, 0U);
  {
    // A chained batch's rows are already in the chain.
    const std::lock_guard lock(session.gdn_chain_mutex_);
    if (std::exchange(session.chain_spec_, false))
      return true;
    // A failed chained verification left no records to commit.
    if (session.chain_broken_) {
      AssignError(error_msg,
                  "a failed decode pass left the recurrent state inconsistent");
      return false;
    }
  }
  if (CommitGdnStates(session, n, n, error_msg))
    return true;
  const std::lock_guard lock(session.gdn_chain_mutex_);
  session.chain_broken_ = true;
  return false;
}

bool Executor::Rollback(Session& session, std::uint32_t keep,
                        std::string* error_msg, float* logits) const {
  const Config& c = config();
  const std::uint32_t n = session.spec_tokens_;
  if (n == 0 || keep == 0 || keep > n) {
    AssignError(error_msg, "rollback outside the pending speculative batch");
    return false;
  }
  // A chained batch's rows are the chain's last n: drop the rejected ones
  // (no state write) before the hook below, whose captures may read the
  // states, and mark the kept prefix's end for the FP16 rounding.
  bool chained = false;
  {
    const std::lock_guard lock(session.gdn_chain_mutex_);
    // A failed or cancelled wide pass left mixed per-layer states
    // (ForwardWide): nothing can be committed from them.
    if (session.chain_broken_) {
      AssignError(error_msg,
                  "a failed decode pass left the recurrent state inconsistent");
      return false;
    }
    chained = std::exchange(session.chain_spec_, false);
    if (chained) {
      if (session.chain_rows_ < n) {
        session.chain_broken_ = true;
        AssignError(error_msg, "chained rollback outside its pass");
        return false;
      }
      const std::uint32_t first =
          (session.chain_start_ + session.chain_rows_ - n) % kGdnChainSlots;
      session.chain_rows_ -= n - keep;
      session.chain_round_ |= 1U << ((first + keep - 1) % kGdnChainSlots);
      // No record of this batch exists to commit later, whatever happens
      // below.
      session.spec_tokens_ = 0;
    }
  }
  const auto commit = [&]() -> bool {
    if (session.continuation_hooks_ && keep < n) {
      const auto end = session.spec_base_ + keep;
      session.continuation_hooks_->BeforeWrite(
          false, end, session.position_,
          std::min(session.blocks_, end / c.compress_ratio), session.blocks_);
    }
    session.spec_tokens_ = 0;
    // The batch left each recurrent state at its value before the batch:
    // commit the kept prefix, accepted in full or not. A chained batch's kept
    // rows stay in the chain; only the kept history is copied back, in one
    // launch.
    bool conv_restored = false;
    if (chained) {
      if (keep < n) {
        const auto histories = session.GatherGdnLayers(
            stream_, error_msg, [&](auto& entry, std::size_t, const auto& l) {
              entry.conv = l.conv_state;
              entry.conv_src = l.conv_snapshots.rows[keep - 1];
            });
        if (!histories)
          return false;
        CopyGdnHistories(*histories, c.ConvHistoryElements(), stream_);
        conv_restored = true;
        if (!Check(hipGetLastError(), "history rollback", error_msg))
          return false;
      }
    } else if (!CommitGdnStates(session, keep, n, error_msg, &conv_restored)) {
      return false;
    }
    if (logits != nullptr &&
        !Check(
            hipMemcpyAsync(
                logits_host_,
                VerificationLogits() +
                    static_cast<std::size_t>(keep - 1) * c.vocab_size,
                c.vocab_size * sizeof(float), hipMemcpyDeviceToHost, stream_),
            "frontier download", error_msg)) {
      return false;
    }
    // Snapshot and continuation captures copy the states on other streams:
    // settle the commit first.
    // (A chained batch queued nothing; captures apply the chain themselves.)
    if (keep == n && logits == nullptr) {
      return n <= 1 || chained ||
             Check(hipStreamSynchronize(stream_), "rollback commit", error_msg);
    }
    if (keep < n) {
      const std::size_t conv_elems = c.ConvHistoryElements();
      const std::size_t slot = keep - 1;
      // A wide batch's convolution and PLE histories were cut back with its
      // recurrent states (RollbackWide); the batched commit may have copied
      // the convolution histories as well.
      const bool wide = n > kWideSegmentRows;
      for (auto& l : session.linear_) {
        if (l.state == nullptr || wide || conv_restored) {
          continue;
        }
        if (!Check(hipMemcpyAsync(l.conv_state, l.conv_snapshots.rows[slot],
                                  conv_elems * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   "conv rollback", error_msg)) {
          return false;
        }
      }
      if (session.ple_history_ != nullptr) {
        const std::size_t hist =
            static_cast<std::size_t>(c.PleConvHistory()) * c.HcDim();
        if (!wide &&
            !Check(hipMemcpyAsync(
                       session.ple_history_, session.ple_snapshots_.rows[slot],
                       hist * sizeof(float), hipMemcpyDeviceToDevice, stream_),
                   "PLE rollback", error_msg)) {
          return false;
        }
        session.ngram_ = session.ngram_snapshots_[slot];
      }
      session.position_ = session.spec_base_ + keep;
      // Pooled block keys past the kept prefix are stale; they are rebuilt
      // from the raw keys when needed.
      session.blocks_ =
          c.compress_ratio == 0
              ? 0
              : std::min(session.blocks_, session.position_ / c.compress_ratio);
    }
    if (!Check(hipStreamSynchronize(stream_), "rollback", error_msg)) {
      return false;
    }
    if (logits != nullptr) {
      std::copy_n(logits_host_, c.vocab_size, logits);
    }
    return true;
  };
  const auto invalidate = [&] {
    const std::lock_guard lock(session.gdn_chain_mutex_);
    session.chain_broken_ = true;
  };
  try {
    if (commit())
      return true;
  } catch (...) {
    invalidate();
    throw;
  }
  invalidate();
  return false;
}

bool Executor::ReplayOutputHead(std::uint32_t batch_rows,
                                std::span<float> logits,
                                std::string* error_msg) const {
  const auto& c = config();
  const auto rows = logits.size() / c.vocab_size;
  if (batch_rows == 0 || batch_rows > options_.max_batch || rows == 0 ||
      rows > batch_rows || rows > options_.max_logit_rows ||
      logits.size() % c.vocab_size != 0) {
    AssignError(error_msg, "invalid output head replay rows");
    return false;
  }
  DropReadyQ8();
  staging_.q8 = {};
  staging_.half = {};
  PrefillPhase head_phase(false);
  return HcMix(model_->hc_head(), s_.res + (batch_rows - rows) * c.HcDim(),
               false, s_.mixed, nullptr, static_cast<std::uint32_t>(rows),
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
