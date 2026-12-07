// Packed scoring: several sessions' prompt (kPrefill) rows in one pass.

#include "src/core/text/batch_rows.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {

bool Executor::ForwardScorePack(std::span<const ScorePackItem> items,
                                std::span<const ScoredLogprob>* results,
                                std::string* error_msg) {
  const Config& c = config();
  *results = {};
  PrefillPhase phase(true);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  if (items.empty() || items.size() > kScorePackSessions) {
    AssignError(error_msg, "a scoring pack holds 1..32 sessions");
    return false;
  }
  std::array<std::uint32_t, kScorePackSessions> offsets{};
  std::array<std::uint32_t, kScorePackSessions> logit_offsets{};
  std::array<bool, kScorePackSessions> sparse{};
  std::array<std::uint32_t, kScorePackSessions> complete{};
  const auto packed =
      core::BatchRows::PackTokens(items, options_.max_batch, offsets);
  using Error = core::BatchRows::Error;
  if (packed.error != Error::None) {
    AssignError(error_msg, packed.error == Error::Duplicate
                               ? "a scoring pack names a session twice"
                           : packed.error == Error::Capacity
                               ? "a scoring pack exceeds the executor's rows"
                               : "invalid session or rows in a scoring pack");
    return false;
  }
  const auto rows = packed.total;
  std::uint32_t logit_rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    if (item.session->owner_ != this || item.targets.size() > n ||
        item.session->kvarn_ ||
        item.session->VisionLayout().PrefixLength() != 0 ||
        !core::BatchRows::FitsContext(item.session->position_, n,
                                      item.session->max_context_)) {
      AssignError(error_msg, "invalid session or rows in a scoring pack");
      return false;
    }
    for (const auto token : item.tokens)
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        AssignError(error_msg, "token out of range");
        return false;
      }
    logit_offsets[i] = logit_rows;
    logit_rows += static_cast<std::uint32_t>(item.targets.size());
    const auto pooled =
        PooledBlocksAt(c, item.session->position_ + n, item.session->blocks_);
    sparse[i] = pooled.sparse;
    complete[i] = pooled.complete;
  }
  // Pinned per-session controls and the shared MoE output, allocated on first
  // use, beside the scoring buffers (EnsureScoreBuffers).
  const auto allocate = [&] {
    if (score_controls_ == nullptr) {
      void* controls = nullptr;
      if (!Check(host_allocations_.Allocate(
                     &controls, kScorePackSessions * sizeof(Session::Control)),
                 "pinned scoring controls", error_msg))
        return false;
      score_controls_ = static_cast<Session::Control*>(controls);
    }
    if (score_moe_out_ == nullptr &&
        !Check(hip::AllocateDevice(&score_moe_out_,
                                   std::size_t{options_.max_batch} *
                                       c.hidden_size * sizeof(float)),
               "scoring MoE output", error_msg))
      return false;
    return true;
  };
  if (!allocate()) {
    (void)hipGetLastError();
    return false;
  }
  if (!EnsureScoreBuffers(error_msg))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i)
    std::copy(items[i].targets.begin(), items[i].targets.end(),
              score_targets_host_ + logit_offsets[i]);
  for (const auto& item : items)
    if (!item.session->CheckCancellation(error_msg))
      return false;
  if (ple_pending_ && !WaitPle(error_msg))
    return false;
  FinishPrefetch();
  // Per-session preparation, as Forward does for one session. Scoring
  // sessions skip the draft block: the caller invalidates them afterwards.
  // A chain stored below (MaterializeGdn on the stream) must be complete
  // before anything returns: a later reader of an emptied chain copies the
  // states on other streams.
  struct ChainDrain {
    hipStream_t stream;
    ~ChainDrain() { (void)hipStreamSynchronize(stream); }
  } chain_drain{stream_};
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    const auto end = session.position_ + n;
    // A scoring pass reads the recurrent states as they are: store a chain
    // first (GdnChainWords; ordered on the stream before the pass).
    if (!CommitPendingSpeculation(session, error_msg) ||
        !MaterializeGdn(session, error_msg, MaterializeOn::kStream))
      return false;
    session.EnsureKvRows(end);
    if (session.continuation_hooks_)
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          PooledBlocksAt(c, end, session.blocks_).after);
    session.PreserveSnapshots(session.position_, session.mtp_.position);
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = 0;
    score_controls_[i] = {session.position_,     session.blocks_,
                          session.mtp_.position, -1,
                          session.mtp_.blocks,   {}};
    std::copy(items[i].tokens.begin(), items[i].tokens.end(),
              tokens_host_ + offsets[i]);
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr) {
      AssignError(error_msg, "n-gram table is not open");
      return false;
    }
    ngram_owners_.clear();
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = items[i].tokens.size();
      ngram_owners_.push_back({n * c.ple_heads, &session.ngram_counters_});
      HashNgramRows(c, session.ngram_, items[i].tokens,
                    std::span(host_rows_)
                        .subspan(offsets[i] * c.ple_heads, n * c.ple_heads));
    }
    if (!ngram_->StartRead(
            std::span(host_rows_).first(std::size_t{rows} * c.ple_heads),
            std::span(host_emb_, std::size_t{rows} * c.PleEmbeddingDim()),
            ngram_owners_)) {
      AssignError(error_msg, "n-gram table read could not start");
      return false;
    }
    ple_pending_ = true;
  }

  // Row-wise work (embedding, MoE, head) runs once over every row, so the
  // routed experts stream once for the pack. Everything that reads a
  // session's own state or a row's neighbours runs per segment, in the
  // order a single-session prefill pass of that segment's rows takes, on
  // the segment's view of the scratch rows: PLE, the mixers, attention or
  // GatedDeltaNet with their projections, and the combines with the
  // session's abliteration. Each segment's block runs from its FFN combine
  // of the previous layer through its FFN mixer of this one, so the
  // executor-level staging those steps hand on (F16/Q8 norms, deferred
  // norms, inject partials) never crosses a segment. Nothing is deferred
  // across the shared MoE: the attention combine settles its residual
  // update and the MoE writes its own output buffer.
  const Scratch base = s_;
  const auto view = [&](std::size_t i) {
    auto v = RowScratch(base, offsets[i]);
    v.block_out = score_moe_out_ + std::size_t{offsets[i]} * c.hidden_size;
    return v;
  };
  std::array<unsigned, kScorePackSessions> ffn_parts{};
  const auto& layers = model_->layers();
  // The FFN combine of layer `il` for segment i: the MoE output rows the
  // segment's view names, the next mixer's norm (unless the session
  // projects its residual), and that projection.
  const auto ffn_combine = [&](std::size_t i, std::uint32_t il, HcNorm& norm) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    const float* const residual_settings = ResidualAbliteration(session);
    const auto* next_norm = NextMixer(il, residual_settings != nullptr);
    if (!Combine(norm, error_msg, s_.res, ffn_parts[i], next_norm, n, false,
                 AbliterationAt(session, il, true)))
      return false;
    if (residual_settings != nullptr) {
      ProjectResidual(s_.res, session, il, n);
    }
    return true;
  };
  // Layer `il` of segment i up to its FFN mixer.
  const auto mixer_block = [&](families::decoder::Mixer mixer, std::size_t i,
                               std::uint32_t il, HcNorm xn_input) {
    auto& session = *items[i].session;
    // The segment's projections are this session's rows only.
    const LoraPassScope lora_session(*this, session);
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    const DeviceLayer& l = layers[il];
    if (c.IsPleLayer(il) && !Ple(l, session, n, s_.res, false, error_msg, true))
      return false;
    HcMixed mixed;
    if (!HcMix(l.hc_attn, s_.res, s_.mixed, s_.inject, n, error_msg,
               HalfOnlyMixer(l, n), false, {}, nullptr, xn_input, &mixed))
      return false;
    const auto pool = sparse[i] && complete[i] > session.blocks_
                          ? complete[i] - session.blocks_
                          : 0;
    if (!ForwardMixer(mixer, session,
                      {il, n, session.position_, pool, sparse[i]}, mixed,
                      nullptr, error_msg))
      return false;
    if (!Combine(xn_input, error_msg, s_.res, mixed.inject_parts, &l.hc_ffn, n,
                 false, AbliterationAt(session, il, false)))
      return false;

    if (!HcMix(l.hc_ffn, s_.res, s_.mixed, s_.inject, n, error_msg, false,
               false, {}, nullptr, xn_input, &mixed))
      return false;
    ffn_parts[i] = mixed.inject_parts;
    return true;
  };
  // Each session's LoRA hooks over its rows (the shared MoE spans them all).
  std::array<LoraPassSpan, kScorePackSessions> lora_spans{};
  for (std::size_t i = 0; i < items.size(); ++i)
    lora_spans[i] = {
        offsets[i] + static_cast<std::uint32_t>(items[i].tokens.size()),
        items[i].session->lora_words_.get()};
  const auto body = [&]() -> bool {
    const LoraPassScope lora_scope(*this,
                                   std::span(lora_spans.data(), items.size()),
                                   BatchHasBodyTerms(items));
    for (std::size_t i = 0; i < items.size(); ++i)
      if (!Check(hipMemcpyAsync(items[i].session->control_, score_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 "scoring control upload", error_msg))
        return false;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              std::size_t{rows} * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "scoring token upload", error_msg))
      return false;

    EmbedTokens(model_->token_embd().data, SmallType(model_->token_embd().type),
                base.tokens, base.res, rows, c.hidden_size, c.hc_count,
                stream_);
    const auto mix = [&](unsigned il, families::decoder::Mixer mixer) {
      // As ForwardBody checks each layer: a cancelled (or timed-out) member
      // stops the whole pack, whose caller then scores the others alone.
      for (const auto& item : items)
        if (!item.session->CheckCancellation(error_msg))
          return false;
      if (c.IsPleLayer(il) && !WaitPle(error_msg))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        s_ = view(i);
        HcNorm norm{};
        if ((il && !ffn_combine(i, il - 1, norm)) ||
            !mixer_block(mixer, i, il, norm))
          return false;
      }
      return true;
    };
    const auto feed = [&](unsigned il) {
      s_ = base;
      return Moe(layers[il], base.mixed, score_moe_out_, rows, error_msg);
    };
    PackedTrunk trunk{std::cref(mix), std::cref(feed)};
    if (!runtime_.Run(score_trunk_.launches(), &trunk))
      return false;
    for (std::size_t i = 0; i < items.size(); ++i) {
      s_ = view(i);
      HcNorm norm{};
      if (!ffn_combine(i, c.num_layers - 1, norm))
        return false;
    }
    // Each segment's head rows, packed into the mixed rows in item order.
    PrefillPhase head_phase(false);
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto k = static_cast<std::uint32_t>(items[i].targets.size());
      if (k == 0)
        continue;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      s_ = base;
      if (!HcMix(model_->hc_head(),
                 base.res + std::size_t{offsets[i] + n - k} * c.HcDim(),
                 base.mixed + std::size_t{logit_offsets[i]} * c.hidden_size,
                 nullptr, k, error_msg))
        return false;
    }
    // The head in groups of max_score_rows() rows (the head output buffer),
    // each reduced on the device to its rows' target log-softmax before the
    // next group overwrites it; only the reduced rows come to the host.
    if (logit_rows != 0 &&
        !Check(hipMemcpyAsync(score_targets_, score_targets_host_,
                              std::size_t{logit_rows} * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               "scoring target upload", error_msg))
      return false;
    // Each session's head rows take its LoRA delta (HeadLoraRows).
    std::array<LoraSpan, kScorePackSessions> lora_rows{};
    for (std::size_t i = 0; i < items.size(); ++i)
      lora_rows[i] = {logit_offsets[i] +
                          static_cast<std::uint32_t>(items[i].targets.size()),
                      items[i].session->lora_words_.get()};
    for (std::uint32_t first = 0; first < logit_rows;) {
      const auto count = std::min(max_score_rows(), logit_rows - first);
      s_ = base;
      const float* head_rows = base.mixed + std::size_t{first} * c.hidden_size;
      if (!Dense({stream_, exl3_}, model_->output(), head_rows, score_logits_,
                 count, error_msg) ||
          !HeadLoraRows(std::span(lora_rows.data(), items.size()), first,
                        head_rows, score_logits_, count, error_msg) ||
          !ScoreHeadRows(first, count, error_msg))
        return false;
      first += count;
    }
    s_ = base;
    return logit_rows == 0 ||
           Check(hipMemcpyAsync(score_results_host_, score_results_,
                                std::size_t{logit_rows} * sizeof(ScoredLogprob),
                                hipMemcpyDeviceToHost, stream_),
                 "scoring results download", error_msg);
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    s_ = base;
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  s_ = base;
  if (!ok || !Check(status, "scoring pack", error_msg))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    session.position_ += static_cast<std::uint32_t>(items[i].tokens.size());
    if (sparse[i])
      session.blocks_ = complete[i];
  }
  *results = std::span<const ScoredLogprob>(score_results_host_, logit_rows);
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
