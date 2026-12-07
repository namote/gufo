// Packed prefill keeps session histories separate while projecting all expert
// rows together.
#include "src/families/decoder/trunk_plan.hpp"
#include "src/models/qwen4exp/runtime/executor_internal.hpp"

namespace gufo::models::qwen4exp::rocm {
struct Executor::ScoreFrame : TargetOperands {
  std::span<const LaneRequest> items;
  const Scratch base = scratch;
  std::array<PooledBlocks, kScorePackSessions> pool{};
  std::array<unsigned, kScorePackSessions> parts{};
  std::array<LoraPassSpan, kScorePackSessions> body_lora{};
  std::array<LoraSpan, kScorePackSessions> head_lora{};

  void Select(Executor& e, std::size_t i) {
    const auto first = frame.lanes[i].first;
    scratch = e.RowScratch(base, first);
    scratch.block_out = e.score_moe_out_ + std::size_t{first} * c.hidden_size;
  }
  bool Input(Executor&) { return Embed(items); }
  bool CombineFeed(Executor& e, std::size_t i, unsigned il, HcNorm& norm) {
    auto& session = *items[i].session;
    const auto n = frame.lanes[i].count;
    const bool project = e.ResidualAbliteration(session) != nullptr;
    if (!e.Combine(norm, error_msg, scratch.res, parts[i],
                   e.NextMixer(il, project), n, false,
                   e.AbliterationAt(session, il, true)))
      return false;
    if (project)
      e.ProjectResidual(scratch.res, session, il, n);
    return true;
  }

  template<bool recurrent>
  bool Mix(Executor& e, const core::plan::BoundLaunch& op) {
    const auto il = op.reads.front().index;
    const auto& l = weights.layers()[il];
    for (const auto& item : items)
      if (!item.session->CheckCancellation(error_msg))
        return false;
    for (std::size_t i = 0; i < items.size(); ++i) {
      Select(e, i);
      HcNorm norm{};
      if (il && !CombineFeed(e, i, il - 1, norm))
        return false;
      auto& session = *items[i].session;
      const LoraPassScope lora(e, session);
      const auto& row = frame.lanes[i];
      const auto n = row.count;
      if (c.IsPleLayer(il) && !e.Ple(l, session, n, scratch.res, {}, error_msg))
        return false;
      HcMixed mixed;
      if (!e.HcMix(l.hc_attn, scratch.res, scratch.mixed, scratch.inject, n,
                   error_msg, e.HalfOnlyMixer(l, n), false, {}, nullptr, norm,
                   &mixed) ||
          !e.ForwardMixer({recurrent}, session,
                          {il, n, row.start, pool[i].pool, pool[i].sparse},
                          mixed, nullptr, error_msg) ||
          !e.Combine(norm, error_msg, scratch.res, mixed.inject_parts,
                     &l.hc_ffn, n, false,
                     e.AbliterationAt(session, il, false)) ||
          !e.HcMix(l.hc_ffn, scratch.res, scratch.mixed, scratch.inject, n,
                   error_msg, false, false, {}, nullptr, norm, &mixed))
        return false;
      parts[i] = mixed.inject_parts;
    }
    return true;
  }
  bool Feed(Executor& e, const core::plan::BoundLaunch& op) {
    scratch = base;
    return e.Moe(weights.layers()[op.reads.front().index], base.mixed,
                 e.score_moe_out_, frame.rows, error_msg);
  }
  bool Output(Executor& e) {
    for (std::size_t i = 0; i < items.size(); ++i) {
      Select(e, i);
      HcNorm norm{};
      if (!CombineFeed(e, i, c.num_layers - 1, norm))
        return false;
    }
    scratch = base;
    PrefillPhase head_phase(false);
    for (const auto& row : frame.lanes) {
      if (row.selected &&
          !e.HcMix(weights.hc_head(),
                   base.res + std::size_t{row.head_first()} * c.HcDim(),
                   base.mixed + std::size_t{row.output} * c.hidden_size,
                   nullptr, row.selected, error_msg))
        return false;
    }
    const auto count = frame.outputs;
    if (!count)
      return true;
    if (!e.UploadScoreTargets(count, error_msg))
      return false;
    for (unsigned first = 0; first < count;) {
      const auto width = std::min(e.max_score_rows(), count - first);
      const float* rows = base.mixed + std::size_t{first} * c.hidden_size;
      if (!e.Dense({stream, e.exl3_}, weights.output(), rows, e.score_logits_,
                   width, error_msg) ||
          !e.HeadLoraRows(std::span(head_lora).first(items.size()), first, rows,
                          e.score_logits_, width, error_msg) ||
          !e.ScoreHeadRows(first, width, error_msg))
        return false;
      first += width;
    }
    return e.DownloadScores(count, error_msg);
  }
};

core::plan::BlockProgram Executor::BindScoreProgram() {
  using core::plan::ResidentKernel;
  auto list =
      families::decoder::TrunkPlan<families::decoder::FeedOutput::Deferred>(
          config().Decoder());
  BindTargetIO(list, true);
  return {std::move(list),
          {{"embed input", ResidentKernel<Executor, &ScoreFrame::Input>},
           {"attention", ResidentKernel<Executor, &ScoreFrame::Mix<false>>},
           {"recurrent", ResidentKernel<Executor, &ScoreFrame::Mix<true>>},
           {"feed forward", ResidentKernel<Executor, &ScoreFrame::Feed>},
           {"output head", ResidentKernel<Executor, &ScoreFrame::Output>}},
          this};
}

bool Executor::ScorePacked(std::span<const LaneRequest> items,
                           std::span<const ScoredLogprob>* results,
                           std::string* error_msg) {
  *results = {};
  PrefillPhase phase(true);
  selected_logits_ = nullptr;
  wide_rows_ = 0;
  if (items.empty() || items.size() > kScorePackSessions) {
    AssignError(error_msg, "invalid scoring pack size");
    return false;
  }
  std::array<core::plan::LaneRows, kScorePackSessions> lanes;
  core::plan::PassFrame frame{std::span(lanes).first(items.size())};
  if (!frame.Admit(items, options_.max_batch, this, config().vocab_size,
                   error_msg))
    return false;
  const auto& c = config();
  const auto rows = frame.rows;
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

  ScoreFrame operands{
      {frame, *model_, s_, stream_, tokens_host_, score_controls_, error_msg},
      items};
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& request = items[i];
    auto& session = *request.session;
    auto& row = lanes[i];
    if (session.kvarn_ || session.VisionLayout().PrefixLength() ||
        request.targets.size() != row.selected) {
      AssignError(error_msg, "invalid session or rows in a scoring pack");
      return false;
    }
    operands.pool[i] =
        PooledBlocksAt(c, row.start + row.count, session.blocks_);
    row.counter = {&session.blocks_, operands.pool[i].after};
    operands.body_lora[i] = {row.first + row.count, session.lora_words_.get()};
    operands.head_lora[i] = {row.output + row.selected,
                             session.lora_words_.get()};
  }
  if (ple_pending_ && !WaitPle(error_msg))
    return false;
  FinishPrefetch();
  TargetWorkspace work{*this, &operands.base};
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& session = *items[i].session;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    // A scoring pass reads the recurrent states as they are: store a chain
    // first (GdnChainWords; ordered on the stream before the pass).
    if (!CommitPendingSpeculation(session, error_msg) ||
        !MaterializeGdn(session, error_msg, MaterializeOn::kStream))
      return false;
    session.BeforeAppend(false, n);
  }
  if (!frame.Stage(items, score_controls_, tokens_host_, score_targets_host_,
                   false, error_msg))
    return false;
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
      HashNgramRows(
          c, session.ngram_, items[i].tokens,
          std::span(host_rows_)
              .subspan(frame.lanes[i].first * c.ple_heads, n * c.ple_heads));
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

  const LoraPassScope lora(*this,
                           std::span(operands.body_lora).first(items.size()),
                           BatchHasBodyTerms(items));
  auto receipt = runtime_.Submit<kScorePackSessions>(
      runtime_.programs().packed_prefill, frame, &operands, false,
      [&] {
        return std::ranges::all_of(items, [&](const auto& r) {
          return r.session->CheckCancellation(error_msg);
        });
      },
      [&] { return WaitPle(error_msg); },
      [&](bool, auto&& body) {
        return body() &&
               Check(hipStreamSynchronize(stream_), "scoring pack", error_msg);
      });
  if (!receipt || !std::move(*receipt).Resolve())
    return false;
  work.drain = false;

  *results = {score_results_host_, frame.outputs};
  return true;
}

}  // namespace gufo::models::qwen4exp::rocm
