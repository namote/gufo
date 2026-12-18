#ifndef GUFO_MODELS_MISTRAL5_MTP_CYCLE_HPP_
#define GUFO_MODELS_MISTRAL5_MTP_CYCLE_HPP_

// One Mistral 5 MTP decode cycle, host only: the shared MTP chain
// (core/speculative: MtpDraftProvider, ProposeMtpChain, sampled proposals,
// WidthPolicy) over a target that drafts with the model's MTP module and
// verifies the chain in one pass (runtime::Session; the CPU tests drive a
// scripted target).
//
// A cycle samples the anchor from the frontier logits, drafts up to the
// width the policy prices (each draft one MTP pass, DEFINITION h), verifies
// the anchor and drafts in one target pass and commits the accepted prefix.
// The frontier logits become the target row after it. A mismatching
// deterministic row rewinds its draw, so the next anchor redraws it: greedy
// output equals autoregressive decoding.
//
// Target:
//   std::uint32_t vocab() const, position() const, room() const,
//       verify_rows() const, mtp_position() const, draft_rows() const;
//   std::span<const std::int32_t> draft_ids() const;  // empty: identity
//   void Advance(std::int32_t token, std::span<float> logits);
//   void Draft(std::int32_t token, std::span<float> logits);  // draft_rows()
//   void Verify(std::span<const std::int32_t> tokens, std::span<float> rows);
//   void Commit(std::uint32_t keep);
//   void MtpRewind(std::uint32_t position);
//   void Reset();  // after a failure between Verify and Commit

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/core/sampling.hpp"
#include "src/core/speculative/draft_policy.hpp"
#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/sampling.hpp"
#include "src/core/speculative/verification_loop.hpp"

namespace gufo::models::mistral5 {

namespace spec = core::speculative;

// Cycle costs (ms) by width (the anchor and width - 1 drafts) at context
// 0, 4096 and 32768: median whole cycles (drafts, verification pass, host
// selection) of greedy serving with --draft-policy fixed --draft-tokens
// 1..7 on gfx1151, width 1 the AR decode step (KNOWHOW "MTP draft
// vocabulary", 2026-12-19). Each draft adds ~4.5-5 ms: one MTP pass with
// the 32768-row draft head and one verification row (mostly its routed
// experts). Rows at 4096 were measured near 3.4k positions, at 32768
// extrapolated from 3.4k and 25k. The sessions run their cycles one at a
// time, so every cohort prices as C1.
inline constexpr float kMtpCycleMilliseconds[3][5][8] = {
    {
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
    },
    {
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
    },
    {
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
    },
};
/// Greedy and sampled drafts read the same draft head: the same costs.
inline constexpr float kMtpSampledSubsetMilliseconds[3][8] = {
    {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
    {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
    {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
};
inline constexpr spec::MtpCostTable kMtpCosts{
    kMtpCycleMilliseconds, kMtpSampledSubsetMilliseconds, 1U << 20};
inline constexpr unsigned kMtpCostDepths = 7;

using MtpLengthController =
    spec::WidthPolicy::ChainHistory<spec::MtpCostTable, kMtpCostDepths>;
using MtpCycleCosts =
    spec::WidthPolicy::CycleCosts<spec::MtpCostTable, kMtpCostDepths>;
/// TEMPORARY(unmeasured): the confidence thresholds Flash-Next measured for
/// its MTP chain (qwen4exp MtpConfidenceRule); this model's are not
/// calibrated yet.
using MtpConfidenceRule =
    spec::WidthPolicy::Confidence<spec::WidthPolicy::Thresholds{3, 0.3, 0.6,
                                                                0.4, 0.9}>;

/// A request's MTP state between cycles: the chain-length history (reset per
/// request) and the cycle costs measured on its session.
struct MtpChainState {
  MtpChainState(std::uint32_t limit, spec::WidthMode mode)
      : history(kMtpCosts, limit, 1, mode), costs(kMtpCosts), mode(mode) {}
  MtpLengthController history;
  MtpCycleCosts costs;
  spec::WidthMode mode;
};

struct MtpCycleOptions {
  std::size_t max_tokens{1};
  std::int32_t eos{};
  bool stop_at_eos{true};
};

/// The tokens a cycle committed (each with its logprobs when requested), or
/// a stop: the frontier row's selection is a stop token, which is not
/// committed.
struct MtpCycleResult {
  std::vector<std::int32_t> tokens;
  std::vector<std::optional<sampling::TokenLogprobs>> logprobs;
  bool stop{};
  std::optional<sampling::TokenLogprobs> terminal_logprobs;
  std::size_t drafts{}, accepted{};
};

/// The kMtpCandidates largest logits of a draft row, best first (ties:
/// lower id); logit i is token ids[i], or token i when `ids` is empty.
inline void TopMtpCandidates(std::span<const float> row,
                             std::span<const std::int32_t> ids,
                             spec::MtpCandidateLogits& out) {
  const auto n = std::min(row.size(), spec::kMtpCandidates);
  std::array<std::pair<float, sampling::TokenId>, spec::kMtpCandidates> heap;
  const auto better = [](const auto& a, const auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  std::size_t size = 0;
  for (std::size_t i = 0; i < row.size(); ++i) {
    const std::pair<float, sampling::TokenId> item{
        row[i], static_cast<sampling::TokenId>(ids.empty() ? i : ids[i])};
    if (size < n) {
      heap[size++] = item;
      std::push_heap(heap.begin(), heap.begin() + size, better);
    } else if (better(item, heap.front())) {
      std::pop_heap(heap.begin(), heap.begin() + size, better);
      heap[size - 1] = item;
      std::push_heap(heap.begin(), heap.begin() + size, better);
    }
  }
  std::sort_heap(heap.begin(), heap.begin() + size, better);
  out.size = size;
  for (std::size_t i = 0; i < size; ++i) {
    out.logits[i] = heap[i].first;
    out.ids[i] = heap[i].second;
  }
}

/// One cycle's proposal: the anchor and its drafts.
struct MtpLane {
  std::vector<std::int32_t> chain;
  std::size_t width{};
  bool stop{};  ///< the anchor is a stop: nothing to run
  std::optional<sampling::TokenLogprobs> anchor_logprobs;
  bool sampled{};
  std::optional<sampling::SamplerState> draft_sampler;
  std::uint64_t draft_rng{};
  std::vector<float> head;                 ///< the last MTP pass's logits
  std::span<const std::int32_t> head_ids;  ///< their token ids (Target)
  spec::MtpCandidateLogits candidates;
  std::int32_t draft{};
  std::vector<spec::MtpProposal> proposals;
  MtpLengthController::Pricing pricing;
};

template<class Target>
struct MtpCycleRequest {
  Target* target;
  MtpChainState* chain;
  sampling::SamplerState* sampler;
  const std::vector<float>* frontier;
  MtpCycleOptions options;
};

/// The model's work behind the shared MtpDraftProvider.
template<class Target>
class MtpCycleWork {
public:
  using Request = MtpCycleRequest<Target>;
  using Boundary = spec::MtpDraftBoundary<MtpLengthController>;
  explicit MtpCycleWork(MtpLane& lane) : lane_(&lane) {}

  static Boundary SaveBoundary(const Request& r) {
    return {r.sampler->SaveDrawState(), r.chain->history,
            r.target->mtp_position()};
  }
  static void RestoreBoundary(const Request& r, const Boundary& b) {
    r.sampler->RestoreDrawState(b.draws);
    r.chain->history = b.history;
    r.target->MtpRewind(b.position);
  }

  MtpLane* Propose(const Request& r) {
    auto& lane = *lane_;
    lane = {};
    auto& target = *r.target;
    auto& sampler = *r.sampler;
    auto& history = r.chain->history;
    const auto vocab = target.vocab();
    const auto& frontier = *r.frontier;
    if (frontier.size() != vocab)
      throw std::logic_error("Mistral 5 MTP: no frontier logits to draft from");
    // The anchor alone when the context is full: a stop still ends the
    // request, any other token fails its pass at the context check.
    const std::size_t cap = std::max<std::size_t>(
        1, std::min<std::size_t>(
               {r.options.max_tokens, target.room(), target.verify_rows()}));
    const bool sampled = sampler.config().uses_random_sampling();
    lane.pricing = spec::MtpCyclePricing(sampled, sampler.config().seed >= 0,
                                         false, 1U, r.chain->costs);
    const bool confidence =
        r.chain->mode == spec::WidthMode::kAdaptive &&
        spec::WidthPolicy::SerialCycle{
            .sampled = sampled, .explored = history.State().explored_depth != 0}
            .ConfidenceApplies();
    const auto width =
        history.VerificationRows(static_cast<unsigned>(cap), true, std::nullopt,
                                 confidence, target.position(), lane.pricing);
    const auto anchor = static_cast<std::int32_t>(sampler.Sample(frontier));
    lane.anchor_logprobs = sampling::CollectLogprobs(
        frontier, static_cast<sampling::TokenId>(anchor),
        sampler.config().logprobs, vocab);
    lane.chain = {anchor};
    lane.width = 1;
    if (Stop(r, anchor)) {
      lane.stop = true;
      return &lane;
    }
    if (width < 2)
      return &lane;
    lane.width = width;
    lane.sampled = sampled;
    // A cycle-local proposal stream: verification keeps the request's own
    // draws after this one.
    lane.draft_rng =
        sampled ? sampling::NextRandom(sampler.mutable_rng_state()) : 0;
    lane.draft_sampler = sampler.WithoutConstraint();
    lane.draft_sampler->Accept(static_cast<sampling::TokenId>(anchor));
    lane.head.resize(target.draft_rows());
    lane.head_ids = target.draft_ids();
    target.Draft(anchor, lane.head);
    Head(lane);
    MtpConfidenceRule rule;
    (void)spec::ProposeMtpChain(
        lane,
        [&]() -> MtpConfidenceRule::Decision {
          if (!confidence)
            return {true, true};
          return rule.Step(static_cast<unsigned>(lane.chain.size() - 1),
                           spec::DraftConfidence(lane.candidates, lane.draft));
        },
        [&] { Append(lane); }, [&] { return Stop(r, lane.chain.back()); },
        [] { return false; },
        [&] {
          target.Draft(lane.chain.back(), lane.head);
          Head(lane);
          return true;
        });
    return &lane;
  }

  static bool Stop(const Request& r, std::int32_t token) {
    return r.options.stop_at_eos && token == r.options.eos;
  }

private:
  /// The head's candidates and, unsampled, its draft: the best candidate
  /// under the request's penalties and offsets.
  static void Head(MtpLane& lane) {
    TopMtpCandidates(lane.head, lane.head_ids, lane.candidates);
    if (lane.sampled)
      return;
    const auto size = lane.candidates.size;
    const auto best =
        lane.draft_sampler
            ->Distribution(std::span(lane.candidates.logits).first(size),
                           std::span(lane.candidates.ids).first(size))
            .best_token();
    lane.draft = static_cast<std::int32_t>(lane.candidates.ids[best]);
  }
  static void Append(MtpLane& lane) {
    if (lane.sampled) {
      lane.proposals.push_back(spec::SampleMtpProposal(
          lane.candidates, *lane.draft_sampler, &lane.draft_rng));
      lane.draft = static_cast<std::int32_t>(lane.proposals.back().token);
    }
    lane.draft_sampler->Accept(static_cast<sampling::TokenId>(lane.draft));
    lane.chain.push_back(lane.draft);
  }

  MtpLane* lane_;
};

/// Runs one cycle on `target` from `frontier` (the logits of the target's
/// last committed row), which it replaces. `sampler` is the request's
/// working sampler: it accepts the committed tokens and keeps the draws
/// (a rejected sampled draft's residual as a deferred sample). A failure
/// before the target pass restores the request's draws, width history and
/// MTP frontier and rethrows; a failure in or after it leaves the target to
/// its own recovery.
template<class Target>
MtpCycleResult RunMtpCycle(Target& target, MtpChainState& chain,
                           std::vector<float>& frontier,
                           sampling::SamplerState& sampler,
                           const MtpCycleOptions& options) {
  using Loop = spec::VerificationLoop;
  using Work = MtpCycleWork<Target>;
  const auto started = std::chrono::steady_clock::now();
  const auto context = target.position();
  const MtpCycleRequest<Target> request{&target, &chain, &sampler, &frontier,
                                        options};
  MtpLane lane;
  spec::MtpDraftProvider<MtpCycleRequest<Target>, MtpLane, Work> provider(lane);
  const auto vocab = target.vocab();
  const auto logprobs = sampler.config().logprobs;
  const auto is_stop = [&](std::int32_t token) {
    return Work::Stop(request, token);
  };
  MtpCycleResult result;
  bool touched = false;
  std::vector<float> rows;
  const auto verify = [&](MtpLane& l) {
    const auto anchor = l.chain.front();
    if (l.stop) {
      result.stop = true;
      result.terminal_logprobs = std::move(l.anchor_logprobs);
      return true;
    }
    touched = true;
    const auto k = l.chain.size();
    const auto position = target.position();
    if (k == 1) {
      target.Advance(anchor, frontier);
      result.tokens = {anchor};
      result.logprobs.push_back(std::move(l.anchor_logprobs));
      // A chain the confidence rule cut back to its anchor was still a
      // speculative cycle.
      if (l.draft_sampler)
        chain.history.Observe(0, 0, position, l.pricing);
      else
        chain.history.ObserveArToken();
      return true;
    }
    rows.resize(k * vocab);
    target.Verify(l.chain, rows);
    const auto row = [&](std::size_t i) {
      return std::span<const float>(rows).subspan(i * vocab, vocab);
    };
    // A failure between the pass and its commit leaves recorded state the
    // session cannot keep: it starts over.
    struct Abandon {
      Target* target;
      bool armed{true};
      ~Abandon() {
        // The pending exception is the one to report; a target that cannot
        // reset fails its next pass on its own checks.
        if (armed)
          try {
            target->Reset();
          } catch (...) {
          }
      }
    } abandon{&target};
    sampler.Accept(static_cast<sampling::TokenId>(anchor));
    const auto prefix = Loop::ResolvePrepared(
        std::span<const std::int32_t>(l.chain).subspan(1),
        [&](std::size_t i, std::int32_t draft) -> Loop::TargetRow {
          if (l.sampled) {
            const auto v =
                spec::VerifyMtpProposal(row(i), l.proposals[i], sampler);
            const auto token = static_cast<std::int32_t>(v.token);
            return {v.token, is_stop(token) ? Loop::RowKind::kStop
                             : v.accepted   ? Loop::RowKind::kTarget
                                            : Loop::RowKind::kResidual};
          }
          return spec::SelectDeferredTarget(
              row(i), static_cast<sampling::TokenId>(draft), sampler, is_stop);
        },
        [&](std::size_t, std::int32_t token) {
          sampler.Accept(static_cast<sampling::TokenId>(token));
        });
    const auto keep = static_cast<std::uint32_t>(prefix.CommittedInputs());
    target.Commit(keep);
    abandon.armed = false;
    frontier.assign(row(keep - 1).begin(), row(keep - 1).end());
    result.tokens.assign(l.chain.begin(), l.chain.begin() + keep);
    result.logprobs.push_back(std::move(l.anchor_logprobs));
    for (std::uint32_t i = 1; i < keep; ++i)
      result.logprobs.push_back(sampling::CollectLogprobs(
          row(i - 1), static_cast<sampling::TokenId>(l.chain[i]), logprobs,
          vocab));
    const auto drafts = k - 1, accepted = std::size_t{keep} - 1;
    result.drafts = drafts;
    result.accepted = accepted;
    if (prefix.frontier && prefix.frontier->kind == Loop::RowKind::kStop) {
      result.stop = true;
      result.terminal_logprobs = sampling::CollectLogprobs(
          row(keep - 1), prefix.frontier->token, logprobs, vocab);
    }
    if (prefix.frontier && prefix.frontier->kind == Loop::RowKind::kResidual)
      sampler.DeferSample(prefix.frontier->token);
    // A target stop ends the request: the proposals after it are unjudged.
    chain.history.Observe(accepted,
                          result.stop || accepted == drafts ? accepted : drafts,
                          position, l.pricing);
    return true;
  };
  (void)Loop::RunPrepared(provider, request, verify, [&] { return !touched; });
  const std::chrono::duration<float, std::milli> took =
      std::chrono::steady_clock::now() - started;
  const spec::MtpCycleLane sample{
      .completed = touched,
      .mtp = true,
      .drafts = static_cast<std::uint32_t>(result.drafts),
      .kind = lane.pricing.kind};
  // Sessions run their cycles one at a time and each times its own: no
  // other request's work falls inside this measurement.
  if (const auto cell =
          spec::MtpCycleMeasures(std::span(&sample, 1), std::nullopt, false))
    chain.costs.Observe(1, context, cell->drafts, took.count(), cell->kind);
  else
    chain.costs.SkipCycle();
  return result;
}

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_MTP_CYCLE_HPP_
