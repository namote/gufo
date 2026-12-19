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
#include <exception>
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
// 0, 4096 and 32768 for one session and for cohorts of 2/4/6/8 sessions in
// one target pass (RunMtpCycles: each session drafts its own chain, one pass
// verifies every chain). Median whole cycles of greedy serving with
// --draft-policy fixed --draft-tokens 1..7 (width 1: the AR step) on
// gfx1151, KNOWHOW "MTP draft vocabulary" (C1) and "Mistral 5 cohort cycle
// costs" (C2-C8), 2026-12-19. Rows at 0 and 4096 were measured near 250 and
// 3.4k positions; at 32768 C1 and C2 extrapolate the 3.4k and 25k cells, C4
// and C8 add N/2 times C2's long-context increment to their 3.4k cells (AR
// measured), and C6 is the mean of C4 and C8. A draft costs each session one
// MTP pass (~4.5-5 ms) beside its verification row, so it costs more of a
// cohort cycle than of a single one (C1 +18 %, C2 +30 %, C8 +63 % for the
// first draft).
inline constexpr float kMtpCycleMilliseconds[3][5][8] = {
    {
        {27.9F, 33.0F, 37.9F, 42.1F, 46.6F, 50.8F, 55.1F, 59.0F},
        {32.2F, 42.0F, 51.2F, 60.1F, 69.3F, 77.7F, 84.6F, 90.5F},
        {41.3F, 62.8F, 81.3F, 95.8F, 111.6F, 125.8F, 138.8F, 150.7F},
        {50.8F, 80.5F, 105.6F, 126.0F, 155.4F, 177.7F, 197.0F, 212.1F},
        {60.4F, 98.2F, 130.0F, 156.3F, 199.3F, 229.6F, 255.2F, 273.5F},
    },
    {
        {28.7F, 33.8F, 39.1F, 43.4F, 46.7F, 50.9F, 55.2F, 59.2F},
        {33.8F, 43.8F, 52.5F, 60.9F, 70.0F, 78.7F, 86.1F, 92.3F},
        {43.5F, 62.4F, 81.5F, 95.2F, 109.9F, 124.0F, 137.5F, 149.7F},
        {52.8F, 80.3F, 106.2F, 127.4F, 153.0F, 173.4F, 196.7F, 212.5F},
        {62.1F, 98.2F, 130.9F, 159.6F, 196.0F, 222.8F, 255.8F, 275.3F},
    },
    {
        {29.9F, 35.6F, 40.9F, 45.2F, 47.5F, 51.3F, 55.9F, 60.0F},
        {36.5F, 46.4F, 55.3F, 64.4F, 71.2F, 80.1F, 87.7F, 95.2F},
        {48.4F, 67.6F, 87.1F, 102.2F, 112.3F, 126.8F, 140.7F, 155.5F},
        {60.2F, 88.1F, 114.6F, 137.9F, 156.6F, 177.6F, 201.5F, 221.2F},
        {71.9F, 108.6F, 142.1F, 173.6F, 200.8F, 228.4F, 262.2F, 286.9F},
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
using MtpConfidenceRule =
    spec::WidthPolicy::CostConfidence<MtpCycleCosts::Prices>;

/// What a loaded model learns from its cycles, kept across requests: the
/// cycle costs measured on this server and the calibration of the draft
/// head's confidence.
struct MtpMeasures {
  MtpCycleCosts costs{kMtpCosts};
  spec::WidthPolicy::ConfidenceCalibration calibration;
};

/// A request's MTP state between cycles: the chain-length history (reset per
/// request) and the model's measures it prices and calibrates by.
struct MtpChainState {
  MtpChainState(std::uint32_t limit, spec::WidthMode mode,
                MtpMeasures& measures)
      : history(kMtpCosts, limit, 1, mode), measures(&measures), mode(mode) {}
  MtpLengthController history;
  MtpMeasures* measures;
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
  /// The confidence of each draft in the chain (DraftConfidence).
  std::vector<double> confidence;
  /// The confidence rule dropped a computed draft: the cycle paid a draft
  /// pass its width does not price, so it measures no cost.
  bool dropped{};
};

template<class Target>
struct MtpCycleRequest {
  Target* target;
  MtpChainState* chain;
  sampling::SamplerState* sampler;
  const std::vector<float>* frontier;
  MtpCycleOptions options;
  /// Requests whose cycles share this one's target pass.
  std::uint32_t occupancy{1};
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
    lane.pricing =
        spec::MtpCyclePricing(sampled, sampler.config().seed >= 0, false,
                              r.occupancy, r.chain->measures->costs);
    // Each request drafts its own chain, also in a cohort pass, so the
    // confidence rule judges its drafts at the cohort's prices
    // (lane.pricing): the cycle is serial for the rule.
    const bool confidence = r.chain->mode == spec::WidthMode::kAdaptive &&
                            spec::WidthPolicy::SerialCycle{
                                .sampled = sampled,
                                .occupancy = 1,
                                .explored = history.State().explored_depth != 0}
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
    const auto prices = history.Prices(target.position(), lane.pricing);
    MtpConfidenceRule rule{&prices, &r.chain->measures->calibration};
    (void)spec::ProposeMtpChain(
        lane,
        [&]() -> spec::WidthPolicy::ChainStep {
          // Every draft's confidence calibrates the rule, applied or not.
          const auto p =
              lane.sampled ? -1.0
                           : spec::DraftConfidence(lane.candidates, lane.draft);
          const auto step =
              confidence
                  ? rule.Step(static_cast<unsigned>(lane.chain.size() - 1), p)
                  : spec::WidthPolicy::ChainStep{true, true};
          if (step.keep)
            lane.confidence.push_back(p);
          else
            lane.dropped = true;
          return step;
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

/// One request's cycle in RunMtpCycles: its target, width history,
/// frontier logits (replaced) and working sampler, and its outcome.
template<class Target>
struct MtpCycleTask {
  Target* target;
  MtpChainState* chain;
  std::vector<float>* frontier;
  sampling::SamplerState* sampler;
  MtpCycleOptions options;
  MtpCycleResult result;
  std::exception_ptr failure;
};

/// One request's rows of a cycle's target pass: a decode row (Advance) or,
/// with `verify`, the anchor and drafts (Verify, then Commit); `logits`
/// receives one row per token.
template<class Target>
struct MtpPassRows {
  Target* target;
  std::span<const std::int32_t> tokens;
  std::span<float> logits;
  bool verify;
};

/// Runs one cycle for each task, every request's target rows in one pass:
/// `pass(std::span<const MtpPassRows<Target>>)` runs them (several
/// requests' rows in one batched pass, or each on its own target). Each
/// task proposes from its frontier (the logits of its target's last
/// committed row), which the cycle replaces; its sampler is the request's
/// working sampler: it accepts the committed tokens and keeps the draws (a
/// rejected sampled draft's residual as a deferred sample). A task that
/// fails before the pass restores its draws, width history and MTP
/// frontier; a failed pass fails every task in it, whose targets recover on
/// their own; a failure after it resets that task's target. Failures go to
/// the task's `failure`.
template<class Target, class Pass>
void RunMtpCycles(std::span<MtpCycleTask<Target>> tasks, Pass&& pass) {
  using Loop = spec::VerificationLoop;
  using Work = MtpCycleWork<Target>;
  const auto started = std::chrono::steady_clock::now();
  const auto occupancy = static_cast<std::uint32_t>(tasks.size());
  std::vector<MtpLane> lanes(tasks.size());
  std::vector<MtpCycleRequest<Target>> requests;
  requests.reserve(tasks.size());
  std::vector<std::uint32_t> contexts;
  for (auto& t : tasks) {
    requests.push_back(
        {t.target, t.chain, t.sampler, t.frontier, t.options, occupancy});
    contexts.push_back(t.target->position());
  }
  // Proposals: each request drafts its chain on its own target.
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    spec::MtpDraftProvider<MtpCycleRequest<Target>, MtpLane, Work> provider(
        lanes[i]);
    const auto boundary = provider.Snapshot(requests[i]);
    try {
      (void)provider.ProposeForRequest(requests[i]);
    } catch (...) {
      provider.RestoreSnapshot(requests[i], boundary);
      tasks[i].failure = std::current_exception();
    }
  }
  // The target pass over every proposing request's rows.
  std::vector<std::vector<float>> rows(tasks.size());
  std::vector<MtpPassRows<Target>> run;
  std::vector<std::size_t> in_pass;
  for (std::size_t i = 0; i < tasks.size(); ++i) {
    auto& l = lanes[i];
    if (tasks[i].failure)
      continue;
    if (l.stop) {
      tasks[i].result.stop = true;
      tasks[i].result.terminal_logprobs = std::move(l.anchor_logprobs);
      continue;
    }
    rows[i].resize(l.chain.size() * std::size_t{tasks[i].target->vocab()});
    run.push_back({tasks[i].target, l.chain, rows[i], l.chain.size() > 1});
    in_pass.push_back(i);
  }
  bool passed = false;
  if (!run.empty()) {
    try {
      pass(std::span<const MtpPassRows<Target>>(run));
      passed = true;
    } catch (...) {
      for (const auto i : in_pass)
        tasks[i].failure = std::current_exception();
    }
  }
  std::vector<spec::MtpCycleLane> samples;
  for (const auto i : passed ? in_pass : std::vector<std::size_t>{}) {
    auto& task = tasks[i];
    auto& l = lanes[i];
    auto& target = *task.target;
    auto& chain = *task.chain;
    auto& sampler = *task.sampler;
    auto& result = task.result;
    auto& frontier = *task.frontier;
    const auto vocab = target.vocab();
    const auto logprobs = sampler.config().logprobs;
    const auto is_stop = [&](std::int32_t token) {
      return Work::Stop(requests[i], token);
    };
    const auto anchor = l.chain.front();
    const auto k = l.chain.size();
    const auto position = contexts[i];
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
    try {
      if (k == 1) {
        frontier.assign(rows[i].begin(), rows[i].end());
        result.tokens = {anchor};
        result.logprobs.push_back(std::move(l.anchor_logprobs));
        // A chain the confidence rule cut back to its anchor was still a
        // speculative cycle.
        if (l.draft_sampler)
          chain.history.Observe(0, 0, position, l.pricing);
        else
          chain.history.ObserveArToken();
      } else {
        const auto row = [&](std::size_t r) {
          return std::span<const float>(rows[i]).subspan(r * vocab, vocab);
        };
        sampler.Accept(static_cast<sampling::TokenId>(anchor));
        const auto prefix = Loop::ResolvePrepared(
            std::span<const std::int32_t>(l.chain).subspan(1),
            [&](std::size_t r, std::int32_t draft) -> Loop::TargetRow {
              if (l.sampled) {
                const auto v =
                    spec::VerifyMtpProposal(row(r), l.proposals[r], sampler);
                const auto token = static_cast<std::int32_t>(v.token);
                return {v.token, is_stop(token) ? Loop::RowKind::kStop
                                 : v.accepted   ? Loop::RowKind::kTarget
                                                : Loop::RowKind::kResidual};
              }
              return spec::SelectDeferredTarget(
                  row(r), static_cast<sampling::TokenId>(draft), sampler,
                  is_stop);
            },
            [&](std::size_t, std::int32_t token) {
              sampler.Accept(static_cast<sampling::TokenId>(token));
            });
        const auto keep = static_cast<std::uint32_t>(prefix.CommittedInputs());
        target.Commit(keep);
        frontier.assign(row(keep - 1).begin(), row(keep - 1).end());
        result.tokens.assign(l.chain.begin(), l.chain.begin() + keep);
        result.logprobs.push_back(std::move(l.anchor_logprobs));
        for (std::uint32_t r = 1; r < keep; ++r)
          result.logprobs.push_back(sampling::CollectLogprobs(
              row(r - 1), static_cast<sampling::TokenId>(l.chain[r]), logprobs,
              vocab));
        const auto drafts = k - 1, accepted = std::size_t{keep} - 1;
        result.drafts = drafts;
        result.accepted = accepted;
        if (prefix.frontier && prefix.frontier->kind == Loop::RowKind::kStop) {
          result.stop = true;
          result.terminal_logprobs = sampling::CollectLogprobs(
              row(keep - 1), prefix.frontier->token, logprobs, vocab);
        }
        if (prefix.frontier &&
            prefix.frontier->kind == Loop::RowKind::kResidual)
          sampler.DeferSample(prefix.frontier->token);
        // A target stop ends the request: the proposals after it are
        // unjudged.
        const auto judged =
            result.stop || accepted == drafts ? accepted : drafts;
        chain.history.Observe(accepted, judged, position, l.pricing);
        // Sampled proposals are judged by their own draws, not by the
        // head's greedy confidence.
        if (!l.sampled && l.confidence.size() == drafts)
          for (std::size_t d = 0; d < std::min(judged, accepted + 1); ++d)
            chain.measures->calibration.Observe(l.confidence[d], d < accepted);
      }
      abandon.armed = false;
      samples.push_back({.completed = !l.dropped,
                         .mtp = true,
                         .drafts = static_cast<std::uint32_t>(result.drafts),
                         .kind = l.pricing.kind});
    } catch (...) {
      if (k == 1)
        abandon.armed = false;
      task.failure = std::current_exception();
      samples.push_back({});
    }
  }
  if (tasks.empty())
    return;
  // The pass measures a cohort cycle when every task ran the same width in
  // it (MtpCycleMeasures); each lane's draft passes fall inside the cycle.
  auto& costs = tasks.front().chain->measures->costs;
  const std::chrono::duration<float, std::milli> took =
      std::chrono::steady_clock::now() - started;
  const bool whole = samples.size() == tasks.size();
  if (const auto cell =
          whole ? spec::MtpCycleMeasures(samples, std::nullopt, false)
                : std::nullopt)
    costs.Observe(occupancy, contexts.front(), cell->drafts, took.count(),
                  cell->kind);
  else
    costs.SkipCycle();
}

/// One cycle on one target: RunMtpCycles of one task, its pass on the
/// target itself. Rethrows the task's failure.
template<class Target>
MtpCycleResult RunMtpCycle(Target& target, MtpChainState& chain,
                           std::vector<float>& frontier,
                           sampling::SamplerState& sampler,
                           const MtpCycleOptions& options) {
  MtpCycleTask<Target> task{&target, &chain, &frontier, &sampler,
                            options, {},     {}};
  RunMtpCycles<Target>(std::span(&task, 1),
                       [](std::span<const MtpPassRows<Target>> rows) {
                         for (const auto& r : rows) {
                           if (r.verify)
                             r.target->Verify(r.tokens, r.logits);
                           else
                             r.target->Advance(r.tokens.front(), r.logits);
                         }
                       });
  if (task.failure)
    std::rethrow_exception(task.failure);
  return std::move(task.result);
}

}  // namespace gufo::models::mistral5

#endif  // GUFO_MODELS_MISTRAL5_MTP_CYCLE_HPP_
