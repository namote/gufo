#ifndef GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_
#define GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <utility>

#include "src/core/speculative/sampling.hpp"

namespace gufo::core::speculative {

inline constexpr std::uint32_t kDefaultDraftTokens = 7;
enum class WidthMode : std::uint32_t { kFixed, kAdaptive };

[[nodiscard]] inline WidthMode ParseWidthMode(std::string_view value) {
  if (value == "fixed")
    return WidthMode::kFixed;
  if (value.empty() || value == "adaptive")
    return WidthMode::kAdaptive;
  throw std::invalid_argument("draft policy must be fixed or adaptive");
}

[[nodiscard]] inline std::string_view WidthModeName(WidthMode policy) {
  return policy == WidthMode::kFixed ? "fixed" : "adaptive";
}

// Score is evaluated once per feasible width, in increasing order. Profiles
// provide measured costs and conditional survival, including the anchor.
struct WidthPolicy {
  template<class Count, class Score>
  static Count Choose(WidthMode mode, Count first, Count last, Score score,
                      double improvement = 1.0) {
    if (mode == WidthMode::kFixed || first >= last)
      return last;
    Count best = first;
    auto rate = score(first);
    for (Count width = first; width != last;) {
      const auto next = score(++width);
      if (next > rate * improvement) {
        best = width;
        rate = next;
      }
    }
    return best;
  }

  // Wide lookup is eligible after a complete copy. Probe twice at the
  // current width before doubling; a rejection restores the ordinary rows.
  struct CopyWindow {
    unsigned rows{}, streak{};
    unsigned Rows(unsigned minimum) const { return std::max(rows, minimum); }
    void Observe(unsigned verified, bool full, bool copy_only, unsigned minimum,
                 unsigned capacity) {
      const unsigned current = Rows(minimum);
      if (!full) {
        *this = {};
      } else if (copy_only && verified >= current && ++streak >= 2) {
        rows =
            current + std::min(current, std::max(capacity, current) - current);
        streak = 0;
      }
    }
  };
  static std::size_t MixedCopyRows(std::size_t planned, std::size_t capacity) {
    return std::max(planned + 1, (capacity + 1) / 2);
  }
  // Score each prefix using cumulative survival and verify cost.
  template<class Calibration, class Costs>
  static int Prefix(const float* p, int n, const Calibration& cal,
                    const Costs& cost, double draft_ms = -1,
                    WidthMode mode = WidthMode::kAdaptive) {
    if (draft_ms < 0)
      draft_ms = cost.Draft(n);
    double survive = 1, expect = 1;
    return Choose(mode, 0, std::min(n, Costs::kMaxRows - 1), [&](int w) {
      if (w) {
        survive *= cal.Estimate(p[w - 1]);
        expect += survive;
      }
      return expect / (draft_ms + cost.Verify(w + 1));
    });
  }

  template<class Calibration, class Costs>
  static bool PaysForNextRow(std::span<const float> probabilities,
                             const Calibration& calibration, const Costs& cost,
                             int sessions,
                             WidthMode mode = WidthMode::kAdaptive) {
    if (mode == WidthMode::kFixed)
      return true;
    double survival = 1;
    for (float p : probabilities)
      survival *= calibration.Estimate(p);
    const int end = sessions + static_cast<int>(probabilities.size());
    return survival * (cost.Verify(sessions) / sessions) >
           cost.Verify(std::min(end, Costs::kMaxRows)) -
               cost.Verify(std::min(end - 1, Costs::kMaxRows));
  }

  // Add the most likely surviving row across lanes, keeping the best total.
  template<class Calibration, class Costs>
  static void AllocateRows(int sessions, const float* const* p, const int* n,
                           const Calibration* const* cal, const Costs& cost,
                           double draft_ms, int* w,
                           WidthMode mode = WidthMode::kAdaptive) {
    double survive[Costs::kMaxRows] = {};
    int at[Costs::kMaxRows] = {};
    for (int i = 0; i < sessions; ++i) {
      survive[i] = 1;
      w[i] = 0;
    }
    int rows = sessions;
    double expect = sessions;
    int order[Costs::kMaxRows] = {};  // the session each added row took
    int cap = sessions;
    for (int i = 0; i < sessions; ++i)
      cap += n[i];
    const int best_rows =
        Choose(WidthMode::kAdaptive, sessions, std::min(cap, Costs::kMaxRows),
               [&](int count) {
                 if (count == sessions)
                   return mode == WidthMode::kFixed
                              ? double(count)
                              : expect / (draft_ms + cost.Verify(count));
                 int pick = -1;
                 double gain = 0;
                 for (int i = 0; i < sessions; ++i) {
                   if (at[i] >= n[i])
                     continue;
                   const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
                   if (pick < 0 || g > gain) {
                     pick = i;
                     gain = g;
                   }
                 }
                 survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
                 ++at[pick];
                 order[rows] = pick;
                 ++rows;
                 expect += gain;
                 return mode == WidthMode::kFixed
                            ? double(rows)
                            : expect / (draft_ms + cost.Verify(rows));
               });
    for (int r = sessions; r < best_rows; ++r)
      ++w[order[r]];
  }

  template<class Costs>
  class BlockHistory {
  public:
    static constexpr std::uint32_t kMeasuredDepths = Costs::kMeasuredDepths;

    BlockHistory(WidthMode policy, std::uint32_t limit, bool q8_target = false)
        : policy_(policy), limit_(std::max(1U, limit)), q8_target_(q8_target) {
      Reset();
    }

    [[nodiscard]] std::uint32_t Choose(
        std::uint32_t budget, std::uint32_t position = 0,
        std::size_t greedy_batch_size = 1) const noexcept {
      const auto cap = std::min(budget, limit_);
      if (policy_ == WidthMode::kFixed || cap == 0)
        return cap;
      if (cap > kMeasuredDepths && last_full_width_ >= kMeasuredDepths)
        return cap;
      // cost beyond the measured depths must not shorten a saturated block.
      if (greedy_batch_size >= 5 &&
          greedy_batch_size <= Costs::kMeasuredCohort &&
          mean_ == static_cast<float>(limit_))
        return cap;

      // Full acceptance is censored at the cap.
      const float probability =
          mean_ == static_cast<float>(limit_) ? 1.0F : mean_ / (mean_ + 1.0F);
      float survival = 1.0F;
      float expected_tokens = 1.0F;

      return WidthPolicy::Choose(
          policy_, 1U, std::min(cap, kMeasuredDepths), [&](unsigned length) {
            survival *= probability;
            expected_tokens += survival;
            const auto cost =
                Costs::Cycle(q8_target_, greedy_batch_size, position, length);
            return expected_tokens / cost;
          });
    }

    // target cost depends on the total row count: mixing individually cheap
    // widths can require two expensive projection launches. Keep each history
    // private, sum its expected tokens and choose one physical batch shape.
    [[nodiscard]] static std::optional<std::uint32_t> ChooseGreedyBatch(
        std::span<const BlockHistory* const> controllers,
        std::span<const std::uint32_t> budgets,
        std::span<const std::uint32_t> positions) noexcept {
      const auto users = controllers.size();
      if (budgets.size() != users || positions.size() != users)
        return std::nullopt;
      const auto prices = Costs::Batch(users);
      if (!prices.rates || users > Costs::kMeasuredCohort)
        return std::nullopt;
      std::uint32_t cap = budgets.front();
      std::array<double, Costs::kMeasuredCohort> probabilities{};
      double attention_cost_scale = 0.0;
      bool full_tile = true;
      bool neutral_or_full = users % 2 != 0;
      std::size_t full_histories = 0;
      for (std::size_t index = 0; index < controllers.size(); ++index) {
        const auto* controller = controllers[index];
        if (controller == nullptr || !controller->q8_target_ ||
            controller->policy_ != WidthMode::kAdaptive)
          return std::nullopt;
        cap = std::min(cap, std::min(budgets[index], controller->limit_));
        const double mean = controller->mean_;
        probabilities[index] =
            mean == controller->limit_ ? 1.0 : mean / (mean + 1.0);
        attention_cost_scale +=
            static_cast<double>(
                positions[index] > 2048 ? positions[index] - 2048 : 0) /
            30720.0 * 100.0 / prices.base_ms;
        full_tile &= controller->last_full_width_ >= prices.probe;
        const bool full_history = controller->last_full_width_ >= 3;
        // A single accepted short block is too weak to carry new peers into a
        // full probe. Two such blocks raise a neutral estimate from 3 to 4.5.
        full_histories += full_history && mean >= 4.5;
        neutral_or_full &=
            full_history ||
            (controller->last_full_width_ == 0 &&
             mean == std::min(3.0F, static_cast<float>(controller->limit_)));
      }
      if (cap == 0)
        return std::nullopt;
      // Probe wider when the cohort can fill a common tile.
      if (full_tile || (neutral_or_full && full_histories >= 2))
        return cap;
      std::array<double, Costs::kMeasuredCohort> survival{};
      survival.fill(1.0);
      double expected_tokens = static_cast<double>(users);
      return WidthPolicy::Choose(
          WidthMode::kAdaptive, 1U, std::min(cap, kMeasuredDepths),
          [&](unsigned length) {
            for (std::size_t index = 0; index < controllers.size(); ++index) {
              survival[index] *= probabilities[index];
              expected_tokens += survival[index];
            }
            const auto cost = prices.Cost(length, attention_cost_scale);
            return expected_tokens / cost;
          });
    }

    void Observe(std::size_t accepted, std::size_t drafted) noexcept {
      if (policy_ == WidthMode::kFixed || drafted == 0)
        return;
      drafted = std::min<std::size_t>(drafted, limit_);
      accepted = std::min(accepted, drafted);
      last_full_width_ =
          accepted == drafted ? static_cast<std::uint32_t>(drafted) : 0U;
      // Weight censored observations by their number of accepted tokens.
      mean_ = accepted == drafted
                  ? std::min(mean_ + 0.25F * static_cast<float>(accepted),
                             static_cast<float>(limit_))
                  : 0.75F * mean_ + 0.25F * static_cast<float>(accepted);
    }

    void Reset() noexcept {
      mean_ = std::min(3.0F, static_cast<float>(limit_));
      last_full_width_ = 0;
    }
    [[nodiscard]] float State() const noexcept { return mean_; }
    [[nodiscard]] std::uint32_t LastFullWidth() const noexcept {
      return last_full_width_;
    }
    void Restore(float mean, std::uint32_t last_full_width = 0) {
      if (!std::isfinite(mean) || mean < 0.0F ||
          mean > static_cast<float>(limit_) || last_full_width > limit_)
        throw std::invalid_argument("block acceptance state is invalid");
      mean_ = mean;
      last_full_width_ = last_full_width;
    }

  private:
    WidthMode policy_;
    std::uint32_t limit_;
    bool q8_target_;
    float mean_{0.0F};
    std::uint32_t last_full_width_{0};
  };

  /// What a draft cycle verifies with. Greedy and sampled verification move
  /// different data, and the sampled subset head is a smaller projection, so
  /// each prices and measures separately.
  enum class CycleKind : std::uint8_t { kGreedy, kSampled, kSampledSubset };
  static constexpr std::size_t kCycleKinds = 3;

  /// Milliseconds per draft cycle measured on this server, over the
  /// provider's static table (the prior). A cell is one occupancy, context
  /// bin and cycle kind; a width in it is measured after two usable samples,
  /// since the first can include allocation or graph capture. An unmeasured
  /// width is the prior scaled by the cell's measured plain cost, or by its
  /// cheapest measured width when no plain cycle was measured (a chain that
  /// never backs off to AR). A width not sampled for kStaleCycles cycles of
  /// its cell is unmeasured again: a width the policy left after a slow
  /// sample is otherwise never repeated, so never re-measured.
  template<class Costs, unsigned Depths>
  class CycleCosts {
  public:
    using Prices = decltype(std::declval<const Costs&>()(0U, 0U, false));
    static_assert(std::tuple_size_v<Prices> >= Depths + 1,
                  "the cost table must price every width up to Depths");
    static constexpr std::uint64_t kStaleCycles = 512;
    struct Cell {
      std::array<float, Depths + 1> ms{};
      std::array<unsigned, Depths + 1> samples{};
      std::array<std::uint64_t, Depths + 1> sampled_at{};
      std::uint64_t cycles{0};
      std::uint32_t last_drafts{0};
      [[nodiscard]] bool Measured(unsigned width) const noexcept {
        return samples[width] >= 2 && !Stale(width);
      }
      [[nodiscard]] bool Stale(unsigned width) const noexcept {
        return cycles - sampled_at[width] > kStaleCycles;
      }
    };

    explicit CycleCosts(const Costs& prior) noexcept : prior_(&prior) {}

    [[nodiscard]] const Costs& Table() const noexcept { return *prior_; }

    /// The static table alone: a pure function of its arguments.
    [[nodiscard]] static Prices Prior(const Costs& table, std::size_t occupancy,
                                      std::uint32_t context,
                                      CycleKind kind) noexcept {
      return table(context, static_cast<unsigned>(occupancy),
                   kind == CycleKind::kSampledSubset);
    }

    [[nodiscard]] Prices Price(std::size_t occupancy, std::uint32_t context,
                               CycleKind kind) const noexcept {
      auto prices = Prior(*prior_, occupancy, context, kind);
      if (occupancy == 0 || occupancy > Costs::kMeasuredCohort)
        return prices;
      const auto& cell = At(occupancy, context, kind);
      unsigned anchor = 0;
      while (anchor <= Depths && !cell.Measured(anchor))
        ++anchor;
      const float scale =
          anchor <= Depths ? cell.ms[anchor] / prices[anchor] : 1.0F;
      for (unsigned width = 0; width <= Depths; ++width)
        prices[width] =
            cell.Measured(width) ? cell.ms[width] : prices[width] * scale;
      return prices;
    }

    /// `occupancy` must be 1..Costs::kMeasuredCohort.
    [[nodiscard]] const Cell& At(std::size_t occupancy, std::uint32_t context,
                                 CycleKind kind) const noexcept {
      return cells_[static_cast<std::size_t>(kind)][occupancy - 1]
                   [ContextBin(context)];
    }

    /// The last two observed cycles ran this cohort, so the next one can
    /// measure a width it repeats.
    [[nodiscard]] bool Stable(std::size_t occupancy, std::uint32_t context,
                              CycleKind kind) const noexcept {
      return last_occupancy_ == occupancy &&
             last_context_bin_ == ContextBin(context) && last_kind_ == kind &&
             stable_cycles_ >= 2;
    }

    /// A cycle that measures no neural width (a prompt-lookup copy, mixed
    /// widths in one pass, a pass outside any cohort). Neither it nor the
    /// following catch-up is a sample.
    void SkipCycle() noexcept {
      last_occupancy_ = 0;
      stable_cycles_ = 0;
    }

    void Observe(std::size_t occupancy, std::uint32_t context,
                 std::uint32_t drafts, float ms,
                 CycleKind kind = CycleKind::kGreedy) noexcept {
      if (occupancy == 0 || occupancy > Costs::kMeasuredCohort ||
          drafts > Depths || !std::isfinite(ms) || ms <= 0)
        return;
      const auto bin = ContextBin(context);
      const bool same_cohort = last_occupancy_ == occupancy &&
                               last_context_bin_ == bin && last_kind_ == kind;
      stable_cycles_ = same_cohort ? std::min(stable_cycles_ + 1, 1000000U) : 1;
      last_occupancy_ = occupancy;
      last_context_bin_ = bin;
      last_kind_ = kind;
      auto& cell = cells_[static_cast<std::size_t>(kind)][occupancy - 1][bin];
      // Catch-up belongs to the preceding chain. A transition from seven
      // proposals to three still replays the longer chain, so it cannot
      // measure the steady cost of three proposals (or of plain decoding).
      if (!same_cohort || drafts != cell.last_drafts) {
        cell.last_drafts = drafts;
        ++cell.cycles;
        return;
      }
      auto& count = cell.samples[drafts];
      auto& estimate = cell.ms[drafts];
      // A stale estimate restarts like a new width.
      if (cell.Stale(drafts))
        count = 0;
      // Drop first-use graph/allocation cost once a warmed sample arrives.
      if (count < 2)
        estimate = ms;
      else
        estimate += 0.25F * (ms - estimate);
      count = std::min(count + 1, 1000000U);
      cell.sampled_at[drafts] = ++cell.cycles;
    }

  private:
    static unsigned ContextBin(std::uint32_t context) noexcept {
      unsigned bin = 0;
      for (unsigned bound = 4096; context >= bound && bin < 7; bound *= 2)
        ++bin;
      return bin;
    }
    const Costs* prior_;
    std::array<std::array<std::array<Cell, 8>, Costs::kMeasuredCohort>,
               kCycleKinds>
        cells_{};
    std::size_t last_occupancy_{0};
    unsigned last_context_bin_{0};
    CycleKind last_kind_{CycleKind::kGreedy};
    unsigned stable_cycles_{0};
  };

  /// How a chain prices its widths. `measured` is null when the widths must
  /// replay (a seeded sampled request): the chain then reads only the static
  /// table at `concurrency`, never a timing. `concurrency` 0 is the
  /// configured session count.
  template<class Costs, unsigned Depths>
  struct ChainPricing {
    std::uint32_t concurrency{0};
    CycleKind kind{CycleKind::kGreedy};
    const CycleCosts<Costs, Depths>* measured{nullptr};
  };

  template<unsigned Depths>
  struct PrefixEvidence {
    std::array<float, Depths> successes;
    std::array<float, Depths> failures;
    std::uint32_t retry_tokens{0};
    std::uint32_t probe_depth{0};
    std::uint32_t explored_depth{0};
    std::uint32_t probe_delay{0};
    std::uint32_t failed_depths{0};
  };

  // Length depends on committed acceptance history and on the cost the
  // pricing names: the static table alone, or this server's measured cycle
  // costs over it. Only the first rejected draft is an observed failure; its
  // unverified tail and a fully accepted, budget-limited chain are censored
  // observations.
  template<class Costs, unsigned Depths>
  class ChainHistory {
  public:
    using Pricing = ChainPricing<Costs, Depths>;
    /// `costs` is the provider’s static cycle-cost table.
    ChainHistory(const Costs& costs, std::uint32_t limit,
                 std::uint32_t concurrency = 1,
                 WidthMode mode = WidthMode::kAdaptive)
        : mode_(mode),
          costs_(&costs),
          limit_(std::max(1U, limit)),
          concurrency_(std::clamp(concurrency, 1U, Costs::kMeasuredCohort)) {
      Reset();
    }

    [[nodiscard]] std::uint32_t Choose(std::uint32_t budget,
                                       std::uint32_t context = 0,
                                       Pricing pricing = {}) const noexcept {
      const auto cap = std::min(budget, limit_);
      if (mode_ == WidthMode::kFixed)
        return cap;
      if (cap == 0 || state_.retry_tokens != 0) {
        return 0;
      }
      // The first cycle has no measured head cost.
      if (pricing.kind == CycleKind::kSampledSubset &&
          state_.explored_depth == 0)
        pricing.kind = CycleKind::kSampled;
      // After a bounded AR interval, try one proposal to detect recovery.
      return std::min(cap, std::max({1U, BestLength(cap, context, pricing),
                                     state_.probe_depth}));
    }

    unsigned VerificationRows(unsigned cap, bool enabled,
                              std::optional<unsigned> joint, bool confidence,
                              unsigned pos, Pricing pricing = {}) const {
      if (!enabled || cap < 2)
        return cap;
      if (joint)
        return 1 + std::min(*joint, cap - 1);
      const auto length = Choose(cap - 1, pos, pricing);
      return 1 + (confidence && length ? std::min(cap - 1, limit_) : length);
    }

    [[nodiscard]] float ExpectedTokens(std::uint32_t drafts) const noexcept {
      float expected = 1.0F, survival = 1.0F;
      for (unsigned depth = 0; depth < std::min(drafts, limit_); ++depth) {
        survival *= Probability(std::min(depth, Depths - 1));
        expected += survival;
      }
      return expected;
    }

    void Observe(std::size_t accepted, std::size_t drafted,
                 std::uint32_t context = 0, Pricing pricing = {},
                 bool recover_backoff = false) noexcept {
      if (drafted == 0)
        return;
      const auto attempted = std::min<std::size_t>(drafted, limit_);
      const bool all_accepted = accepted >= attempted;
      drafted = std::min<std::size_t>(attempted, Depths);
      accepted = std::min(accepted, drafted);
      const auto observed = accepted + (accepted < drafted ? 1 : 0);
      for (std::size_t depth = 0; depth < observed; ++depth) {
        state_.successes[depth] =
            0.75F * state_.successes[depth] + (depth < accepted ? 1.0F : 0.0F);
        state_.failures[depth] =
            0.75F * state_.failures[depth] + (depth == accepted ? 1.0F : 0.0F);
      }
      // A fully accepted chain supplies no observations for its tail. Probe
      // farther rather than permanently treating those depths as the prior.
      // For widths beyond measured costs, a fully accepted capacity remains
      // eligible until its next rejection supplies contrary evidence.
      state_.probe_depth =
          all_accepted && attempted == limit_ && attempted > Depths ? limit_
                                                                    : 0;
      if (all_accepted && attempted < limit_) {
        if (drafted >= state_.explored_depth || state_.probe_delay == 0) {
          state_.probe_depth = static_cast<unsigned>(
              std::min<std::uint64_t>(2 * std::uint64_t{attempted}, limit_));
          state_.probe_delay = 16;
        } else {
          --state_.probe_delay;
        }
      }
      state_.explored_depth =
          std::max<std::uint32_t>(state_.explored_depth, observed);
      if (accepted < drafted)
        state_.failed_depths |= 1U << accepted;
      if (BestLength(limit_, context, pricing) == 0)
        state_.retry_tokens = 16;
      else if (recover_backoff)
        // A profitable batch observation supersedes serial backoff.
        state_.retry_tokens = 0;
    }

    void ObserveArToken() noexcept {
      if (state_.retry_tokens != 0)
        --state_.retry_tokens;
    }

    void Reset() noexcept {
      state_.successes.fill(1.5F);
      state_.failures.fill(0.5F);
      state_.retry_tokens = 0;
      state_.probe_depth = 0;
      state_.explored_depth = 0;
      state_.probe_delay = 0;
      state_.failed_depths = 0;
    }

    [[nodiscard]] std::uint32_t Limit() const noexcept { return limit_; }

    /// The cycle costs `pricing` names at `context`: this server's measured
    /// costs over the static table, or the table alone.
    [[nodiscard]] typename CycleCosts<Costs, Depths>::Prices Prices(
        std::uint32_t context, const Pricing& pricing) const noexcept {
      const std::size_t concurrency =
          pricing.concurrency == 0 ? concurrency_ : pricing.concurrency;
      return pricing.measured
                 ? pricing.measured->Price(concurrency, context, pricing.kind)
                 : CycleCosts<Costs, Depths>::Prior(*costs_, concurrency,
                                                    context, pricing.kind);
    }

    [[nodiscard]] PrefixEvidence<Depths> State() const noexcept {
      return state_;
    }

    [[nodiscard]] bool Restore(const PrefixEvidence<Depths>& state) noexcept {
      if (state.retry_tokens > 16 || state.probe_depth > limit_ ||
          state.explored_depth > std::min(limit_, Depths) ||
          state.probe_delay > 16 ||
          state.failed_depths >= (1U << std::min(limit_, Depths)))
        return false;
      for (std::size_t depth = 0; depth < Depths; ++depth) {
        const float success = state.successes[depth];
        const float failure = state.failures[depth];
        if (!std::isfinite(success) || !std::isfinite(failure) ||
            success < 0.0F || failure < 0.0F ||
            !std::isfinite(success + failure) || success + failure <= 0.0F)
          return false;
      }
      state_ = state;
      return true;
    }

  private:
    [[nodiscard]] float Probability(unsigned depth) const noexcept {
      return depth < state_.explored_depth &&
                     (state_.failed_depths & (1U << depth)) == 0
                 ? 1.0F
                 : state_.successes[depth] /
                       (state_.successes[depth] + state_.failures[depth]);
    }
    [[nodiscard]] std::uint32_t BestLength(
        std::uint32_t cap, std::uint32_t context,
        const Pricing& pricing) const noexcept {
      const auto costs = Prices(context, pricing);
      float survival = 1.0F;
      float expected_tokens = 1.0F;  // The sampled target anchor.
      return WidthPolicy::Choose(WidthMode::kAdaptive, 0U,
                                 std::min(cap, Depths), [&](unsigned length) {
                                   if (!length)
                                     return 1.0F;
                                   const auto depth = length - 1;
                                   const float probability = Probability(depth);
                                   survival *= probability;
                                   expected_tokens += survival;
                                   const float cost = costs[length] / costs[0];
                                   return expected_tokens / cost;
                                 });
    }

    WidthMode mode_;
    const Costs* costs_;
    std::uint32_t limit_;
    std::uint32_t concurrency_;
    PrefixEvidence<Depths> state_{};
  };

  /// One draft width for a greedy cohort, priced by the shared measured
  /// cycle costs (CycleCosts); the caller reports each cycle there.
  template<class Costs, unsigned Depths>
  class CohortHistory {
  public:
    explicit CohortHistory(const CycleCosts<Costs, Depths>& costs,
                           WidthMode mode = WidthMode::kAdaptive) noexcept
        : mode_(mode), costs_(&costs) {}

    struct Row {
      const ChainHistory<Costs, Depths>* acceptance;
      std::uint32_t budget;
    };

    [[nodiscard]] std::uint32_t Choose(std::span<const Row> rows,
                                       std::uint32_t context) const noexcept {
      if (rows.empty() || rows.size() > Costs::kMeasuredCohort)
        return 0;
      constexpr auto kind = CycleKind::kGreedy;
      const auto& cell = costs_->At(rows.size(), context, kind);
      std::uint32_t cap = Depths;
      for (const auto& row : rows)
        cap = std::min(cap, row.budget);
      if (!cap || mode_ == WidthMode::kFixed)
        return cap;
      // Warm the plain baseline like every draft width. Its first sample can
      // include allocation and would scale every unmeasured width.
      const bool stable = costs_->Stable(rows.size(), context, kind);
      if (stable && !cell.Measured(0))
        return 0;
      // Copies may leave all neural costs unmeasured. Qualify the cheapest
      // width before widening: transitions include the previous catch-up,
      // and the first usable sample can still contain lazy allocation work.
      bool drafts_measured = false;
      for (unsigned width = 1; width <= cap; ++width)
        drafts_measured = drafts_measured || cell.Measured(width);
      if (stable && !drafts_measured)
        return 1;
      const auto costs = costs_->Price(rows.size(), context, kind);
      const auto rate = [&](unsigned width) {
        float expected = 0;
        for (const auto& row : rows)
          expected += row.acceptance->ExpectedTokens(width);
        return expected / costs[width];
      };
      constexpr float margin = 1.01F;
      const unsigned best =
          WidthPolicy::Choose(WidthMode::kAdaptive, 0U, cap, rate, margin);
      // Refresh the plain baseline while the winner rests on the prior: an
      // unmeasured width is priced by the plain cost's scale. A measured
      // winner that beats the measured plain cost needs no interruption.
      // Finish a refresh once started: its first cycle pays catch-up.
      if (stable) {
        const auto phase = cell.cycles % 32;
        if (phase == 0 &&
            !(cell.Measured(best) && rate(best) > margin * rate(0)))
          return 0;
        if (phase == 1 && !cell.last_drafts)
          return 0;
      }
      // Bounded exploration learns wider costs and conditional acceptance;
      // it also lets an AR-only batch detect a change in the workload.
      if (cell.cycles % 16 == 2)
        return std::min(cap, std::max(1U, best + 1));
      // The transition's catch-up is excluded by Observe. Hold a new probe
      // for two usable samples so its measured cost can inform the next choice.
      const auto probe_phase = cell.cycles % 16;
      if (stable && (probe_phase == 3 || probe_phase == 4) &&
          cell.last_drafts != 0 && !cell.Measured(cell.last_drafts))
        return std::min(cap, cell.last_drafts);
      return best;
    }

  private:
    WidthMode mode_;
    const CycleCosts<Costs, Depths>* costs_;
  };

  /// What a chain rule decides for the draft just computed: keep it (verify
  /// it), and draft another after it.
  struct ChainStep {
    bool keep, more;
  };

  /// A chain's length by fixed reach thresholds a model measured for its
  /// head: the reach is the product of the drafts' confidences; the first
  /// draft is always kept, a draft at depth d is kept while the reach is at
  /// least `keep` (`deep_keep` from depth `shallow`) and another drafted
  /// while it is at least `more` (`deep_more`).
  struct Thresholds {
    unsigned shallow;
    double keep, more, deep_keep, deep_more;
  };
  template<Thresholds T>
  struct Confidence {
    double reach{1};
    using Decision = ChainStep;
    Decision Step(unsigned depth, double p) {
      reach *= p;
      return {depth == 0 || reach >= (depth < T.shallow ? T.keep : T.deep_keep),
              reach >= (depth + 1 < T.shallow ? T.more : T.deep_more)};
    }
  };

  /// A draft head's confidence (DraftConfidence) calibrated online to the
  /// acceptance its verified drafts met. Confidences fall in bins of their
  /// base-2 log-odds; a bin's estimate is its accepted share with the
  /// confidence itself as a prior worth kPrior drafts, so an unobserved bin
  /// reads the confidence as given. A head's over- or under-confidence is a
  /// property of the model, not of a request: callers keep one per loaded
  /// model across requests. Every observation ages all bins by 1 / kWindow,
  /// so the estimate follows a changed workload, and a bin the rule stopped
  /// verifying (only kept drafts are observed) drifts back to its prior and
  /// is tried again. The bin width, prior and window are the estimator's
  /// resolution, not a model's thresholds (TEMPORARY(unmeasured): untuned).
  class ConfidenceCalibration {
  public:
    static constexpr unsigned kBins = 12;
    static constexpr double kPrior = 2.0, kWindow = 4096.0;
    /// The probability that a draft of confidence `p` is accepted; zero for
    /// an unscored draft (DraftConfidence -1).
    [[nodiscard]] double Acceptance(double p) const noexcept {
      if (!(p > 0.0))
        return 0.0;
      const auto& bin = bins_[Bin(p)];
      return (bin.accepted + kPrior * std::min(p, 1.0)) / (bin.judged + kPrior);
    }
    void Observe(double p, bool accepted) noexcept {
      if (!(p > 0.0))
        return;
      for (auto& b : bins_) {
        b.judged *= 1.0 - 1.0 / kWindow;
        b.accepted *= 1.0 - 1.0 / kWindow;
      }
      auto& bin = bins_[Bin(p)];
      bin.judged += 1.0;
      bin.accepted += accepted ? 1.0 : 0.0;
    }

  private:
    /// Log-odds bins of p / (1 - p): [.., 1/8), [1/8, 1/4) .. [64, 128),
    /// [128, ..); the near-certain drafts (most of a chain) in the upper
    /// half.
    static unsigned Bin(double p) noexcept {
      if (p >= 1.0)
        return kBins - 1;
      const double odds = std::log2(p / (1.0 - p));
      return static_cast<unsigned>(
          std::clamp(std::floor(odds) + 4.0, 0.0, double{kBins - 1}));
    }
    struct Counts {
      double judged{}, accepted{};
    };
    std::array<Counts, kBins> bins_{};
  };

  /// A chain's length decided draft by draft from the cycle costs (`costs`:
  /// milliseconds of a cycle by drafts kept, [0] the plain step) and the
  /// calibrated confidence of each draft. The chain's expected tokens are
  /// the anchor and, per kept draft, the reach: the product of the kept
  /// drafts' calibrated acceptances. A draft is kept while it does not lower
  /// the expected tokens per millisecond; another is drafted while one more
  /// of the same acceptance would raise them. A draft not kept was computed
  /// but is not verified.
  template<class Prices>
  struct CostConfidence {
    const Prices* costs;
    const ConfidenceCalibration* calibration;
    double expected{1.0}, reach{1.0};
    ChainStep Step(unsigned depth, double p) {
      const auto& c = *costs;
      if (depth + 1 >= std::tuple_size_v<Prices>)
        return {false, false};
      const double q = calibration->Acceptance(p);
      const double next = reach * q;
      if ((expected + next) * c[depth] < expected * c[depth + 1])
        return {false, false};
      expected += next;
      reach = next;
      const bool more =
          depth + 2 < std::tuple_size_v<Prices> &&
          (expected + reach * q) * c[depth + 1] >= expected * c[depth + 2];
      return {true, more};
    }
  };
  struct SerialCycle {
    bool sampled{}, planned_batch{}, deferred_head{};
    unsigned occupancy{1};
    bool explored{};
    constexpr bool ConfidenceApplies() const {
      return !sampled && !planned_batch && !deferred_head && occupancy <= 1 &&
             explored;
    }
  };

  struct Backoff {
    int skip{}, penalty{};
    bool Ready(WidthMode mode = WidthMode::kAdaptive) {
      if (mode == WidthMode::kFixed)
        return true;
      if (!skip)
        return true;
      --skip;
      return false;
    }
    void Observe(bool slow, int interval) {
      penalty = slow ? std::clamp(2 * penalty, interval, 64) : 0;
      if (slow)
        skip = penalty;
    }
  };
  struct CopyHistory : Backoff {
    void Observe(int proposed, int accepted) {
      Backoff::Observe(2 * accepted < proposed, 4);
    }
  };
  struct RateHistory : Backoff {
    double tokens{}, ms{};
    int cycles{};
    void Observe(int emitted, double cycle_ms, double plain_ms,
                 double min_gain = 0.97) {
      tokens += emitted;
      ms += cycle_ms;
      if (++cycles < 8)
        return;
      Backoff::Observe(tokens * plain_ms < min_gain * std::max(ms, 1e-3), 8);
      tokens = ms = 0;
      cycles = 0;
    }
  };

  struct RollingState {
    std::uint32_t current{};
    std::deque<float> rates;
  };
  template<class Options>
  static void ObserveRolling(const Options& options, std::uint32_t& current,
                             std::deque<float>& rolling, std::size_t accepted,
                             std::size_t drafted) {
    if (!options.enable_adaptive_draft_length || drafted == 0) {
      return;
    }

    const float rate =
        static_cast<float>(accepted) / static_cast<float>(drafted);
    rolling.push_back(rate);
    if (rolling.size() > options.rolling_window) {
      rolling.pop_front();
    }

    const float avg_rate =
        std::accumulate(rolling.begin(), rolling.end(), 0.0F) /
        static_cast<float>(rolling.size());

    if (avg_rate > options.target_acceptance_rate &&
        current < options.max_draft_tokens) {
      ++current;
    } else if (avg_rate < (options.target_acceptance_rate * 0.5F) &&
               current > options.min_draft_tokens) {
      --current;
    }
  }
};

/// A provider's static MTP cycle costs, the prior of
/// WidthPolicy::CycleCosts: milliseconds per cohort cycle (catch-up,
/// recursive proposals and target verification) measured at contexts
/// 0/4096/32768, occupancies C1/C2/C4/C6/C8 and draft widths 1..8 (width 1
/// is headless catch-up plus ordinary decode), and the C1 sampled-subset
/// head per context and width. A model supplies the measured cells.
/// Intermediate occupancies use the next measured cohort. Context costs
/// interpolate, then extrapolate the measured slope up to
/// `extrapolation_limit` and price longer contexts as that one.
struct MtpCostTable {
  static constexpr unsigned kMeasuredCohort = 8;
  std::array<float, 8> operator()(unsigned context, unsigned concurrency,
                                  bool sampled_subset = false) const noexcept {
    const auto cohort = concurrency <= 1   ? 0
                        : concurrency <= 2 ? 1
                        : concurrency <= 4 ? 2
                        : concurrency <= 6 ? 3
                                           : 4;
    const auto interval = context <= 4096 ? 0 : 1;
    const float fraction =
        interval == 0 ? static_cast<float>(context) / 4096.0F
                      : static_cast<float>(
                            std::min(context, extrapolation_limit) - 4096) /
                            28672.0F;
    const auto* low_row = sampled_subset && cohort == 0
                              ? sampled_subset_ms[interval]
                              : cycle_ms[interval][cohort];
    const auto* high_row = sampled_subset && cohort == 0
                               ? sampled_subset_ms[interval + 1]
                               : cycle_ms[interval + 1][cohort];
    std::array<float, 8> costs{};
    for (std::size_t i = 0; i < costs.size(); ++i) {
      const auto low = low_row[i];
      const auto high = high_row[i];
      costs[i] = low + fraction * std::max(high - low, 0.0F);
      if (fraction > 1.0F && i != 0) {
        // Independently extrapolated noisy slopes can cross at long
        // contexts. Preserve at least the last measured marginal cost of
        // another draft.
        const auto marginal = high - high_row[i - 1];
        costs[i] = std::max(costs[i], costs[i - 1] + marginal);
      }
    }
    return costs;
  }

  /// Milliseconds per cohort cycle: [context 0/4096/32768][occupancy
  /// C1/C2/C4/C6/C8][draft width 1..8].
  const float (&cycle_ms)[3][5][8];
  /// The C1 sampled-prefix head: [context][draft width 1..8].
  const float (&sampled_subset_ms)[3][8];
  std::uint32_t extrapolation_limit;
};

/// How an unplanned MTP draft cycle prices its widths. An unseeded request
/// prices with this server's measured cycle costs. A seed asks for a
/// reproducible run, draft statistics and restored snapshots included, so a
/// seeded request prices from the static table alone: its widths depend
/// only on committed acceptance history. Greedy output does not depend on
/// the width, so greedy cycles price at the requests decoding now; a seeded
/// sampled request also keeps the configured session count, so it replays
/// the same widths (and draws) in any batch. A planned batch keeps its
/// plan's row.
template<class Costs, unsigned Depths>
[[nodiscard]] WidthPolicy::ChainPricing<Costs, Depths> MtpCyclePricing(
    bool sampled, bool seeded, bool planned_batch, std::uint32_t occupancy,
    const WidthPolicy::CycleCosts<Costs, Depths>& measured) noexcept {
  return {.concurrency = (sampled && seeded) || planned_batch ? 0 : occupancy,
          .kind = sampled ? WidthPolicy::CycleKind::kSampled
                          : WidthPolicy::CycleKind::kGreedy,
          .measured = seeded ? nullptr : &measured};
}

/// One request's part of a finished MTP decode cycle, as the cycle cost
/// model sees it.
struct MtpCycleLane {
  bool completed{false};    ///< verified and published its rows
  bool mtp{false};          ///< drafted by MTP (enabled, not DFlash)
  std::uint32_t lookup{0};  ///< copied proposals
  std::uint32_t drafts{0};  ///< verified MTP drafts (0 for plain decoding)
  WidthPolicy::CycleKind kind{WidthPolicy::CycleKind::kGreedy};
};
struct MtpCycleSample {
  std::uint32_t drafts;
  WidthPolicy::CycleKind kind;
};
/// The cost-table cell a finished cycle measures, or nothing; the caller
/// then skips the cycle (CycleCosts::SkipCycle), so the next one is a
/// transition. A cycle measures a cell only when every lane completed with
/// MTP and no copies, and all ran the same width: the planned one when
/// planned (a chain stopped early at a stop token verifies fewer rows), or,
/// unplanned, with one verification kind. `others_resident`: other sessions
/// step between this one's cycles (a lone step beside residents, a retried
/// or split batch group), so its catch-up may belong to another chain.
[[nodiscard]] inline std::optional<MtpCycleSample> MtpCycleMeasures(
    std::span<const MtpCycleLane> lanes, std::optional<std::uint32_t> planned,
    bool others_resident) noexcept {
  if (lanes.empty() || others_resident)
    return std::nullopt;
  for (const auto& lane : lanes)
    if (!lane.completed || !lane.mtp || lane.lookup != 0 ||
        lane.drafts != (planned ? *planned : lanes.front().drafts) ||
        (!planned && lane.kind != lanes.front().kind))
      return std::nullopt;
  if (planned)
    return MtpCycleSample{*planned, WidthPolicy::CycleKind::kGreedy};
  return MtpCycleSample{lanes.front().drafts, lanes.front().kind};
}

/// Softmax probability of a drafted `token` over the head's reported top
/// candidates, or -1 when the token is not among them (the draft is their
/// argmax, so this is not expected). The input of
/// WidthPolicy::CostConfidence.
[[nodiscard]] inline double DraftConfidence(const MtpCandidateLogits& c,
                                            std::int32_t token) noexcept {
  std::size_t self = c.size;
  float peak = -INFINITY;
  for (std::size_t i = 0; i < c.size; ++i) {
    peak = std::max(peak, c.logits[i]);
    if (static_cast<std::int32_t>(c.ids[i]) == token && self == c.size)
      self = i;
  }
  if (self == c.size)
    return -1.0;
  double sum = 0.0;
  for (std::size_t i = 0; i < c.size; ++i)
    sum += std::exp(static_cast<double>(c.logits[i]) - peak);
  return std::exp(static_cast<double>(c.logits[self]) - peak) / sum;
}

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_DRAFT_POLICY_HPP_
