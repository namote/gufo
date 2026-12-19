#include "src/cli/serve/text_generation_scheduler.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <semaphore>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/loop_detector.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/hip/kv_block_layout.hpp"
#include "src/core/json.hpp"
#include "src/core/logging.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/platform/os_info.hpp"
#include "tests/cli/fake_text_cache.hpp"
#include "tests/support/temporary_directory.hpp"

namespace {
using gufo::server::testing::FakeFrontier;
using gufo::server::testing::FakeTextAdapter;
using gufo::server::testing::FakeTextSlot;

using gufo::server::ChatRequest;
using gufo::server::TextDecodeSelection;
using gufo::server::TextDecodeStep;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextGenerationError;
using gufo::server::TextGenerationErrorCode;
using gufo::server::TextGenerationScheduler;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillPolicy;
using gufo::server::TextPrefillStep;
using gufo::server::TextRequestMetadata;
using gufo::server::TextRequestPhase;
using gufo::server::TextRunnerAdvance;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerScoring;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;
using gufo::server::TextSchedulerPolicy;

constexpr auto kTestTimeout = std::chrono::seconds{5};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

void TestPublicationWaitUsesRecentSubstantialPrefill() {
  using gufo::server::detail::PublicationWaitEstimate;
  PublicationWaitEstimate estimate;
  Expect(!estimate.Limit(55000),
         "an uncalibrated model must not park admission");
  Expect(estimate.ShortReplayLimit(300) == std::chrono::seconds(2),
         "an uncalibrated short retry waits at most two seconds");
  for (const auto milliseconds :
       {0.0, -1.0, std::numeric_limits<double>::infinity(),
        std::numeric_limits<double>::quiet_NaN()})
    estimate.Observe(4096, milliseconds);
  estimate.Observe(32, 500);
  estimate.Observe(4096, 0.1);
  Expect(!estimate.Limit(55000),
         "invalid timings and tiny/overhead-dominated work cannot calibrate");

  estimate.Observe(55022, 32643.778743);
  const auto limit = estimate.Limit(55017);
  Expect(limit && limit->count() > 32640 && limit->count() < 32644,
         "the reproduced prefix gain costs about 32.64s, not 120s");
  Expect(estimate.Limit(0)->count() == 0,
         "no remaining saved prefill work permits no wait");
  Expect(estimate.Limit(10000000) == PublicationWaitEstimate::kMaximumWait,
         "large recomputation estimates retain the absolute ceiling");

  // Recent fast prefill must displace slow startup work rather than retain a
  // process-lifetime average. Token/time weighting ignores sample boundaries.
  for (int i = 0; i < 16; ++i)
    estimate.Observe(4096, 100);
  Expect(estimate.Limit(8192)->count() == 200,
         "recent prefill replaces stale startup measurements");
  Expect(estimate.ShortReplayLimit(300).count() > 7.3 &&
             estimate.ShortReplayLimit(300).count() < 7.4,
         "a short retry uses its cheaper estimated prefill cost");
  // A 61-token cold prompt first prefills its 52-token stable boundary.
  // Bulk throughput predicted only 66.8 ms; its measured cold step takes
  // 167 ms. Warm tails still pass through Observe and cannot replace it.
  PublicationWaitEstimate short_model;
  short_model.Observe(4096, 5260);
  Expect(short_model.ShortReplayLimit(52).count() < 67,
         "bulk extrapolation underestimates the short cold step");
  short_model.ObserveColdShort(52, 167);
  short_model.ObserveColdShort(120, 240);
  short_model.Observe(9, 100);
  Expect(short_model.ShortReplayLimit(52).count() == 167,
         "the nearest short cold sample determines the cost bound");
  short_model.ObserveColdShort(52, 180);
  Expect(short_model.ShortReplayLimit(52).count() == 180,
         "the newest matching short sample wins");
  Expect(short_model.Limit(8192)->count() == 10520,
         "short cold samples do not inflate long-request estimates");
  for (int i = 0; i < 8; ++i)
    short_model.ObserveColdShort(52, 20);
  Expect(short_model.ShortReplayLimit(52).count() == 20,
         "recent fast cold samples replace stale short timings");
  PublicationWaitEstimate short_only;
  short_only.ObserveColdShort(52, 5000);
  Expect(short_only.ShortReplayLimit(52) == std::chrono::seconds(2),
         "short cold measurements cannot exceed the two-second cap");
  Expect(!short_only.Limit(8192),
         "a short sample cannot calibrate a long publication wait");
  PublicationWaitEstimate slow_model;
  slow_model.Observe(256, 10000);
  Expect(slow_model.ShortReplayLimit(300) == std::chrono::seconds(2),
         "a slow prefill estimate cannot extend the short retry cap");
  PublicationWaitEstimate other_model;
  Expect(!other_model.Limit(8192), "another model/pool starts uncalibrated");

  // multi-ar C2 with a disk: an unchanged 2,040-token retry parks for its
  // queued prompt end (the scheduler gives it the two-second short-replay
  // cap), then its 2,032-token stable boundary publishes first. The 8-token
  // gap then costs about 5 ms, but the retry keeps waiting for its whole
  // prompt; any other wait shortens to its remaining cost.
  using gufo::server::TextPendingPublication;
  using gufo::server::detail::UpdatedWaitLimit;
  PublicationWaitEstimate served;
  served.ObserveColdShort(200, 120);
  for (int i = 0; i < 8; ++i)
    served.Observe(2048, 1300);
  const PublicationWaitEstimate::Milliseconds cap =
      PublicationWaitEstimate::kShortReplayMaximumWait;
  const TextPendingPublication shorter_first{1, 2032, 2040, true, true};
  const auto gap = served.ShortReplayLimit(shorter_first.Gain());
  Expect(gap.count() < 10, "the remaining gap costs a few milliseconds");
  Expect(UpdatedWaitLimit(cap, shorter_first, gap) == cap,
         "a shorter boundary does not cut an unchanged retry's wait short");
  const auto start = served.ShortReplayLimit(2040);
  Expect(UpdatedWaitLimit(PublicationWaitEstimate::kMaximumWait, shorter_first,
                          gap) == cap,
         "a wait that becomes an unchanged retry keeps at most the cap");
  const TextPendingPublication other{1, 2032, 2040, true, false};
  Expect(UpdatedWaitLimit(start, other, gap) == gap,
         "any other wait shortens with its remaining gain");
}

enum class EventKind : std::uint8_t {
  kPrefill,
  kAdvance,
  kScore,
  kScorePrompt,
  kScoreUnit,
};

struct Event {
  EventKind kind;
  TextRunnerToken label;
  std::size_t index;
  std::size_t count;
  /// Prefill: the step ran with nothing else in flight.
  bool lone{false};
};

struct FakeControl {
  std::optional<TemporaryDirectory> cache_directory;
  std::function<void()> on_admission;
  void Log(Event event) {
    const std::lock_guard<std::mutex> lock(mutex);
    events.push_back(event);
    condition.notify_all();
  }

  void WaitForAdvance(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return advance_gate_entered && advance_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked decode advance");
  }

  void WaitForPrefill(TextRunnerToken label) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool entered = condition.wait_for(lock, kTestTimeout, [&] {
      return prefill_gate_entered && prefill_gate_label == label;
    });
    Expect(entered, "timed out waiting for blocked prefill");
  }

  void ReleaseAdvance() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_advance = true;
    }
    condition.notify_all();
  }

  void ReleasePrefill() {
    {
      const std::lock_guard<std::mutex> lock(mutex);
      release_prefill = true;
    }
    condition.notify_all();
  }

  void RecordInvalidation() {
    invalidations.fetch_add(1, std::memory_order_relaxed);
    condition.notify_all();
  }

  void WaitForInvalidations(std::size_t count) {
    std::unique_lock<std::mutex> lock(mutex);
    const bool reached = condition.wait_for(lock, kTestTimeout, [&] {
      return invalidations.load(std::memory_order_relaxed) >= count;
    });
    Expect(reached, "timed out waiting for state invalidation");
  }

  [[nodiscard]] std::vector<Event> Events() const {
    const std::lock_guard<std::mutex> lock(mutex);
    return events;
  }

  [[nodiscard]] std::vector<std::vector<TextRunnerToken>> AdvanceBatches()
      const {
    const std::lock_guard<std::mutex> lock(mutex);
    return advance_batches;
  }

  mutable std::mutex mutex;
  std::condition_variable condition;
  std::vector<Event> events;
  std::vector<std::vector<TextRunnerToken>> advance_batches;
  std::optional<TextRunnerToken> block_advance_label;
  std::optional<TextRunnerToken> block_prefill_label;
  /// Further gates, used in order once `block_prefill_label`'s was released:
  /// each blocks the first prefill of its label starting at or after its
  /// prompt position. Each needs its own WaitForPrefill and ReleasePrefill;
  /// consecutive gates use different labels so each wait sees its own gate.
  std::deque<std::pair<TextRunnerToken, std::size_t>> next_prefill_gates;
  std::optional<TextRunnerToken> throw_advance_label;
  /// DecodeBatch returns a step the pool cannot commit (no token, no stop)
  /// for this label's lane after its state advanced.
  std::optional<TextRunnerToken> malformed_decode_label;
  /// The next reservations fail as a copy admission did not count would.
  std::atomic<std::size_t> refused_reservations{0};
  /// The next request-memory reservations fail although the check passed.
  std::atomic<std::size_t> refused_memory_reservations{0};
  /// DecodeBatch throws for the whole batch.
  bool throw_decode_batch{false};
  /// Advance of this label runs `on_cancelled_advance` (which cancels the
  /// request) and then fails, as a runner reports a cancellation.
  std::optional<TextRunnerToken> cancelled_advance_label;
  std::function<void()> on_cancelled_advance;
  /// Wall time each prefill chunk of `slow_prefill_label` takes.
  std::optional<TextRunnerToken> slow_prefill_label;
  std::chrono::milliseconds slow_prefill_time{0};
  /// Wall time each decode advance takes.
  std::chrono::milliseconds slow_advance_time{0};
  std::atomic<bool> device_usable{true};
  std::atomic<std::size_t> device_probes{0};
  std::atomic<std::size_t> idle_probes{0};
  std::atomic<std::size_t> idle_calls{0};
  std::atomic<TextModelRunner::DeviceProbeStatus> idle_probe_status{
      TextModelRunner::DeviceProbeStatus::kUsable};
  TextRunnerToken advance_gate_label{0};
  TextRunnerToken prefill_gate_label{0};
  bool advance_gate_entered{false};
  bool prefill_gate_entered{false};
  bool release_advance{false};
  bool release_prefill{false};
  std::atomic<std::size_t> invalidations{0};
  // Requests with a prompt context claim image memory; checks report
  // memory_fit and are counted.
  std::atomic<gufo::server::MemoryFit> memory_fit{
      gufo::server::MemoryFit::kFits};
  std::atomic<std::size_t> memory_checks{0};
  std::atomic<std::size_t> states_bound{0};
  bool structured_output{false};
  bool vocabulary_failure{false};
  std::atomic<std::size_t> vocabulary_builds{0};
  std::atomic<std::size_t> decode_calls{0};
  std::mutex decode_residents_mutex;
  std::vector<std::size_t> decode_residents;  ///< per multi-token DecodeStep
  std::atomic<std::int64_t> first_request_advance_ns{0};
  bool incremental_prefill{true};
  std::size_t prefill_capacity{std::numeric_limits<std::size_t>::max()};
  std::size_t lone_prefill_tokens{0};
  std::size_t resident_prefill_chunk{}, resident_prefill_through{};
  bool supports_batched_advance{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  bool batched_multi_token_decode{false};
  std::size_t actual_batch_width{4};
  bool prefix_reuse{true};
  bool preview_first_token{false};
  /// Nonzero: requests emit a loop of this many distinct tokens.
  std::size_t loop_period{0};
  std::optional<std::size_t> loop_open_at;
  /// In a loop: emit `loop_end_token` (a reasoning end) as this generated
  /// token instead.
  std::optional<std::size_t> loop_end_at;
  TextRunnerToken loop_end_token{8};
  /// Reasoning also ends at "<tool_call>" (token 11), as on Qwen.
  bool tool_call_ends_reasoning{false};
  /// A request with this label detects a dynamic abliteration profile on
  /// its last prompt row: it is readmitted under another context (A2).
  std::optional<TextRunnerToken> readmit_label;
  std::vector<std::string> output_pieces;
  // Text the fake's pieces hold back (HeldText); "*" marks a selected token
  // not advanced yet.
  std::string held_text;
  std::uint32_t max_context{128};
  std::shared_ptr<gufo::hip::KvBlockAllocator> row_pool;
  bool retained_progressive_rows{};
  std::function<void()> cancel_borrower;
  std::optional<std::size_t> stop_after;
  std::optional<std::size_t> eos_after;
  std::function<void()> snapshot_callback;
  // Optional gate after a prefill enters and before it updates state.
  std::function<void(TextRunnerToken)> before_prefill;
  /// Nonzero: ScoreBatch shares passes of this many rows (ScoringPackRows).
  std::size_t scoring_pack_rows{0};
  std::vector<std::size_t> score_batches;  ///< requests per ScoreBatch call
};

class FakeState final : public TextRunnerState {
public:
  FakeState(std::shared_ptr<FakeControl> control, FakeFrontier& state)
      : control_(std::move(control)),
        label(state.label),
        position(state.position),
        decode_count(state.decode_count),
        frontier(state.frontier) {}

  ~FakeState() override { ReleaseRows(); }
  void ReleaseRows() noexcept {
    if (control_->row_pool)
      control_->row_pool->Release(row_blocks);
    row_blocks.clear();
    row_reservation.Reset();
  }
  void EnsureRows(std::size_t rows) {
    if (!control_->row_pool)
      return;
    const auto need = gufo::hip::KvBlockGeometry::BlocksFor(rows + 4);
    if (need > row_blocks.size()) {
      auto fresh = control_->row_pool->Allocate(need - row_blocks.size(),
                                                &row_reservation);
      row_blocks.insert(row_blocks.end(), fresh.begin(), fresh.end());
    }
  }
  [[nodiscard]] std::size_t CheckpointPosition() const override {
    return position;
  }
  void ReconcileCheckpoint(std::size_t restored) override {
    if (control_->on_admission)
      control_->on_admission();
    TextRunnerState::ReconcileCheckpoint(restored);
  }
  void Invalidate() noexcept override {
    ReleaseRows();
    control_->RecordInvalidation();
    label = 0;
    position = 0;
    decode_count = 0;
    frontier.reset();
  }

  std::vector<std::uint32_t> row_blocks;
  gufo::hip::KvBlockReservation row_reservation;
  std::shared_ptr<FakeControl> control_;
  TextRunnerToken& label;
  std::size_t& position;
  std::size_t& decode_count;
  std::optional<TextRunnerToken>& frontier;
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected scheduler fake state");
  }
  return *fake;
}

class FakeRunner final : public TextModelRunner {
public:
  explicit FakeRunner(std::shared_ptr<FakeControl> control)
      : control_(std::move(control)) {
    if (control_->supports_batched_advance)
      plans_.insert(plans_.end(), {{TextExecutionPlanKind::kBatched, 2},
                                   {TextExecutionPlanKind::kBatched, 4}});
    if (control_->tool_call_ends_reasoning)
      reasoning_tags_.ends.push_back("<tool_call>");
    scoring_rows_ = control_->scoring_pack_rows;
    preview_first_token_ = control_->preview_first_token;
    verification_width_ =
        control_->batched_multi_token_decode ? 4 : control_->multi_token_decode;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "scheduler-fake",
        .state_abi = "scheduler-fake-v1",
        .max_context = control_->max_context,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = control_->incremental_prefill,
                .snapshot = bool(control_->snapshot_callback),
                .fork = bool(control_->snapshot_callback),
                .final_token_advance_required =
                    control_->final_token_advance_required,
                .incremental_text_is_exact =
                    control_->incremental_text_is_exact,
                .multi_token_decode = control_->multi_token_decode,
                .batched_multi_token_decode =
                    control_->batched_multi_token_decode,
                .batched_multi_token_decode_max_width = 4,
                .prefix_reuse = control_->prefix_reuse,
                .lone_prefill_tokens = control_->lone_prefill_tokens,
                .resident_prefill_chunk = control_->resident_prefill_chunk,
                .resident_prefill_through = control_->resident_prefill_through,
            },
        .persistence = std::nullopt,
    };
  }

  RowBlockPool RowBlocks() const override {
    if (!control_->row_pool)
      return {};
    return {.total_blocks = control_->row_pool->blocks(),
            .free_blocks = control_->row_pool->free_blocks(),
            .block_rows = 256,
            .row_guard_rows = 4,
            .checkpoint_blocks_retained = control_->retained_progressive_rows,
            .progressive_row_admission = control_->retained_progressive_rows};
  }
  void ReserveRowBlocks(TextRunnerState& state,
                        std::size_t rows) const override {
    if (!control_->row_pool)
      return;
    if (control_->refused_reservations > 0) {
      --control_->refused_reservations;
      throw std::length_error("fake shared-block copy does not fit");
    }
    auto& fake = RequireFakeState(state);
    const auto target = RowBlocks().AdmissionBlocks(rows, control_->max_context,
                                                    kRowBlockMargin);
    fake.row_reservation.Reset();
    const auto need =
        target > fake.row_blocks.size() ? target - fake.row_blocks.size() : 0;
    fake.row_reservation = control_->row_pool->TryReserve(need);
    if (!fake.row_reservation)
      throw std::length_error("fake row pool exhausted");
  }
  void ReleaseRowBlocks(TextRunnerState& state) const noexcept override {
    // This fixture has no retained snapshots/live-prefix reuse. A completed
    // request releases its actual allocator blocks as well as its promise.
    if (control_->row_pool)
      RequireFakeState(state).ReleaseRows();
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = 0,
        .state_capacity_bytes = 8 * 64,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes =
            control_->snapshot_callback ? 4096U : 0U,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return {static_cast<TextRunnerToken>(text.size())};
  }

  [[nodiscard]] std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    if (!control_->structured_output)
      return TextModelRunner::BuildConstraintVocabulary();
    if (control_->vocabulary_failure)
      throw std::runtime_error("vocabulary build failed");
    control_->vocabulary_builds.fetch_add(1, std::memory_order_relaxed);
    return std::make_shared<gufo::sampling::ConstraintVocabulary>(
        256, [](std::uint32_t id) {
          return gufo::sampling::ConstraintVocabulary::Piece{
              std::string(1, static_cast<char>(id)), false};
        });
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::nullopt;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    control_->decode_calls.fetch_add(1, std::memory_order_relaxed);
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (!text.empty()) {
        text.push_back(',');
      }
      text += std::to_string(token);
    }
    return text;
  }

  std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger&) const override {
    auto adapter = std::make_unique<FakeTextAdapter>();
    adapter->invalidated = [c = control_] { c->RecordInvalidation(); };
    adapter->captured = control_->snapshot_callback;
    return gufo::server::testing::FakeTextResources(std::move(adapter));
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter&, gufo::cache::Slot& slot) const override {
    ++control_->states_bound;
    return std::make_unique<FakeState>(control_,
                                       static_cast<FakeTextSlot&>(slot).state);
  }

  [[nodiscard]] std::shared_ptr<const gufo::server::TextPromptContext>
  PrefillReadmission(
      TextRunnerState& state,
      const std::shared_ptr<const gufo::server::TextPromptContext>& context)
      const override {
    if (context || RequireFakeState(state).label != control_->readmit_label)
      return nullptr;
    auto on = std::make_shared<gufo::server::TextPromptContext>();
    on->cache_identity = {0x0a};
    return on;
  }

  [[nodiscard]] gufo::server::RequestMemoryClaim RequestMemoryClaimFor(
      const gufo::server::TextPromptContext* context) const override {
    if (!context)
      return {};
    return {.persistent_bytes = 1, .scratch_bytes = 1};
  }
  [[nodiscard]] std::shared_ptr<void> ReserveRequestMemory(
      const gufo::server::TextPromptContext*) const override {
    if (control_->refused_memory_reservations > 0) {
      --control_->refused_memory_reservations;
      throw gufo::server::RequestMemoryRefused("headroom moved");
    }
    return {};
  }
  [[nodiscard]] gufo::server::MemoryCheck CheckRequestMemory(
      gufo::server::RequestMemoryClaim claim, bool) const override {
    control_->memory_checks.fetch_add(1, std::memory_order_relaxed);
    gufo::server::MemoryCheck check;
    check.fit = control_->memory_fit.load();
    check.claim = claim;
    return check;
  }

  // The readmitted ON context is the only one these tests attach.
  void SetPromptContext(TextRunnerState&,
                        std::shared_ptr<const gufo::server::TextPromptContext>
                            context) const override {
    if (context && context->cache_identity != std::vector<std::uint8_t>{0x0a})
      throw std::invalid_argument("model does not support this prompt context");
  }

  [[nodiscard]] std::optional<gufo::server::AbliterationReport>
  DynamicAbliteration(TextRunnerState& state) const override {
    const auto& fake = RequireFakeState(state);
    if (fake.label != control_->readmit_label)
      return std::nullopt;
    gufo::server::AbliterationReport report;
    report.triggered = {"pol"};
    report.scores = {{"pol", 1.5F}};
    report.position = fake.position;
    report.phase = "prefill";
    return report;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      const PrefillCheckpoint* = nullptr) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || prompt.empty()) {
      throw std::logic_error("invalid scheduler fake prefill");
    }
    fake.label = prompt.front();
    const std::size_t consumed = std::min(
        {max_input_tokens, prompt.size() - offset, control_->prefill_capacity});
    if (control_->slow_prefill_label == fake.label)
      std::this_thread::sleep_for(control_->slow_prefill_time);

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      control_->events.push_back({
          .kind = EventKind::kPrefill,
          .label = fake.label,
          .index = fake.position,
          .count = consumed,
          .lone = state.lone_prefill(),
      });
      bool gated = false;
      if (control_->block_prefill_label == fake.label &&
          !control_->prefill_gate_entered) {
        gated = true;
        control_->prefill_gate_entered = true;
        control_->prefill_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_prefill; });
        if (!released) {
          throw std::runtime_error("prefill gate timed out");
        }
        if (!control_->next_prefill_gates.empty()) {
          control_->prefill_gate_entered = false;
          control_->release_prefill = false;
          control_->block_prefill_label.reset();
        }
      }
      if (!gated && !control_->block_prefill_label &&
          !control_->next_prefill_gates.empty() &&
          control_->next_prefill_gates.front().first == fake.label &&
          fake.position >= control_->next_prefill_gates.front().second) {
        control_->next_prefill_gates.pop_front();
        control_->prefill_gate_entered = true;
        control_->prefill_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_prefill; });
        if (!released) {
          throw std::runtime_error("prefill gate timed out");
        }
        control_->prefill_gate_entered = false;
        control_->release_prefill = false;
      }
    }

    if (control_->before_prefill)
      control_->before_prefill(fake.label);

    fake.EnsureRows(fake.position + consumed);
    fake.position += consumed;
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = fake.label * 100;
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state,
      gufo::sampling::SamplerState& sampler) const override {
    const auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no frontier");
    }
    auto probabilities = sampler.config().logprobs
                             ? std::optional(gufo::sampling::TokenLogprobs{
                                   {*fake.frontier, -0.25}, {}})
                             : std::nullopt;
    if (control_->stop_after && fake.decode_count >= *control_->stop_after)
      return {.stop = true, .logprobs = probabilities};
    if (control_->eos_after && fake.decode_count >= *control_->eos_after &&
        fake.stop_at_eos())
      return {.stop = true};
    if (control_->loop_period != 0) {
      // The loop guard's forced reasoning end ("</think>" tokenizes to 8).
      if (const auto forced = sampler.ForcedToken())
        return {.token = *forced, .piece = "</think>"};
      if (fake.decode_count == control_->loop_open_at)
        return {.token = 7, .piece = "<think>"};
      if (control_->loop_end_at && fake.decode_count == *control_->loop_end_at)
        return {.token = control_->loop_end_token,
                .piece =
                    control_->loop_end_token == 8 ? "</think>" : "<tool_call>"};
      const auto token = static_cast<TextRunnerToken>(
          1000 + (*fake.frontier - fake.label * 100) % control_->loop_period);
      return {.token = token, .piece = std::to_string(token)};
    }
    if (!control_->output_pieces.empty()) {
      const auto index =
          static_cast<std::size_t>(*fake.frontier - fake.label * 100);
      if (index >= control_->output_pieces.size())
        return {.stop = true};
      return {.token = *fake.frontier,
              .piece = control_->output_pieces[index],
              .logprobs = probabilities};
    }
    return {
        .stop = false,
        .token = *fake.frontier,
        .piece = std::to_string(*fake.frontier),
        .logprobs = probabilities,
    };
  }

  // Feeds the rest of the prompt as one kScorePrompt event, then scores
  // token t at -t/100 and records each scored token as an event.
  [[nodiscard]] std::vector<gufo::sampling::TokenLogprobs> ScoreTokens(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::span<const TextRunnerToken> tokens) const override {
    auto& fake = RequireFakeState(state);
    if (prompt.empty() || fake.position > prompt.size())
      throw std::logic_error("invalid scheduler fake scoring");
    if (fake.position < prompt.size()) {
      fake.label = prompt.front();
      control_->Log({.kind = EventKind::kScorePrompt,
                     .label = fake.label,
                     .index = fake.position,
                     .count = prompt.size() - fake.position});
      fake.EnsureRows(prompt.size());
      fake.position = prompt.size();
    }
    std::vector<gufo::sampling::TokenLogprobs> scored;
    for (std::size_t index = 0; index < tokens.size(); ++index) {
      control_->Log({.kind = EventKind::kScore,
                     .label = fake.label,
                     .index = index,
                     .count = 1});
      scored.push_back(
          {{tokens[index], -static_cast<double>(tokens[index]) / 100.0}, {}});
    }
    fake.position += tokens.size() - 1;
    fake.frontier.reset();
    return scored;
  }

  void ScoreBatch(std::span<const TextRunnerScoring> requests) const override {
    {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      control_->score_batches.push_back(requests.size());
    }
    control_->Log({.kind = EventKind::kScoreUnit,
                   .label = 0,
                   .index = 0,
                   .count = requests.size()});
    TextModelRunner::ScoreBatch(requests);
  }

  [[nodiscard]] std::string HeldText(
      const TextRunnerState&,
      std::optional<TextRunnerToken> unadvanced) const override {
    if (control_->held_text.empty())
      return {};
    return control_->held_text + (unadvanced ? "*" : "");
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    const auto started = std::chrono::steady_clock::now();
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value() ||
        (token != *fake.frontier && control_->loop_period == 0)) {
      throw std::logic_error("scheduler fake frontier mismatch");
    }

    {
      std::unique_lock<std::mutex> lock(control_->mutex);
      if (control_->block_advance_label == fake.label &&
          fake.decode_count == 0 && !control_->advance_gate_entered) {
        control_->advance_gate_entered = true;
        control_->advance_gate_label = fake.label;
        control_->condition.notify_all();
        const bool released = control_->condition.wait_for(
            lock, kTestTimeout, [&] { return control_->release_advance; });
        if (!released) {
          throw std::runtime_error("advance gate timed out");
        }
      }
      if (control_->throw_advance_label == fake.label) {
        throw std::runtime_error("injected scheduler runner failure");
      }
      if (control_->cancelled_advance_label == fake.label) {
        lock.unlock();
        control_->on_cancelled_advance();
        throw std::runtime_error("generation cancelled");
      }
      control_->events.push_back({
          .kind = EventKind::kAdvance,
          .label = fake.label,
          .index = fake.decode_count,
          .count = 1,
      });
    }

    if (control_->slow_advance_time.count() > 0)
      std::this_thread::sleep_for(control_->slow_advance_time);
    fake.EnsureRows(fake.position + 1);
    ++fake.position;
    ++fake.decode_count;
    if (fake.label == 1 && fake.decode_count == 12000 &&
        control_->cancel_borrower)
      control_->cancel_borrower();
    fake.frontier = *fake.frontier + 1;
    if (fake.label == 1)
      control_->first_request_advance_ns.fetch_add(
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              std::chrono::steady_clock::now() - started)
              .count(),
          std::memory_order_relaxed);
  }

  TextDecodeStep VerifyOne(const gufo::server::TextRunnerDecode& lane,
                           gufo::sampling::SamplerState& working) const {
    const auto max_tokens = lane.max_tokens;
    auto& state = lane.state.get();
    if (!control_->multi_token_decode)
      return DecodeAutoregressive(state, max_tokens, lane.sampler);
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("scheduler fake has no multi-token frontier");
    }
    {
      const std::lock_guard lock(control_->decode_residents_mutex);
      control_->decode_residents.push_back(state.resident_requests());
    }
    const std::size_t count = std::min<std::size_t>(max_tokens, 3);
    TextDecodeStep step;
    step.selections.reserve(count);
    // As speculative runners do: a working copy accepts the step's tokens;
    // the pool's sampler accepts them after the step.
    for (std::size_t index = 0; index < count; ++index) {
      auto selection = SelectNext(state, working);
      if (selection.stop) {
        step.stop = true;
        step.terminal_logprobs = selection.logprobs;
        break;
      }
      working.Accept(selection.token);
      Advance(state, selection.token);
      step.selections.push_back(std::move(selection));
    }
    step.draft_rounds = 1;
    step.draft_tokens = count + 1;
    step.draft_accepted_tokens = count;
    return step;
  }

  void Verify(std::span<const gufo::server::TextRunnerDecode> decodes,
              std::span<gufo::sampling::SamplerState> working,
              std::span<TextDecodeStep> steps) const override {
    if (decodes.size() == 1) {
      steps.front() = VerifyOne(decodes.front(), working.front());
      return;
    }
    if (control_->throw_decode_batch)
      throw std::runtime_error("injected whole-batch failure");
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        steps[i] = VerifyOne(decodes[i], working[i]);
      } catch (...) {
        steps[i].failure = std::current_exception();
      }
    }
    const auto width = std::min(control_->actual_batch_width, decodes.size());
    for (std::size_t index = 0; index < steps.size(); ++index) {
      if (control_->malformed_decode_label ==
          RequireFakeState(decodes[index].state.get()).label) {
        steps[index].selections.clear();
        steps[index].stop = false;
      }
    }
    for (auto& step : steps) {
      step.execution_plan = {.kind = width > 1 ? TextExecutionPlanKind::kBatched
                                               : TextExecutionPlanKind::kSerial,
                             .physical_width = width};
    }
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> labels;
    labels.reserve(advances.size());
    for (const auto& advance : advances) {
      labels.push_back(RequireFakeState(advance.state.get()).label);
    }
    {
      const std::lock_guard<std::mutex> lock(control_->mutex);
      control_->advance_batches.push_back(std::move(labels));
    }
    TextModelRunner::AdvanceBatch(advances);
  }

  void Idle() const override {
    control_->idle_calls.fetch_add(1, std::memory_order_relaxed);
    control_->condition.notify_all();
  }

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    control_->idle_probes.fetch_add(1, std::memory_order_relaxed);
    control_->condition.notify_all();
    return control_->idle_probe_status.load(std::memory_order_relaxed);
  }

  [[nodiscard]] bool DeviceUsable() const override {
    control_->device_probes.fetch_add(1, std::memory_order_relaxed);
    return control_->device_usable.load(std::memory_order_relaxed);
  }

private:
  std::shared_ptr<FakeControl> control_;
};

// One backend's counters survive scheduler replacement in these fixtures.
const auto counters = std::make_shared<gufo::server::GenerationCounters>();

std::unique_ptr<TextGenerationScheduler> MakeScheduler(
    const std::shared_ptr<FakeControl>& control, std::size_t capacity,
    TextPrefillPolicy prefill_policy = {},
    TextSchedulerPolicy scheduler_policy = {}) {
  auto runner = std::make_shared<FakeRunner>(control);
  std::optional<gufo::server::TextRunnerDiskCacheOptions> disk;
  if (control->cache_directory)
    disk.emplace().directory = control->cache_directory->path();
  auto pool =
      std::make_shared<TextRunnerPool>(std::move(runner), capacity, disk);
  return std::make_unique<TextGenerationScheduler>(
      std::move(pool), prefill_policy, scheduler_policy, counters);
}

std::size_t EventIndex(std::span<const Event> events, EventKind kind,
                       TextRunnerToken label, std::size_t occurrence = 0) {
  std::size_t seen = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind == kind && events[index].label == label) {
      if (seen == occurrence) {
        return index;
      }
      ++seen;
    }
  }
  return events.size();
}

std::vector<TextRunnerToken> ExpectedTokens(TextRunnerToken label,
                                            std::size_t count) {
  std::vector<TextRunnerToken> tokens;
  tokens.reserve(count);
  for (std::size_t index = 0; index < count; ++index) {
    tokens.push_back(label * 100 + static_cast<TextRunnerToken>(index));
  }
  return tokens;
}

TextRequestMetadata ClientMetadata(std::string client_id) {
  return {
      .client_id = std::move(client_id),
      .deadline = std::nullopt,
      .request_start = TextGenerationScheduler::Clock::now(),
  };
}

std::vector<TextRunnerToken> SharedPrompt(std::size_t shared,
                                          TextRunnerToken tail_start,
                                          std::size_t tail) {
  std::vector<TextRunnerToken> prompt{1};
  for (std::size_t index = 1; index < shared; ++index)
    prompt.push_back(1000 + static_cast<TextRunnerToken>(index));
  for (std::size_t index = 0; index < tail; ++index)
    prompt.push_back(tail_start + static_cast<TextRunnerToken>(index));
  return prompt;
}

std::shared_ptr<FakeControl> SharedPrefixControl(bool snapshots) {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->prefill_capacity = 256;
  if (snapshots) {
    control->snapshot_callback = [] {};
    control->cache_directory.emplace("gufo-shared-prefix-test");
  }
  return control;
}

void TestConcurrentSharedPrefixesPrefillOnce() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  const auto leader_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(leader_prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  // Arrivals while the leader prefills: an identical prompt, one diverging
  // after the shared system prompt, and one sharing too little to wait for.
  auto identical = scheduler->Submit(leader_prompt, 2, 0.0F);
  auto diverging = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  auto unrelated = scheduler->Submit(SharedPrompt(100, 9000, 900), 2, 0.0F);
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = identical.Wait();
  const auto d = diverging.Wait();
  const auto e = unrelated.Wait();
  for (const auto* result : {&a, &b, &d, &e})
    Expect(result->tokens == ExpectedTokens(1, 2),
           "shared-prefix waiting preserves every output");
  Expect(a.prefill_tokens == 1300 && a.shared_prefix_wait_ms == 0.0,
         "the leader prefills its prompt without waiting");
  Expect(b.cached_prompt_tokens == 1299 && b.prefill_tokens == 1 &&
             b.shared_prefix_wait_ms > 0.0,
         "an identical arrival restores the leader's last prefill position");
  Expect(
      d.cached_prompt_tokens == 1200 && d.prefill_tokens == 100 &&
          d.shared_prefix_wait_ms > 0.0,
      "a diverging arrival restores the shared prefix and prefills its tail");
  Expect(e.cached_prompt_tokens == 0 && e.prefill_tokens == 1000 &&
             e.shared_prefix_wait_ms == 0.0,
         "a short shared prefix is prefilled without waiting");
}

// RunBetweenSteps (runtime profile updates) runs its task on the scheduler
// thread, never during a pass, and rethrows what the task throws.
void TestRunBetweenStepsWaitsForThePass() {
  auto control = SharedPrefixControl(false);
  auto scheduler = MakeScheduler(control, 1);
  std::thread::id ran;
  scheduler->RunBetweenSteps([&] { ran = std::this_thread::get_id(); });
  Expect(ran != std::thread::id{} && ran != std::this_thread::get_id(),
         "an idle scheduler runs the task on its own thread");
  bool rethrown = false;
  try {
    scheduler->RunBetweenSteps(
        [] { throw std::invalid_argument("rejected update"); });
  } catch (const std::invalid_argument&) {
    rethrown = true;
  }
  Expect(rethrown, "the task's exception reaches the caller");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit(SharedPrompt(10, 7000, 5), 2, 0.0F);
  control->WaitForPrefill(1);
  std::atomic<bool> done{false};
  std::thread updater(
      [&] { scheduler->RunBetweenSteps([&] { done = true; }); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  Expect(!done.load(), "the task waits while a pass runs");
  control->ReleasePrefill();
  updater.join();
  Expect(done.load(), "the task runs once the pass ends");
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "the request completes around the task");
}

// RunWhenIdle (in-server activation collection) runs only while no request
// is admitted or queued: a request in flight and one queued behind it both
// finish before the task, and the task's exception reaches its future.
void TestRunWhenIdleYieldsToRequests() {
  auto control = SharedPrefixControl(false);
  auto scheduler = MakeScheduler(control, 1);
  std::thread::id ran;
  scheduler->RunWhenIdle([&] { ran = std::this_thread::get_id(); }).get();
  Expect(ran != std::thread::id{} && ran != std::this_thread::get_id(),
         "an idle scheduler runs the task on its own thread");
  bool rethrown = false;
  try {
    scheduler->RunWhenIdle([] { throw std::invalid_argument("failed pass"); })
        .get();
  } catch (const std::invalid_argument&) {
    rethrown = true;
  }
  Expect(rethrown, "the task's exception reaches the future");
  control->block_prefill_label = 1;
  auto first = scheduler->Submit(SharedPrompt(10, 7000, 5), 2, 0.0F);
  control->WaitForPrefill(1);
  auto second =
      scheduler->Submit(std::vector<TextRunnerToken>{2, 3, 4, 5}, 2, 0.0F);
  std::atomic<bool> task_ran{false};
  bool first_finished = false;
  bool second_finished = false;
  auto task = scheduler->RunWhenIdle([&] {
    first_finished = first.phase() == TextRequestPhase::kTerminal;
    second_finished = second.phase() == TextRequestPhase::kTerminal;
    task_ran = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  Expect(!task_ran.load(), "the task waits while a request runs");
  control->ReleasePrefill();
  task.get();
  Expect(first_finished && second_finished,
         "the running and the queued request finish before the task");
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2),
         "both requests complete unchanged");
  // A request arriving while a task runs is admitted before the next task.
  std::promise<void> entered;
  std::promise<void> leave;
  auto hold = scheduler->RunWhenIdle([&] {
    entered.set_value();
    leave.get_future().wait();
  });
  entered.get_future().wait();
  TextGenerationScheduler::Request third;
  bool third_finished = false;
  auto next = scheduler->RunWhenIdle(
      [&] { third_finished = third.phase() == TextRequestPhase::kTerminal; });
  third = scheduler->Submit(std::vector<TextRunnerToken>{3, 4, 5}, 2, 0.0F);
  leave.set_value();
  hold.get();
  next.get();
  Expect(third_finished,
         "a request arriving during a task runs before the "
         "next queued task");
  Expect(third.Wait().tokens == ExpectedTokens(3, 2),
         "the arrival completes unchanged");
}

// The leader is cancelled while the worker is still inside its first prefill
// chunk, before the follower can be admitted, so the follower never waits.
void TestLeaderCancelledBeforeFollowerIsAdmitted() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  leader.Cancel();
  control->ReleasePrefill();
  const auto a = leader.Wait();
  const auto b = follower.Wait();
  Expect(a.cancelled, "the leader is cancelled");
  Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
             b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
         "a follower admitted after its leader's cancellation prefills alone");
}

void TestParkedFollowerSurvivesLeaderCancellation() {
  for (const bool fail_capture : {false, true}) {
    auto control = SharedPrefixControl(true);
    control->block_prefill_label = 1;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        if (!release.try_acquire_for(kTestTimeout))
          throw std::runtime_error("shared snapshot gate timed out");
        if (fail_capture)
          throw std::runtime_error("injected shared snapshot failure");
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto prompt = SharedPrompt(1200, 7000, 100);
    auto leader = scheduler->Submit(prompt, 2, 0.0F);
    control->WaitForPrefill(1);
    auto follower = scheduler->Submit(prompt, 2, 0.0F);
    control->ReleasePrefill();

    // This fresh short prompt has no grid or fallback snapshot at 1299.
    // Only the parked follower asks the leader to capture that boundary.
    const bool capturing = entered.try_acquire_for(kTestTimeout);
    const auto events = control->Events();
    const bool at_shared_boundary =
        !events.empty() && events.back().kind == EventKind::kPrefill &&
        events.back().index + events.back().count == prompt.size() - 1;
    leader.Cancel();
    release.release();
    Expect(capturing && at_shared_boundary,
           "the follower is parked before its leader is cancelled");

    auto completed = std::async(std::launch::async, [&] {
      return std::pair{leader.Wait(), follower.Wait()};
    });
    Expect(completed.wait_for(kTestTimeout) == std::future_status::ready,
           "a parked follower is released after leader cancellation");
    const auto [a, b] = completed.get();
    Expect(a.cancelled && a.tokens.empty(),
           "the leader is cancelled before completing prefill");
    Expect(!b.cancelled && b.tokens == ExpectedTokens(1, 2) &&
               b.shared_prefix_wait_ms > 0.0 &&
               b.cached_prompt_tokens + b.prefill_tokens == prompt.size(),
           "the parked follower completes with exact prompt accounting");
    Expect(b.cached_prompt_tokens == (fail_capture ? 0 : prompt.size() - 1),
           "only a successfully captured shared checkpoint is reused");

    auto next = std::async(std::launch::async, [&] {
      return scheduler->Submit({2, 20, 21}, 2, 0.0F).Wait();
    });
    Expect(next.wait_for(kTestTimeout) == std::future_status::ready,
           "leader cancellation leaves capacity for an independent request");
    const auto next_result = next.get();
    Expect(!next_result.cancelled && next_result.tokens == ExpectedTokens(2, 2),
           "the independent request completes with its own state");
  }
}

void TestSharedPrefixWaitRequiresSnapshots() {
  auto control = SharedPrefixControl(false);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto b = follower.Wait();
  Expect(b.tokens == ExpectedTokens(1, 2) && b.shared_prefix_wait_ms == 0.0 &&
             b.prefill_tokens == prompt.size(),
         "runners without snapshots never park concurrent requests");
}

// C4: a capture that finishes within capture_settle_wait completes before the
// scheduler queues a peer's prefill. Parking at once ran the peer's whole pass
// first, whose device work delayed the capture's copy on the GPU.
std::size_t CapturesOverlappingPeerWork(std::chrono::milliseconds settle) {
  auto control = SharedPrefixControl(true);
  // Keep peer work outstanding until both requests are present and let
  // the capture worker enter its callback during a peer pass.
  control->block_prefill_label = 2;
  control->slow_prefill_label = 2;
  control->slow_prefill_time = std::chrono::milliseconds(5);
  std::atomic<std::size_t> captures{0}, overlapped{0};
  control->snapshot_callback = [&] {
    const auto before = control->Events().size();
    // Without a settle wait, give the scheduler time to start peer work;
    // with one, a brief capture must finish first.
    const auto until = std::chrono::steady_clock::now() +
                       (settle.count() == 0 ? std::chrono::milliseconds(1000)
                                            : std::chrono::milliseconds(5));
    while (std::chrono::steady_clock::now() < until &&
           (settle.count() != 0 || control->Events().size() == before))
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    captures.fetch_add(1);
    if (control->Events().size() != before)
      overlapped.fetch_add(1);
  };
  TextSchedulerPolicy policy;
  policy.capture_settle_wait = settle;
  auto scheduler = MakeScheduler(control, 2, {}, policy);
  const auto prompt = [](TextRunnerToken label, std::size_t size) {
    std::vector<TextRunnerToken> tokens{label};
    for (std::size_t index = 1; index < size; ++index)
      tokens.push_back(label * 10000 + static_cast<TextRunnerToken>(index));
    return tokens;
  };
  auto peer = scheduler->Submit(prompt(2, 3000), 2, 0.0F);
  control->WaitForPrefill(2);
  auto first = scheduler->Submit(prompt(1, 300), 2, 0.0F);
  control->ReleasePrefill();
  (void)first.Wait();
  (void)peer.Wait();
  Expect(captures.load() > 0, "the requests capture checkpoints");
  return overlapped.load();
}

void TestBriefCaptureSettlesBeforePeerWork() {
  Expect(CapturesOverlappingPeerWork(std::chrono::milliseconds(0)) > 0,
         "without a settle wait, peer prefill runs during a capture");
  Expect(CapturesOverlappingPeerWork(std::chrono::milliseconds(500)) == 0,
         "a brief capture finishes before the scheduler queues peer work");
}

void TestParkedFollowersReserveVisibleSessions() {
  auto control = SharedPrefixControl(true);
  control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      if (!release.try_acquire_for(kTestTimeout))
        throw std::runtime_error("shared snapshot gate timed out");
    }
  };
  auto scheduler = MakeScheduler(control, 2);
  const auto processing_before = counters->requests_processing.load();
  const auto prompt = SharedPrompt(1200, 7000, 100);
  auto leader = scheduler->Submit(prompt, 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(prompt, 2, 0.0F);
  control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "shared checkpoint capture starts");
  auto third = scheduler->Submit({2, 20}, 2, 0.0F);
  bool exceeded_capacity = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(100);
  while (std::chrono::steady_clock::now() < deadline) {
    exceeded_capacity |=
        counters->requests_processing.load() - processing_before > 2;
    std::this_thread::yield();
  }
  const auto states = scheduler->SessionStates();
  const bool reserved = states.size() == 2 && states[0].processing &&
                        states[1].processing &&
                        states[0].request_id == leader.id() &&
                        states[1].request_id == follower.id();
  const bool queued = third.phase() == TextRequestPhase::kQueued;
  release.release();
  (void)leader.Wait();
  const auto reused = follower.Wait();
  const auto independent = third.Wait();
  Expect(!exceeded_capacity && reserved && queued,
         "parked followers reserve sessions and keep newer arrivals queued");
  Expect(reused.cached_prompt_tokens > 0 &&
             independent.tokens == ExpectedTokens(2, 2),
         "reserved followers resume and then release admission capacity");
}

void TestRetainedHistoryBeatsSharedPrefixWait() {
  auto control = SharedPrefixControl(true);
  auto scheduler = MakeScheduler(control, 3);
  const auto history = SharedPrompt(1200, 7000, 100);
  const auto previous = scheduler->Submit(history, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  // The next turn of the retained conversation shares more with its own
  // checkpoint than with the leader, so it must not wait for the leader.
  auto next_turn = history;
  next_turn.insert(next_turn.end(), previous.tokens.begin(),
                   previous.tokens.end());
  next_turn.insert(next_turn.end(), {9001, 9002, 9003});
  auto continuation = scheduler->Submit(next_turn, 2, 0.0F);
  control->ReleasePrefill();
  const auto c = continuation.Wait();
  (void)leader.Wait();
  Expect(c.shared_prefix_wait_ms == 0.0 &&
             c.cached_prompt_tokens == history.size() + previous.tokens.size(),
         "a longer retained prefix is reused without waiting");
}

void TestAwaitedCheckpointSurvivesCachePressure() {
  auto control = SharedPrefixControl(true);
  gufo::server::TextRunnerDiskCacheOptions disk{
      .directory = control->cache_directory->path(),
      .capacity_bytes = 32 << 10};
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 2, disk);
  auto scheduler = std::make_unique<TextGenerationScheduler>(
      pool, TextPrefillPolicy{}, TextSchedulerPolicy{}, counters);
  // Keep admitting unrelated conversations past the disk's byte budget.
  for (TextRunnerToken label = 2; label < 200; ++label)
    (void)scheduler->Submit({label, 1, 2}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(control->mutex);
    control->block_prefill_label = 1;
  }
  auto leader = scheduler->Submit(SharedPrompt(1200, 7000, 100), 2, 0.0F);
  control->WaitForPrefill(1);
  auto follower = scheduler->Submit(SharedPrompt(1200, 8000, 100), 2, 0.0F);
  control->ReleasePrefill();
  (void)leader.Wait();
  const auto result = follower.Wait();
  Expect(result.shared_prefix_wait_ms > 0.0 &&
             result.cached_prompt_tokens == 1200 &&
             result.prefill_tokens == 100,
         "a checkpoint peers wait for is retained under cache pressure");
}

void TestIdlePrefillUsesBulkWorkUnit() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 1, {.decode_active_tokens = 2});

  const auto result = scheduler->Submit({7, 70, 71, 72, 73}, 2, 0.0F).Wait();

  const auto events = control->Events();
  Expect(events.front().kind == EventKind::kPrefill &&
             events.front().label == 7 && events.front().count == 5,
         "decode-idle prefill consumes the complete prompt");
  Expect(result.prefill_chunks == 1 && result.prefill_tokens == 5,
         "decode-idle prefill metrics report one bulk work unit");
  Expect(result.active_decode_prefill_chunks == 0,
         "decode-idle prefill is not counted as active-decode work");
  Expect(result.requested_logical_concurrency == 1 &&
             result.physical_execution_width == 1 &&
             result.execution_plan == "serial-c1",
         "C=1 telemetry reports immediate serial dispatch");
}

void TestPrefillDetectionReadmitsTheRequestOn() {
  auto control = std::make_shared<FakeControl>();
  control->readmit_label = 9;
  auto scheduler = MakeScheduler(control, 1);
  const auto result = scheduler->Submit({9, 90, 91, 92}, 2, 0.0F).Wait();
  std::vector<std::size_t> prefills;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill && event.label == 9)
      prefills.push_back(event.index);
  Expect(prefills == std::vector<std::size_t>({0, 0}),
         "the readmitted request prefills its prompt again from the start");
  Expect(result.prefill_tokens == 8 && result.tokens == ExpectedTokens(9, 2),
         "both prefills are counted and generation follows the second");
  Expect(
      result.abliteration &&
          result.abliteration->triggered == std::vector<std::string>{"pol"} &&
          result.abliteration->phase == "prefill" &&
          result.abliteration->position == 0u &&
          result.abliteration->reprefill_tokens == 4,
      "the report says the whole request ran ON after a re-prefill");
  const auto plain = scheduler->Submit({8, 80}, 1, 0.0F).Wait();
  Expect(!plain.abliteration && plain.prefill_tokens == 2,
         "other requests are not readmitted");
}

void TestLongReprefillStaysOff() {
  auto control = std::make_shared<FakeControl>();
  control->readmit_label = 9;
  control->max_context = 40000;
  auto scheduler = MakeScheduler(control, 1);
  std::vector<TextRunnerToken> prompt(
      gufo::server::kMaxAbliterationReprefillTokens + 1, 7);
  prompt.front() = 9;
  const auto result = scheduler->Submit(prompt, 2, 0.0F).Wait();
  std::size_t prefills = 0, consumed = 0;
  for (const auto& event : control->Events())
    if (event.kind == EventKind::kPrefill && event.label == 9) {
      ++prefills;
      consumed += event.count;
    }
  Expect(consumed == prompt.size() && result.tokens == ExpectedTokens(9, 2),
         "a detection past the re-prefill cap is served OFF once");
  Expect(result.abliteration &&
             result.abliteration->skipped == "reprefill_cap" &&
             !result.abliteration->position &&
             result.abliteration->triggered == std::vector<std::string>{"pol"},
         "the capped detection is reported without an ON position");
  (void)prefills;
}

void TestRunnerCanSkipUnusedFinalAdvance() {
  auto control = std::make_shared<FakeControl>();
  control->final_token_advance_required = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.tokens == ExpectedTokens(7, 2),
         "skipped final advance preserves emitted tokens");

  std::size_t advances = 0;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kAdvance && event.label == 7) {
      ++advances;
    }
  }
  Expect(advances == 1,
         "runner skips the unused frontier computation after the final token");
}

void TestRunnerCanReuseExactIncrementalText() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);

  const auto result = scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(result.text == "700701",
         "exact incremental pieces form the final response text");
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "exact incremental text avoids duplicate final decoding");
}

// A loop is logged and reported whether or not the loop guard acts; with the
// guard on, a looping answer ends with finish reason loop_detected.
void TestLoopGuardEndsALoopingAnswer() {
  auto control = std::make_shared<FakeControl>();
  control->loop_period = 50;
  control->max_context = 4096;
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig sampling;
  const auto off = scheduler->Submit({1}, 3000, sampling).Wait();
  Expect(off.loop_detected && off.tokens.size() == 3000 &&
             off.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kLength,
         "without the guard a detected loop is only reported");
  sampling.loop_guard = true;
  const auto on = scheduler->Submit({2}, 3000, sampling).Wait();
  Expect(on.loop_detected &&
             on.finish_reason == gufo::server::TextGenerationBackend::
                                     FinishReason::kLoopDetected &&
             on.tokens.size() >= 1024 && on.tokens.size() < 1200,
         "the guard ends a looping answer once it is detected");
  sampling.loop_guard = false;
  control->loop_period = 0;
  const auto plain = scheduler->Submit({3}, 2000, sampling).Wait();
  Expect(!plain.loop_detected && plain.tokens.size() == 2000,
         "text without a loop is not reported");

  // Inside thinking the guard closes the block: the forced end follows and
  // the answer goes on, until the answer loops too.
  control->loop_period = 50;
  sampling.loop_guard = true;
  sampling.temperature = 1.0F;
  auto budget = std::make_shared<gufo::sampling::ReasoningBudget>();
  budget->tokens = gufo::sampling::ReasoningBudget::kUnlimited;
  budget->forced = {8};
  budget->ends = {8};
  sampling.reasoning_budget = budget;
  gufo::server::TextRequestMetadata metadata;
  metadata.initial_phase = gufo::server::OutputPhase::kReasoning;
  const auto thinking =
      scheduler->Submit({4}, 3500, sampling, {}, false, metadata).Wait();
  const auto close = std::ranges::find(thinking.tokens, 8U);
  Expect(thinking.loop_closed_reasoning && close != thinking.tokens.end() &&
             close - thinking.tokens.begin() >= 1024 &&
             close - thinking.tokens.begin() < 1200,
         "a thinking loop is closed once it is detected");
  Expect(thinking.finish_reason == gufo::server::TextGenerationBackend::
                                       FinishReason::kLoopDetected &&
             thinking.tokens.end() - close > 1024,
         "the answer starts fresh and is stopped by its own loop");
}

// In kAuto only the first token can open reasoning. A later literal opener
// belongs to the answer. The monitor sees published tokens individually even
// if the sampler has already accepted a whole speculative step.
void TestLoopGuardGeneratedOpener() {
  using Phase = gufo::server::OutputPhase;
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool speculative : {false, true}) {
    for (const bool opened : {true, false}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 2048;
      control->loop_period = 50;
      control->loop_open_at = opened ? 0 : 1;
      control->multi_token_decode = speculative;
      auto scheduler = MakeScheduler(control, 1);
      gufo::sampling::SamplingConfig sampling;
      sampling.loop_guard = true;
      sampling.reasoning_budget = scheduler->runner().BuildReasoningBudget(
          gufo::sampling::ReasoningBudget::kUnlimited, {}, Phase::kAuto, true);
      TextRequestMetadata metadata;
      metadata.initial_phase = Phase::kAuto;
      const auto result =
          scheduler->Submit({1}, 1600, sampling, {}, false, metadata).Wait();
      Expect(result.loop_detected && result.loop_closed_reasoning == opened,
             "the loop guard follows the first generated token");
      if (opened)
        Expect(result.finish_reason == Finish::kLength &&
                   std::ranges::count(result.tokens, 8U) == 1 &&
                   result.tokens.back() != 8U,
               "a generated thought closes once and the answer continues");
      else
        Expect(result.finish_reason == Finish::kLoopDetected &&
                   std::ranges::count(result.tokens, 8U) == 0,
               "a later opener does not turn an answer into a thought");
    }
  }
}

void TestGeneratedOpenerWithoutGuard() {
  // Detection is also reported without a sampler budget or loop guard.
  auto control = std::make_shared<FakeControl>();
  control->max_context = 2048;
  control->loop_period = 50;
  control->loop_open_at = 0;
  TextRequestMetadata metadata;
  metadata.initial_phase = gufo::server::OutputPhase::kAuto;
  std::ostringstream log;
  auto* previous = std::clog.rdbuf(log.rdbuf());
  TextGenerationScheduler::Result result;
  {
    auto scheduler = MakeScheduler(control, 1);
    result = scheduler->Submit({1}, 1200, 0.0F, {}, false, metadata).Wait();
  }
  std::clog.rdbuf(previous);
  Expect(result.loop_detected && result.tokens.size() == 1200 &&
             log.str().find("phase=reasoning") != std::string::npos &&
             log.str().find("action=none") != std::string::npos,
         "the monitor logs the generated thought without stopping it");
}

// The generated index at which a loop of `period` distinct tokens is
// detected.
std::size_t LoopTrigger(std::size_t period) {
  gufo::server::TokenLoopDetector detector;
  for (std::size_t index = 0;; ++index)
    if (detector.Feed(static_cast<std::uint32_t>(1000 + index % period)))
      return index;
}

// Speculative (multi-token) steps are accepted whole before publication: a
// thinking loop detected inside a step is acted on after the step. A step
// that itself ends reasoning after the loop (</think> or a tool call) is
// published whole and nothing is forced; otherwise the forced end follows
// the step, after a complete UTF-8 character. Serial and batched steps alike.
void TestLoopGuardInSpeculativeSteps() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  // A period whose loop completes on a step's first token (steps of 3).
  std::size_t period = 40;
  while (LoopTrigger(period) % 3 != 0)
    ++period;
  const auto trigger = LoopTrigger(period);
  for (const bool batched : {false, true}) {
    enum class Case { kClose, kEnd, kToolCall, kUtf8 };
    for (const auto which :
         {Case::kClose, Case::kEnd, Case::kToolCall, Case::kUtf8}) {
      auto control = std::make_shared<FakeControl>();
      control->multi_token_decode = true;
      control->batched_multi_token_decode = batched;
      control->supports_batched_advance = batched;
      control->prefix_reuse = false;
      control->loop_period = period;
      control->max_context = 8192;
      control->tool_call_ends_reasoning = true;
      if (which == Case::kEnd || which == Case::kToolCall) {
        control->loop_end_at = trigger + 1;
        control->loop_end_token = which == Case::kEnd ? 8 : 11;
      }
      if (batched)
        control->block_prefill_label = 1;
      // Batched: a peer without the guard shares the passes and continues
      // after the guarded request stops on its loop.
      auto scheduler = MakeScheduler(control, batched ? 2 : 1);
      gufo::sampling::SamplingConfig sampling;
      sampling.loop_guard = true;
      sampling.temperature = 1.0F;
      auto budget = std::make_shared<gufo::sampling::ReasoningBudget>();
      budget->tokens = gufo::sampling::ReasoningBudget::kUnlimited;
      budget->forced = {8};
      budget->ends = {8, 11};
      if (which == Case::kUtf8) {
        // Odd loop tokens end inside a UTF-8 character.
        auto partial = std::make_shared<std::vector<bool>>(1200, false);
        for (std::size_t k = 1; k < period; k += 2)
          (*partial)[1000 + k] = true;
        budget->partial_utf8 = partial;
      }
      sampling.reasoning_budget = budget;
      gufo::server::TextRequestMetadata metadata;
      metadata.initial_phase = gufo::server::OutputPhase::kReasoning;
      auto guarded =
          scheduler->Submit({1}, 4000, sampling, {}, false, metadata);
      std::optional<TextGenerationScheduler::Request> peer;
      if (batched) {
        control->WaitForPrefill(1);
        gufo::sampling::SamplingConfig plain;
        plain.temperature = 1.0F;
        peer = scheduler->Submit({2}, 3600, plain);
        control->ReleasePrefill();
      }
      const auto result = guarded.Wait();
      if (peer) {
        const auto other = peer->Wait();
        Expect(result.execution_plan == "batched-w2",
               "the guarded request decodes in a real batch");
        Expect(other.finish_reason == Finish::kLength &&
                   other.tokens.size() == 3600 && other.loop_detected &&
                   other.tokens.size() > result.tokens.size(),
               "a peer without the guard continues after its lane stops");
      }
      const auto& tokens = result.tokens;
      Expect(result.finish_reason == Finish::kLoopDetected &&
                 tokens.size() > trigger + 1024,
             "the answer after a thinking loop runs until its own loop");
      const auto closes = static_cast<std::size_t>(std::ranges::count_if(
          tokens, [](auto t) { return t == 8 || t == 11; }));
      Expect(closes == 1, "reasoning ends exactly once");
      const auto at = static_cast<std::size_t>(
          std::ranges::find_if(tokens,
                               [](auto t) { return t == 8 || t == 11; }) -
          tokens.begin());
      switch (which) {
        case Case::kClose:
          Expect(result.loop_closed_reasoning && at == trigger + 3,
                 "the forced end follows the accepted step");
          break;
        case Case::kEnd:
        case Case::kToolCall:
          Expect(!result.loop_closed_reasoning && at == trigger + 1 &&
                     tokens[at] == control->loop_end_token,
                 "a step that ends reasoning itself is published whole");
          break;
        case Case::kUtf8:
          Expect(result.loop_closed_reasoning && at >= trigger + 3 &&
                     at <= trigger + 4 && (tokens[at - 1] - 1000) % 2 == 0,
                 "the forced end never splits a UTF-8 character");
          break;
      }
    }
  }
}

// A pending thinking-loop detection is logged even when the reply ends in
// the same step (EOS), before the guard could act on it.
void TestPendingLoopIsLoggedAtTheEnd() {
  std::size_t period = 40;
  while (LoopTrigger(period) % 3 != 0)
    ++period;
  const auto trigger = LoopTrigger(period);
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  control->loop_period = period;
  control->max_context = 8192;
  control->eos_after = trigger + 1;  // EOS inside the detecting step
  gufo::sampling::SamplingConfig sampling;
  sampling.loop_guard = true;
  sampling.temperature = 1.0F;
  auto budget = std::make_shared<gufo::sampling::ReasoningBudget>();
  budget->tokens = gufo::sampling::ReasoningBudget::kUnlimited;
  budget->forced = {8};
  budget->ends = {8};
  sampling.reasoning_budget = budget;
  gufo::server::TextRequestMetadata metadata;
  metadata.initial_phase = gufo::server::OutputPhase::kReasoning;
  // The log stream is swapped only while no scheduler thread exists.
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  TextGenerationScheduler::Result result;
  {
    auto scheduler = MakeScheduler(control, 1);
    result = scheduler->Submit({1}, 4000, sampling, {}, false, metadata).Wait();
  }
  std::clog.rdbuf(previous);
  Expect(result.loop_detected && !result.loop_closed_reasoning &&
             result.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop &&
             result.tokens.size() == trigger + 1,
         "the reply ends at EOS in the detecting step");
  const auto log = output.str();
  Expect(log.find("event=loop_detected") != std::string::npos &&
             log.find("phase=reasoning") != std::string::npos &&
             log.find("action=ended") != std::string::npos,
         "the pending detection is logged when the reply ends");
}

// An armed `--trace` records each finished request under the HTTP request id
// bound where it was submitted: the prompt as the runner decodes it, the
// effective limits and sampling, the cache outcome and the raw output.
void TestGenerationTraceRecordsPromptAndOutput() {
  namespace fs = std::filesystem;
  using gufo::server::Trace;
  auto control = std::make_shared<FakeControl>();
  control->incremental_text_is_exact = true;
  auto scheduler = MakeScheduler(control, 1);
  (void)scheduler->Submit({7}, 2, 0.0F).Wait();
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 0,
         "an unarmed trace decodes no prompt");

  const auto path = fs::temp_directory_path() /
                    ("gufo-scheduler-trace-" +
                     std::to_string(gufo::platform::ProcessId()) + ".jsonl");
  fs::remove(path);
  Expect(!Trace::Open(path.string()).has_value(), "trace file opens");
  gufo::sampling::SamplingConfig sampling;
  sampling.temperature = 0.7F;
  sampling.top_k = 4;
  sampling.seed = 9;
  TextGenerationScheduler::Result result;
  {
    const Trace::RequestScope scope("r42");
    result = scheduler->Submit({7, 8}, 2, sampling).Wait();
  }
  Expect(control->decode_calls.load(std::memory_order_relaxed) == 1,
         "an armed trace decodes the prompt once");
  control->throw_advance_label = 9;
  bool failed = false;
  {
    const Trace::RequestScope scope("r43");
    try {
      (void)scheduler->Submit({9}, 2, sampling).Wait();
    } catch (const std::runtime_error&) {
      failed = true;
    }
  }
  Trace::Close();
  Expect(failed, "the injected runner failure reaches the consumer");

  std::vector<gufo::json::Value> records;
  {
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
      records.push_back(gufo::json::parse(line));
    }
  }
  fs::remove(path);
  Expect(records.size() == 2, "one generation record per request");
  const auto& record = records.front();
  Expect(record.member_str("event") == "generation" &&
             record.member_str("request") == "r42",
         "the record names the bound HTTP request");
  Expect(record.member_str("prompt") == "7,8",
         "the prompt is recorded as the runner decodes it");
  Expect(!result.text.empty() && record.member_str("output") == result.text,
         "the output is the generated text before transport parsing");
  Expect(record.member_size("max_tokens") == 2 &&
             record.member_size("prompt_tokens") == 2 &&
             record.member_size("generated_tokens") == result.tokens.size(),
         "the record carries the effective limits and counts");
  const auto* recorded_sampling = record.find("sampling");
  Expect(recorded_sampling != nullptr &&
             recorded_sampling->find("temperature")->as_double() == 0.7 &&
             recorded_sampling->member_size("top_k") == 4 &&
             recorded_sampling->member_size("seed") == 9 &&
             !recorded_sampling->find("constrained")->as_bool(),
         "the record carries the effective sampling");
  Expect(record.member_str("cache") == "miss" &&
             record.member_str("finish") == "length" &&
             record.find("error") == nullptr,
         "the record carries the cache outcome and finish");
  const auto& failure = records.back();
  Expect(failure.member_str("request") == "r43" &&
             failure.member_str("prompt") == "9" &&
             failure.member_str("error") == "injected scheduler runner failure",
         "a failed request still records its prompt and the failure");
}

void TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  auto scheduler = MakeScheduler(control, 1);

  const auto first = scheduler->Submit({7}, 5, 0.0F).Wait();
  Expect(first.tokens == ExpectedTokens(7, 5),
         "multi-token decode preserves the generated trajectory");
  Expect(first.draft_rounds == 2 && first.draft_tokens == 7 &&
             first.draft_accepted_tokens == 5,
         "multi-token decode reports accumulated draft statistics");
  Expect(!first.cache_hit,
         "multi-token state starts without continuation reuse");
  control->WaitForInvalidations(1);

  const auto second = scheduler->Submit({7, 70}, 2, 0.0F).Wait();
  Expect(!second.cache_hit,
         "runner-disabled prefix reuse cannot retain speculative state");
}

void TestRequestTotalsDoNotNeedAConsumer() {
  const auto wait_terminal =
      [](const TextGenerationScheduler::Request& request) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (request.phase() != TextRequestPhase::kTerminal) {
          Expect(std::chrono::steady_clock::now() < deadline,
                 "request reaches terminal without a consumer");
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
      };
  {
    auto control = std::make_shared<FakeControl>();
    auto scheduler = MakeScheduler(control, 1);
    gufo::server::RecordServerMetrics(
        *counters, scheduler->Submit({1, 10}, 1, 0.0F).Wait());
    const auto cached_before = counters->total_cached_prompt_tokens.load();
    // Never waited on, like a stream whose first write fails.
    auto abandoned = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    wait_terminal(abandoned);
    Expect(counters->total_cached_prompt_tokens.load() - cached_before == 3,
           "a finished request counts before anyone reads it");
    abandoned = {};
    const auto consumed = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F).Wait();
    gufo::server::RecordServerMetrics(*counters, consumed);
    Expect(counters->total_cached_prompt_tokens.load() - cached_before ==
               3 + consumed.cached_prompt_tokens,
           "reading the result does not count it again");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->incremental_prefill = false;
    control->multi_token_decode = true;
    control->prefix_reuse = false;
    auto scheduler = MakeScheduler(control, 1);
    const auto rounds_before = counters->total_draft_rounds.load();
    const auto drafts_before = counters->total_draft_tokens.load();
    const auto accepted_before = counters->total_draft_accepted_tokens.load();
    auto request = scheduler->Submit({7}, 5, 0.0F);
    wait_terminal(request);
    Expect(
        counters->total_draft_rounds.load() - rounds_before == 2 &&
            counters->total_draft_tokens.load() - drafts_before == 7 &&
            counters->total_draft_accepted_tokens.load() - accepted_before == 5,
        "draft totals count at completion");
  }
}

void TestMultiTokenRunnerCanSwitchToBatchedExecution() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto request_b = scheduler->Submit({2, 20}, 4, 0.0F);
  control->ReleasePrefill();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 4) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "batched speculative-capable requests preserve both trajectories");
  Expect(result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "speculative-capable requests can use the physical W2 plan");
  Expect(result_a.draft_rounds == 0 && result_b.draft_rounds == 0 &&
             result_a.draft_tokens == 0 && result_b.draft_tokens == 0,
         "target batching bypasses per-request draft steps");
  const auto batches = control->AdvanceBatches();
  Expect(std::ranges::any_of(batches,
                             [](auto labels) {
                               std::ranges::sort(labels);
                               return labels ==
                                      std::vector<TextRunnerToken>{1, 2};
                             }),
         "the target pass receives both resident states together");
}

void TestSerialDecodeStepReportsResidentRequests() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->prefix_reuse = false;
  const auto residents = [&] {
    const std::lock_guard lock(control->decode_residents_mutex);
    auto copy = control->decode_residents;
    control->decode_residents.clear();
    return copy;
  };
  auto scheduler = MakeScheduler(control, 2);

  const auto alone = scheduler->Submit({3, 30}, 6, 0.0F).Wait();
  Expect(alone.tokens == ExpectedTokens(3, 6), "a lone request decodes");
  const auto solo = residents();
  Expect(
      !solo.empty() && std::ranges::all_of(
                           solo, [](std::size_t count) { return count == 1; }),
      "a request decoding alone reports one resident request");

  // The second request arrives while the first one prefills, so the first
  // one's serial decode steps run while the second is held.
  control->block_prefill_label = 1;
  auto request_a = scheduler->Submit({1, 10}, 6, 0.0F);
  control->WaitForPrefill(1);
  auto request_b = scheduler->Submit({2, 20}, 6, 0.0F);
  control->ReleasePrefill();
  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 6) &&
             result_b.tokens == ExpectedTokens(2, 6),
         "serial decode with a held peer preserves both trajectories");
  const auto shared = residents();
  Expect(
      std::ranges::any_of(shared, [](std::size_t count) { return count >= 2; }),
      "a serial decode step reports the peer the scheduler holds");
}

void TestBatchFailureIsolation() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->throw_advance_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto failed = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto healthy = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    bool threw = false;
    try {
      (void)failed.Wait();
    } catch (const std::exception&) {
      threw = true;
    }
    Expect(threw, "failed batch member reports its error");
    const auto result = healthy.Wait();
    Expect(result.tokens == ExpectedTokens(2, 12),
           "a failing batch member must not fail or corrupt a healthy peer");
  }
}

// A lane whose step the pool cannot commit fails alone; its peer keeps every
// token it decoded in the same batches.
void TestMalformedBatchLaneFailsAlone() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  control->malformed_decode_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  auto failed = scheduler->Submit({1}, 12, 0.0F);
  control->WaitForPrefill(1);
  auto healthy = scheduler->Submit({2}, 12, 0.0F);
  control->ReleasePrefill();
  bool threw = false;
  try {
    (void)failed.Wait();
  } catch (const std::runtime_error& error) {
    threw = std::string_view(error.what()).find("invalid batched decode") !=
            std::string_view::npos;
  }
  Expect(threw, "the malformed lane reports its own defect");
  Expect(healthy.Wait().tokens == ExpectedTokens(2, 12),
         "a malformed lane does not fail or corrupt its batch peer");
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "only the failed lane is probed");
}

// A whole-batch failure is one failure: the device is probed once for it,
// not once per lane.
void TestWholeBatchFailureProbesOnce() {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = true;
  control->batched_multi_token_decode = true;
  control->supports_batched_advance = true;
  control->block_prefill_label = 1;
  control->throw_decode_batch = true;
  auto scheduler = MakeScheduler(control, 2);
  auto first = scheduler->Submit({1}, 4, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2}, 4, 0.0F);
  control->ReleasePrefill();
  for (auto* request : {&first, &second}) {
    bool threw = false;
    try {
      (void)request->Wait();
    } catch (const std::runtime_error&) {
      threw = true;
    }
    Expect(threw, "a whole-batch failure fails every lane");
  }
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "a whole-batch failure probes the device once");
}

// A lane that fails because its client cancelled completes as cancelled
// without a device probe, and its peer finishes.
void TestCancelledBatchLaneSkipsDeviceProbe() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto cancelled = scheduler->Submit({1}, 12, 0.0F);
    control->on_cancelled_advance = [&cancelled] { cancelled.Cancel(); };
    control->cancelled_advance_label = 1;
    control->WaitForPrefill(1);
    auto healthy = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    Expect(cancelled.Wait().cancelled, "the failed lane reports cancellation");
    Expect(healthy.Wait().tokens == ExpectedTokens(2, 12),
           "the peer of a cancelled lane completes");
    Expect(control->device_probes == 0,
           "a cancelled lane's failure never probes the device");
  }
}

void TestBatchDeviceLossFailsSuccessfulPeers() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    // A later failed lane must be classified before the earlier successful
    // lane commits and releases its state on the same unusable context.
    control->throw_advance_label = 2;
    control->device_usable = false;
    auto scheduler = MakeScheduler(control, 2);
    // AR gives the first decoder one advance before admitting the peer;
    // multi-token batching assembles the initial cohort before decoding.
    const std::size_t max_tokens = speculative ? 1 : 2;
    auto first = scheduler->Submit({1}, max_tokens, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, max_tokens, 0.0F);
    control->ReleasePrefill();
    for (auto* request : {&first, &second}) {
      bool lost = false;
      try {
        (void)request->Wait();
      } catch (const TextGenerationError& error) {
        lost = error.code() == TextGenerationErrorCode::kDeviceLost;
      }
      Expect(lost,
             "device loss fails the entire batch before committing peers");
    }
    Expect(control->device_probes == 1 && scheduler->device_lost(),
           "batch loss probes once and remains sticky");
  }
}

void TestModelOwnedBatchMetrics() {
  for (const std::size_t actual_width : {1U, 2U}) {
    const auto prompt_before = counters->total_prompt_tokens.load();
    const auto generated_before = counters->total_gen_tokens.load();
    const auto rounds_before = counters->total_draft_rounds.load();
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    control->actual_batch_width = actual_width;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    auto first = scheduler->Submit({1}, 12, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit({2}, 12, 0.0F);
    control->ReleasePrefill();
    for (const auto& result : {first.Wait(), second.Wait()}) {
      Expect(
          result.physical_execution_width == actual_width &&
              result.execution_plan ==
                  (actual_width == 1 ? "serial-fallback" : "batched-w2"),
          "scheduler reports the runner's actual subgroup or serial execution");
      Expect(result.draft_rounds == 4,
             "each batched request reports its own verification rounds");
      Expect(result.token_metrics_recorded, "scheduled tokens counted live");
      gufo::server::RecordServerMetrics(*counters, result);
    }
    Expect(counters->total_prompt_tokens.load() - prompt_before == 2 &&
               counters->total_gen_tokens.load() - generated_before == 24 &&
               counters->total_draft_rounds.load() - rounds_before == 8,
           "speculative batches and HTTP completion count each token once");
  }
}

void TestMultiResidentPrefillUsesBoundedWorkUnits() {
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 3;
    auto scheduler =
        MakeScheduler(control, capacity, {.decode_active_tokens = 2});
    const auto result =
        scheduler->Submit({7, 70, 71, 72, 73, 74, 75}, 2, 0.0F).Wait();
    std::vector<std::size_t> chunks;
    for (const auto& event : control->Events()) {
      if (event.kind == EventKind::kPrefill && event.label == 7)
        chunks.push_back(event.count);
    }
    Expect(chunks == std::vector<std::size_t>({3, 3, 1}),
           "idle prefill within the admission interval uses model geometry");
    Expect(
        result.prefill_chunks == 3 && result.active_decode_prefill_chunks == 0,
        "model-sized work units still yield for admission and cancellation");
  }
}

std::vector<std::size_t> PrefillChunks(const FakeControl& control,
                                       TextRunnerToken label) {
  std::vector<std::size_t> chunks;
  for (const auto& event : control.Events())
    if (event.kind == EventKind::kPrefill && event.label == label)
      chunks.push_back(event.count);
  return chunks;
}

void TestLonePrefillStopsOnAdmissionInterval() {
  constexpr std::size_t interval = gufo::server::kAdmissionPrefillTokens;
  for (const auto capacity : {1U, 2U}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4 * interval;
    auto scheduler = MakeScheduler(control, capacity);
    const auto result =
        scheduler->Submit(SharedPrompt(2 * interval + 904, 7, 0), 2, 0.0F)
            .Wait();
    Expect(result.tokens == ExpectedTokens(1, 2),
           "a lone long prefill keeps its trajectory");
    const auto expected =
        capacity == 1 ? std::vector<std::size_t>({2 * interval + 904})
                      : std::vector<std::size_t>({interval, interval, 904});
    Expect(PrefillChunks(*control, 1) == expected,
           "only a free session bounds a lone prefill for admission");
  }
  // An unaligned live frontier leaves eight tokens to the next grid
  // line. The admission interval bounds waiting even across that line
  // when the rest of the prompt fits in one resident pass.
  for (const auto tail : {interval, interval + 1}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 8 * interval;
    control->lone_prefill_tokens = 3 * interval;
    control->block_prefill_label = 8;
    control->resident_prefill_chunk = 2 * interval;
    control->resident_prefill_through = 2 * interval;
    auto scheduler = MakeScheduler(control, 3);
    auto prompt = SharedPrompt(interval - 10, 7, 0);
    const auto first = scheduler->Submit(prompt, 2, 0.0F).Wait();
    prompt.insert(prompt.end(), first.tokens.begin(), first.tokens.end());
    const auto cached = prompt.size();
    prompt.resize(cached + tail, 42);
    auto long_prompt = SharedPrompt(7 * interval, 7, 0);
    long_prompt.front() = 8;
    auto peer = scheduler->Submit(long_prompt, 2, 0.0F);
    control->WaitForPrefill(8);
    auto continuation = scheduler->Submit(prompt, 2, 0.0F);
    control->ReleasePrefill();
    const auto result = continuation.Wait();
    Expect(peer.Wait().tokens == ExpectedTokens(8, 2),
           "a concurrent long peer keeps its trajectory");
    const auto events = control->Events();
    Expect(!events[EventIndex(events, EventKind::kPrefill, 1, 1)].lone,
           "the live suffix starts beside an active long peer");
    Expect(cached == interval - 8 && result.cached_prompt_tokens == cached &&
               result.tokens == ExpectedTokens(1, 2),
           "a short live continuation keeps its prefix and trajectory");
    const auto expected =
        tail == interval
            ? std::vector<std::size_t>({interval - 10, tail})
            : std::vector<std::size_t>({interval - 10, 8, tail - 8});
    Expect(PrefillChunks(*control, 1) == expected,
           "only a complete resident suffix may cross the admission grid");
  }
  // Model passes shorter than the interval still end on its multiples.
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4 * interval;
  control->prefill_capacity = 1000;
  auto scheduler = MakeScheduler(control, 2);
  (void)scheduler->Submit(SharedPrompt(2 * interval + 404, 7, 0), 1, 0.0F)
      .Wait();
  Expect(PrefillChunks(*control, 1) ==
             std::vector<std::size_t>({1000, 1000, interval - 2000, 1000, 1000,
                                       interval - 2000, 404}),
         "admission boundaries are absolute prompt positions");
}

void TestArrivalBesideResidentTail() {
  constexpr std::size_t interval = gufo::server::kAdmissionPrefillTokens;
  constexpr std::size_t limit = 8;
  struct Options {
    std::size_t lone{}, checkpoint{};
    bool mixed{};
  };
  const auto tail_first = [=](std::size_t tail, std::size_t arrival,
                              Options options = {}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 5 * interval;
    control->block_prefill_label = 1;
    control->resident_prefill_chunk = interval;
    control->resident_prefill_through = interval + limit;
    control->lone_prefill_tokens = options.lone;
    TextRequestMetadata metadata;
    if (options.checkpoint) {
      control->snapshot_callback = [] {};
      metadata.cache_prefix_tokens = options.checkpoint;
    }
    auto scheduler = MakeScheduler(control, 4, {.decode_active_tokens = limit},
                                   {.capture_settle_wait = kTestTimeout});
    const auto first_pass = options.checkpoint
                                ? options.checkpoint
                                : std::max(interval, options.lone);
    auto first = scheduler->Submit(SharedPrompt(first_pass + tail, 7, 0), 2,
                                   0.0F, {}, false, metadata);
    control->WaitForPrefill(1);
    auto peer =
        scheduler->Submit(std::vector<TextRunnerToken>(arrival, 2), 2, 0.0F);
    auto other = scheduler->Submit(
        std::vector<TextRunnerToken>(options.mixed ? 1 : arrival, 3), 2, 0.0F);
    control->ReleasePrefill();
    Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
               peer.Wait().tokens == ExpectedTokens(2, 2) &&
               other.Wait().tokens == ExpectedTokens(3, 2),
           "the tail and both arrivals keep their trajectories");
    const auto events = control->Events();
    const auto next = EventIndex(events, EventKind::kPrefill, 1, 1);
    const auto admitted = EventIndex(events, EventKind::kPrefill, 2);
    const auto second = EventIndex(events, EventKind::kPrefill, 3);
    Expect(next < events.size() && admitted < second &&
               second < events.size() &&
               events[EventIndex(events, EventKind::kPrefill, 1)].count ==
                   first_pass,
           "the first pass and arrival order are preserved");
    if (options.mixed)
      Expect(second < next,
             "a mixed group keeps both arrivals ahead of the previous tail");
    return next < admitted;
  };
  Expect(tail_first(limit, limit + 1),
         "an arrival needing more than a bounded chunk waits for the tail");
  Expect(tail_first(limit - 1, limit),
         "a strictly shorter tail finishes before two small arrivals");
  Expect(!tail_first(limit, limit),
         "an arrival of equal length keeps priority");
  Expect(!tail_first(limit, limit - 1), "a smaller arrival keeps priority");
  Expect(!tail_first(limit + 1, limit + 2),
         "a tail beyond the bound takes its normal turn");
  Expect(!tail_first(limit, limit + 1, {.lone = 3 * interval}),
         "an arrival waits at most one lone step");
  Expect(!tail_first(limit, limit + 1, {.mixed = true}),
         "a larger first arrival cannot hide a small arrival");
  // The checkpoint stops a lone prefill eight tokens from the end.
  // Only the first of these two whole suffixes fits the interval.
  Expect(tail_first(limit, limit + 1,
                    {.lone = 3 * interval, .checkpoint = interval - limit}),
         "a checkpoint split within one interval can finish before arrivals");
  Expect(
      !tail_first(limit, limit + 1,
                  {.lone = 3 * interval, .checkpoint = interval - limit + 1}),
      "a larger lone budget still gives arrivals their turn");
}

void TestArrivalDuringLonePrefillWaitsOneInterval() {
  constexpr std::size_t interval = gufo::server::kAdmissionPrefillTokens;
  auto control = std::make_shared<FakeControl>();
  control->max_context = 5 * interval;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  auto long_request =
      scheduler->Submit(SharedPrompt(4 * interval, 7, 0), 2, 0.0F);
  // The queue was empty when the step began; the arrival comes during it.
  control->WaitForPrefill(1);
  auto short_request = scheduler->Submit({2}, 1, 0.0F);
  control->ReleasePrefill();
  Expect(short_request.Wait().tokens == ExpectedTokens(2, 1) &&
             long_request.Wait().tokens == ExpectedTokens(1, 2),
         "both requests keep their trajectories");
  const auto events = control->Events();
  Expect(events[EventIndex(events, EventKind::kPrefill, 1)].count == interval,
         "the step running at arrival ends on the admission interval");
  Expect(EventIndex(events, EventKind::kAdvance, 2) <
             EventIndex(events, EventKind::kPrefill, 1, 1),
         "the arrival's first token precedes the rest of the long prompt");
}

/// A lone prompt on a server with free sessions takes the runner's lone
/// step (Flash-Next's wide pass) instead of the admission interval; a
/// request admitted during that step bounds the next one again, so the
/// arrival waits for one lone step at most.
void TestLonePrefillTakesLoneSteps() {
  constexpr std::size_t interval = gufo::server::kAdmissionPrefillTokens;
  // A prompt of `size` tokens labelled `label`, sharing nothing with others.
  const auto labelled = [](TextRunnerToken label, std::size_t size) {
    std::vector<TextRunnerToken> prompt{label};
    for (std::size_t index = 1; index < size; ++index)
      prompt.push_back(label * 100000 + static_cast<TextRunnerToken>(index));
    return prompt;
  };
  {
    const TextRunnerCapabilities limits{.prefill_alignment = 4,
                                        .lone_prefill_tokens = 96,
                                        .resident_prefill_chunk = 64,
                                        .resident_prefill_through = 68};
    Expect(limits.LonePrefillBudget(8, 140) == 68 &&
               limits.LonePrefillBudget(8, 141) == 96,
           "the final resident pass includes the tail");
    Expect(limits.LonePrefillBudget(7, 136) == 68 &&
               limits.LonePrefillBudget(7, 137) == 96,
           "a partial first group shortens the first pass");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 7 * interval;
    control->lone_prefill_tokens = 3 * interval;
    control->resident_prefill_chunk = 2 * interval;
    control->resident_prefill_through = 2 * interval;
    auto scheduler = MakeScheduler(control, 2);
    const auto serve = [&](TextRunnerToken label, std::size_t size) {
      const auto result =
          scheduler->Submit(labelled(label, size), 2, 0.0F).Wait();
      Expect(result.tokens == ExpectedTokens(label, 2),
             "lone prefill trajectory");
      return PrefillChunks(*control, label);
    };
    Expect(serve(1, 3 * interval) ==
               std::vector<std::size_t>({2 * interval, interval}),
           "a short prompt stays within the resident width");
    Expect(serve(2, 6 * interval) ==
               std::vector<std::size_t>({3 * interval, 3 * interval}),
           "the second step of a long prompt keeps its wide budget");
    auto next = labelled(1, 3 * interval);
    const auto reply = ExpectedTokens(1, 2);
    next.insert(next.end(), reply.begin(), reply.end());
    const auto cached = next.size();
    next.resize(cached + 3 * interval, 42);
    const auto warm = scheduler->Submit(next, 2, 0.0F).Wait();
    Expect(warm.cached_prompt_tokens == cached &&
               PrefillChunks(*control, 1) ==
                   std::vector<std::size_t>(
                       {2 * interval, interval, 2 * interval, interval}),
           "only the uncached suffix needs a prefill budget");
  }
  {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 6 * interval;
    control->lone_prefill_tokens = 3 * interval;
    auto scheduler = MakeScheduler(control, 2);
    const auto result =
        scheduler->Submit(SharedPrompt(4 * interval + 904, 7, 0), 2, 0.0F)
            .Wait();
    Expect(result.tokens == ExpectedTokens(1, 2),
           "a lone prompt keeps its trajectory in lone steps");
    Expect(PrefillChunks(*control, 1) ==
               std::vector<std::size_t>({3 * interval, interval + 904}),
           "a lone prompt takes the runner's lone steps");
  }
  {
    // A long arrival during the first lone step (longer than the short
    // priority limit, so the two take round-robin turns): both then step on
    // the admission interval.
    auto control = std::make_shared<FakeControl>();
    control->max_context = 8 * interval;
    // Flash-Next's lone chunk is 6,016 rows: not on the interval.
    control->lone_prefill_tokens = 3 * interval - 128;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 3);
    auto first = scheduler->Submit(SharedPrompt(6 * interval, 7, 0), 2, 0.0F);
    control->WaitForPrefill(1);
    auto second = scheduler->Submit(labelled(8, 6 * interval + 100), 2, 0.0F);
    control->ReleasePrefill();
    Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
               second.Wait().tokens == ExpectedTokens(8, 2),
           "both requests keep their trajectories");
    const auto chunks = PrefillChunks(*control, 1);
    Expect(chunks.size() >= 2 && chunks[0] == 3 * interval - 128,
           "the step running at arrival is the lone step");
    // The next step is bounded; once the peer is done the prompt is lone
    // again and may take lone steps.
    Expect(chunks.size() >= 2 && chunks[1] == interval + 128,
           "after an arrival the prompt's next step is bounded and runs to "
           "the next interval multiple plus one interval");
    const auto events = control->Events();
    // Once the first prompt is done the peer may be lone in turn.
    Expect(!events[EventIndex(events, EventKind::kPrefill, 8)].lone,
           "a step beside another prompt is not lone");
    Expect(events[EventIndex(events, EventKind::kPrefill, 1)].lone &&
               !events[EventIndex(events, EventKind::kPrefill, 1, 1)].lone,
           "the runner sees which steps are lone");
    Expect(EventIndex(events, EventKind::kPrefill, 8) <
               EventIndex(events, EventKind::kPrefill, 1, 1),
           "the arrival prefills before the prompt's next step");
    Expect(PrefillChunks(*control, 8).front() <= interval,
           "a peer prompt beside a prefilling one takes no lone step");
  }
  {
    // A decoder beside the prompt: never lone.
    auto control = std::make_shared<FakeControl>();
    control->max_context = 8 * interval;
    control->lone_prefill_tokens = 3 * interval;
    auto scheduler = MakeScheduler(control, 2);
    auto decoder = scheduler->Submit({2}, 64, 0.0F);
    auto prompt = scheduler->Submit(SharedPrompt(4 * interval, 7, 0), 2, 0.0F);
    (void)decoder.Wait();
    (void)prompt.Wait();
    const auto chunks = PrefillChunks(*control, 1);
    Expect(!chunks.empty() && chunks[0] <= interval,
           "a prompt beside a decoder does not take a lone step");
  }
  {
    // Three long prompts filling every session: no free session bounds
    // them, but none is lone, so the runner keeps narrow passes.
    auto control = std::make_shared<FakeControl>();
    control->max_context = 8 * interval;
    control->lone_prefill_tokens = 3 * interval;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 3);
    auto a = scheduler->Submit(labelled(1, 4 * interval), 2, 0.0F);
    control->WaitForPrefill(1);
    auto b = scheduler->Submit(labelled(2, 4 * interval), 2, 0.0F);
    auto c = scheduler->Submit(labelled(3, 4 * interval), 2, 0.0F);
    control->ReleasePrefill();
    (void)a.Wait();
    (void)b.Wait();
    (void)c.Wait();
    const auto events = control->Events();
    for (const TextRunnerToken label : {2, 3}) {
      const auto first = EventIndex(events, EventKind::kPrefill, label);
      Expect(first < events.size() && !events[first].lone,
             "a prompt admitted beside others starts with a non-lone step");
    }
    Expect(!events[EventIndex(events, EventKind::kPrefill, 1, 1)].lone,
           "the first prompt's next step beside two peers is not lone");
  }
}

void TestArrivalDoesNotWaitForAnotherLongChunk() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    control->batched_multi_token_decode = speculative;
    control->supports_batched_advance = speculative;
    control->prefill_capacity = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
    auto long_request = scheduler->Submit(
        {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 4, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit({2}, 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1),
           "the arrival produces its independent first token");
    Expect(long_request.Wait().tokens == ExpectedTokens(1, 4),
           "the interrupted prefill retains its trajectory");
    const auto events = control->Events();
    const auto second_long = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(EventIndex(events, EventKind::kPrefill, 2) < second_long,
           "a newcomer prefills before another chunk of the previous request");
    Expect(EventIndex(events, EventKind::kAdvance, 2) < second_long,
           "a ready short request does not wait to batch with a distant peer");
  }
}

void TestLongPrefillsKeepWideFairTurns() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit(
      {2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30}, 2, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2),
         "interleaved prefills preserve both outputs");
  const auto events = control->Events();
  const auto a = EventIndex(events, EventKind::kPrefill, 1, 1);
  const auto b = EventIndex(events, EventKind::kPrefill, 2);
  const auto next_b = EventIndex(events, EventKind::kPrefill, 2, 1);
  Expect(b < a && a < next_b,
         "the newcomer gets one turn, then the older prefill progresses");
  Expect(
      events[a].count == 4 && events[b].count == 4 && events[next_b].count == 4,
      "long waiting prefills keep wide chunks before any decoder is ready");
}

void TestShortArrivalBehindWaitingPrefill() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 3, {.decode_active_tokens = 2});
  auto first = scheduler->Submit(
      {1, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20}, 2, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26}, 2, 0.0F);
  auto short_request = scheduler->Submit({3}, 1, 0.0F);
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 2) &&
             second.Wait().tokens == ExpectedTokens(2, 2) &&
             short_request.Wait().tokens == ExpectedTokens(3, 1),
         "three independent requests preserve their outputs");
  const auto events = control->Events();
  const auto second_start = EventIndex(events, EventKind::kPrefill, 2);
  Expect(events[second_start].count == 2,
         "a long peer gets bounded work ahead of a waiting short request");
  Expect(second_start < EventIndex(events, EventKind::kPrefill, 3) &&
             EventIndex(events, EventKind::kAdvance, 3) <
                 EventIndex(events, EventKind::kPrefill, 1, 1),
         "the short newcomer gets its first token without repeating the round");
}

std::vector<TextRunnerToken> LabeledPrompt(TextRunnerToken label,
                                           std::size_t size) {
  std::vector<TextRunnerToken> prompt{label};
  for (std::size_t index = 1; index < size; ++index)
    prompt.push_back(label * 1000 + static_cast<TextRunnerToken>(index));
  return prompt;
}

TextSchedulerPolicy ShortPriorityPolicy(std::size_t tokens) {
  TextSchedulerPolicy policy;
  policy.short_prefill_priority_tokens = tokens;
  return policy;
}

void TestShortPrefillRunsBeforeLongChunks() {
  for (const std::size_t priority : {6U, 0U}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 4;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2},
                                   ShortPriorityPolicy(priority));
    auto long_request = scheduler->Submit(LabeledPrompt(1, 20), 2, 0.0F);
    control->WaitForPrefill(1);
    auto short_request = scheduler->Submit(LabeledPrompt(2, 5), 1, 0.0F);
    control->ReleasePrefill();
    Expect(short_request.Wait().tokens == ExpectedTokens(2, 1) &&
               long_request.Wait().tokens == ExpectedTokens(1, 2),
           "prioritized prefills preserve both outputs");
    const auto events = control->Events();
    const auto next_long = EventIndex(events, EventKind::kPrefill, 1, 1);
    Expect(next_long < events.size(), "the long prefill takes a second turn");
    if (priority != 0) {
      Expect(PrefillChunks(*control, 2) == std::vector<std::size_t>({4, 1}) &&
                 EventIndex(events, EventKind::kAdvance, 2) < next_long,
             "a short prefill finishes before the long prefill's next chunk");
      Expect(events[next_long].count == 4,
             "the long prefill resumes wide chunks once no short peer waits");
    } else {
      Expect(next_long < EventIndex(events, EventKind::kPrefill, 2, 1) &&
                 events[next_long].count == 2,
             "a zero limit keeps round-robin turns");
    }
  }
}

void TestShortPriorityBypassIsBounded() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4, {.decode_active_tokens = 2},
                                 ShortPriorityPolicy(6));
  auto long_request = scheduler->Submit(LabeledPrompt(1, 30), 2, 0.0F);
  control->WaitForPrefill(1);
  std::vector<TextGenerationScheduler::Request> shorts;
  for (const TextRunnerToken label : {2, 3, 4})
    shorts.push_back(scheduler->Submit(LabeledPrompt(label, 6), 1, 0.0F));
  control->ReleasePrefill();
  for (std::size_t index = 0; index < shorts.size(); ++index)
    Expect(shorts[index].Wait().tokens ==
               ExpectedTokens(static_cast<TextRunnerToken>(index + 2), 1),
           "each short request keeps its output");
  Expect(long_request.Wait().tokens == ExpectedTokens(1, 2),
         "the bypassed long request keeps its output");
  const auto events = control->Events();
  const auto long_turn = EventIndex(events, EventKind::kPrefill, 1, 1);
  Expect(long_turn < events.size(), "the long prefill takes a second turn");
  Expect(EventIndex(events, EventKind::kAdvance, 2) < long_turn &&
             EventIndex(events, EventKind::kAdvance, 3) < long_turn,
         "short prefills run out of turn ahead of the long prefill");
  // Requests 2 and 3 ran 2 + 4 tokens out of turn; request 4 still waits.
  Expect(PrefillChunks(*control, 2) == std::vector<std::size_t>({4, 2}) &&
             PrefillChunks(*control, 3) == std::vector<std::size_t>({2, 4}),
         "short prefills run out of turn up to the bypass limit");
  Expect(events[long_turn].count == 2 &&
             long_turn < EventIndex(events, EventKind::kPrefill, 4, 1),
         "after the bypass limit the long prefill gets one bounded turn");
  const auto long_chunks = PrefillChunks(*control, 1);
  Expect(long_chunks.size() > 2 && long_chunks[2] == 4,
         "the long prefill widens again once every short peer is done");
}

void TestCancelledShortPickIsNotCounted() {
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 4;
  control->block_prefill_label = 1;
  control->next_prefill_gates = {{2, 4}};
  auto scheduler = MakeScheduler(control, 4, {.decode_active_tokens = 2},
                                 ShortPriorityPolicy(6));
  auto long_request = scheduler->Submit(LabeledPrompt(1, 30), 2, 0.0F);
  control->WaitForPrefill(1);
  auto cancelled = scheduler->Submit(LabeledPrompt(2, 9), 1, 0.0F);
  auto finished = scheduler->Submit(LabeledPrompt(3, 6), 1, 0.0F);
  control->ReleasePrefill();
  // Request 3 (6 tokens) runs both passes out of turn ahead of request 2 (9
  // tokens, over the limit), which then takes its own turn. Its second pass
  // is an out-of-turn pick ahead of the long prefill; were it counted,
  // request 4 would reach the limit before its last token.
  control->WaitForPrefill(2);
  auto waiting = scheduler->Submit(LabeledPrompt(4, 5), 1, 0.0F);
  cancelled.Cancel();
  control->ReleasePrefill();
  Expect(cancelled.Wait().cancelled, "the short prefill is cancelled");
  Expect(finished.Wait().tokens == ExpectedTokens(3, 1) &&
             waiting.Wait().tokens == ExpectedTokens(4, 1) &&
             long_request.Wait().tokens == ExpectedTokens(1, 2),
         "the remaining requests keep their outputs");
  const auto events = control->Events();
  Expect(PrefillChunks(*control, 3) == std::vector<std::size_t>({4, 2}) &&
             PrefillChunks(*control, 2) == std::vector<std::size_t>({4, 4}) &&
             EventIndex(events, EventKind::kPrefill, 3, 1) <
                 EventIndex(events, EventKind::kPrefill, 2),
         "the shorter request runs out of turn before the cancelled one");
  Expect(PrefillChunks(*control, 4) == std::vector<std::size_t>({4, 1}),
         "the waiting request finishes with out-of-turn picks");
  const auto long_turn = EventIndex(events, EventKind::kPrefill, 1, 1);
  Expect(long_turn < events.size() &&
             EventIndex(events, EventKind::kAdvance, 4) < long_turn,
         "a cancelled pick leaves the waiting short request its priority");
}

void TestDecodeActivePrefillIsBounded(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens),
         "active decoder preserves its isolated trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "chunked prefill preserves the new request trajectory");

  const auto events = control->Events();
  std::size_t previous_b_prefill = events.size();
  std::size_t b_prefill_chunks = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 2) {
      continue;
    }
    Expect(events[index].count <= 2,
           "active-decode prefill respects its token budget");
    if (previous_b_prefill != events.size()) {
      bool a_advanced = false;
      for (std::size_t between = previous_b_prefill + 1; between < index;
           ++between) {
        a_advanced =
            a_advanced || (events[between].kind == EventKind::kAdvance &&
                           events[between].label == 1);
      }
      Expect(a_advanced, "an active decoder advances between prefill chunks");
    }
    previous_b_prefill = index;
    ++b_prefill_chunks;
  }
  Expect(b_prefill_chunks == 4,
         "long active-decode prompt is split into bounded chunks");
  Expect(result_b.prefill_chunks == 4 && result_b.prefill_tokens == 7 &&
             result_b.active_decode_prefill_chunks == 4 &&
             result_b.max_prefill_chunk_tokens == 2 &&
             result_b.max_consecutive_active_prefill_chunks == 1,
         "chunk metrics capture the selected active-decode policy");
}

void TestPrefillYieldsToEveryDueDecoder(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 3, {.decode_active_tokens = 2});

  const std::size_t output_tokens = multi_token ? 30 : 10;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  // Hold A before it can finish while the submitting thread is descheduled.
  // Queue both peers before releasing it, so both decoders are still due
  // between C's prefill chunks, regardless of host scheduling.
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, output_tokens, 0.0F);
  auto request_c = scheduler->Submit({3, 30, 31, 32, 33, 34, 35}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens) &&
             result_b.tokens == ExpectedTokens(2, output_tokens) &&
             result_c.tokens == ExpectedTokens(3, 2),
         "all mixed prefill/decode trajectories remain isolated");

  const auto events = control->Events();
  std::size_t previous_c_prefill = events.size();
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind != EventKind::kPrefill || events[index].label != 3) {
      continue;
    }
    if (previous_c_prefill != events.size()) {
      bool a_advanced = false;
      bool b_advanced = false;
      for (std::size_t between = previous_c_prefill + 1; between < index;
           ++between) {
        if (events[between].kind == EventKind::kAdvance) {
          a_advanced = a_advanced || events[between].label == 1;
          b_advanced = b_advanced || events[between].label == 2;
        }
      }
      Expect(a_advanced && b_advanced,
             "every due decoder advances before another prefill chunk");
    }
    previous_c_prefill = index;
  }
  Expect(result_c.max_consecutive_active_prefill_chunks == 1,
         "scheduler never runs consecutive chunks while decode is due");
}

void TestSlowPrefillChunkBuysDecodeTime(bool multi_token, bool batched) {
  auto control = std::make_shared<FakeControl>();
  control->multi_token_decode = multi_token;
  control->batched_multi_token_decode = batched;
  control->supports_batched_advance = multi_token;
  control->block_advance_label = 1;
  // Each prompt chunk of B costs far more device time than a decode round,
  // as a bounded chunk deep in a long prompt does on the GPU.
  control->slow_prefill_label = 2;
  control->slow_prefill_time = std::chrono::milliseconds(60);
  control->slow_advance_time = std::chrono::milliseconds(5);
  auto scheduler =
      MakeScheduler(control, 2,
                    {.decode_active_tokens = 2,
                     .decode_time_share_min = std::chrono::milliseconds(10)});

  // Within the fake 128 context; the fake emits one token per advance, so A
  // outlasts B's four chunks.
  const std::size_t output_tokens = 100;
  auto request_a = scheduler->Submit({1}, output_tokens, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 2, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, output_tokens) &&
             result_b.tokens == ExpectedTokens(2, 2),
         "time-shared decode keeps both trajectories isolated");

  const auto events = control->Events();
  std::vector<std::size_t> b_chunks;
  std::size_t last_a = 0;
  for (std::size_t index = 0; index < events.size(); ++index) {
    if (events[index].kind == EventKind::kPrefill && events[index].label == 2)
      b_chunks.push_back(index);
    if (events[index].kind == EventKind::kAdvance && events[index].label == 1)
      last_a = index;
  }
  Expect(b_chunks.size() == 4, "B prefills in bounded chunks");
  Expect(b_chunks.back() < last_a,
         "B's prompt finishes while A is still decoding");
  for (std::size_t chunk = 1; chunk < b_chunks.size(); ++chunk) {
    std::size_t a_rounds = 0;
    for (std::size_t index = b_chunks[chunk - 1] + 1; index < b_chunks[chunk];
         ++index) {
      a_rounds +=
          events[index].kind == EventKind::kAdvance && events[index].label == 1;
    }
    // A 60 ms chunk buys about 12 rounds of 5 ms; allow host jitter.
    Expect(a_rounds > 1, "a slow prefill chunk gives the decoder more rounds");
    Expect(a_rounds <= 40, "the decoder's turn ends when its time is spent");
  }
}

void TestNonIncrementalRunnerFallsBackSafely() {
  auto control = std::make_shared<FakeControl>();
  control->incremental_prefill = false;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20, 21, 22, 23}, 2, 0.0F);
  control->ReleaseAdvance();

  Expect(request_a.Wait().tokens == ExpectedTokens(1, 8),
         "fallback preserves the active decoder trajectory");
  const auto result_b = request_b.Wait();
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "fallback preserves the admitted request trajectory");
  Expect(
      !result_b.incremental_prefill_supported && result_b.prefill_chunks == 1 &&
          result_b.max_prefill_chunk_tokens == 5 &&
          result_b.prefill_fallback_reason == "incremental_prefill_unavailable",
      "non-incremental runners report their full-prefill fallback");
}

void TestPendingLimitsRejectBeforeStateAdmission() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 1,
                                     .max_pending_requests_per_client = 1,
                                 });

  auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                  ClientMetadata("queued-client"));

  bool rejected = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                            ClientMetadata("third-client"));
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kQueueFull;
  }
  Expect(rejected, "full pending queue rejects before admission");
  Expect(control->states_bound.load(std::memory_order_relaxed) == 1,
         "rejected request cannot acquire another runner state");

  control->ReleaseAdvance();
  Expect(active.Wait().tokens == ExpectedTokens(1, 4) &&
             queued.Wait().tokens == ExpectedTokens(2, 1),
         "accepted work survives a queue rejection");
}

void TestTwoModelsShareServerLimits() {
  TextSchedulerPolicy policy{
      .max_pending_requests = 2,
      .max_pending_requests_per_client = 1,
      .max_buffered_output_bytes_total = 12,
      .server_budget = gufo::server::MakeTextServerBudget(12, 2)};
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto first = MakeScheduler(control, 1, {}, policy);
  auto second = MakeScheduler(std::make_shared<FakeControl>(), 1, {}, policy);
  auto active = first->Submit({1}, 4, 0.0F, {}, true, ClientMetadata("active"));
  control->WaitForAdvance(1);
  auto queued = first->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("a"));
  const auto refused = [&](const char* client,
                           TextGenerationErrorCode expected) {
    try {
      (void)second->Submit({4}, 1, 0.0F, {}, false, ClientMetadata(client));
    } catch (const TextGenerationError& error) {
      return error.code() == expected;
    }
    return false;
  };
  Expect(refused("a", TextGenerationErrorCode::kClientQueueFull),
         "client quota spans models");
  auto also_queued =
      first->Submit({3}, 1, 0.0F, {}, false, ClientMetadata("b"));
  Expect(refused("c", TextGenerationErrorCode::kQueueFull),
         "pending limit spans models");
  control->ReleaseAdvance();
  (void)queued.Wait();
  (void)also_queued.Wait();
  Expect(second->buffered_output_bytes() == 12,
         "unread output shares the server budget");
  (void)active.Wait();
  Expect(second->buffered_output_bytes() == 0,
         "consuming output releases shared bytes");
  Expect(second->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("a"))
                 .Wait()
                 .tokens == ExpectedTokens(4, 1),
         "the other model can reuse the released queue quota");
}

void TestPendingClientsAreRoundRobinAndIndividuallyBounded() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_pending_requests = 4,
                                     .max_pending_requests_per_client = 2,
                                 });

  auto active = scheduler->Submit({1}, 3, 0.0F, {}, false,
                                  ClientMetadata("active-client"));
  control->WaitForAdvance(1);
  auto client_a_first =
      scheduler->Submit({2}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_a_second =
      scheduler->Submit({3}, 1, 0.0F, {}, false, ClientMetadata("client-a"));
  auto client_b =
      scheduler->Submit({4}, 1, 0.0F, {}, false, ClientMetadata("client-b"));

  bool client_rejected = false;
  try {
    (void)scheduler->Submit({5}, 1, 0.0F, {}, false,
                            ClientMetadata("client-a"));
  } catch (const TextGenerationError& error) {
    client_rejected = error.code() == TextGenerationErrorCode::kClientQueueFull;
  }
  Expect(client_rejected, "one client cannot monopolize the pending queue");

  control->ReleaseAdvance();
  (void)active.Wait();
  (void)client_a_first.Wait();
  (void)client_a_second.Wait();
  (void)client_b.Wait();

  const auto events = control->Events();
  const std::size_t a_first = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_second = EventIndex(events, EventKind::kPrefill, 3);
  const std::size_t b_first = EventIndex(events, EventKind::kPrefill, 4);
  Expect(a_first < b_first && b_first < a_second,
         "pending clients rotate before one client receives another admission");
}

void TestExpiredQueuedRequestNeverConsumesState() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto active = scheduler->Submit({1}, 3, 0.0F);
  control->WaitForAdvance(1);
  auto expired = scheduler->Submit(
      {2}, 1, 0.0F, {}, false,
      TextRequestMetadata{
          .client_id = "expired-client",
          .deadline = TextGenerationScheduler::Clock::now() -
                      std::chrono::milliseconds{1},
          .request_start = TextGenerationScheduler::Clock::now(),
      });
  control->ReleaseAdvance();

  bool deadline_reported = false;
  try {
    (void)expired.Wait();
  } catch (const TextGenerationError& error) {
    deadline_reported =
        error.code() == TextGenerationErrorCode::kDeadlineExceeded;
  }
  Expect(deadline_reported, "expired queued work reports a stable deadline");
  Expect(active.Wait().tokens == ExpectedTokens(1, 3),
         "expired queued work does not disturb active generation");
  Expect(control->states_bound.load(std::memory_order_relaxed) == 1,
         "expired queued work never creates or acquires another state");
}

void TestSlowConsumerOutputIsBoundedAndReclaimed() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_buffered_output_bytes_per_request = 4,
                                     .max_buffered_output_bytes_total = 4,
                                 });

  auto request = scheduler->Submit({5}, 5, 0.0F, {}, true);
  std::mutex callback_mutex;
  std::condition_variable callback_condition;
  bool callback_entered = false;
  bool release_callback = false;
  bool backpressure_reported = false;
  std::jthread consumer([&] {
    try {
      (void)request.Wait([&](std::string_view) {
        std::unique_lock<std::mutex> lock(callback_mutex);
        callback_entered = true;
        control->ReleaseAdvance();
        callback_condition.notify_all();
        callback_condition.wait(lock, [&] { return release_callback; });
        return true;
      });
    } catch (const TextGenerationError& error) {
      backpressure_reported =
          error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
  });

  {
    std::unique_lock<std::mutex> lock(callback_mutex);
    const bool entered = callback_condition.wait_for(
        lock, kTestTimeout, [&] { return callback_entered; });
    Expect(entered, "slow consumer receives its first output piece");
  }
  control->WaitForInvalidations(1);
  {
    const std::lock_guard<std::mutex> lock(callback_mutex);
    release_callback = true;
  }
  callback_condition.notify_all();
  consumer.join();

  Expect(backpressure_reported,
         "bounded output queue fails a persistently slow consumer");
  Expect(scheduler->buffered_output_bytes() == 0,
         "failed slow-consumer output is fully reclaimed");
  Expect(scheduler->max_buffered_output_bytes() <= 4,
         "server-wide buffered output never exceeds its declared limit");

  const auto replacement = scheduler->Submit({6}, 2, 0.0F).Wait();
  Expect(replacement.tokens == ExpectedTokens(6, 2),
         "state is reusable after output backpressure cancellation");
}

// A full server-wide output total charges only lagging streams: a stream
// whose consumer keeps up stays within its fair share (the total over the
// sessions) and is not failed because another stream's unread output filled
// the total.
void TestFullOutputTotalSparesKeptUpStream() {
  auto control = std::make_shared<FakeControl>();
  // Three-byte pieces; the fair share (12 / 2 sessions) holds two of them.
  auto scheduler =
      MakeScheduler(control, 2, {},
                    {
                        .max_buffered_output_bytes_per_request = 12,
                        .max_buffered_output_bytes_total = 12,
                    });
  auto lagging = scheduler->Submit({1}, 4, 0.0F, {}, true);
  // The lagging stream completes without a read: its output fills the total.
  const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
  while (lagging.phase() != TextRequestPhase::kTerminal &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->buffered_output_bytes() == 12,
         "the lagging stream's unread output fills the total");
  // Slow enough that the consumer always keeps within its fair share.
  control->slow_advance_time = std::chrono::milliseconds(50);
  auto kept_up = scheduler->Submit({2}, 6, 0.0F, {}, true);
  std::string output;
  try {
    const auto result = kept_up.Wait([&](std::string_view piece) {
      output += piece;
      return true;
    });
    Expect(result.tokens == ExpectedTokens(2, 6) && !result.cancelled,
           "a kept-up stream completes while the total is full");
  } catch (const TextGenerationError& error) {
    Expect(false, std::string("a kept-up stream was failed: ") + error.what());
  }
  Expect(output == "200201202203204205", "the kept-up stream's text arrives");
  std::string lagged;
  Expect(lagging.Wait([&](std::string_view piece) {
                  lagged += piece;
                  return true;
                }).tokens == ExpectedTokens(1, 4) &&
             lagged == "100101102103",
         "the lagging stream keeps its output");
  Expect(scheduler->buffered_output_bytes() == 0,
         "consumed output leaves no reserved capacity");
}

// A row reservation that fails at admission although the admission check
// passed (a shared-block copy it does not count) waits for the residents
// instead of failing the request.
void TestAdmissionReservationWaitsForResidents() {
  auto control = std::make_shared<FakeControl>();
  control->row_pool = std::make_shared<gufo::hip::KvBlockAllocator>(64);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 2);
  auto resident = scheduler->Submit({1}, 6, 0.0F);
  control->WaitForPrefill(1);
  control->refused_reservations = 1;
  auto admitted = scheduler->Submit({2}, 6, 0.0F);
  control->ReleasePrefill();
  Expect(resident.Wait().tokens == ExpectedTokens(1, 6),
         "the resident completes");
  try {
    Expect(admitted.Wait().tokens == ExpectedTokens(2, 6),
           "the refused admission completes after waiting");
  } catch (const std::exception& error) {
    Expect(false, std::string("a refused admission reservation failed: ") +
                      error.what());
  }
  Expect(control->refused_reservations == 0,
         "the admission reservation was refused once");
}

void TestGeneratedOutputLimitAppliesWithoutStreaming() {
  auto control = std::make_shared<FakeControl>();
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 1, {},
                                 {
                                     .max_output_bytes_per_request = 4,
                                 });

  bool output_limit_reported = false;
  try {
    (void)scheduler->Submit({7}, 3, 0.0F).Wait();
  } catch (const TextGenerationError& error) {
    output_limit_reported =
        error.code() == TextGenerationErrorCode::kOutputLimit;
  }
  Expect(output_limit_reported,
         "non-streaming generation obeys its output byte limit");
  Expect(control->device_probes == 0 && !scheduler->device_lost(),
         "a scheduler-classified failure never probes the device");
}

void TestCompletedAbandonedStreamReleasesOutputBudget() {
  for (const bool replace_handle : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 2;
    auto scheduler =
        MakeScheduler(control, 1, {},
                      {
                          .max_buffered_output_bytes_per_request = 3,
                          .max_buffered_output_bytes_total = 3,
                      });

    TextGenerationScheduler::Request barrier;
    {
      auto abandoned = scheduler->Submit({1}, 1, 0.0F, {}, true);
      barrier = scheduler->Submit({2}, 1, 0.0F);
      // The next request cannot enter this single runner until the first has
      // completed. Leave its streamed token unread, as when HTTP headers fail.
      control->WaitForPrefill(2);
      Expect(abandoned.phase() == TextRequestPhase::kTerminal &&
                 scheduler->buffered_output_bytes() == 3,
             "completed stream retains its unread output before abandonment");
      if (replace_handle)
        abandoned = {};
    }
    control->ReleasePrefill();
    Expect(barrier.Wait().tokens == ExpectedTokens(2, 1),
           "abandoning completed output leaves the active request usable");

    std::string output;
    TextGenerationScheduler::Result replacement;
    try {
      replacement = scheduler->Submit({3}, 1, 0.0F, {}, true)
                        .Wait([&](std::string_view piece) {
                          output += piece;
                          return true;
                        });
    } catch (const TextGenerationError& error) {
      Expect(false,
             std::string("replacement stream failed after abandonment: ") +
                 error.what());
    }
    Expect(replacement.tokens == ExpectedTokens(3, 1) && output == "300" &&
               !replacement.cancelled,
           "replacement stream can reuse abandoned output capacity");
    Expect(scheduler->buffered_output_bytes() == 0,
           "abandoned and consumed output leave no reserved capacity");
  }
}

void TestCompletedStreamOutlivesScheduler() {
  for (const bool consume : {false, true}) {
    TextGenerationScheduler::Request request;
    {
      auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
      request = scheduler->Submit({1}, 1, 0.0F, {}, true);
      // Completion of later work proves this unread stream is already done.
      (void)scheduler->Submit({2}, 1, 0.0F).Wait();
      Expect(request.phase() == TextRequestPhase::kTerminal,
             "stream completes before its scheduler is destroyed");
    }
    if (consume) {
      std::string output;
      const auto result = request.Wait([&](std::string_view piece) {
        output += piece;
        return true;
      });
      Expect(result.tokens == ExpectedTokens(1, 1) && output == "100" &&
                 !result.cancelled,
             "completed output remains readable after scheduler destruction");
    }
    // Both unread and consumed requests release their final owner here.
  }
}

void TestMidGenerationAdmissionAndIsolatedTrajectories() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1, 10}, 4, 0.0F, {}, true);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 2, 0.0F, {}, true);
  control->ReleaseAdvance();

  std::vector<std::string> pieces_a;
  const auto result_a = request_a.Wait([&](std::string_view piece) {
    pieces_a.emplace_back(piece);
    return true;
  });
  std::vector<std::string> pieces_b;
  const auto result_b = request_b.Wait([&](std::string_view piece) {
    pieces_b.emplace_back(piece);
    return true;
  });

  Expect(result_a.tokens == ExpectedTokens(1, 4),
         "request A follows its isolated greedy trajectory");
  Expect(result_b.tokens == ExpectedTokens(2, 2),
         "request B follows its isolated greedy trajectory");
  Expect(pieces_a.size() == 4 && pieces_b.size() == 2,
         "each client receives only its own token pieces");

  const auto events = control->Events();
  const std::size_t b_prefill = EventIndex(events, EventKind::kPrefill, 2);
  const std::size_t a_last_advance =
      EventIndex(events, EventKind::kAdvance, 1, 3);
  Expect(b_prefill < a_last_advance,
         "request B begins prefill before request A completes");
}

void TestMidGenerationRequestJoinsNextDecodeBatch() {
  auto control = std::make_shared<FakeControl>();
  control->supports_batched_advance = true;
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 2);

  auto request_a = scheduler->Submit({1}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2}, 4, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  Expect(result_a.tokens == ExpectedTokens(1, 8) &&
             result_b.tokens == ExpectedTokens(2, 4),
         "dynamic batching preserves both isolated trajectories");

  bool joined = false;
  for (const auto& labels : control->AdvanceBatches()) {
    joined = joined || labels == std::vector<TextRunnerToken>({1, 2}) ||
             labels == std::vector<TextRunnerToken>({2, 1});
  }
  Expect(joined,
         "request B joins request A at a decode boundary after prefill");
  Expect(result_a.physical_execution_width == 2 &&
             result_b.physical_execution_width == 2 &&
             result_a.execution_plan == "batched-w2" &&
             result_b.execution_plan == "batched-w2",
         "joined requests report the real W=2 execution plan");
}

void TestFifoReplacementAdmissionWithOneSlot() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  auto scheduler = MakeScheduler(control, 1);

  auto request_a = scheduler->Submit({1, 10}, 2, 0.0F);
  control->WaitForAdvance(1);
  auto request_b = scheduler->Submit({2, 20}, 1, 0.0F);
  auto request_c = scheduler->Submit({3, 30}, 1, 0.0F);
  control->ReleaseAdvance();

  const auto result_a = request_a.Wait();
  const auto result_b = request_b.Wait();
  const auto result_c = request_c.Wait();
  Expect(!result_a.cancelled && !result_b.cancelled && !result_c.cancelled,
         "all FIFO requests complete");

  std::vector<TextRunnerToken> prefill_order;
  for (const auto& event : control->Events()) {
    if (event.kind == EventKind::kPrefill) {
      prefill_order.push_back(event.label);
    }
  }
  Expect(prefill_order == std::vector<TextRunnerToken>({1, 2, 3}),
         "replacement admission preserves FIFO order");
}

void TestServerMetricsAreLive() {
  const auto read = [](const auto& value) {
    return value.load(std::memory_order_relaxed);
  };
  const auto prompt_before = read(counters->total_prompt_tokens);
  const auto generated_before = read(counters->total_gen_tokens);
  const auto processing_before = read(counters->requests_processing);
  const auto deferred_before = read(counters->requests_deferred);
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 3, 0.0F);
    control->WaitForAdvance(1);
    Expect(read(counters->total_prompt_tokens) - prompt_before == 2,
           "prompt tokens are counted when prefill executes");
    Expect(read(counters->total_gen_tokens) - generated_before == 1,
           "generated tokens are counted before the request completes");
    Expect(read(counters->requests_processing) - processing_before == 1,
           "the running request is reported");

    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(read(counters->requests_deferred) - deferred_before == 1,
           "the waiting request is reported");
    control->ReleaseAdvance();
    const auto active_result = active.Wait();
    const auto queued_result = queued.Wait();
    Expect(active_result.tokens.size() == 3, "active request completes");
    Expect(queued_result.tokens.size() == 1, "queued request completes");
    Expect(active_result.token_metrics_recorded &&
               queued_result.token_metrics_recorded,
           "scheduler results identify live token accounting");
    gufo::server::RecordServerMetrics(*counters, active_result);
    gufo::server::RecordServerMetrics(*counters, queued_result);
    Expect(read(counters->total_prompt_tokens) - prompt_before == 4,
           "HTTP completion does not count the prompt again");
    Expect(read(counters->total_gen_tokens) - generated_before == 4,
           "every generated token is counted once");
  }
  Expect(read(counters->requests_processing) == processing_before &&
             read(counters->requests_deferred) == deferred_before,
         "a stopped scheduler withdraws its load");
}

void TestMetricsDuringCacheAdmission() {
  for (const bool cancel : {false, true}) {
    const auto processing_before = counters->requests_processing.load();
    const auto deferred_before = counters->requests_deferred.load();
    auto control = std::make_shared<FakeControl>();
    std::binary_semaphore entered(0), release(0);
    std::atomic<bool> arm{false};
    control->on_admission = [&] {
      if (arm.exchange(false)) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2);
    const auto first = scheduler->Submit({1, 10}, 1, 0.0F).Wait();
    Expect(first.tokens == ExpectedTokens(1, 1), "first request completes");
    Expect(counters->requests_processing.load() == processing_before,
           "completed requests retire before Wait returns");

    arm.store(true);
    auto next = scheduler->Submit({1, 10, 100, 11}, 1, 0.0F);
    Expect(entered.try_acquire_for(kTestTimeout),
           "continuation admission binds the restored runner state");
    Expect(counters->requests_processing.load() == processing_before + 1 &&
               counters->requests_deferred.load() == deferred_before,
           "cache preparation remains visible as processing");
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    Expect(counters->requests_deferred.load() == deferred_before + 1,
           "requests waiting behind cache preparation remain deferred");
    if (cancel) {
      next.Cancel();
      queued.Cancel();
    }
    release.release();
    const auto result = next.Wait();
    const auto queued_result = queued.Wait();
    Expect(result.cancelled == cancel && queued_result.cancelled == cancel,
           "admission and queued cancellation preserve request outcomes");
    if (!cancel)
      Expect(result.cache_hit && result.cached_prompt_tokens == 3,
             "continuation still reuses the live frontier");
    Expect(counters->requests_processing.load() == processing_before &&
               counters->requests_deferred.load() == deferred_before,
           "completion and cancellation retire their gauges exactly once");
  }
  auto scheduler = MakeScheduler(std::make_shared<FakeControl>(), 1);
  TextRequestMetadata metadata;
  metadata.prompt_context = std::make_shared<gufo::server::TextPromptContext>();
  bool failed = false;
  try {
    (void)scheduler->Submit({3}, 1, 0.0F, {}, false, metadata).Wait();
  } catch (const std::invalid_argument&) {
    failed = true;
  }
  Expect(failed, "unsupported prompt context fails during admission");
  Expect(counters->requests_processing.load() == 0 &&
             counters->requests_deferred.load() == 0,
         "failed admission retires its processing count");
  Expect(scheduler->Submit({4}, 1, 0.0F).Wait().tokens == ExpectedTokens(4, 1),
         "failed admission releases the session for replacement work");
}

void TestImageMemoryWaitAndRefusal() {
  using gufo::server::MemoryFit;
  const auto image = [] {
    TextRequestMetadata metadata;
    auto context = std::make_shared<gufo::server::TextPromptContext>();
    context->cache_identity = {0x0a};
    metadata.prompt_context = std::move(context);
    return metadata;
  };
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 2);
  // Nothing releasable: refused at once with the short client message.
  control->memory_fit = MemoryFit::kRefused;
  std::string message;
  try {
    (void)scheduler->Submit({5}, 1, 0.0F, {}, false, image()).Wait();
  } catch (const std::length_error& error) {
    message = error.what();
  }
  Expect(message == gufo::server::kRequestMemoryRefused,
         "an image that cannot fit fails with the generic message");
  // Releasable memory held: the image parks, later text is still admitted.
  control->memory_fit = MemoryFit::kWait;
  control->memory_checks = 0;
  auto waiting = scheduler->Submit({6}, 1, 0.0F, {}, false, image());
  Expect(scheduler->Submit({7}, 1, 0.0F).Wait().tokens == ExpectedTokens(7, 1),
         "text behind a waiting image is admitted");
  const auto start = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - start < std::chrono::seconds{2})
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
  const auto checks = control->memory_checks.load();
  Expect(checks >= 2 && checks <= 5,
         "a waiting image rechecks memory about once per second");
  control->memory_fit = MemoryFit::kFits;
  Expect(waiting.Wait().tokens == ExpectedTokens(6, 1),
         "the waiting image proceeds once its memory fits");
  // The check passed but the reservation finds less headroom: the image
  // waits and proceeds instead of failing.
  control->refused_memory_reservations = 1;
  try {
    Expect(scheduler->Submit({8}, 1, 0.0F, {}, false, image()).Wait().tokens ==
               ExpectedTokens(8, 1),
           "a refused reservation after a passing check waits");
  } catch (const std::exception& error) {
    Expect(false, std::string("a refused reservation failed the image: ") +
                      error.what());
  }
  Expect(control->refused_memory_reservations == 0,
         "the reservation was refused once");
}

void TestSessionStatesFollowAdmittedRequests() {
  const auto processing_before = counters->requests_processing.load();
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 1;
  control->block_prefill_label = 2;
  auto scheduler = MakeScheduler(control, 2);
  const auto all_idle = [&] {
    const auto states = scheduler->SessionStates();
    return states.size() == 2 &&
           std::none_of(states.begin(), states.end(), [](const auto& state) {
             return state.processing || state.request_id != 0 ||
                    state.prompt_tokens != 0 || state.generated_tokens != 0;
           });
  };
  Expect(all_idle(), "every session starts idle");

  auto first = scheduler->Submit({1, 10}, 8, 0.0F);
  control->WaitForAdvance(1);
  auto states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[0].prompt_tokens == 2 &&
             states[0].cached_prompt_tokens == 0 &&
             states[0].processed_prompt_tokens == 2 &&
             states[0].generated_tokens == 1 &&
             states[0].remaining_tokens == 7 && !states[1].processing,
         "a decoding request reports its session progress");
  auto second = scheduler->Submit({2, 20, 21}, 1, 0.0F);
  Expect(!scheduler->SessionStates()[1].processing,
         "a queued request does not hold a session");
  control->ReleaseAdvance();
  control->WaitForPrefill(2);
  states = scheduler->SessionStates();
  Expect(states[0].processing && states[0].request_id == first.id() &&
             states[1].processing && states[1].request_id == second.id() &&
             states[1].prompt_tokens == 3 &&
             states[1].processed_prompt_tokens == 0 &&
             states[1].generated_tokens == 0 && states[1].remaining_tokens == 1,
         "concurrent requests hold distinct sessions");
  Expect(counters->requests_processing.load() - processing_before == 2,
         "processing sessions match the processing gauge");
  control->ReleasePrefill();
  Expect(first.Wait().tokens.size() == 8 && second.Wait().tokens.size() == 1,
         "both requests complete");
  Expect(all_idle(), "completed requests release their sessions");

  auto cache_control = std::make_shared<FakeControl>();
  cache_control->snapshot_callback = [] {};
  auto cache_scheduler = MakeScheduler(cache_control, 2);
  (void)cache_scheduler->Submit({1, 10}, 1, 0.0F).Wait();
  {
    const std::lock_guard<std::mutex> lock(cache_control->mutex);
    cache_control->block_prefill_label = 1;
  }
  auto continuation = cache_scheduler->Submit({1, 10, 100, 11}, 2, 0.0F);
  cache_control->WaitForPrefill(1);
  const auto resumed = cache_scheduler->SessionStates().front();
  Expect(resumed.processing && resumed.request_id == continuation.id() &&
             resumed.prompt_tokens == 4 && resumed.cached_prompt_tokens == 3 &&
             resumed.processed_prompt_tokens == 0,
         "a continuation reports its cached prompt tokens");
  continuation.Cancel();
  cache_control->ReleasePrefill();
  Expect(continuation.Wait().cancelled, "continuation is cancelled");
  Expect(!cache_scheduler->SessionStates().front().processing,
         "cancelled requests release their sessions");

  auto speculative = std::make_shared<FakeControl>();
  speculative->multi_token_decode = true;
  Expect(MakeScheduler(speculative, 1)->SessionStates().front().speculative,
         "multi-token decoding is reported as speculative");
}

void TestQueuedAndPrefillCancellation() {
  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(control, 1);

    auto active = scheduler->Submit({1, 10}, 2, 0.0F);
    control->WaitForAdvance(1);
    auto queued = scheduler->Submit({2, 20}, 1, 0.0F);
    queued.Cancel();
    control->ReleaseAdvance();

    Expect(!active.Wait().cancelled, "active request completes normally");
    Expect(queued.Wait().cancelled, "queued request cancellation is reported");
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kPrefill, 2) == events.size(),
           "cancelled queued request never acquires a model state");
  }

  {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    control->block_prefill_label = 4;
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});

    auto active = scheduler->Submit({1}, 4, 0.0F);
    control->WaitForAdvance(1);
    auto request = scheduler->Submit({4, 40, 41, 42}, 2, 0.0F);
    control->ReleaseAdvance();
    control->WaitForPrefill(4);
    request.Cancel();
    control->ReleasePrefill();

    const auto result = request.Wait();
    Expect(!active.Wait().cancelled,
           "active decoder survives another request cancellation");
    Expect(result.cancelled, "active-decode prefill cancellation is reported");
    Expect(EventIndex(control->Events(), EventKind::kAdvance, 4) ==
               control->Events().size(),
           "cancelled prefill never advances decode");
  }
}

void TestDecodeCancellationAndStateReclamation() {
  auto control = std::make_shared<FakeControl>();
  control->block_advance_label = 5;
  auto scheduler = MakeScheduler(control, 1);

  auto cancelled = scheduler->Submit({5, 50}, 5, 0.0F, {}, true);
  std::size_t delivered_pieces = 0;
  const auto cancelled_result = cancelled.Wait([&](std::string_view) {
    ++delivered_pieces;
    control->ReleaseAdvance();
    return false;
  });
  Expect(cancelled_result.cancelled,
         "callback cancellation reaches the scheduler");
  Expect(delivered_pieces == 1,
         "no token is published after callback cancellation");

  auto replacement = scheduler->Submit({6, 60}, 2, 0.0F);
  const auto replacement_result = replacement.Wait();
  Expect(replacement_result.tokens == ExpectedTokens(6, 2),
         "cancelled state slot is immediately reusable");
  Expect(control->invalidations.load(std::memory_order_relaxed) >= 1,
         "decode cancellation invalidates partial model state");
}

void TestProgressiveRows(bool multi_token, std::uint32_t contexts,
                         bool cancel_guarantor, bool cancel_borrower = false,
                         bool retained_progressive = false) {
  auto control = std::make_shared<FakeControl>();
  control->retained_progressive_rows = retained_progressive;
  control->max_context = 32768;
  control->prefix_reuse = false;
  control->multi_token_decode = multi_token;
  control->preview_first_token = multi_token;
  control->supports_batched_advance = true;
  control->batched_multi_token_decode = multi_token;
  control->row_pool =
      std::make_shared<gufo::hip::KvBlockAllocator>(contexts * 129);
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  auto first = scheduler->Submit({1, 10}, 20000, 0.0F);
  control->WaitForPrefill(1);
  auto second = scheduler->Submit({2, 20}, 20000, 0.0F);
  auto third = scheduler->Submit({3, 30}, 20000, 0.0F);
  auto fourth = scheduler->Submit({4, 40}, 20000, 0.0F);
  if (cancel_borrower)
    control->cancel_borrower = [&] { second.Cancel(); };
  if (cancel_guarantor)
    first.Cancel();
  control->ReleasePrefill();
  auto a = first.Wait();
  auto b = second.Wait();
  auto c = third.Wait();
  auto d = fourth.Wait();
  Expect(a.cancelled == cancel_guarantor,
         "guarantor cancellation is preserved");
  if (!cancel_guarantor)
    Expect(a.tokens == ExpectedTokens(1, 20000), "guarantor output exact");
  Expect(
      (cancel_borrower ? b.cancelled : b.tokens == ExpectedTokens(2, 20000)) &&
          c.tokens == ExpectedTokens(3, 20000) &&
          d.tokens == ExpectedTokens(4, 20000),
      "bounded borrowers finish without truncation, replay or lost preview");
  if (contexts == 2 && !cancel_guarantor) {
    const auto events = control->Events();
    Expect(EventIndex(events, EventKind::kPrefill, 4) <
               EventIndex(events, EventKind::kAdvance, 1, 100),
           "four short prompts enter before the first long output finishes");
  }
  Expect(control->row_pool->free_blocks() == contexts * 129 &&
             control->row_pool->reserved_blocks() == 0,
         "all physical blocks and reservations return after completion");
}

void TestFourResidentRequestsMakeProgress() {
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 4);

  std::vector<TextGenerationScheduler::Request> requests;
  for (TextRunnerToken label = 1; label <= 4; ++label) {
    requests.push_back(scheduler->Submit({label, label + 10}, 3, 0.0F));
  }
  for (std::size_t index = 0; index < requests.size(); ++index) {
    const auto result = requests[index].Wait();
    Expect(result.tokens ==
               ExpectedTokens(static_cast<TextRunnerToken>(index + 1), 3),
           "C=4 serial fallback preserves isolated output");
    Expect(result.requested_logical_concurrency == 4 &&
               result.physical_execution_width == 1 &&
               result.execution_plan == "serial-fallback",
           "C=4 telemetry exposes the physical serial fallback");
  }
}

void TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  auto scheduler = MakeScheduler(control, 1);

  bool failed = false;
  try {
    auto request = scheduler->Submit({9, 90}, 2, 0.0F);
    (void)request.Wait();
  } catch (const std::runtime_error& exception) {
    failed = std::string_view(exception.what()) ==
             "injected scheduler runner failure";
  }
  Expect(failed, "runner failure reaches the submitting client");
  Expect(!scheduler->SessionStates().front().processing,
         "a failed request releases its visible session");
  // A probe still pending at its bound also reports a usable device.
  Expect(control->device_probes == 1 && !scheduler->device_lost(),
         "a failure on a usable device is probed once and stays recoverable");

  control->throw_advance_label.reset();
  auto replacement = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(replacement.Wait().tokens == ExpectedTokens(8, 2),
         "replacement request succeeds after runner failure");
  Expect(control->device_probes == 1, "successful work never probes");
}

void TestIdleDeviceProbe() {
  using Status = TextModelRunner::DeviceProbeStatus;
  auto control = std::make_shared<FakeControl>();
  control->idle_probe_status = Status::kPending;
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(10)};
  const auto before = counters->device_lost_total.load();
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  {
    std::unique_lock lock(control->mutex);
    Expect(
        control->condition.wait_for(lock, kTestTimeout,
                                    [&] { return control->idle_probes >= 2; }),
        "an idle scheduler submits/polls without generation or HTTP traffic");
  }
  Expect(!scheduler->device_lost(), "pending probe is inconclusive");
  Expect(counters->device_lost_total == before,
         "pending probes do not count as losses");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto probes = control->idle_probes.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_probes == probes,
         "a pending idle probe never polls during active inference");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "arriving inference succeeds with an outstanding probe");
  control->idle_probe_status = Status::kLost;
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(), "idle probe loss is fatal and sticky");
  scheduler.reset();
  Expect(counters->device_lost_total == before + 1,
         "confirmed idle loss increments the counter once");
}

/// An idle scheduler tells the runner on going idle and keeps telling it
/// while idle, so it can return memory only running work holds (Flash-Next's
/// wide pass scratch, upstream #1274); running work does not.
void TestIdleNotifiesRunnerWhileIdle() {
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.device_probe_interval =
                                 std::chrono::milliseconds(5)};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  const auto wait_for = [&](auto predicate, const char* message) {
    std::unique_lock lock(control->mutex);
    Expect(control->condition.wait_for(lock, kTestTimeout, predicate), message);
  };
  wait_for([&] { return control->idle_calls >= 3; },
           "a scheduler that starts idle keeps telling the runner");
  control->block_prefill_label = 1;
  auto request = scheduler->Submit({1, 10, 11}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto during = control->idle_calls.load();
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  Expect(control->idle_calls == during, "running work is not idle");
  control->ReleasePrefill();
  Expect(request.Wait().tokens == ExpectedTokens(1, 2),
         "the request completes normally");
  wait_for([&] { return control->idle_calls >= during + 2; },
           "the scheduler tells the runner again once the work is done");
}

void TestStallMonitor() {
  const auto stall_timeout = std::chrono::milliseconds(500);
  const auto before = counters->device_lost_total.load();
  {
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1}, 2, 0.0F);
    control->WaitForPrefill(1);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Expect(!scheduler->device_lost(),
           "a blocked work unit is not reported without a stall timeout");
    control->ReleasePrefill();
    Expect(request.Wait().tokens == ExpectedTokens(1, 2),
           "the blocked request completes once released");
  }
  auto control = std::make_shared<FakeControl>();
  TextSchedulerPolicy policy{.stall_timeout = stall_timeout};
  auto scheduler = MakeScheduler(control, 1, {}, policy);
  std::this_thread::sleep_for(stall_timeout + stall_timeout / 2);
  Expect(!scheduler->device_lost(), "an idle scheduler is never stalled");
  auto healthy = scheduler->Submit({8, 80}, 2, 0.0F);
  Expect(healthy.Wait().tokens == ExpectedTokens(8, 2) &&
             !scheduler->device_lost(),
         "a progressing request is not reported");

  control->block_prefill_label = 1;
  auto stalled = scheduler->Submit({1}, 2, 0.0F);
  control->WaitForPrefill(1);
  const auto deadline = TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!scheduler->device_lost() &&
         TextGenerationScheduler::Clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(scheduler->device_lost(),
         "a work unit that never returns is reported as a lost device");
  Expect(counters->device_lost_total == before + 1,
         "a stall increments the loss counter once");
  bool rejected = false;
  try {
    (void)scheduler->Submit({8, 80}, 2, 0.0F);
  } catch (const TextGenerationError& error) {
    rejected = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(rejected, "submissions after a stall fail before admission");
  // Let the fake work unit return so the scheduler thread can be joined.
  control->ReleasePrefill();
  bool failed = false;
  try {
    (void)stalled.Wait();
  } catch (const TextGenerationError& error) {
    failed = error.code() == TextGenerationErrorCode::kDeviceLost;
  }
  Expect(failed, "the stalled request reports device_lost");

  // A shared checkpoint capture that never completes. It runs on its own
  // thread, so the scheduler loop keeps turning and serves a peer, but the
  // requests parked on the capture make no progress.
  auto capture_control = SharedPrefixControl(true);
  capture_control->block_prefill_label = 1;
  std::binary_semaphore entered(0), release(0);
  std::atomic<unsigned> captures{0};
  capture_control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      (void)release.try_acquire_for(2 * kTestTimeout);
    }
  };
  auto capturing = MakeScheduler(capture_control, 3, {}, policy);
  const auto shared_prompt = SharedPrompt(1200, 7000, 100);
  auto leader = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->WaitForPrefill(1);
  auto follower = capturing->Submit(shared_prompt, 2, 0.0F);
  capture_control->ReleasePrefill();
  Expect(entered.try_acquire_for(kTestTimeout),
         "the shared checkpoint capture starts");
  Expect(capturing->Submit({2, 20}, 2, 0.0F).Wait().tokens ==
                 ExpectedTokens(2, 2) &&
             !capturing->device_lost(),
         "the scheduler serves a peer while the capture is pending");
  const auto capture_deadline =
      TextGenerationScheduler::Clock::now() + kTestTimeout;
  while (!capturing->device_lost() &&
         TextGenerationScheduler::Clock::now() < capture_deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  Expect(capturing->device_lost(),
         "a capture that never completes is reported as a lost device");
  release.release();
  for (auto* parked : {&leader, &follower}) {
    try {
      (void)parked->Wait();
    } catch (const TextGenerationError&) {
      // Either outcome is fine; the request must not hang.
    }
  }
}

void TestDeviceLossIsStickyAndReported() {
  auto control = std::make_shared<FakeControl>();
  control->throw_advance_label = 9;
  control->block_advance_label = 9;
  control->device_usable = false;
  auto scheduler = MakeScheduler(control, 2);

  const auto expect_device_lost = [](const auto& action,
                                     std::string_view message) {
    bool lost = false;
    try {
      action();
    } catch (const TextGenerationError& error) {
      lost = error.code() == TextGenerationErrorCode::kDeviceLost &&
             error.http_status() == 503 &&
             std::string_view(error.stable_code()) == "device_lost" &&
             std::string_view(error.what()) == gufo::server::kDeviceLostMessage;
    }
    Expect(lost, message);
  };
  auto failing = scheduler->Submit({9, 90}, 2, 0.0F);
  control->WaitForAdvance(9);
  const auto invalidations_before_loss = control->invalidations.load();
  auto queued = scheduler->Submit({8, 80}, 2, 0.0F);
  auto cancelled = scheduler->Submit({7, 70}, 2, 0.0F);
  cancelled.Cancel();
  control->ReleaseAdvance();
  expect_device_lost([&] { (void)failing.Wait(); },
                     "a failure on a lost device reports device_lost");
  Expect(scheduler->device_lost() && control->device_probes == 1,
         "the failing work unit probes the device once");
  expect_device_lost([&] { (void)queued.Wait(); },
                     "queued work fails without touching the lost device");
  expect_device_lost([&] { (void)cancelled.Wait(); },
                     "shutdown never resets a cancelled lost-device request");
  Expect(control->invalidations == invalidations_before_loss,
         "lost-device failure skips state invalidation and its HIP cleanup");
  const auto states = scheduler->SessionStates();
  Expect(std::none_of(states.begin(), states.end(),
                      [](const auto& state) { return state.processing; }),
         "device loss retires visible sessions without HIP cleanup");
  const auto events = control->Events();
  Expect(std::none_of(events.begin(), events.end(),
                      [](const auto& event) { return event.label != 9; }),
         "no peer performs model work after loss");

  control->throw_advance_label.reset();
  control->device_usable = true;
  expect_device_lost([&] { (void)scheduler->Submit({8, 80}, 2, 0.0F); },
                     "submissions after device loss fail before admission");
  Expect(control->device_probes == 1, "device loss is never probed again");
}

void TestStopSequenceChunkBoundaries() {
  using gufo::server::StopSequenceFilter;
  const auto check = [](std::vector<std::string> stops, std::string text,
                        std::string expected, std::string matched) {
    // Include single-byte token pieces and every two-piece boundary.
    for (std::size_t split = 0; split <= text.size() + 1; ++split) {
      StopSequenceFilter filter(stops);
      std::string output;
      if (split > text.size()) {
        for (const char byte : text)
          output += filter.Push(std::string_view(&byte, 1));
      } else {
        output += filter.Push(std::string_view(text).substr(0, split));
        output += filter.Push(std::string_view(text).substr(split));
      }
      output += filter.Finish();
      Expect(output == expected,
             "stop matching is independent of token boundaries");
      Expect(filter.stopped() == !matched.empty(), "correct stop detection");
      if (filter.stopped())
        Expect(filter.matched_sequence() == matched,
               "correct matched sequence");
    }
  };
  check({"<STOP>"}, "before<STOP>after", "before", "<STOP>");
  check({"END", "STOP"}, "stENDlaterSTOP", "st", "END");
  check({"abc", "b"}, "abc", "a", "b");
  check({"aba", "ba"}, "aba", "", "aba");
  check({"abab"}, "aaababtail", "aa", "abab");
  check({"┌終"}, "hi┌終later", "hi", "┌終");
  check({"STOP"}, "SSTOSTxST", "SSTOSTxST", "");
  check({"STOP"}, "STOP", "", "STOP");
}

void TestContinuedStopSequences() {
  using gufo::server::StopSequenceFilter;
  using gufo::server::StopSequenceSuffix;
  struct Case {
    std::vector<std::string> stops;
    std::string prior, next, output, matched;
  };
  for (const auto& test :
       std::vector<Case>{{{"END"}, "oldE", "NDtail", "", "END"},
                         {{"END"}, "oldE", "NX", "NX", ""},
                         {{"END"}, "oldE", "N", "N", ""},
                         {{"END"}, "oldE", "", "", ""},
                         {{"END"}, "END", "x", "x", ""},
                         {{"A", "ABC"}, "AB", "C", "", "ABC"},
                         {{"ABA", "BA"}, "A", "BA", "", "ABA"},
                         {{"E"}, "E", "x", "x", ""},
                         {{"終点"}, "old終", "点tail", "", "終点"}}) {
    for (std::size_t cut = 0; cut <= test.next.size(); ++cut) {
      StopSequenceFilter filter(test.stops, test.prior);
      auto output = filter.Push(std::string_view(test.next).substr(0, cut));
      output += filter.Push(std::string_view(test.next).substr(cut));
      output += filter.Finish();
      Expect(output == test.output && filter.stopped() == !test.matched.empty(),
             "stop suffix participates across the cut but is never emitted");
      if (filter.stopped())
        Expect(filter.matched_sequence() == test.matched,
               "completed old matches do not shadow a new crossing match");
    }
  }
  using gufo::tokenization::ChatRole;
  gufo::server::ChatRequest chat({{ChatRole::kAssistant, "", "", "oldE"}});
  chat.continue_final_message = true;
  chat.continue_final_reasoning = true;
  chat.stop_sequences = {"END"};
  Expect(
      StopSequenceSuffix(chat.ContinuationText(), chat.stop_sequences) == "dE",
      "thinking uses only its bounded visible suffix");
  chat.continue_final_reasoning = false;
  Expect(
      StopSequenceSuffix(chat.ContinuationText(), chat.stop_sequences).empty(),
      "empty answer never borrows a stop suffix from closed reasoning");
  chat.messages.back().content = "answerE";
  Expect(
      StopSequenceSuffix(chat.ContinuationText(), chat.stop_sequences) == "rE",
      "answer continuation selects the answer channel");

  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool publish : {false, true}) {
    for (const bool multi : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->incremental_text_is_exact = true;
      control->multi_token_decode = multi;
      control->snapshot_callback = [] {};
      control->output_pieces = {"NDtail", "later", "last"};
      auto scheduler = MakeScheduler(control, 1);
      TextGenerationScheduler::RequestMetadata metadata;
      metadata.stop_sequences = {"END"};
      metadata.stop_prefix = "E";
      std::string streamed;
      const auto result =
          scheduler->Submit({1, 10}, 8, 0.0F, {}, publish, metadata)
              .Wait([&](std::string_view piece) {
                streamed += piece;
                return true;
              });
      Expect(result.finish_reason == Finish::kStopSequence &&
                 result.stop_sequence == "END" && result.text.empty() &&
                 streamed.empty() && result.tokens.size() == 1,
             "scheduler consumes the crossing stop token without prior or tail "
             "output");
    }
  }
}

void TestStopSequencesPreserveExecutedState() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      for (const bool first : {false, true}) {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->preview_first_token = preview;
        control->snapshot_callback = [] {};
        control->output_pieces =
            first ? std::vector<std::string>{"<STOP>tail", "later", "last"}
                  : std::vector<std::string>{"ab<ST", "OP>tail", "later"};
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = {"<STOP>"};
        std::string streamed;
        gufo::sampling::SamplingConfig config;
        config.logprobs = 2;
        std::size_t logprob_tokens = 0;
        auto request =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata);
        const auto result =
            request.Wait([&](const gufo::server::TokenPiece& piece) {
              streamed += piece.text;
              logprob_tokens += piece.logprobs != nullptr;
              return true;
            });
        Expect(
            result.finish_reason == Finish::kStopSequence && !result.cancelled,
            "stop sequence is a successful completion");
        Expect(result.stop_sequence == "<STOP>" &&
                   result.text == (first ? "" : "ab") &&
                   streamed == result.text,
               "neither the stop marker nor speculative tail leaks");
        Expect(result.tokens.size() == (first ? 1U : 2U) &&
                   result.completion_tokens == result.tokens.size(),
               "usage includes the token that completed the stop");
        Expect(logprob_tokens == result.tokens.size() &&
                   result.logprobs.size() == result.tokens.size(),
               "stop filtering retains selected metadata and discards the "
               "speculative tail");
        // Repeating the prompt must not resume from an incorrectly labelled
        // generated frontier, including when preview or a speculative tail ran.
        const auto replay =
            scheduler->Submit({1, 10}, 8, config, {}, true, metadata).Wait();
        Expect(replay.tokens == result.tokens && replay.text == result.text,
               "a stopped request leaves a safe reusable prompt cache");
      }
    }
  }
}

void TestStopPrefixFlushAndBatchIsolation() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->batched_multi_token_decode = multi;
    control->supports_batched_advance = true;
    control->block_prefill_label = 1;
    control->output_pieces = {"hello", "<ST", "OP>tail", "ST"};
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto first = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    auto peer = scheduler->Submit({2}, 4, 0.0F);
    control->ReleasePrefill();
    const auto stopped = first.Wait();
    const auto full = peer.Wait();
    Expect(stopped.text == "hello" &&
               stopped.finish_reason == Finish::kStopSequence,
           "batched request stops on its own marker");
    Expect(full.text == "hello<STOP>tailST" &&
               full.finish_reason == Finish::kLength,
           "peer without stop sequences keeps every accepted token");
    metadata.stop_sequences = {"STXYZ"};
    for (const std::size_t limit : {4U, 8U}) {
      std::string streamed;
      const auto result =
          scheduler->Submit({4}, limit, 0.0F, {}, true, metadata)
              .Wait([&](std::string_view piece) {
                streamed += piece;
                return true;
              });
      Expect(result.text == "hello<STOP>tailST" && streamed == result.text &&
                 result.stop_sequence.empty() &&
                 result.finish_reason ==
                     (limit == 4 ? Finish::kLength : Finish::kStop),
             "unmatched stop prefix is flushed on both EOS and length");
    }
  }
}

// Text a runner holds for a possible call header ends the reply when
// generation stops first: on a stop token
// or the token limit, counting a final token that was never advanced, and
// through the stop-sequence filter (upstream #1451).
void TestHeldTextEndsTheReply() {
  using Finish = gufo::server::TextGenerationBackend::FinishReason;
  for (const bool multi : {false, true}) {
    for (const bool final_advance : {true, false}) {
      const auto make = [&] {
        auto control = std::make_shared<FakeControl>();
        control->incremental_text_is_exact = true;
        control->multi_token_decode = multi;
        control->final_token_advance_required = final_advance;
        control->output_pieces = {"a", "", ""};
        control->held_text = "HELD";
        return control;
      };
      const auto run = [](const std::shared_ptr<FakeControl>& control,
                          std::size_t limit,
                          std::vector<std::string> stops = {}) {
        auto scheduler = MakeScheduler(control, 1);
        TextGenerationScheduler::RequestMetadata metadata;
        metadata.stop_sequences = std::move(stops);
        std::string streamed;
        auto result = scheduler->Submit({1}, limit, 0.0F, {}, true, metadata)
                          .Wait([&](std::string_view piece) {
                            streamed += piece;
                            return true;
                          });
        Expect(streamed == result.text, "held text streams as it ends");
        return result;
      };

      const auto stopped = run(make(), 8);
      Expect(stopped.finish_reason == Finish::kStop &&
                 stopped.text == "aHELD" && stopped.tokens.size() == 3,
             "a stop token publishes the held text after the last piece");

      const auto capped = run(make(), 2);
      const bool unadvanced = !multi && !final_advance;
      Expect(capped.finish_reason == Finish::kLength &&
                 capped.text == (unadvanced ? "aHELD*" : "aHELD"),
             "the token limit publishes the held text, counting a final "
             "token that was not advanced");

      const auto matched = run(make(), 8, {"EL"});
      Expect(matched.finish_reason == Finish::kStopSequence &&
                 matched.stop_sequence == "EL" && matched.text == "aH",
             "held text passes the stop-sequence filter");

      auto control = make();
      control->held_text.clear();
      const auto plain = run(control, 8);
      Expect(plain.finish_reason == Finish::kStop && plain.text == "a",
             "nothing held adds nothing");
    }
  }
}

void TestCancellationWithBufferedStopPrefix() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->incremental_text_is_exact = true;
    control->multi_token_decode = multi;
    control->block_advance_label = 1;
    control->output_pieces = {"safe<ST", "OP>tail", "end"};
    auto scheduler = MakeScheduler(control, 1);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.stop_sequences = {"<STOP>"};
    auto request = scheduler->Submit({1}, 8, 0.0F, {}, true, metadata);
    control->WaitForAdvance(1);
    request.Cancel();
    control->ReleaseAdvance();
    std::string streamed;
    const auto result = request.Wait([&](std::string_view piece) {
      streamed += piece;
      return true;
    });
    Expect(
        result.cancelled &&
            result.finish_reason ==
                gufo::server::TextGenerationBackend::FinishReason::kCancelled &&
            streamed.find("<ST") == std::string::npos,
        "cancellation does not flush a buffered stop prefix");
    const auto replacement = scheduler->Submit({2}, 3, 0.0F).Wait();
    Expect(!replacement.cancelled && replacement.text == "safe<STOP>tailend",
           "cancellation with a partial stop releases the runner");
  }
}

}  // namespace

void TestFirstTokenPrecedesSnapshotAndPreservesBudget() {
  for (const bool multi : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    std::binary_semaphore captured(0), release(0);
    control->snapshot_callback = [&] {
      captured.release();
      release.acquire();
    };
    auto scheduler = MakeScheduler(control, 1);
    auto request = scheduler->Submit({1, 10}, 7, 0.0F, {}, true);
    std::counting_semaphore<16> first_token(0);
    auto result = std::async(std::launch::async, [&] {
      return request.Wait([&](std::string_view) {
        first_token.release();
        return true;
      });
    });
    Expect(captured.try_acquire_for(kTestTimeout), "snapshot capture reached");
    const bool published = first_token.try_acquire_for(std::chrono::seconds(1));
    release.release();
    Expect(published, "first token is delivered while snapshot capture blocks");
    Expect(result.get().tokens == ExpectedTokens(1, 7),
           "preview is emitted once and counts toward the original budget");
  }
  for (const std::size_t limit : {1U, 7U}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = true;
    control->preview_first_token = true;
    control->batched_multi_token_decode = true;
    control->supports_batched_advance = true;
    auto scheduler = MakeScheduler(control, 4);
    std::vector<TextGenerationScheduler::Request> requests;
    for (TextRunnerToken label = 1; label <= 4; ++label)
      requests.push_back(scheduler->Submit({label, 10}, limit, 0.0F));
    for (std::size_t index = 0; index < requests.size(); ++index)
      Expect(requests[index].Wait().tokens ==
                 ExpectedTokens(static_cast<TextRunnerToken>(index + 1), limit),
             "batched previews retain independent token limits");
  }
}

void TestSnapshotDoesNotBlockOtherRequests() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->multi_token_decode = multi;
    control->preview_first_token = true;
    control->supports_batched_advance = true;
    control->batched_multi_token_decode = multi;
    std::binary_semaphore entered(0), release(0);
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
    const std::vector<TextRunnerToken> prompt =
        history ? std::vector<TextRunnerToken>(2200, 1)
                : std::vector<TextRunnerToken>{1, 10};
    TextRequestMetadata metadata;
    if (history)
      metadata.cache_prefix_tokens = 2048;
    auto first = scheduler->Submit(prompt, 7, 0.0F, {}, false, metadata);
    const bool started = entered.try_acquire_for(kTestTimeout);
    auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25}, 7, 0.0F);
    auto result = std::async(std::launch::async, [&] { return second.Wait(); });
    const bool independent =
        result.wait_for(kTestTimeout) == std::future_status::ready;
    release.release();
    Expect(started && independent,
           "neither an intermediate nor a final capture blocks other requests");
    const auto second_result = result.get();
    Expect(second_result.tokens == ExpectedTokens(2, 7),
           "other request stays independent");
    Expect(second_result.max_prefill_chunk_tokens == 2 &&
               second_result.prefill_chunks == 4,
           "prefill stays bounded while an already-published request captures");
    const auto first_result = first.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 7),
           "captured request resumes exactly");
    const double advance_ms =
        control->first_request_advance_ns.load(std::memory_order_relaxed) / 1e6;
    Expect(advance_ms > 0 && first_result.decode_ms >= advance_ms,
           "async snapshot time must not be subtracted from timed model work");
    auto cached = scheduler->Submit(prompt, 7, 0.0F).Wait();
    Expect(cached.cache_hit && cached.tokens == ExpectedTokens(1, 7),
           "asynchronous capture retains the immutable prompt frontier");
  }
}

void TestCapturedDecoderResumesBeforeMorePrefill() {
  auto control = std::make_shared<FakeControl>();
  control->max_context = 4096;
  control->preview_first_token = true;
  control->block_prefill_label = 2;
  std::binary_semaphore entered(0), release(0), finished(0);
  std::atomic<unsigned> captures{0};
  control->snapshot_callback = [&] {
    if (captures.fetch_add(1) == 0) {
      entered.release();
      release.acquire();
      finished.release();
    }
  };
  auto scheduler = MakeScheduler(control, 2, {.decode_active_tokens = 2});
  auto first = scheduler->Submit({1, 10}, 3, 0.0F);
  Expect(entered.try_acquire_for(kTestTimeout), "first capture starts");
  auto second = scheduler->Submit({2, 20, 21, 22, 23, 24, 25, 26, 27}, 1, 0.0F);
  // Finish the capture while the peer's bounded chunk is still running.
  control->WaitForPrefill(2);
  release.release();
  Expect(finished.try_acquire_for(kTestTimeout), "first capture finishes");
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  control->ReleasePrefill();
  Expect(first.Wait().tokens == ExpectedTokens(1, 3),
         "captured request resumes exactly");
  Expect(second.Wait().tokens == ExpectedTokens(2, 1),
         "peer prefill completes");
  const auto events = control->Events();
  const auto position = [&](EventKind kind, TextRunnerToken label,
                            std::size_t occurrence) {
    for (std::size_t index = 0; index < events.size(); ++index)
      if (events[index].kind == kind && events[index].label == label &&
          occurrence-- == 0)
        return index;
    return events.size();
  };
  Expect(
      position(EventKind::kAdvance, 1, 0) < position(EventKind::kPrefill, 2, 1),
      "a request leaving capture decodes before another peer chunk");
}

void TestCapturedPrefillResumesBeforeRepeatedPeerPrefill() {
  const auto started = std::chrono::steady_clock::now();
  for (const bool older_waiter : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    control->preview_first_token = true;
    control->block_prefill_label = 2;
    std::binary_semaphore entered(0), release(0), older_entered(0),
        release_older(0);
    unsigned older_calls = 0;
    if (older_waiter) {
      control->before_prefill = [&](TextRunnerToken label) {
        if (label == 3 && older_calls++ == 0) {
          older_entered.release();
          release_older.acquire();
        }
      };
    }
    std::atomic<unsigned> captures{0};
    control->snapshot_callback = [&] {
      if (captures.fetch_add(1) == 0) {
        entered.release();
        release.acquire();
      }
    };
    // Keep the production prompt unit and model profile. The peer is longer
    // than that unit, so it has another turn after the held prefill.
    auto scheduler = MakeScheduler(control, older_waiter ? 3 : 2);
    TextRequestMetadata metadata;
    metadata.cache_prefix_tokens = 2048;
    auto first = scheduler->Submit(std::vector<TextRunnerToken>(2200, 1), 3,
                                   0.0F, {}, false, metadata);
    Expect(entered.try_acquire_for(kTestTimeout),
           "partial prompt capture starts");
    std::optional<TextGenerationScheduler::Request> older;
    if (older_waiter) {
      older.emplace(
          scheduler->Submit(std::vector<TextRunnerToken>(3000, 3), 1, 0.0F));
      Expect(older_entered.try_acquire_for(kTestTimeout),
             "older prefill is resident before the peer is admitted");
    }
    auto second =
        scheduler->Submit(std::vector<TextRunnerToken>(3000, 2), 1, 0.0F);
    if (older_waiter)
      release_older.release();
    control->WaitForPrefill(2);
    release.release();
    // The scheduler stays inside the peer's held call while the actual
    // snapshot future becomes ready; observing readiness cannot race its get().
    const auto deadline = std::chrono::steady_clock::now() + kTestTimeout;
    while (SnapshotPendingForTesting(first) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::yield();
    const bool ready = !SnapshotPendingForTesting(first);
    control->ReleasePrefill();
    Expect(ready, "partial prompt capture is ready before the peer returns");
    const auto first_result = first.Wait();
    const auto second_result = second.Wait();
    Expect(first_result.tokens == ExpectedTokens(1, 3) &&
               first_result.prefill_tokens == 2200,
           "captured prefill preserves output and exact prompt work");
    Expect(second_result.tokens == ExpectedTokens(2, 1) &&
               second_result.prefill_tokens == 3000,
           "peer prefill preserves output and exact prompt work");
    if (older) {
      const auto result = older->Wait();
      Expect(result.tokens == ExpectedTokens(3, 1) &&
                 result.prefill_tokens == 3000,
             "older waiting prefill preserves output and exact prompt work");
    }
    const auto events = control->Events();
    const auto first_resume = EventIndex(events, EventKind::kPrefill, 1, 1);
    const auto peer_repeat = EventIndex(events, EventKind::kPrefill, 2, 1);
    Expect(first_resume != events.size() && peer_repeat != events.size(),
           "both requests have a partial prefill continuation");
    Expect(first_resume < peer_repeat,
           "ready partial prefill resumes before its peer repeats");
    if (older_waiter) {
      Expect(EventIndex(events, EventKind::kPrefill, 3, 1) < first_resume,
             "resumed capture preserves an older queued prefill's turn");
    }
  }
  std::cout << "Captured prefill resume cases: "
            << std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - started)
                   .count()
            << " ms\n";
}

void TestCapturesAtCapacityAllowQueuedProgress() {
  for (const auto [multi, history] :
       {std::pair{false, false}, {true, false}, {false, true}, {true, true}}) {
    for (const std::size_t capacity : {1U, 2U, 4U, 8U}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 4096;
      control->multi_token_decode = multi;
      control->preview_first_token = true;
      control->supports_batched_advance = true;
      control->batched_multi_token_decode = multi;
      std::counting_semaphore<16> entered(0), release(0);
      std::atomic<std::size_t> captures{0};
      if (history)
        control->cache_directory.emplace("gufo-prefill-cancellation-test");
      control->snapshot_callback = [&] {
        if (captures.fetch_add(1) < capacity) {
          entered.release();
          release.acquire();
        }
      };
      auto scheduler = MakeScheduler(control, capacity);
      std::vector<TextGenerationScheduler::Request> requests;
      for (std::size_t i = 0; i < capacity; ++i) {
        TextGenerationScheduler::RequestMetadata metadata;
        // Exercise captures during prefill as well as after first-token
        // publication, including the single-slot admission deadlock.
        metadata.cache_prefix_tokens = history ? 2048 : 0;
        auto prompt = std::vector<TextRunnerToken>(history ? 2200 : 2, 10);
        prompt.front() = static_cast<TextRunnerToken>(i + 1);
        requests.push_back(
            scheduler->Submit(prompt, 7, 0.0F, {}, false, metadata));
        Expect(entered.try_acquire_for(kTestTimeout),
               "every resident reaches snapshot capture");
      }
      for (std::size_t i = capacity; i < capacity * 2; ++i)
        requests.push_back(scheduler->Submit(
            {static_cast<TextRunnerToken>(i + 1), 10}, 7, 0.0F, {}, false,
            ClientMetadata(std::to_string(i))));
      // Cancellation while a history copy is in flight must release the
      // slot after joining, without publishing an unexecuted prompt suffix.
      if (history)
        requests.front().Cancel();
      release.release(static_cast<std::ptrdiff_t>(capacity));
      auto results = std::async(std::launch::async, [&] {
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto result = requests[i].Wait();
          if (history && i == 0)
            Expect(result.cancelled && result.tokens.empty(),
                   "cancellation joins only completed history work");
          else
            Expect(result.tokens ==
                       ExpectedTokens(static_cast<TextRunnerToken>(i + 1), 7),
                   "capture and queued requests retain independent output");
        }
      });
      Expect(results.wait_for(kTestTimeout) == std::future_status::ready,
             "all slots capturing must not deadlock queued admission");
      results.get();
      if (history) {
        auto prompt = std::vector<TextRunnerToken>(2200, 10);
        prompt.front() = 1;
        const auto resumed = scheduler->Submit(prompt, 7, 0.0F).Wait();
        Expect(resumed.cache_hit && resumed.cached_prompt_tokens == 2048 &&
                   resumed.tokens == ExpectedTokens(1, 7),
               "cancelled intermediate capture restores its exact frontier");
      }
    }
  }
}

void TestShutdownCancelsRunnerAcquisition() {
  auto control = std::make_shared<FakeControl>();
  auto pool = std::make_shared<TextRunnerPool>(
      std::make_shared<FakeRunner>(control), 1);
  auto lease = pool->Acquire({1, 10});
  auto scheduler = std::make_unique<TextGenerationScheduler>(
      pool, TextPrefillPolicy{}, TextSchedulerPolicy{}, counters);
  std::binary_semaphore acquiring(0);
  std::atomic<bool> notified{false};
  auto request = scheduler->Submit({2, 10}, 7, 0.0F, [&] {
    if (!notified.exchange(true))
      acquiring.release();
    return false;
  });
  Expect(acquiring.try_acquire_for(kTestTimeout),
         "request reaches admission with external runner lease");
  auto stopped = std::async(std::launch::async, [&] { scheduler.reset(); });
  const bool completed =
      stopped.wait_for(kTestTimeout) == std::future_status::ready;
  lease = {};
  Expect(completed, "shutdown cancels acquisition of a leased runner");
  stopped.get();
}

void TestStructuredOutputIsPreparedBeforeServing() {
  // The scheduler is created during model loading, before load_completed and
  // before the server listens. The vocabulary is ready when
  // construction returns, and constrained requests reuse it.
  const auto control = std::make_shared<FakeControl>();
  control->structured_output = true;
  std::ostringstream output;
  auto* previous = std::clog.rdbuf(output.rdbuf());
  auto scheduler = MakeScheduler(control, 1);
  std::clog.rdbuf(previous);
  Expect(control->vocabulary_builds == 1,
         "the vocabulary is built before the scheduler admits a request");
  const auto log = output.str();
  Expect(log.find("event=structured_output_prepared vocabulary_tokens=256 "
                  "prepare_ms=") != std::string::npos &&
             log.find(" rss_delta_kib=") != std::string::npos,
         "preparation reports its time and memory");
  const auto grammar = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = scheduler->runner().BindConstraint(grammar);
  Expect(binding->vocabulary && control->vocabulary_builds == 1,
         "a constrained request reuses the prepared vocabulary");
  Expect(scheduler->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "a prepared scheduler serves requests");

  // Runners without structured output can still serve ordinary text, but
  // reject an explicit constrained request as before.
  const auto plain = MakeScheduler(std::make_shared<FakeControl>(), 1);
  Expect(plain->runner().PrepareConstraintVocabulary() == 0 &&
             plain->Submit({7, 70}, 2, 0.0F).Wait().tokens.size() == 2,
         "unsupported runners retain ordinary text serving");
  std::string error;
  try {
    (void)plain->runner().BindConstraint(grammar);
  } catch (const std::invalid_argument& exception) {
    error = exception.what();
  }
  Expect(error.find("does not support structured output") != std::string::npos,
         "unsupported runners still reject structured output");

  // A supported runner with a broken vocabulary must fail startup.
  const auto broken = std::make_shared<FakeControl>();
  broken->structured_output = true;
  broken->vocabulary_failure = true;
  error.clear();
  try {
    (void)MakeScheduler(broken, 1);
  } catch (const std::runtime_error& exception) {
    error = exception.what();
  }
  Expect(error == "vocabulary build failed",
         "vocabulary build failures stop startup");
}

void TestProgressLoggingIsOptInAndBounded() {
  auto run = [](bool enabled) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    {
      auto scheduler = MakeScheduler(
          control, 1, {}, TextSchedulerPolicy{.log_progress = enabled});
      const auto result =
          scheduler->Submit({7, 70, 71, 72, 73}, 55, 0.0F).Wait();
      Expect(result.tokens.size() == 55,
             "progress logging preserves generated tokens");
    }
    std::clog.rdbuf(previous);
    return output.str();
  };

  Expect(run(false).find("[progress]") == std::string::npos,
         "progress logging is disabled by default");
  const auto output = run(true);
  Expect(output.find("phase=prefill tokens=2/5") != std::string::npos &&
             output.find("phase=prefill tokens=5/5") != std::string::npos,
         "progress logging reports model-owned prefill chunks");
  Expect(output.find("phase=decode tokens=50/55") != std::string::npos &&
             output.find("phase=decode tokens=55/55") != std::string::npos,
         "progress logging reports decode intervals and the final remainder");
}

void TestAdmissionLoggingIsDebugTierOnly() {
  const auto run = [](gufo::server::LogLevel level) {
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    const auto previous_level = gufo::server::Logger::Level();
    gufo::server::Logger::SetLevel(level);
    std::ostringstream output;
    auto* previous = std::clog.rdbuf(output.rdbuf());
    bool rejected = false;
    {
      auto scheduler = MakeScheduler(control, 1, {},
                                     TextSchedulerPolicy{
                                         .max_pending_requests = 1,
                                         .max_pending_requests_per_client = 1,
                                     });
      auto active = scheduler->Submit({1}, 4, 0.0F, {}, false,
                                      ClientMetadata("active-client"));
      control->WaitForAdvance(1);
      auto queued = scheduler->Submit({2}, 1, 0.0F, {}, false,
                                      ClientMetadata("queued-client"));
      try {
        (void)scheduler->Submit({3}, 1, 0.0F, {}, false,
                                ClientMetadata("third-client"));
      } catch (const TextGenerationError& error) {
        rejected = error.code() == TextGenerationErrorCode::kQueueFull;
      }
      control->ReleaseAdvance();
      (void)active.Wait();
      (void)queued.Wait();
    }
    std::clog.rdbuf(previous);
    gufo::server::Logger::SetLevel(previous_level);
    Expect(rejected, "admission logging still rejects a full pending queue");
    return output.str();
  };

  Expect(run(gufo::server::LogLevel::kInfo).find("event=admission") ==
             std::string::npos,
         "admission detail is silent at the default level");

  const auto output = run(gufo::server::LogLevel::kDebug);
  Expect(output.find("[DEBUG] [scheduler] event=admitted") != std::string::npos,
         "debug tier records the admission decision");
  Expect(output.find(" client_id=queued-client queued=1") != std::string::npos,
         "admission detail reports the queue depth the request joined");
  Expect(output.find("event=admission_refused reason=queue_full queued=1 "
                     "limit=1 client_id=third-client") != std::string::npos,
         "a refusal names the limit and the rejected client");
}

void TestPromptProgressPrecedesStreamedTokens() {
  using gufo::server::TextGenerationBackend;
  auto control = std::make_shared<FakeControl>();
  control->prefill_capacity = 2;
  auto scheduler = MakeScheduler(control, 1);
  auto run = [&](std::vector<TextRunnerToken> prompt, bool stream,
                 bool report_progress = true) {
    std::vector<TextGenerationBackend::PromptProgress> progress;
    std::size_t tokens = 0;
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = report_progress;
    auto request =
        scheduler->Submit(std::move(prompt), 2, 0.0F, {}, stream, metadata);
    (void)request.Wait(
        [&](std::string_view) {
          ++tokens;
          return true;
        },
        [&](const TextGenerationBackend::PromptProgress& value) {
          Expect(tokens == 0, "prompt progress precedes generated tokens");
          Expect(
              progress.empty() || value.processed >= progress.back().processed,
              "prompt progress never moves backwards");
          progress.push_back(value);
          return true;
        });
    return progress;
  };

  const auto cold = run({7, 70, 71, 72, 73}, true);
  Expect(!cold.empty() && cold.back().total == 5 && cold.back().cache == 0 &&
             cold.back().processed == 5 && cold.back().time_ms >= 0,
         "cold prompt progress ends with the complete prompt");

  const auto cached = run({7, 70, 71, 72, 73, 700, 701, 80}, true);
  Expect(!cached.empty() && cached.back().total == 8 &&
             cached.back().cache == 7 && cached.back().processed == 8,
         "cached prompt progress counts reused tokens as processed");

  Expect(run({9, 90, 91}, false).empty(),
         "buffered requests do not publish prompt progress");
  Expect(run({9, 90, 91}, true, false).empty(),
         "streaming alone does not enable progress publication");
}

void TestStreamStartPrecedesPrefill() {
  using namespace std::chrono_literals;
  const auto submit = [](TextGenerationScheduler& scheduler,
                         std::vector<TextRunnerToken> prompt, bool stream) {
    return scheduler.Submit(std::move(prompt), 2, 0.0F, {}, stream,
                            TextGenerationScheduler::RequestMetadata{});
  };
  {
    // Admission starts a stream while its prompt is still being processed.
    auto control = std::make_shared<FakeControl>();
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto request = submit(*scheduler, {1, 10, 11}, true);
    std::binary_semaphore started(0);
    std::atomic<int> starts{0};
    std::atomic<int> tokens{0};
    auto consume = std::async(std::launch::async, [&] {
      return request.Wait(
          [&](std::string_view) {
            ++tokens;
            return true;
          },
          {},
          [&] {
            Expect(tokens == 0, "stream start precedes generated tokens");
            ++starts;
            started.release();
            return true;
          });
    });
    control->WaitForPrefill(1);
    Expect(started.try_acquire_for(kTestTimeout),
           "admission starts a stream before prefill completes");
    control->ReleasePrefill();
    Expect(!consume.get().cancelled && tokens > 0 && starts == 1,
           "an admitted stream starts exactly once");
  }
  {
    // A stream waiting behind another request starts after the bound.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler =
        MakeScheduler(control, 1, {}, {.stream_start_delay = 20ms});
    auto active = submit(*scheduler, {1, 10}, true);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    std::atomic<int> starts{0};
    std::binary_semaphore started(0);
    auto consume = std::async(std::launch::async, [&] {
      return queued.Wait({}, {}, [&] {
        Expect(queued.phase() == gufo::server::TextRequestPhase::kQueued,
               "a queued stream starts before admission");
        ++starts;
        started.release();
        return true;
      });
    });
    Expect(started.try_acquire_for(kTestTimeout),
           "a queued stream starts after its bound");
    control->ReleaseAdvance();
    Expect(!active.Wait().cancelled && !consume.get().cancelled && starts == 1,
           "admission after a queued start does not start again");
  }
  {
    // Buffered requests and failures before admission never start.
    auto control = std::make_shared<FakeControl>();
    control->block_advance_label = 1;
    auto scheduler = MakeScheduler(
        control, 1, {}, {.stream_start_delay = std::chrono::hours(1)});
    auto active = submit(*scheduler, {1, 10}, false);
    control->WaitForAdvance(1);
    auto queued = submit(*scheduler, {2, 20}, true);
    queued.Cancel();
    control->ReleaseAdvance();
    bool started = false;
    Expect(queued.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "a request cancelled while queued never starts");
    Expect(!active.Wait({}, {}, [&] { return started = true; }).cancelled &&
               !started,
           "buffered requests never start");
  }
}

void TestPromptProgressCancellation() {
  for (const bool callback_throws : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->prefill_capacity = 2;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 2);
    TextGenerationScheduler::RequestMetadata metadata;
    metadata.return_progress = true;
    auto request =
        scheduler->Submit({1, 10, 11, 12}, 8, 0.0F, {}, true, metadata);
    control->WaitForPrefill(1);
    std::binary_semaphore received(0);
    auto consume = std::async(std::launch::async, [&] {
      try {
        const auto result = request.Wait({}, [&](const auto&) {
          received.release();
          if (callback_throws)
            throw std::runtime_error("progress callback failed");
          return false;
        });
        Expect(!callback_throws && result.cancelled,
               "progress callback can cancel before the first token");
      } catch (const std::runtime_error& error) {
        Expect(callback_throws &&
                   std::string_view(error.what()) == "progress callback failed",
               "progress callback exceptions propagate");
      }
    });
    Expect(received.try_acquire_for(kTestTimeout), "initial progress is live");
    request.Cancel();
    control->ReleasePrefill();
    consume.get();
    const auto peer = scheduler->Submit({2, 20}, 2, 0.0F).Wait();
    Expect(!peer.cancelled && peer.completion_tokens == 2,
           "progress cancellation leaves peer state usable");
  }
}

// A runner may attach a prompt context to every request (for example, it can
// pass its tool names). A context that declares itself independent of the
// tokenization, and carries no cache inputs, keeps the replayed answer
// aligned to its frontier (upstream #1154, #1427); any other context keeps
// the rendered tokens. Submit gates AlignToLiveFrontier on this predicate.
void TestPromptContextAllowsFrontierAlignment() {
  using Context = gufo::server::TextPromptContext;
  using gufo::server::AllowsFrontierAlignment;
  Expect(AllowsFrontierAlignment(nullptr), "no context aligns");
  const gufo::server::TextPromptContext plain;
  Expect(!plain.tokenization_independent && !AllowsFrontierAlignment(&plain),
         "a default context keeps the rendered tokens");
  Context independent;
  independent.tokenization_independent = true;
  Expect(AllowsFrontierAlignment(&independent),
         "an independent context without inputs aligns");
  Context with_identity = independent;
  with_identity.cache_identity = {1};
  Expect(!AllowsFrontierAlignment(&with_identity),
         "a context with cache inputs keeps the rendered tokens");
  Context with_prefix = independent;
  with_prefix.cache_prefixes.emplace_back();
  Expect(!AllowsFrontierAlignment(&with_prefix),
         "a context with prefix inputs keeps the rendered tokens");
}

void TestIgnoreEosIsRequestScoped() {
  auto control = std::make_shared<FakeControl>();
  control->eos_after = 0;
  auto scheduler = MakeScheduler(control, 1);
  gufo::sampling::SamplingConfig sampling;
  const auto normal = scheduler->Submit({1}, 4, sampling).Wait();
  Expect(normal.tokens.empty() &&
             normal.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop,
         "normal request stops at EOS");
  TextGenerationScheduler::RequestMetadata metadata;
  metadata.stop_at_eos = false;
  const auto ignored =
      scheduler->Submit({2}, 4, sampling, {}, false, metadata).Wait();
  Expect(ignored.tokens.size() == 4 &&
             ignored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kLength,
         "ignore-EOS request reaches its exact token limit");
  const auto restored = scheduler->Submit({3}, 4, sampling).Wait();
  Expect(restored.tokens.empty() &&
             restored.finish_reason ==
                 gufo::server::TextGenerationBackend::FinishReason::kStop,
         "reused runner restores EOS stopping for the next request");
}

void TestEmptyTokenIsPublished() {
  auto control = std::make_shared<FakeControl>();
  control->output_pieces = {""};
  auto scheduler = MakeScheduler(control, 1);
  std::size_t events = 0;
  auto request = scheduler->Submit({1}, 1, 0.0F, {}, true);
  const auto result = request.Wait([&](std::string_view piece) {
    Expect(piece.empty(), "empty token has no text bytes");
    ++events;
    return true;
  });
  Expect(result.tokens.size() == 1 && events == 1,
         "one empty decoded token still has one streaming event");
  Expect(result.max_buffered_output_bytes >= 1,
         "an empty streamed piece still charges the output budget");
}

void TestTokenLogprobs() {
  for (const bool multi : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->multi_token_decode = multi;
      control->preview_first_token = preview;
      control->stop_after = 3;
      auto scheduler = MakeScheduler(control, 2);
      gufo::sampling::SamplingConfig config;
      config.logprobs = 2;
      auto request = scheduler->Submit({1, 10, 11}, 8, config, {}, true);
      auto peer =
          scheduler->Submit({2, 20, 21}, 2, gufo::sampling::SamplingConfig{});
      std::vector<gufo::sampling::TokenId> observed;
      const auto result =
          request.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "every selected token carries metadata");
            observed.push_back(piece.logprobs->entries.front().id);
            return true;
          });
      Expect(result.tokens == ExpectedTokens(1, 3) &&
                 observed == ExpectedTokens(1, 4),
             "preview and speculative blocks publish each token and EOS "
             "exactly once");
      Expect(result.logprobs.size() == observed.size(),
             "stream and buffered records agree");
      Expect(peer.Wait().logprobs.empty(),
             "concurrent disabled requests retain no metadata");
      const auto resumed = scheduler->Submit({1, 10, 11}, 2, config).Wait();
      Expect(resumed.logprobs.size() == 2,
             "a reused session owns fresh logprob state");
      auto cancelled = scheduler->Submit({3, 30, 31}, 8, config, {}, true);
      std::size_t delivered = 0;
      const auto cancelled_result =
          cancelled.Wait([&](const gufo::server::TokenPiece& piece) {
            Expect(piece.logprobs != nullptr,
                   "cancelled stream retains delivered metadata");
            ++delivered;
            return false;
          });
      Expect(cancelled_result.cancelled && delivered == 1,
             "cancellation stops metadata delivery with text");
      const auto after_cancel =
          scheduler->Submit({4, 40, 41}, 2, config).Wait();
      Expect(after_cancel.logprobs.size() == 2 &&
                 after_cancel.logprobs.front().entries.front().id ==
                     ExpectedTokens(4, 1).front(),
             "reclaimed sessions do not leak cancelled metadata");
    }
  }
  for (const bool stream : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    TextSchedulerPolicy policy;
    if (stream) {
      policy.max_buffered_output_bytes_per_request = 32;
      policy.max_buffered_output_bytes_total = 32;
    } else {
      policy.max_output_bytes_per_request = 32;
    }
    auto scheduler = MakeScheduler(control, 1, {}, policy);
    gufo::sampling::SamplingConfig config;
    config.logprobs = 0;
    bool failed = false;
    std::size_t scored = 0;
    try {
      scored = scheduler->Submit({1, 10}, 2, config, {}, stream)
                   .Wait()
                   .logprobs.size();
    } catch (const TextGenerationError& error) {
      failed = error.code() == TextGenerationErrorCode::kOutputBackpressure;
    }
    Expect(stream ? failed : scored == 2,
           stream ? "metadata counts toward backpressure limits"
                  : "metadata does not count toward the text byte limit");
  }
}

void TestScoringRequestsShareAWorkUnit() {
  for (const bool shared : {true, false}) {
    auto control = std::make_shared<FakeControl>();
    control->scoring_pack_rows = shared ? 64 : 0;
    control->block_prefill_label = 1;
    auto scheduler = MakeScheduler(control, 4);
    // A generating request holds the scheduler while the scoring requests
    // arrive, so all three are resident when it scores.
    auto peer = scheduler->Submit({1, 10}, 1, 0.0F);
    control->WaitForPrefill(1);
    std::vector<gufo::server::TextGenerationScheduler::Request> scorers;
    for (TextRunnerToken label : {2, 3, 4}) {
      auto metadata = ClientMetadata("scorer");
      metadata.score_tokens = {7, 8};
      scorers.push_back(
          scheduler->Submit({label, 20, 21}, 0, 0.0F, {}, false, metadata));
    }
    control->ReleasePrefill();
    for (auto& scorer : scorers) {
      const auto scored = scorer.Wait();
      Expect(scored.tokens == std::vector<gufo::sampling::TokenId>{7, 8},
             "each request of a scoring unit returns its own scores");
    }
    (void)peer.Wait();
    const auto batches = [&] {
      const std::lock_guard<std::mutex> lock(control->mutex);
      return control->score_batches;
    }();
    if (shared)
      Expect(batches == std::vector<std::size_t>{3},
             "resident scoring requests share one unit");
    else
      Expect(batches == std::vector<std::size_t>{1, 1, 1},
             "a runner without shared passes scores one request per unit");
  }
  // The pack bounds a unit: each request feeds 4 rows (3 prompt, 1 scored),
  // so a 5-row pack holds one.
  auto control = std::make_shared<FakeControl>();
  control->scoring_pack_rows = 5;
  control->block_prefill_label = 1;
  auto scheduler = MakeScheduler(control, 4);
  auto peer = scheduler->Submit({1, 10}, 1, 0.0F);
  control->WaitForPrefill(1);
  std::vector<gufo::server::TextGenerationScheduler::Request> scorers;
  for (TextRunnerToken label : {2, 3, 4}) {
    auto metadata = ClientMetadata("scorer");
    metadata.score_tokens = {7, 8};
    scorers.push_back(
        scheduler->Submit({label, 20, 21}, 0, 0.0F, {}, false, metadata));
  }
  control->ReleasePrefill();
  for (auto& scorer : scorers)
    (void)scorer.Wait();
  (void)peer.Wait();
  const std::lock_guard<std::mutex> lock(control->mutex);
  Expect(control->score_batches == std::vector<std::size_t>{1, 1, 1},
         "a scoring unit holds no more rows than the pack");
}

void TestScoringTakesTurnsWithDecoding() {
  // Scoring requests keep arriving while a request generates: each scoring
  // unit is followed by a decode step, so the generator keeps advancing.
  auto control = std::make_shared<FakeControl>();
  control->scoring_pack_rows = 64;
  control->slow_advance_time = std::chrono::milliseconds(2);
  auto scheduler = MakeScheduler(control, 4);
  auto generator = scheduler->Submit({1, 10}, 24, 0.0F);
  std::atomic<bool> done{false};
  std::vector<gufo::server::TextGenerationScheduler::Request> scorers;
  std::thread submitter([&] {
    // Keep a few requests in flight, as a scoring client does.
    std::size_t waited = 0;
    for (TextRunnerToken label = 2; !done.load() && label < 2000; ++label) {
      auto metadata = ClientMetadata("scorer");
      metadata.score_tokens = {7, 8};
      scorers.push_back(
          scheduler->Submit({label, 20, 21}, 0, 0.0F, {}, false, metadata));
      if (scorers.size() - waited > 3)
        (void)scorers[waited++].Wait();
    }
    while (waited < scorers.size())
      (void)scorers[waited++].Wait();
  });
  const auto generated = generator.Wait();
  done = true;
  submitter.join();
  Expect(generated.tokens == ExpectedTokens(1, 24),
         "a generator completes while scoring requests keep arriving");
  const auto events = control->Events();
  const auto advance = [](const Event& event) {
    return event.kind == EventKind::kAdvance && event.label == 1;
  };
  const auto first = std::find_if(events.begin(), events.end(), advance);
  const auto last = std::find_if(events.rbegin(), events.rend(), advance);
  std::size_t units = 0;
  std::size_t advances = 0;
  bool consecutive = false;
  bool previous_unit = false;
  for (auto it = first; first != events.end() && it != last.base(); ++it) {
    if (advance(*it)) {
      ++advances;
      previous_unit = false;
    } else if (it->kind == EventKind::kScoreUnit) {
      ++units;
      consecutive = consecutive || previous_unit;
      previous_unit = true;
    }
  }
  Expect(units > 0 && !consecutive && units <= advances,
         "scoring units alternate with the generator's decode steps");
}

void TestScoringTakesTurnsWithPrefill() {
  // Scoring requests keep arriving while a long prompt prefills in chunks:
  // the two take turns, so the prompt finishes while scoring continues.
  auto control = std::make_shared<FakeControl>();
  control->scoring_pack_rows = 64;
  control->max_context = 4096;
  control->prefill_capacity = 256;
  control->slow_prefill_label = 1;
  control->slow_prefill_time = std::chrono::milliseconds(2);
  auto scheduler = MakeScheduler(control, 4);
  std::vector<TextRunnerToken> prompt(3000, 10);
  prompt.front() = 1;
  std::atomic<bool> done{false};
  std::atomic<bool> started{false};
  std::vector<gufo::server::TextGenerationScheduler::Request> scorers;
  std::thread submitter([&] {
    std::size_t waited = 0;
    for (TextRunnerToken label = 2; !done.load() && label < 4000; ++label) {
      // Four clients: each may queue only a few requests.
      auto metadata = ClientMetadata("scorer" + std::to_string(label % 4));
      metadata.score_tokens = {7, 8};
      scorers.push_back(
          scheduler->Submit({label, 20, 21}, 0, 0.0F, {}, false, metadata));
      started = true;
      // More in flight than free sessions: a scoring request is admitted
      // as soon as a unit frees one, so scoring is always resident.
      if (scorers.size() - waited > 8)
        (void)scorers[waited++].Wait();
    }
    while (waited < scorers.size())
      (void)scorers[waited++].Wait();
  });
  while (!started.load())
    std::this_thread::yield();
  const auto generated = scheduler->Submit(prompt, 2, 0.0F).Wait();
  done = true;
  submitter.join();
  Expect(generated.tokens == ExpectedTokens(1, 2),
         "a long prompt completes while scoring requests keep arriving");
  const auto events = control->Events();
  const auto prefill = [](const Event& event) {
    return event.kind == EventKind::kPrefill && event.label == 1;
  };
  const auto first = std::find_if(events.begin(), events.end(), prefill);
  const auto last = std::find_if(events.rbegin(), events.rend(), prefill);
  std::size_t units = 0;
  std::size_t chunks = 0;
  bool consecutive = false;
  bool previous_unit = false;
  for (auto it = first; first != events.end() && it != last.base(); ++it) {
    if (prefill(*it)) {
      ++chunks;
      previous_unit = false;
    } else if (it->kind == EventKind::kScoreUnit) {
      ++units;
      consecutive = consecutive || previous_unit;
      previous_unit = true;
    }
  }
  Expect(units > 0 && chunks > 1 && !consecutive,
         "scoring units alternate with a long prompt's prefill chunks");
}

void TestScoringReturnsRawLogprobsWithoutDecoding() {
  for (const bool speculative : {false, true}) {
    auto control = std::make_shared<FakeControl>();
    control->multi_token_decode = speculative;
    auto scheduler = MakeScheduler(control, 2);
    auto metadata = ClientMetadata("scorer");
    metadata.score_tokens = {7, 8, 9};
    // A generating peer shares the decode round with the scoring request.
    auto peer = scheduler->Submit({2, 20}, 4, 0.0F);
    auto scoring = scheduler->Submit({1, 10, 11}, 0, 0.0F, {}, false, metadata);
    const auto scored = scoring.Wait();
    const auto generated = peer.Wait();
    Expect(scored.tokens == std::vector<gufo::sampling::TokenId>{7, 8, 9},
           "scoring returns the scored token ids");
    Expect(scored.logprobs.size() == 3 &&
               scored.logprobs[0].entries.size() == 1 &&
               scored.logprobs[0].entries[0].id == 7 &&
               scored.logprobs[2].entries[0].logprob == -0.09,
           "scoring returns the runner's raw logprob per token");
    Expect(scored.completion_tokens == 0 && scored.text.empty() &&
               scored.finish_reason ==
                   gufo::server::TextGenerationBackend::FinishReason::kStop,
           "scoring generates nothing");
    Expect(generated.tokens == ExpectedTokens(2, 4),
           "a peer decodes normally beside a scoring request");
    const auto events = control->Events();
    Expect(std::none_of(events.begin(), events.end(),
                        [](const Event& event) {
                          return event.kind == EventKind::kAdvance &&
                                 event.label == 1;
                        }),
           "a scoring request never advances a sampled token");
    Expect(std::count_if(events.begin(), events.end(),
                         [](const Event& event) {
                           return event.kind == EventKind::kScore;
                         }) == 3,
           "each scored token is scored once");
    Expect(std::none_of(events.begin(), events.end(),
                        [](const Event& event) {
                          return event.kind == EventKind::kPrefill &&
                                 event.label == 1;
                        }) &&
               std::count_if(events.begin(), events.end(),
                             [](const Event& event) {
                               return event.kind == EventKind::kScorePrompt &&
                                      event.label == 1 && event.index == 0 &&
                                      event.count == 3;
                             }) == 1,
           "a short scoring prompt is fed by its scoring work unit");
    // The scored tail is never published: the same prompt prefills again
    // and decodes from its own frontier.
    const auto again = scheduler->Submit({1, 10, 11}, 2, 0.0F).Wait();
    Expect(again.tokens == ExpectedTokens(1, 2),
           "a later request does not continue the scored state");
  }
  {
    // A long scoring prompt prefills in ordinary steps down to the tail
    // its scoring work unit feeds.
    auto control = std::make_shared<FakeControl>();
    control->max_context = 4096;
    auto scheduler = MakeScheduler(control, 1);
    auto metadata = ClientMetadata("scorer");
    metadata.score_tokens = {7, 8};
    std::vector<TextRunnerToken> prompt(1500, 30);
    prompt.front() = 3;
    const auto scored =
        scheduler->Submit(prompt, 0, 0.0F, {}, false, metadata).Wait();
    Expect(scored.tokens == std::vector<gufo::sampling::TokenId>{7, 8},
           "a long scoring prompt still scores its tokens");
    std::size_t prefilled = 0;
    std::size_t fed = 0;
    for (const auto& event : control->Events()) {
      if (event.label != 3)
        continue;
      if (event.kind == EventKind::kPrefill)
        prefilled += event.count;
      else if (event.kind == EventKind::kScorePrompt) {
        Expect(event.index == prefilled, "scoring continues the prefill");
        fed += event.count;
      }
    }
    Expect(prefilled == 1500 - 1024 && fed == 1024,
           "a scoring prompt prefills only to its scored tail");
  }
  auto control = std::make_shared<FakeControl>();
  auto scheduler = MakeScheduler(control, 1);
  auto metadata = ClientMetadata("scorer");
  metadata.score_tokens = {7};
  bool refused = false;
  try {
    (void)scheduler->Submit({1, 10}, 0, 0.0F, {}, true, metadata);
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  Expect(refused, "scoring refuses streaming");
  metadata.score_tokens.assign(control->max_context, 7);
  refused = false;
  try {
    (void)scheduler->Submit({1, 10}, 0, 0.0F, {}, false, metadata);
  } catch (const std::length_error&) {
    refused = true;
  }
  Expect(refused, "scoring refuses tokens past the context");
}

int main() {
  TestImageMemoryWaitAndRefusal();
  TestRunBetweenStepsWaitsForThePass();
  TestRunWhenIdleYieldsToRequests();
  TestTokenLogprobs();
  TestScoringReturnsRawLogprobsWithoutDecoding();
  TestScoringRequestsShareAWorkUnit();
  TestScoringTakesTurnsWithDecoding();
  TestScoringTakesTurnsWithPrefill();
  TestPublicationWaitUsesRecentSubstantialPrefill();
  // Log assertions in this binary match the plain "[LEVEL] [component]" text
  // captured from a redirected sink; a TTY stderr would tint the level tag.
  gufo::platform::SetEnv("NO_COLOR", "1");
  TestProgressLoggingIsOptInAndBounded();
  TestStructuredOutputIsPreparedBeforeServing();
  TestAdmissionLoggingIsDebugTierOnly();
  TestPromptProgressPrecedesStreamedTokens();
  TestStreamStartPrecedesPrefill();
  TestPromptProgressCancellation();
  TestPromptContextAllowsFrontierAlignment();
  TestIgnoreEosIsRequestScoped();
  TestEmptyTokenIsPublished();
  TestStopSequenceChunkBoundaries();
  TestContinuedStopSequences();
  TestStopSequencesPreserveExecutedState();
  TestStopPrefixFlushAndBatchIsolation();
  TestCancellationWithBufferedStopPrefix();
  for (const bool speculative : {false, true}) {
    for (const bool preview : {false, true}) {
      auto control = std::make_shared<FakeControl>();
      control->max_context = 256;
      control->multi_token_decode = speculative;
      control->preview_first_token = preview;
      auto scheduler = MakeScheduler(control, 2);
      const auto run = [&](std::size_t limit, std::size_t expected) {
        auto first = scheduler->Submit({1, 10}, limit, 0.0F);
        auto second = scheduler->Submit({2, 20, 30}, limit, 0.0F);
        const auto a = first.Wait();
        const auto b = second.Wait();
        Expect(a.tokens.size() == expected,
               "default/explicit limit respects remaining context");
        Expect(b.tokens.size() == (limit == 0 || limit > 253 ? 253 : limit),
               "concurrent requests have independent context budgets");
        Expect(a.finish_reason ==
                   gufo::server::TextGenerationBackend::FinishReason::kLength,
               "exhausted context is reported as length");
      };
      run(0, 254);
      run(1000, 254);
      for (std::size_t limit = 1; limit <= 8; ++limit)
        run(limit, limit);
      control->stop_after = 150;
      const auto stopped = scheduler->Submit({3}, 0, 0.0F).Wait();
      Expect(stopped.tokens.size() == 150 &&
                 stopped.finish_reason ==
                     gufo::server::TextGenerationBackend::FinishReason::kStop,
             "unlimited default passes 128 tokens and still respects EOS");
      for (const auto size : {256, 257}) {
        bool rejected = false;
        try {
          (void)scheduler->Submit(std::vector<TextRunnerToken>(size, 1), 0,
                                  0.0F);
        } catch (const std::length_error&) {
          rejected = true;
        }
        Expect(rejected, "full context is rejected before generation");
      }
    }
  }
  TestCapturedDecoderResumesBeforeMorePrefill();
  TestCapturedPrefillResumesBeforeRepeatedPeerPrefill();
  TestCapturesAtCapacityAllowQueuedProgress();
  TestShutdownCancelsRunnerAcquisition();
  TestSnapshotDoesNotBlockOtherRequests();
  TestFirstTokenPrecedesSnapshotAndPreservesBudget();
  TestIdlePrefillUsesBulkWorkUnit();
  TestConcurrentSharedPrefixesPrefillOnce();
  TestLeaderCancelledBeforeFollowerIsAdmitted();
  TestParkedFollowerSurvivesLeaderCancellation();
  TestSharedPrefixWaitRequiresSnapshots();
  TestParkedFollowersReserveVisibleSessions();
  TestBriefCaptureSettlesBeforePeerWork();
  TestRetainedHistoryBeatsSharedPrefixWait();
  TestAwaitedCheckpointSurvivesCachePressure();
  TestRunnerCanSkipUnusedFinalAdvance();
  TestPrefillDetectionReadmitsTheRequestOn();
  TestLongReprefillStaysOff();
  TestRunnerCanReuseExactIncrementalText();
  TestHeldTextEndsTheReply();
  TestLoopGuardEndsALoopingAnswer();
  TestLoopGuardGeneratedOpener();
  TestGeneratedOpenerWithoutGuard();
  TestLoopGuardInSpeculativeSteps();
  TestPendingLoopIsLoggedAtTheEnd();
  TestGenerationTraceRecordsPromptAndOutput();
  TestMultiTokenDecodePublishesDraftMetricsAndDisablesPrefixReuse();
  TestRequestTotalsDoNotNeedAConsumer();
  TestMultiTokenRunnerCanSwitchToBatchedExecution();
  TestSerialDecodeStepReportsResidentRequests();
  TestModelOwnedBatchMetrics();
  TestBatchFailureIsolation();
  TestBatchDeviceLossFailsSuccessfulPeers();
  TestMalformedBatchLaneFailsAlone();
  TestWholeBatchFailureProbesOnce();
  TestCancelledBatchLaneSkipsDeviceProbe();
  TestMultiResidentPrefillUsesBoundedWorkUnits();
  TestLonePrefillStopsOnAdmissionInterval();
  TestArrivalBesideResidentTail();
  TestArrivalDuringLonePrefillWaitsOneInterval();
  TestLonePrefillTakesLoneSteps();
  TestArrivalDoesNotWaitForAnotherLongChunk();
  TestLongPrefillsKeepWideFairTurns();
  TestShortArrivalBehindWaitingPrefill();
  TestShortPrefillRunsBeforeLongChunks();
  TestShortPriorityBypassIsBounded();
  TestCancelledShortPickIsNotCounted();
  for (const bool multi_token : {false, true}) {
    for (const bool batched : {false, true}) {
      if (batched && !multi_token)
        continue;
      TestDecodeActivePrefillIsBounded(multi_token, batched);
      TestPrefillYieldsToEveryDueDecoder(multi_token, batched);
      TestSlowPrefillChunkBuysDecodeTime(multi_token, batched);
    }
  }
  TestNonIncrementalRunnerFallsBackSafely();
  TestPendingLimitsRejectBeforeStateAdmission();
  TestTwoModelsShareServerLimits();
  TestPendingClientsAreRoundRobinAndIndividuallyBounded();
  TestExpiredQueuedRequestNeverConsumesState();
  TestSlowConsumerOutputIsBoundedAndReclaimed();
  TestCompletedAbandonedStreamReleasesOutputBudget();
  TestCompletedStreamOutlivesScheduler();
  TestGeneratedOutputLimitAppliesWithoutStreaming();
  TestFullOutputTotalSparesKeptUpStream();
  TestAdmissionReservationWaitsForResidents();
  TestMidGenerationAdmissionAndIsolatedTrajectories();
  TestMidGenerationRequestJoinsNextDecodeBatch();
  TestFifoReplacementAdmissionWithOneSlot();
  TestQueuedAndPrefillCancellation();
  TestServerMetricsAreLive();
  TestMetricsDuringCacheAdmission();
  TestSessionStatesFollowAdmittedRequests();
  TestDecodeCancellationAndStateReclamation();
  for (const bool mtp : {false, true})
    for (const auto contexts : {1U, 2U})
      for (const bool cancel : {false, true})
        TestProgressiveRows(mtp, contexts, cancel);
  TestProgressiveRows(true, 2, false, true);
  for (const bool mtp : {false, true})
    TestProgressiveRows(mtp, 2, false, false, true);
  TestFourResidentRequestsMakeProgress();
  TestRunnerFailureInvalidatesAndDoesNotPoisonReplacement();
  TestDeviceLossIsStickyAndReported();
  TestIdleDeviceProbe();
  TestIdleNotifiesRunnerWhileIdle();
  TestStallMonitor();
  Expect(
      counters->requests_processing.load() == 0 &&
          counters->requests_deferred.load() == 0,
      "all success, failure, cancellation and shutdown paths balance gauges");
  std::cout << "All text generation scheduler tests passed\n";
  return 0;
}
