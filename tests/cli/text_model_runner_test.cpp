#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/json.hpp"
#include "src/core/platform/env.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/core/text/runner_pool.hpp"
#include "src/families/qwen/control_tokens.hpp"
#include "src/families/qwen/vision/prompt.hpp"
#include "tests/cli/fake_text_cache.hpp"
#include "tests/support/temporary_directory.hpp"

using gufo::tokenization::kImEnd;
using gufo::tokenization::kImStart;

namespace {
using gufo::server::testing::FakeFrontier;
using gufo::server::testing::FakeTextAdapter;
using gufo::server::testing::FakeTextSlot;

using gufo::server::AbliterationReport;
using gufo::server::ChatRequest;
using gufo::server::TextDecodeSelection;
using gufo::server::TextExecutionPlan;
using gufo::server::TextExecutionPlanKind;
using gufo::server::TextModelRunner;
using gufo::server::TextPrefillStep;
using gufo::server::TextRunnerAdvance;
using gufo::server::TextRunnerCapabilities;
using gufo::server::TextRunnerDescriptor;
using gufo::server::TextRunnerDiskCacheOptions;
using gufo::server::TextRunnerPool;
using gufo::server::TextRunnerResourceClaim;
using gufo::server::TextRunnerState;
using gufo::server::TextRunnerToken;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "Assertion failed: " << message << '\n';
    std::exit(1);
  }
}

struct FakeStats {
  bool fail_after_advance{false};
  std::size_t states_created{0};
  std::size_t invalidations{0};
  std::size_t snapshot_restores{0};
  std::size_t snapshot_captures{0};
  std::size_t cancellation_bindings{0};
  std::size_t cancellation_clears{0};
  std::vector<std::vector<TextRunnerToken>> prepared_prefixes;
  std::vector<std::size_t> prefill_spans;
  std::vector<TextRunnerToken> advanced_tokens;
  std::vector<std::vector<TextRunnerToken>> advanced_batches;
};

class FakeState final : public TextRunnerState {
public:
  FakeState(std::shared_ptr<FakeStats> stats, FakeFrontier& state)
      : position(state.position),
        decode_count(state.decode_count),
        frontier(state.frontier),
        stats_(std::move(stats)) {}

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    cancellation_armed = static_cast<bool>(is_cancelled);
    if (is_cancelled) {
      ++stats_->cancellation_bindings;
    } else {
      ++stats_->cancellation_clears;
    }
  }

  bool cancellation_armed{false};

  [[nodiscard]] std::size_t CheckpointPosition() const override {
    return position;
  }
  void Invalidate() noexcept override {
    ++stats_->invalidations;
    position = 0;
    decode_count = 0;
    frontier.reset();
  }

  std::size_t& position;
  std::size_t& decode_count;
  std::optional<TextRunnerToken>& frontier;

private:
  std::shared_ptr<FakeStats> stats_;
};

FakeState& RequireFakeState(TextRunnerState& state) {
  auto* fake = dynamic_cast<FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

const FakeState& RequireFakeState(const TextRunnerState& state) {
  const auto* fake = dynamic_cast<const FakeState*>(&state);
  if (fake == nullptr) {
    throw std::logic_error("unexpected fake runner state");
  }
  return *fake;
}

class FakeRunner : public TextModelRunner {
public:
  using TextModelRunner::RunAdvanceBatch;

  FakeRunner(std::shared_ptr<FakeStats> stats,
             std::size_t state_capacity_bytes = 256,
             std::size_t retained_snapshot_capacity_bytes = 256)
      : stats_(std::move(stats)),
        state_capacity_bytes_(state_capacity_bytes),
        retained_snapshot_capacity_bytes_(retained_snapshot_capacity_bytes) {
    plans_.insert(plans_.end(), {{TextExecutionPlanKind::kBatched, 2},
                                 {TextExecutionPlanKind::kBatched, 4}});
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = "fake-model",
        .state_abi = "fake-state-v1",
        .max_context = 64,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = state_capacity_bytes_,
        .per_request_state_bytes = 64,
        .temporary_scratch_bytes = 16,
        .retained_snapshot_capacity_bytes = retained_snapshot_capacity_bytes_,
        .retained_snapshot_ceiling_bytes = retained_snapshot_ceiling_bytes,
        .requires_device_runtime_lock = false,
    };
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(text.size());
    for (const char value : text) {
      tokens.push_back(static_cast<unsigned char>(value));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    if (request.messages.empty()) {
      return std::nullopt;
    }
    return Tokenize(request.messages.front().content);
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      text += std::to_string(token);
    }
    return text;
  }

  std::unique_ptr<gufo::server::ComponentCacheResources>
  CreateComponentCacheResources(gufo::cache::ResourceLedger&) const override {
    auto adapter = std::make_unique<FakeTextAdapter>();
    adapter->created = [s = stats_] { ++s->states_created; };
    adapter->invalidated = [s = stats_] { ++s->invalidations; };
    adapter->captured = [s = stats_] { ++s->snapshot_captures; };
    adapter->restored = [s = stats_] { ++s->snapshot_restores; };
    return gufo::server::testing::FakeTextResources(std::move(adapter));
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      gufo::cache::Adapter&, gufo::cache::Slot& slot) const override {
    return std::make_unique<FakeState>(stats_,
                                       static_cast<FakeTextSlot&>(slot).state);
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& fake = RequireFakeState(state);
    if (fake.position != prefix.size()) {
      throw std::logic_error("fake retained prefix position mismatch");
    }
    stats_->prepared_prefixes.emplace_back(prefix.begin(), prefix.end());
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      const PrefillCheckpoint* = nullptr) const override {
    auto& fake = RequireFakeState(state);
    if (offset != fake.position || offset >= prompt.size()) {
      throw std::logic_error("invalid fake prefill position");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    stats_->prefill_spans.push_back(consumed);
    fake.position += consumed;
    const bool ready = fake.position == prompt.size();
    if (ready) {
      fake.frontier = 90;
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = ready,
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, gufo::sampling::SamplerState&) const override {
    auto& fake = RequireFakeState(state);
    if (!fake.frontier.has_value()) {
      throw std::logic_error("fake state has no decode frontier");
    }
    if (fake.decode_count == 2) {
      return {
          .stop = true,
          .token = 0,
          .piece = {},
      };
    }
    const TextRunnerToken token =
        *fake.frontier + static_cast<TextRunnerToken>(fake.decode_count);
    return {
        .token = token,
        .piece = std::to_string(token),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& fake = RequireFakeState(state);
    stats_->advanced_tokens.push_back(token);
    ++fake.position;
    ++fake.decode_count;
    if (stats_->fail_after_advance)
      throw std::runtime_error("injected failure after state mutation");
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    std::vector<TextRunnerToken> tokens;
    tokens.reserve(advances.size());
    for (const auto& advance : advances) {
      tokens.push_back(advance.token);
    }
    stats_->advanced_batches.push_back(std::move(tokens));
    for (const auto& advance : advances) {
      Advance(advance.state.get(), advance.token);
    }
  }

protected:
  std::shared_ptr<FakeStats> stats_;
  std::size_t state_capacity_bytes_;
  std::size_t retained_snapshot_capacity_bytes_;

public:
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;

private:
};

void TestPromptCountingValidatesCapabilitiesBeforeInference() {
  const auto stats = std::make_shared<FakeStats>();
  FakeRunner runner(stats);
  ChatRequest request;
  Expect(!runner.CountPromptTokens(request),
         "unsupported template has no count");
  gufo::tokenization::ChatMessage message;
  message.role = gufo::tokenization::ChatRole::kUser;
  message.content = std::string(runner.Descriptor().max_context + 1, 'x');
  request.messages.push_back(message);
  Expect(runner.CountPromptTokens(request) == message.content.size(),
         "counting accepts text beyond the execution context");
  // A text renderer can ignore images. Counting must reject them first,
  // including images carried by a tool result.
  for (const auto role : {gufo::tokenization::ChatRole::kUser,
                          gufo::tokenization::ChatRole::kTool}) {
    auto& input = request.messages.front();
    input.role = role;
    input.images = {{0, std::make_shared<const std::vector<std::uint8_t>>(
                            std::initializer_list<std::uint8_t>{1})}};
    bool rejected = false;
    try {
      (void)runner.CountPromptTokens(request);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    Expect(rejected,
           "text-only counting rejects images instead of dropping them");
  }
  Expect(stats->states_created == 0 && stats->prefill_spans.empty() &&
             stats->advanced_tokens.empty(),
         "counting never creates execution state or runs inference");
}

void TestBoundedPrefillDecodeAndPrefixReuse() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  Expect(pool.runner().Descriptor().model_id == "fake-model",
         "pool exposes the validated runner");
  Expect(pool.capacity() == 1, "pool exposes its bounded capacity");

  {
    auto request = pool.Acquire({1, 2, 3, 4});
    Expect(static_cast<bool>(request), "cold request acquires state");
    Expect(!request.cache_hit(), "first request is a miss");
    Expect(request.cached_prompt_tokens() == 0,
           "cold request starts at token zero");

    const auto first = request.Prefill(2);
    Expect(first.consumed_tokens == 2 && !first.decode_ready,
           "first prefill obeys its input budget");
    const auto second = request.Prefill(8);
    Expect(second.consumed_tokens == 2 && second.decode_ready,
           "second prefill reaches the decode frontier");

    const auto token_0 = request.SelectNext();
    Expect(!token_0.stop && token_0.token == 90,
           "first frontier token is selected");
    request.Advance();
    const auto token_1 = request.SelectNext();
    Expect(!token_1.stop && token_1.token == 91,
           "second frontier token is selected");
    request.Advance();
    Expect(request.SelectNext().stop,
           "runner reports an explicit stop boundary");
    request.Commit();
  }

  {
    auto extension = pool.Acquire({1, 2, 3, 4, 90, 91, 7, 8});
    Expect(extension.cache_hit(), "exact extension reuses opaque state");
    Expect(extension.cached_prompt_tokens() == 6,
           "cache boundary includes advanced decode tokens");
    Expect(
        stats->prepared_prefixes ==
            std::vector<std::vector<TextRunnerToken>>({{1, 2, 3, 4, 90, 91}}),
        "runner prepares retained metadata before suffix prefill");
    const auto suffix = extension.Prefill(16);
    Expect(suffix.consumed_tokens == 2 && suffix.decode_ready,
           "only the uncached suffix is prefetched");
    extension.Invalidate();
  }

  Expect(stats->prefill_spans == std::vector<std::size_t>({2, 2, 2}),
         "runner receives deterministic bounded prefill work units");
  Expect(stats->advanced_tokens == std::vector<TextRunnerToken>({90, 91}),
         "runner receives one decode advance per emitted token");
}

void TestAbandonedRequestRollsBackState() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  {
    auto request = pool.Acquire({4, 5, 6});
    (void)request.Prefill(3);
  }
  Expect(stats->invalidations == 1,
         "abandoned request invalidates partially executed state");

  auto retry = pool.Acquire({4, 5, 6, 7});
  Expect(!retry.cache_hit(), "rolled-back state is not reusable");
  retry.Invalidate();
}

void TestRequestBindsAndClearsCancellation() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 1);

  auto request = pool.Acquire({4, 5, 6}, [] { return false; });
  Expect(stats->cancellation_bindings == 1,
         "request binds its cancellation check to opaque state");
  request.Invalidate();
  Expect(stats->cancellation_clears >= 1,
         "request clears its cancellation check before releasing state");
}

void TestBatchedAdvancePreservesIndependentRequests() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<FakeRunner>(stats);
  TextRunnerPool pool(runner, 2);

  auto first = pool.Acquire({1});
  auto second = pool.Acquire({2});
  Expect(first.Prefill(1).decode_ready && second.Prefill(1).decode_ready,
         "independent requests reach their decode frontiers");
  Expect(first.SelectNext().token == 90 && second.SelectNext().token == 90,
         "independent requests select their pending tokens");

  const auto plan = pool.SelectDecodePlan(2);
  Expect(
      plan.kind == TextExecutionPlanKind::kBatched && plan.physical_width == 2,
      "two ready requests select W=2");

  std::array<TextRunnerPool::Request*, 2> requests{&first, &second};
  pool.AdvanceBatch(requests, plan);
  Expect(stats->advanced_batches ==
             std::vector<std::vector<TextRunnerToken>>{{90, 90}},
         "one batched runner call receives both request tokens");

  Expect(first.SelectNext().token == 91 && second.SelectNext().token == 91,
         "batched advance independently updates both request states");
  first.Invalidate();
  second.Invalidate();
}

void TestPartialBatchAdvance() {
  auto stats = std::make_shared<FakeStats>();
  FakeRunner runner(stats);
  FakeFrontier a, b, c;
  FakeState first(stats, a), middle(stats, b), last(stats, c);
  std::array<std::exception_ptr, 3> failures{};
  const std::array<TextRunnerAdvance, 3> lanes{{{first, 10, &failures[0]},
                                                {middle, 11, &failures[1]},
                                                {last, 12, &failures[2]}}};
  for (bool fail_pass : {false, true}) {
    failures = {};
    std::vector<TextRunnerToken> committed;
    runner.RunAdvanceBatch(
        lanes,
        [](std::size_t index, const TextRunnerAdvance&) {
          if (index == 1)
            throw std::invalid_argument("unready lane");
        },
        [fail_pass] {
          if (fail_pass)
            throw std::runtime_error("pass failed");
        },
        [&](std::size_t row, const TextRunnerAdvance& lane) {
          Expect(row == committed.size(), "surviving rows are contiguous");
          committed.push_back(lane.token);
        });
    Expect(failures[1] && bool(failures[0]) == fail_pass &&
               bool(failures[2]) == fail_pass,
           "failures belong to participating lanes");
    Expect(fail_pass ? committed.empty()
                     : committed == std::vector<TextRunnerToken>{10, 12},
           "only surviving rows of a successful pass commit");
  }
}

void TestResourceClaimsAreValidatedBeforeAllocation() {
  auto stats = std::make_shared<FakeStats>();
  std::string message;
  try {
    auto runner = std::make_shared<FakeRunner>(stats, 159);
    TextRunnerPool pool(runner, 2);
  } catch (const std::invalid_argument& error) {
    message = error.what();
  }
  Expect(!message.empty(), "aggregate request-state claim must fit capacity");
  Expect(message.find("2 sessions at 64-token context") != std::string::npos &&
             message.find("need 80 bytes") != std::string::npos &&
             message.find("only 159 bytes") != std::string::npos &&
             message.find("at most 1 session fits") != std::string::npos,
         "capacity rejection reports the claim and the sessions that fit");
  Expect(stats->states_created == 0,
         "invalid resource claim is rejected before state allocation");
}

void TestMultipleRunnerAdmissionAndCacheIsolation() {
  auto stats = std::make_shared<FakeStats>();
  std::size_t pending = 0;
  const auto runner = [&](std::size_t free) {
    return std::make_shared<FakeRunner>(stats, free);
  };
  // A separate allocation consumes free memory during load. Its bytes do
  // not belong to this model's slots and cannot offset this model's claim.
  class ChangingFree final : public FakeRunner {
  public:
    using FakeRunner::FakeRunner;
    TextRunnerResourceClaim ResourceClaim() const override {
      auto claim = FakeRunner::ResourceClaim();
      claim.state_capacity_bytes = stats_->states_created ? 80 : 160;
      return claim;
    }
  };
  TextRunnerPool first(std::make_shared<ChangingFree>(stats), 1, std::nullopt,
                       &pending);
  Expect(pending == 80, "unallocated device bytes stay reserved");
  try {
    TextRunnerPool too_large(runner(159), 1, std::nullopt, &pending);
    Expect(false, "two individually fitting runners must fit together");
  } catch (const std::invalid_argument&) {
    Expect(pending == 80, "failed load did not take a reservation");
  }
  TextRunnerPool second(runner(160), 1, std::nullopt, &pending);
  Expect(pending == 160, "exact-fit admission includes both runners");
  for (auto* pool : {&first, &second}) {
    auto cold = pool->Acquire({1, 2, 3});
    Expect(!cold.cache_hit(), "a different model cannot supply a live session");
    cold.Prefill(3);
    cold.Commit();
  }
  for (auto* pool : {&first, &second}) {
    auto warm = pool->Acquire({1, 2, 3, 4});
    Expect(warm.cached_prompt_tokens() == 3,
           "each runner retained its own session");
    warm.Invalidate();
  }
}

class SnapshotRunner : public FakeRunner {
public:
  using FakeRunner::FakeRunner;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = FakeRunner::Descriptor();
    descriptor.capabilities.snapshot = true;
    descriptor.capabilities.fork = true;
    return descriptor;
  }
};

class PartialRetentionRunner final : public SnapshotRunner {
public:
  using SnapshotRunner::SnapshotRunner;
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = SnapshotRunner::Descriptor();
    descriptor.capabilities.partial_prefill_retention = true;
    return descriptor;
  }
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      const PrefillCheckpoint* = nullptr) const override {
    armed_during_prefill.push_back(RequireFakeState(state).cancellation_armed);
    return SnapshotRunner::Prefill(state, prompt, offset, max_input_tokens);
  }
  mutable std::vector<bool> armed_during_prefill;
};

class InterruptedPrefillRunner final : public SnapshotRunner {
public:
  InterruptedPrefillRunner(std::shared_ptr<FakeStats> stats, bool& cancelled)
      : SnapshotRunner(std::move(stats), 256, 1), cancelled_(cancelled) {}
  TextRunnerDescriptor Descriptor() const override {
    auto descriptor = SnapshotRunner::Descriptor();
    descriptor.capabilities.partial_prefill_retention = true;
    descriptor.capabilities.prefill_rollback = supports_rollback;
    return descriptor;
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset, std::size_t max_input_tokens,
                          const PrefillCheckpoint* = nullptr) const override {
    if (!offset)
      return SnapshotRunner::Prefill(state, prompt, offset, max_input_tokens);
    armed = RequireFakeState(state).cancellation_armed;
    cancelled_ = cancel;
    if (corrupt_position)
      ++RequireFakeState(state).position;
    return {.consumed_tokens = consumed, .interrupted = true};
  }
  bool supports_rollback{true}, cancel{true}, corrupt_position{false};
  std::size_t consumed{};
  mutable bool armed{};

private:
  bool& cancelled_;
};

class SwitchingRunner final : public SnapshotRunner {
public:
  using SnapshotRunner::SnapshotRunner;
  [[nodiscard]] bool LiveStateReusable(
      const TextRunnerState& state) const override {
    return RequireFakeState(state).decode_count == 0;
  }
  [[nodiscard]] std::optional<AbliterationReport> DynamicAbliteration(
      TextRunnerState& state) const override {
    const auto& fake = RequireFakeState(state);
    AbliterationReport report;
    report.scores = {{"pol", 1.5F}};
    report.max_scores = {{"pol", 1.5F}};
    if (fake.decode_count > 0) {
      report.triggered = {"pol"};
      report.position = fake.position - fake.decode_count + 1;
      report.phase = "decode";
    }
    return report;
  }
};

void TestDynamicAbliterationKeepsOnlyTheOffPrefix() {
  auto stats = std::make_shared<FakeStats>();
  auto runner = std::make_shared<SwitchingRunner>(stats);
  TemporaryDirectory disk("gufo-abliteration-prefix");
  TextRunnerPool pool(runner, 1,
                      TextRunnerDiskCacheOptions{.directory = disk.path()});
  {
    auto root = pool.Acquire({1, 2, 3, 4});
    Expect(root.Prefill(4).decode_ready, "switching root prefill");
    const auto before = root.abliteration_report();
    Expect(before && before->triggered.empty() && !before->position,
           "OFF before the switch");
    (void)root.SelectNext();
    root.Advance();
    (void)root.SelectNext();
    root.Advance();
    const auto after = root.abliteration_report();
    Expect(after && after->triggered == std::vector<std::string>{"pol"} &&
               after->position == 5u && after->phase == "decode",
           "the report reaches the request");
    root.Commit();
  }
  {
    auto next = pool.Acquire({1, 2, 3, 4, 90, 91, 7});
    Expect(next.cache_hit() && next.cached_prompt_tokens() == 4,
           "the next turn continues from the OFF prompt checkpoint, not the "
           "switched live frontier");
    next.Invalidate();
  }
  // Without a switch the live frontier stays reusable.
  {
    auto root = pool.Acquire({5, 6});
    Expect(root.Prefill(2).decode_ready, "unswitched prefill");
    root.Commit();
    auto next = pool.Acquire({5, 6, 7});
    Expect(next.cached_prompt_tokens() == 2, "an OFF frontier stays live");
    next.Invalidate();
  }
}

void TestCancelledPrefillRetainsCompletedChunks() {
  for (const bool retains : {false, true}) {
    auto stats = std::make_shared<FakeStats>();
    const auto partial =
        std::make_shared<PartialRetentionRunner>(stats, 256, 1);
    std::shared_ptr<TextModelRunner> runner =
        retains ? std::static_pointer_cast<TextModelRunner>(partial)
                : std::make_shared<SnapshotRunner>(stats);
    TextRunnerPool pool(runner, 1);
    auto request =
        pool.Acquire({1, 2, 3, 4, 5, 6}, {}, [] { return false; }, {}, true, 5);
    const auto bindings = stats->cancellation_bindings;
    const auto step = request.Prefill(4);
    Expect(step.consumed_tokens == 4 && !step.decode_ready,
           "the first chunk does not complete the prompt");
    if (retains) {
      Expect(partial->armed_during_prefill == std::vector<bool>{false} &&
                 stats->cancellation_bindings == bindings + 1,
             "a prefill step runs to completion and re-arms the cancellation");
    }
    request.Cancel();
    auto continuation =
        pool.Acquire({1, 2, 3, 4, 5, 6, 7}, {}, {}, {}, true, 6);
    if (retains) {
      Expect(continuation.cached_prompt_tokens() == 4 &&
                 continuation.cache_restore_bytes() == 0,
             "a prefill cancelled between chunks keeps its live prefix");
    } else {
      Expect(continuation.cached_prompt_tokens() == 0,
             "runners without the capability discard a partial prefill");
    }
    continuation.Invalidate();
  }
}

void TestInterruptedPrefillRetainsOnlyItsEntryFrontier() {
  for (int scenario = 0; scenario < 5; ++scenario) {
    bool cancelled = false;
    auto stats = std::make_shared<FakeStats>();
    auto runner = std::make_shared<InterruptedPrefillRunner>(stats, cancelled);
    runner->supports_rollback = scenario != 1;
    runner->cancel = scenario != 2;
    runner->corrupt_position = scenario == 3;
    runner->consumed = scenario == 4 ? 1 : 0;
    TextRunnerPool pool(runner, 1);
    auto request = pool.Acquire(
        {1, 2, 3, 4, 5, 6}, {}, [&] { return cancelled; }, {}, true, 5);
    Expect(request.Prefill(4).consumed_tokens == 4,
           "a completed chunk precedes the interrupted pass");
    std::string error;
    try {
      (void)request.Prefill(2);
    } catch (const std::runtime_error& failure) {
      error = failure.what();
    }
    Expect(error == (scenario == 0 ? "generation cancelled"
                                   : "invalid interrupted prefill frontier"),
           "only a cancelled, rolled-back pass may retain its entry frontier");
    if (runner->supports_rollback)
      Expect(runner->armed, "rollback runners keep layer cancellation armed");
    request.Cancel();
    cancelled = false;
    auto resumed = pool.Acquire({1, 2, 3, 4, 5, 6, 7});
    Expect(resumed.cached_prompt_tokens() == (scenario == 0 ? 4 : 0),
           "invalid interrupted state must never become a cache hit");
    resumed.Invalidate();
  }
}

void TestCancellationRetainsOnlyCompletedWork() {
  for (const bool pending : {false, true}) {
    auto stats = std::make_shared<FakeStats>();
    TemporaryDirectory disk("gufo-cancel-branch");
    TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1,
                        TextRunnerDiskCacheOptions{.directory = disk.path()});
    auto request = pool.Acquire({1, 2});
    request.Prefill(2);
    Expect(request.SelectNext().token == 90, "first cancellation token");
    request.Advance();
    if (pending)
      Expect(request.SelectNext().token == 91, "selected but unexecuted token");
    request.Cancel();
    Expect(
        stats->advanced_tokens.size() == 1 && stats->snapshot_captures == 1,
        "cancellation neither advances a pending token nor starts a snapshot");
    auto continuation = pool.Acquire({1, 2, 90, 91, 7});
    Expect(continuation.cached_prompt_tokens() == 3 &&
               continuation.cache_restore_bytes() == 0,
           "cancelled conversation retains the exact completed live frontier");
    continuation.Invalidate();
    auto branch = pool.Acquire({1, 2, 8});
    Expect(branch.cached_prompt_tokens() == 2,
           "the original prompt remains available for branching after "
           "cancellation");
    branch.Invalidate();
  }

  auto stats = std::make_shared<FakeStats>();
  TemporaryDirectory disk("gufo-cancel-branch");
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1,
                      TextRunnerDiskCacheOptions{.directory = disk.path()});
  auto request = pool.Acquire({1, 2});
  request.Prefill(2);
  (void)request.SelectNext();
  stats->fail_after_advance = true;
  try {
    request.Advance();
    Expect(false, "mutating failure must throw");
  } catch (const std::runtime_error&) {
  }
  request.Cancel();
  auto continuation = pool.Acquire({1, 2, 90, 7});
  Expect(
      continuation.cached_prompt_tokens() == 2 &&
          continuation.cache_restore_bytes() > 0,
      "a failed operation restores the immutable prompt, never mutated state");
  continuation.Invalidate();
}

void TestPromptReuseCanBeDisabledPerRequest() {
  auto stats = std::make_shared<FakeStats>();
  TextRunnerPool pool(std::make_shared<SnapshotRunner>(stats), 1);
  {
    auto initial = pool.Acquire({1, 2});
    initial.Prefill(2);
    (void)initial.SelectNext();
    initial.Advance();
    initial.Commit();
  }
  const auto restores = stats->snapshot_restores;
  auto cold = pool.Acquire({1, 2, 90, 7}, {}, {}, {}, false);
  Expect(!cold.cache_hit() && cold.cached_prompt_tokens() == 0 &&
             stats->snapshot_restores == restores,
         "cache_prompt=false bypasses both live and immutable RAM frontiers");
  Expect(cold.Prefill(8).consumed_tokens == 4,
         "disabled reuse processes every prompt token");
  cold.Commit();
  auto retained = pool.Acquire({1, 2, 90, 7, 8});
  Expect(retained.cached_prompt_tokens() == 4,
         "a no-reuse request can populate the cache for later requests");
  retained.Invalidate();
}

void TestMeminfoAvailableExcludesFreeCma() {
  using gufo::server::MeminfoAvailableBytes;
  constexpr std::uint64_t kib = 1024;
  // Ubuntu 26.04's KHO scratch reports free CMA pages with CmaTotal 0.
  Expect(MeminfoAvailableBytes("MemTotal:       131072000 kB\n"
                               "MemAvailable:   100000000 kB\n"
                               "CmaTotal:               0 kB\n"
                               "CmaFree:         13034628 kB\n") ==
             (100000000 - 13034628) * kib,
         "free CMA pages are not available for snapshots");
  Expect(MeminfoAvailableBytes("MemAvailable:   8000000 kB\n") == 8000000 * kib,
         "MemAvailable is used unchanged without a CmaFree line");
  Expect(
      MeminfoAvailableBytes("CmaFree:  9000 kB\nMemAvailable:  4000 kB\n") == 0,
      "free CMA beyond MemAvailable saturates at zero");
  Expect(!MeminfoAvailableBytes("MemTotal:  4000 kB\nCmaFree:  10 kB\n"),
         "missing MemAvailable keeps the caller's fallback");
}

/// The host reserve and free CMA pages overlap (upstream #1198): the OS keeps
/// its reserve in pages pins cannot take, so the ceiling subtracts the larger
/// of the two, never their sum, and still never counts CMA pages as pinnable.
void TestSnapshotCeilingOverlapsCmaWithReserve() {
  using gufo::server::HostMemorySample;
  using gufo::server::MeminfoSample;
  using gufo::server::PinnableBytes;
  using gufo::server::SnapshotBudgetBytes;
  using gufo::server::SnapshotCeilingBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  constexpr std::uint64_t reserve = gufo::server::kHostSnapshotHeadroomBytes;
  // A cold boot on Ubuntu 26.04: 8.74 GiB of KHO scratch reported as CmaFree.
  const auto parsed = MeminfoSample(
      "MemTotal:       131072000 kB\n"
      "MemAvailable:    9437184 kB\n"
      "CmaTotal:               0 kB\n"
      "CmaFree:         9164288 kB\n");
  Expect(parsed && parsed->available == 9437184ULL * 1024 &&
             parsed->cma_free == 9164288ULL * 1024,
         "MemAvailable and CmaFree parse in bytes");
  Expect(parsed->cgroup_available == std::numeric_limits<std::uint64_t>::max(),
         "parsed meminfo has no cgroup limit");
  Expect(!MeminfoSample("MemTotal: 4000 kB\nCmaFree: 10 kB\n"),
         "missing MemAvailable keeps the caller's fallback");
  Expect(MeminfoSample("MemAvailable: 8 kB\n")->cma_free == 0,
         "no CmaFree line means no free CMA pages");

  // 40 GiB available, 8 GiB of it free CMA: pins may take 32 GiB, the OS
  // keeps the 8 GiB of CMA pages, which covers its 4 GiB reserve.
  HostMemorySample kho{.available = 40 * gib, .cma_free = 8 * gib};
  Expect(SnapshotCeilingBytes(kho) == 32 * gib,
         "free CMA pages larger than the reserve are subtracted once");
  Expect(PinnableBytes(kho) == 32 * gib && SnapshotBudgetBytes(kho) == 16 * gib,
         "the automatic budget stays half of the non-CMA pages");
  // Less free CMA than the reserve: the reserve decides.
  HostMemorySample small{.available = 40 * gib, .cma_free = 1 * gib};
  Expect(SnapshotCeilingBytes(small) == 40 * gib - reserve,
         "a reserve larger than free CMA is subtracted once");
  // Without CMA the ceiling is unchanged.
  HostMemorySample none{.available = 40 * gib};
  Expect(SnapshotCeilingBytes(none) == 36 * gib,
         "no CMA leaves available minus the reserve");
  // CmaFree beyond MemAvailable leaves nothing for pins.
  HostMemorySample over{.available = 4 * gib, .cma_free = 9 * gib};
  Expect(SnapshotCeilingBytes(over) == 0 && PinnableBytes(over) == 0,
         "free CMA beyond MemAvailable saturates at zero");

  // A cgroup limit gives no CMA credit: its own reserve applies in full.
  HostMemorySample limited = kho;
  limited.cgroup_available = 20 * gib;
  Expect(SnapshotCeilingBytes(limited) == 20 * gib - reserve,
         "a cgroup limit keeps the full reserve below it");
  Expect(PinnableBytes(limited) == 20 * gib,
         "a cgroup limit bounds pinnable memory");
  limited.cgroup_available = 2 * gib;
  Expect(SnapshotCeilingBytes(limited) == 0,
         "a cgroup below the reserve leaves no ceiling");
}

void TestCgroupAvailableCountsReclaimableCache() {
  namespace fs = std::filesystem;
  using gufo::server::CgroupAvailableBytes;
  constexpr std::uint64_t gib = std::uint64_t{1} << 30;
  const auto root =
      fs::temp_directory_path() /
      ("gufo_cgroup_test_" + std::to_string(gufo::platform::ProcessId()));
  fs::remove_all(root);
  const auto write = [&](const fs::path& dir, const char* name,
                         const std::string& text) {
    fs::create_directories(root / dir);
    std::ofstream(root / dir / name) << text << "\n";
  };
  const auto level = [&](const fs::path& dir, const std::string& max,
                         std::uint64_t current,
                         std::optional<std::uint64_t> inactive_file) {
    write(dir, "memory.max", max);
    write(dir, "memory.current", std::to_string(current));
    fs::remove(root / dir / "memory.stat");
    if (inactive_file)
      write(dir, "memory.stat",
            "anon 1\ninactive_file " + std::to_string(*inactive_file) +
                "\nactive_file 5");
  };
  const std::string member = "0::/pod/ctr\n";
  const auto host = 500 * gib;

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 33 * gib,
         "inactive file pages count as available");
  Expect(CgroupAvailableBytes(root, member, 10 * gib) == 10 * gib,
         "host MemAvailable still bounds the result");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, std::nullopt);
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "missing memory.stat keeps memory.current as used");
  const auto stat = [&](const std::string& text) {
    write("pod/ctr", "memory.stat", text);
  };
  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  stat("anon 1\nactive_file 5\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "memory.stat without inactive_file keeps memory.current as used");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty lots\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed memory.stat value is ignored");
  stat("inactive_file notanumber\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "a malformed inactive_file value is ignored");
  stat("inactive_file " + std::to_string(32 * gib) + "\nfile_dirty " +
       std::to_string(3 * gib) + "\nfile_writeback " + std::to_string(1 * gib) +
       "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 29 * gib,
         "dirty and writeback pages stay charged");
  stat("inactive_file " + std::to_string(2 * gib) + "\nfile_dirty " +
       std::to_string(5 * gib) + "\n");
  Expect(CgroupAvailableBytes(root, member, host) == 1 * gib,
         "dirty pages beyond inactive_file reclaim nothing");

  level("pod/ctr", std::to_string(80 * gib), 10 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 80 * gib,
         "inactive file larger than current saturates");

  level("pod/ctr", std::to_string(80 * gib), 79 * gib, 32 * gib);
  level("pod", std::to_string(40 * gib), 30 * gib, 5 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "a tighter parent limit wins");

  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == 15 * gib,
         "an unlimited level defers to its ancestors");
  fs::remove_all(root / "pod");
  level("", "max", 79 * gib, 32 * gib);
  level("pod/ctr", "max", 79 * gib, 32 * gib);
  Expect(CgroupAvailableBytes(root, member, host) == host,
         "unlimited cgroups leave host availability unchanged");
  fs::remove_all(root);
}

void TestPreparedConstraintVocabularyKeepsGrammarBehavior() {
  // Startup preparation changes when the vocabulary is built, not
  // what it allows: one build, reused by every binding, with the same masks
  // and accepted states as a runner that builds it for its first request.
  class VocabularyRunner final : public FakeRunner {
  public:
    VocabularyRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      ++builds;
      // Single bytes, a few multi-byte pieces and a stop token.
      static const std::vector<std::string> extra{"{\"", "\":", "\",\"",
                                                  "ab",  "12",  "\"}"};
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          128 + extra.size() + 1, [](std::uint32_t id) {
            if (id < 128)
              return gufo::sampling::ConstraintVocabulary::Piece{
                  std::string(1, static_cast<char>(id)), false};
            if (id < 128 + extra.size())
              return gufo::sampling::ConstraintVocabulary::Piece{
                  extra[id - 128], false};
            return gufo::sampling::ConstraintVocabulary::Piece{"", true};
          });
    }
    mutable std::size_t builds{0};
  };
  const VocabularyRunner prepared;
  const VocabularyRunner lazy;
  const auto size = prepared.PrepareConstraintVocabulary();
  Expect(size == 135 && prepared.PrepareConstraintVocabulary() == size &&
             prepared.builds == 1,
         "preparation builds the vocabulary once");
  const auto grammar = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{"keyword":{"type":"string"},)"
          R"("n":{"type":"integer"}},"required":["keyword","n"],)"
          R"("additionalProperties":false})"),
      false);
  const auto other = gufo::sampling::JsonConstraint::Compile(
      gufo::json::parse(
          R"({"type":"object","properties":{},"additionalProperties":false})"),
      false);
  const auto binding = prepared.BindConstraint(grammar);
  Expect(prepared.BindConstraint(other)->vocabulary == binding->vocabulary &&
             prepared.builds == 1,
         "constrained requests reuse the prepared vocabulary");
  const auto reference = lazy.BindConstraint(grammar);
  Expect(lazy.builds == 1, "without preparation the first binding builds it");
  // {"keyword":"ab","n":12} in mixed single- and multi-byte pieces.
  const std::vector<std::uint32_t> tokens{128, 'k', 'e', 'y', 'w', 'o',
                                          'r', 'd', 129, '"', 131, 130,
                                          'n', 129, 132, '}'};
  auto state = grammar->Start();
  auto expected = grammar->Start();
  for (const auto token : tokens) {
    const auto mask = binding->Allowed(state);
    Expect(*mask == *reference->Allowed(expected) && (*mask)[token],
           "a prepared vocabulary allows the same tokens");
    state = binding->vocabulary->Accept(*grammar, state, token);
    expected = reference->vocabulary->Accept(*grammar, expected, token);
  }
  Expect(grammar->Complete(state) && grammar->Complete(expected) &&
             *binding->Allowed(state) == *reference->Allowed(expected),
         "both bindings complete the same output");
}

// Inkling 2's constrained requests (kInkling2 with its grammar markers): the
// call syntax and the reasoning phase are written in the model's own control
// tokens, the prompt is unchanged, and a runner without markers keeps the
// <think> phase only for a reasoning prompt (upstream #1013's
// ToolGrammarSyntax and ReasoningGrammarMarkers, test
// TestProviderToolDialectSelection).
void TestInkling2ConstrainedRequests() {
  using Constraint = gufo::sampling::JsonConstraint;
  using Initial = gufo::server::OutputPhase;
  class InklingRunner final : public FakeRunner {
  public:
    InklingRunner(bool markers, Initial initial)
        : FakeRunner(std::make_shared<FakeStats>()), initial_(initial) {
      tool_format_ = Constraint::ToolFormat::kJsonBlocks;
      if (markers)
        reasoning_markup_ = ReasoningGrammarMarkup{
            "<|content_thinking|>",
            "<|end_message|><|message_model|><|content_text|>"};
    }
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }
    Initial InitialOutputState(const ChatRequest&) const override {
      return initial_;
    }

  private:
    Initial initial_;
  };
  const auto accepts = [](const Constraint& grammar, std::string_view text) {
    auto state = grammar.Start();
    for (const unsigned char byte : text) {
      state = grammar.Advance(state, byte);
      if (state.empty())
        return false;
    }
    return grammar.Complete(state);
  };
  const std::string call =
      R"(<|content_invoke_tool_json|>{"name":"record","args":{"text":"hi"}})"
      "<|end_message|>";
  const std::string thought = "<|content_thinking|>plan<|end_message|>";
  const std::string close = "<|message_model|><|content_text|>";
  const InklingRunner runner(true, Initial::kAuto);
  for (const auto choice :
       {ChatRequest::ToolChoice::kRequired, ChatRequest::ToolChoice::kAuto,
        ChatRequest::ToolChoice::kNone}) {
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.tool_choice = choice;
    request.tools = {
        {.name = "record",
         .parameters_json =
             R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
    gufo::sampling::SamplingConfig sampling;
    std::optional<Constraint::ToolFormat> format;
    const auto constrained =
        gufo::server::ConstrainChatRequest(request, runner, &sampling, &format);
    Expect(format == Constraint::ToolFormat::kJsonBlocks,
           "the runner's format selects Inkling 2's dialect");
    if (choice == ChatRequest::ToolChoice::kNone) {
      Expect(!constrained && !sampling.constraint,
             "tool_choice none leaves the output unconstrained");
      continue;
    }
    Expect(constrained && sampling.constraint &&
               constrained->messages.size() == 1 &&
               constrained->messages.front().framing_suffix.empty(),
           "Inkling 2 constrains without a JSON instruction");
    const bool automatic = choice == ChatRequest::ToolChoice::kAuto;
    const auto& grammar = *sampling.constraint->grammar;
    Expect(accepts(grammar, call), "the call grammar constrains the request");
    Expect(accepts(grammar, thought + "<|message_model|>record" + call),
           "a call header ends a thought the model opened");
    Expect(accepts(grammar, thought + close + call),
           "a call may follow the thought's answer framing");
    Expect(accepts(grammar, "<think>plan</think>" + call) == automatic,
           "the grammar's reasoning phase is not <think> (prose under auto)");
    Expect(
        accepts(
            grammar,
            R"(<tool_call>{"name":"record","arguments":{"text":"hi"}}</tool_call>)") ==
            automatic,
        "the JSON envelope is no Inkling 2 call, only prose");
    Expect(!accepts(grammar, R"(<|content_invoke_tool_json|>{"name":"record",)"
                             R"("args":{"text": "hi"}}<|end_message|>)"),
           "arguments are compact");
    Expect(accepts(grammar, "Plain answer.") == automatic &&
               accepts(grammar, thought + close + "Plain answer.") == automatic,
           "only automatic tool choice admits a plain answer");
  }
  // A response format after an optional thought.
  {
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.response_format = Constraint::Compile(
        gufo::json::parse(
            R"({"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false})"),
        true);
    gufo::sampling::SamplingConfig sampling;
    const auto constrained =
        gufo::server::ConstrainChatRequest(request, runner, &sampling);
    Expect(constrained && sampling.constraint, "a response format constrains");
    const auto& grammar = *sampling.constraint->grammar;
    Expect(accepts(grammar, R"({"ok":true})") &&
               accepts(grammar, thought + close + R"({"ok":true})") &&
               !accepts(grammar, thought + close + "no") &&
               !accepts(grammar, "<think>x</think>{\"ok\":true}"),
           "the answer follows Inkling 2's own reasoning framing");
  }
  // Without markers a kAuto prompt has no reasoning phase, and a reasoning
  // prompt keeps </think>: the formats before kInkling2 are unchanged.
  for (const auto initial : {Initial::kAuto, Initial::kReasoning}) {
    const InklingRunner plain(false, initial);
    ChatRequest request;
    request.messages.emplace_back(gufo::tokenization::ChatRole::kUser, "go");
    request.tool_choice = ChatRequest::ToolChoice::kRequired;
    request.tools = {
        {.name = "record",
         .parameters_json =
             R"({"type":"object","properties":{},"additionalProperties":false})"}};
    gufo::sampling::SamplingConfig sampling;
    (void)gufo::server::ConstrainChatRequest(request, plain, &sampling);
    const std::string empty =
        R"(<|content_invoke_tool_json|>{"name":"record","args":{}})"
        "<|end_message|>";
    const auto& grammar = *sampling.constraint->grammar;
    // A call header ends an open reasoning phase too.
    Expect(accepts(grammar, empty) && accepts(grammar, "x</think>" + empty) ==
                                          (initial == Initial::kReasoning),
           "without markers the reasoning phase is the default one");
  }
}

void TestServerInstructionsAreFraming() {
  using namespace gufo::tokenization;
  class ConstraintRunner final : public FakeRunner {
  public:
    explicit ConstraintRunner(gufo::sampling::JsonConstraint::ToolFormat format)
        : FakeRunner(std::make_shared<FakeStats>()) {
      tool_format_ = format;
    }
    std::shared_ptr<const gufo::sampling::ConstraintVocabulary>
    BuildConstraintVocabulary() const override {
      return std::make_shared<gufo::sampling::ConstraintVocabulary>(
          256, [](std::uint32_t id) {
            return gufo::sampling::ConstraintVocabulary::Piece{
                std::string(1, static_cast<char>(id)), false};
          });
    }
  };
  // Only runners without a native call syntax use the JSON envelope and its
  // instruction; a native runner never switches syntax for a schema (#383).
  const ConstraintRunner runner(
      gufo::sampling::JsonConstraint::ToolFormat::kJson);
  const ConstraintRunner native_runner(
      gufo::sampling::JsonConstraint::ToolFormat::kTaggedParameters);
  for (const auto format :
       {gufo::sampling::JsonConstraint::ToolFormat::kTaggedParameters,
        gufo::sampling::JsonConstraint::ToolFormat::kJsonBlocks}) {
    const ConstraintRunner plain_runner(format);
    for (const bool json : {false, true}) {
      ChatRequest request;
      if (json)
        request.response_format = gufo::sampling::JsonConstraint::Compile(
            gufo::json::parse(
                R"({"type":"object","properties":{},"additionalProperties":false})"),
            false);
      gufo::sampling::SamplingConfig sampling;
      std::optional<gufo::sampling::JsonConstraint::ToolFormat> observed;
      const auto constrained = gufo::server::ConstrainChatRequest(
          request, plain_runner, &sampling, &observed);
      Expect(observed == format && constrained.has_value() == json,
             "plain and JSON answers retain the native output dialect");
    }
  }
  std::vector<std::string> vocab;
  for (int i = 0; i < 256; ++i)
    vocab.emplace_back(1, static_cast<char>(i));
  std::unordered_map<std::string, TokenId> specials;
  for (std::string_view token : std::initializer_list<std::string_view>{
           kImStart, kImEnd, "<think>", "</think>", "<tool_call>",
           "</tool_call>"}) {
    specials.emplace(token, vocab.size());
    vocab.emplace_back(token);
  }
  std::string error;
  auto tokenizer =
      QwenTokenizer::CreateFromVocabulary(vocab, {}, specials, &error);
  Expect(tokenizer != nullptr, "instruction tokenizer fixture initializes");
  ChatTemplateOptions options;
  options.enable_thinking = false;
  for (
      const auto schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n\\"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})"}) {
    for (const auto role :
         {ChatRole::kUser, ChatRole::kSystem, ChatRole::kDeveloper}) {
      for (const bool literal_client_tags : {false, true}) {
        ChatRequest request;
        request.reasoning.enabled = false;
        request.tool_choice = ChatRequest::ToolChoice::kRequired;
        request.tools = {{.name = "record", .parameters_json = schema}};
        const std::string client = literal_client_tags
                                       ? "Client <tool_call>example</tool_call>"
                                       : "Be concise.  ";
        if (role != ChatRole::kUser)
          request.messages.emplace_back(role, client);
        request.messages.emplace_back(
            ChatRole::kUser, role == ChatRole::kUser ? client : "Call record.");
        gufo::sampling::SamplingConfig sampling;
        std::optional<gufo::sampling::JsonConstraint::ToolFormat> format;
        const auto constrained = gufo::server::ConstrainChatRequest(
            request, runner, &sampling, &format);
        Expect(
            constrained &&
                format == gufo::sampling::JsonConstraint::ToolFormat::kJson &&
                sampling.constraint,
            "the actual request path selects and binds the JSON fallback");
        Expect(constrained->messages.front().content ==
                   (role == ChatRole::kUser ? "" : client),
               "server instructions do not mutate client system/developer "
               "content");
        Expect(request.messages.front().content == client,
               "constraint construction leaves the original request untouched");
        const auto& instruction = constrained->messages.front().framing_suffix;
        Expect(instruction.find("<tool_call>") != std::string::npos &&
                   instruction.find("</tool_call>") != std::string::npos,
               "JSON fallback uses the server framing field");
        const auto prepared = gufo::models::qwen::vision::Prepare(
            *tokenizer, constrained->messages, constrained->tools, options, {},
            8192);
        auto without = constrained->messages;
        without.front().framing_suffix.clear();
        const auto baseline = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, without, constrained->tools, options);
        Expect(baseline.has_value(), "client-only template encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"}) {
          const auto id = *tokenizer->FindSpecialToken(tag);
          Expect(
              std::count(prepared.tokens.begin(), prepared.tokens.end(), id) ==
                  std::count(baseline->begin(), baseline->end(), id) + 1,
              "each server delimiter is exactly one special token, including "
              "beside literal client tags");
        }
        const auto client_only = QwenChatTemplate::RenderAndTokenize(
            *tokenizer, request.messages, options);
        Expect(client_only.has_value(), "client tag control encodes");
        for (const auto* tag : {"<tool_call>", "</tool_call>"})
          Expect(std::count(client_only->begin(), client_only->end(),
                            *tokenizer->FindSpecialToken(tag)) == 0,
                 "client-supplied delimiter spellings remain ordinary text");
        if (!literal_client_tags) {
          auto legacy = constrained->messages;
          legacy.front().content += legacy.front().framing_suffix;
          legacy.front().framing_suffix.clear();
          const auto rendered =
              QwenChatTemplate::Render(legacy, constrained->tools, options);
          TokenizerOptions framing;
          framing.parse_special_tokens = true;
          Expect(rendered &&
                     prepared.tokens == tokenizer->Encode(*rendered, framing),
                 "the full fallback prompt exactly matches main's legacy "
                 "instruction tokenization");
        }
      }
    }
  }
  {
    ChatRequest request(
        {{ChatRole::kUser, "Use record"}, {ChatRole::kAssistant, "<tool_"}});
    request.tools.push_back({"record", "", "{\"type\":\"object\"}"});
    request.continue_final_message = true;
    request.tool_choice = ChatRequest::ToolChoice::kRequired;
    gufo::sampling::SamplingConfig sampling;
    const auto continued =
        gufo::server::ConstrainChatRequest(request, native_runner, &sampling);
    Expect(continued && sampling.constraint_initial_state != nullptr &&
               continued->messages.front().framing_suffix.empty(),
           "native continuation seeds the grammar without changing the prompt");
    gufo::sampling::SamplerState sampler(sampling);
    Expect(sampler.CanSelectArgmax('c') && !sampler.CanSelectArgmax('x'),
           "the sampler continues the partial tool opener");
  }
  // JSON-object prompts, schema prompts and their optional descriptions use
  // the same framing field. Native tools add no instruction or prompt work.
  for (const bool schema : {false, true}) {
    ChatRequest request(
        {{ChatRole::kSystem, "Client <tool_call>literal</tool_call>"},
         {ChatRole::kUser, "Return JSON."}});
    request.reasoning.enabled = false;
    request.response_format =
        schema
            ? gufo::sampling::JsonConstraint::Compile(
                  gufo::json::parse(
                      R"({"type":"object","properties":{"text":{"type":"string","const":"<tool_call>"}},"required":["text"],"additionalProperties":false})"),
                  true)
            : gufo::sampling::JsonConstraint::Object();
    request.response_format_description = "Describe <tool_call> in the schema.";
    gufo::sampling::SamplingConfig sampling;
    auto constrained =
        gufo::server::ConstrainChatRequest(request, runner, &sampling);
    Expect(constrained &&
               constrained->messages.front().content ==
                   request.messages.front().content &&
               constrained->messages.front().framing_suffix.find(
                   request.response_format_description + "\n\n" +
                   request.response_format->prompt()) != std::string::npos,
           "response formats and descriptions are separated from client "
           "message content");
    const auto tokens = QwenChatTemplate::RenderAndTokenize(
        *tokenizer, constrained->messages, options);
    Expect(tokens && std::count(tokens->begin(), tokens->end(),
                                *tokenizer->FindSpecialToken("<tool_call>")) ==
                         (schema ? 2 : 1),
           "generated description/schema instruction tags retain framing token "
           "identity");
  }
  ChatRequest native({{ChatRole::kUser, "Call record."}});
  native.reasoning.enabled = false;
  native.tools = {
      {.name = "record",
       .parameters_json =
           R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})"}};
  gufo::sampling::SamplingConfig sampling;
  const auto constrained =
      gufo::server::ConstrainChatRequest(native, native_runner, &sampling);
  Expect(constrained && constrained->messages.front().framing_suffix.empty(),
         "native constraints add no instruction or change to the prompt");
  // Schemas native tags cannot enforce exactly, beside an ordinary neighbor,
  // under every tool choice: the request stays native as in llama.cpp, so the
  // prompt is the client's own and needs no extra prefill.
  for (
      const auto* schema :
      {R"({"type":"object","properties":{"text":{"type":"string","const":"\n</parameter>\n"}},"required":["text"],"additionalProperties":false})",
       R"({"type":"object","properties":{"text":{"type":"string"}},"patternProperties":{"^x_":{"type":"integer"}},"required":["text"]})",
       R"({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object","properties":{"text":{"type":"string"}},"required":["text"]})",
       R"({"type":"object","properties":{"date":{"type":"string","pattern":"^[0-9]{4}$"}}})",
       R"({"type":"object","properties":{"v":{"oneOf":[{"type":"string"},{"type":"integer"}]}}})",
       R"({"type":"object","properties":{"v":{"allOf":[{"type":"string"},{"minLength":1}]}}})",
       R"({"type":"object","properties":{"v":{"not":{"type":"null"}}}})",
       R"({"type":"object","properties":{"v":{"type":"string"}},"additionalProperties":true})",
       R"({"type":"object","properties":{"o":{"type":"object","properties":{"x":{"type":"integer"}}}}})"}) {
    for (const auto choice :
         {ChatRequest::ToolChoice::kAuto, ChatRequest::ToolChoice::kRequired}) {
      for (const bool strict : {false, true}) {
        ChatRequest request({{ChatRole::kSystem, "Be concise."},
                             {ChatRole::kUser, "Call record."}});
        request.reasoning.enabled = false;
        request.tool_choice = choice;
        const std::string definition =
            std::string(
                R"({"type":"function","function":{"name":"record","strict":)") +
            (strict ? "true" : "false") + R"(,"parameters":)" + schema + "}}";
        request.tools = {
            {.name = "bash",
             .parameters_json =
                 R"({"type":"object","properties":{"command":{"type":"string"}},"required":["command"]})"},
            {.name = "record",
             .parameters_json = schema,
             .definition_json = definition}};
        gufo::sampling::SamplingConfig sampled;
        std::optional<gufo::sampling::JsonConstraint::ToolFormat> format;
        std::optional<ChatRequest> result;
        try {
          result = gufo::server::ConstrainChatRequest(request, native_runner,
                                                      &sampled, &format);
        } catch (const std::invalid_argument&) {
          // An impossible strict schema is rejected before generation.
          Expect(strict, "only strict schemas may be rejected");
          continue;
        }
        Expect(result &&
                   format == gufo::sampling::JsonConstraint::ToolFormat::
                                 kTaggedParameters &&
                   sampled.constraint,
               "a native runner keeps native calls for every schema");
        Expect(result->messages.front().framing_suffix.empty() &&
                   result->messages.front().content == "Be concise.",
               "a native runner adds no tool instruction to the prompt");
      }
    }
  }
}

void TestReasoningBudgetIncludesAssistantPrefix() {
  class ReasoningRunner final : public FakeRunner {
  public:
    ReasoningRunner() : FakeRunner(std::make_shared<FakeStats>()) {}
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      if (text == "<think>")
        return {10};
      if (text == "</think>")
        return {11};
      return FakeRunner::Tokenize(text);
    }
  } runner;
  const std::vector<TextRunnerToken> prompt{5, 10, 1, 2, 3};
  const auto budget = runner.BuildReasoningBudget(4, prompt);
  Expect(budget &&
             budget->prompt == std::vector<gufo::sampling::TokenId>({1, 2, 3}),
         "budget includes all prior reasoning after the prompt opener");
  gufo::sampling::SamplingConfig sampling;
  sampling.reasoning_budget = budget;
  gufo::sampling::SamplerState sampler(sampling);
  sampler.Accept(4);
  Expect(sampler.ForcedToken() == gufo::sampling::TokenId{11},
         "the runner leaves only the unused reasoning budget");
}

void TestHostSelectionPreservesNestedRowsAndErrors() {
  class SelectionRunner final : public FakeRunner {
  public:
    SelectionRunner() : FakeRunner(std::make_shared<FakeStats>()) {
      BindHostSelection(0, 4);
    }
    using TextModelRunner::SelectHostRows;
  } runner;

  std::array<int, 4> visits{};
  runner.SelectHostRows(visits.size(), visits.size(), [&](std::size_t row) {
    runner.SelectHostRows(2, 2, [&](std::size_t) { ++visits[row]; });
  });
  Expect(visits == std::array{2, 2, 2, 2},
         "nested host selection keeps all rows");

  std::string failure;
  try {
    runner.SelectHostRows(4, 4, [](std::size_t row) {
      if (row % 2)
        throw std::runtime_error(std::to_string(row));
    });
  } catch (const std::runtime_error& error) {
    failure = error.what();
  }
  Expect(failure == "1", "host selection reports the first failed row");
  runner.SelectHostRows(visits.size(), visits.size(),
                        [&](std::size_t row) { ++visits[row]; });
  Expect(visits == std::array{3, 3, 3, 3},
         "host selection can retry after failure");
}

}  // namespace

int main() {
  TestHostSelectionPreservesNestedRowsAndErrors();
  TestReasoningBudgetIncludesAssistantPrefix();
  TestPromptCountingValidatesCapabilitiesBeforeInference();
  TestServerInstructionsAreFraming();
  TestInkling2ConstrainedRequests();
  TestPreparedConstraintVocabularyKeepsGrammarBehavior();
  TestDynamicAbliterationKeepsOnlyTheOffPrefix();
  TestCancellationRetainsOnlyCompletedWork();
  TestCancelledPrefillRetainsCompletedChunks();
  TestInterruptedPrefillRetainsOnlyItsEntryFrontier();
  TestPromptReuseCanBeDisabledPerRequest();
  TestBoundedPrefillDecodeAndPrefixReuse();
  TestAbandonedRequestRollsBackState();
  TestRequestBindsAndClearsCancellation();
  TestBatchedAdvancePreservesIndependentRequests();
  TestPartialBatchAdvance();
  TestResourceClaimsAreValidatedBeforeAllocation();
  TestMultipleRunnerAdmissionAndCacheIsolation();
  TestMeminfoAvailableExcludesFreeCma();
  TestSnapshotCeilingOverlapsCmaWithReserve();
  TestCgroupAvailableCountsReclaimableCache();
  std::cout << "All text model runner tests passed\n";
  return 0;
}
