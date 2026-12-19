#include "src/core/text/component_text_cache.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <semaphore>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/core/logging.hpp"
#include "src/core/text/runner_pool.hpp"
#include "src/core/text/snapshot_pool.hpp"
#include "tests/cache/fake_adapter.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo;
using namespace gufo::server;
using namespace gufo::cache::testing;
namespace {

struct State final : TextRunnerState {
  FakeAdapter& adapter;
  cache::Slot& slot;
  State(FakeAdapter& adapter, cache::Slot& slot)
      : adapter(adapter), slot(slot) {}
  [[nodiscard]] std::size_t CheckpointPosition() const override {
    return adapter.Positions(slot).front().valid_rows;
  }
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
};
class Runner : public TextModelRunner {
public:
  Runner() { SetBatchWidth(2); }
  mutable FakeAdapter* adapter{};
  bool defer_idle{};
  // Throws once from SetPromptContext, as an Acquire failure after restore
  // candidates are pinned.
  mutable bool fail_context{};
  // Runs once on the next transfer stream request (cleared before it runs).
  mutable std::function<void()> on_stream;
  // Runs on every transfer stream request from another thread (the disk
  // writer, idle preservation) before it is served.
  mutable std::function<void()> background_stream;
  // ComponentCacheResources::reassignment_snapshot_bytes.
  std::size_t snapshot_bytes{kReassignmentSnapshotBytes};
  std::size_t snapshot_arena_bytes{64 << 10};
  // ComponentCacheResources::warm_snapshot_arenas, off where a test counts
  // the snapshot arenas it allocates.
  bool warm_arenas{false};
  // ComponentCacheResources::held_capture_bytes.
  std::size_t held_bytes{kHeldCaptureBytes};
  std::chrono::milliseconds snapshot_idle{kReassignmentSnapshotIdle};
  std::function<bool(std::size_t)> snapshot_room;
  // FakeAdapter::SetStableAppends.
  // Device storage leaves earlier rows in place on append, so rows a disk
  // capture lends stay readable while the request decodes on.
  bool stable_appends{true};
  // Staging allocations fail (std::bad_alloc) while set.
  mutable std::atomic<bool> fail_staging{};
  // Staging bytes currently allocated (startup staging included).
  std::shared_ptr<std::atomic<std::size_t>> staging_live =
      std::make_shared<std::atomic<std::size_t>>();
  bool in_pass{};
  bool partial{};
  std::size_t alignment{1};
  /// Every prefill step's end and in-pass checkpoint, in order.
  mutable std::vector<std::size_t> pass_ends;
  mutable std::vector<std::size_t> in_pass_points;
  cache::Rows rows_per_chunk{4};
  bool retain_rows{};
  cache::Rows retained_row_limit{};
  cache::Rows retained_row_first{};
  cache::Rows retained_draft_first{};
  cache::Rows retained_draft_end{};
  std::size_t row_block_rows{};
  RowBlockPool RowBlocks() const override {
    return {.block_rows = row_block_rows};
  }
  cache::Rows retained_tokens_per_row{1};
  mutable std::size_t through_calls{};
  TextRunnerDescriptor Descriptor() const override {
    return {.model_id = "component-fake",
            .state_abi = "component-fake-v1",
            .max_context = 4096,
            .capabilities = {.incremental_prefill = true,
                             .snapshot = true,
                             .fork = true,
                             .final_token_advance_required = false,
                             .prefix_reuse = true,
                             .in_pass_checkpoint = in_pass,
                             .partial_prefill_retention = partial,
                             .prefill_alignment = alignment}};
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    return {.state_capacity_bytes = 1ULL << 30,
            .per_request_state_bytes = 256,
            .retained_snapshot_capacity_bytes = 1ULL << 22};
  }
  std::vector<TextRunnerToken> Tokenize(std::string_view) const override {
    return {1};
  }
  std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest&) const override {
    return std::vector<TextRunnerToken>{1};
  }
  std::string Decode(std::span<const TextRunnerToken>) const override {
    return "";
  }
  // Image prompts carry their cache identity in the context.
  void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext>) const override {
    if (std::exchange(fail_context, false))
      throw std::runtime_error("prompt context failed");
  }
  // The cache's ledger, for injected bookkeeping failures.
  mutable cache::ResourceLedger* ledger{};
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& cache_ledger) const override {
    ledger = &cache_ledger;
    auto resources = std::make_unique<ComponentCacheResources>();
    resources->adapter = std::make_unique<FakeAdapter>(rows_per_chunk);
    adapter = dynamic_cast<FakeAdapter*>(resources->adapter.get());
    adapter->SetRetainRows(retain_rows);
    adapter->SetStableAppends(stable_appends);
    adapter->SetRetainedRowUnits(retained_row_limit, retained_tokens_per_row,
                                 retained_row_first);
    adapter->SetRetainedDraftRange(retained_draft_first, retained_draft_end);
    resources->stream = [this, foreground = std::this_thread::get_id()]()
        -> std::unique_ptr<cache::Stream> {
      if (defer_idle && std::this_thread::get_id() != foreground)
        return {};
      if (on_stream)
        std::exchange(on_stream, {})();
      if (background_stream && std::this_thread::get_id() != foreground)
        background_stream();
      return std::make_unique<FakeStream>(true);
    };
    resources->transfer_batch_size = 4;
    resources->staging = [this, live = staging_live](std::size_t size) {
      if (fail_staging)
        throw std::bad_alloc();
      auto* bytes = new std::vector<std::uint8_t>(size);
      *live += size;
      auto data = std::shared_ptr<std::vector<std::uint8_t>>(
          bytes, [live, size](auto* p) {
            *live -= size;
            delete p;
          });
      return cache::StagingAllocation{data, *data};
    };
    resources->reassignment_snapshot_bytes = snapshot_bytes;
    resources->held_capture_bytes = held_bytes;
    resources->warm_snapshot_arenas = warm_arenas;
    resources->reassignment_snapshot_arena_bytes = snapshot_arena_bytes;
    resources->reassignment_snapshot_idle = snapshot_idle;
    resources->snapshot_room = snapshot_room;
    resources->copy_observed_rows = [](auto source, auto destination,
                                       cache::Stream& stream) {
      return dynamic_cast<FakeStream&>(stream).Submit([source, destination] {
        std::memcpy(destination.data(), source.data(), destination.size());
        return cache::TransferResult::kSucceeded;
      });
    };
    return resources;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<State>(dynamic_cast<FakeAdapter&>(adapter), slot);
  }
  TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      const PrefillCheckpoint* checkpoint = nullptr) const override {
    auto& s = dynamic_cast<State&>(state);
    const auto count = std::min(budget, prompt.size() - offset);
    auto input = prompt.subspan(offset, count);
    if (checkpoint) {
      ++through_calls;
      const auto head = input.first(checkpoint->position - offset);
      s.adapter.Append(s.slot, head, head);
      checkpoint->capture();
      in_pass_points.push_back(checkpoint->position);
      input = input.subspan(head.size());
    }
    s.adapter.Append(s.slot, input, input);
    pass_ends.push_back(offset + count);
    return {count, offset + count == prompt.size()};
  }
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto end = offset + std::min(budget, prompt.size() - offset);
    return boundary > offset && boundary < end && end - boundary <= 8
               ? std::optional<std::size_t>(1)
               : std::nullopt;
  }
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    return {.token = static_cast<TextRunnerToken>(
                s.adapter.RecurrentHash(s.slot) % 100000),
            .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    s.adapter.Append(s.slot, {&token, 1}, {&token, 1});
  }
};
// Waits until a prefix of `prompt` at least `tokens` long is cached: disk
// publications complete on the writer thread.
template<class Cache>
bool WaitCached(const Cache& cache, std::span<const TextRunnerToken> prompt,
                std::size_t tokens) {
  for (int i = 0; i < 1000; ++i) {
    if (cache.CachedPrefixTokens(prompt, nullptr) >= tokens)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}
// Waits until the disk writer has no pending or active job.
template<class Cache>
bool WaitWritten(const Cache& cache) {
  for (int i = 0; i < 1000; ++i) {
    if (!cache.HostWritesPending())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}
void Prefill(TextRunnerPool::Request& request) {
  while (!request.prefill_complete())
    (void)request.Prefill(8);
}
TextRunnerToken Generate(TextRunnerPool::Request& request) {
  const auto token = request.SelectNext().token;
  request.Advance();
  return token;
}
void InPassCapturePreservesBoundaryAndLiveTail() {
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto cold_runner = std::make_shared<Runner>();
  TextRunnerPool cold_pool(cold_runner, 1);
  auto cold =
      cold_pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
  Prefill(cold);
  const auto expected = Generate(cold);
  cold.Invalidate();
  for (const bool fail : {false, true}) {
    // The in-pass checkpoint goes to disk: its private state is copied to a
    // host arena inside the pass, before the pass continues to the end.
    const TemporaryDirectory temp("gufo-component-in-pass");
    auto runner = std::make_shared<Runner>();
    runner->in_pass = true;
    TextRunnerPool pool(
        runner, 2,
        TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                   .capacity_bytes = 1 << 22,
                                   .min_checkpoint_step_tokens = 1});
    auto seed =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 35);
    if (fail)
      runner->adapter->FailNextTransfer();
    const auto step = seed.Prefill(64);
    assert(step.consumed_tokens == 40 && step.decode_ready);
    assert(runner->through_calls == 1);
    assert(Generate(seed) == expected);
    if (fail) {
      seed.Invalidate();
      continue;
    }
    (void)seed.Commit();
    assert(WaitWritten(pool));
    auto branch = prompt;
    branch.back() = 999;
    auto restored =
        pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, 35);
    assert(restored.cached_prompt_tokens() == 35 && restored.cache_disk_hit());
    Prefill(restored);
    const auto resumed = Generate(restored);
    restored.Invalidate();
    auto independent =
        cold_pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(independent);
    assert(Generate(independent) == resumed);
    independent.Invalidate();
  }
}
void ColdAcquireResetsOnce() {
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, {});
  const std::vector<TextRunnerToken> prompt{1, 2, 3};
  auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(runner->adapter->Invalidations() == 1);
  auto& state = dynamic_cast<State&>(first->state());
  runner->adapter->Append(state.slot, prompt, prompt);
  (void)first->Commit(prompt, {}, prompt);
  auto second = cache.Acquire(prompt, {}, {}, false, 0, true);
  assert(!second->cache_hit());
  assert(runner->adapter->Invalidations() == 2);
}
void ColdAssignmentAvoidsDrainingCancelledSlot(bool deep = false) {
  auto runner = std::make_shared<Runner>();
  runner->defer_idle = true;
  ComponentTextCache cache(runner, 2, {});
  std::vector<TextRunnerToken> prompt(deep ? 4096 : 3);
  std::iota(prompt.begin(), prompt.end(), 1);
  auto completed = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(completed->state());
  auto* ready_slot = &state.slot;
  runner->adapter->Append(state.slot, prompt, prompt);
  const auto hash = runner->adapter->RecurrentHash(state.slot);
  if (deep) {
    assert(completed->TryReserveSnapshot(
        completed->CaptureBytes(), prompt.size(), false,
        SnapshotPurpose::kContinuation, prompt));
    (void)completed->PublishSnapshot(prompt, completed->Capture(), false);
    runner->adapter->GuardRows(state.slot, cache::testing::kTarget, 0,
                               prompt.size());
    runner->adapter->GuardRows(state.slot, cache::testing::kDraft, 0,
                               prompt.size());
  }
  (void)completed->Commit({}, {}, prompt);

  const std::vector<TextRunnerToken> long_prompt{11, 12, 13};
  auto cancelled = cache.Acquire(long_prompt, {}, {}, true, 0, true);
  auto* draining = &dynamic_cast<State&>(cancelled->state()).slot;
  assert(draining != ready_slot);
  runner->adapter->SetExecutionComplete(*draining, false);
  cancelled->Invalidate();

  const std::vector<TextRunnerToken> unrelated{21, 22, 23};
  auto peer = cache.Acquire(unrelated, {}, {}, true, 0, true);
  assert(&dynamic_cast<State&>(peer->state()).slot == ready_slot &&
         "an unrelated peer waited for a draining cancelled slot");
  // Readiness is a preference, not an admission condition. If the ready slot
  // is occupied, the remaining slot is still available for ordered reuse.
  auto fallback = cache.Acquire(unrelated, {}, {}, false, 0, true);
  assert(&dynamic_cast<State&>(fallback->state()).slot == draining);
  runner->adapter->SetExecutionComplete(*draining, true);
  peer->Invalidate();
  fallback->Invalidate();
  if (deep) {
    auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(restored->cached_tokens() == prompt.size());
    auto& restored_state = dynamic_cast<State&>(restored->state());
    assert(runner->adapter->RecurrentHash(restored_state.slot) == hash);
  }
}
void CancelledPrefillKeepsCompletedSteps() {
  // A prefill cancelled between steps keeps the frontier it reached as a live
  // prefix (#486, #491), including on the component path Flash-Next uses.
  for (const bool partial : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->partial = partial;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    prompt.push_back(99);
    auto resend = pool.Acquire(prompt, {}, {}, {}, true, 0);
    assert(resend.cached_prompt_tokens() == (partial ? 16 : 0));
    resend.Invalidate();
  }
}

void CancelBetweenImagesKeepsOnlyConsumedIdentity() {
  // A completed step saw the first image, not the second. The placeholders
  // are identical even when one image's pixels change.
  for (int change : {0, 1, 2}) {
    auto runner = std::make_shared<Runner>();
    runner->partial = true;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto context = std::make_shared<TextPromptContext>();
    context->cache_prefixes = {{4, {}}, {24, {1}}};
    context->cache_identity = {1, 2};
    auto request = pool.Acquire(prompt, {}, {}, context, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();

    auto retry = std::make_shared<TextPromptContext>(*context);
    if (change == 1) {
      retry->cache_prefixes.back().identity = {3};
      retry->cache_identity = {3, 2};
    } else if (change == 2) {
      retry->cache_identity = {1, 4};
    }
    auto resend = pool.Acquire(prompt, {}, {}, retry, true, 0);
    const std::size_t expected = change == 1 ? 0 : 16;
    assert(resend.cached_prompt_tokens() == expected);
    // The next attempt can itself be cancelled before it completes any
    // further work, e.g. while preparing the second image.
    (void)resend.Cancel();
    auto again = pool.Acquire(prompt, {}, {}, retry, true, 0);
    assert(again.cached_prompt_tokens() == expected);
    again.Invalidate();
  }
}

void LongChatTailFallback() {
  // A second question edits the same long user turn, before its stable
  // boundary. The first request has no system or learned prefix there.
  const TemporaryDirectory temp("gufo-component-chat-tail");
  TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                  .capacity_bytes = 1 << 24,
                                  .min_checkpoint_step_tokens = 1024};
  const auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  runner->rows_per_chunk = 64;
  std::vector<TextRunnerToken> prompt(3248);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto stable = prompt.size() - 8;
  {
    TextRunnerPool pool(runner, 1, disk);
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, stable);
    assert(first.Prefill(4096).consumed_tokens == 3072);
    while (!first.prefill_complete())
      (void)first.Prefill(4096);
    (void)Generate(first);
    (void)first.Commit();
    assert(WaitWritten(pool));
  }
  {
    auto other = std::make_shared<Runner>();
    other->alignment = 4;
    other->rows_per_chunk = 64;
    TextRunnerPool pool(other, 1, disk);
    auto edited = prompt;
    ++edited[stable - 22];
    auto next =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, {}, true, stable);
    assert(next.cached_prompt_tokens() == 3072 && next.cache_disk_hit());
    while (!next.prefill_complete())
      (void)next.Prefill(4096);
    const auto resumed = Generate(next);
    next.Invalidate();
    auto cold =
        pool.Acquire(edited, sampling::SamplingConfig{}, {}, {}, false, stable);
    while (!cold.prefill_complete())
      (void)cold.Prefill(4096);
    assert(Generate(cold) == resumed);
  }
}
void SkipUnhelpfulTailFallback() {
  // No extra split without persistence, without reuse, near the stable
  // boundary or when a known system prefix already serves this region.
  auto first = [](bool reuse, bool persist, std::size_t stable,
                  std::size_t system, std::size_t step, std::size_t count) {
    const TemporaryDirectory temp("gufo-component-skip-tail");
    TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                    .capacity_bytes = 1 << 24,
                                    .shared_prefix_max_boundaries = count,
                                    .min_checkpoint_step_tokens = step};
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    std::vector<TextRunnerToken> prompt(stable + 8, 5);
    auto request = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                reuse, stable, true, system, persist);
    return request.Prefill(4096).consumed_tokens;
  };
  assert(first(true, false, 3240, 0, 1024, 4) == 3248);
  assert(first(false, true, 3240, 0, 1024, 4) == 3240);
  assert(first(true, true, 3136, 0, 1024, 4) == 3136);
  assert(first(true, true, 3240, 3100, 1024, 4) == 3100);
  assert(first(true, true, 3240, 0, 0, 4) == 3240);
  assert(first(true, true, 3240, 0, 1024, 0) == 3240);
}

// A short system prompt shared by many short requests is learned at its
// divergence point on the component path, from 192 common tokens on
// (upstream #1270).
void ShortSharedSystemPromptIsLearned() {
  const auto conversation = [](std::size_t shared, TextRunnerToken salt) {
    std::vector<TextRunnerToken> prompt(shared + 300);
    std::iota(prompt.begin(), prompt.begin() + shared, 10);
    std::iota(prompt.begin() + shared, prompt.end(), salt);
    return prompt;
  };
  for (const std::size_t shared : {300, 150}) {
    // No RAM tier: the frontier and the learned branch point reach disk.
    const TemporaryDirectory temp("gufo-component-short-branch-test");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24};
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(conversation(shared, 40000));
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
    assert(WaitWritten(pool));
    auto second = pool.Acquire(conversation(shared, 50000));
    assert(second.cached_prompt_tokens() == 0);
    const auto step = second.Prefill(4096);
    if (shared == 300)
      assert(step.consumed_tokens == shared && !step.decode_ready &&
             "a 300-token shared prefix stops at its divergence point");
    else
      assert(step.decode_ready &&
             "a shared prefix under 192 tokens is not worth a checkpoint");
    Prefill(second);
    (void)Generate(second);
    (void)second.Commit();
    assert(WaitWritten(pool));
    auto third = pool.Acquire(conversation(shared, 60000));
    assert(third.cached_prompt_tokens() == (shared == 300 ? shared : 0));
    third.Invalidate();
  }
}

// Learned boundaries and restores stay within one cache identity, such as a
// LoRA selection's (gufo-session-adapt-v1): an adapted conversation neither
// learns a divergence point from plain records nor restores them, and the
// reverse. Within one identity a reusing cold request still stops prefill at
// a boundary learned from that identity's history, while a request that
// reuses nothing (cache_prompt=false) does not: the two run different passes.
// On Qwen3.8-27B with KVarN the rows of a short pass attend to the quantized
// prefix instead of FP16 in-pass rows, so their greedy text may differ (the
// pass-3 "plain after adapted" probe).
void LearnedBoundariesStayWithinTheirIdentity() {
  constexpr std::size_t kShared = 300;
  const auto conversation = [](TextRunnerToken salt) {
    std::vector<TextRunnerToken> prompt(kShared + 300);
    std::iota(prompt.begin(), prompt.begin() + kShared, 10);
    std::iota(prompt.begin() + kShared, prompt.end(), salt);
    return prompt;
  };
  auto adapted = std::make_shared<TextPromptContext>();
  adapted->cache_identity = {7, 7};
  auto other = std::make_shared<TextPromptContext>();
  other->cache_identity = {8};
  // No RAM tier: frontiers and learned branch points reach disk.
  const TemporaryDirectory temp("gufo-component-identity-branch-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 1, disk);
  struct Run {
    std::size_t cached;
    std::vector<std::size_t> steps;
  };
  const auto run = [&](TextRunnerToken salt,
                       std::shared_ptr<const TextPromptContext> context,
                       bool reuse = true) {
    auto request = pool.Acquire(conversation(salt), sampling::SamplingConfig{},
                                {}, std::move(context), reuse);
    Run result{request.cached_prompt_tokens(), {}};
    while (!request.prefill_complete())
      result.steps.push_back(request.Prefill(4096).consumed_tokens);
    (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(pool));
    return result;
  };
  using Steps = std::vector<std::size_t>;
  const auto plain_first = run(40000, nullptr);
  assert(plain_first.cached == 0 && plain_first.steps == Steps{600});
  // The plain record shares 300 tokens, but not the identity.
  const auto adapted_first = run(50000, adapted);
  assert(adapted_first.cached == 0 && adapted_first.steps == Steps{600} &&
         "an adapted request learns nothing from plain records");
  // The same tokens plain: the adapted prompt end is not restored, and the
  // plain history's divergence point splits the prefill.
  const auto plain_learns = run(50000, nullptr);
  assert(plain_learns.cached == 0 && plain_learns.steps == Steps({300, 300}) &&
         "a plain request learns only from plain records");
  const auto plain_uncached = run(50000, nullptr, false);
  assert(plain_uncached.cached == 0 && plain_uncached.steps == Steps{600} &&
         "a request that reuses nothing splits as on an empty cache");
  const auto adapted_learns = run(60000, adapted);
  assert(adapted_learns.cached == 0 &&
         adapted_learns.steps == Steps({300, 300}) &&
         "an adapted request learns from its own identity's records");
  const auto adapted_restores = run(70000, adapted);
  assert(adapted_restores.cached == kShared &&
         adapted_restores.steps == Steps{300} &&
         "the learned adapted boundary restores");
  const auto other_first = run(70000, other);
  assert(other_first.cached == 0 && other_first.steps == Steps{600} &&
         "a third identity restores and learns nothing of the others");
}

// The model sampled "sk" "ý" and "Lie" "v"; the next prompt replays that
// answer as text and tokenizes it as "ský" and "L" "iev" (upstream #1154).
// Only the live frontier holds the work (no RAM tier).
void RetokenizedAnswerContinuesTheLiveFrontier() {
  // 50 stands for <|im_end|>; the template trims whitespace before it.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"},  {21, "\xC3\xBD"},   {22, "sk\xC3\xBD"}, {30, "L"},
      {31, "iev"}, {32, "Lie"},        {33, "v"},          {34, "iex"},
      {40, "."},   {41, ".\n\n"},      {42, "\n\n"},       {43, "\xE3\x80\x80"},
      {44, " "},   {50, "<|im_end|>"}, {60, "<|im"},       {61, "_end|>"}};
  class TextRunner final : public Runner {
  public:
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    bool IsControlToken(TextRunnerToken token) const override {
      return token == 50;
    }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
  };
  auto runner = std::make_shared<TextRunner>();
  using Tokens = std::vector<TextRunnerToken>;
  // Commits `frontier`, whose reply the model generated from `reply` on.
  const auto commit = [&](ComponentTextCache& cache, const Tokens& frontier,
                          std::size_t reply) {
    const Tokens prompt(frontier.begin(), frontier.begin() + reply);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, frontier, frontier);
    (void)lease->Commit({}, {}, frontier);
  };
  // The prompt the cache gives `prompt` after `frontier`, or nothing.
  const auto align = [&](const Tokens& frontier, Tokens prompt,
                         std::size_t reply = 1,
                         bool trimmed = true) -> std::optional<Tokens> {
    ComponentTextCache cache(runner, 1, {});
    commit(cache, frontier, reply);
    const auto original = prompt;
    std::size_t stable = 0;
    if (!cache.AlignToLiveFrontier(prompt, stable, 0, 4096, trimmed)) {
      assert(prompt == original && stable == 0);
      return std::nullopt;
    }
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == frontier.size());
    lease->Invalidate();
    return prompt;
  };

  // finish=length on whitespace: the prompt trims it before <|im_end|>.
  assert((align({1, 40, 42}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert(
      (align({1, 40, 44, 43}, {1, 40, 50, 6}) == Tokens{1, 40, 44, 43, 50, 6}));
  // finish=stop after whitespace, and whitespace merged into punctuation.
  assert((align({1, 40, 42, 50}, {1, 40, 50, 6}) == Tokens{1, 40, 42, 50, 6}));
  assert((align({1, 41}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  assert((align({1, 41, 50}, {1, 40, 50, 6}) == Tokens{1, 41, 50, 6}));
  // Leading whitespace of a reply.
  assert((align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}) ==
          Tokens{1, 42, 32, 33, 50, 6}));
  // Cut off inside "ský": the rest of that token follows the frontier.
  assert((align({1, 2, 20}, {1, 2, 22, 50, 6}) == Tokens{1, 2, 20, 21, 50, 6}));
  // Whitespace is not dropped before text that differs, nor kept where the
  // prompt continues the frontier differently.
  assert(!align({1, 42, 5}, {1, 6}));
  assert(!align({1, 40, 42, 5}, {1, 40, 50, 6}));
  // Text is never dropped, only whitespace.
  assert(!align({1, 40, 33}, {1, 40, 50, 6}));
  // A reply cut off in its text has no edge before its last token: the
  // client's ".v" stays, not the frontier's ".\n\nv".
  assert(!align({1, 40, 42, 33}, {1, 40, 33, 50, 6}));
  // Control tokens match only by ID: a real <|im_end|> never matches the
  // same spelling in ordinary content tokens, either way round.
  assert(!align({1, 40, 50}, {1, 40, 60, 61, 6}));
  assert(!align({1, 40, 60, 61}, {1, 40, 50, 6}));
  assert(!align({1, 40, 60, 61, 50}, {1, 40, 50, 6}));
  // A fragment that does not tokenize back to itself ("ie" of "Lie").
  assert(!align({1, 30}, {1, 32, 50}));
  // Whitespace a client removed inside a reply, or from a prompt the model
  // did not answer, is an edit, as is any whitespace without a template.
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}));
  assert(!align({1, 40, 42, 32, 33, 50}, {1, 40, 32, 33, 50, 6}, 4));
  assert(!align({1, 40, 42}, {1, 40, 50, 6}, 1, false));
  assert(!align({1, 42, 32, 33, 50}, {1, 32, 33, 50, 6}, 1, false));
  assert((align({1, 2, 20, 21, 50}, {1, 2, 22, 50, 6}, 1, false) ==
          Tokens{1, 2, 20, 21, 50, 6}));
  {
    // A later turn: the frontier keeps the whitespace an earlier one
    // restored, so the edges of that reply move with it.
    ComponentTextCache cache(runner, 1, {});
    commit(cache, {1, 40, 42, 50}, 1);
    Tokens prompt{1, 40, 50, 6};
    std::size_t stable = 0;
    assert(cache.AlignToLiveFrontier(prompt, stable, 0, 4096, true));
    assert((prompt == Tokens{1, 40, 42, 50, 6}));
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cache_hit() && lease->cached_tokens() == 4);
    auto& state = dynamic_cast<State&>(lease->state());
    const Tokens tail{6, 7};
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, Tokens{1, 40, 42, 50, 6, 7});
    Tokens next{1, 40, 50, 6, 7, 8};
    assert(cache.AlignToLiveFrontier(next, stable, 0, 4096, true));
    assert((next == Tokens{1, 40, 42, 50, 6, 7, 8}));
  }

  {
    // Kept leading tokens (a shared system prefix) past the first
    // difference are never rewritten.
    ComponentTextCache kept(runner, 1, {});
    commit(kept, {1, 2, 3, 20, 21, 4, 32, 33, 5}, 3);
    Tokens prompt{1, 2, 3, 22, 4, 30, 31, 5, 6};
    std::size_t stable = 0;
    assert(!kept.AlignToLiveFrontier(prompt, stable, 4, 4096, true));
    assert(kept.AlignToLiveFrontier(prompt, stable, 3, 4096, true));
    assert((prompt == Tokens{1, 2, 3, 20, 21, 4, 32, 33, 5, 6}));
  }
  ComponentTextCache cache(runner, 1, {});
  const Tokens sampled{1, 2, 3, 20, 21, 4, 32, 33, 5};
  commit(cache, sampled, 3);
  const auto unchanged = [&](Tokens prompt, std::size_t stable = 0,
                             std::size_t limit = 4096) {
    const auto original = prompt;
    const auto original_stable = stable;
    const bool aligned =
        cache.AlignToLiveFrontier(prompt, stable, 0, limit, true);
    return !aligned && prompt == original && stable == original_stable;
  };
  // Already the frontier's own tokens.
  assert(unchanged({1, 2, 3, 20, 21, 4, 32, 33, 5, 6}));
  // Different text inside the answer.
  assert(unchanged({1, 2, 3, 22, 4, 30, 34, 5, 6}));
  // The prompt edits the frontier's last token.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 9, 6}));
  // The prompt ends inside a frontier token's text.
  assert(unchanged({1, 2, 3, 22, 4, 30}));
  // The prompt is a token prefix of the frontier: the tokens it ran.
  assert(unchanged({1, 2, 3, 20, 21}));
  // The prompt ends before the frontier's text does, and its stable
  // boundary lies inside the tokens a prefix would replace.
  assert(unchanged({1, 2, 3, 22, 4, 32}, 3));
  // The stable boundary lies inside the replaced tokens.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 4));
  // The aligned prompt would reach the context limit.
  assert(unchanged({1, 2, 3, 22, 4, 30, 31, 5, 6, 7}, 0, 11));

  {
    // The whole prompt is the text of a frontier prefix (a repeat of the
    // request that left the frontier): it takes that prefix's tokens, and
    // its stable boundary moves with them.
    Tokens repeat{1, 2, 3, 22, 4, 32};
    std::size_t repeat_stable = 5;
    assert(cache.AlignToLiveFrontier(repeat, repeat_stable, 0, 4096, true));
    assert((repeat == Tokens{1, 2, 3, 20, 21, 4, 32}));
    assert(repeat_stable == 6);
    // A stable boundary at the last shared boundary moves too.
    Tokens synced{1, 2, 3, 22, 4, 32};
    std::size_t synced_stable = 4;
    assert(cache.AlignToLiveFrontier(synced, synced_stable, 0, 4096, true));
    assert(synced_stable == 5);
    // Not when the prefix would reach the context limit.
    assert(unchanged({1, 2, 3, 22, 4, 32}, 0, 7));
  }
  {
    // A prompt that another idle frontier ran token for token keeps its
    // tokens: no frontier prefix replaces them.
    ComponentTextCache two(runner, 2, {});
    commit(two, {1, 2, 3, 20, 21, 4, 32, 33, 5}, 3);
    commit(two, {1, 2, 3, 22, 4, 32, 7}, 6);
    // The sampled frontier is still live in the other slot.
    Tokens next{1, 2, 3, 22, 4, 30, 31, 5, 6};
    std::size_t next_stable = 0;
    assert(two.AlignToLiveFrontier(next, next_stable, 0, 4096, true));
    assert((next == Tokens{1, 2, 3, 20, 21, 4, 32, 33, 5, 6}));
    Tokens executed{1, 2, 3, 22, 4, 32};
    std::size_t executed_stable = 0;
    assert(!two.AlignToLiveFrontier(executed, executed_stable, 0, 4096, true));
    assert((executed == Tokens{1, 2, 3, 22, 4, 32}));
  }
  Tokens prompt{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t stable = 8;
  assert(cache.AlignToLiveFrontier(prompt, stable, 0, 4096, true));
  assert((prompt == Tokens{1, 2, 3, 20, 21, 4, 32, 33, 5, 6, 7}));
  assert(stable == 9);
  auto lease = cache.Acquire(prompt, {}, {}, true, stable, true);
  assert(lease->cache_hit() && lease->cached_tokens() == sampled.size());
  // A busy frontier is not offered.
  Tokens busy{1, 2, 3, 22, 4, 30, 31, 5, 6, 7};
  std::size_t busy_stable = 0;
  assert(!cache.AlignToLiveFrontier(busy, busy_stable, 0, 4096, true));
  lease->Invalidate();
}
void PartialFrontierDoesNotServeAnEqualPrompt() {
  // A prefill cancelled between steps keeps a frontier with no next token. A
  // prompt ending exactly there must recompute its tail instead of decoding
  // from a placeholder, whether the frontier is live or restored.
  class FrontierRunner final : public Runner {
  public:
    mutable std::vector<std::size_t> ready;
    TextPrefillStep Prefill(
        TextRunnerState& state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t budget,
        const PrefillCheckpoint* checkpoint = nullptr) const override {
      const auto step =
          Runner::Prefill(state, prompt, offset, budget, checkpoint);
      if (step.decode_ready)
        ready.push_back(state.CheckpointPosition());
      return step;
    }
    bool HasDecodeFrontier(const TextRunnerState& state) const override {
      return std::ranges::find(ready, state.CheckpointPosition()) !=
             ready.end();
    }
  };
  for (const bool replace_slot : {false, true}) {
    auto runner = std::make_shared<FrontierRunner>();
    runner->partial = true;
    TextRunnerPool pool(runner, 1);
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, [] { return false; }, {}, true, 0);
    assert(request.Prefill(16).consumed_tokens == 16);
    (void)request.Cancel();
    if (replace_slot) {
      auto unrelated = prompt;
      unrelated.front() = 999;
      auto other = pool.Acquire(unrelated, {}, {}, {}, true, 0);
      Prefill(other);
      (void)other.Commit();
    }
    const std::vector<TextRunnerToken> equal(prompt.begin(),
                                             prompt.begin() + 16);
    auto resend = pool.Acquire(equal, {}, {}, {}, true, 0);
    assert(resend.cached_prompt_tokens() < equal.size());
    Prefill(resend);
    (void)Generate(resend);
    resend.Invalidate();
  }
}
void PartialReuseRequestsRunTheirLastPromptToken() {
  // A runner that must run every request's last prompt token (Flash-Next's
  // detecting dynamic abliteration requests): neither a live frontier nor a
  // checkpoint of the whole prompt is reused, and the estimate agrees.
  class LastTokenRunner final : public Runner {
  public:
    LastTokenRunner() { requires_final_prompt_row_ = true; }
  };
  auto runner = std::make_shared<LastTokenRunner>();
  TextRunnerPool pool(runner, 1);
  assert(pool.CachedPrefixTokens({}, nullptr) == 0);
  std::vector<TextRunnerToken> prompt(40);
  std::iota(prompt.begin(), prompt.end(), 10);
  {
    auto first = pool.Acquire(prompt, {}, {}, {}, true, 0);
    Prefill(first);
    (void)first.Commit();
  }
  assert(pool.CachedPrefixTokens(prompt, nullptr) < prompt.size());
  {
    auto live = pool.Acquire(prompt, {}, {}, {}, true, 0);
    assert(live.cached_prompt_tokens() < prompt.size());
    Prefill(live);
    (void)live.Commit();
  }
  // Replace the slot so only the whole-prompt checkpoint and shorter ones
  // remain.
  auto unrelated = prompt;
  unrelated.front() = 999;
  {
    auto other = pool.Acquire(unrelated, {}, {}, {}, true, 0);
    Prefill(other);
    (void)other.Commit();
  }
  auto replay = pool.Acquire(prompt, {}, {}, {}, true, 0);
  assert(replay.cached_prompt_tokens() < prompt.size());
  Prefill(replay);
  replay.Invalidate();
}

void ColdAssignmentKeepsLiveFrontiers() {
  // No checkpoints are borrowed, so every slot has completed preservation.
  // Requests that cannot continue a frontier take the empty slot, then the
  // least recently used one, so the generated reply stays live (#562).
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, {});
  const auto turn = [&](const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto live = lease->cache_hit() && !lease->restored_snapshot_bytes();
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return live ? cached : 0;
  };
  std::vector<TextRunnerToken> conversation(12, 7);
  (void)turn(conversation);
  for (const TextRunnerToken other : {100, 101}) {
    (void)turn(std::vector<TextRunnerToken>(12, other));
    const auto frontier = conversation.size();
    conversation.push_back(8);
    assert(turn(conversation) == frontier);
  }
}
void RestartAndCorruption() {
  const TemporaryDirectory temp("gufo-component-serving-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  TextRunnerToken token;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(prompt);
    Prefill(first);
    token = Generate(first);
    (void)first.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retry = pool.Acquire(prompt);
    assert(retry.cache_disk_hit());
    assert(retry.cached_prompt_tokens() == prompt.size());
    assert(Generate(retry) == token);
    (void)retry.Commit();
  }
  for (const auto& kind : {"chunks", "private"}) {
    for (const auto& file :
         std::filesystem::directory_iterator(directory / "v2" / kind)) {
      std::fstream bytes(file.path(),
                         std::ios::in | std::ios::out | std::ios::binary);
      char byte;
      bytes.read(&byte, 1);
      byte ^= 0x5a;
      bytes.seekp(0);
      bytes.write(&byte, 1);
    }
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto corrupted = pool.Acquire(prompt);
    assert(!corrupted.cache_hit());
    Prefill(corrupted);
    assert(Generate(corrupted) == token);
    corrupted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void DiskBudgetEvictsAnUnpinnedConversation() {
  const TemporaryDirectory temp("gufo-component-budget-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1024};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
std::uintmax_t ManagedBytes(const std::filesystem::path& directory) {
  std::uintmax_t bytes{};
  for (const auto& file :
       std::filesystem::recursive_directory_iterator(directory / "v2"))
    if (file.is_regular_file())
      bytes += file.file_size();
  return bytes;
}
// The RAM checkpoint tier is gone: a prompt captured at its end goes to disk
// (private state and tail through a host arena, completed rows lent by the
// slot) and restores byte for byte after a restart. The ledger holds no
// payload category at any point.
void DiskOnlyRoundTripIsByteIdentical() {
  const TemporaryDirectory temp("gufo-component-disk-only-round-trip");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  std::vector<TextRunnerToken> prompt(1000);
  std::iota(prompt.begin(), prompt.end(), 10);
  // Cold references: the prompt's next token, and the token after it.
  TextRunnerToken expected{}, second{};
  auto next = prompt;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto cold = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold);
    expected = Generate(cold);
    cold.Invalidate();
    next.push_back(expected);
    auto cold_next =
        pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold_next);
    second = Generate(cold_next);
    cold_next.Invalidate();
  }
  const auto payload = [](const cache::ResourceSnapshot& ledger) {
    std::size_t bytes = 0;
    for (const auto category : {cache::ResourceCategory::kBackingFree,
                                cache::ResourceCategory::kBackingAssigned,
                                cache::ResourceCategory::kBackingMaterialized,
                                cache::ResourceCategory::kPrivateState,
                                cache::ResourceCategory::kPrivateTail})
      bytes += ledger.peak_bytes[static_cast<std::size_t>(category)];
    return bytes;
  };
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    assert(Generate(request) == expected);
    const auto committed = request.Commit();
    assert(committed.disk_queued_bytes > 0);
    assert(committed.snapshot_bytes == 0);
    assert(committed.component_cache &&
           payload(committed.component_cache->ledger) == 0);
    assert(WaitWritten(pool));
    // Shutdown also writes the live frontier (prompt and generated token).
  }
  {
    // After a restart the prompt's own checkpoint and the frontier written at
    // shutdown restore from disk, and continue as a cold run does.
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto longer = prompt;
    longer.push_back(12345);
    auto branch = pool.Acquire(longer);
    assert(branch.cache_disk_hit() &&
           branch.cached_prompt_tokens() == prompt.size());
    branch.Invalidate();
    auto restored = pool.Acquire(next);
    assert(restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() >= prompt.size());
    Prefill(restored);
    assert(Generate(restored) == second);
    const auto metrics = restored.Commit();
    assert(metrics.component_cache &&
           metrics.component_cache->reuse == "disk" &&
           payload(metrics.component_cache->ledger) == 0);
  }
}
// A long run of conversations, each published at its prompt end, with a
// disk budget far smaller than their total: the writer evicts the oldest,
// every publication succeeds, the ledger stays within its limit (metadata
// does not accumulate with the disk catalog's churn) and every admission
// succeeds.
void LongPublicationRunKeepsTheLedgerBounded() {
  const TemporaryDirectory temp("gufo-component-long-publication-run");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 256 << 10,
                                        .min_checkpoint_step_tokens = 1};
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  std::size_t settled_metadata = 0, last_metadata = 0;
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, disk);
    const auto metadata = [&] {
      return runner->ledger->Snapshot()
          .bytes[static_cast<std::size_t>(cache::ResourceCategory::kMetadata)];
    };
    constexpr int kConversations = 300;
    for (int i = 0; i < kConversations; ++i) {
      std::vector<TextRunnerToken> prompt(400);
      std::iota(prompt.begin(), prompt.end(), 100000 * (i + 1));
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      assert(lease);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      (void)lease->Commit(prompt, lease->Capture(), prompt);
      assert(lease->Metrics().disk_queued_bytes > 0);
      lease.reset();
      assert(WaitWritten(cache));
      const auto snapshot = runner->ledger->Snapshot();
      const auto limits = runner->ledger->Limits();
      assert(snapshot.ram_bytes <= limits.ram_bytes);
      assert(snapshot.total_bytes <= limits.total_bytes);
      if (i == 49)
        settled_metadata = metadata();
      last_metadata = metadata();
    }
    // The catalog holds about as many entries after 300 conversations as
    // after 50: eviction returns their metadata.
    assert(last_metadata <= settled_metadata + (64 << 10));
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  std::size_t published = 0;
  for (auto at = log.find("event=published"); at != std::string::npos;
       at = log.find("event=published", at + 1))
    ++published;
  assert(published == 300);
  // 300 publications cannot fit 256 KiB: each eviction is logged with the
  // victim and the store's size afterwards.
  assert(log.find("event=disk_evicted reason=lru checkpoint_id=") !=
         std::string::npos);
  assert(log.find(" managed_bytes=") != std::string::npos);
  assert(ManagedBytes(temp.path()) <= (256 << 10));
  assert(log.find("persistence_incomplete") == std::string::npos);
  assert(log.find("persistence_refused") == std::string::npos);
  assert(log.find("publication_untracked") == std::string::npos);
}
// A bookkeeping failure anywhere while a finished request is cached (the
// publication, the live frontier's index entry, the slot commit) leaves it
// uncached: Commit returns, and the next request runs normally.
void CommitFailureLeavesTheRequestUncached() {
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  TextRunnerToken expected{}, second{};
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto cold = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold);
    expected = Generate(cold);
    auto next = prompt;
    next.push_back(expected);
    cold.Invalidate();
    auto cold_next =
        pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold_next);
    second = Generate(cold_next);
    cold_next.Invalidate();
  }
  for (const auto step :
       {cache::LedgerStep::kReserve, cache::LedgerStep::kConvert})
    for (std::size_t n = 0; n < 24; ++n) {
      const TemporaryDirectory temp("gufo-component-commit-failure");
      auto runner = std::make_shared<Runner>();
      TextRunnerPool pool(
          runner, 1,
          TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                     .capacity_bytes = 1 << 22,
                                     .min_checkpoint_step_tokens = 1});
      auto request = pool.Acquire(prompt);
      Prefill(request);
      assert(Generate(request) == expected);
      runner->ledger->FailAfter(step, n);
      (void)request.Commit();
      runner->ledger->ClearFaults();
      assert(WaitWritten(pool));
      auto next = prompt;
      next.push_back(expected);
      auto follow = pool.Acquire(next);
      Prefill(follow);
      assert(Generate(follow) == second);
      follow.Invalidate();
    }
}
void UnpersistedRequestStaysOffDisk() {
  const TemporaryDirectory temp("gufo-component-unpersisted-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto acquire = [&](TextRunnerPool& pool, bool persist) {
    return pool.Acquire(prompt, {}, {}, {}, true, 0, true, 0, persist);
  };
  TextRunnerToken token;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = acquire(pool, false);
    Prefill(first);
    token = Generate(first);
    assert(first.Commit().disk_queued_bytes == 0);
    // Without RAM checkpoints only the live frontier (prompt and generated
    // token) remains; the bare prompt is not reused.
    auto again = acquire(pool, false);
    assert(!again.cache_disk_hit());
    again.Invalidate();
  }
  assert(ManagedBytes(directory) == 0);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto cold = acquire(pool, true);
    assert(!cold.cache_hit());
    Prefill(cold);
    assert(Generate(cold) == token);
    assert(cold.Commit().disk_queued_bytes > 0);
  }
  assert(ManagedBytes(directory) > 0);
  {
    // Reading what other requests stored is allowed.
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto reader = acquire(pool, false);
    assert(reader.cache_disk_hit());
    assert(reader.cached_prompt_tokens() == prompt.size());
    reader.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
// The live frontier of a cache_persist=false request is not written back:
// neither by the idle write-back nor by the capture before its slot is reset.
void UnpersistedLiveFrontierStaysOffDisk() {
  const TemporaryDirectory temp("gufo-component-unpersisted-live-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, disk);
    const auto turn = [&](const std::vector<TextRunnerToken>& tokens,
                          bool persist) {
      auto lease = cache.Acquire(tokens, {}, {}, true, 0, true, persist);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(tokens).subspan(lease->cached_tokens());
      runner->adapter->Append(state.slot, tail, tail);
      (void)lease->Commit({}, {}, tokens);
    };
    turn(conversation, false);
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
    // The only slot goes to another prompt: the frontier stays in RAM only.
    turn(std::vector<TextRunnerToken>(12, 5), true);
  }
  assert(ManagedBytes(temp.path()) == 0);
}
void UnpersistedPromptEndIsHeldInMemory() {
  // A request that keeps its prompt off the disk writes nothing there, but
  // still holds its complete prompt in memory (the held prompt end): the
  // next turn, whose replayed reply differs from the generated one,
  // restores it instead of prefilling the whole prompt again (the recurrent
  // frontier past the reply cannot rewind).
  const TemporaryDirectory temp("gufo-component-unpersisted-capture-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    const auto acquire = [&](const std::vector<TextRunnerToken>& tokens) {
      return pool.Acquire(tokens, {}, {}, {}, true, 0, true, 0, false);
    };
    auto first = acquire(prompt);
    Prefill(first);
    const auto token = Generate(first);
    for (int i = 0; i < 4; ++i)
      (void)Generate(first);
    assert(first.Commit().disk_queued_bytes == 0);
    auto rewritten = prompt;
    rewritten.push_back(token + 1000);
    rewritten.push_back(7);
    auto next = acquire(rewritten);
    assert(next.cached_prompt_tokens() == prompt.size());
    assert(!next.cache_disk_hit());
    Prefill(next);
    (void)Generate(next);
    assert(next.Commit().disk_queued_bytes == 0);
  }
  assert(ManagedBytes(directory) == 0);
  std::filesystem::remove_all(directory);
}
void LoweredDiskBudgetEvictsOldestAtStartup() {
  const TemporaryDirectory temp("gufo-component-lowered-budget-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // Restarting below the retained bytes keeps the budget's meaning: the
  // oldest conversation leaves at startup instead of failing to start.
  disk.capacity_bytes = ManagedBytes(directory) - 1;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    auto retained = pool.Acquire(second);
    assert(retained.cache_disk_hit());
    retained.Invalidate();
    auto evicted = pool.Acquire(first);
    assert(!evicted.cache_hit());
    evicted.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void OrphansLeaveBeforeCheckpoints() {
  const TemporaryDirectory temp("gufo-component-orphan-test");
  const std::filesystem::path directory = temp.path();
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20};
  const std::vector<TextRunnerToken> first{10, 11, 12, 13, 14, 15, 16, 17, 18};
  auto second = first;
  second.front() = 999;
  for (const auto& prompt : {first, second}) {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  // A crash left an unreferenced chunk that pushes the directory over a budget
  // the referenced checkpoints still fit; reclaiming it must suffice.
  disk.capacity_bytes = ManagedBytes(directory);
  const auto orphan = directory / "v2/chunks" / (std::string(32, 'f') + ".bin");
  std::ofstream(orphan, std::ios::binary) << std::string(4096, 'x');
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    assert(!std::filesystem::exists(orphan));
    assert(ManagedBytes(directory) <= disk.capacity_bytes);
    for (const auto& prompt : {first, second}) {
      auto restored = pool.Acquire(prompt);
      assert(restored.cache_disk_hit());
      restored.Invalidate();
    }
  }
  std::filesystem::remove_all(directory);
}
void StagingIsInternal() {
  const TemporaryDirectory temp("gufo-component-staging-test");
  const std::filesystem::path directory = temp.path();
  // Without the legacy option (rejected here), disk writes and restores
  // stream through the internal staging buffer.
  TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                  .capacity_bytes = 1 << 20};
  const std::vector<TextRunnerToken> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto request = pool.Acquire(prompt);
    Prefill(request);
    (void)Generate(request);
    assert(request.Commit().disk_queued_bytes > 0);
  }
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto restored = pool.Acquire(prompt);
    assert(restored.cache_disk_hit());
    restored.Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void DiskDirectoryHasOneOwner() {
  class CommitRunner final : public Runner {
  public:
    mutable std::size_t streams{};
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      // Every execution slot takes a preservation stream when it allocates.
      resources->stream = [this, stream = std::move(resources->stream)] {
        ++streams;
        return stream();
      };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-owner-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20};
  {
    TextRunnerPool owner(std::make_shared<CommitRunner>(), 1, disk);
    auto second_runner = std::make_shared<CommitRunner>();
    std::string error;
    try {
      TextRunnerPool second(second_runner, 1, disk);
    } catch (const std::exception& e) {
      error = e.what();
    }
    assert(error.find("ownership") != std::string::npos &&
           error.find(directory.string()) != std::string::npos);
    // The losing server fails before allocating slots.
    assert(!second_runner->streams);
  }
  // Ownership ends with the owning server.
  {
    auto runner = std::make_shared<CommitRunner>();
    TextRunnerPool reopened(runner, 1, disk);
    assert(runner->streams);
  }
  std::filesystem::remove_all(directory);
}
void PublishedCheckpointKeepsDiskStep() {
  // A boundary within the disk step of a published checkpoint it continues
  // is refused, except the complete prompt: that one is written as an
  // off-step prompt end, once, anchors no spacing, and the next prompt end
  // of the conversation supersedes it, also after a restart. Siblings are
  // kept up to two per session.
  const TemporaryDirectory temp("gufo-component-step-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 16};
  std::vector<TextRunnerToken> tokens(80);
  std::iota(tokens.begin(), tokens.end(), 10);
  const auto prefix = [&](std::size_t n) {
    return std::vector<TextRunnerToken>(tokens.begin(), tokens.begin() + n);
  };
  const auto manifests = [&] {
    std::size_t count = 0;
    for (const auto& file :
         std::filesystem::directory_iterator(directory / "v2" / "manifests"))
      count += file.is_regular_file();
    return count;
  };
  // Waits until each prompt reuses exactly its expected tokens from disk
  // (publication and retirement both finished), then checks the files.
  using Reuse = std::pair<std::vector<TextRunnerToken>, std::size_t>;
  const auto settle = [&](const ComponentTextCache& cache,
                          std::vector<Reuse> reuses, std::size_t expected) {
    const auto ready = [&] {
      return std::ranges::all_of(reuses, [&](const Reuse& reuse) {
        return cache.CachedPrefixTokens(reuse.first, nullptr) == reuse.second;
      });
    };
    for (int i = 0; i < 1000 && !ready(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(ready());
    assert(manifests() == expected);
  };
  auto runner = std::make_shared<Runner>();
  // Runs `prompt`, capturing at each of `boundaries` in turn; returns the
  // reused tokens and the bytes each capture queued.
  const auto turn = [&](ComponentTextCache& cache,
                        const std::vector<TextRunnerToken>& prompt,
                        std::vector<std::size_t> boundaries) {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    auto& state = dynamic_cast<State&>(lease->state());
    std::size_t at = cached;
    std::vector<std::size_t> queued;
    for (const auto boundary : boundaries) {
      const auto piece = std::span(prompt).subspan(at, boundary - at);
      runner->adapter->Append(state.slot, piece, piece);
      at = boundary;
      const auto before = lease->Metrics().disk_queued_bytes;
      const auto refused = lease->CaptureRefused(boundary);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), boundary, false,
                                       SnapshotPurpose::kContinuation,
                                       std::span(prompt).first(boundary)));
      (void)lease->PublishSnapshot(prefix(boundary), lease->Capture(), false);
      queued.push_back(lease->Metrics().disk_queued_bytes - before);
      assert(refused == (queued.back() == 0));
    }
    lease->Invalidate();
    return std::pair{cached, queued};
  };
  {
    ComponentTextCache cache(runner, 1, disk);
    // An ordinary first checkpoint: the spacing anchor.
    auto [cached, queued] = turn(cache, prefix(40), {40});
    assert(cached == 0 && queued[0] > 0);
    settle(cache, {{prefix(40), 40}}, 1);
    // Within the step: the boundary before the prompt end is refused, the
    // complete prompt is written.
    std::tie(cached, queued) = turn(cache, prefix(48), {44, 48});
    assert(cached == 40 && queued[0] == 0 && queued[1] > 0);
    settle(cache, {{prefix(48), 48}}, 2);
    // An unchanged retry restores it and does not write it again.
    std::tie(cached, queued) = turn(cache, prefix(48), {48});
    assert(cached == 48 && queued[0] == 0);
    // The next prompt end of the conversation continues it and retires it.
    std::tie(cached, queued) = turn(cache, prefix(52), {52});
    assert(cached == 48 && queued[0] > 0);
    settle(cache, {{prefix(52), 52}, {prefix(48), 40}}, 2);
    std::tie(cached, queued) = turn(cache, prefix(48), {});
    assert(cached == 40);
    // The prompt end anchors no spacing: 58 is a step past 40 (not 52).
    std::tie(cached, queued) = turn(cache, prefix(60), {58});
    assert(cached == 52 && queued[0] > 0);
    settle(cache, {{prefix(58), 58}}, 3);
  }
  {
    // After a restart the recovered prompt end keeps its purpose: a later
    // one supersedes it.
    ComponentTextCache cache(runner, 1, disk);
    auto [cached, queued] = turn(cache, prefix(70), {70});
    assert(cached == 58 && queued[0] > 0);
    settle(cache, {{prefix(70), 70}, {prefix(52), 40}}, 3);
    std::tie(cached, queued) = turn(cache, prefix(52), {});
    assert(cached == 40);
    // Siblings (an edited last token) are kept, at most two per session:
    // the third retires the oldest prompt end (70).
    for (const TextRunnerToken edit : {900, 901}) {
      auto sibling = prefix(66);
      sibling.back() = edit;
      std::tie(cached, queued) = turn(cache, sibling, {66});
      assert(cached == 58 && queued[0] > 0);
      if (edit == 900)
        settle(cache, {{sibling, 66}}, 4);
      else
        settle(cache, {{sibling, 66}, {prefix(70), 58}}, 4);
    }
    std::tie(cached, queued) = turn(cache, prefix(70), {});
    assert(cached == 58);
  }
  std::filesystem::remove_all(directory);
}
void LearnedBoundaryLeavesTheNextStep() {
  // A shared (learned) boundary written to disk, such as a system prompt
  // boundary, does not consume the spacing allowance: the conversation's own
  // checkpoint within the step after it is still written (upstream
  // disk-spacing: the first turn reaches disk).
  const TemporaryDirectory temp("gufo-component-learned-step-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 16};
  std::vector<TextRunnerToken> prompt(48);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> shared(prompt.begin(),
                                            prompt.begin() + 40);
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, disk);
  {
    auto lease = cache.Acquire(shared, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, shared, shared);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), shared.size(),
                                     false, SnapshotPurpose::kBranchPoint, {}));
    (void)lease->PublishSnapshot(shared, lease->Capture(), false);
    assert(lease->Metrics().disk_queued_bytes > 0);
    lease->Invalidate();
    for (int i = 0; i < 500 && lease->Metrics().persistence->completed == 0;
         ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(lease->Metrics().persistence->completed == 1);
  }
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == shared.size());
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(prompt).subspan(shared.size());
  runner->adapter->Append(state.slot, tail, tail);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  (void)lease->PublishSnapshot(prompt, lease->Capture(), false);
  assert(lease->Metrics().disk_queued_bytes > 0);
  lease->Invalidate();
  std::filesystem::remove_all(directory);
}
void NearTailDiskBranchSurvivesRestart() {
  const TemporaryDirectory temp("gufo-component-branch-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20};
  std::vector<TextRunnerToken> seed(1100);
  std::iota(seed.begin(), seed.end(), 10);
  auto branch = seed;
  branch.resize(800);
  branch.back() = 9999;
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    auto first = pool.Acquire(seed);
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
    auto fork = pool.Acquire(branch);
    Prefill(fork);
    (void)Generate(fork);
    (void)fork.Commit();
  }
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    branch.back() = 8888;
    auto restored = pool.Acquire(branch);
    assert(restored.cache_disk_hit());
    assert(restored.cached_prompt_tokens() == 799);
    Prefill(restored);
    const auto token = Generate(restored);
    restored.Invalidate();
    auto cold = pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, false);
    Prefill(cold);
    assert(Generate(cold) == token);
  }
  std::filesystem::remove_all(directory);
}
void ShortReplayRestoresTheQueuedWrite() {
  // A short replay whose boundary is still queued for the disk restores the
  // write's captured bytes at once (its host copies, and the rows the source
  // slot lent it, read through a pin as the writer reads them), whether the
  // source committed, was cancelled, is still cancelling or its execution
  // failed, and whether the write later fails. It never waits for the
  // publication. The writer is held inside its first read throughout.
  enum Mode {
    kRetry,
    kCancelledSource,
    kCancellingSource,
    kInterruptedDecodeSource,
    kFailedWrite,
    kBypass,
    kWarm
  };
  for (const auto mode :
       {kRetry, kCancelledSource, kCancellingSource, kInterruptedDecodeSource,
        kFailedWrite, kBypass, kWarm}) {
    struct Gate {
      std::atomic<bool> entered{false};
      std::binary_semaphore reading{0}, release{0};
      bool fail{};
      std::mutex mutex;
      std::thread::id writer;
    };
    struct HeldRunner final : Runner {
      std::shared_ptr<Gate> gate = std::make_shared<Gate>();
      bool interrupt_decode{};
      mutable bool fail_decode{};
      HeldRunner() { verification_width_ = 1; }
      void Verify(std::span<const TextRunnerDecode> decodes,
                  std::span<sampling::SamplerState>,
                  std::span<TextDecodeStep> steps) const override {
        const auto& lane = decodes.front();
        if (!std::exchange(fail_decode, false)) {
          steps.front() =
              DecodeAutoregressive(lane.state, lane.max_tokens, lane.sampler);
          return;
        }
        auto& s = dynamic_cast<State&>(lane.state.get());
        // Like Flash-Next cancellation mid-verification: execution is
        // unusable, but no mutation has overwritten the captured prefix.
        s.adapter.FailExecution(s.slot);
        throw std::runtime_error("interrupted decode");
      }
      std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
          cache::ResourceLedger& ledger) const override {
        auto resources = Runner::CreateComponentCacheResources(ledger);
        if (interrupt_decode) {
          // The first observed-row read identifies the disk writer. Its
          // next stream acquisition stops before another reader pin is
          // taken; capture workers must remain free to finish prefill.
          resources->copy_observed_rows =
              [gate = gate, copy = resources->copy_observed_rows](
                  auto source, auto destination, cache::Stream& stream) {
                {
                  const std::lock_guard lock(gate->mutex);
                  if (gate->writer == std::thread::id{})
                    gate->writer = std::this_thread::get_id();
                }
                return copy(source, destination, stream);
              };
          resources->stream = [gate = gate, stream = resources->stream]() {
            bool writer;
            {
              const std::lock_guard lock(gate->mutex);
              writer = gate->writer == std::this_thread::get_id();
            }
            if (writer && !gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return stream();
          };
          return resources;
        }
        resources->copy_observed_rows =
            [gate = gate, copy = resources->copy_observed_rows](
                auto source, auto destination, cache::Stream& stream) {
              if (!gate->entered.exchange(true)) {
                gate->reading.release();
                gate->release.acquire();
              }
              // Every write fails: the stable boundary and the off-step
              // prompt end queued behind it.
              if (gate->fail)
                throw std::runtime_error("injected publication failure");
              return copy(source, destination, stream);
            };
        return resources;
      }
    };
    const TemporaryDirectory temp("gufo-component-short-replay");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 22};
    auto runner = std::make_shared<HeldRunner>();
    runner->gate->fail = mode == kFailedWrite;
    runner->interrupt_decode = mode == kInterruptedDecodeSource;
    auto pool = std::make_shared<TextRunnerPool>(runner, 4, disk);
    std::vector<TextRunnerToken> prompt(192);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto live = prompt;
    std::atomic<bool> cancel_source{false};
    auto first = pool->Acquire(
        prompt, {}, [&] { return cancel_source.load(); }, {}, true, 184);
    Prefill(first);
    live.push_back(Generate(first));
    if (mode == kCancelledSource)
      (void)first.Cancel();
    else if (mode != kCancellingSource && mode != kInterruptedDecodeSource)
      (void)first.Commit();
    assert(runner->gate->reading.try_acquire_for(std::chrono::seconds(5)));
    if (mode == kInterruptedDecodeSource) {
      runner->fail_decode = true;
      bool interrupted = false;
      try {
        (void)first.DecodeStep(1);
      } catch (const std::runtime_error&) {
        interrupted = true;
      }
      assert(interrupted);
    }
    if (mode == kCancelledSource || mode == kCancellingSource ||
        mode == kInterruptedDecodeSource) {
      // A client replay can rewrite the cancelled assistant opening; the
      // earlier stable boundary must remain usable.
      prompt.resize(186);
      prompt[185] = 900000;
    }
    // The unchanged prompt is served by its off-step prompt end (queued
    // behind the stable boundary); a rewritten opening by the stable
    // boundary. Neither is waited for.
    const std::size_t expected = prompt.size() == 192 ? 192 : 184;
    assert(!pool->PendingPublication(prompt, nullptr));
    if (mode == kRetry) {
      // Another continuation of the producer's live branch continues it.
      live.push_back(900001);
      auto active = pool->Acquire(live, {}, {}, {}, true, 193);
      assert(active.cached_prompt_tokens() == 193);
      (void)active.Cancel();
    }
    if (mode == kWarm) {
      auto warm = pool->Acquire({prompt.begin(), prompt.begin() + 100}, {}, {},
                                {}, false, 0, true, 0, false);
      Prefill(warm);
      (void)warm.Commit();
      assert(!pool->PendingPublication(prompt, nullptr));
    }
    // Warm side work demonstrates independent admission without feeding a
    // tiny cold timing sample into the parked retry's cost estimate.
    auto side_prefix = pool->Acquire(std::vector<TextRunnerToken>(12, 5), {},
                                     {}, {}, false, 0, true, 0, false);
    Prefill(side_prefix);
    (void)side_prefix.Commit();
    {
      TextGenerationScheduler scheduler(pool);
      TextRequestMetadata metadata;
      metadata.cache_prompt = mode != kBypass;
      // Model a socket disconnect followed immediately by a retry: the
      // source's cancellation flag is set, but its lease is still busy and
      // Cancel() has not committed or invalidated it yet.
      if (mode == kCancellingSource || mode == kInterruptedDecodeSource)
        cancel_source = true;
      auto replay = scheduler.Submit(prompt, 2, 0.0F, {}, false, metadata);
      auto done = std::async(std::launch::async, [&] { return replay.Wait(); });
      // A later independent request completes while this replay is parked.
      TextRequestMetadata side_metadata;
      side_metadata.cache_persist = false;
      auto side = scheduler.Submit(std::vector<TextRunnerToken>(13, 5), 2, 0.0F,
                                   {}, false, side_metadata);
      (void)side.Wait();
      // The writer is still held: the replay is served from the queued
      // write, not from disk.
      assert(done.wait_for(std::chrono::seconds(5)) ==
             std::future_status::ready);
      const auto result = done.get();
      // A shallower idle live frontier (kWarm's 100 tokens) does not win
      // over the deeper queued write.
      if (mode == kBypass) {
        assert(result.cached_prompt_tokens == 0);
      } else {
        assert(result.cached_prompt_tokens == expected);
        assert(result.prefill_tokens == prompt.size() - expected);
        assert(!result.cache_disk_hit);
      }
      if (mode == kCancellingSource || mode == kInterruptedDecodeSource)
        scheduler.RunBetweenSteps([&] { (void)first.Cancel(); });
      runner->gate->release.release();
    }
  }
}

void CheckChunkFiles(const cache::DiskManifest& parent,
                     const cache::DiskManifest& child,
                     const cache::DiskManifest& shared) {
  assert(parent.components.size() == child.components.size());
  assert(shared.components.size() == parent.components.size());
  for (std::size_t i = 0; i < parent.components.size(); ++i) {
    const auto& before = parent.components[i];
    const auto& after = child.components[i];
    assert(before.chunks.size() <= after.chunks.size());
    const auto& prefix = shared.components[i].chunks;
    assert(prefix.size() <= before.chunks.size());
    for (std::size_t j = 0; j < before.chunks.size(); ++j) {
      if (j < prefix.size())
        assert(before.chunks[j].file == prefix[j].file);
      assert((before.chunks[j].file == after.chunks[j].file) ==
             (j < prefix.size()));
    }
    if (before.private_state)
      assert(before.private_state->file != after.private_state->file);
    if (before.tail) {
      assert(after.chunks.size() > before.chunks.size());
      assert(before.tail->file != after.chunks[before.chunks.size()].file);
    }
  }
}
void UnbackedDeepRowsSurviveDiskRestart() {
  struct Gate {
    std::atomic<bool> entered{false};
    std::binary_semaphore reading{0}, release{0};
  };
  struct HeldRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-deep-test");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 20,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(5001);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::uint64_t hash;
  {
    auto runner = std::make_shared<HeldRunner>();
    ComponentTextCache cache(runner, 1, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    // Over 40,000 logical row bytes exceed the 32,768-byte row pool.
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    assert(runner->gate->reading.try_acquire_for(std::chrono::seconds(5)));
    // The queued write's own captured bytes (lent rows and host copies)
    // serve the prompt: nothing is waited for (QueuedPoint). Tracked by id,
    // the write gains nothing.
    assert(!cache.PendingPublication(prompt, {}));
    const auto checkpoint = lease->Metrics().captured_checkpoint_ids.back();
    const auto pending = cache.PendingPublication(prompt, {}, checkpoint);
    assert(pending && pending->checkpoint_id == checkpoint &&
           pending->pending_tokens == prompt.size() && pending->Gain() == 0);
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id + 1));
    assert(!cache.PendingPublication(std::span(prompt).first(4096), {}));
    auto different = prompt;
    ++different.front();
    assert(!cache.PendingPublication(different, {}));
    TextPromptContext image;
    image.cache_identity = {99};
    assert(!cache.PendingPublication(prompt, &image));
    // A request that needs its last prompt row cannot use this write
    // even after it publishes. It can still use it for a longer prompt.
    TextPromptContext last_row;
    last_row.requires_final_prompt_row = true;
    assert(!cache.PendingPublication(prompt, &last_row, checkpoint));
    assert(!cache.PendingPublication(prompt, &last_row));
    auto longer = prompt;
    longer.push_back(7);
    assert(cache.PendingPublication(longer, &last_row, checkpoint));
    (void)lease->Commit(prompt, {}, prompt);
    // A newly usable live frontier makes the pending write unhelpful. The
    // tracked job remains identifiable so its existing deadline can shrink;
    // a fresh admission must not begin waiting for it.
    const auto tracked =
        cache.PendingPublication(prompt, {}, pending->checkpoint_id);
    assert(tracked && tracked->Gain() == 0);
    assert(!cache.PendingPublication(prompt, {}));
    runner->gate->release.release();
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (cache.PendingPublication(prompt, {}, pending->checkpoint_id) &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(!cache.PendingPublication(prompt, {}, pending->checkpoint_id));
  }
  {
    const auto seed_size = prompt.size();
    std::vector<TextRunnerToken> appended(63);
    std::iota(appended.begin(), appended.end(), 8000);
    prompt.insert(prompt.end(), appended.begin(), appended.end());
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() && lease->cached_tokens() == seed_size);
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
    runner->adapter->Append(state.slot, appended, appended);
    hash = runner->adapter->RecurrentHash(state.slot);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    assert(lease->PublishSnapshot(prompt, std::move(snapshot), false) == 0);
    assert(lease->Metrics().disk_queued_bytes > 40000);
    (void)lease->Commit(prompt, {}, prompt);
  }
  {
    cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
    cache::DiskStore store(ledger, directory, disk.capacity_bytes);
    assert(store.Entries().size() == 2);
    const cache::DiskManifest* parent = nullptr;
    const cache::DiskManifest* child = nullptr;
    for (const auto& entry : store.Entries()) {
      if (entry.Manifest().tokens.size() == 5001)
        parent = &entry.Manifest();
      else if (entry.Manifest().tokens.size() == prompt.size())
        child = &entry.Manifest();
    }
    assert(parent && child);
    CheckChunkFiles(*parent, *child, *parent);
  }
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, disk);
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->restored_from_disk() &&
           lease->cached_tokens() == prompt.size());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(runner->adapter->RecurrentHash(state.slot) == hash);
  }
  std::filesystem::remove_all(directory);
}
// Commits `tokens` as the live frontier of a fresh lease; returns the reuse.
std::pair<std::size_t, bool> LiveTurn(
    ComponentTextCache& cache, Runner& runner,
    const std::vector<TextRunnerToken>& tokens,
    std::shared_ptr<const TextPromptContext> context = {}, bool reuse = true) {
  auto lease = cache.Acquire(tokens, {}, std::move(context), reuse, 0, true);
  const auto cached = lease->cached_tokens();
  const bool disk_hit = lease->restored_from_disk();
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(tokens).subspan(cached);
  runner.adapter->Append(state.slot, tail, tail);
  (void)lease->Commit({}, {}, tokens);
  return {cached, disk_hit};
}
// Polls admission of `prompt` until the slot it needs is free (a queued
// disk write holding it has finished).
bool WaitForAdmission(ComponentTextCache& cache,
                      const std::vector<TextRunnerToken>& prompt,
                      std::shared_ptr<const TextPromptContext> context = {}) {
  for (int i = 0; i < 1000; ++i) {
    if (cache.PrepareAdmission(prompt, context.get(), true, 0))
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}
// Blocks the first transfer stream another thread (the disk writer) asks
// for, until released.
struct WriterGate {
  std::atomic<bool> first{false};
  std::binary_semaphore entered{0}, release{0};
  std::function<void()> Hook() {
    return [this] {
      if (!first.exchange(true)) {
        entered.release();
        release.acquire();
      }
    };
  }
};
// Polls until the runner's live staging bytes are `bytes`.
bool WaitForStaging(const Runner& runner, std::size_t bytes) {
  for (int i = 0; i < 1000; ++i) {
    if (runner.staging_live->load() == bytes)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}
void HeldReassignmentWritesOnTheWriter() {
  // A frontier RAM cannot hold (8192 rows per append component, 2048 backing
  // blocks) sits in the only idle slot when another prompt is admitted, and
  // cannot be snapshot to host memory: the allocation fails, snapshots are
  // disabled, a transfer stream fails mid-batch, or the host has no room. The
  // admission check hands the slot to the disk writer instead of writing on
  // the scheduler thread, and keeps the request that needs the slot waiting;
  // the other slot keeps running. Once written, the slot is admitted and the
  // frontier restores after a restart. Snapshot memory is returned.
  for (const std::string_view reason :
       {"allocation_failed", "disabled", "copy_failed", "host_memory"}) {
    const bool lend = reason == "allocation_failed" || reason == "copy_failed";
    const auto previous_level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    std::ostringstream output;
    auto* previous_sink = std::clog.rdbuf(output.rdbuf());
    const TemporaryDirectory temp("gufo-component-held-reassignment");
    const std::filesystem::path directory = temp.path();
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 22};
    std::vector<TextRunnerToken> conversation(8192);
    std::iota(conversation.begin(), conversation.end(), 10);
    const std::vector<TextRunnerToken> side(12, 5), other(12, 6);
    {
      auto runner = std::make_shared<Runner>();
      if (reason == "disabled")
        runner->snapshot_bytes = 0;
      if (reason == "host_memory")
        runner->snapshot_room = [](std::size_t) { return false; };
      runner->snapshot_idle = std::chrono::milliseconds(20);
      ComponentTextCache cache(runner, 2, disk);
      const auto staged = runner->staging_live->load();
      runner->fail_staging = reason == "allocation_failed";
      if (!lend)
        runner->adapter->LimitBorrowedRows(1);
      (void)LiveTurn(cache, *runner, conversation);
      // The other slot stays busy with a running request.
      auto running = cache.Acquire(side, {}, {}, true, 0, true);
      WriterGate gate;
      runner->background_stream = gate.Hook();
      // The sixth stream of the snapshot copy (in its second batch of four)
      // cannot be leased.
      std::size_t streams = 0;
      std::function<void()> lose_stream = [&] {
        if (++streams == 6)
          throw std::runtime_error("stream lost");
        runner->on_stream = lose_stream;
      };
      if (reason == "copy_failed")
        runner->on_stream = lose_stream;
      assert(!cache.PrepareAdmission(other, nullptr, true, 0));
      assert(reason != "copy_failed" || streams == 6);
      assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
      // The scheduler thread returned while the write is in flight; the
      // request needing that slot still waits, the running one progresses.
      assert(!cache.PrepareAdmission(other, nullptr, true, 0));
      auto& state = dynamic_cast<State&>(running->state());
      runner->adapter->Append(state.slot, side, side);
      (void)running->Commit({}, {}, side);
      gate.release.release();
      assert(WaitForAdmission(cache, other));
      (void)LiveTurn(cache, *runner, other);
      runner->background_stream = {};
      // Arenas the failed copy used return to the pool and are freed idle.
      assert(WaitForStaging(*runner, staged));
      runner->fail_staging = false;
    }
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    const auto log = output.str();
    assert(
        log.find("event=slot_snapshot_fallback reason=" + std::string(reason) +
                 " slot=1 tokens=8192") != std::string::npos);
    assert(log.find("held_write=true") != std::string::npos);
    assert(log.find("event=slot_snapshot ") == std::string::npos);
    assert((reason == "copy_failed") ==
           (log.find("event=slot_snapshot_copy_failed") != std::string::npos));
    assert((reason == "copy_failed") ==
           (log.find("event=slot_snapshot_released") != std::string::npos));
    auto runner = std::make_shared<Runner>();
    {
      ComponentTextCache cache(runner, 1, disk);
      auto next = conversation;
      next.push_back(7);
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == conversation.size() &&
             lease->restored_from_disk());
      lease->Invalidate();
    }
    std::filesystem::remove_all(directory);
  }
}
void ReassignmentHoldsEachDistinctFrontierOnce() {
  // Four independent executions, three distinct frontiers. With no room
  // for a snapshot and the writer stalled, a cold request must still get
  // the duplicate's slot. A changed last token or adapter needs its own
  // write, even though all four executions have the same length.
  const TemporaryDirectory temp("gufo-component-duplicate-frontier");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<Runner>();
  runner->snapshot_bytes = 0;
  std::vector<TextRunnerToken> tokens(256);
  std::iota(tokens.begin(), tokens.end(), 10);
  auto edited = tokens;
  ++edited.back();
  auto adapter = std::make_shared<TextPromptContext>();
  adapter->cache_identity = {7};
  {
    WriterGate gate;
    runner->background_stream = gate.Hook();
    ComponentTextCache cache(runner, 4, disk);
    assert(LiveTurn(cache, *runner, tokens, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, edited, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, tokens, adapter, false).first == 0);
    assert(LiveTurn(cache, *runner, tokens, {}, false).first == 0);
    const auto ready = [&] {
      return cache.PrepareAdmission(tokens, nullptr, false, 0);
    };
    assert(!ready());
    assert(gate.entered.try_acquire_for(std::chrono::seconds(5)));
    assert(!ready());
    assert(!ready());
    assert(ready());
    assert(LiveTurn(cache, *runner, tokens, {}, false).first == 0);
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
    gate.release.release();
    assert(WaitWritten(cache));
    // Once published, the write still covers that uncached repeat at
    // shutdown, even though the executions have different branches.
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
    auto peek = cache.Acquire(tokens, {}, {}, true, 0, true);
    assert(peek->Metrics().persistence->completed == 3);
    peek->Invalidate();
  }
  runner->background_stream = {};
  ComponentTextCache reopened(runner, 1, disk);
  assert(reopened.CachedPrefixTokens(tokens, nullptr) == tokens.size());
  assert(reopened.CachedPrefixTokens(edited, nullptr) == edited.size());
  assert(reopened.CachedPrefixTokens(tokens, adapter.get()) == tokens.size());
  assert(reopened.CachedPrefixTokens(edited, adapter.get()) == 0);
}
void FailedHeldWriteIsNotRetriedForever() {
  // A reassignment write the disk can never take (the frontier exceeds the
  // whole disk budget) fails once, from a held slot or from a host snapshot
  // (whose memory it then frees); admission then proceeds without handing
  // the same frontier to the writer again.
  for (const bool snapshot : {false, true}) {
    const TemporaryDirectory temp("gufo-component-held-failure");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1024};
    std::vector<TextRunnerToken> conversation(8192);
    std::iota(conversation.begin(), conversation.end(), 10);
    const std::vector<TextRunnerToken> side(12, 5), other(12, 6);
    auto runner = std::make_shared<Runner>();
    if (!snapshot)
      runner->snapshot_bytes = 0;
    runner->snapshot_idle = std::chrono::milliseconds(20);
    ComponentTextCache cache(runner, 2, disk);
    const auto staged = runner->staging_live->load();
    (void)LiveTurn(cache, *runner, conversation);
    auto running = cache.Acquire(side, {}, {}, true, 0, true);
    assert(WaitForAdmission(cache, other));
    assert(WaitForStaging(*runner, staged));
    running->Invalidate();
    (void)LiveTurn(cache, *runner, other);
  }
}
void ReassignmentSnapshotReleasesTheSlotBeforeTheWrite() {
  // Two deep frontiers RAM cannot hold sit in idle slots while a third slot
  // runs a request. Room for one reassignment snapshot fits only the
  // smaller: the deeper one, reassigned first, keeps its slot for the writer
  // (cap reached), and that write stalls on the writer. The smaller is
  // reassigned next: admission copies it to host memory (four page-aligned
  // pieces per 16 KiB arena, four arenas), releases its slot at once, and its
  // write queues behind the stalled one. The new request runs in that slot
  // meanwhile, with no second capture of the frontier. Both frontiers
  // restore byte for byte after a restart, and the snapshot memory is freed
  // once written and idle.
  const TemporaryDirectory temp("gufo-component-reassignment-snapshot");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> deep(8192), shallow(6000);
  std::iota(deep.begin(), deep.end(), 10);
  std::iota(shallow.begin(), shallow.end(), 100000);
  const std::vector<TextRunnerToken> side(12, 5), first(12, 6), second(12, 8);
  std::uint64_t deep_hash{}, shallow_hash{};
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    auto runner = std::make_shared<Runner>();
    // 4 KiB chunks. 6000 rows take 13 pieces (5 chunks and a tail per append
    // component, and the recurrent state), 48032 bytes in four arenas; 8192
    // rows take 17 pieces in five.
    runner->rows_per_chunk = 1024;
    runner->snapshot_arena_bytes = 16 << 10;
    runner->snapshot_bytes = 72 << 10;
    runner->snapshot_idle = std::chrono::milliseconds(20);
    ComponentTextCache cache(runner, 3, disk);
    const auto staged = runner->staging_live->load();
    const auto hash = [&](const std::vector<TextRunnerToken>& tokens) {
      auto next = tokens;
      next.push_back(7);
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == tokens.size());
      const auto value = runner->adapter->RecurrentHash(
          dynamic_cast<State&>(lease->state()).slot);
      (void)lease->Commit({}, {}, tokens);
      return value;
    };
    (void)LiveTurn(cache, *runner, deep);
    (void)LiveTurn(cache, *runner, shallow);
    deep_hash = hash(deep);
    shallow_hash = hash(shallow);
    auto running = cache.Acquire(side, {}, {}, true, 0, true);
    WriterGate gate;
    runner->background_stream = gate.Hook();
    assert(!cache.PrepareAdmission(first, nullptr, true, 0));
    assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
    // The writer is stalled on the held write; the snapshot does not wait.
    assert(cache.PrepareAdmission(second, nullptr, true, 0));
    assert(runner->staging_live->load() == staged + (64 << 10));
    const auto captures = output.str();
    {
      auto lease = cache.Acquire(second, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == 0);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, second, second);
      (void)lease->Commit({}, {}, second);
    }
    // Acquire captured nothing more: the queued snapshot covers the frontier.
    assert(output.str().find("live_frontier_capture", captures.size()) ==
           std::string::npos);
    gate.release.release();
    assert(WaitForAdmission(cache, first));
    assert(WaitForStaging(*runner, staged));
    running->Invalidate();
    runner->background_stream = {};
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=slot_snapshot_fallback reason=cap slot=") !=
         std::string::npos);
  assert(log.find("event=slot_snapshot slot=") != std::string::npos);
  assert(log.find(" tokens=6000 bytes=48032 ms=") != std::string::npos);
  assert(log.find(" arenas=4 reused_bytes=0 allocated_bytes=65536") !=
         std::string::npos);
  assert(log.find("event=slot_snapshot_released") != std::string::npos);
  assert(log.find("charged_bytes=0") != std::string::npos);
  auto runner = std::make_shared<Runner>();
  runner->rows_per_chunk = 1024;
  {
    ComponentTextCache cache(runner, 1, disk);
    for (const auto* tokens : {&deep, &shallow}) {
      auto next = *tokens;
      next.push_back(7);
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == tokens->size() &&
             lease->restored_from_disk());
      const auto& slot = dynamic_cast<State&>(lease->state()).slot;
      assert(std::ranges::equal(runner->adapter->TargetRows(slot), *tokens));
      assert(runner->adapter->RecurrentHash(slot) ==
             (tokens == &deep ? deep_hash : shallow_hash));
      lease->Invalidate();
    }
  }
  std::filesystem::remove_all(directory);
}
void SnapshotHostsRowsQueuedJobsObserve() {
  // A conversation's two prompt checkpoints go to the disk writer reading
  // their rows from the slot (observed rows): the first is
  // writing, stopped after reading two of its pieces, and the second is
  // queued behind it. The conversation's generated frontier is then
  // reassigned: its snapshot also gives both jobs host copies of the rows
  // they observe, shared with its own pieces (all of them here), before the
  // slot is reset for the new request. When the snapshot is refused, the
  // held write gives those rows host copies of their own (read again), or,
  // without room for them either, waits its turn behind the jobs reading
  // them. All three checkpoints publish, none incomplete, and each restores
  // byte for byte after a restart.
  for (const std::string_view mode : {"snapshot", "held_hosted", "in_order"}) {
    const TemporaryDirectory temp("gufo-component-snapshot-observed");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 22,
                                          .min_checkpoint_step_tokens = 1};
    std::vector<TextRunnerToken> prompt(6144), generated(100);
    std::iota(prompt.begin(), prompt.end(), 10);
    std::iota(generated.begin(), generated.end(), 50000);
    const std::vector<TextRunnerToken> half(prompt.begin(),
                                            prompt.begin() + 3072);
    auto live = prompt;
    live.insert(live.end(), generated.begin(), generated.end());
    const std::vector<TextRunnerToken> side(12, 5), other(12, 6);
    std::uint64_t half_hash{}, prompt_hash{}, live_hash{};
    const auto previous_level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    std::ostringstream output;
    auto* previous_sink = std::clog.rdbuf(output.rdbuf());
    {
      auto runner = std::make_shared<Runner>();
      runner->rows_per_chunk = 1024;
      runner->snapshot_arena_bytes = 16 << 10;
      // The two prompt captures stage their private states and tails in host
      // arenas first (two allocations); the third asks for the frontier.
      if (mode == "held_hosted")
        // The host has no room for the frontier, then room again.
        runner->snapshot_room = [calls = 0](std::size_t) mutable {
          return calls++ != 2;
        };
      if (mode == "in_order")
        // No room for the frontier nor for host copies of observed rows.
        runner->snapshot_room = [calls = 0](std::size_t) mutable {
          return calls++ < 2;
        };
      ComponentTextCache cache(runner, 2, disk);
      // The writer stops at its third device read.
      std::atomic<int> reads{};
      std::binary_semaphore entered{0}, release{0};
      runner->background_stream = [&] {
        if (++reads == 3) {
          entered.release();
          release.acquire();
        }
      };
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      const auto checkpoint = [&](const std::vector<TextRunnerToken>& tokens) {
        assert(lease->TryReserveSnapshot(lease->CaptureBytes(), tokens.size(),
                                         false, SnapshotPurpose::kContinuation,
                                         tokens));
        const auto queued = lease->Metrics().disk_queued_bytes;
        (void)lease->PublishSnapshot(tokens, lease->Capture(), false);
        assert(lease->Metrics().disk_queued_bytes > queued);
      };
      runner->adapter->Append(state.slot, half, half);
      half_hash = runner->adapter->RecurrentHash(state.slot);
      checkpoint(half);
      assert(entered.try_acquire_for(std::chrono::seconds(10)));
      const auto rest = std::span(prompt).subspan(half.size());
      runner->adapter->Append(state.slot, rest, rest);
      prompt_hash = runner->adapter->RecurrentHash(state.slot);
      checkpoint(prompt);
      runner->adapter->Append(state.slot, generated, generated);
      live_hash = runner->adapter->RecurrentHash(state.slot);
      (void)lease->Commit({}, {}, live);
      lease.reset();
      auto running = cache.Acquire(side, {}, {}, true, 0, true);
      // A held write keeps the slot until it has read it.
      assert(cache.PrepareAdmission(other, nullptr, true, 0) ==
             (mode == "snapshot"));
      if (mode != "snapshot") {
        release.release();
        assert(WaitForAdmission(cache, other));
      }
      (void)LiveTurn(cache, *runner, other);
      if (mode == "snapshot")
        release.release();
      running->Invalidate();
    }
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    const auto log = output.str();
    assert(log.find("event=persistence_incomplete") == std::string::npos);
    // Each foreground step is timed.
    if (mode == "snapshot")
      for (const auto* field :
           {" queue_ms=", " plan_ms=", " alloc_ms=", " copy_ms=", " attach_ms=",
            " sources_ms=", " pieces=15 "})
        assert(log.find(field) != std::string::npos);
    // Two components observed by each job, every row shared, or read again.
    assert(log.find(mode == "snapshot"
                        ? " observed_rows=4 shared_bytes=73728 extra_bytes=0"
                    : mode == "held_hosted"
                        ? "event=held_write_observed_rows slot=1 tokens=6244 "
                          "observed_rows=4 extra_bytes=73728"
                        : "event=held_write_observed_rows slot=1 tokens=6244 "
                          "in_order=true reason=host_memory") !=
           std::string::npos);
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 1024;
    ComponentTextCache cache(runner, 1, disk);
    using Expected =
        std::pair<const std::vector<TextRunnerToken>*, std::uint64_t>;
    for (const auto& [tokens, hash] :
         {Expected{&half, half_hash}, Expected{&prompt, prompt_hash},
          Expected{&live, live_hash}}) {
      auto next = *tokens;
      next.push_back(7);
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == tokens->size() &&
             lease->restored_from_disk());
      const auto& slot = dynamic_cast<State&>(lease->state()).slot;
      assert(std::ranges::equal(runner->adapter->TargetRows(slot), *tokens));
      assert(runner->adapter->RecurrentHash(slot) == hash);
      lease->Invalidate();
    }
  }
}
void SnapshotArenasArePooledAndReused() {
  // A snapshot's arenas return to the pool once written: the next snapshot
  // of the same size allocates nothing, and they stay pinned until they have
  // been idle for the configured time. Destroying the cache frees them.
  const TemporaryDirectory temp("gufo-component-snapshot-pool");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> a(6000), b(6000);
  std::iota(a.begin(), a.end(), 10);
  std::iota(b.begin(), b.end(), 100000);
  const std::vector<TextRunnerToken> side(12, 5), first(12, 6), second(12, 8);
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  auto runner = std::make_shared<Runner>();
  runner->rows_per_chunk = 1024;
  runner->snapshot_arena_bytes = 16 << 10;
  {
    ComponentTextCache cache(runner, 2, disk);
    const auto staged = runner->staging_live->load();
    const auto written = [&](const std::vector<TextRunnerToken>& tokens) {
      for (int i = 0; i < 1000; ++i) {
        if (cache.CachedPrefixTokens(tokens, nullptr) != 0)
          return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      return false;
    };
    (void)LiveTurn(cache, *runner, a);
    auto running = cache.Acquire(side, {}, {}, true, 0, true);
    assert(cache.PrepareAdmission(first, nullptr, true, 0));
    (void)LiveTurn(cache, *runner, first);
    assert(written(a));
    (void)LiveTurn(cache, *runner, b);
    assert(cache.PrepareAdmission(second, nullptr, true, 0));
    (void)LiveTurn(cache, *runner, second);
    assert(written(b));
    // Pooled, not freed: the default idle time is a minute.
    assert(runner->staging_live->load() == staged + (64 << 10));
    running->Invalidate();
  }
  assert(runner->staging_live->load() == 0);
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find(" arenas=4 reused_bytes=0 allocated_bytes=65536") !=
         std::string::npos);
  assert(log.find(" arenas=4 reused_bytes=65536 allocated_bytes=0") !=
         std::string::npos);
  assert(log.find("event=slot_snapshot_released") == std::string::npos);
  auto restarted = std::make_shared<Runner>();
  restarted->rows_per_chunk = 1024;
  ComponentTextCache cache(restarted, 1, disk);
  for (const auto* tokens : {&a, &b}) {
    auto next = *tokens;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == tokens->size() &&
           lease->restored_from_disk());
    assert(std::ranges::equal(restarted->adapter->TargetRows(
                                  dynamic_cast<State&>(lease->state()).slot),
                              *tokens));
    lease->Invalidate();
  }
}
void SnapshotPoolCountsEvictsAndTrims() {
  // The pool's charge counts every arena it allocated, pooled or in use.
  // A partly failed allocation keeps what it made pooled; a cap refusal may
  // first give up pooled arenas of other sizes, which the trim thread frees;
  // idle arenas are freed and the charge returns to zero.
  constexpr std::size_t kKiB = 1024;
  auto live = std::make_shared<std::atomic<std::size_t>>();
  std::atomic<int> fail_after{-1};
  std::atomic<std::size_t> allocations{};
  const auto allocate = [&, live](std::size_t bytes) {
    if (fail_after.load() == 0)
      throw std::bad_alloc();
    if (fail_after.load() > 0)
      --fail_after;
    ++allocations;
    *live += bytes;
    auto data = std::shared_ptr<std::vector<std::uint8_t>>(
        new std::vector<std::uint8_t>(bytes), [live, bytes](auto* p) {
          *live -= bytes;
          delete p;
        });
    return cache::StagingAllocation{data, *data};
  };
  const auto wait_live = [&](std::size_t bytes) {
    for (int i = 0; i < 1000 && live->load() != bytes; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return live->load() == bytes;
  };
  {
    // Partial allocation failure: the first new arena stays pooled, is
    // reused, and is trimmed once idle.
    auto pool = std::make_shared<SnapshotPool>(
        64 * kKiB, std::chrono::milliseconds(50), allocate);
    const std::array<std::size_t, 3> three{16 * kKiB, 16 * kKiB, 16 * kKiB};
    fail_after = 1;
    auto failed = pool->Take(three, {});
    assert(failed.refused == "allocation_failed" && failed.arenas.empty());
    assert(pool->Charged() == 16 * kKiB && live->load() == 16 * kKiB);
    fail_after = -1;
    const std::array<std::size_t, 1> one{16 * kKiB};
    auto reused = pool->Take(one, {});
    assert(reused.refused.empty() && reused.reused == 16 * kKiB &&
           reused.allocated == 0 && allocations == 1);
    reused = {};
    assert(wait_live(0));
    assert(pool->Charged() == 0);
  }
  {
    // A room refusal gives up nothing.
    auto pool = std::make_shared<SnapshotPool>(64 * kKiB, std::chrono::hours(1),
                                               allocate);
    const std::array<std::size_t, 1> small{16 * kKiB}, large{48 * kKiB},
        middle{32 * kKiB};
    (void)pool->Take(small, {});
    assert(pool->Charged() == 16 * kKiB);
    auto refused = pool->Take(large, [](std::size_t) { return false; });
    assert(refused.refused == "host_memory");
    assert(pool->Charged() == 16 * kKiB && live->load() == 16 * kKiB);
    // Room for 48 KiB evicts the pooled 16 KiB arena only if needed: it
    // fits beside it.
    auto held = pool->Take(large, {});
    assert(held.refused.empty() && held.allocated == 48 * kKiB);
    assert(pool->Charged() == 64 * kKiB);
    // 32 KiB does not fit even without the pooled arena: refused, after
    // that arena was given up and freed by the trim thread.
    auto capped = pool->Take(middle, {});
    assert(capped.refused == "cap");
    assert(pool->Charged() == 48 * kKiB);
    assert(wait_live(48 * kKiB));
    // Over the whole cap: refused without giving anything up.
    const std::array<std::size_t, 1> huge{80 * kKiB};
    assert(pool->Take(huge, {}).refused == "cap");
    assert(pool->Charged() == 48 * kKiB);
    held = {};
    // Freed with the pool.
  }
  assert(live->load() == 0);
}
void HeldTryIsPerExecution() {
  // A failed held write marks only that execution's frontier. Another
  // conversation of the same length later in the same slot is handed to the
  // writer again instead of being reset unwritten.
  const TemporaryDirectory temp("gufo-component-held-per-execution");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1024};
  std::vector<TextRunnerToken> first(8192), second(8192);
  std::iota(first.begin(), first.end(), 10);
  std::iota(second.begin(), second.end(), 20000);
  const std::vector<TextRunnerToken> side(12, 5), other(12, 6);
  auto runner = std::make_shared<Runner>();
  runner->snapshot_bytes = 0;
  ComponentTextCache cache(runner, 2, disk);
  (void)LiveTurn(cache, *runner, first);
  auto running = cache.Acquire(side, {}, {}, true, 0, true);
  // The first frontier's held write fails (larger than the whole disk).
  assert(WaitForAdmission(cache, other));
  (void)LiveTurn(cache, *runner, second);
  assert(!cache.PrepareAdmission(other, nullptr, true, 0));
  assert(WaitForAdmission(cache, other));
  running->Invalidate();
}
void SchedulerAdmitsOthersWhileASlotIsHeld() {
  // While the disk writer holds a conversation's slot, its next turn waits,
  // and an unrelated request queued behind it runs in the other slot.
  const TemporaryDirectory temp("gufo-component-scheduler-held");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  // No host arenas: the write-back cannot stage the recurrent state, so it
  // keeps the slot for the writer (and the prompt end is not captured).
  std::vector<TextRunnerToken> conversation(4000);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto runner = std::make_shared<Runner>();
  runner->snapshot_bytes = 0;
  auto pool = std::make_shared<TextRunnerPool>(runner, 2, disk);
  std::vector<TextRunnerToken> live = conversation;
  {
    auto request = pool->Acquire(conversation);
    Prefill(request);
    live.push_back(Generate(request));
    (void)request.Commit();
  }
  WriterGate gate;
  runner->background_stream = gate.Hook();
  assert(pool->WriteBackIdle(std::chrono::milliseconds(0)) == 1);
  assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
  auto next = live;
  next.push_back(7);
  {
    TextGenerationScheduler scheduler(pool);
    auto held = scheduler.Submit(next, 2, 0.0F);
    auto other = scheduler.Submit(std::vector<TextRunnerToken>(12, 5), 2, 0.0F);
    auto done = std::async(std::launch::async, [&] { return other.Wait(); });
    assert(done.wait_for(std::chrono::seconds(10)) ==
           std::future_status::ready);
    (void)done.get();
    gate.release.release();
    const auto result = held.Wait();
    assert(result.cached_prompt_tokens == live.size());
  }
  runner->background_stream = {};
}
void UnlendableWriteBackStreamsFromTheSlot() {
  // Rows the adapter neither lends nor retains, and no host arenas to copy
  // them to: the idle write-back hands the slot to the disk writer, which reads
  // them from it through the disk staging. WriteBackIdle returns before the
  // write; the next turn of that conversation waits for its slot and then
  // continues the live frontier, which also restores after a restart.
  const TemporaryDirectory temp("gufo-component-unlendable-write-back");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(8192);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto next = conversation;
  next.push_back(7);
  {
    auto runner = std::make_shared<Runner>();
    // No host arenas to stage the unlent rows in.
    runner->snapshot_bytes = 0;
    ComponentTextCache cache(runner, 2, disk);
    runner->adapter->LimitBorrowedRows(1);
    (void)LiveTurn(cache, *runner, conversation);
    const auto copied = runner->adapter->CopiedOutRows();
    WriterGate gate;
    runner->background_stream = gate.Hook();
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
    assert(!cache.PrepareAdmission(next, nullptr, true, 0));
    // Another conversation runs in the other slot meanwhile.
    const auto [side_cached, side_disk] =
        LiveTurn(cache, *runner, std::vector<TextRunnerToken>(12, 5));
    assert(side_cached == 0 && !side_disk);
    gate.release.release();
    assert(WaitForAdmission(cache, next));
    runner->background_stream = {};
    // Every row was read once, straight into the disk staging.
    assert(runner->adapter->CopiedOutRows() - copied ==
           2 * conversation.size());
    const auto [cached, disk_hit] = LiveTurn(cache, *runner, next);
    assert(cached == conversation.size() && !disk_hit);
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == conversation.size() &&
           lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void SingleWriterEvictsBetweenQueuedWrites() {
  // Two held write-backs queue together; the disk holds one. The writer
  // publishes the first, then evicts it for the second, with no other writer
  // contending for the store: the second survives a restart.
  const TemporaryDirectory temp("gufo-component-single-writer");
  const std::filesystem::path directory = temp.path();
  std::vector<TextRunnerToken> first(8192), second(8192);
  std::iota(first.begin(), first.end(), 10);
  std::iota(second.begin(), second.end(), 20000);
  std::size_t one{};
  {
    // Measure one frontier on an unbounded disk.
    const TemporaryDirectory probe("gufo-component-single-writer-probe");
    auto runner = std::make_shared<Runner>();
    {
      ComponentTextCache cache(
          runner, 1,
          TextRunnerDiskCacheOptions{.directory = probe.path().string(),
                                     .capacity_bytes = 1 << 24});
      runner->adapter->LimitBorrowedRows(1);
      (void)LiveTurn(cache, *runner, first);
      assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    }
    one = ManagedBytes(probe.path());
  }
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = one * 3 / 2};
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, disk);
    runner->adapter->LimitBorrowedRows(1);
    (void)LiveTurn(cache, *runner, first);
    (void)LiveTurn(cache, *runner, second);
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 2);
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto next = second;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == second.size() &&
           lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void RetainedRowsWriteBackWithoutStaging() {
  // Rows the adapter retains as device references (a shared KV pool) but
  // does not lend are written from those references: only the draft rows,
  // which it does not retain, are copied out.
  const TemporaryDirectory temp("gufo-component-retained-write-back");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  {
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = true;
    ComponentTextCache cache(runner, 2, disk);
    runner->adapter->LimitBorrowedRows(1);
    (void)LiveTurn(cache, *runner, conversation);
    const auto copied = runner->adapter->CopiedOutRows();
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    assert(runner->adapter->CopiedOutRows() - copied == conversation.size());
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto next = conversation;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == conversation.size() &&
           lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void ImageFrontierCapturesAfterPrefixCheckpoint() {
  // A conversation with an image at token 20 checkpoints at 8, before it,
  // under the identity of the images before 8. Its live frontier keeps the
  // image boundary, so the capture before its slot is reassigned continues
  // that history instead of failing ("checkpoint input changed within
  // inherited prefix"), and the next turn restores it from disk.
  auto context = std::make_shared<TextPromptContext>();
  context->cache_identity = {9, 9};
  context->cache_prefixes.push_back({20, {1}});
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  const TemporaryDirectory temp("gufo-component-image-frontier");
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(
      runner, 1,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 22,
                                 .min_checkpoint_step_tokens = 1});
  {
    auto lease = cache.Acquire(conversation, {}, context, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto head = std::span(conversation).first(8);
    runner->adapter->Append(state.slot, head, head);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), 8, false,
                                     SnapshotPurpose::kBranchPoint, {}));
    (void)lease->PublishSnapshot({head.begin(), head.end()}, lease->Capture(),
                                 false);
    const auto rest = std::span(conversation).subspan(8);
    runner->adapter->Append(state.slot, rest, rest);
    (void)lease->Commit({}, {}, conversation);
  }
  assert(WaitWritten(cache));
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  (void)LiveTurn(cache, *runner, std::vector<TextRunnerToken>(12, 5));
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=live_frontier_captured reason=reassignment") !=
         std::string::npos);
  assert(log.find("capture_failed") == std::string::npos);
  assert(WaitWritten(cache));
  auto next = conversation;
  next.push_back(7);
  const auto [cached, disk_hit] = LiveTurn(cache, *runner, next, context);
  assert(cached == conversation.size() && disk_hit);
}
}  // namespace
// Paged rows: admission waits while a shared row pool is short, after
// returning the rows idle slots hold; a reservation holds blocks until the
// request ends; a request no pool can hold is refused by name.
constexpr std::size_t kPagedTokens = 4;  // tokens per block
constexpr std::size_t kPagedBlocks = 7;
void PagedRowsAdmitWaitAndReclaim() {
  class PagedRunner final : public Runner {
  public:
    mutable std::vector<cache::Slot*> slots;
    mutable std::map<cache::Slot*, std::size_t> reserved;
    // Blocks a reservation needs beyond AdmissionRowBlocks' count (copies
    // of shared blocks).
    std::size_t hidden_copies = 0;
    std::unique_ptr<TextRunnerState> BindComponentState(
        cache::Adapter& adapter, cache::Slot& slot) const override {
      if (std::ranges::find(slots, &slot) == slots.end())
        slots.push_back(&slot);
      return Runner::BindComponentState(adapter, slot);
    }
    std::size_t Mapped(cache::Slot* slot) const {
      return (adapter->Positions(*slot).front().valid_rows + kPagedTokens - 1) /
             kPagedTokens;
    }
    RowBlockPool RowBlocks() const override {
      std::size_t used = 0;
      for (auto* slot : slots) {
        const auto mapped = Mapped(slot);
        const auto it = reserved.find(slot);
        used += it == reserved.end() ? mapped : std::max(mapped, it->second);
      }
      return {.total_blocks = kPagedBlocks,
              .free_blocks = kPagedBlocks - used,
              .block_rows = kPagedTokens};
    }
    void ReserveRowBlocks(TextRunnerState& state,
                          std::size_t rows) const override {
      auto* slot = &dynamic_cast<State&>(state).slot;
      const auto target =
          (rows + kPagedTokens - 1) / kPagedTokens + kRowBlockMargin;
      const auto mapped = Mapped(slot);
      const auto old = reserved.contains(slot) ? reserved.at(slot) : 0;
      const auto credit = old > mapped ? old - mapped : 0;
      if (target > mapped &&
          target - mapped + hidden_copies > RowBlocks().free_blocks + credit)
        throw std::length_error("row pool cannot hold this request");
      reserved[slot] = target;
    }
    void ReleaseRowBlocks(TextRunnerState& state) const noexcept override {
      reserved.erase(&dynamic_cast<State&>(state).slot);
    }
  };
  auto runner = std::make_shared<PagedRunner>();
  TextRunnerPool pool(runner, 2);
  const std::vector<TextRunnerToken> first(8, 3), second(12, 4), third(4, 5);
  // 8 tokens + 4 new: 3 blocks, one more for speculative rows and one for a
  // copy of a block a checkpoint holds.
  assert(pool.AdmissionRowBlocks(12) == 5);
  assert(pool.AdmissionReady(first, 4));
  auto a = pool.Acquire(first);
  a.ReserveRows(4);
  assert(runner->RowBlocks().free_blocks == 2);
  Prefill(a);
  (void)Generate(a);
  (void)a.Commit();
  // The live frontier keeps its 3 rows' blocks; the reservation is back.
  assert(runner->reserved.empty() && runner->RowBlocks().free_blocks == 4);
  const auto resets = runner->adapter->Invalidations();
  // 12 + 4 tokens need 6 blocks: the idle frontier, which this prompt does
  // not continue, gives its rows back.
  assert(pool.AdmissionReady(second, 4));
  assert(runner->adapter->Invalidations() > resets &&
         runner->RowBlocks().free_blocks == kPagedBlocks);
  auto b = pool.Acquire(second);
  b.ReserveRows(4);
  assert(runner->RowBlocks().free_blocks == 1);
  // A resident holds the rest: the next admission waits rather than fail,
  // and waiting passes do not reset the emptied slot again.
  const auto waiting_resets = runner->adapter->Invalidations();
  assert(!pool.AdmissionReady(third, 4));
  assert(!pool.AdmissionReady(third, 4));
  assert(runner->adapter->Invalidations() == waiting_resets);
  Prefill(b);
  (void)b.Commit();
  // A continuation of the idle frontier keeps it; the other slot is empty.
  auto longer = second;
  longer.push_back(6);
  assert(pool.AdmissionReady(longer, 1));
  auto c = pool.Acquire(longer);
  assert(c.cached_prompt_tokens() == second.size());
  c.Invalidate();
  // No slot is busy and nothing else frees: admit, and refuse by name.
  const std::vector<TextRunnerToken> huge(40, 9);
  assert(pool.AdmissionReady(huge, 1));
  auto d = pool.Acquire(huge);
  bool refused = false;
  try {
    d.ReserveRows(1);
  } catch (const std::length_error&) {
    refused = true;
  }
  assert(refused && runner->reserved.empty());
  d.Invalidate();
  // A continuation needs only the blocks past those its slot already maps:
  // another conversation's idle frontier keeps its rows.
  auto paged = std::make_shared<PagedRunner>();
  TextRunnerPool rows(paged, 2);
  const std::vector<TextRunnerToken> other(4, 7), talk(12, 8);
  for (const auto* tokens : {&other, &talk}) {
    auto request = rows.Acquire(*tokens);
    request.ReserveRows(1);
    Prefill(request);
    (void)request.Commit();
  }
  assert(paged->RowBlocks().free_blocks == kPagedBlocks - 4);
  auto more = talk;
  more.push_back(9);
  const auto kept = paged->adapter->Invalidations();
  // 13 + 1 tokens: 4 blocks plus the margin, 3 of them mapped already.
  assert(rows.AdmissionReady(more, 1));
  assert(paged->adapter->Invalidations() == kept);
  auto continued = rows.Acquire(more);
  assert(continued.cached_prompt_tokens() == talk.size());
  continued.ReserveRows(1);
  continued.Invalidate();

  // A live borrower's growth may reclaim another idle copy of its prefix.
  // Protecting that copy with reuse=true would prevent guarantor promotion.
  auto growing = std::make_shared<PagedRunner>();
  TextRunnerPool growth(growing, 2);
  const std::vector<TextRunnerToken> prefix{20, 21, 22, 23};
  auto leader = growth.Acquire(prefix);
  leader.ReserveRows(0);
  Prefill(leader);
  auto extended = prefix;
  extended.push_back(24);
  auto borrower = growth.Acquire(extended);
  borrower.ReserveRows(0);
  Prefill(borrower);
  leader.Commit();
  const auto invalidated = growing->adapter->Invalidations();
  {
    // Growth the pool's estimate allows but the runner cannot reserve waits,
    // keeping the old reservation, instead of failing the request.
    growing->hidden_copies = kPagedBlocks;
    const auto held = growing->reserved;
    assert(!growth.TryGrowRows(borrower, 12));
    assert(growing->reserved == held);
    growing->hidden_copies = 0;
  }
  assert(growth.TryGrowRows(borrower, 12));
  assert(growing->adapter->Invalidations() > invalidated);
  const auto held_before = growing->reserved;
  assert(!growth.TryGrowRows(borrower, 16));
  assert(growing->reserved == held_before);
  borrower.Invalidate();
}
// A copy of a live frontier restores at its own position even off the
// prefill alignment: it is the state live reuse would have continued (the
// idle disk write-back).
void UnalignedLiveFrontierCopiesRestore() {
  std::vector<TextRunnerToken> conversation(101);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto next = conversation;
  next.push_back(7);
  const auto turn = [](ComponentTextCache& cache, Runner& runner,
                       const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    const bool disk_hit = lease->restored_from_disk();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner.adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return std::pair{cached, disk_hit};
  };
  const TemporaryDirectory temp("gufo-component-unaligned-frontier-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  {
    auto runner = std::make_shared<Runner>();
    runner->alignment = 4;
    ComponentTextCache cache(runner, 2, disk);
    (void)turn(cache, *runner, conversation);
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
  }
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  ComponentTextCache cache(runner, 2, disk);
  const auto [cached, disk_hit] = turn(cache, *runner, next);
  assert(cached == conversation.size() && disk_hit);
}
void IdleWriteBackResumesFromLastTurn() {
  // A finished turn leaves only a live frontier (no checkpoint at its end).
  // The idle write-back, or else the shutdown pass of the destructor, puts
  // it on disk: the next turn after a restart restores the whole frontier,
  // although it lies within the disk step of nothing published, and the live
  // frontier stays usable meanwhile.
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto next = conversation;
  next.push_back(7);
  const auto turn = [](ComponentTextCache& cache, Runner& runner,
                       const std::vector<TextRunnerToken>& tokens) {
    auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
    const auto cached = lease->cached_tokens();
    const bool disk_hit = lease->restored_from_disk();
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(tokens).subspan(cached);
    runner.adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, tokens);
    return std::pair{cached, disk_hit};
  };
  for (const bool write_back : {false, true}) {
    const TemporaryDirectory temp("gufo-component-write-back-test");
    const std::filesystem::path directory = temp.path();
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 22};
    {
      auto runner = std::make_shared<Runner>();
      ComponentTextCache cache(runner, 2, disk);
      (void)turn(cache, *runner, conversation);
      if (write_back) {
        // Not idle long enough yet.
        assert(cache.WriteBackIdle(std::chrono::hours(1)) == 0);
        assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
        assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
        // Persistence runs only while no lease is held: look in from the
        // other slot between waits (a short side prompt, never written back).
        const std::vector<TextRunnerToken> side(12, 5);
        std::size_t completed = 0;
        for (int i = 0; i < 500 && completed == 0; ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          auto peek = cache.Acquire(side, {}, {}, true, 0, true);
          completed = peek->Metrics().persistence->completed;
          (void)peek->Commit({}, {}, {});
        }
        assert(completed == 1);
        // The live frontier still serves the next turn without a restore.
        const auto [cached, disk_hit] = turn(cache, *runner, next);
        assert(cached == conversation.size() && !disk_hit);
        assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
      }
    }
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, disk);
    const auto [cached, disk_hit] = turn(cache, *runner, next);
    assert(cached == conversation.size() && disk_hit);
    std::filesystem::remove_all(directory);
  }
}
void RefusedCaptureIsKnownBeforePrefill() {
  // Every capture goes to disk: without a disk cache every boundary is
  // refused (asked before prefill reaches it, as the runner does), except
  // the complete prompt, kept as the held prompt end unless that room is
  // zero. With one, only a boundary within the disk step of a published or
  // queued checkpoint is.
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  for (const bool hold : {true, false}) {
    auto runner = std::make_shared<Runner>();
    if (!hold)
      runner->held_bytes = 0;
    ComponentTextCache cache(runner, 1, {});
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->CaptureRefused(100) &&
           lease->CaptureRefused(prompt.size()) == !hold);
    lease->Invalidate();
  }
  const TemporaryDirectory temp("gufo-component-refused-before-prefill");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, disk);
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  const auto head = std::span(prompt).first(100);
  runner->adapter->Append(state.slot, head, head);
  assert(!lease->CaptureRefused(100) && !lease->CaptureRefused(prompt.size()));
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  (void)lease->PublishSnapshot({head.begin(), head.end()}, lease->Capture(),
                               false);
  assert(lease->Metrics().disk_queued_bytes > 0);
  // Within the step of the queued checkpoint, then past it.
  assert(lease->CaptureRefused(150));
  assert(!lease->CaptureRefused(prompt.size()));
  lease->Invalidate();
}
// A non-reusing (cache_prompt=false) request that persists writes its
// system-prefix checkpoint only when its prompt ends more than
// kSharedCheckpointSlack tokens later. Closer, a follow-up restores the
// request's own prompt checkpoint: a system-prefix capture queued ahead of it
// would publish first and end the follow-up's publication wait on the
// shallower boundary (functional text-cancel, discarded assistant).
void ColdSystemPrefixWithinSlackIsNotShared() {
  constexpr std::size_t kSystem = 300;
  for (const std::size_t tail : {16, 64, 65, 300}) {
    const TemporaryDirectory temp("gufo-component-cold-system-prefix");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 24};
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1, disk);
    std::vector<TextRunnerToken> prompt(kSystem + tail);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto request = pool.Acquire(prompt, {}, {}, {}, /*reuse_prompt=*/false, 0,
                                true, /*system_prefix_tokens=*/kSystem,
                                /*persist=*/true);
    assert(request.cached_prompt_tokens() == 0);
    const auto step = request.Prefill(4096);
    if (tail <= 64)
      assert(step.consumed_tokens != kSystem &&
             "a system prefix within the slack of the prompt end is not "
             "shared");
    else
      assert(step.consumed_tokens == kSystem && !step.decode_ready &&
             "a longer cold prompt still stops at its system prefix");
    request.Invalidate();
  }
}

void ColdNonReusingPassIgnoresDisk() {
  // A request that reads nothing stored (cache_prompt=false) plans the same
  // prefill passes whatever the disk holds: KVarN and the shared pool split
  // the pass at every capture they plan, and a different split changes the
  // output bits of identical cold requests. Before the checkpoint at 100 is
  // stored and after, no boundary is refused before prefill. A reusing
  // request still skips a capture within the disk step.
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  const TemporaryDirectory temp("gufo-component-cold-pass-ignores-disk");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, disk);
  for (const bool stored : {false, true}) {
    auto lease = cache.Acquire(prompt, {}, {}, false, 0, true);
    assert(lease->cached_tokens() == 0);
    assert(!lease->CaptureRefused(100) && !lease->CaptureRefused(150) &&
           !lease->CaptureRefused(prompt.size()));
    if (!stored) {
      auto& state = dynamic_cast<State&>(lease->state());
      const auto head = std::span(prompt).first(100);
      runner->adapter->Append(state.slot, head, head);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      (void)lease->PublishSnapshot({head.begin(), head.end()}, lease->Capture(),
                                   false);
      assert(lease->Metrics().disk_queued_bytes > 0);
    }
    lease->Invalidate();
    if (!stored) {
      for (int i = 0; i < 500 && lease->Metrics().persistence->completed == 0;
           ++i)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      assert(lease->Metrics().persistence->completed == 1);
    }
  }
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == 100 && lease->CaptureRefused(150));
  lease->Invalidate();
}
void ExactRetryWaitsForItsPromptEnd() {
  // An unchanged retry whose complete prompt is still queued waits for it
  // (as a short replay) although an older boundary is published: restoring
  // that one would re-prefill the gap.
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto head = std::span(prompt).first(100);
  const TemporaryDirectory temp("gufo-component-exact-retry-wait");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  ComponentTextCache cache(runner, 2, disk);
  // A longer, unaligned prompt is also published. It serves its own
  // unchanged retry, but cannot shorten the wait estimate for an extension.
  for (auto prefix : {head, std::span(prompt).first(head.size() + 3)}) {
    auto lease = cache.Acquire(prefix, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    const auto suffix = prefix.subspan(lease->cached_tokens());
    runner->adapter->Append(state.slot, suffix, suffix);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prefix.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     {}));
    (void)lease->PublishSnapshot({prefix.begin(), prefix.end()},
                                 lease->Capture(), false);
    lease->Invalidate();
    assert(WaitWritten(cache));
    assert(lease->Metrics().persistence->completed ==
           (prefix.size() == head.size() ? 1u : 2u));
  }
  // A shorter live frontier is not the selected candidate. Acquire can
  // use the aligned disk point but does not take the live slot.
  {
    const auto middle = std::span(prompt).first(head.size() + 2);
    auto prior = cache.Acquire(middle, {}, {}, true, 0, true);
    assert(prior->cached_tokens() == head.size());
    auto& state = dynamic_cast<State&>(prior->state());
    const auto suffix = middle.subspan(head.size());
    runner->adapter->Append(state.slot, suffix, suffix);
    (void)prior->Commit({}, {}, {middle.begin(), middle.end()});
  }
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == head.size());
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(prompt).subspan(head.size());
  runner->adapter->Append(state.slot, tail, tail);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, prompt));
  (void)lease->PublishSnapshot(prompt, lease->Capture(), false);
  // The writer yields to the busy lease (up to 500 ms): the prompt end is
  // still queued here.
  const auto pending = cache.PendingPublication(prompt, {});
  assert(pending && pending->priority && pending->short_replay &&
         pending->available_tokens == head.size() &&
         pending->shared_tokens == head.size() &&
         pending->pending_tokens == prompt.size());
  const auto poll =
      cache.PendingPublication(prompt, {}, pending->checkpoint_id);
  assert(poll && poll->priority == pending->priority);
  // A longer prompt is not an unchanged retry: a 100-token gain is not
  // worth waiting for.
  auto longer = prompt;
  longer.push_back(7);
  assert(!cache.PendingPublication(longer, {}));
  lease->Invalidate();
}
void WriteBackReusesPersistedChunks() {
  // The prompt boundary goes to disk from a RAM checkpoint; the write-back of
  // the longer frontier reuses its chunk files and writes only new ones.
  const TemporaryDirectory temp("gufo-component-write-back-reuse");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  const auto files = [&] {
    std::size_t n = 0;
    for (const auto& f :
         std::filesystem::recursive_directory_iterator(directory))
      n += f.is_regular_file();
    return n;
  };
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 2, disk);
  const std::vector<TextRunnerToken> side(12, 5);
  const auto wait = [&](std::uint64_t target) {
    std::uint64_t completed = 0;
    for (int i = 0; i < 500 && completed < target; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      auto peek = cache.Acquire(side, {}, {}, true, 0, true);
      completed = peek->Metrics().persistence->completed;
      (void)peek->Commit({}, {}, {});
    }
    assert(completed == target);
  };
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> head(prompt.begin(), prompt.begin() + 100);
  {
    auto lease = cache.Acquire(head, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, head, head);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    (void)lease->Commit(head, lease->Capture(), head);
  }
  wait(1);
  const auto first = files();
  {
    auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == head.size());
    auto& state = dynamic_cast<State&>(lease->state());
    const auto tail = std::span(prompt).subspan(head.size());
    runner->adapter->Append(state.slot, tail, tail);
    (void)lease->Commit({}, {}, prompt);
  }
  assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
  wait(2);
  // Without reuse the write-back would add at least as many files as the
  // first checkpoint (twice the rows); with it, about as many again.
  assert(files() - first < first + first / 2);
  std::filesystem::remove_all(directory);
}
void ShutdownWriteBackSharesQueuedCheckpoint() {
  // A turn ends while its prompt checkpoint may still be queued; the server
  // stops at once. The destructor drains the queue first, so the frontier's
  // write-back reuses that checkpoint's chunk files, and a restart resumes at
  // the frontier.
  std::vector<TextRunnerToken> prompt(200);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> head(prompt.begin(), prompt.begin() + 100);
  const auto run = [&](bool extend) {
    const TemporaryDirectory temp("gufo-component-shutdown-write-back");
    const std::filesystem::path directory = temp.path();
    const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                          .capacity_bytes = 1 << 22};
    {
      auto runner = std::make_shared<Runner>();
      ComponentTextCache cache(runner, 2, disk);
      {
        auto lease = cache.Acquire(head, {}, {}, true, 0, true);
        auto& state = dynamic_cast<State&>(lease->state());
        runner->adapter->Append(state.slot, head, head);
        assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(),
                                         false, SnapshotPurpose::kContinuation,
                                         {}));
        (void)lease->Commit(head, lease->Capture(), head);
      }
      if (extend) {
        auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
        assert(lease->cached_tokens() == head.size());
        auto& state = dynamic_cast<State&>(lease->state());
        const auto tail = std::span(prompt).subspan(head.size());
        runner->adapter->Append(state.slot, tail, tail);
        (void)lease->Commit({}, {}, prompt);
      }
    }
    std::size_t files = 0;
    for (const auto& f :
         std::filesystem::recursive_directory_iterator(directory))
      files += f.is_regular_file();
    auto runner = std::make_shared<Runner>();
    std::size_t cached;
    bool disk_hit;
    {
      ComponentTextCache cache(runner, 2, disk);
      auto next = extend ? prompt : head;
      next.push_back(7);
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      cached = lease->cached_tokens();
      disk_hit = lease->restored_from_disk();
      lease->Invalidate();
    }
    std::filesystem::remove_all(directory);
    return std::tuple{files, cached, disk_hit};
  };
  const auto [first, head_cached, head_hit] = run(false);
  assert(head_cached == head.size() && head_hit);
  const auto [files, cached, disk_hit] = run(true);
  assert(cached == prompt.size() && disk_hit);
  // Twice the rows: about twice the files with reuse, three times without.
  assert(files < first * 2 + first / 2);
}
void ReassignmentWritesUncoveredFrontier() {
  // The prompt boundary (100) is on disk; the next turn's 200-token frontier
  // lies within the disk step of it. When the only slot goes to another
  // prompt, the frontier captured there goes to disk too, so a restart
  // resumes at 200 rather than at the prompt boundary.
  const TemporaryDirectory temp("gufo-component-reassignment-write");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(200);
  std::iota(conversation.begin(), conversation.end(), 10);
  const std::vector<TextRunnerToken> head(conversation.begin(),
                                          conversation.begin() + 100);
  const std::vector<TextRunnerToken> side(12, 5);
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, disk);
    const auto run = [&](const std::vector<TextRunnerToken>& tokens) {
      auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
      const auto cached = lease->cached_tokens();
      const auto completed = lease->Metrics().persistence->completed;
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(tokens).subspan(cached);
      runner->adapter->Append(state.slot, tail, tail);
      (void)lease->Commit({}, {}, tokens);
      return std::pair{cached, completed};
    };
    {
      auto lease = cache.Acquire(head, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, head, head);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      (void)lease->Commit(head, lease->Capture(), head);
    }
    std::uint64_t completed = 0;
    for (int i = 0; i < 500 && completed == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      completed = run(side).second;
    }
    assert(completed == 1);
    assert(run(conversation).first == head.size());
    (void)run(side);
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto next = conversation;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == conversation.size() &&
           lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void SharedLineageCoversOnlyItsOwnFrontier() {
  // Conversations A and B fork from one prompt checkpoint and share its
  // lineage. A's 200-token frontier goes to disk when its slot is reassigned;
  // that checkpoint must not count as covering B's equally long frontier, so
  // shutdown still writes B back and a restart resumes B at 200.
  const TemporaryDirectory temp("gufo-component-shared-lineage");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> a(200), b(200);
  std::iota(a.begin(), a.end(), 10);
  std::iota(b.begin(), b.end(), 10);
  std::iota(b.begin() + 100, b.end(), 5000);
  const std::vector<TextRunnerToken> head(a.begin(), a.begin() + 100);
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 2, disk);
    const auto run = [&](const std::vector<TextRunnerToken>& tokens) {
      auto lease = cache.Acquire(tokens, {}, {}, true, 0, true);
      const auto cached = lease->cached_tokens();
      auto& state = dynamic_cast<State&>(lease->state());
      const auto tail = std::span(tokens).subspan(cached);
      runner->adapter->Append(state.slot, tail, tail);
      (void)lease->Commit({}, {}, tokens);
      return cached;
    };
    {
      auto lease = cache.Acquire(head, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, head, head);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), head.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       {}));
      (void)lease->Commit(head, lease->Capture(), head);
    }
    assert(WaitWritten(cache));
    assert(run(a) == head.size());
    assert(run(b) == head.size());
    // A third prompt takes A's slot (the older one).
    (void)run(std::vector<TextRunnerToken>(12, 5));
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 2, disk);
    auto next = b;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == b.size() && lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
// The prompt's checkpoint, captured and committed; returns its metrics.
ComponentCacheMetrics CapturePrompt(
    ComponentTextCache& cache, Runner& runner,
    const std::vector<TextRunnerToken>& prompt) {
  auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  runner.adapter->Append(state.slot, prompt, prompt);
  assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                   SnapshotPurpose::kContinuation, {}));
  (void)lease->Commit(prompt, lease->Capture(), prompt);
  return lease->Metrics();
}
void RetainedChunksReachDisk() {
  // A disk job reads retained chunks from their storage; a restart restores
  // the prompt from disk.
  const TemporaryDirectory temp("gufo-component-retained-disk");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> prompt(120);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> side(12, 5);
  {
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = true;
    ComponentTextCache cache(runner, 1, disk);
    assert(CapturePrompt(cache, *runner, prompt).device_payload_bytes ==
           120 * sizeof(cache::Token));
    std::uint64_t completed = 0;
    for (int i = 0; i < 500 && completed == 0; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      auto lease = cache.Acquire(side, {}, {}, true, 0, true);
      completed = lease->Metrics().persistence->completed;
      lease->Invalidate();
    }
    assert(completed >= 1);
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto next = prompt;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == prompt.size() &&
           lease->restored_from_disk());
    auto& state = dynamic_cast<State&>(lease->state());
    assert(std::ranges::equal(runner->adapter->TargetRows(state.slot), prompt));
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void RowReclaimWaitsForPendingDiskWrites() {
  // With nothing left to reset (the only slot holds the live frontier the
  // request continues), a pending disk write returns rows only when it reads
  // device rows kept for it (retained chunks of the checkpoint it writes):
  // then admission waits for it instead of admitting a request the rows
  // cannot hold. A write of RAM copies returns no rows: no wait.
  for (const bool retain : {true, false}) {
    const TemporaryDirectory temp("gufo-component-reclaim-writes");
    const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                          .capacity_bytes = 1 << 22,
                                          .min_checkpoint_step_tokens = 0};
    std::vector<TextRunnerToken> prompt(40);
    std::iota(prompt.begin(), prompt.end(), 10);
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = retain;
    ComponentTextCache cache(runner, 1, disk);
    WriterGate gate;
    runner->background_stream = gate.Hook();
    (void)CapturePrompt(cache, *runner, prompt);
    assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
    assert(cache.HostWritesPending());
    auto next = prompt;
    next.push_back(7);
    assert(cache.ReclaimRows(next, true, [] { return false; }) ==
           (retain ? ComponentTextCache::RowReclaim::kWaiting
                   : ComponentTextCache::RowReclaim::kExhausted));
    gate.release.release();
    for (int i = 0; i < 1000 && cache.HostWritesPending(); ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    assert(!cache.HostWritesPending());
    assert(cache.ReclaimRows(next, true, [] { return false; }) ==
           ComponentTextCache::RowReclaim::kExhausted);
  }
}
void RowReclaimHeldWriteProgressesUnderLoad() {
  // Retained device rows, a frontier no checkpoint covers and no room to
  // copy it to host memory: reclaim hands the slot to a held disk write. The
  // other slot stays busy throughout, so the model is never idle (as with
  // decoders parked waiting for these rows). The writer yields to the model
  // only for a bounded time: the write completes, the slot returns with its
  // frontier covered, and a later reclaim resets it.
  const TemporaryDirectory temp("gufo-component-reclaim-held");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> other(100);
  std::iota(other.begin(), other.end(), 3000);
  const std::vector<TextRunnerToken> side(12, 5), next(12, 6);
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = true;
    runner->snapshot_bytes = 0;
    ComponentTextCache cache(runner, 2, disk);
    (void)LiveTurn(cache, *runner, other);
    auto running = cache.Acquire(side, {}, {}, true, 0, true);
    const auto resets = runner->adapter->Invalidations();
    const auto enough = [&] {
      return runner->adapter->Invalidations() > resets;
    };
    assert(cache.ReclaimRows(next, true, enough) ==
           ComponentTextCache::RowReclaim::kWaiting);
    auto result = ComponentTextCache::RowReclaim::kWaiting;
    for (int i = 0;
         i < 1000 && result != ComponentTextCache::RowReclaim::kReady; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      result = cache.ReclaimRows(next, true, enough);
    }
    assert(result == ComponentTextCache::RowReclaim::kReady);
    running->Invalidate();
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=live_frontier_captured reason=row_capacity slot=1 "
                  "tokens=100") != std::string::npos);
  assert(log.find("persistence_incomplete") == std::string::npos);
}
void RowReclaimSkipsSlotsQueuedWritesRead() {
  // A disk job reads rows a live slot lent it (observed rows) and is stopped
  // mid-write. Reclaim must not reset that slot, which would wait for the
  // write on the scheduler thread or fail it, but report waiting; once the
  // job has ended the slot is reset and the checkpoint has published.
  const TemporaryDirectory temp("gufo-component-reclaim-observed");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(6144);
  std::iota(prompt.begin(), prompt.end(), 10);
  const std::vector<TextRunnerToken> next(12, 5);
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    auto runner = std::make_shared<Runner>();
    runner->rows_per_chunk = 1024;
    runner->stable_appends = true;
    ComponentTextCache cache(runner, 1, disk);
    std::atomic<int> reads{};
    std::binary_semaphore entered{0}, release{0};
    runner->background_stream = [&] {
      if (++reads == 3) {
        entered.release();
        release.acquire();
      }
    };
    {
      auto lease = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       prompt));
      (void)lease->PublishSnapshot(prompt, lease->Capture(), false);
      assert(lease->Metrics().disk_queued_bytes > 0);
      assert(entered.try_acquire_for(std::chrono::seconds(10)));
      (void)lease->Commit({}, {}, prompt);
    }
    const auto resets = runner->adapter->Invalidations();
    const auto enough = [&] {
      return runner->adapter->Invalidations() > resets;
    };
    assert(cache.ReclaimRows(next, true, enough) ==
           ComponentTextCache::RowReclaim::kWaiting);
    assert(runner->adapter->Invalidations() == resets);
    release.release();
    auto result = ComponentTextCache::RowReclaim::kWaiting;
    for (int i = 0;
         i < 1000 && result != ComponentTextCache::RowReclaim::kReady; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      result = cache.ReclaimRows(next, true, enough);
    }
    assert(result == ComponentTextCache::RowReclaim::kReady);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=published tokens=6144") != std::string::npos);
  assert(log.find("persistence_incomplete") == std::string::npos);
}
void FirstFollowerRestoresTheSystemPromptCheckpoint() {
  // The leader keeps a checkpoint where its leading system messages end, so
  // the first follower under the same system prompt restores exactly that
  // point, also when checkpoints copy their rows. Without it the follower
  // starts cold (no tail checkpoints here).
  std::vector<TextRunnerToken> leader_prompt(2100);
  std::iota(leader_prompt.begin(), leader_prompt.end(), 10);
  auto follower_prompt = leader_prompt;
  std::iota(follower_prompt.begin() + 1500, follower_prompt.end(), 20000);
  TextRunnerToken expected{};
  {
    auto runner = std::make_shared<Runner>();
    TextRunnerPool pool(runner, 1);
    auto cold = pool.Acquire(follower_prompt, {}, {}, {}, false);
    Prefill(cold);
    expected = Generate(cold);
    cold.Invalidate();
  }
  // A system prompt under the shared-prefix minimum (128) is not worth a
  // checkpoint. The follower restores it from disk.
  for (const std::size_t system : {0, 100, 1500})
    for (const bool retain : {false, true}) {
      const TemporaryDirectory temp("gufo-component-system-prompt");
      auto runner = std::make_shared<Runner>();
      runner->retain_rows = retain;
      TextRunnerPool pool(
          runner, 1,
          TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                     .capacity_bytes = 1 << 24});
      auto leader =
          pool.Acquire(leader_prompt, {}, {}, {}, true, 0, true, system);
      Prefill(leader);
      (void)Generate(leader);
      (void)leader.Commit();
      if (system >= 128)
        assert(WaitCached(pool, follower_prompt, system));
      auto follower =
          pool.Acquire(follower_prompt, {}, {}, {}, true, 0, true, system);
      assert(follower.cached_prompt_tokens() == (system >= 128 ? system : 0));
      Prefill(follower);
      assert(Generate(follower) == expected);
      follower.Invalidate();
    }
}
void FailedWriteBackKeepsTheLiveFrontier() {
  // An idle write-back that fails leaves the live frontier in its slot for
  // the next turn, and does not count it as covered: a later attempt waits
  // until it grows (idle passes) but shutdown tries it again.
  const TemporaryDirectory temp("gufo-component-write-back-failure");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto runner = std::make_shared<Runner>();
  {
    // The cache (and its disk writer) ends before the directory is removed.
    ComponentTextCache cache(runner, 2, disk);
    {
      auto lease = cache.Acquire(conversation, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, conversation, conversation);
      (void)lease->Commit({}, {}, conversation);
    }
    const auto invalidations = runner->adapter->Invalidations();
    runner->adapter->FailNextTransfer();
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
    assert(runner->adapter->Invalidations() == invalidations);
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    assert(cache.WriteBackIdle(std::chrono::milliseconds(1)) == 0);
    // Shutdown ignores the idle backoff.
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    auto next = conversation;
    next.push_back(7);
    {
      auto lease = cache.Acquire(next, {}, {}, true, 0, true);
      assert(lease->cached_tokens() == conversation.size() &&
             lease->Metrics().reuse == "live");
      lease->Invalidate();
    }
  }
  std::filesystem::remove_all(directory);
}
void ScatteredRowsWriteBackChunkByChunk() {
  // Completed rows the adapter cannot lend as one view (rows spread over
  // device blocks) are lent chunk by chunk, not staged in RAM, and restore
  // after a restart.
  const TemporaryDirectory temp("gufo-component-scattered-write-back");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  {
    auto runner = std::make_shared<Runner>();
    ComponentTextCache cache(runner, 1, disk);
    runner->adapter->LimitBorrowedRows(runner->rows_per_chunk);
    {
      auto lease = cache.Acquire(conversation, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, conversation, conversation);
      (void)lease->Commit({}, {}, conversation);
    }
    const auto copied = runner->adapter->CopiedOutRows();
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    assert(runner->adapter->CopiedOutRows() == copied);
  }
  auto runner = std::make_shared<Runner>();
  {
    ComponentTextCache cache(runner, 1, disk);
    auto next = conversation;
    next.push_back(7);
    auto lease = cache.Acquire(next, {}, {}, true, 0, true);
    assert(lease->cached_tokens() == conversation.size() &&
           lease->restored_from_disk());
    lease->Invalidate();
  }
  std::filesystem::remove_all(directory);
}
void QueuedWriteBackFailureUncoversTheFrontier() {
  // A write-back that is queued and then fails no longer covers the
  // frontier, however soon it fails: shutdown writes it again.
  const TemporaryDirectory temp("gufo-component-write-back-late-failure");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1};
  std::vector<TextRunnerToken> conversation(100);
  std::iota(conversation.begin(), conversation.end(), 10);
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 1, disk);
  {
    auto lease = cache.Acquire(conversation, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, conversation, conversation);
    (void)lease->Commit({}, {}, conversation);
  }
  assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
  bool retried = false;
  for (int i = 0; i < 200 && !retried; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    retried = cache.WriteBackIdle(std::chrono::milliseconds(0)) == 1;
  }
  assert(retried);
  std::filesystem::remove_all(directory);
}
void RowReclaimWritesRetainedFrontiersToDisk() {
  // Retained device rows (a shared KV pool): an uncovered live frontier reset
  // for rows is not kept as a RAM checkpoint, which would hold the rows the
  // reset returns. With a disk cache it is copied to host memory and written
  // to disk alone, and restores byte for byte after a restart.
  const TemporaryDirectory temp("gufo-component-row-reclaim-disk");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> other(100);
  std::iota(other.begin(), other.end(), 3000);
  std::uint64_t hash{};
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  {
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = true;
    ComponentTextCache cache(runner, 1, disk);
    {
      auto lease = cache.Acquire(other, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(lease->state());
      runner->adapter->Append(state.slot, other, other);
      hash = runner->adapter->RecurrentHash(state.slot);
      (void)lease->Commit({}, {}, other);
    }
    const auto chunks = runner->adapter->RetainedChunks();
    const auto resets = runner->adapter->Invalidations();
    const std::vector<TextRunnerToken> next(12, 5);
    assert(cache.ReclaimRows(next, true, [&] {
      return runner->adapter->Invalidations() > resets;
    }) == ComponentTextCache::RowReclaim::kReady);
    assert(runner->adapter->RetainedChunks() == chunks);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=live_frontier_captured reason=row_capacity") !=
         std::string::npos);
  assert(log.find("event=slot_snapshot slot=1 tokens=100") !=
         std::string::npos);
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  ComponentTextCache cache(runner, 1, disk);
  auto next = other;
  next.push_back(7);
  auto lease = cache.Acquire(next, {}, {}, true, 0, true);
  assert(lease->cached_tokens() == other.size() && lease->restored_from_disk());
  const auto& slot = dynamic_cast<State&>(lease->state()).slot;
  assert(std::ranges::equal(runner->adapter->TargetRows(slot), other));
  assert(runner->adapter->RecurrentHash(slot) == hash);
  lease->Invalidate();
}
void ConcurrentPromptEndsPublishOnce() {
  // Both requests captured the same off-step end before either submitted
  // it. Commit must recheck coverage, including a write still on the way.
  const TemporaryDirectory temp("gufo-component-duplicate-prompt-end");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<Runner>();
  WriterGate gate;
  ComponentTextCache cache(runner, 3, disk);
  std::vector<TextRunnerToken> prompt(132);
  std::iota(prompt.begin(), prompt.end(), 10);
  (void)CapturePrompt(cache, *runner, {prompt.begin(), prompt.end() - 4});
  assert(WaitWritten(cache));
  const auto capture = [&] {
    auto lease = cache.Acquire(prompt, {}, {}, false, 0, true);
    auto& state = dynamic_cast<State&>(lease->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    assert(lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(),
                                     false, SnapshotPurpose::kContinuation,
                                     prompt));
    auto snapshot = lease->Capture();
    assert(snapshot);
    return std::pair{std::move(lease), std::move(snapshot)};
  };
  auto [a, first] = capture();
  auto [b, second] = capture();
  runner->background_stream = gate.Hook();
  (void)a->PublishSnapshot(prompt, std::move(first), false);
  assert(a->Metrics().disk_queued_bytes > 0);
  assert(gate.entered.try_acquire_for(std::chrono::seconds(5)));
  (void)b->PublishSnapshot(prompt, std::move(second), false);
  assert(b->Metrics().disk_queued_bytes == 0);
  gate.release.release();
  assert(WaitWritten(cache));
  assert(cache.CachedPrefixTokens(prompt, nullptr) == prompt.size());
}
void SiblingDoesNotAdoptAnotherExecutionsCheckpoint() {
  // A and B fork from one prompt checkpoint (one lineage) and prefill the
  // same 60 tokens past it, each in its own slot. A's checkpoint at 160
  // reaches disk; B computed its own rows, so B's write-back writes them
  // rather than reusing A's chunk files.
  const TemporaryDirectory temp("gufo-component-sibling-chunks");
  const std::filesystem::path directory = temp.path();
  const TextRunnerDiskCacheOptions disk{.directory = directory.string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 0};
  const auto files = [&] {
    std::size_t n = 0;
    for (const auto& f :
         std::filesystem::recursive_directory_iterator(directory))
      n += f.is_regular_file();
    return n;
  };
  auto runner = std::make_shared<Runner>();
  ComponentTextCache cache(runner, 3, disk);
  const std::vector<TextRunnerToken> side(12, 5);
  const auto wait = [&](std::uint64_t target) {
    std::uint64_t completed = 0;
    for (int i = 0; i < 500 && completed < target; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      auto peek = cache.Acquire(side, {}, {}, true, 0, true);
      completed = peek->Metrics().persistence->completed;
      (void)peek->Commit({}, {}, {});
    }
    assert(completed == target);
  };
  std::vector<TextRunnerToken> b(200);
  std::iota(b.begin(), b.end(), 10);
  const std::vector<TextRunnerToken> head(b.begin(), b.begin() + 100),
      a(b.begin(), b.begin() + 160);
  (void)CapturePrompt(cache, *runner, head);
  wait(1);
  const auto before = files();
  auto first = cache.Acquire(a, {}, {}, true, 0, true);
  assert(first->cached_tokens() == head.size());
  auto second = cache.Acquire(b, {}, {}, true, 0, true);
  assert(second->cached_tokens() == head.size());
  {
    auto& state = dynamic_cast<State&>(first->state());
    const auto tail = std::span(a).subspan(head.size());
    runner->adapter->Append(state.slot, tail, tail);
    assert(first->TryReserveSnapshot(first->CaptureBytes(), a.size(), false,
                                     SnapshotPurpose::kContinuation, {}));
    (void)first->Commit(a, first->Capture(), a);
  }
  {
    auto& state = dynamic_cast<State&>(second->state());
    const auto tail = std::span(b).subspan(head.size());
    runner->adapter->Append(state.slot, tail, tail);
    (void)second->Commit({}, {}, b);
  }
  wait(2);
  const auto sibling = files() - before;
  assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) >= 1);
  wait(3);
  // B's rows past the shared prompt are its own: more files than A's 60.
  assert(files() - before - sibling > sibling);
  std::filesystem::remove_all(directory);
}
// A test case named by its call.
#define CASE(call) \
  std::pair<std::string, std::function<void()>>(#call, [] { call; })
// A chat turn of a conversation whose client drops the generated reply when
// it sends the history back (dropped or discarded reasoning): the previous
// prompt through its stable boundary, the reply as the client renders it,
// a user turn and the assistant opening after the new stable boundary.
struct DroppingChat {
  static constexpr std::size_t kOpening = 8;
  std::vector<TextRunnerToken> prompt;
  std::size_t stable{};
  TextRunnerToken next{20000};
  std::vector<TextRunnerToken> Turn(std::size_t user_tokens) {
    std::vector<TextRunnerToken> turn(prompt.begin(), prompt.begin() + stable);
    if (!prompt.empty())
      for (int i = 0; i < 6; ++i)
        turn.push_back(next++);  // the rendered reply, without reasoning
    for (std::size_t i = 0; i < user_tokens; ++i)
      turn.push_back(next++);
    stable = turn.size();
    for (std::size_t i = 0; i < kOpening; ++i)
      turn.push_back(900 + static_cast<TextRunnerToken>(i));
    prompt = turn;
    return turn;
  }
};
TextRunnerPool::Request ChatTurn(TextRunnerPool& pool,
                                 const DroppingChat& chat) {
  return pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {}, true,
                      chat.stable);
}
void DroppedReplyRewindsToTheStableBoundary() {
  // The client re-renders each reply, so every prompt diverges inside the
  // slot's generated tokens. Turns well within the disk step still reuse the
  // previous prompt through its stable boundary, from the slot's rewind
  // point (no disk restore), and the output equals a cold prefill's.
  const TemporaryDirectory temp("gufo-component-rewind-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 4096};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  TextRunnerPool pool(runner, 2, disk);
  DroppingChat chat;
  chat.Turn(300);
  {
    auto first = ChatTurn(pool, chat);
    Prefill(first);
    for (int i = 0; i < 5; ++i)
      (void)Generate(first);
    (void)first.Commit();
  }
  // The first stable boundary reaches the disk (nothing precedes it), and
  // its prompt end as an off-step checkpoint (later prompt ends lie within
  // 64 tokens of their rewind points and are not written).
  assert(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  assert(WaitCached(pool, chat.prompt, chat.prompt.size()));
  for (int turn = 1; turn < 5; ++turn) {
    const auto previous_stable = chat.stable;
    chat.Turn(100);
    const auto passes = runner->pass_ends.size();
    auto request = ChatTurn(pool, chat);
    assert(request.cached_prompt_tokens() == previous_stable);
    // The first dropped reply is found from the disk; later turns rewind.
    assert(request.cache_disk_hit() == (turn == 1));
    Prefill(request);
    // Prefill stops at this turn's stable boundary for its rewind point.
    assert(std::ranges::find(runner->pass_ends.begin() + passes,
                             runner->pass_ends.end(),
                             chat.stable) != runner->pass_ends.end());
    const auto token = Generate(request);
    for (int i = 0; i < 4; ++i)
      (void)Generate(request);
    (void)request.Commit();
    auto cold = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                             false, chat.stable);
    Prefill(cold);
    assert(Generate(cold) == token);
    cold.Invalidate();
  }
  // An unchanged retry rewinds to the stable boundary of the same prompt
  // and decodes the same first token.
  auto retry = ChatTurn(pool, chat);
  assert(retry.cached_prompt_tokens() == chat.stable &&
         !retry.cache_disk_hit());
  Prefill(retry);
  const auto token = Generate(retry);
  retry.Invalidate();
  auto cold = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                           false, chat.stable);
  Prefill(cold);
  assert(Generate(cold) == token);
  cold.Invalidate();
}
// Exercise the release path with already published and still uncovered points.
void IdleRewindRelease(bool covered, bool fail_write,
                       bool refuse_submission = false) {
  const TemporaryDirectory temp("gufo-component-idle-rewind");
  const TextRunnerDiskCacheOptions disk{
      .directory = temp.path().string(),
      .capacity_bytes = 1 << 24,
      .min_checkpoint_step_tokens = covered ? 64U : 4096U};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  TextRunnerPool pool(runner, 2, disk);
  DroppingChat chat;
  const auto turn = [&] {
    auto request = ChatTurn(pool, chat);
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(pool));
  };
  chat.Turn(300);
  turn();
  chat.Turn(100);
  turn();
  assert(pool.ReleaseIdleRewinds(std::chrono::hours(1)) == 0);
  if (!covered) {
    if (refuse_submission) {
      // Metadata reservation fails before anything reaches the writer. The
      // same idle period must still be able to submit on the next sweep.
      runner->ledger->FailAfter(cache::LedgerStep::kReserve, 0);
      assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
      runner->ledger->ClearFaults();
      assert(!pool.HostWritesPending());
    }
    WriterGate gate;
    runner->background_stream = [hook = gate.Hook(), fail_write]() mutable {
      hook();
      if (std::exchange(fail_write, false))
        throw std::runtime_error("injected rewind write failure");
    };
    assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
    assert(gate.entered.try_acquire_for(std::chrono::seconds(10)));
    // No active request: the writer alone keeps the point alive.
    assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
    gate.release.release();
    assert(WaitWritten(pool));
    runner->background_stream = {};
    if (fail_write) {
      // Failure consumes this turn's idle attempt. Neither maintenance
      // path may enqueue it again, even though the writer is healthy now.
      for (int i = 0; i < 10; ++i) {
        assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
        assert(pool.WriteBackIdle(std::chrono::milliseconds(1)) == 0);
        assert(!pool.HostWritesPending());
      }
      // A new committed turn permits one more idle attempt.
      turn();
      assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
      assert(WaitWritten(pool));
    }
  }
  assert(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  {
    auto active = pool.Acquire(std::vector<TextRunnerToken>(32, 777));
    assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
    active.Invalidate();
  }
  const auto invalidations = runner->adapter->Invalidations();
  assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 1);
  assert(runner->adapter->Invalidations() == invalidations);
  assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  const auto boundary = chat.stable;
  chat.Turn(100);
  auto next = ChatTurn(pool, chat);
  assert(next.cache_disk_hit() && next.cached_prompt_tokens() == boundary);
  Prefill(next);
  std::vector<TextRunnerToken> expected;
  for (int i = 0; i < 5; ++i)
    expected.push_back(Generate(next));
  next.Invalidate();
  auto cold = pool.Acquire(chat.prompt, {}, {}, {}, false, chat.stable);
  Prefill(cold);
  for (const auto token : expected)
    assert(Generate(cold) == token);
  cold.Invalidate();
}

void ShutdownRetriesFailedIdleRewind() {
  const TemporaryDirectory temp("gufo-component-rewind-shutdown-retry");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 4096};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  auto pool = std::make_unique<TextRunnerPool>(runner, 1, disk);
  DroppingChat chat;
  for (int turn = 0; turn < 2; ++turn) {
    chat.Turn(turn == 0 ? 300 : 100);
    auto request = ChatTurn(*pool, chat);
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(*pool));
  }
  std::atomic<bool> failed{false};
  runner->background_stream = [&] {
    failed = true;
    throw std::runtime_error("injected idle write failure");
  };
  assert(pool->ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  assert(WaitWritten(*pool));
  assert(failed);
  runner->background_stream = {};
  assert(pool->ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  assert(!pool->HostWritesPending());
  pool.reset();  // Shutdown retries the consumed idle attempt and drains it.

  auto restarted_runner = std::make_shared<Runner>();
  TextRunnerPool restarted(restarted_runner, 1, disk);
  auto request = ChatTurn(restarted, chat);
  assert(request.cache_disk_hit());
  assert(request.cached_prompt_tokens() == chat.stable);
  request.Invalidate();
}

void ReleasedRewindDoesNotWriteDeadFrontier(bool cold_turn) {
  const TemporaryDirectory temp("gufo-component-released-frontier");
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  auto pool = std::make_unique<TextRunnerPool>(
      runner, 1,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 24,
                                 .min_checkpoint_step_tokens = 4096});
  DroppingChat chat;
  for (int turn = 0; turn < 2; ++turn) {
    chat.Turn(turn == 0 ? 300 : 100);
    auto request = ChatTurn(*pool, chat);
    Prefill(request);
    // The dead reply exceeds the uncovered-frontier threshold.
    for (int i = 0; i < 100; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(*pool));
  }
  assert(pool->ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  assert(WaitWritten(*pool));
  assert(pool->ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 1);

  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  assert(pool->WriteBackIdle(std::chrono::milliseconds(0)) == 0);
  assert(!pool->HostWritesPending());
  if (cold_turn) {
    const std::vector<TextRunnerToken> other(100, 777);
    // SlotReady delegates to PrepareAdmission; no held write may delay it.
    assert(pool->SlotReady(other));
    assert(!pool->HostWritesPending());
    auto request = pool->Acquire(other, {}, {}, {}, false, 0, true, 0, false);
    assert(request.cached_prompt_tokens() == 0);
    assert(!pool->HostWritesPending());
    request.Invalidate();
  }
  pool.reset();  // Also exercise shutdown without a cold reassignment.
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=rewind_persisted") == std::string::npos);
  assert(log.find("event=live_frontier_") == std::string::npos);
}

void RefusedIdleRewindWriteBacksOff() {
  // A full persistence queue refuses an idle rewind write. Maintenance runs
  // every few seconds, so the refusal is not retried before the back-off
  // (it was, every pass, for an hour in production); shutdown ignores it.
  const TemporaryDirectory temp("gufo-component-rewind-backoff");
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->rows_per_chunk = 64;
  TextRunnerPool pool(
      runner, 1,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 26,
                                 .min_checkpoint_step_tokens = 4096});
  DroppingChat chat;
  const auto turn = [&](std::size_t user_tokens) {
    chat.Turn(user_tokens);
    auto request = ChatTurn(pool, chat);
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  };
  turn(300);
  assert(WaitWritten(pool));
  turn(100);
  assert(WaitWritten(pool));
  // Eight kept rewind jobs fill the queue behind the gated writer. The gate
  // holds the first background transfer: the first idle write's.
  WriterGate gate;
  runner->background_stream = gate.Hook();
  assert(pool.WriteBackIdle(std::chrono::milliseconds(1)) == 1);
  gate.entered.acquire();
  for (int i = 0; i < 7; ++i) {
    turn(100);
    assert(pool.WriteBackIdle(std::chrono::milliseconds(1)) == 1);
  }
  turn(100);
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::ostringstream output;
  auto* previous_sink = std::clog.rdbuf(output.rdbuf());
  assert(pool.WriteBackIdle(std::chrono::milliseconds(1)) == 0);
  gate.release.release();
  assert(WaitWritten(pool));
  runner->background_stream = {};
  // The queue is empty now, but the refused point waits out its back-off.
  assert(pool.WriteBackIdle(std::chrono::milliseconds(1)) == 0);
  assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  assert(!pool.HostWritesPending());
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=rewind_persist_deferred reason=idle") !=
         std::string::npos);
  assert(log.find("event=rewind_persisted") == std::string::npos);
  // Shutdown bypasses the back-off, and the refusal left the idle allowance.
  assert(pool.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
  assert(WaitWritten(pool));
  auto next = chat;
  next.Turn(10);
  auto request = ChatTurn(pool, next);
  assert(request.cached_prompt_tokens() == chat.stable);
  request.Invalidate();
}

void SchedulerReleasesIdleRewind(bool queued) {
  const TemporaryDirectory temp("gufo-component-scheduler-rewind");
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->snapshot_idle = std::chrono::milliseconds(20);
  auto pool = std::make_shared<TextRunnerPool>(
      runner, 1,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 24,
                                 .min_checkpoint_step_tokens = 4096});
  const auto staged = runner->staging_live->load();
  DroppingChat chat;
  for (int i = 0; i < 2; ++i) {
    chat.Turn(i == 0 ? 300 : 100);
    auto request = ChatTurn(*pool, chat);
    Prefill(request);
    for (int j = 0; j < 5; ++j)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(*pool));
  }
  assert(runner->staging_live->load() > staged);
  const auto boundary = chat.stable;
  TextSchedulerPolicy policy{
      .device_probe_interval = std::chrono::milliseconds(5),
      .idle_write_back_delay = std::chrono::milliseconds(10),
      .idle_rewind_release_delay = std::chrono::milliseconds(30)};
  TextGenerationScheduler scheduler(pool, {}, policy);
  std::binary_semaphore entered{0}, release{0};
  std::future<void> task;
  if (queued) {
    task = scheduler.RunWhenIdle([&] {
      entered.release();
      release.acquire();
    });
    assert(entered.try_acquire_for(std::chrono::seconds(10)));
  } else {
    // Publication alone keeps the point's arenas. Wait for release and
    // idle trim, observing the allocator's atomic count without a request.
    assert(WaitForStaging(*runner, staged));
  }
  chat.Turn(100);
  TextRequestMetadata metadata;
  metadata.cache_prefix_tokens = chat.stable;
  auto next = scheduler.Submit(chat.prompt, 2, 0.0F, {}, false, metadata);
  if (queued) {
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    release.release();
    task.get();
  }
  const auto result = next.Wait();
  assert(result.cached_prompt_tokens == boundary);
  assert(result.cache_disk_hit == !queued);
}

void FailedRewindFallsBackAndStaysExact() {
  // A rewind whose restore fails resets the slot and serves the request
  // from disk or cold; the output still equals a cold prefill's.
  const TemporaryDirectory temp("gufo-component-rewind-fail-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 4096};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  TextRunnerPool pool(runner, 1, disk);
  DroppingChat chat;
  chat.Turn(300);
  for (int turn = 0; turn < 2; ++turn) {
    if (turn)
      chat.Turn(100);
    auto request = ChatTurn(pool, chat);
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
  }
  assert(WaitWritten(pool));
  const auto first_stable = 300;
  chat.Turn(100);
  runner->adapter->FailNextTransfer();
  auto request = ChatTurn(pool, chat);
  // Without the failure this turn rewinds to the previous stable boundary
  // (406 tokens); the failed restore falls back to the disk checkpoint.
  assert(request.cache_disk_hit() &&
         request.cached_prompt_tokens() == std::size_t{first_stable});
  Prefill(request);
  const auto token = Generate(request);
  request.Invalidate();
  auto cold = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                           false, chat.stable);
  Prefill(cold);
  assert(Generate(cold) == token);
}
void RewindArenasAreChargedWhole() {
  // Rewind points are charged for the whole snapshot arenas they occupy:
  // with room for one point's arenas, a second conversation's point (a few
  // KiB of payload) is refused, and that capture goes to disk as it would
  // without rewind points. The first conversation still rewinds in place.
  const TemporaryDirectory temp("gufo-component-rewind-arena-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  // Room for one point (~0.5 MiB of page-aligned 64 KiB arenas), not two.
  runner->snapshot_bytes = 4 * (700 << 10);
  TextRunnerPool pool(runner, 2, disk);
  DroppingChat a, b;
  b.next = 40000;
  a.Turn(300);
  b.Turn(300);
  // Different systems: give b its own head so the chats share nothing.
  for (auto& token : b.prompt)
    if (token < 900)
      token += 50000;
  const auto turn = [&](DroppingChat& chat) {
    auto request = ChatTurn(pool, chat);
    const auto cached = request.cached_prompt_tokens();
    const bool disk_hit = request.cache_disk_hit();
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(pool));
    return std::pair(cached, disk_hit);
  };
  (void)turn(a);
  (void)turn(b);
  a.Turn(100);
  (void)turn(a);  // keeps a's point: one arena
  b.Turn(100);
  (void)turn(b);  // b's point is refused: its boundary goes to disk
  const auto a_stable = a.stable, b_stable = b.stable;
  a.Turn(100);
  const auto [a_cached, a_disk] = turn(a);
  assert(a_cached == a_stable && !a_disk);
  b.Turn(100);
  const auto [b_cached, b_disk] = turn(b);
  assert(b_cached == b_stable && b_disk);
}
void RefusedReplacementKeepsTheOlderPoint() {
  // With the default disk step every boundary here is within the step, so
  // only rewind points keep them. When the arenas cannot admit a slot's new
  // point, the older point stays and still serves the next turn in place
  // (from its earlier boundary), rather than an older disk checkpoint.
  const TemporaryDirectory temp("gufo-component-rewind-keep-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  // Room for a 406-token point of each chat (7 arenas each) but not for a
  // 512-token one (9 arenas) beside the other chat's.
  runner->snapshot_bytes = 4 * (960 << 10);
  TextRunnerPool pool(runner, 2, disk);
  DroppingChat a, b;
  b.next = 40000;
  a.Turn(300);
  b.Turn(300);
  for (auto& token : b.prompt)
    if (token < 900)
      token += 50000;
  const auto turn = [&](DroppingChat& chat) {
    auto request = ChatTurn(pool, chat);
    const auto cached = request.cached_prompt_tokens();
    const bool disk_hit = request.cache_disk_hit();
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(pool));
    return std::pair(cached, disk_hit);
  };
  (void)turn(a);
  (void)turn(b);
  a.Turn(100);
  (void)turn(a);
  const auto a_first = a.stable;
  b.Turn(100);
  (void)turn(b);
  a.Turn(100);
  const auto [rewound, rewound_disk] = turn(a);  // its new point is refused
  assert(rewound == a_first && !rewound_disk);
  a.Turn(100);
  const auto [cached, disk_hit] = turn(a);
  assert(cached == a_first && !disk_hit);
  // A refused replacement leaves a point far behind the current stable
  // boundary. Idle cleanup must publish and release that older point too.
  assert(a.stable > a_first + 64);
  assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  assert(WaitWritten(pool));
  assert(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 2);
}
void QueuedWriteKeepsTheOlderPointsArenasCharged() {
  // A replacement is credited only with arenas dropping the older point
  // returns. While a queued disk write still reads them, the 9-arena
  // replacement does not fit beside the 7-arena older point, so it is
  // refused and the older point keeps serving.
  const TemporaryDirectory temp("gufo-component-rewind-queued-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->snapshot_bytes = 4 * (768 << 10);  // twelve 64 KiB arenas
  TextRunnerPool pool(runner, 2, disk);
  DroppingChat chat;
  chat.Turn(300);
  const auto turn = [&] {
    auto request = ChatTurn(pool, chat);
    const auto cached = request.cached_prompt_tokens();
    const bool disk_hit = request.cache_disk_hit();
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    return std::pair(cached, disk_hit);
  };
  (void)turn();
  assert(WaitWritten(pool));
  // The writer yields (up to its limit, far beyond this test) while a peer
  // request runs: the point's disk write stays queued.
  std::vector<TextRunnerToken> other(64);
  std::iota(other.begin(), other.end(), 70000);
  auto peer = pool.Acquire(other);
  chat.Turn(100);
  (void)turn();  // a 7-arena point, also queued for the disk
  const auto first = chat.stable;
  chat.Turn(100);
  const auto [rewound, rewound_disk] = turn();
  assert(rewound == first && !rewound_disk);
  chat.Turn(100);
  const auto [cached, disk_hit] = turn();
  assert(cached == first && !disk_hit);
  peer.Invalidate();
}
void VerbatimReplayKeepsNoRewindPoint() {
  // A client that sends the reply back as generated continues the live
  // frontier: no stop at its stable boundary, no rewind point.
  const TemporaryDirectory temp("gufo-component-no-rewind-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 4096};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  TextRunnerPool pool(runner, 1, disk);
  std::vector<TextRunnerToken> prompt(300);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::size_t stable = prompt.size() - DroppingChat::kOpening, live = 0;
  for (int turn = 0; turn < 3; ++turn) {
    const auto passes = runner->pass_ends.size();
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, stable);
    if (turn)
      assert(request.cached_prompt_tokens() == live);
    Prefill(request);
    if (turn)
      assert(std::ranges::find(runner->pass_ends.begin() + passes,
                               runner->pass_ends.end(),
                               stable) == runner->pass_ends.end());
    for (int i = 0; i < 3; ++i)
      prompt.push_back(Generate(request));
    live = prompt.size();
    (void)request.Commit();
    for (int i = 0; i < 100; ++i)
      prompt.push_back(5000 + turn * 100 + i);
    stable = prompt.size();
    for (std::size_t i = 0; i < DroppingChat::kOpening; ++i)
      prompt.push_back(900 + static_cast<TextRunnerToken>(i));
  }
}
void ReassignedRewindPointReachesDisk() {
  // A slot reassigned to another conversation writes its rewind point to
  // disk first: the next turn restores that boundary from disk.
  const TemporaryDirectory temp("gufo-component-rewind-disk-test");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 4096};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  TextRunnerPool pool(runner, 1, disk);
  DroppingChat chat;
  chat.Turn(300);
  for (int turn = 0; turn < 2; ++turn) {
    if (turn)
      chat.Turn(100);
    auto request = ChatTurn(pool, chat);
    Prefill(request);
    for (int i = 0; i < 5; ++i)
      (void)Generate(request);
    (void)request.Commit();
    assert(WaitWritten(pool));
  }
  const auto rewind = chat.stable;
  {
    std::vector<TextRunnerToken> other(200);
    std::iota(other.begin(), other.end(), 70000);
    auto request = pool.Acquire(other);
    Prefill(request);
    (void)Generate(request);
    (void)request.Commit();
  }
  chat.Turn(100);
  assert(WaitCached(pool, std::span(chat.prompt).first(rewind), rewind));
  auto request = ChatTurn(pool, chat);
  assert(request.cache_disk_hit() && request.cached_prompt_tokens() == rewind);
  Prefill(request);
  const auto token = Generate(request);
  request.Invalidate();
  auto cold = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                           false, chat.stable);
  Prefill(cold);
  assert(Generate(cold) == token);
}
void PendingStableBoundaryLetsARetryContinueTheLiveFrontier() {
  // A prompt answered with one token leaves the live frontier at the prompt
  // end, past the stable boundary. A live frontier attests no fallback, but
  // the stable boundary's capture queued for the disk does: an immediate
  // identical retry continues the frontier (no prefill) while that write is
  // still held back, instead of prefilling the whole prompt again.
  struct Gate {
    std::atomic<bool> first{false};
    std::binary_semaphore entered{0}, release{0};
  };
  // Holds the disk writer on its first row read (only the writer reads
  // observed rows), as ShortReplayRestoresTheQueuedWrite does.
  struct GatedRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->first.exchange(true)) {
              gate->entered.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-pending-fallback");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<GatedRunner>();
  auto& gate = *runner->gate;
  TextRunnerPool pool(runner, 1, disk);
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  constexpr std::size_t kStable = 184;
  auto first =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, kStable);
  Prefill(first);
  const auto token = first.SelectNext().token;
  (void)first.Commit();
  assert(gate.entered.try_acquire_for(std::chrono::seconds(5)));
  assert(pool.HostWritesPending());
  assert(pool.CachedPrefixTokens(std::span(prompt).first(kStable), nullptr) ==
         0);
  auto retry =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, kStable);
  assert(retry.cached_prompt_tokens() == prompt.size());
  assert(!retry.cache_disk_hit());
  assert(retry.prefill_complete());
  assert(retry.SelectNext().token == token);
  // Resetting the slot hosts the rows the held writer reads: release it.
  gate.release.release();
  retry.Invalidate();
  assert(WaitWritten(pool));
}
void HeldPromptEndServesAnImmediateRetry() {
  // Without a disk cache the complete prompt is kept in host memory after
  // its first token (the held prompt end): an unchanged retry restores it in
  // place, both right after a one-token answer (the frontier is past the
  // stable boundary) and after a longer answer (the recurrent frontier
  // cannot rewind). Prefill is not split for it. Its room set to zero keeps
  // the earlier behaviour: a cold prefill. The prompt has no earlier stable
  // boundary (one would be its rewind point instead: StableRewind).
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  constexpr std::size_t kStable = 192;
  for (const bool hold : {true, false}) {
    auto runner = std::make_shared<Runner>();
    if (!hold)
      runner->held_bytes = 0;
    TextRunnerPool pool(runner, 1);
    const auto acquire = [&] {
      return pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true,
                          kStable);
    };
    auto first = acquire();
    const auto step = first.Prefill(1024);
    assert(step.decode_ready);
    // One pass to the prompt end: no stop at the stable boundary.
    assert(runner->pass_ends == std::vector<std::size_t>{prompt.size()});
    const auto token = first.SelectNext().token;
    (void)first.Commit();
    // Served whole: from the held prompt end, or else from the live
    // frontier, which a one-token answer leaves at the prompt end.
    auto retry = acquire();
    assert(retry.cached_prompt_tokens() == prompt.size());
    assert(!retry.cache_disk_hit());
    Prefill(retry);
    assert(Generate(retry) == token);
    for (int i = 0; i < 4; ++i)
      (void)Generate(retry);
    (void)retry.Commit();
    // The frontier now holds a five-token answer; the prompt end stays.
    auto again = acquire();
    assert(again.cached_prompt_tokens() == (hold ? prompt.size() : 0));
    Prefill(again);
    assert(Generate(again) == token);
    again.Invalidate();
    // A reset slot keeps no held prompt end.
    auto after_reset = acquire();
    assert(after_reset.cached_prompt_tokens() == 0);
    after_reset.Invalidate();
  }
}
void HeldPromptEndsAreBoundedAndEvicted() {
  // Held prompt ends share held_capture_bytes. Each here takes one 1 MiB
  // snapshot arena and the room holds two: the third conversation's evicts
  // the least recently used idle slot's (the first), whose retry prefills
  // cold, while the other two still restore in place.
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  {
    auto runner = std::make_shared<Runner>();
    runner->snapshot_arena_bytes = 1 << 20;
    runner->held_bytes = (5 << 20) / 2;
    // No rewind room: the stable boundary (StableRewind) is refused, so
    // each conversation keeps its held prompt end.
    runner->snapshot_bytes = 1;
    TextRunnerPool pool(runner, 3);
    std::vector<std::vector<TextRunnerToken>> prompts(3);
    std::vector<TextRunnerToken> tokens;
    for (std::size_t c = 0; c < prompts.size(); ++c) {
      prompts[c].resize(192);
      std::iota(prompts[c].begin(), prompts[c].end(),
                static_cast<TextRunnerToken>(10 + 10000 * c));
      auto request = pool.Acquire(prompts[c], sampling::SamplingConfig{}, {},
                                  {}, true, 184);
      Prefill(request);
      tokens.push_back(request.SelectNext().token);
      (void)request.Commit();
    }
    const auto retry = [&](std::size_t c) {
      auto request = pool.Acquire(prompts[c], sampling::SamplingConfig{}, {},
                                  {}, true, 184);
      const auto cached = request.cached_prompt_tokens();
      Prefill(request);
      assert(request.SelectNext().token == tokens[c]);
      (void)request.Commit();
      return cached;
    };
    assert(retry(2) == 192);
    assert(retry(1) == 192);
    assert(retry(0) == 0);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=held_evicted slot=1 tokens=192") != std::string::npos);
}
// Capture a complete prompt as a held prompt end.
void HoldPromptEnd(ComponentTextCache& cache, Runner& runner,
                   const std::vector<TextRunnerToken>& prompt,
                   std::shared_ptr<const TextPromptContext> context = {}) {
  auto lease = cache.Acquire(prompt, {}, std::move(context), true, 0, true);
  auto& state = dynamic_cast<State&>(lease->state());
  const auto tail = std::span(prompt).subspan(lease->cached_tokens());
  runner.adapter->Append(state.slot, tail, tail);
  std::unique_ptr<TextRunnerSnapshot> snapshot;
  if (lease->TryReserveSnapshot(lease->CaptureBytes(), prompt.size(), false,
                                SnapshotPurpose::kContinuation, prompt)) {
    try {
      snapshot = lease->Capture();
    } catch (const cache::ResourceExhausted&) {
      // Refused (no room): the request goes on uncached.
    }
  }
  (void)lease->Commit(prompt, std::move(snapshot), prompt);
}
void OverflowingArenaSizeRefusesOnlyTheCapture() {
  auto runner = std::make_shared<Runner>();
  runner->snapshot_arena_bytes = std::numeric_limits<std::size_t>::max();
  ComponentTextCache cache(runner, 1, {});
  std::vector<TextRunnerToken> prompt(192, 3);
  HoldPromptEnd(cache, *runner, prompt);
  assert(cache.HeldPromptEndBytes() == 0);
  prompt.push_back(4);
  auto follow = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(follow->cached_tokens() == 192);
}
void HeldPromptEndMemoryReturns() {
  // The arenas and retained rows of a held prompt end return when its slot
  // is reset (Invalidate, reassignment to another prompt); a busy slot's is
  // never evicted, so another slot's new one is refused instead; and a
  // prompt with other input identity (an image) is not served from it.
  // Probes pass stable boundary 60: the live frontier (the whole prompt) is
  // then not continued, so only a held prompt end serves them.
  constexpr std::size_t kStable = 60;
  std::vector<TextRunnerToken> a(64), b(64);
  std::iota(a.begin(), a.end(), 10);
  std::iota(b.begin(), b.end(), 50000);
  {
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = true;
    ComponentTextCache cache(runner, 1, {});
    HoldPromptEnd(cache, *runner, a);
    assert(cache.HeldPromptEndBytes() > 0 &&
           runner->adapter->RetainedChunks() > 0);
    {
      auto retry = cache.Acquire(a, {}, {}, true, kStable, true);
      assert(retry->cached_tokens() == a.size());
      retry->Invalidate();
    }
    assert(cache.HeldPromptEndBytes() == 0 &&
           runner->adapter->RetainedChunks() == 0);
    HoldPromptEnd(cache, *runner, a);
    assert(cache.HeldPromptEndBytes() > 0);
    {
      // Another input identity: the point is not served, and the cold
      // assignment resets the slot.
      auto image = std::make_shared<TextPromptContext>();
      image->cache_identity = {99};
      auto other = cache.Acquire(a, {}, image, true, 0, true);
      assert(other->cached_tokens() == 0);
      assert(cache.HeldPromptEndBytes() == 0 &&
             runner->adapter->RetainedChunks() == 0);
      other->Invalidate();
    }
    HoldPromptEnd(cache, *runner, a);
    {
      auto reassigned = cache.Acquire(b, {}, {}, true, 0, true);
      assert(reassigned->cached_tokens() == 0);
      assert(cache.HeldPromptEndBytes() == 0 &&
             runner->adapter->RetainedChunks() == 0);
      reassigned->Invalidate();
    }
  }
  {
    // Room for one point (one 1 MiB arena). Slot 1 is busy with a's retry
    // when b's prompt end needs room: b's is refused, a's stays.
    auto runner = std::make_shared<Runner>();
    runner->snapshot_arena_bytes = 1 << 20;
    runner->held_bytes = (3 << 20) / 2;
    ComponentTextCache cache(runner, 2, {});
    HoldPromptEnd(cache, *runner, a);
    const auto one = cache.HeldPromptEndBytes();
    assert(one > 0);
    auto busy = cache.Acquire(a, {}, {}, true, kStable, true);
    assert(busy->cached_tokens() == a.size());
    HoldPromptEnd(cache, *runner, b);
    assert(cache.HeldPromptEndBytes() == one);
    (void)busy->Commit({}, {}, a);
    auto again = cache.Acquire(a, {}, {}, true, kStable, true);
    assert(again->cached_tokens() == a.size());
    again->Invalidate();
    auto cold = cache.Acquire(b, {}, {}, true, kStable, true);
    assert(cold->cached_tokens() == 0);
    cold->Invalidate();
  }
}
void QueuedPromptEndServesARegenerate() {
  // With a disk cache and device-retained rows, the complete prompt's disk
  // write reads the slot's held prompt end. A regenerate after a longer
  // answer restores it in place, both during and after publication. Once
  // the slot is reset the same prompt must restore from disk.
  struct Gate {
    std::atomic<bool> first{false};
    std::binary_semaphore entered{0}, release{0};
  };
  struct GatedRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->first.exchange(true)) {
              gate->entered.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  const TemporaryDirectory temp("gufo-component-queued-prompt-end");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<GatedRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  auto& gate = *runner->gate;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  constexpr std::size_t kStable = 184;
  {
    TextRunnerPool pool(runner, 1, disk);
    const auto acquire = [&] {
      return pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true,
                          kStable);
    };
    auto first = acquire();
    Prefill(first);
    const auto token = Generate(first);
    for (int i = 0; i < 4; ++i)
      (void)Generate(first);
    (void)first.Commit();
    assert(gate.entered.try_acquire_for(std::chrono::seconds(5)));
    assert(pool.HostWritesPending());
    {
      auto regenerate = acquire();
      assert(regenerate.cached_prompt_tokens() == prompt.size());
      assert(!regenerate.cache_disk_hit());
      assert(Generate(regenerate) == token);
      gate.release.release();
      (void)regenerate.Commit();
    }
    assert(WaitWritten(pool));
    assert(WaitCached(pool, prompt, prompt.size()));
    auto hot = acquire();
    assert(hot.cached_prompt_tokens() == prompt.size());
    assert(!hot.cache_disk_hit());
    assert(Generate(hot) == token);
    hot.Invalidate();
    auto restored = acquire();
    assert(restored.cached_prompt_tokens() == prompt.size());
    assert(restored.cache_disk_hit());
    assert(Generate(restored) == token);
    restored.Invalidate();
    assert(runner->adapter->RetainedChunks() == 0);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  // The prompt end's job keeps the ordinary capture's queue rules (not kept
  // under pressure, as a rewind point's job is).
  const auto log = output.str();
  assert(log.find("event=held_captured") != std::string::npos);
  assert(log.find("event=rewind_persisted reason=prompt_end") !=
             std::string::npos &&
         log.find("reason=prompt_end tokens=192") != std::string::npos);
  const auto at = log.find("event=rewind_persisted reason=prompt_end");
  assert(log.find("kept=false", at) < log.find('\n', at));
}
void ConcurrentForksShareTheLeadersCheckpoint() {
  // Identical continuations of a conversation's generated frontier arrive
  // together (the C4 fork shape). The first continues the live frontier;
  // the others park on its checkpoint before the prompt end. With a disk
  // that checkpoint goes to the disk queue and the others restore it,
  // instead of prefilling the generated tokens again. Without a disk no
  // state between prefill passes is kept for another slot, so nobody parks
  // for it and the leader's prefill is not split there.
  // A queued capture can also serve its immutable retained device rows.
  for (const auto [with_disk, retain] :
       {std::pair{true, false}, std::pair{true, true},
        std::pair{false, false}}) {
    const TemporaryDirectory temp("gufo-component-concurrent-forks");
    std::optional<TextRunnerDiskCacheOptions> disk;
    if (with_disk)
      disk = TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
    auto runner = std::make_shared<Runner>();
    runner->retain_rows = retain;
    auto pool = std::make_shared<TextRunnerPool>(runner, 4, disk);
    TextGenerationScheduler scheduler(pool);
    std::vector<TextRunnerToken> root(30);
    std::iota(root.begin(), root.end(), 10);
    const auto first = scheduler.Submit(root, 8, 0.0F).Wait();
    assert(first.tokens.size() == 8);
    auto continuation = root;
    continuation.insert(continuation.end(), first.tokens.begin(),
                        first.tokens.end());
    for (TextRunnerToken token = 50000; token < 50021; ++token)
      continuation.push_back(token);
    // Hold the scheduler between steps so all four are admitted together.
    std::binary_semaphore entered(0), release(0);
    auto held = std::async(std::launch::async, [&] {
      scheduler.RunBetweenSteps([&] {
        entered.release();
        release.acquire();
      });
    });
    assert(entered.try_acquire_for(std::chrono::seconds(5)));
    runner->pass_ends.clear();
    std::vector<TextGenerationScheduler::Request> forks;
    for (int index = 0; index < 4; ++index)
      forks.push_back(scheduler.Submit(continuation, 4, 0.0F));
    release.release();
    held.get();
    std::vector<TextGenerationScheduler::Result> results;
    for (auto& fork : forks)
      results.push_back(fork.Wait());
    for (const auto& result : results)
      std::cerr << "fork disk=" << with_disk << " retain=" << retain
                << " cached=" << result.cached_prompt_tokens
                << " prefill=" << result.prefill_tokens
                << " wait_ms=" << result.shared_prefix_wait_ms << '\n';
    // The leader continues the live frontier of the generated tokens.
    const auto frontier = root.size() + first.tokens.size() - 1;
    assert(results.front().cached_prompt_tokens >= frontier);
    for (const auto& result : results)
      assert(result.tokens == results.front().tokens);
    const auto split =
        std::ranges::count(runner->pass_ends, continuation.size() - 1);
    if (with_disk) {
      // Each follower restores the shared checkpoint (or the leader's held
      // prompt end) instead of replaying the tail after the live frontier.
      for (std::size_t index = 1; index < results.size(); ++index)
        assert(results[index].cached_prompt_tokens >= continuation.size() - 1);
    } else {
      for (std::size_t index = 1; index < results.size(); ++index)
        assert(results[index].shared_prefix_wait_ms == 0.0);
      assert(split == 0);
    }
  }
}
void IdenticalPeerRestoresAHeldPromptEndIntoAnotherSlot() {
  // Two identical prompts arrive together after the first preparation (the
  // multi-ar shape): one continues the slot holding the prompt end, the
  // other restores that held prompt end (host pieces) into the second slot
  // at once, while its disk write is still queued, instead of waiting for
  // the write (an exact retry would). Both then start decoding in the same
  // step and decode the same tokens.
  struct Gate {
    std::atomic<bool> first{false};
    std::binary_semaphore entered{0}, release{0};
  };
  struct GatedRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->first.exchange(true)) {
              gate->entered.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  const TemporaryDirectory temp("gufo-component-held-elsewhere");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<GatedRunner>();
  // A retaining component (a shared KV pool, as c03's) whose rows the
  // adapter does not keep here: the held prompt end is all host pieces.
  // An adapter that retains nothing (UD-Q4) holds no prompt end on a disk.
  runner->retain_rows = true;
  runner->retained_row_first = 1 << 20;
  auto& gate = *runner->gate;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  constexpr std::size_t kStable = 184;
  bool held = false;
  {
    TextRunnerPool pool(runner, 2, disk);
    const auto acquire = [&] {
      return pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true,
                          kStable);
    };
    auto first = acquire();
    Prefill(first);
    const auto token = first.SelectNext().token;
    (void)first.Commit();
    // The stable boundary's write lends slot rows and blocks the single
    // writer at the gate, so the prompt end's (host) write stays queued.
    assert(gate.entered.try_acquire_for(std::chrono::seconds(5)));
    {
      auto peer = acquire();
      assert(peer.cached_prompt_tokens() == prompt.size());
      const auto log = output.str();
      const auto at = log.find("event=held_captured");
      held = at != std::string::npos &&
             log.substr(at, log.find('\n', at) - at).find("device_bytes=0 ") !=
                 std::string::npos;
      if (held) {
        // Nothing to wait for: the busy slot's held prompt end serves it.
        const auto pending = pool.PendingPublication(prompt, nullptr);
        assert(!pending || !pending->WorthWaiting());
        auto second = acquire();
        assert(second.cached_prompt_tokens() == prompt.size());
        assert(!second.cache_disk_hit());
        assert(Generate(second) == token);
        assert(Generate(peer) == token);
        (void)second.Commit();
      }
      gate.release.release();
      (void)peer.Commit();
    }
    assert(WaitWritten(pool));
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  assert(held);
  const auto log = output.str();
  assert(log.find("event=rewind_restored slot=2 point=held tokens=192") !=
         std::string::npos);
}
void UnpublishedPromptEndWriteKeepsItsPoint() {
  // A held prompt end on the disk whose write ends unpublished (failed here;
  // superseded under queue pressure alike) stays in memory: a regenerate
  // still restores it in place, and its retained rows return with the slot
  // (reset, reassignment, idle release).
  struct FailingRunner final : Runner {
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows = [](auto, auto,
                                         cache::Stream&) -> cache::Completion {
        throw std::runtime_error("injected publication failure");
      };
      return resources;
    }
  };
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  const TemporaryDirectory temp("gufo-component-ended-prompt-end");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<FailingRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  {
    TextRunnerPool pool(runner, 1, disk);
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 184);
    Prefill(first);
    const auto token = Generate(first);
    for (int i = 0; i < 4; ++i)
      (void)Generate(first);
    (void)first.Commit();
    assert(WaitWritten(pool));
    assert(runner->adapter->RetainedChunks() > 0);
    auto regenerate =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 184);
    assert(regenerate.cached_prompt_tokens() == prompt.size());
    assert(!regenerate.cache_disk_hit());
    assert(Generate(regenerate) == token);
    regenerate.Invalidate();
    assert(runner->adapter->RetainedChunks() == 0);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(log.find("event=held_captured") != std::string::npos);
  assert(log.find("event=persistence_incomplete") != std::string::npos);
}
void RepeatOfARetokenizedTurnRestoresItsPromptEnd() {
  // The text-cancel shape: a turn continues a frontier whose reply the
  // prompt retokenizes (ský sampled as sk + ý, sent back as ský), so it runs
  // the sampled tokens; its prompt end's disk write ends unpublished, and
  // its own answer moves the live frontier past that prompt. An identical
  // repeat, tokenized canonically again, takes the tokens the first run
  // ran (a frontier prefix) and restores that prompt end, instead of
  // restoring before the reply and prefilling another tokenization.
  static const std::map<TextRunnerToken, std::string> pieces{
      {20, "sk"}, {21, "\xC3\xBD"}, {22, "sk\xC3\xBD"}};
  struct TextRunner final : Runner {
    std::vector<TextRunnerToken> Tokenize(
        std::string_view text) const override {
      for (const auto& [token, piece] : pieces)
        if (piece == text)
          return {token};
      return {};
    }
    bool IsControlToken(TextRunnerToken) const override { return false; }
    std::string Decode(std::span<const TextRunnerToken> tokens) const override {
      std::string text;
      for (const auto token : tokens) {
        const auto found = pieces.find(token);
        text += found != pieces.end() ? found->second
                                      : "<" + std::to_string(token) + ">";
      }
      return text;
    }
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows = [](auto, auto,
                                         cache::Stream&) -> cache::Completion {
        throw std::runtime_error("injected publication failure");
      };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-retokenized-repeat");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<TextRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  using Tokens = std::vector<TextRunnerToken>;
  Tokens head(184);
  std::iota(head.begin(), head.end(), 1000);
  TextRunnerPool pool(runner, 1, disk);
  // Turn 1 left the reply "ský" as the tokens sk, ý.
  auto sampled = head;
  sampled.insert(sampled.end(), {20, 21});
  {
    auto first =
        pool.Acquire(sampled, sampling::SamplingConfig{}, {}, {}, true, 0);
    Prefill(first);
    sampled.push_back(Generate(first));
    (void)first.Commit();
  }
  assert(WaitWritten(pool));
  // Turn 2 sends the reply back as ský, then its next user turn.
  auto canonical = head;
  canonical.push_back(22);
  canonical.push_back(sampled.back());
  for (TextRunnerToken t = 3000; t < 3008; ++t)
    canonical.push_back(t);
  auto aligned = canonical;
  std::size_t stable = canonical.size() - 3;
  assert(pool.AlignToLiveFrontier(aligned, stable, 0, true));
  assert(aligned.size() == canonical.size() + 1);
  assert(stable == aligned.size() - 3);
  TextRunnerToken token{};
  {
    auto turn =
        pool.Acquire(aligned, sampling::SamplingConfig{}, {}, {}, true, stable);
    assert(turn.cached_prompt_tokens() == sampled.size());
    Prefill(turn);
    token = Generate(turn);
    for (int i = 0; i < 4; ++i)
      (void)Generate(turn);
    (void)turn.Commit();
  }
  assert(WaitWritten(pool));
  // The repeat, tokenized canonically.
  auto repeat = canonical;
  std::size_t repeat_stable = canonical.size() - 3;
  assert(pool.AlignToLiveFrontier(repeat, repeat_stable, 0, true));
  assert(repeat == aligned && repeat_stable == stable);
  auto again = pool.Acquire(repeat, sampling::SamplingConfig{}, {}, {}, true,
                            repeat_stable);
  assert(again.cached_prompt_tokens() == repeat.size());
  assert(!again.cache_disk_hit());
  assert(Generate(again) == token);
  again.Invalidate();
}
void StableBoundaryRewindServesADivergentTail() {
  // Without a disk, a chat turn keeps its stable boundary as its rewind
  // point (StableRewind), in place of the held prompt end. Its next turn
  // (an extension, served from the live frontier) keeps its own, and the
  // superseded one stays as the slot's held point (KeepSuperseded). A
  // later prompt that agrees with the first turn only through its stable
  // boundary (another assistant framing) then restores it and prefills only
  // its own tail; so does an unchanged retry of the first turn. Its rows are
  // copied when its request commits (off the first token's path). Run with
  // the default held room, and with one whose quarter is below a point's
  // arenas (a kept point is not capped per point: it was admitted whole to
  // the rewind room).
  for (const std::size_t held : {kHeldCaptureBytes, std::size_t{1} << 20}) {
    constexpr std::size_t kStable = 184;
    std::vector<TextRunnerToken> first_prompt(192);
    std::iota(first_prompt.begin(), first_prompt.end(), 10);
    std::vector<TextRunnerToken> divergent(first_prompt.begin(),
                                           first_prompt.begin() + kStable);
    for (TextRunnerToken t = 0; t < 100; ++t)
      divergent.push_back(70000 + t);
    const auto cold_token = [&](const std::vector<TextRunnerToken>& prompt) {
      TextRunnerPool pool(std::make_shared<Runner>(), 1);
      auto request =
          pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
      Prefill(request);
      const auto token = Generate(request);
      request.Invalidate();
      return token;
    };
    std::ostringstream output;
    auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
    const auto previous_level = Logger::Level();
    Logger::SetLevel(LogLevel::kInfo);
    std::size_t retry_cached = 0, divergent_cached = 0, extension_cached = 0;
    TextRunnerToken retry_token{}, divergent_token{}, first_token{};
    {
      auto runner = std::make_shared<Runner>();
      runner->held_bytes = held;
      TextRunnerPool pool(runner, 1);
      auto first = pool.Acquire(first_prompt, sampling::SamplingConfig{}, {},
                                {}, true, kStable);
      Prefill(first);
      first_token = Generate(first);
      (void)first.Commit();
      // An unchanged retry rewinds to the stable boundary.
      auto retry = pool.Acquire(first_prompt, sampling::SamplingConfig{}, {},
                                {}, true, kStable);
      retry_cached = retry.cached_prompt_tokens();
      Prefill(retry);
      retry_token = Generate(retry);
      (void)retry.Commit();
      // The next turn extends the first, from its live frontier, by more than
      // kNearbyStableTokens (its own stable boundary is captured).
      auto extension = first_prompt;
      extension.push_back(retry_token);
      for (TextRunnerToken t = 0; t < 100; ++t)
        extension.push_back(60000 + t);
      auto next = pool.Acquire(extension, sampling::SamplingConfig{}, {}, {},
                               true, extension.size() - 8);
      extension_cached = next.cached_prompt_tokens();
      Prefill(next);
      (void)Generate(next);
      (void)next.Commit();
      auto edit = pool.Acquire(divergent, sampling::SamplingConfig{}, {}, {},
                               true, divergent.size() - 8);
      divergent_cached = edit.cached_prompt_tokens();
      Prefill(edit);
      divergent_token = Generate(edit);
      (void)edit.Commit();
    }
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    const auto log = output.str();
    assert(retry_cached == kStable);
    assert(retry_token == first_token &&
           first_token == cold_token(first_prompt));
    assert(extension_cached == first_prompt.size() + 1);
    assert(divergent_cached == kStable);
    assert(divergent_token == cold_token(divergent));
    assert(log.find("event=rewind_captured slot=1 tokens=184 ") !=
           std::string::npos);
    assert(log.find("event=rewind_captured slot=1 tokens=" +
                    std::to_string(first_prompt.size() + 1 + 100 - 8) + " ") !=
           std::string::npos);
    assert(log.find("event=rewind_kept_held tokens=184 ") != std::string::npos);
    // The divergent prompt restores the kept point in place.
    assert(log.find("event=rewind_restored slot=1 point=held tokens=184 ") !=
           std::string::npos);
    assert(log.find("event=rewind_rows_copied tokens=184 ") !=
           std::string::npos);
    // One capture per turn: no held prompt end beside the rewind point.
    assert(log.find("event=held_captured") == std::string::npos);
  }
}
void StableBoundaryRewindNeedsNoDiskOnly() {
  // With a disk and whole-prompt reuse, keep the complete prompt.
  // The stable boundary goes to disk without a rewind point.
  const TemporaryDirectory temp("gufo-component-stable-rewind-disk");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  {
    TextRunnerPool pool(std::make_shared<Runner>(), 1, disk);
    auto first =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 184);
    Prefill(first);
    (void)Generate(first);
    (void)first.Commit();
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  assert(output.str().find("event=rewind_captured") == std::string::npos);
}
void QueuedWriteRestoresIntoAnotherSlotWhileTheSourceRuns(
    bool retain = false, bool allow_held = true) {
  // A request whose prompt a busy slot's queued disk write holds restores
  // that write's captured bytes into a cold slot, while the writer is held
  // inside its first read and the source slot runs on past the boundary:
  // the restored state is the captured one, never the source's newer state.
  struct Gate {
    std::atomic<bool> entered{false};
    std::binary_semaphore reading{0}, release{0};
  };
  struct HeldRunner final : Runner {
    std::shared_ptr<Gate> gate = std::make_shared<Gate>();
    std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
        cache::ResourceLedger& ledger) const override {
      auto resources = Runner::CreateComponentCacheResources(ledger);
      resources->copy_observed_rows =
          [gate = gate, copy = resources->copy_observed_rows](
              auto source, auto destination, cache::Stream& stream) {
            if (!gate->entered.exchange(true)) {
              gate->reading.release();
              gate->release.acquire();
            }
            return copy(source, destination, stream);
          };
      return resources;
    }
  };
  const TemporaryDirectory temp("gufo-component-queued-restore");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  std::vector<TextRunnerToken> prompt(150);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto runner = std::make_shared<HeldRunner>();
  runner->retain_rows = retain;
  if (retain)
    runner->retained_draft_end = 1 << 20;
  // A quarter of two arenas cannot hold the prompt end. Its ordinary disk
  // capture must serve the peer even while the writer is stalled.
  if (!allow_held)
    runner->snapshot_bytes = 2 * runner->snapshot_arena_bytes;
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  {
    ComponentTextCache cache(runner, 2, disk);
    auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(source->state());
    runner->adapter->Append(state.slot, prompt, prompt);
    const auto hash = runner->adapter->RecurrentHash(state.slot);
    assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                      false, SnapshotPurpose::kContinuation,
                                      prompt));
    (void)source->PublishSnapshot(prompt, source->Capture(), false);
    assert(runner->gate->reading.try_acquire_for(std::chrono::seconds(5)));
    // The source runs on: its state is no longer the captured one.
    const std::vector<TextRunnerToken> more{7, 8, 9};
    runner->adapter->Append(state.slot, more, more);
    assert(runner->adapter->RecurrentHash(state.slot) != hash);
    auto longer = prompt;
    longer.insert(longer.end(), {40000, 40001});
    assert(!cache.PendingPublication(longer, {}));
    auto peer = cache.Acquire(longer, {}, {}, true, 0, true);
    assert(peer->cached_tokens() == prompt.size());
    assert(!peer->restored_from_disk());
    auto& peer_state = dynamic_cast<State&>(peer->state());
    assert(&peer_state.slot != &state.slot);
    assert(runner->adapter->RecurrentHash(peer_state.slot) == hash);
    if (retain) {
      assert(runner->adapter->RetainedChunks() > 0);
      assert(std::ranges::equal(runner->adapter->TargetRows(peer_state.slot),
                                prompt));
      const auto source_hash = runner->adapter->RecurrentHash(state.slot);
      const std::vector<TextRunnerToken> branch{40000, 40001};
      runner->adapter->Append(peer_state.slot, branch, branch);
      assert(runner->adapter->RecurrentHash(state.slot) == source_hash);
      source->Invalidate();
      assert(std::ranges::equal(runner->adapter->TargetRows(peer_state.slot),
                                longer));
    }
    peer->Invalidate();
    runner->gate->release.release();
    if (!retain)
      source->Invalidate();
    assert(WaitWritten(cache));
    assert(runner->adapter->RetainedChunks() == 0);
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  assert(output.str().find("point=queued tokens=150 ") != std::string::npos);
  if (!allow_held)
    assert(output.str().find("held_refused reason=arena_budget tokens=150 ") !=
           std::string::npos);
}
void FirstCaptureReusesWarmedArenas() {
  // The cache pools a short prompt's capture arenas at startup
  // (warm_snapshot_arenas): the first held prompt end after load allocates
  // none. Without the warm-up it allocates them.
  std::vector<TextRunnerToken> prompt(3);
  std::iota(prompt.begin(), prompt.end(), 10);
  for (const bool warm : {true, false}) {
    auto runner = std::make_shared<Runner>();
    runner->warm_arenas = warm;
    ComponentTextCache cache(runner, 1, {});
    const auto before = runner->staging_live->load();
    HoldPromptEnd(cache, *runner, prompt);
    const auto after = runner->staging_live->load();
    assert(warm ? after == before : after > before);
    // The held prompt end serves a retry.
    auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(retry->cached_tokens() == prompt.size());
    retry->Invalidate();
  }
}
void IdenticalPeerRestoresABusySlotsStableRewind() {
  // Without a disk, a conversation's stable boundary is its slot's rewind
  // point instead of a held prompt end. An identical request admitted while
  // that slot is busy (continuing the same prompt) restores the point into
  // another slot and prefills only the framing after it.
  constexpr std::size_t kStable = 184;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  auto runner = std::make_shared<Runner>();
  TextRunnerPool pool(runner, 2);
  const auto acquire = [&] {
    return pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true,
                        kStable);
  };
  auto first = acquire();
  Prefill(first);
  const auto token = Generate(first);
  (void)first.Commit();
  auto busy = acquire();
  assert(busy.cached_prompt_tokens() == kStable);
  auto peer = acquire();
  assert(peer.cached_prompt_tokens() == kStable);
  assert(!peer.cache_disk_hit());
  Prefill(peer);
  assert(Generate(peer) == token);
  Prefill(busy);
  assert(Generate(busy) == token);
  peer.Invalidate();
  busy.Invalidate();
}
void IdleStableRewindIsReleasedWithoutADisk() {
  // Without a disk, an idle slot's stable-boundary rewind point returns its
  // arenas after the snapshot idle period, as a held prompt end does; a
  // conversation that rewrites its replies (drops_reply) keeps it.
  constexpr std::size_t kStable = 184;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> divergent(prompt.begin(),
                                         prompt.begin() + kStable);
  for (TextRunnerToken t = 0; t < 20; ++t)
    divergent.push_back(70000 + t);
  for (const bool rewrites : {false, true}) {
    auto runner = std::make_shared<Runner>();
    runner->snapshot_idle = std::chrono::milliseconds(0);
    TextRunnerPool pool(runner, 1);
    const auto turn = [&] {
      auto request = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                  true, kStable);
      const auto cached = request.cached_prompt_tokens();
      Prefill(request);
      for (int i = 0; i < 5; ++i)
        (void)Generate(request);
      (void)request.Commit();
      return cached;
    };
    assert(turn() == 0);
    // A regenerate: served from the point, the slot is marked.
    if (rewrites)
      assert(turn() == kStable);
    (void)pool.ReleaseIdleRewinds(std::chrono::milliseconds(0));
    auto edit = pool.Acquire(divergent, sampling::SamplingConfig{}, {}, {},
                             true, divergent.size() - 8);
    assert(edit.cached_prompt_tokens() == (rewrites ? kStable : 0));
    edit.Invalidate();
  }
}
void RetiredLentRowsFallBackFromAQueuedRestore() {
  // A queued write chosen for a restore whose lent rows are retired before
  // they are read (the cold reset of their own slot, without room for their
  // host copies) is refused: the request prefills cold, uncorrupted.
  const TemporaryDirectory temp("gufo-component-queued-retired");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22,
                                        .min_checkpoint_step_tokens = 1};
  auto refuse = std::make_shared<std::atomic<bool>>(false);
  auto runner = std::make_shared<Runner>();
  // The writer never starts: its job stays queued.
  runner->defer_idle = true;
  runner->snapshot_room = [refuse](std::size_t) { return !refuse->load(); };
  std::vector<TextRunnerToken> prompt(150);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  std::size_t cached = 1;
  {
    ComponentTextCache cache(runner, 1, disk);
    {
      auto source = cache.Acquire(prompt, {}, {}, true, 0, true);
      auto& state = dynamic_cast<State&>(source->state());
      runner->adapter->Append(state.slot, prompt, prompt);
      assert(source->TryReserveSnapshot(source->CaptureBytes(), prompt.size(),
                                        false, SnapshotPurpose::kContinuation,
                                        prompt));
      (void)source->PublishSnapshot(prompt, source->Capture(), false);
      auto live = prompt;
      live.push_back(7);
      runner->adapter->Append(state.slot, std::span(live).last(1),
                              std::span(live).last(1));
      (void)source->Commit(prompt, {}, live);
    }
    refuse->store(true);
    auto other = prompt;
    other.insert(other.end(), {40000, 40001});
    auto peer = cache.Acquire(other, {}, {}, true, 0, true);
    cached = peer->cached_tokens();
    peer->Invalidate();
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  const auto log = output.str();
  assert(cached == 0);
  assert(log.find("event=queued_restore_refused") != std::string::npos);
}
// Runs `body` with cache logs captured; returns them.
std::string CaptureCacheLog(const std::function<void()>& body) {
  std::ostringstream output;
  auto* const previous_sink = std::clog.rdbuf(output.rdbuf());
  const auto previous_level = Logger::Level();
  Logger::SetLevel(LogLevel::kInfo);
  try {
    body();
  } catch (...) {
    std::clog.rdbuf(previous_sink);
    Logger::SetLevel(previous_level);
    throw;
  }
  std::clog.rdbuf(previous_sink);
  Logger::SetLevel(previous_level);
  return output.str();
}
void DeferredRewindRowsEdgeCases() {
  // Without a disk, a stable-boundary rewind point copies its completed rows
  // when its request commits (CompleteRewindRows).
  constexpr std::size_t kStable = 184;
  std::vector<TextRunnerToken> prompt(192);
  std::iota(prompt.begin(), prompt.end(), 10);
  std::vector<TextRunnerToken> divergent(prompt.begin(),
                                         prompt.begin() + kStable);
  for (TextRunnerToken t = 0; t < 100; ++t)
    divergent.push_back(70000 + t);
  const auto acquire = [](TextRunnerPool& pool,
                          const std::vector<TextRunnerToken>& tokens,
                          std::size_t stable) {
    return pool.Acquire(tokens, sampling::SamplingConfig{}, {}, {}, true,
                        stable);
  };
  const auto edit_cached = [&](TextRunnerPool& pool) {
    auto edit = acquire(pool, divergent, divergent.size() - 8);
    const auto cached = edit.cached_prompt_tokens();
    edit.Invalidate();
    return cached;
  };
  {
    // A request that ends uncommitted (Invalidate) with rows still to copy
    // copies none and keeps no point.
    std::size_t cached = 1;
    const auto log = CaptureCacheLog([&] {
      TextRunnerPool pool(std::make_shared<Runner>(), 1);
      auto first = acquire(pool, prompt, kStable);
      Prefill(first);
      (void)Generate(first);
      first.Invalidate();
      cached = edit_cached(pool);
    });
    assert(log.find("event=rewind_captured slot=1 tokens=184 ") !=
           std::string::npos);
    assert(log.find("event=rewind_rows_copied") == std::string::npos);
    assert(cached == 0);
  }
  {
    // Rewind room for the boundary's private state and tail (one 64 KiB
    // arena) but not for its rows: the rows are admitted at the boundary
    // (CaptureRewind reserves them), so the point is refused there, before
    // any copy. Its held prompt end (captured instead) then serves the
    // unchanged second turn whole.
    std::size_t cached = 1;
    const auto log = CaptureCacheLog([&] {
      auto runner = std::make_shared<Runner>();
      runner->snapshot_bytes = std::size_t{384} << 10;
      TextRunnerPool pool(runner, 1);
      for (int turn = 0; turn < 2; ++turn) {
        auto first = acquire(pool, prompt, kStable);
        Prefill(first);
        (void)Generate(first);
        (void)first.Commit();
      }
      cached = edit_cached(pool);
    });
    std::size_t refused = 0, captured = 0;
    for (auto at = log.find("event=rewind_refused reason=arena_budget "
                            "tokens=184 ");
         at != std::string::npos;
         at = log.find("event=rewind_refused reason=arena_budget tokens=184 ",
                       at + 1))
      ++refused;
    for (auto at = log.find("event=rewind_captured slot=1 tokens=184 ");
         at != std::string::npos;
         at = log.find("event=rewind_captured slot=1 tokens=184 ", at + 1))
      ++captured;
    assert(captured == 0 && refused == 1);
    assert(log.find("event=held_captured slot=1 tokens=192 ") !=
           std::string::npos);
    assert(cached == 0);
  }
  {
    // A rewind room that holds the point copied whole (six 64 KiB arenas
    // for its 93 page-aligned pieces) but not its two copies' arenas apart
    // (one for the boundary's private state, six for its rows): the rows'
    // copy at commit is admitted, as the boundary's single copy was (MTP
    // budgets sit this close).
    std::size_t cached = 0;
    const auto log = CaptureCacheLog([&] {
      auto runner = std::make_shared<Runner>();
      runner->snapshot_bytes = std::size_t{4} * 6 * (64 << 10);
      TextRunnerPool pool(runner, 1);
      auto first = acquire(pool, prompt, kStable);
      Prefill(first);
      (void)Generate(first);
      (void)first.Commit();
      cached = edit_cached(pool);
    });
    assert(log.find("event=rewind_rows_copied tokens=184 ") !=
           std::string::npos);
    assert(log.find("event=rewind_refused") == std::string::npos);
    assert(cached == kStable);
  }
  {
    // The next turn keeps a rewind point far enough before its prompt end to
    // capture a held prompt end too: the first turn's kept point
    // (Entry::previous) survives it.
    std::size_t cached = 0;
    const auto log = CaptureCacheLog([&] {
      TextRunnerPool pool(std::make_shared<Runner>(), 1);
      auto first = acquire(pool, prompt, kStable);
      Prefill(first);
      const auto token = Generate(first);
      (void)first.Commit();
      auto extension = prompt;
      extension.push_back(token);
      for (TextRunnerToken t = 0; t < 200; ++t)
        extension.push_back(60000 + t);
      auto next = acquire(pool, extension, extension.size() - 100);
      Prefill(next);
      (void)Generate(next);
      (void)next.Commit();
      cached = edit_cached(pool);
    });
    assert(log.find("event=rewind_kept_held tokens=184 ") != std::string::npos);
    assert(log.find("event=held_captured") != std::string::npos);
    assert(cached == kStable);
  }
}
// The disk writer stalls in its first device read (off the constructing
// thread: Invalidate also copies observed rows on the caller) until the
// gate is released.
struct StallGate {
  std::atomic<bool> entered{false};
  std::binary_semaphore release{0};
};
struct StallingWriterRunner final : Runner {
  std::shared_ptr<StallGate> gate = std::make_shared<StallGate>();
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger& ledger) const override {
    auto resources = Runner::CreateComponentCacheResources(ledger);
    resources->copy_observed_rows =
        [gate = gate, foreground = std::this_thread::get_id(),
         copy = resources->copy_observed_rows](auto source, auto destination,
                                               cache::Stream& stream) {
          if (std::this_thread::get_id() != foreground &&
              !gate->entered.exchange(true))
            gate->release.acquire();
          return copy(source, destination, stream);
        };
    return resources;
  }
};
// Releases the writer once, at the latest when it goes out of scope.
struct StallRelease {
  std::shared_ptr<StallGate> gate;
  bool disarmed{false};
  void Release() {
    if (!disarmed) {
      disarmed = true;
      if (gate->entered.exchange(true))
        gate->release.release();
    }
  }
  ~StallRelease() { Release(); }
};
void IndependentWriteBackCoversReassignment() {
  // Two arenas, one active write and one queued. Both writes own their
  // rows. Even with the writer stopped, resetting all three slots needs
  // neither another snapshot nor a slot hold.
  const TemporaryDirectory temp("gufo-component-independent-write-back");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = 4096;
  runner->snapshot_bytes = 2 * runner->snapshot_arena_bytes;
  const std::vector<TextRunnerToken> a(256, 1), b(256, 2), side(12, 3);
  {
    ComponentTextCache cache(runner, 3, disk);
    StallRelease release{runner->gate};
    assert(LiveTurn(cache, *runner, a, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, b, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, b, {}, false).first == 0);
    assert(cache.WriteBackIdle(std::chrono::milliseconds(0)) == 2);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);
    std::vector<std::unique_ptr<ComponentTextCache::Lease>> leases;
    for (std::size_t i = 0; i < cache.capacity(); ++i) {
      assert(cache.PrepareAdmission(side, nullptr, false, 0));
      leases.push_back(cache.Acquire(side, {}, {}, false, 0, true));
      assert(leases.back()->cached_tokens() == 0);
    }
    release.Release();
    assert(WaitWritten(cache));
    leases.clear();
    auto peek = cache.Acquire(side, {}, {}, false, 0, true);
    assert(peek->Metrics().persistence->completed == 2);
  }
  ComponentTextCache reopened(runner, 1, disk);
  assert(reopened.CachedPrefixTokens(a, nullptr) == a.size());
  assert(reopened.CachedPrefixTokens(b, nullptr) == b.size());
}
void QueuedPrefixCoversOnlyNearbyFrontiers(bool aligned, bool retained) {
  // A learned boundary uses the last arena. The writer holds its own
  // immutable pieces. A different execution can reset within 64 tokens
  // of it, while one token further needs a new write from a held slot.
  // Borrowed rows, a different adapter and misalignment all require
  // separate writes.
  const TemporaryDirectory temp("gufo-component-queued-prefix");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 22};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = retained;
  // Both prefixes have complete chunks. Only 256 can resume prefill.
  runner->rows_per_chunk = 2;
  runner->alignment = 4;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = runner->snapshot_arena_bytes = 4096;
  const std::vector<TextRunnerToken> prefix(aligned ? 256 : 258, 1),
      near(prefix.size() + 64, 1), far(near.size() + 1, 1), side(12, 3);
  const bool covered = aligned && retained;
  auto adapter = std::make_shared<TextPromptContext>();
  adapter->cache_identity = {7};
  {
    ComponentTextCache cache(runner, 4, disk);
    StallRelease release{runner->gate};
    auto source = cache.Acquire(prefix, {}, {}, true, 0, true);
    auto& state = dynamic_cast<State&>(source->state());
    runner->adapter->Append(state.slot, prefix, prefix);
    assert(source->TryReserveSnapshot(source->CaptureBytes(), prefix.size(),
                                      false, SnapshotPurpose::kBranchPoint,
                                      prefix));
    (void)source->PublishSnapshot(prefix, source->Capture(), false);
    assert(source->Metrics().disk_queued_bytes > 0);
    assert(LiveTurn(cache, *runner, near, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, far, {}, false).first == 0);
    assert(LiveTurn(cache, *runner, near, adapter, false).first == 0);
    const auto idle = std::chrono::milliseconds(1);
    std::this_thread::sleep_for(idle);
    assert(cache.WriteBackIdle(idle) == (covered ? 2 : 3));
    assert(cache.WriteBackDeferred() == covered);
    assert(cache.PrepareAdmission(side, nullptr, false, 0) == covered);
    if (covered)
      assert(LiveTurn(cache, *runner, side, {}, false).first == 0);
    release.Release();
    assert(WaitWritten(cache));
  }
  ComponentTextCache reopened(runner, 1, disk);
  assert(reopened.CachedPrefixTokens(near, nullptr) ==
         (covered ? prefix.size() : near.size()));
  assert(reopened.CachedPrefixTokens(near, adapter.get()) == near.size());
  assert(reopened.CachedPrefixTokens(far, nullptr) == far.size());
}
void PersistenceQueueScalesWithSessions() {
  // Cancelled batches leave boundaries and ends queued while the same
  // slots serve new requests. Three pairs fill the same six positions as
  // two batches with generated frontiers. Stall the writer throughout.
  constexpr std::size_t kSessions = 8;
  const TemporaryDirectory temp("gufo-component-queue-depth");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  TextRunnerPool pool(runner, kSessions, disk);
  StallRelease release_gate{runner->gate};
  std::vector<TextRunnerPool::Request> requests;
  requests.reserve(kSessions);
  const auto batch = [&](std::size_t offset) {
    for (std::size_t i = 0; i < kSessions; ++i) {
      std::vector<TextRunnerToken> prompt(192);
      std::iota(prompt.begin(), prompt.end(),
                static_cast<TextRunnerToken>(1000 * (offset + i + 1)));
      requests.push_back(
          pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 184));
    }
    for (auto& request : requests) {
      Prefill(request);
      (void)Generate(request);
    }
  };
  for (std::size_t i = 0; i < 2; ++i) {
    batch(i * kSessions);
    for (auto& request : requests)
      request.Invalidate();
    requests.clear();
  }
  batch(2 * kSessions);
  const auto active = requests.front().component_cache_metrics();
  assert(active && active->persistence);
  assert(active->persistence->peak_pending == 6 * kSessions);
  assert(active->persistence->superseded == 0);
  assert(active->persistence->skipped == 0);
  release_gate.Release();
  for (auto& request : requests)
    (void)request.Commit();
  requests.clear();
  assert(WaitWritten(pool));
  auto probe = pool.Acquire(std::vector<TextRunnerToken>{42},
                            sampling::SamplingConfig{}, {}, {}, false);
  const auto done = probe.component_cache_metrics();
  probe.Invalidate();
  assert(done && done->persistence);
  assert(done->persistence->superseded == 0);
  assert(done->persistence->skipped == 0);
  assert(done->persistence->completed == 6 * kSessions);
}
void FreshCaptureDisplacesQueuedArenas() {
  // While the writer stalls, one conversation queues two host-staged
  // writes across two turns and the snapshot arenas, not the queue's
  // depth, run out. Another conversation's fresh capture then supersedes
  // the older of them, which the deeper one covers, for its arenas instead
  // of being refused for room; the first conversation keeps its deepest
  // write.
  constexpr std::size_t kArena = 4096;
  const TemporaryDirectory temp("gufo-component-arena-displacement");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = kArena;
  runner->snapshot_bytes = 4 * kArena;
  std::optional<cache::PersistenceQueueStats> stalled;
  std::vector<TextRunnerToken> first(192), second;
  std::iota(first.begin(), first.end(), 1000);
  const auto log = CaptureCacheLog([&] {
    TextRunnerPool pool(runner, 2, disk);
    StallRelease release_gate{runner->gate};
    const auto run = [&](const std::vector<TextRunnerToken>& prompt) {
      auto acquired = pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {},
                                   true, prompt.size() - 8);
      Prefill(acquired);
      const auto token = Generate(acquired);
      (void)acquired.Commit();
      return token;
    };
    second = first;
    second.push_back(run(first));
    for (TextRunnerToken t = 0; t < 135; ++t)
      second.push_back(20000 + t);
    auto third = second;
    third.push_back(run(second));
    for (TextRunnerToken t = 0; t < 135; ++t)
      third.push_back(30000 + t);
    (void)run(third);
    std::vector<TextRunnerToken> other(192);
    std::iota(other.begin(), other.end(), 50000);
    auto fresh =
        pool.Acquire(other, sampling::SamplingConfig{}, {}, {}, true, 184);
    Prefill(fresh);
    (void)Generate(fresh);
    stalled = fresh.component_cache_metrics()->persistence;
    release_gate.Release();
    (void)fresh.Commit();
    assert(WaitWritten(pool));
  });
  assert(stalled && stalled->superseded > 0);
  assert(log.find("event=disk_displaced room=arenas") != std::string::npos);
  // The first conversation's deepest write (its last prompt end) stays.
  assert(log.find("event=published tokens=464 ") != std::string::npos);
  assert(log.find("capture_staging_refused reason=cap tokens=184 ") ==
         std::string::npos);
}
std::unique_ptr<TextRunnerSnapshot> TakePrefix(
    Runner& runner, ComponentTextCache::Lease& lease,
    std::span<const TextRunnerToken> tokens, std::size_t start,
    SnapshotPurpose purpose) {
  auto& state = dynamic_cast<State&>(lease.state());
  const auto tail = tokens.subspan(start);
  runner.adapter->Append(state.slot, tail, tail);
  if (!lease.TryReserveSnapshot(lease.CaptureBytes(), tokens.size(), false,
                                purpose, tokens))
    return {};
  return lease.Capture();
}
void CapturePrefix(Runner& runner, ComponentTextCache::Lease& lease,
                   std::span<const TextRunnerToken> tokens, std::size_t start,
                   SnapshotPurpose purpose) {
  auto snapshot = TakePrefix(runner, lease, tokens, start, purpose);
  assert(snapshot);
  (void)lease.PublishSnapshot({tokens.begin(), tokens.end()},
                              std::move(snapshot), false);
}
void CommitWithReply(Runner& runner, ComponentTextCache::Lease& turn,
                     std::vector<TextRunnerToken> prompt) {
  prompt.push_back(9);
  auto& state = dynamic_cast<State&>(turn.state());
  const auto extra = std::span(prompt).last(1);
  runner.adapter->Append(state.slot, extra, extra);
  (void)turn.Commit({}, {}, prompt);
}
void FollowupWaitsForInheritedPromptEnd() {
  // A follow-up without the previous reasoning diverges at the prompt end.
  // The newest checkpoint inherits disk chunks and cannot serve the request
  // from the queue. Prefilling the gap together with the new turn would
  // change the prefill passes depending on when the writer finishes.
  const TemporaryDirectory temp("gufo-component-followup-wait");
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->gate->entered = true;
  ComponentTextCache cache(
      runner, 2,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 23});
  std::vector<TextRunnerToken> prompt(262);
  std::iota(prompt.begin(), prompt.end(), 100);
  const auto head = std::span(prompt).first(259);
  {
    auto first = cache.Acquire(head, {}, {}, true, 0, true);
    CapturePrefix(*runner, *first, head, 0, SnapshotPurpose::kContinuation);
    first->Invalidate();
    assert(WaitWritten(cache));
  }
  auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(retry->restored_from_disk() && retry->cached_tokens() == head.size());
  runner->gate->entered = false;
  StallRelease release{runner->gate};
  CapturePrefix(*runner, *retry, prompt, head.size(),
                SnapshotPurpose::kContinuation);
  CommitWithReply(*runner, *retry, prompt);
  auto next = prompt;
  next.push_back(11);
  const auto pending = cache.PendingPublication(next, {});
  assert(pending && pending->priority && pending->short_replay &&
         pending->available_tokens == head.size() &&
         pending->prompt_end_replay &&
         pending->pending_tokens == prompt.size() && pending->Gain() == 3 &&
         pending->ForShared().WorthWaiting());
  auto changed = next;
  ++changed[head.size()];
  assert(!cache.PendingPublication(changed, {}));
  release.Release();
  assert(WaitWritten(cache));
  assert(!cache.PendingPublication(next, {}));
  auto followup = cache.Acquire(next, {}, {}, true, 0, true);
  assert(followup->restored_from_disk() &&
         followup->cached_tokens() == prompt.size());
  followup->Invalidate();
}
void ShortBranchesKeepTheirRestorePoint(std::size_t sessions) {
  // Each sibling arrives after the last write and its retirements finish.
  // No live slot, queued sibling or in-place rewind can protect the fork.
  const TemporaryDirectory temp("gufo-component-short-branches");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  auto runner = std::make_shared<Runner>();
  runner->alignment = 4;
  using Tokens = std::vector<TextRunnerToken>;
  const auto save = [&](const Tokens& prompt, std::size_t expected) {
    ComponentTextCache cache(runner, sessions, disk);
    auto turn = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(turn->cached_tokens() == expected);
    CapturePrefix(*runner, *turn, prompt, expected,
                  SnapshotPurpose::kContinuation);
    turn->Invalidate();
    assert(WaitWritten(cache));
  };
  const Tokens root(100, 1), earlier(180, 1), parent(200, 1);
  save(root, 0);
  save(earlier, root.size());
  save(parent, earlier.size());
  const auto branch = [&](TextRunnerToken token, std::size_t extra) {
    auto tokens = parent;
    tokens.resize(parent.size() + extra, token);
    return tokens;
  };
  // An unaligned end is good for its own retry but cannot serve a branch.
  save(branch(2, 2), parent.size());
  const auto first = branch(2, 16);
  const auto last = branch(4, 64);
  save(first, parent.size());
  save(branch(3, 16), parent.size());
  save(last, parent.size());
  {
    ComponentTextCache cache(runner, sessions, disk);
    assert(cache.CachedPrefixTokens(earlier, {}) == root.size());
    assert(cache.CachedPrefixTokens(first, {}) ==
           (sessions == 1 ? parent.size() : first.size()));
    assert(cache.CachedPrefixTokens(last, {}) == last.size());
    const auto next = branch(5, 11);
    auto resume = cache.Acquire(next, {}, {}, true, 0, true);
    assert(resume->restored_from_disk() &&
           resume->cached_tokens() == parent.size());
    const auto& state = dynamic_cast<State&>(resume->state());
    assert(std::ranges::equal(runner->adapter->TargetRows(state.slot), parent));
    resume->Invalidate();
  }
  // Beyond the existing rewind slack, normal supersession resumes.
  save(branch(6, 65), parent.size());
  ComponentTextCache cache(runner, sessions, disk);
  assert(cache.CachedPrefixTokens(parent, {}) == root.size());
}
void DiskRestoreCommitsOnlyValidatedState(bool fallback) {
  // The bytes arrived, but validating the next token failed. Neither
  // the invalidated slot nor its restore metrics can describe a hit.
  struct FailingRunner final : Runner {
    bool HasDecodeFrontier(const TextRunnerState&) const override {
      throw std::runtime_error("invalid decode state");
    }
  };
  const TemporaryDirectory temp("gufo-component-disk-frontier");
  auto runner = std::make_shared<FailingRunner>();
  ComponentTextCache cache(
      runner, 1,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 24,
                                 .min_checkpoint_step_tokens = 1});
  const std::vector<TextRunnerToken> prompt(180, 13);
  auto seed = cache.Acquire(prompt, {}, {}, true, 0, true);
  const std::size_t prefix = fallback ? 96 : 0;
  if (fallback) {
    CapturePrefix(*runner, *seed, std::span(prompt).first(prefix), 0,
                  SnapshotPurpose::kContinuation);
    assert(WaitWritten(cache));
  }
  CapturePrefix(*runner, *seed, prompt, prefix, SnapshotPurpose::kContinuation);
  assert(WaitWritten(cache));
  seed->Invalidate();
  assert(cache.CachedPrefixTokens(prompt, nullptr) == prompt.size());
  std::unique_ptr<ComponentTextCache::Lease> retry;
  const auto log = CaptureCacheLog(
      [&] { retry = cache.Acquire(prompt, {}, {}, true, 0, true); });
  assert(log.find("event=restore_failed source=disk tokens=180 ") !=
         std::string::npos);
  assert(log.find("event=disk_restore tokens=180 ") == std::string::npos);
  assert(retry->cached_tokens() == prefix);
  assert(retry->restored_from_disk() == fallback);
  assert((retry->restored_snapshot_bytes() != 0) == fallback);
  assert(retry->Metrics().reuse == (fallback ? "disk" : "none"));
  const auto& slot = dynamic_cast<State&>(retry->state()).slot;
  assert(std::ranges::equal(runner->adapter->TargetRows(slot),
                            std::span(prompt).first(prefix)));
}
void RepeatedFrontierKeepsTheRewindDecision(bool same_length) {
  // A retry of the same prompt puts the same reply in a second slot.
  // Only this second request has seen the client rewrite the reply.
  const TemporaryDirectory temp("gufo-component-repeated-frontier");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 128};
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  auto context = std::make_shared<TextPromptContext>();
  context->requires_final_prompt_row = true;
  ComponentTextCache cache(runner, 2, disk);
  std::vector<TextRunnerToken> prompt(191);
  std::iota(prompt.begin(), prompt.end(), 42);
  // CommitWithReply appends 9. Both frontiers continue the same prompt.
  prompt[92] = prompt[96] = 9;
  const auto reply = [&](std::size_t n, bool write) {
    const std::vector<TextRunnerToken> head(prompt.begin(), prompt.begin() + n);
    auto turn = cache.Acquire(head, {}, context, true, 88, true);
    assert(turn->cached_tokens() == 0);
    if (!write) {
      auto& state = dynamic_cast<State&>(turn->state());
      runner->adapter->Append(state.slot, head, head);
    } else {
      // An earlier write puts the next stable boundary inside the disk step.
      CapturePrefix(*runner, *turn, head, 0, SnapshotPurpose::kContinuation);
    }
    CommitWithReply(*runner, *turn, head);
  };
  reply(96, false);
  reply(same_length ? 96 : 92, true);
  assert(WaitWritten(cache));
  auto next = cache.Acquire(prompt, {}, context, true, 184, true);
  assert(next->cached_tokens() == 97);
  // Only an identical duplicate makes the next stable stop worthwhile.
  assert(next->CaptureRefused(184) == !same_length);
  if (!same_length) {
    next->Invalidate();
    return;
  }
  CapturePrefix(*runner, *next, std::span(prompt).first(184), 97,
                SnapshotPurpose::kContinuation);
  auto& state = dynamic_cast<State&>(next->state());
  const auto tail = std::span(prompt).subspan(184);
  runner->adapter->Append(state.slot, tail, tail);
  CommitWithReply(*runner, *next, prompt);
  assert(WaitWritten(cache));
  auto retry = cache.Acquire(prompt, {}, context, true, 184, true);
  assert(retry->cached_tokens() == 184);
  assert(!retry->restored_from_disk());
  auto& restored = dynamic_cast<State&>(retry->state());
  assert(std::ranges::equal(runner->adapter->TargetRows(restored.slot),
                            std::span(prompt).first(184)));
  retry->Invalidate();
}
void RewindSharesRowsWithPendingCheckpoints() {
  // A stalled unrelated write leaves two readers of this slot queued.
  // The rewritten reply needs a rewind point past both readers.
  const TemporaryDirectory temp("gufo-component-rewind-observed");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 128};
  std::vector<TextRunnerToken> prompt(191);
  std::iota(prompt.begin(), prompt.end(), 42);
  const auto prefix = [&](std::size_t n) { return std::span(prompt).first(n); };
  {
    auto runner = std::make_shared<StallingWriterRunner>();
    ComponentTextCache pool(runner, 3, disk);
    StallRelease release{runner->gate};
    const std::vector<TextRunnerToken> other(100, 5);
    auto busy = pool.Acquire(other, {}, {}, true, 0, true);
    CapturePrefix(*runner, *busy, other, 0, SnapshotPurpose::kContinuation);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);

    const std::vector<TextRunnerToken> prior(prompt.begin(),
                                             prompt.begin() + 48);
    auto seed = pool.Acquire(prior, {}, {}, true, 40, true);
    runner->adapter->Append(dynamic_cast<State&>(seed->state()).slot, prior,
                            prior);
    CommitWithReply(*runner, *seed, prior);
    auto next = pool.Acquire(prompt, {}, {}, true, 184, true);
    assert(next->cached_tokens() == 0);
    CapturePrefix(*runner, *next, prefix(96), 0, SnapshotPurpose::kBranchPoint);
    CapturePrefix(*runner, *next, prefix(152), 96,
                  SnapshotPurpose::kBranchPoint);
    assert(next->Metrics().persistence->pending == 3);
    CapturePrefix(*runner, *next, prefix(184), 152,
                  SnapshotPurpose::kContinuation);
    auto& slot = dynamic_cast<State&>(next->state()).slot;
    const auto tail = std::span(prompt).subspan(184);
    runner->adapter->Append(slot, tail, tail);
    CommitWithReply(*runner, *next, prompt);

    // Reuse the rewind's copies before overwriting the slot. No extra
    // arena for either disk job, even while the writer is stopped.
    const auto allocated = runner->staging_live->load();
    auto retry = pool.Acquire(prompt, {}, {}, true, 184, true);
    assert(retry->cached_tokens() == 184 && !retry->restored_from_disk());
    const auto& restored = dynamic_cast<State&>(retry->state()).slot;
    assert(
        std::ranges::equal(runner->adapter->TargetRows(restored), prefix(184)));
    assert(runner->staging_live->load() == allocated);
    retry->Invalidate();
    release.Release();
    assert(WaitWritten(pool));
  }
  auto runner = std::make_shared<Runner>();
  ComponentTextCache restarted(runner, 1, disk);
  for (const auto n : {96u, 152u}) {
    auto retry = restarted.Acquire(prefix(n), {}, {}, true, 0, true);
    assert(retry->cached_tokens() == n && retry->restored_from_disk());
    const auto& slot = dynamic_cast<State&>(retry->state()).slot;
    assert(std::ranges::equal(runner->adapter->TargetRows(slot), prefix(n)));
    retry->Invalidate();
  }
}
void FinalRowRetryUsesStableCheckpoint() {
  // The context needs fresh logits on its last row. A disk-backed
  // stable prefix already captured for the next turn can serve it.
  const TemporaryDirectory temp("gufo-component-final-row-retry");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 128};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->alignment = 4;
  auto context = std::make_shared<TextPromptContext>();
  context->requires_final_prompt_row = true;
  std::vector<TextRunnerToken> prompt(180);
  std::iota(prompt.begin(), prompt.end(), 10);
  const auto prefix = std::span(prompt).first(172);
  const auto check = [&](ComponentTextCache& cache, bool disk_hit) {
    auto retry = cache.Acquire(prompt, {}, context, true, 175, true);
    assert(retry->cached_tokens() == prefix.size());
    assert(retry->restored_from_disk() == disk_hit);
    const auto& slot = dynamic_cast<State&>(retry->state()).slot;
    assert(std::ranges::equal(runner->adapter->TargetRows(slot), prefix));
    retry->Invalidate();
  };
  {
    ComponentTextCache cache(runner, 1, disk);
    StallRelease release{runner->gate};
    auto turn = cache.Acquire(prompt, {}, context, true, 175, true);
    CapturePrefix(*runner, *turn, prefix, 0, SnapshotPurpose::kContinuation);
    const auto end = TakePrefix(*runner, *turn, prompt, prefix.size(),
                                SnapshotPurpose::kContinuation);
    CommitWithReply(*runner, *turn, prompt);
    // The held prefix cannot decode as a complete prompt, even for
    // a context that would otherwise allow it.
    assert(cache.CachedPrefixTokens(prefix, nullptr) < prefix.size());
    release.Release();
    assert(WaitWritten(cache));
    check(cache, false);
    assert(!end);
  }
  ComponentTextCache reopened(runner, 1, disk);
  assert(reopened.CachedPrefixTokens(prompt, nullptr) == prefix.size());
  check(reopened, true);
  // A nearby warm continuation still respects disk spacing. The
  // planner checks this before aligning the requested boundary.
  auto next = prompt;
  next.resize(280, 11);
  auto warm = reopened.Acquire(next, {}, context, true, 263, true);
  assert(warm->cached_tokens() == 172 && warm->CaptureRefused(263));
  warm->Invalidate();
}
void FinalRowPrefixPreservesUnpublishedRetry() {
  // Two rewind arenas. An optional prefix must not evict the only
  // copy of another slot's prompt to leave one arena free.
  const TemporaryDirectory temp("gufo-component-final-row-pressure");
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = 8 * runner->snapshot_arena_bytes;
  ComponentTextCache cache(
      runner, 2,
      TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                 .capacity_bytes = 1 << 24});
  std::atomic<bool> failed{};
  runner->background_stream = [&] {
    if (!failed.exchange(true))
      throw std::runtime_error("injected retry write failure");
  };
  const std::vector<TextRunnerToken> first(96, 11), next(180, 12);
  auto seed = cache.Acquire(first, {}, {}, true, 88, true);
  CapturePrefix(*runner, *seed, first, 0, SnapshotPurpose::kContinuation);
  CommitWithReply(*runner, *seed, first);
  const bool written = WaitWritten(cache);
  assert(written && failed);
  runner->background_stream = {};
  auto context = std::make_shared<TextPromptContext>();
  context->requires_final_prompt_row = true;
  auto turn = cache.Acquire(next, {}, context, true, 172, true);
  CapturePrefix(*runner, *turn, std::span(next).first(172), 0,
                SnapshotPurpose::kContinuation);
  assert(WaitWritten(cache));
  auto retry = cache.Acquire(first, {}, {}, true, 88, true);
  assert(retry->cached_tokens() == first.size() &&
         !retry->restored_from_disk());
  retry->Invalidate();
  turn->Invalidate();
}
void FinalRowRequestLeavesRoomForRewind(bool stable) {
  // The first write stalls on either the full prompt or its usable
  // stable prefix. Leave the sole rewind arena for a later turn
  // that rewrites the reply.
  const TemporaryDirectory temp("gufo-component-final-row-rewind");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = 4 * runner->snapshot_arena_bytes;
  runner->alignment = 4;
  auto context = std::make_shared<TextPromptContext>();
  context->requires_final_prompt_row = true;
  const std::vector<TextRunnerToken> first(97, 101), next(200, 101);
  ComponentTextCache cache(runner, 2, disk);
  StallRelease release{runner->gate};
  const auto prefix = std::span(first).first(stable ? 88 : first.size());
  auto seed = cache.Acquire(first, {}, context, true, prefix.size(), true);
  CapturePrefix(*runner, *seed, prefix, 0, SnapshotPurpose::kContinuation);
  if (stable) {
    auto& slot = dynamic_cast<State&>(seed->state()).slot;
    const auto tail = std::span(first).subspan(prefix.size());
    runner->adapter->Append(slot, tail, tail);
  }
  CommitWithReply(*runner, *seed, first);
  for (int i = 0; i < 400 && !runner->gate->entered; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(runner->gate->entered);
  assert(cache.CachedPrefixTokens(first, context.get()) < first.size());
  auto turn = cache.Acquire(next, {}, context, true, 168, true);
  assert(turn->cached_tokens() == (stable ? prefix.size() : 0));
  CapturePrefix(*runner, *turn, std::span(next).first(168),
                turn->cached_tokens(), SnapshotPurpose::kContinuation);
  auto& state = dynamic_cast<State&>(turn->state());
  const auto tail = std::span(next).subspan(168);
  runner->adapter->Append(state.slot, tail, tail);
  CommitWithReply(*runner, *turn, next);
  release.Release();
  assert(WaitWritten(cache));
  auto retry = cache.Acquire(next, {}, context, true, 168, true);
  assert(retry->cached_tokens() == 168 && !retry->restored_from_disk());
  retry->Invalidate();
  auto whole = cache.Acquire(first, {}, {}, true, first.size(), true);
  assert(whole->cached_tokens() == prefix.size());
  assert(whole->restored_from_disk());
  const auto& restored = dynamic_cast<State&>(whole->state());
  assert(
      std::ranges::equal(runner->adapter->TargetRows(restored.slot), prefix));
}
void PublishedPromptEndYieldsToRewind() {
  // On the same slot a rewritten reply needs a new rewind point. The
  // published prompt end already fills the entire rewind budget.
  const TemporaryDirectory temp("gufo-component-hot-prompt-rewind");
  auto runner = std::make_shared<Runner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = 4 * runner->snapshot_arena_bytes;
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(
        runner, 1,
        TextRunnerDiskCacheOptions{.directory = temp.path().string(),
                                   .capacity_bytes = 1 << 24,
                                   .min_checkpoint_step_tokens = 1});
    std::vector<TextRunnerToken> prompt(96, 101);
    auto seed = cache.Acquire(prompt, {}, {}, true, 88, true);
    CapturePrefix(*runner, *seed, prompt, 0, SnapshotPurpose::kContinuation);
    CommitWithReply(*runner, *seed, prompt);
    assert(WaitWritten(cache));
    prompt.resize(200, 101);
    auto turn = cache.Acquire(prompt, {}, {}, true, 168, true);
    assert(turn->cached_tokens() == 96 && !turn->restored_from_disk());
    CapturePrefix(*runner, *turn, std::span(prompt).first(168), 96,
                  SnapshotPurpose::kContinuation);
    assert(WaitWritten(cache));
  });
  assert(log.find("event=held_evicted ") != std::string::npos);
  assert(log.find("event=rewind_captured ") != std::string::npos);
}
void RewindDropsRowsOfAnotherImage() {
  // Reuse a prefix before an image. The tokens after it are identical,
  // including the image placeholder, but its target rows have changed.
  const TemporaryDirectory temp("gufo-component-rewind-image");
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->gate->entered = true;
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  const std::vector<TextRunnerToken> prompt(320, 101);
  auto rows = prompt;
  rows[200] = 202;
  auto image = std::make_shared<TextPromptContext>();
  image->cache_prefixes.push_back({192, {}});
  image->cache_identity = {1};
  auto other = std::make_shared<TextPromptContext>(*image);
  other->cache_identity = {2};
  const auto check = [&](ComponentTextCache& cache, const auto& context,
                         const auto& expected, bool from_disk) {
    auto retry = cache.Acquire(prompt, {}, context, true, 160, true);
    assert(retry->cached_tokens() == prompt.size());
    assert(retry->restored_from_disk() == from_disk);
    const auto& restored = dynamic_cast<State&>(retry->state());
    assert(std::ranges::equal(runner->adapter->TargetRows(restored.slot),
                              expected));
  };
  {
    ComponentTextCache cache(runner, 1, disk);
    const std::vector<TextRunnerToken> head(96, 101);
    auto seed = cache.Acquire(head, {}, {}, true, 88, true);
    CapturePrefix(*runner, *seed, head, 0, SnapshotPurpose::kContinuation);
    CommitWithReply(*runner, *seed, head);
    assert(WaitWritten(cache));
    auto first = cache.Acquire(prompt, {}, image, true, 160, true);
    assert(first->cached_tokens() == 96);
    runner->gate->entered = false;
    StallRelease release{runner->gate};
    CapturePrefix(*runner, *first, std::span(prompt).first(160), 96,
                  SnapshotPurpose::kContinuation);
    CapturePrefix(*runner, *first, prompt, 160, SnapshotPurpose::kContinuation);
    CommitWithReply(*runner, *first, prompt);
    auto changed = cache.Acquire(prompt, {}, other, true, 160, true);
    assert(changed->cached_tokens() == 160 && !changed->restored_from_disk());
    auto& state = dynamic_cast<State&>(changed->state());
    const auto tail = std::span(rows).subspan(160);
    runner->adapter->Append(state.slot, tail, tail);
    assert(changed->TryReserveSnapshot(changed->CaptureBytes(), prompt.size(),
                                       false, SnapshotPurpose::kContinuation,
                                       prompt));
    (void)changed->PublishSnapshot(prompt, changed->Capture(), false);
    CommitWithReply(*runner, *changed, prompt);
    release.Release();
    assert(WaitWritten(cache));
    check(cache, other, rows, false);
  }
  ComponentTextCache restarted(runner, 1, disk);
  check(restarted, image, prompt, true);
  check(restarted, other, rows, true);
}
void PublishedPromptEndYieldsToStaging() {
  // Publish before the reply commits. One of four staging arenas holds the
  // prompt. With the writer stalled, four independent captures must still
  // fit, recycling that arena before displacing any queued write.
  const TemporaryDirectory temp("gufo-component-hot-prompt-staging");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = 4 * runner->snapshot_arena_bytes;
  runner->gate->entered = true;
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, 2, disk);
    std::vector<TextRunnerToken> prompt(192, 101);
    for (bool retry : {false, true}) {
      auto turn = cache.Acquire(prompt, {}, {}, true, 0, true);
      if (!retry) {
        CapturePrefix(*runner, *turn, prompt, 0,
                      SnapshotPurpose::kContinuation);
        assert(WaitWritten(cache));
      } else {
        assert(turn->cached_tokens() == prompt.size());
        assert(!turn->restored_from_disk());
      }
      CommitWithReply(*runner, *turn, prompt);
    }
    runner->gate->entered = false;
    StallRelease release{runner->gate};
    for (int i = 0; i < 4; ++i) {
      std::vector<TextRunnerToken> other(200, 202 + i);
      auto lease = cache.Acquire(other, {}, {}, true, 0, true);
      CapturePrefix(*runner, *lease, std::span(other).first(192), 0,
                    SnapshotPurpose::kContinuation);
      assert(lease->Metrics().disk_queued_bytes);
      lease->Invalidate();
    }
    release.Release();
    assert(WaitWritten(cache));
    auto restored = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(restored->cached_tokens() == prompt.size());
    assert(restored->restored_from_disk());
  });
  assert(log.find("event=held_evicted ") != std::string::npos);
  assert(log.find("event=disk_displaced ") == std::string::npos);
  assert(log.find("event=capture_staging_refused ") == std::string::npos);
}
void RetryPrefersNearbyMemory(bool off_step, std::size_t gap) {
  // A held prompt end fills the rewind budget. An extension falls back to
  // an ordinary disk write. A retry will restore the older in-place point
  // even after a nearby off-step write publishes, so it need not wait.
  const TemporaryDirectory temp("gufo-component-nearby-retry");
  const TextRunnerDiskCacheOptions disk{
      .directory = temp.path().string(),
      .capacity_bytes = 1 << 23,
      .min_checkpoint_step_tokens = off_step ? 1024u : 1u};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_bytes = 4 * runner->snapshot_arena_bytes;
  ComponentTextCache cache(runner, 1, disk);
  StallRelease release{runner->gate};
  const std::vector<TextRunnerToken> head(100, 5), prompt(head.size() + gap, 5);
  HoldPromptEnd(cache, *runner, head);
  for (int i = 0; i < 400 && !runner->gate->entered; ++i)
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  assert(runner->gate->entered);
  auto turn = cache.Acquire(prompt, {}, {}, true, 0, true);
  assert(turn->cached_tokens() == head.size());
  CapturePrefix(*runner, *turn, prompt, head.size(),
                SnapshotPurpose::kContinuation);
  const auto id = turn->Metrics().captured_checkpoint_ids.back();
  CommitWithReply(*runner, *turn, prompt);
  const bool wait = !off_step || gap > 64;
  const auto tracked = cache.PendingPublication(prompt, {}, id);
  assert(tracked && tracked->available_tokens == head.size());
  assert(tracked->prompt_end_replay && tracked->ForShared().WorthWaiting());
  assert(tracked->WorthWaiting() == wait);
  assert(cache.PendingPublication(prompt, {}).has_value() == wait);
  if (!wait) {
    auto retry = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(retry->cached_tokens() == head.size() &&
           !retry->restored_from_disk());
  }
}
void CheckPublishedChunks(const cache::DiskStore& store, std::size_t left,
                          std::size_t right, std::size_t root) {
  const auto entries = store.Entries();
  const auto manifest = [&](std::size_t n) -> const cache::DiskManifest& {
    const auto it = std::ranges::find_if(entries, [&](const auto& e) {
      return e.Manifest().tokens.size() == n;
    });
    assert(it != entries.end());
    return it->Manifest();
  };
  assert(manifest(left).lineage == manifest(root).lineage);
  assert(manifest(right).lineage == manifest(root).lineage);
  CheckChunkFiles(manifest(left), manifest(right), manifest(root));
}
void PendingChunkFilesFollowExecution(bool prompt_end, bool sibling) {
  // A longer capture queues before its prefix publishes. A sibling with
  // the very same tokens owns separate rows. Only complete chunks from
  // one uninterrupted execution can share files.
  const TemporaryDirectory temp("gufo-component-pending-chunks");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  const std::vector<TextRunnerToken> prompt(prompt_end ? 184 : 192, 2);
  constexpr std::size_t boundary = 101;
  const std::size_t root = sibling ? 40 : 0;
  if (sibling) {
    auto seed = std::make_shared<Runner>();
    seed->retain_rows = true;
    seed->retained_draft_end = 1 << 20;
    ComponentTextCache cache(seed, 1, disk);
    auto lease = cache.Acquire(prompt, {}, {}, false, 0, true);
    CapturePrefix(*seed, *lease, std::span(prompt).first(root), 0,
                  SnapshotPurpose::kContinuation);
  }
  {
    ComponentTextCache cache(runner, 2, disk);
    StallRelease release{runner->gate};
    auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
    assert(first->cached_tokens() == root);
    auto peer =
        sibling ? cache.Acquire(prompt, {}, {}, true, 0, true) : nullptr;
    assert(!peer || peer->cached_tokens() == root);
    CapturePrefix(*runner, *first, std::span(prompt).first(boundary), root,
                  SnapshotPurpose::kBranchPoint);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);
    auto& next = peer ? *peer : *first;
    CapturePrefix(*runner, next, std::span(prompt).first(184),
                  sibling ? root : boundary, SnapshotPurpose::kContinuation);
    assert(next.Metrics().persistence->pending == 2);
    release.Release();
  }
  cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
  cache::DiskStore store(ledger, temp.path(), disk.capacity_bytes);
  assert(store.Entries().size() == (sibling ? 3 : 2));
  CheckPublishedChunks(store, boundary, 184, sibling ? root : boundary);
}
void RestoredFilesStopAtTheFork(bool publish_first) {
  // Two slots restore the same point before publication. Even when prompt
  // tokens agree, independent execution past it can produce different rows.
  const TemporaryDirectory temp("gufo-component-restored-files");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  const std::vector<TextRunnerToken> prompt(184, 2), head(100, 2);
  {
    ComponentTextCache cache(runner, 2, disk);
    StallRelease release{runner->gate};
    auto seed = cache.Acquire(head, {}, {}, true, 0, true);
    CapturePrefix(*runner, *seed, head, 0, SnapshotPurpose::kContinuation);
    CommitWithReply(*runner, *seed, head);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);
    auto first = cache.Acquire(prompt, {}, {}, true, 0, true);
    auto second = cache.Acquire(prompt, {}, {}, true, 0, true);
    for (auto* turn : {first.get(), second.get()})
      assert(turn->cached_tokens() == head.size() &&
             !turn->restored_from_disk());
    if (publish_first) {
      release.Release();
      assert(WaitWritten(cache));
    }
    CapturePrefix(*runner, *first, std::span(prompt).first(152), head.size(),
                  SnapshotPurpose::kBranchPoint);
    auto& state = dynamic_cast<State&>(second->state());
    // The whole second prompt is itself a held point written by PersistRewind.
    const auto tail = std::span(prompt).subspan(head.size());
    const std::vector<TextRunnerToken> draft(tail.size(), 3);
    runner->adapter->Append(state.slot, tail, draft);
    assert(second->TryReserveSnapshot(second->CaptureBytes(), prompt.size(),
                                      false, SnapshotPurpose::kContinuation,
                                      prompt));
    (void)second->PublishSnapshot(prompt, second->Capture(), false);
    release.Release();
    assert(WaitWritten(cache));
  }
  cache::ResourceLedger ledger({1 << 24, 1 << 24, 0, 0});
  cache::DiskStore store(ledger, temp.path(), disk.capacity_bytes);
  assert(store.Entries().size() == 3);
  CheckPublishedChunks(store, 152, 184, head.size());
}
void SharedPrefixSurvivesArenaPressure() {
  // One writer and a conversation with both a shared boundary and a
  // regular one occupy all three arenas. Resetting the conversation can
  // rely on the regular one. Only the learned one can give up its arena
  // when a new group of requests needs a different shared prefix.
  const TemporaryDirectory temp("gufo-component-shared-arena-pressure");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->held_bytes = 0;
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = 4096;
  runner->snapshot_bytes = 3 * runner->snapshot_arena_bytes;
  const std::vector<TextRunnerToken> busy(100, 1), prompt(192, 2), peer(200, 3);
  {
    ComponentTextCache cache(runner, 2, disk);
    StallRelease release{runner->gate};
    auto active = cache.Acquire(busy, {}, {}, false, 0, true);
    CapturePrefix(*runner, *active, busy, 0, SnapshotPurpose::kContinuation);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);
    {
      auto prior = cache.Acquire(prompt, {}, {}, false, 0, true);
      CapturePrefix(*runner, *prior, std::span(prompt).first(160), 0,
                    SnapshotPurpose::kBranchPoint);
      CapturePrefix(*runner, *prior, std::span(prompt).first(184), 160,
                    SnapshotPurpose::kContinuation);
      auto& state = dynamic_cast<State&>(prior->state());
      const auto tail = std::span(prompt).subspan(184);
      runner->adapter->Append(state.slot, tail, tail);
      (void)prior->Commit({}, {}, prompt);
    }
    assert(cache.PrepareAdmission(peer, nullptr, false, 0));
    auto group = cache.Acquire(peer, {}, {}, false, 0, true);
    CapturePrefix(*runner, *group, std::span(peer).first(168), 0,
                  SnapshotPurpose::kBranchPoint);
    assert(group->Metrics().disk_queued_bytes);
    assert(group->Metrics().persistence->superseded == 1);
    release.Release();
    assert(WaitWritten(cache));
  }
  ComponentTextCache reopened(runner, 1, disk);
  assert(reopened.CachedPrefixTokens(prompt, nullptr) == 184);
  assert(reopened.CachedPrefixTokens(peer, nullptr) == 168);
}
void RepeatedLearnedCaptureUsesTheSameWrite() {
  const TemporaryDirectory temp("gufo-component-repeated-learned");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = 4096;
  runner->snapshot_bytes = 4 * runner->snapshot_arena_bytes;
  const std::vector<TextRunnerToken> prompt(200, 1);
  auto adapter = std::make_shared<TextPromptContext>();
  adapter->cache_identity = {7};
  ComponentTextCache cache(runner, 2, disk);
  StallRelease release{runner->gate};
  const auto prefix = std::span(prompt).first(160);
  const auto take = [&](auto& lease) {
    return TakePrefix(*runner, *lease, prefix, 0,
                      SnapshotPurpose::kBranchPoint);
  };
  {
    // Both copies can finish before the first job is registered.
    auto first = cache.Acquire(prompt, {}, {}, false, 0, true);
    auto second = cache.Acquire(prompt, {}, {}, false, 0, true);
    auto a = take(first);
    auto b = take(second);
    assert(a && b);
    (void)first->PublishSnapshot({prefix.begin(), prefix.end()}, std::move(a),
                                 false);
    (void)second->PublishSnapshot({prefix.begin(), prefix.end()}, std::move(b),
                                  false);
    assert(first->Metrics().disk_queued_bytes);
    assert(!second->Metrics().disk_queued_bytes);
  }
  // Later requests skip the copy itself, even before publication.
  const auto save = [&](std::shared_ptr<const TextPromptContext> context) {
    auto lease = cache.Acquire(prompt, {}, context, false, 0, true);
    auto point = take(lease);
    if (!point)
      return false;
    (void)lease->PublishSnapshot({prefix.begin(), prefix.end()},
                                 std::move(point), false);
    assert(lease->Metrics().disk_queued_bytes);
    return true;
  };
  assert(!save({}));
  assert(save(adapter));
  release.Release();
  assert(WaitWritten(cache));
  assert(!save({}));
  assert(!save(adapter));
}
void FreshCaptureWhenQueueAndArenasAreFull() {
  // Fill every writer position and arena together. The only replaceable
  // writes are prefixes of the new one. An ordinary capture may replace a
  // covered prefix even though a kept frontier would have to spare it.
  constexpr std::size_t sessions = 2, depth = 6 * sessions;
  const TemporaryDirectory temp("gufo-component-full-queue-and-arenas");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 1};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->held_bytes = 0;
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = 4096;
  runner->snapshot_bytes = depth * runner->snapshot_arena_bytes;
  const auto log = CaptureCacheLog([&] {
    ComponentTextCache cache(runner, sessions, disk);
    StallRelease release{runner->gate};
    std::vector<TextRunnerToken> other(100);
    std::iota(other.begin(), other.end(), 10000);
    auto active = cache.Acquire(other, {}, {}, true, 0, true);
    CapturePrefix(*runner, *active, other, 0, SnapshotPurpose::kContinuation);
    for (int i = 0; i < 400 && !runner->gate->entered; ++i)
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    assert(runner->gate->entered);
    // Learned boundaries outrank the incoming ordinary capture.
    for (std::size_t i = 0; i < depth - 3; ++i) {
      std::iota(other.begin(), other.end(), 20000 + 200 * i);
      auto extra = cache.Acquire(other, {}, {}, true, 0, true);
      CapturePrefix(*runner, *extra, other, 0, SnapshotPurpose::kBranchPoint);
      extra->Invalidate();
    }
    std::vector<TextRunnerToken> prompt(340);
    std::iota(prompt.begin(), prompt.end(), 1);
    auto target = cache.Acquire(prompt, {}, {}, true, 0, true);
    for (std::size_t n : {100, 200, 300}) {
      if (n == 300)
        assert(target->Metrics().persistence->pending == depth);
      CapturePrefix(*runner, *target, std::span(prompt).first(n), n - 100,
                    SnapshotPurpose::kContinuation);
    }
    release.Release();
    active->Invalidate();
    target->Invalidate();
    assert(WaitWritten(cache));
  });
  assert(log.find("event=disk_displaced room=arenas") != std::string::npos);
  assert(log.find("event=published tokens=200 ") != std::string::npos);
  assert(log.find("event=published tokens=300 ") != std::string::npos);
}
void DisplacementKeepsEachConversationsDeepestWrite(bool queued = false) {
  // The snapshot arenas are full and the only replaceable queued write is
  // its conversation's deepest (the prompt end; its boundary is being
  // written): a fresh capture of another conversation is refused rather
  // than leave that conversation without a fallback for a retry or a
  // restart.
  constexpr std::size_t kArena = 4096;
  const TemporaryDirectory temp("gufo-component-displacement-busy");
  const TextRunnerDiskCacheOptions disk{.directory = temp.path().string(),
                                        .capacity_bytes = 1 << 24,
                                        .min_checkpoint_step_tokens = 64};
  auto runner = std::make_shared<StallingWriterRunner>();
  runner->retain_rows = true;
  runner->retained_draft_end = 1 << 20;
  runner->snapshot_arena_bytes = kArena;
  // A second pair when the target's stable boundary is queued behind
  // another conversation. Its own prompt end cannot attest that boundary.
  runner->snapshot_bytes = (queued ? 4 : 2) * kArena;
  const auto log = CaptureCacheLog([&] {
    TextRunnerPool pool(runner, queued ? 3 : 2, disk);
    StallRelease release_gate{runner->gate};
    const auto request = [&](TextRunnerToken first) {
      std::vector<TextRunnerToken> prompt(192);
      std::iota(prompt.begin(), prompt.end(), first);
      auto acquired =
          pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, 184);
      Prefill(acquired);
      (void)Generate(acquired);
      return acquired;
    };
    std::optional<TextRunnerPool::Request> blocker;
    if (queued)
      blocker.emplace(request(9000));
    auto running = request(1000);
    if (queued)
      (void)running.Commit();  // Queue its prompt end before the pressure.
    auto other = request(5000);
    release_gate.Release();
    (void)other.Commit();
    if (!queued)
      (void)running.Commit();
    if (blocker)
      (void)blocker->Commit();
    assert(WaitWritten(pool));
  });
  assert(log.find("event=disk_displaced") == std::string::npos);
  assert(log.find("capture_staging_refused reason=cap") != std::string::npos);
  if (queued) {
    // An edit after the stable boundary must survive a process restart.
    TextRunnerPool reopened(runner, 1, disk);
    std::vector<TextRunnerToken> edit(192);
    std::iota(edit.begin(), edit.end(), 1000);
    edit[184] = 30000;
    auto peer =
        reopened.Acquire(edit, sampling::SamplingConfig{}, {}, {}, true, 184);
    assert(peer.cache_disk_hit() && peer.cached_prompt_tokens() == 184);
    peer.Invalidate();
  }
}
int main(int argc, char** argv) {
  // Optional arguments select tests by name prefix.
  const std::vector<std::pair<std::string, std::function<void()>>> tests{
      CASE(DiskOnlyRoundTripIsByteIdentical()),
      CASE(LongPublicationRunKeepsTheLedgerBounded()),
      CASE(CommitFailureLeavesTheRequestUncached()),
      CASE(FailedWriteBackKeepsTheLiveFrontier()),
      CASE(QueuedWriteBackFailureUncoversTheFrontier()),
      CASE(ScatteredRowsWriteBackChunkByChunk()),
      CASE(RowReclaimWritesRetainedFrontiersToDisk()),
      CASE(RowReclaimWaitsForPendingDiskWrites()),
      CASE(RowReclaimHeldWriteProgressesUnderLoad()),
      CASE(RowReclaimSkipsSlotsQueuedWritesRead()),
      CASE(SiblingDoesNotAdoptAnotherExecutionsCheckpoint()),
      CASE(ConcurrentPromptEndsPublishOnce()),
      CASE(FirstFollowerRestoresTheSystemPromptCheckpoint()),
      CASE(RetainedChunksReachDisk()),
      CASE(SharedLineageCoversOnlyItsOwnFrontier()),
      CASE(ReassignmentWritesUncoveredFrontier()),
      CASE(ShutdownWriteBackSharesQueuedCheckpoint()),
      CASE(IdleWriteBackResumesFromLastTurn()),
      CASE(UnalignedLiveFrontierCopiesRestore()),
      CASE(RefusedCaptureIsKnownBeforePrefill()),
      CASE(ColdNonReusingPassIgnoresDisk()),
      CASE(ColdSystemPrefixWithinSlackIsNotShared()),
      CASE(ExactRetryWaitsForItsPromptEnd()),
      CASE(FollowupWaitsForInheritedPromptEnd()),
      CASE(ShortBranchesKeepTheirRestorePoint(1)),
      CASE(ShortBranchesKeepTheirRestorePoint(4)),
      CASE(WriteBackReusesPersistedChunks()),
      CASE(PagedRowsAdmitWaitAndReclaim()),
      CASE(PublishedCheckpointKeepsDiskStep()),
      CASE(LearnedBoundaryLeavesTheNextStep()),
      CASE(CancelledPrefillKeepsCompletedSteps()),
      CASE(CancelBetweenImagesKeepsOnlyConsumedIdentity()),
      CASE(LongChatTailFallback()),
      CASE(SkipUnhelpfulTailFallback()),
      CASE(ShortSharedSystemPromptIsLearned()),
      CASE(LearnedBoundariesStayWithinTheirIdentity()),
      CASE(RetokenizedAnswerContinuesTheLiveFrontier()),
      CASE(PartialFrontierDoesNotServeAnEqualPrompt()),
      CASE(PartialReuseRequestsRunTheirLastPromptToken()),
      CASE(InPassCapturePreservesBoundaryAndLiveTail()),
      CASE(ColdAcquireResetsOnce()),
      CASE(ColdAssignmentAvoidsDrainingCancelledSlot()),
      CASE(ColdAssignmentKeepsLiveFrontiers()),
      CASE(RestartAndCorruption()),
      CASE(DiskBudgetEvictsAnUnpinnedConversation()),
      CASE(LoweredDiskBudgetEvictsOldestAtStartup()),
      CASE(UnpersistedRequestStaysOffDisk()),
      CASE(UnpersistedLiveFrontierStaysOffDisk()),
      CASE(UnpersistedPromptEndIsHeldInMemory()),
      CASE(OrphansLeaveBeforeCheckpoints()),
      CASE(StagingIsInternal()),
      CASE(DiskDirectoryHasOneOwner()),
      CASE(NearTailDiskBranchSurvivesRestart()),
      CASE(UnbackedDeepRowsSurviveDiskRestart()),
      CASE(ShortReplayRestoresTheQueuedWrite()),
      CASE(StableBoundaryRewindServesADivergentTail()),
      CASE(StableBoundaryRewindNeedsNoDiskOnly()),
      CASE(QueuedWriteRestoresIntoAnotherSlotWhileTheSourceRuns()),
      CASE(QueuedWriteRestoresIntoAnotherSlotWhileTheSourceRuns(true)),
      CASE(QueuedWriteRestoresIntoAnotherSlotWhileTheSourceRuns(true, false)),
      CASE(FirstCaptureReusesWarmedArenas()),
      CASE(IdenticalPeerRestoresABusySlotsStableRewind()),
      CASE(IdleStableRewindIsReleasedWithoutADisk()),
      CASE(RetiredLentRowsFallBackFromAQueuedRestore()),
      CASE(DeferredRewindRowsEdgeCases()),
      CASE(HeldReassignmentWritesOnTheWriter()),
      CASE(ReassignmentHoldsEachDistinctFrontierOnce()),
      CASE(ReassignmentSnapshotReleasesTheSlotBeforeTheWrite()),
      CASE(SnapshotHostsRowsQueuedJobsObserve()),
      CASE(SnapshotArenasArePooledAndReused()),
      CASE(SnapshotPoolCountsEvictsAndTrims()),
      CASE(FailedHeldWriteIsNotRetriedForever()),
      CASE(HeldTryIsPerExecution()),
      CASE(SchedulerAdmitsOthersWhileASlotIsHeld()),
      CASE(UnlendableWriteBackStreamsFromTheSlot()),
      CASE(SingleWriterEvictsBetweenQueuedWrites()),
      CASE(RetainedRowsWriteBackWithoutStaging()),
      CASE(ImageFrontierCapturesAfterPrefixCheckpoint()),
      CASE(DroppedReplyRewindsToTheStableBoundary()),
      CASE(IdleRewindRelease(true, false)),
      CASE(IdleRewindRelease(false, false)),
      CASE(IdleRewindRelease(false, true)),
      CASE(IdleRewindRelease(false, false, true)),
      CASE(ShutdownRetriesFailedIdleRewind()),
      CASE(ReleasedRewindDoesNotWriteDeadFrontier(false)),
      CASE(ReleasedRewindDoesNotWriteDeadFrontier(true)),
      CASE(RefusedIdleRewindWriteBacksOff()),
      CASE(SchedulerReleasesIdleRewind(false)),
      CASE(SchedulerReleasesIdleRewind(true)),
      CASE(FailedRewindFallsBackAndStaysExact()),
      CASE(DiskRestoreCommitsOnlyValidatedState(false)),
      CASE(DiskRestoreCommitsOnlyValidatedState(true)),
      CASE(RewindArenasAreChargedWhole()),
      CASE(RefusedReplacementKeepsTheOlderPoint()),
      CASE(QueuedWriteKeepsTheOlderPointsArenasCharged()),
      CASE(VerbatimReplayKeepsNoRewindPoint()),
      CASE(ReassignedRewindPointReachesDisk()),
      CASE(PendingStableBoundaryLetsARetryContinueTheLiveFrontier()),
      CASE(HeldPromptEndServesAnImmediateRetry()),
      CASE(HeldPromptEndsAreBoundedAndEvicted()),
      CASE(HeldPromptEndMemoryReturns()),
      CASE(OverflowingArenaSizeRefusesOnlyTheCapture()),
      CASE(QueuedPromptEndServesARegenerate()),
      CASE(PublishedPromptEndYieldsToStaging()),
      CASE(PublishedPromptEndYieldsToRewind()),
      CASE(RepeatedFrontierKeepsTheRewindDecision(false)),
      CASE(RepeatedFrontierKeepsTheRewindDecision(true)),
      CASE(RewindSharesRowsWithPendingCheckpoints()),
      CASE(FinalRowRetryUsesStableCheckpoint()),
      CASE(FinalRowPrefixPreservesUnpublishedRetry()),
      CASE(FinalRowRequestLeavesRoomForRewind(false)),
      CASE(FinalRowRequestLeavesRoomForRewind(true)),
      CASE(RewindDropsRowsOfAnotherImage()),
      CASE(IdenticalPeerRestoresAHeldPromptEndIntoAnotherSlot()),
      CASE(ConcurrentForksShareTheLeadersCheckpoint()),
      CASE(UnpublishedPromptEndWriteKeepsItsPoint()),
      CASE(RepeatOfARetokenizedTurnRestoresItsPromptEnd()),
      CASE(PersistenceQueueScalesWithSessions()),
      CASE(IndependentWriteBackCoversReassignment()),
      CASE(QueuedPrefixCoversOnlyNearbyFrontiers(true, true)),
      CASE(QueuedPrefixCoversOnlyNearbyFrontiers(true, false)),
      CASE(QueuedPrefixCoversOnlyNearbyFrontiers(false, true)),
      CASE(FreshCaptureDisplacesQueuedArenas()),
      CASE(RetryPrefersNearbyMemory(true, 21)),
      CASE(RetryPrefersNearbyMemory(true, 64)),
      CASE(RetryPrefersNearbyMemory(true, 65)),
      CASE(RetryPrefersNearbyMemory(false, 21)),
      CASE(PendingChunkFilesFollowExecution(false, false)),
      CASE(PendingChunkFilesFollowExecution(true, false)),
      CASE(PendingChunkFilesFollowExecution(true, true)),
      CASE(RestoredFilesStopAtTheFork(false)),
      CASE(RestoredFilesStopAtTheFork(true)),
      CASE(SharedPrefixSurvivesArenaPressure()),
      CASE(RepeatedLearnedCaptureUsesTheSameWrite()),
      CASE(FreshCaptureWhenQueueAndArenasAreFull()),
      CASE(DisplacementKeepsEachConversationsDeepestWrite()),
      CASE(DisplacementKeepsEachConversationsDeepestWrite(true)),
  };
  for (const auto& [name, test] : tests) {
    if (argc > 1 && std::none_of(argv + 1, argv + argc, [&](const char* arg) {
          return name.starts_with(arg);
        }))
      continue;
    std::cerr << "test " << name << '\n';
    test();
  }
}
