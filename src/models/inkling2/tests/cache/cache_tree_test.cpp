// Inkling 2 Mini on the component cache tree, on the CPU (plan/inkling2 I4).
//
// The real Inkling2CacheAdapter and component layout (80 window rings as 2 MiB
// private states, 16 global K/V append-row streams, convolution history,
// logits, metadata) run against the host-memory engine of fake_engine.hpp,
// whose state is a deterministic hash of everything a continuation reads.
// The serving cache (ComponentTextCache, TextRunnerPool) is the real one, as
// in tests/cli/component_text_cache_test.cpp. Covered:
//   (a) a checkpoint at a boundary (in-pass and at a pass end) restores window
//       rings and global rows: restore + tail equals one cold pass;
//   (b) window states before row 1,024 are zero-padded, and a boundary off a
//       1,024 multiple (and past a ring wrap) holds the right rows, in pieces;
//   (c) a learned branch point shared by several conversations;
//   (d) a rewind point keeps an edited reply's turn reusable;
//   (e) idle write-back to disk and idle rewind release;
//   (f) a disk round trip of private states and append rows, and identity
//       separation from another model's (Flash-Next's) entries;
//   (g) refused and failed restores keep no staged state (P3b);
//   (h) the global streams on demand-mapped pages (I6a): a rewind point past
//       the old 27.5k-token cap keeps its pages, a restore into another slot
//       maps them, writes after it stay apart, and whole allocation still
//       works;
//   (i) KVarN global visits (plan/inkling2/I5-DESIGN.md): the cases above
//       that do not count FP16 pages run again with kvarn-k4v2 records on
//       demand-mapped pages and FP16 planes, and an fp16 and a KVarN server
//       on one disk directory never reuse each other's checkpoints;
// and prints the checkpoint sizes of the real model (I4-AUDIT.md).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/models/inkling2/cache_adapter.hpp"
#include "src/models/inkling2/descriptor.hpp"
#include "src/models/inkling2/tests/cache/fake_engine.hpp"
#include "tests/cache/fake_adapter.hpp"
#include "tests/support/temporary_directory.hpp"

using namespace gufo;
using namespace gufo::server;
using gufo::cache::testing::FakeStream;
namespace ink = gufo::models::inkling2;

namespace {

int g_failed = 0;
#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failed;                                                          \
    }                                                                      \
  } while (0)

/// The KV storage of the engines MakeEngine creates (main runs the suite for
/// fp16 and kvarn-k4v2).
ink::KvType g_kv = ink::KvType::kFp16;

/// The identity lines runner.cpp's BuildIdentity writes for the KV storage.
cache::Identity InklingIdentity(ink::KvType kv) {
  const std::string text = "schema=inkling2-component-cache-v1\nstate_abi=" +
                           ink::Inkling2StateAbi(kv) + "\nartifact_id=test\n" +
                           ink::Inkling2KvIdentity(kv) + "\n";
  return cache::Identity(text.begin(), text.end());
}
cache::Identity InklingIdentity() {
  return InklingIdentity(g_kv);
}
// Another model's checkpoints in the same directory (Flash-Next's schema).
const cache::Identity kFlashNextIdentity = [] {
  const std::string text =
      "schema=qwen38-flash-next-continuation-v1\nartifact_id=test\n";
  return cache::Identity(text.begin(), text.end());
}();

struct State final : TextRunnerState {
  ink::Inkling2CacheAdapter& adapter;
  ink::Inkling2Slot& slot;
  State(ink::Inkling2CacheAdapter& a, ink::Inkling2Slot& s)
      : adapter(a), slot(s) {}
  void Invalidate() noexcept override { (void)adapter.Invalidate(slot); }
  [[nodiscard]] ink::Session& session() const { return slot.session(); }
};

/// The cache-facing half of the Inkling runner (runner.cpp): the same
/// descriptor, prefill steps, in-pass checkpoints and frontier checks, over
/// the fake engine.
class Runner final : public TextModelRunner {
public:
  Runner(std::shared_ptr<ink::Engine> engine, cache::Identity identity,
         bool in_pass = true)
      : engine_(std::move(engine)),
        identity_(std::move(identity)),
        in_pass_(in_pass) {}
  mutable ink::Inkling2CacheAdapter* adapter{};
  /// ContinuationDigest of the state each SelectNext reads.
  mutable std::vector<std::uint64_t> digests;
  mutable std::vector<std::size_t> pass_ends;
  mutable std::size_t through_calls{};

  TextRunnerDescriptor Descriptor() const override {
    auto d = ink::Inkling2Descriptor(engine_->max_context(), false, 8,
                                     identity_, engine_->kv_type());
    d.capabilities.in_pass_checkpoint = in_pass_;
    return d;
  }
  TextRunnerResourceClaim ResourceClaim() const override {
    return {.state_capacity_bytes = std::size_t{1} << 40,
            .per_request_state_bytes = engine_->session_bytes(),
            .retained_snapshot_capacity_bytes = std::size_t{1} << 30};
  }
  std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{TextExecutionPlanKind::kSerial, 1}};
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
  std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error("component runner");
  }
  bool UsesComponentCache() const override { return true; }
  std::unique_ptr<ComponentCacheResources> CreateComponentCacheResources(
      cache::ResourceLedger&) const override {
    auto r = std::make_unique<ComponentCacheResources>();
    r->adapter = std::make_unique<ink::Inkling2CacheAdapter>(
        engine_, identity_, true, engine_->ubatch());
    adapter = dynamic_cast<ink::Inkling2CacheAdapter*>(r->adapter.get());
    r->stream = []() -> std::unique_ptr<cache::Stream> {
      return std::make_unique<FakeStream>(true);
    };
    r->transfer_batch_size = 4;
    r->staging = [](std::size_t size) {
      auto data = std::make_shared<std::vector<std::uint8_t>>(size);
      return cache::StagingAllocation{data, *data};
    };
    r->copy_observed_rows = [](auto source, auto destination,
                               cache::Stream& stream) {
      return dynamic_cast<FakeStream&>(stream).Submit([source, destination] {
        std::memcpy(destination.data(), source.data(), destination.size());
        return cache::TransferResult::kSucceeded;
      });
    };
    return r;
  }
  std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& a, cache::Slot& slot) const override {
    auto& inkling = dynamic_cast<ink::Inkling2CacheAdapter&>(a);
    return std::make_unique<State>(inkling, inkling.AsSlot(slot));
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    if (dynamic_cast<State&>(state).session().position() != position)
      throw std::logic_error("restored position does not match the cache");
  }
  bool HasDecodeFrontier(const TextRunnerState& state) const override {
    return dynamic_cast<const State&>(state).session().has_logits();
  }
  TextPrefillStep Prefill(TextRunnerState& state,
                          std::span<const TextRunnerToken> prompt,
                          std::size_t offset,
                          std::size_t budget) const override {
    auto& s = dynamic_cast<State&>(state);
    if (offset != s.session().position() || offset >= prompt.size())
      throw std::logic_error("prefill offset does not match the session");
    const auto consumed = Consumed(prompt, offset, budget);
    const auto ids = Ids(prompt.subspan(offset, consumed));
    engine_->Forward(s.session(), ids);
    s.slot.block = ink::Block::kIdle;
    pass_ends.push_back(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }
  std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& s = dynamic_cast<const State&>(state);
    if (offset != s.session().position() || offset >= prompt.size())
      return std::nullopt;
    if (!engine_->CanCaptureInPass(offset, Consumed(prompt, offset, budget),
                                   boundary))
      return std::nullopt;
    return engine_->PrefillCheckpointScratchBytes();
  }
  TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    ++through_calls;
    auto& s = dynamic_cast<State&>(state);
    const auto consumed = Consumed(prompt, offset, budget);
    const auto ids = Ids(prompt.subspan(offset, consumed));
    const std::size_t boundaries[] = {boundary};
    const ink::Block blocks[] = {ink::Block::kIdle};
    s.adapter.PrefillThrough(s.slot, ids, boundaries, blocks, [&](std::size_t) {
      try {
        *checkpoint = capture();
      } catch (...) {
        checkpoint->reset();
      }
    });
    s.slot.block = ink::Block::kIdle;
    pass_ends.push_back(offset + consumed);
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }
  TextDecodeSelection SelectNext(TextRunnerState& state,
                                 sampling::SamplerState&) const override {
    auto& s = dynamic_cast<State&>(state);
    digests.push_back(ink::testing::ContinuationDigest(s.session()));
    const auto& logits = s.session().logits();
    if (logits.empty())
      throw std::runtime_error("no logits");
    const auto best = std::ranges::max_element(logits) - logits.begin();
    return {.token = static_cast<TextRunnerToken>(best), .piece = "x"};
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& s = dynamic_cast<State&>(state);
    engine_->Decode(s.session(), static_cast<std::int32_t>(token));
  }
  std::size_t CheckpointPosition(const TextRunnerState& state) const override {
    return dynamic_cast<const State&>(state).session().position();
  }

private:
  static constexpr std::size_t kMaxStepTokens = 4096;
  static std::size_t Consumed(std::span<const TextRunnerToken> prompt,
                              std::size_t offset, std::size_t budget) {
    return std::min<std::size_t>({prompt.size() - offset,
                                  std::max<std::size_t>(budget, 1),
                                  kMaxStepTokens});
  }
  static std::vector<std::int32_t> Ids(std::span<const TextRunnerToken> t) {
    return {t.begin(), t.end()};
  }
  std::shared_ptr<ink::Engine> engine_;
  cache::Identity identity_;
  bool in_pass_;
};

struct NoGuard final : cache::MutationGuard {
  void BeforeOverwrite(cache::ComponentId, cache::Rows, cache::Rows) override {}
  void BeforeRelease(cache::ComponentId, cache::Rows,
                     cache::Rows) noexcept override {}
};

std::shared_ptr<ink::Engine> MakeEngine(bool demand = true,
                                        std::uint32_t max_context = 4096,
                                        ink::KvType kv = g_kv) {
  return ink::testing::CreateFakeEngine({.max_context = max_context,
                                         .ubatch = 512,
                                         .vocab = 512,
                                         .demand = demand,
                                         .kv = kv});
}

/// The frontier of component `id` in `positions`.
cache::Rows RowsOf(std::span<const cache::ComponentPosition> positions,
                   cache::ComponentId id) {
  for (const auto& p : positions)
    if (p.id == id)
      return p.valid_rows;
  throw std::logic_error("no position for the component");
}

/// No write or read reached a remapped address before its barrier, and the
/// state code made no invalid map, unmap or reservation.
void ExpectCleanPages(const ink::Engine& engine) {
  const auto& pages = ink::testing::PagesOf(engine);
  CHECK(pages.violations == 0);
  CHECK(pages.errors == 0);
}

TextRunnerDiskCacheOptions Disk(const TemporaryDirectory& temp,
                                std::size_t step = 2048) {
  return {.directory = temp.path().string(),
          .capacity_bytes = std::size_t{6} << 30,
          .min_checkpoint_step_tokens = step};
}

std::vector<TextRunnerToken> Tokens(std::size_t n, TextRunnerToken first) {
  std::vector<TextRunnerToken> t(n);
  std::iota(t.begin(), t.end(), first);
  return t;
}
std::vector<TextRunnerToken> Join(std::vector<TextRunnerToken> a,
                                  const std::vector<TextRunnerToken>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

void Prefill(TextRunnerPool::Request& request) {
  while (!request.prefill_complete())
    (void)request.Prefill(4096);
}
std::vector<TextRunnerToken> Generate(TextRunnerPool::Request& request,
                                      std::size_t n) {
  std::vector<TextRunnerToken> out;
  for (std::size_t i = 0; i < n; ++i) {
    out.push_back(request.SelectNext().token);
    request.Advance();
  }
  return out;
}
bool WaitWritten(const TextRunnerPool& pool) {
  for (int i = 0; i < 2000; ++i) {
    if (!pool.HostWritesPending())
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}
bool WaitCached(const TextRunnerPool& pool,
                std::span<const TextRunnerToken> prompt, std::size_t tokens) {
  for (int i = 0; i < 2000; ++i) {
    if (pool.CachedPrefixTokens(prompt, nullptr) >= tokens)
      return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

/// One cold pass over `prompt` (no cache): the digest its first selection
/// reads and the first `n` tokens.
struct Cold {
  std::uint64_t digest{};
  std::vector<TextRunnerToken> tokens;
};
Cold RunCold(const std::shared_ptr<ink::Engine>& engine,
             const std::vector<TextRunnerToken>& prompt, std::size_t n = 6) {
  auto runner = std::make_shared<Runner>(engine, InklingIdentity(), false);
  TextRunnerPool pool(runner, 1);
  auto request =
      pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, false);
  Prefill(request);
  Cold cold;
  cold.tokens = Generate(request, n);
  cold.digest = runner->digests.front();
  request.Invalidate();
  return cold;
}
/// Checks a request served from the cache continues as the cold pass does:
/// the state its first selection reads (rows, window rings, convolution,
/// logits) and the tokens.
void ExpectCold(const Runner& runner, std::size_t digest_index,
                const std::vector<TextRunnerToken>& tokens, const Cold& cold) {
  CHECK(runner.digests.size() > digest_index);
  if (runner.digests.size() > digest_index)
    CHECK(runner.digests[digest_index] == cold.digest);
  CHECK(tokens ==
        std::vector<TextRunnerToken>(
            cold.tokens.begin(),
            cold.tokens.begin() + static_cast<std::ptrdiff_t>(std::min(
                                      tokens.size(), cold.tokens.size()))));
}

// ---- (a) -------------------------------------------------------------------

void CheckpointRestoresRingsAndRows(bool in_pass) {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-a");
  // 2,000: off a 1,024 multiple and inside a 512-token ubatch.
  constexpr std::size_t kStable = 2000;
  const auto prompt = Tokens(2600, 100);
  auto branch =
      Join({prompt.begin(), prompt.begin() + kStable}, Tokens(300, 50000));
  const auto cold = RunCold(engine, branch);
  {
    auto runner = std::make_shared<Runner>(engine, InklingIdentity(), in_pass);
    TextRunnerPool pool(runner, 1, Disk(temp));
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true, kStable);
    Prefill(request);
    if (in_pass)
      CHECK(runner->through_calls == 1);
    else
      CHECK(std::ranges::find(runner->pass_ends, kStable) !=
            runner->pass_ends.end());
    (void)Generate(request, 4);
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  }
  // After a restart the boundary restores from disk; the tail differs.
  auto runner = std::make_shared<Runner>(engine, InklingIdentity(), in_pass);
  TextRunnerPool pool(runner, 1, Disk(temp));
  auto request =
      pool.Acquire(branch, sampling::SamplingConfig{}, {}, {}, true, kStable);
  CHECK(request.cache_disk_hit());
  CHECK(request.cached_prompt_tokens() == kStable);
  Prefill(request);
  const auto tokens = Generate(request, 6);
  ExpectCold(*runner, 0, tokens, cold);
  std::printf(
      "(a) %s checkpoint at %zu tokens: restored %zu bytes in %.1f ms (CPU)\n",
      in_pass ? "in-pass" : "pass-end", kStable, request.cache_restore_bytes(),
      request.cache_restore_ms());
  request.Invalidate();
}

// ---- (b) -------------------------------------------------------------------

const ink::StateComponent& FirstWindow(const ink::StateLayout& layout,
                                       bool last = false) {
  const ink::StateComponent* found = nullptr;
  for (const auto& c : layout.components())
    if ((c.part == ink::Part::kKey || c.part == ink::Part::kValue) &&
        !c.global) {
      found = &c;
      if (!last)
        break;
    }
  if (found == nullptr)
    throw std::logic_error("no window component");
  return *found;
}

/// Restores every component of `from` into `to` in uneven pieces (private
/// states split inside rows, rows in two transfers) and validates.
bool RestoreInPieces(ink::Inkling2CacheAdapter& adapter, cache::Slot& from,
                     cache::Slot& to, FakeStream& stream) {
  const auto positions = adapter.Positions(from);
  adapter.BeginRestore(to, positions);
  for (const auto& c : adapter.layout().components()) {
    const auto& d = c.descriptor;
    const auto pos = RowsOf(positions, d.id);
    if (d.kind == cache::ComponentKind::kPrivateState) {
      std::vector<std::byte> bytes(d.state_bytes);
      (void)adapter.CapturePrivate(from, d.id, bytes, stream).Wait();
      const std::size_t cuts[] = {0, std::min<std::size_t>(777, bytes.size()),
                                  bytes.size() * 2 / 3, bytes.size()};
      // Out of order: last piece first.
      for (int i = 2; i >= 0; --i)
        if (cuts[i] < cuts[i + 1])
          (void)adapter
              .LoadPrivatePiece(to, d.id, cuts[i],
                                std::span<const std::byte>(bytes).subspan(
                                    cuts[i], cuts[i + 1] - cuts[i]),
                                stream)
              .Wait();
    } else {
      std::vector<std::byte> bytes(pos * d.row_bytes);
      (void)adapter.CopyRowsOut(from, d.id, 0, pos, bytes, stream).Wait();
      const auto mid = pos / 3;
      (void)adapter
          .CopyRowsIn(
              to, d.id, mid, pos,
              std::span<const std::byte>(bytes).subspan(mid * d.row_bytes),
              stream)
          .Wait();
      (void)adapter
          .CopyRowsIn(
              to, d.id, 0, mid,
              std::span<const std::byte>(bytes).first(mid * d.row_bytes),
              stream)
          .Wait();
    }
  }
  return adapter.Validate(to, positions);
}

void WindowStatesPadAndAlign() {
  auto engine = MakeEngine();
  ink::Inkling2CacheAdapter adapter(engine, InklingIdentity(), false,
                                    engine->ubatch());
  NoGuard guard;
  FakeStream stream(false);
  auto slot = adapter.CreateSlot(guard);
  auto copy = adapter.CreateSlot(guard);
  auto& session = adapter.GetSession(*slot);
  const auto& layout = adapter.layout();
  std::size_t at = 0;
  TextRunnerToken next = 7;
  // 700: before the first 1,024 rows; 1,024 exactly; 2,500: off a multiple;
  // 3,333: the 1,536-row rings wrapped twice.
  for (const std::size_t pos : {700U, 1024U, 2500U, 3333U}) {
    std::vector<std::int32_t> ids;
    for (; at < pos; ++at)
      ids.push_back(static_cast<std::int32_t>(next++ % 9973));
    engine->Forward(session, ids);
    CHECK(session.position() == pos);
    const auto first = ink::WindowFirstRow(pos);
    for (const bool last : {false, true}) {
      const auto& c = FirstWindow(layout, last);
      std::vector<std::byte> state(c.descriptor.state_bytes);
      (void)adapter.CapturePrivate(*slot, c.descriptor.id, state, stream)
          .Wait();
      std::vector<std::byte> rows((pos - first) * ink::kKvRowBytes);
      ink::SessionStateAccess::RowsOut(session, c.visit,
                                       c.part == ink::Part::kValue, first, pos,
                                       rows.data());
      CHECK(std::memcmp(state.data(), rows.data(), rows.size()) == 0);
      CHECK(std::all_of(
          state.begin() + static_cast<std::ptrdiff_t>(rows.size()), state.end(),
          [](std::byte b) { return b == std::byte{0}; }));
      // Pieces that split rows read the same bytes.
      std::vector<std::byte> piece(5000);
      for (const std::size_t offset :
           {std::size_t{0}, std::size_t{2047}, state.size() - piece.size()}) {
        (void)adapter
            .CapturePrivatePiece(*slot, c.descriptor.id, offset, piece, stream)
            .Wait();
        CHECK(std::memcmp(piece.data(), state.data() + offset, piece.size()) ==
              0);
      }
    }
    // A copy restored in pieces holds the same continuation state, and the
    // same tail keeps both equal.
    CHECK(adapter.Invalidate(*copy));
    CHECK(RestoreInPieces(adapter, *slot, *copy, stream));
    auto& restored = adapter.GetSession(*copy);
    CHECK(adapter.AsSlot(*copy).staged_bytes() == 0);
    CHECK(ink::testing::ContinuationDigest(restored) ==
          ink::testing::ContinuationDigest(session));
    const std::vector<std::int32_t> tail(37, 4242);
    engine->Forward(restored, tail);
    const auto restored_digest = ink::testing::ContinuationDigest(restored);
    // Restore + tail equals one pass over the whole history.
    auto replay = adapter.CreateSlot(guard);
    {
      std::vector<std::int32_t> all;
      TextRunnerToken t = 7;
      for (std::size_t i = 0; i < pos; ++i)
        all.push_back(static_cast<std::int32_t>(t++ % 9973));
      all.insert(all.end(), tail.begin(), tail.end());
      engine->Forward(adapter.GetSession(*replay), all);
    }
    CHECK(ink::testing::ContinuationDigest(adapter.GetSession(*replay)) ==
          restored_digest);
  }
  std::puts("(b) window states: zero padding, 1,024-row alignment, pieces");
}

// ---- live frontier, persistence queue
// ----------------------------------------

void LiveFrontierContinuesInPlace() {
  auto engine = MakeEngine();
  const auto prompt = Tokens(1300, 200);
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 2);
  std::vector<TextRunnerToken> frontier;
  {
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
    Prefill(request);
    frontier = Join(prompt, Generate(request, 10));
    (void)request.Commit();
  }
  // The next turn repeats the reply verbatim: the slot continues in place
  // (decode rows and window rings included), with no restore.
  const auto next = Join(frontier, Tokens(50, 91000));
  const auto cold = RunCold(engine, next);
  runner->digests.clear();
  auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
  CHECK(request.cached_prompt_tokens() == frontier.size());
  CHECK(!request.cache_disk_hit());
  const auto metrics = request.component_cache_metrics();
  CHECK(metrics && metrics->reuse == "live" && metrics->restored_bytes == 0);
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 6), cold);
  request.Invalidate();
  std::puts("live frontier continued in place");
}

void FullPersistenceQueueSupersedes() {
  // A lease held on one slot keeps the writer idle while the other slot
  // captures more unrelated checkpoints than the queue holds: the newest
  // supersedes the oldest pending one instead of being refused (7f5d13bb).
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-queue");
  std::optional<cache::PersistenceQueueStats> stats;
  std::vector<std::vector<TextRunnerToken>> prompts;
  {
    auto runner = std::make_shared<Runner>(engine, InklingIdentity());
    TextRunnerPool pool(runner, 2, Disk(temp));
    {
      auto held =
          pool.Acquire(Tokens(64, 1), sampling::SamplingConfig{}, {}, {}, true);
      for (TextRunnerToken i = 0; i < 12; ++i) {
        prompts.push_back(Tokens(300, 100000 + i * 1000));
        auto request = pool.Acquire(prompts.back(), sampling::SamplingConfig{},
                                    {}, {}, true);
        Prefill(request);
        const auto metrics = request.Commit();
        if (metrics.component_cache && metrics.component_cache->persistence)
          stats = metrics.component_cache->persistence;
      }
      CHECK(stats && stats->superseded > 0 && stats->pinned_bytes == 0);
      held.Invalidate();
    }
    CHECK(WaitWritten(pool));
  }
  // After a restart, the newest boundary is on disk.
  auto restarted = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool reopened(restarted, 1, Disk(temp));
  CHECK(reopened.CachedPrefixTokens(prompts.back(), nullptr) ==
        prompts.back().size());
  std::printf("persistence queue: %llu superseded of %llu accepted\n",
              static_cast<unsigned long long>(stats ? stats->superseded : 0),
              static_cast<unsigned long long>(stats ? stats->accepted : 0));
}

// ---- (c) -------------------------------------------------------------------

void BranchPointIsLearnedAndShared() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-c");
  constexpr std::size_t kShared = 1800;
  const auto shared = Tokens(kShared, 100);
  const auto a = Join(shared, Tokens(800, 60000));
  const auto b = Join(shared, Tokens(800, 70000));
  const auto c = Join(shared, Tokens(600, 80000));
  const auto cold = RunCold(engine, c);
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 2, Disk(temp));
  {
    auto request = pool.Acquire(a, sampling::SamplingConfig{}, {}, {}, true);
    Prefill(request);
    (void)Generate(request, 2);
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  }
  {
    // The second conversation reveals the branch point: its prefill stops
    // there and keeps a checkpoint.
    runner->pass_ends.clear();
    auto request = pool.Acquire(b, sampling::SamplingConfig{}, {}, {}, true);
    CHECK(request.cached_prompt_tokens() == 0);
    Prefill(request);
    CHECK(std::ranges::find(runner->pass_ends, kShared) !=
          runner->pass_ends.end());
    (void)Generate(request, 2);
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  }
  CHECK(WaitCached(pool, std::span(shared), kShared));
  // A third conversation restores the shared prefix from that checkpoint.
  runner->digests.clear();
  auto request = pool.Acquire(c, sampling::SamplingConfig{}, {}, {}, true);
  CHECK(request.cached_prompt_tokens() == kShared);
  CHECK(request.cache_disk_hit());
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 6), cold);
  request.Invalidate();
  std::puts("(c) learned branch point restored by a third conversation");
}

// ---- (d), (e) --------------------------------------------------------------

/// A client that re-renders each reply (without reasoning): every new prompt
/// diverges inside the generated tokens, after the previous stable boundary.
struct DroppingChat {
  static constexpr std::size_t kOpening = 8;
  std::vector<TextRunnerToken> prompt;
  std::size_t stable{};
  TextRunnerToken next{20000};
  void Turn(std::size_t user_tokens) {
    std::vector<TextRunnerToken> turn(
        prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(stable));
    if (!prompt.empty())
      for (int i = 0; i < 6; ++i)
        turn.push_back(next++);  // the rendered reply
    for (std::size_t i = 0; i < user_tokens; ++i)
      turn.push_back(next++);
    stable = turn.size();
    for (std::size_t i = 0; i < kOpening; ++i)
      turn.push_back(900 + static_cast<TextRunnerToken>(i));
    prompt = turn;
  }
};

void EditedReplyRewindsToItsBoundary() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-d");
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 2, Disk(temp, 4096));
  DroppingChat chat;
  chat.Turn(1300);  // past the first 1,024 rows: full windows
  {
    auto first = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                              true, chat.stable);
    Prefill(first);
    (void)Generate(first, 5);
    (void)first.Commit();
  }
  CHECK(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  for (int turn = 1; turn < 4; ++turn) {
    const auto previous = chat.stable;
    chat.Turn(100);
    const auto cold = RunCold(engine, chat.prompt);
    runner->digests.clear();
    runner->pass_ends.clear();
    const auto through = runner->through_calls;
    auto request = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                                true, chat.stable);
    CHECK(request.cached_prompt_tokens() == previous);
    // The first edited reply is found on disk; later turns rewind in place.
    CHECK(request.cache_disk_hit() == (turn == 1));
    const auto metrics = request.component_cache_metrics();
    CHECK(metrics && metrics->reuse == (turn == 1 ? "disk" : "rewind"));
    Prefill(request);
    // This turn's stable boundary is captured for its rewind point: inside
    // the pass (Inkling's in-pass checkpoint) or at a pass end.
    CHECK(runner->through_calls == through + 1 ||
          std::ranges::find(runner->pass_ends, chat.stable) !=
              runner->pass_ends.end());
    ExpectCold(*runner, 0, Generate(request, 5), cold);
    (void)request.Commit();
  }
  std::puts("(d) rewind points keep each edited turn's boundary");
}

// ---- (h) demand-mapped pages (plan/inkling2/I6A-DESIGN.md) ---------------

/// A rewind point deeper than the 27.5k tokens that host copies of every row
/// allowed (I4-AUDIT.md §3): its rows are the session's retained pages.
void DeepRewindKeepsPages() {
  auto engine = MakeEngine(true, 32768);
  const TemporaryDirectory temp("gufo-inkling2-cache-h1");
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 1, Disk(temp, 4096));
  DroppingChat chat;
  chat.Turn(30000);
  {
    auto first = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                              true, chat.stable);
    Prefill(first);
    (void)Generate(first, 5);
    (void)first.Commit();
  }
  CHECK(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  const auto& pages = *engine->state_pages();
  // The first rewritten turn restores from disk and keeps its boundary as a
  // rewind point (past 30,000 tokens); the second restores that point.
  for (int turn = 1; turn < 3; ++turn) {
    const auto previous = chat.stable;
    chat.Turn(100);
    const auto cold = RunCold(engine, chat.prompt);
    runner->digests.clear();
    const auto before = pages.counts();
    auto request = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                                true, chat.stable);
    const auto after = pages.counts();
    const auto metrics = request.component_cache_metrics();
    CHECK(request.cached_prompt_tokens() == previous);
    CHECK(metrics && metrics->reuse == (turn == 1 ? "disk" : "rewind"));
    if (turn == 2) {
      // Every complete page stays in place; only the page each of the 16
      // streams' boundary lies in is copied (KVarN: each record region's
      // page of the last complete group, when it is not full).
      const std::size_t regions = engine->context_regions();
      const std::size_t complete =
          ink::IsKvarn(g_kv) ? ink::KvarnRecordRows(previous) /
                                   engine->kvarn_format().groups_per_page
                             : previous / 1024;
      CHECK(after.kept - before.kept >= regions * complete);
      CHECK(after.swaps - before.swaps <= regions);
      std::printf(
          "(h) rewind point at %zu tokens: %llu pages kept in place, "
          "%llu copied\n",
          previous, static_cast<unsigned long long>(after.kept - before.kept),
          static_cast<unsigned long long>(after.swaps - before.swaps));
    }
    Prefill(request);
    ExpectCold(*runner, 0, Generate(request, 5), cold);
    (void)request.Commit();
  }
  ExpectCleanPages(*engine);
}

/// A rewind point of one slot restored into another maps its pages; the
/// writes of both sessions afterwards leave each other's rows alone.
void RewindPointOfAnotherSlot() {
  auto engine = MakeEngine();
  ink::Inkling2CacheAdapter adapter(engine, InklingIdentity(), false,
                                    engine->ubatch());
  NoGuard guard;
  auto a = adapter.CreateSlot(guard);
  auto b = adapter.CreateSlot(guard);
  auto& sa = adapter.GetSession(*a);
  const auto prompt = Tokens(2600, 700);
  engine->Forward(sa, std::vector<std::int32_t>(prompt.begin(), prompt.end()));
  // What the cache does for a rewind point: retain the complete chunks,
  // copy the rest.
  const auto positions = adapter.Positions(*a);
  FakeStream stream(true);
  struct Piece {
    cache::ComponentId id;
    cache::Rows first, end;
    std::shared_ptr<const void> owner;
    std::vector<std::byte> host;
  };
  std::vector<Piece> pieces;
  for (const auto& c : adapter.layout().components()) {
    const auto& d = c.descriptor;
    if (d.kind == cache::ComponentKind::kPrivateState) {
      Piece p{d.id, 0, 0, {}, std::vector<std::byte>(d.state_bytes)};
      (void)adapter.CapturePrivate(*a, d.id, p.host, stream).Wait();
      pieces.push_back(std::move(p));
      continue;
    }
    CHECK(adapter.RetainsRows(d.id));
    const cache::Rows rows = RowsOf(positions, d.id);
    const cache::Rows chunk = d.rows_per_chunk;
    cache::Rows f = 0;
    for (; f + chunk <= rows; f += chunk) {
      auto r = adapter.RetainRows(*a, d.id, f, f + chunk);
      CHECK(r.owner != nullptr && r.bytes == chunk * d.row_bytes);
      pieces.push_back({d.id, f, f + chunk, std::move(r.owner), {}});
    }
    if (f < rows) {
      Piece tail{
          d.id, f, rows, {}, std::vector<std::byte>((rows - f) * d.row_bytes)};
      (void)adapter.CopyRowsOut(*a, d.id, f, rows, tail.host, stream).Wait();
      pieces.push_back(std::move(tail));
    }
  }
  const auto digest_a = ink::testing::ContinuationDigest(sa);
  const auto before = engine->state_pages()->counts();
  adapter.BeginRestore(*b, positions);
  for (const auto& p : pieces) {
    const auto& d = adapter.layout().Component(p.id).descriptor;
    if (d.kind == cache::ComponentKind::kPrivateState)
      (void)adapter.LoadPrivate(*b, p.id, p.host, stream).Wait();
    else if (p.owner)
      (void)adapter
          .CopyRowsIn(*b, p.id, p.first, p.end,
                      {static_cast<const std::byte*>(p.owner.get()),
                       (p.end - p.first) * d.row_bytes},
                      stream)
          .Wait();
    else
      (void)adapter.CopyRowsIn(*b, p.id, p.first, p.end, p.host, stream).Wait();
  }
  CHECK(adapter.Validate(*b, positions));
  auto& sb = adapter.GetSession(*b);
  CHECK(ink::testing::ContinuationDigest(sb) == digest_a);
  const auto after = engine->state_pages()->counts();
  if (ink::IsKvarn(g_kv)) {
    // 2,600 tokens: 19 records, one full page per region, mapped.
    CHECK(ink::KvarnRecordRows(2600) == 19);
    CHECK(after.swaps - before.swaps == engine->context_regions());
    CHECK(after.live_pages == before.live_pages);
  } else {
    // Pages 0 and 1 of each stream are a's, mapped; page 2 is a private copy.
    CHECK(after.swaps - before.swaps == 16 * 3);
    CHECK(after.live_pages - before.live_pages == 16);
  }
  // Both continue differently; each keeps its own continuation.
  const std::vector<std::int32_t> ta(600, 11), tb(600, 12);
  engine->Forward(sa, ta);
  engine->Forward(sb, tb);
  const auto da = ink::testing::ContinuationDigest(sa);
  const auto db = ink::testing::ContinuationDigest(sb);
  CHECK(da != db);
  auto c = adapter.CreateSlot(guard);
  auto& sc = adapter.GetSession(*c);
  engine->Forward(sc, std::vector<std::int32_t>(prompt.begin(), prompt.end()));
  engine->Forward(sc, tb);
  CHECK(ink::testing::ContinuationDigest(sc) == db);
  // Resets return every page; the retained ones go with the pieces.
  for (auto* slot : {a.get(), b.get(), c.get()})
    CHECK(adapter.Invalidate(*slot));
  CHECK(engine->state_pages()->counts().live_pages > 0);
  pieces.clear();
  engine->state_pages()->Reap();
  CHECK(engine->state_pages()->counts().live_pages == 0);
  ExpectCleanPages(*engine);
  std::puts("(h) another slot's rewind point: pages mapped, writes separate");
}

/// Whole allocation (no virtual memory): the same cache behaviour, rows
/// copied as before.
void WholeStateRewinds() {
  auto engine = MakeEngine(false);
  CHECK(!engine->demand_mapped());
  const TemporaryDirectory temp("gufo-inkling2-cache-h");
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 1, Disk(temp, 4096));
  DroppingChat chat;
  chat.Turn(1300);
  {
    auto first = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                              true, chat.stable);
    Prefill(first);
    (void)Generate(first, 5);
    (void)first.Commit();
  }
  CHECK(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  for (int turn = 1; turn < 3; ++turn) {
    chat.Turn(100);
    const auto cold = RunCold(engine, chat.prompt);
    runner->digests.clear();
    auto request = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                                true, chat.stable);
    const auto metrics = request.component_cache_metrics();
    CHECK(metrics && metrics->reuse == (turn == 1 ? "disk" : "rewind"));
    Prefill(request);
    ExpectCold(*runner, 0, Generate(request, 5), cold);
    (void)request.Commit();
  }
  CHECK(engine->state_pages()->counts().created == 0);
  std::puts("(h) whole allocation: rewind points copy rows as before");
}

void IdleWriteBackResumesAfterRestart() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-e1");
  const auto prompt = Tokens(1500, 300);
  std::vector<TextRunnerToken> frontier;
  {
    auto runner = std::make_shared<Runner>(engine, InklingIdentity());
    TextRunnerPool pool(runner, 2, Disk(temp));
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
    Prefill(request);
    // Past the 64 tokens a frontier must lead every checkpoint by.
    frontier = Join(prompt, Generate(request, 80));
    (void)request.Commit();
    CHECK(WaitWritten(pool));
    CHECK(pool.WriteBackIdle(std::chrono::hours(1)) == 0);
    CHECK(pool.WriteBackIdle(std::chrono::milliseconds(0)) == 1);
    CHECK(WaitWritten(pool));
    CHECK(pool.WriteBackIdle(std::chrono::milliseconds(0)) == 0);
  }
  // The frontier the model generated (decode rows past the prompt) restores.
  const auto next = Join(frontier, Tokens(50, 90000));
  const auto cold = RunCold(engine, next);
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 2, Disk(temp));
  auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
  CHECK(request.cache_disk_hit());
  CHECK(request.cached_prompt_tokens() >= frontier.size() - 1);
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 6), cold);
  request.Invalidate();
  std::puts("(e) idle write-back: the last turn resumes after a restart");
}

void IdleRewindIsReleased() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-e2");
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  // A small disk step: every stable boundary is published (covered).
  TextRunnerPool pool(runner, 2, Disk(temp, 64));
  DroppingChat chat;
  const auto turn = [&] {
    auto request = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                                true, chat.stable);
    Prefill(request);
    (void)Generate(request, 5);
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  };
  chat.Turn(1300);
  turn();
  chat.Turn(100);
  turn();
  CHECK(pool.ReleaseIdleRewinds(std::chrono::hours(1)) == 0);
  CHECK(
      WaitCached(pool, std::span(chat.prompt).first(chat.stable), chat.stable));
  CHECK(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 1);
  CHECK(pool.ReleaseIdleRewinds(std::chrono::milliseconds(0)) == 0);
  // The next edited turn restores the released boundary from disk.
  const auto boundary = chat.stable;
  chat.Turn(100);
  const auto cold = RunCold(engine, chat.prompt);
  runner->digests.clear();
  auto request = pool.Acquire(chat.prompt, sampling::SamplingConfig{}, {}, {},
                              true, chat.stable);
  CHECK(request.cache_disk_hit());
  CHECK(request.cached_prompt_tokens() == boundary);
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 5), cold);
  request.Invalidate();
  std::puts("(e) idle rewind release: the boundary restores from disk");
}

// ---- (f) -------------------------------------------------------------------

void DiskRoundTripAndIdentity() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-f");
  constexpr std::size_t kBoundary = 1500;
  const auto prompt = Tokens(kBoundary, 500);
  const auto next = Join(prompt, Tokens(100, 40000));
  const auto cold = RunCold(engine, next);
  {
    auto runner = std::make_shared<Runner>(engine, InklingIdentity());
    TextRunnerPool pool(runner, 1, Disk(temp));
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
    Prefill(request);
    // No decode: the prompt end is the only checkpoint (the shutdown write
    // of the live frontier is the same boundary).
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  }
  {
    // Same directory, another model's identity (same layout): nothing of
    // Inkling's is reused.
    auto runner = std::make_shared<Runner>(engine, kFlashNextIdentity);
    TextRunnerPool pool(runner, 1, Disk(temp));
    CHECK(pool.CachedPrefixTokens(next, nullptr) == 0);
    auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
    CHECK(request.cached_prompt_tokens() == 0 && !request.cache_hit());
    request.Invalidate();
  }
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 1, Disk(temp));
  auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
  CHECK(request.cache_disk_hit());
  CHECK(request.cached_prompt_tokens() == kBoundary);
  // The payload is every private state (80 window states included) plus the
  // 16 global streams' rows (KVarN: the 8 visits' records).
  const auto& layout = runner->adapter->layout();
  const auto boundary_positions = layout.Positions(kBoundary);
  std::size_t rows = 0;
  for (const auto& c : layout.components())
    if (c.descriptor.kind == cache::ComponentKind::kAppendRows)
      rows +=
          RowsOf(boundary_positions, c.descriptor.id) * c.descriptor.row_bytes;
  const auto expected = layout.PrivateBytes() + rows;
  std::printf(
      "(f) disk restore of %zu tokens: %zu bytes (private %zu + rows "
      "%zu)\n",
      kBoundary, request.cache_restore_bytes(), layout.PrivateBytes(), rows);
  CHECK(request.cache_restore_bytes() == expected);
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 6), cold);
  request.Invalidate();
}

// ---- (g) -------------------------------------------------------------------

void RefusedRestoresKeepNoStagedState() {
  auto engine = MakeEngine();
  ink::Inkling2CacheAdapter adapter(engine, InklingIdentity(), false,
                                    engine->ubatch());
  NoGuard guard;
  FakeStream stream(false);
  auto source = adapter.CreateSlot(guard);
  auto target = adapter.CreateSlot(guard);
  std::vector<std::int32_t> ids(1700);
  std::iota(ids.begin(), ids.end(), 3);
  engine->Forward(adapter.GetSession(*source), ids);
  const auto positions = adapter.Positions(*source);
  auto& slot = adapter.AsSlot(*target);
  const auto& layout = adapter.layout();
  // 1. Every window state but the last staged, then Validate: refused, and
  //    the 2 MiB states it staged are gone.
  adapter.BeginRestore(*target, positions);
  const auto& last = FirstWindow(layout, true);
  for (const auto& c : layout.components()) {
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        c.descriptor.id == last.descriptor.id)
      continue;
    std::vector<std::byte> bytes(c.descriptor.state_bytes);
    (void)adapter.CapturePrivate(*source, c.descriptor.id, bytes, stream)
        .Wait();
    (void)adapter.LoadPrivate(*target, c.descriptor.id, bytes, stream).Wait();
  }
  CHECK(slot.staged_bytes() > 78 * ink::kWindowStateBytes);
  CHECK(!adapter.Validate(*target, positions));
  CHECK(slot.staged_bytes() == 0);
  CHECK(!slot.IsValid());
  {
    std::vector<std::byte> bytes(last.descriptor.state_bytes);
    bool threw = false;
    try {
      (void)adapter.LoadPrivate(*target, last.descriptor.id, bytes, stream);
    } catch (const std::logic_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  CHECK(adapter.Invalidate(*target));
  CHECK(slot.IsValid() && slot.session().position() == 0);
  // 2. A failed load latches failure and drops what was staged.
  adapter.BeginRestore(*target, positions);
  for (const auto& c : layout.components()) {
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        c.part == ink::Part::kConv)
      continue;
    std::vector<std::byte> bytes(c.descriptor.state_bytes);
    (void)adapter.CapturePrivate(*source, c.descriptor.id, bytes, stream)
        .Wait();
    (void)adapter.LoadPrivate(*target, c.descriptor.id, bytes, stream).Wait();
  }
  CHECK(slot.staged_bytes() > 0);
  ink::testing::FailNextLoad();
  for (const auto& c : layout.components()) {
    if (c.part != ink::Part::kConv)
      continue;
    std::vector<std::byte> bytes(c.descriptor.state_bytes);
    (void)adapter.CapturePrivate(*source, c.descriptor.id, bytes, stream)
        .Wait();
    bool threw = false;
    try {
      (void)adapter.LoadPrivate(*target, c.descriptor.id, bytes, stream);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  CHECK(slot.staged_bytes() == 0);
  CHECK(!adapter.Validate(*target, positions));
  CHECK(slot.staged_bytes() == 0);
  CHECK(adapter.Invalidate(*target));
  // 3. Metadata of another ring size: refused, nothing staged.
  adapter.BeginRestore(*target, positions);
  for (const auto& c : layout.components()) {
    if (c.descriptor.kind == cache::ComponentKind::kPrivateState) {
      std::vector<std::byte> bytes(c.descriptor.state_bytes);
      (void)adapter.CapturePrivate(*source, c.descriptor.id, bytes, stream)
          .Wait();
      if (c.part == ink::Part::kMeta) {
        ink::StateMeta meta;
        std::memcpy(&meta, bytes.data(), sizeof meta);
        meta.ring_rows += 1;
        std::memcpy(bytes.data(), &meta, sizeof meta);
      }
      (void)adapter.LoadPrivate(*target, c.descriptor.id, bytes, stream).Wait();
    } else {
      const auto pos = RowsOf(positions, c.descriptor.id);
      std::vector<std::byte> bytes(pos * c.descriptor.row_bytes);
      (void)adapter.CopyRowsOut(*source, c.descriptor.id, 0, pos, bytes, stream)
          .Wait();
      (void)adapter.CopyRowsIn(*target, c.descriptor.id, 0, pos, bytes, stream)
          .Wait();
    }
  }
  CHECK(!adapter.Validate(*target, positions));
  CHECK(slot.staged_bytes() == 0);
  CHECK(adapter.Invalidate(*target));
  // 4. The slot still restores exactly afterwards.
  CHECK(RestoreInPieces(adapter, *source, *target, stream));
  CHECK(slot.staged_bytes() == 0);
  CHECK(ink::testing::ContinuationDigest(slot.session()) ==
        ink::testing::ContinuationDigest(adapter.GetSession(*source)));
  std::puts("(g) refused and failed restores keep no staged state");
}

void CorruptCheckpointFallsBackToColdPrefill() {
  auto engine = MakeEngine();
  const TemporaryDirectory temp("gufo-inkling2-cache-g");
  const auto prompt = Tokens(1200, 700);
  const auto next = Join(prompt, Tokens(40, 30000));
  const auto cold = RunCold(engine, next);
  {
    auto runner = std::make_shared<Runner>(engine, InklingIdentity());
    TextRunnerPool pool(runner, 1, Disk(temp));
    auto request =
        pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
    Prefill(request);
    (void)request.Commit();
    CHECK(WaitWritten(pool));
  }
  std::size_t corrupted = 0;
  for (const auto& entry :
       std::filesystem::recursive_directory_iterator(temp.path())) {
    if (!entry.is_regular_file() ||
        entry.path().parent_path().filename() != "private")
      continue;
    std::fstream bytes(entry.path(),
                       std::ios::in | std::ios::out | std::ios::binary);
    bytes.seekg(static_cast<std::streamoff>(entry.file_size() / 2));
    char byte = 0;
    bytes.read(&byte, 1);
    byte = static_cast<char>(byte ^ 0x5a);
    bytes.seekp(static_cast<std::streamoff>(entry.file_size() / 2));
    bytes.write(&byte, 1);
    ++corrupted;
  }
  CHECK(corrupted > 0);
  auto runner = std::make_shared<Runner>(engine, InklingIdentity());
  TextRunnerPool pool(runner, 1, Disk(temp));
  auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
  CHECK(!request.cache_hit());
  Prefill(request);
  ExpectCold(*runner, 0, Generate(request, 6), cold);
  request.Invalidate();
  std::puts("(g) a corrupted checkpoint falls back to a cold prefill");
}

// ---- sizes ----------------------------------------------------------------

void PrintCheckpointSizes() {
  ink::Inkling2Config config;  // the real vocabulary (200,058)
  for (const std::uint32_t il : {5U, 11U, 17U, 23U})
    config.global_layer[il] = true;
  for (const bool drafter : {false, true}) {
    const ink::StateLayout layout(config, 1024 + 4096, drafter);
    std::size_t window = 0, other = 0, row_bytes = 0, rings = 0, streams = 0;
    for (const auto& c : layout.components()) {
      const auto& d = c.descriptor;
      if (d.kind == cache::ComponentKind::kAppendRows) {
        row_bytes += d.row_bytes;
        ++streams;
      } else if (c.part == ink::Part::kKey || c.part == ink::Part::kValue) {
        window += d.state_bytes;
        ++rings;
      } else {
        other += d.state_bytes;
      }
    }
    CHECK(window + other == layout.PrivateBytes());
    std::printf(
        "sizes%s: %zu window states = %zu bytes, other private = %zu bytes, "
        "%zu global streams = %zu bytes/token (%zu per 1,024 tokens)\n",
        drafter ? " (DSpark)" : "", rings, window, other, streams, row_bytes,
        row_bytes * 1024);
    if (!drafter) {
      CHECK(rings == 80 && streams == 16);
      CHECK(window == 80 * ink::kWindowStateBytes);
      CHECK(layout.PrivateBytes() == 172406312);
      CHECK(row_bytes == 32768);
    }
  }
  // KVarN: 8 record streams of one group per row and 8 planes of 1.5 MiB.
  for (const auto kv : {ink::KvType::kKvarnK4V2, ink::KvType::kKvarnK4V4,
                        ink::KvType::kKvarnK6V6}) {
    const ink::StateLayout layout(config, 1024 + 4096, false, kv);
    std::size_t records = 0, planes = 0, group_bytes = 0;
    for (const auto& c : layout.components()) {
      if (c.part == ink::Part::kKvarnRecords) {
        ++records;
        group_bytes += c.descriptor.row_bytes;
        CHECK(c.descriptor.rows_per_chunk == 1);
      } else if (c.part == ink::Part::kKvarnPlane) {
        ++planes;
        CHECK(c.descriptor.state_bytes == ink::kKvarnPlaneStateBytes);
      }
    }
    CHECK(records == 8 && planes == 8);
    CHECK(group_bytes == 8 * ink::KvarnFormatOf(kv).group_bytes);
    CHECK(layout.PrivateBytes() == 172406312 + 8 * ink::kKvarnPlaneStateBytes);
    std::printf(
        "sizes %s: private = %zu bytes, %zu record streams = %zu bytes per "
        "128 tokens (%zu per 1,024 tokens)\n",
        std::string(ink::KvTypeName(kv)).c_str(), layout.PrivateBytes(),
        records, group_bytes, group_bytes * 8);
  }
}

// ---- (i) KVarN -------------------------------------------------------------

/// An fp16 server and a KVarN server on the same directory: neither restores
/// the other's checkpoints (identity and component layout carry the type).
void KvTypesNeverMix() {
  const auto prompt = Tokens(1500, 300);
  const auto next = Join(prompt, Tokens(100, 30000));
  for (const auto writer : {ink::KvType::kFp16, ink::KvType::kKvarnK4V2}) {
    const auto reader = writer == ink::KvType::kFp16 ? ink::KvType::kKvarnK4V2
                                                     : ink::KvType::kFp16;
    const TemporaryDirectory temp("gufo-inkling2-cache-i");
    {
      auto engine = MakeEngine(true, 4096, writer);
      auto runner =
          std::make_shared<Runner>(engine, InklingIdentity(writer), false);
      TextRunnerPool pool(runner, 1, Disk(temp));
      auto request =
          pool.Acquire(prompt, sampling::SamplingConfig{}, {}, {}, true);
      Prefill(request);
      (void)request.Commit();
      CHECK(WaitWritten(pool));
      CHECK(pool.CachedPrefixTokens(next, nullptr) == prompt.size());
    }
    auto engine = MakeEngine(true, 4096, reader);
    auto runner =
        std::make_shared<Runner>(engine, InklingIdentity(reader), false);
    TextRunnerPool pool(runner, 1, Disk(temp));
    CHECK(pool.CachedPrefixTokens(next, nullptr) == 0);
    auto request = pool.Acquire(next, sampling::SamplingConfig{}, {}, {}, true);
    CHECK(request.cached_prompt_tokens() == 0 && !request.cache_hit());
    request.Invalidate();
  }
  // Identical identity bytes with another layout still refuse: the
  // component layout version and the checkpoint metadata name the type.
  auto fp16 = MakeEngine(true, 4096, ink::KvType::kFp16);
  auto kvarn = MakeEngine(true, 4096, ink::KvType::kKvarnK4V2);
  ink::Inkling2CacheAdapter a(fp16, InklingIdentity(ink::KvType::kFp16), false,
                              fp16->ubatch());
  ink::Inkling2CacheAdapter b(kvarn, InklingIdentity(ink::KvType::kFp16), false,
                              kvarn->ubatch());
  CHECK(a.Components().size() == b.Components().size());
  bool versions_differ = false, rows_differ = false;
  for (std::size_t i = 0; i < b.Components().size(); ++i) {
    versions_differ |= b.Components()[i].layout_version != 1;
    rows_differ |= b.Components()[i].row_bytes != a.Components()[i].row_bytes;
  }
  CHECK(versions_differ && rows_differ);
  std::puts("(i) fp16 and KVarN checkpoints never mix");
}

/// KVarN tails across a rewind into a reopened group, group ends exactly at a
/// pass end, and restores at a group end: restore + tail equals one pass.
void KvarnTailsAtGroupEnds() {
  auto engine = MakeEngine();
  ink::Inkling2CacheAdapter adapter(engine, InklingIdentity(), false,
                                    engine->ubatch());
  NoGuard guard;
  FakeStream stream(false);
  // Past one record page of every type (1,280 to 2,432 positions).
  for (const std::size_t pos : {127U, 128U, 255U, 256U, 640U, 1000U, 1280U,
                                1792U, 2048U, 2432U, 2433U, 2600U, 3500U}) {
    auto slot = adapter.CreateSlot(guard);
    auto copy = adapter.CreateSlot(guard);
    auto& session = adapter.GetSession(*slot);
    std::vector<std::int32_t> ids(pos);
    std::iota(ids.begin(), ids.end(), 17);
    // Prompt chunks that end on group ends, then single decode steps.
    const std::size_t split = pos > 300 ? 256 : pos / 2;
    engine->Forward(session, std::span(ids).first(split));
    for (std::size_t i = split; i < pos; ++i)
      engine->Decode(session, ids[i]);
    const auto tail = ink::SessionStateAccess::KvarnTailOf(session);
    CHECK(tail.flushed_end == std::max<std::size_t>(128, pos / 128 * 128));
    CHECK(tail.written_end == pos);
    CHECK(RestoreInPieces(adapter, *slot, *copy, stream));
    auto& restored = adapter.GetSession(*copy);
    CHECK(ink::testing::ContinuationDigest(restored) ==
          ink::testing::ContinuationDigest(session));
    const auto restored_tail = ink::SessionStateAccess::KvarnTailOf(restored);
    CHECK(restored_tail.flushed_end == tail.flushed_end);
    const std::vector<std::int32_t> more(300, 77);
    engine->Forward(restored, more);
    engine->Forward(session, more);
    CHECK(ink::testing::ContinuationDigest(restored) ==
          ink::testing::ContinuationDigest(session));
  }
  ExpectCleanPages(*engine);
  std::puts("(i) KVarN tails at group ends restore exactly");
}

}  // namespace

/// The cases that hold for any KV storage.
void CommonCases(bool fp16) {
  WindowStatesPadAndAlign();
  RefusedRestoresKeepNoStagedState();
  // KVarN captures in-pass only at ubatch ends (D-I5-3).
  if (fp16)
    CheckpointRestoresRingsAndRows(true);
  CheckpointRestoresRingsAndRows(false);
  LiveFrontierContinuesInPlace();
  FullPersistenceQueueSupersedes();
  BranchPointIsLearnedAndShared();
  EditedReplyRewindsToItsBoundary();
  IdleWriteBackResumesAfterRestart();
  IdleRewindIsReleased();
  DiskRoundTripAndIdentity();
  CorruptCheckpointFallsBackToColdPrefill();
  RewindPointOfAnotherSlot();
  WholeStateRewinds();
  DeepRewindKeepsPages();
}

int main() {
  PrintCheckpointSizes();
  CommonCases(true);
  g_kv = ink::KvType::kKvarnK4V2;
  std::puts("-- kvarn-k4v2 --");
  CommonCases(false);
  KvarnTailsAtGroupEnds();
  // k4v4 and k6v6 hold fewer groups per page: restores across pages.
  for (const auto kv : {ink::KvType::kKvarnK4V4, ink::KvType::kKvarnK6V6}) {
    g_kv = kv;
    std::printf("-- %s --\n", std::string(ink::KvTypeName(kv)).c_str());
    KvarnTailsAtGroupEnds();
    CheckpointRestoresRingsAndRows(false);
    DiskRoundTripAndIdentity();
    EditedReplyRewindsToItsBoundary();
    DeepRewindKeepsPages();
  }
  g_kv = ink::KvType::kFp16;
  KvTypesNeverMix();
  std::puts(g_failed == 0 ? "inkling2 cache tree test: OK"
                          : "inkling2 cache tree test: FAILED");
  return g_failed == 0 ? 0 : 1;
}
