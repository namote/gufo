// Gufo text runner for Inkling 2 Mini: component cache (cache_adapter.*,
// state_layout.*) with prefix reuse and the disk cache, --sessions N with
// per-session memory claims, batched decode across sessions.
//
// This fork: ported from upstream's ext::TextModelRunner to the server's
// TextModelRunner. Reasoning streams
// in its control tokens' spelling, which the HTTP splitter ends at
// (framing.hpp); tools and response formats use the native dialect (D1).
// Speculative decoding: DSpark (--dspark-model), verified exactly (see
// DecodeStep).
//
// M5: image input. The mmproj (--mmproj) is encoded by VisionEncoder; the
// prompt carries <|content_image|>, one placeholder token per image row,
// <|end_message|>, and Prefill injects the rows in place of the placeholders'
// embeddings (Engine::Forward InputRows). The cache identity carries the
// content hash of every image.
#include "src/models/inkling2/runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/sha256.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/core/adapt/abliteration.hpp"
#include "src/core/logging.hpp"
#include "src/core/speculative/verification_loop.hpp"
#include "src/ext/session_state.hpp"
#include "src/ext/session_state_hip.hpp"
#include "src/models/inkling2/cache_adapter.hpp"
#include "src/models/inkling2/descriptor.hpp"
#include "src/models/inkling2/dspark_policy.hpp"
#include "src/models/inkling2/engine.hpp"
#include "src/models/inkling2/framing.hpp"
#include "src/models/inkling2/image_cache.hpp"
#include "src/models/inkling2/text/gguf_meta.hpp"
#include "src/models/inkling2/text/gufo_adapter.hpp"
#include "src/models/inkling2/typical.hpp"
#include "src/models/inkling2/vision/vision_encoder.hpp"

namespace gufo::models::inkling2 {
namespace {

namespace g = ::gufo::server;
namespace ga = ::inkling2::text::gufo_adapter;

/// Layer groups one pass may be split into (48 visits; the host caps it by pass
/// length).
constexpr std::size_t kMaxLayerGroups = 16;

struct Inkling2PromptContext;

class Inkling2State final : public g::TextRunnerState {
public:
  Inkling2State(Inkling2Slot& slot, cache::Adapter& adapter)
      : slot_(&slot),
        session_(&slot.session()),
        adapter_(&adapter),
        block(slot.block) {}
  void Invalidate() noexcept override { (void)adapter_->Invalidate(*slot_); }
  [[nodiscard]] Session& session() const { return *session_; }
  [[nodiscard]] Inkling2Slot& slot() const { return *slot_; }
  [[nodiscard]] Inkling2CacheAdapter& adapter() const {
    return static_cast<Inkling2CacheAdapter&>(*adapter_);
  }
  /// Where the generated text stands inside the model's block structure (see
  /// Piece()). Lives in the slot: it is part of a checkpoint's metadata.
  Block& block;
  /// A reasoning budget closed the thought: no second thinking block may open
  /// (the model reopens one right after the forced close). Per request.
  bool budget_closed{false};
  /// A thought of this turn closed. With a call required no second one may
  /// open (Select): a model that decides against the call thinks again
  /// instead, past the one reasoning span the parsers know, until the token
  /// limit. With tools it may call, a second thought often plans the call, so
  /// it stays. Per request.
  bool thought_closed{false};
  /// A text block of this turn opened (framing state; no longer read since
  /// every thought streams, #1427). Per request.
  bool content_streamed{false};
  /// A call is required: after a header the model writes a thought (unless
  /// a budget closed it) or one declared function name
  /// (the tokens the template writes for it), then the invoke token (see
  /// Select). Token ids of each declared name (of every request that may
  /// call one; see Piece()), as the template writes it, and the name tokens
  /// written since the last header.
  bool call_required{false};
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  std::vector<g::TextRunnerToken> call_prefix;
  /// The request may call a tool and no response format constrains the
  /// answer: text after a header that is not a declared name may still head a
  /// call (the model sometimes writes one of its own action verbs there,
  /// "read" before {"name":"edit"}, or a command, "cat /tmp/app.py"), so it is
  /// held back until the block shows whether it is a call or text (see
  /// ContinuesName()).
  bool header_names{false};
  /// The request's images (set by SetPromptContext; null for a text-only
  /// prompt).
  std::shared_ptr<const Inkling2PromptContext> prompt;
  /// DSpark: the token a cycle selected after its last kept row (drawing from
  /// the request's sampler) but did not emit; the next cycle emits it first,
  /// and SelectNext returns it. Per request.
  std::optional<g::TextDecodeSelection> pending;
  DsparkBackoff backoff;
  /// Copy drafts: the request's committed tokens (prompt and generated, valid
  /// when `history_ok`) and their index. They only propose: every token is
  /// still the one verification selects. Per request.
  std::vector<std::int32_t> history;
  bool history_ok{false};
  speculative::PromptLookup<std::int32_t> lookup;
  CopyBackoff copy_backoff;
  /// Wide copies (a request decoding alone): `copy_run` when the last cycle's
  /// copied proposals were all kept (the next cycle copies first);
  /// `copy_rows` the rows a copy may verify (kNarrowRows, doubling to
  /// Engine::kMaxVerifyRows after two whole copies of that width in a row,
  /// back to kNarrowRows after any rejected copy).
  bool copy_run{false};
  int copy_rows{0};
  int copy_streak{0};
  /// Polled between a prefill pass's visits (Engine::Forward).
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  CancellationCheck cancelled;
  [[nodiscard]] g::TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->allocated_bytes(),
            .temporary_scratch_bytes = 0};
  }

private:
  Inkling2Slot* slot_;
  Session* session_;
  cache::Adapter* adapter_;
};

/// The device-loss probe (as HipTextModelRunner's in inference_backend.cpp):
/// a four-byte device buffer and a private stream from load, so probing a
/// lost context needs no allocation. HIP context loss is sticky: after a GPU
/// reset even this memset fails with a hard error. Only such an error marks
/// the device lost; a memset still pending at the deadline may be queued
/// behind long kernels on the shared hardware queues, so it counts as usable.
/// Used by the scheduler thread only.
class DeviceProbe {
public:
  using Status = g::TextModelRunner::DeviceProbeStatus;
  DeviceProbe() {
    if (const auto e = hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking);
        e != hipSuccess)
      throw std::runtime_error(std::string("inkling2: device probe stream: ") +
                               hipGetErrorString(e));
    if (const auto e = hipMalloc(&buffer_, sizeof(std::uint32_t));
        e != hipSuccess) {
      (void)hipStreamDestroy(stream_);
      throw std::runtime_error(
          std::string("inkling2: device probe allocation: ") +
          hipGetErrorString(e));
    }
  }
  ~DeviceProbe() {
    (void)hipFree(buffer_);
    (void)hipStreamDestroy(stream_);
  }
  DeviceProbe(const DeviceProbe&) = delete;
  DeviceProbe& operator=(const DeviceProbe&) = delete;

  [[nodiscard]] Status Poll() {
    // (the memset is a device call outside the engine mutex)
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    if (!pending_) {
      // Clear the failed work unit's thread-local error before probing.
      (void)hipGetLastError();
      if (hipMemsetAsync(buffer_, 0, sizeof(std::uint32_t), stream_) !=
              hipSuccess ||
          hipGetLastError() != hipSuccess)
        return Status::kLost;
      pending_ = true;
    }
    const auto status = hipStreamQuery(stream_);
    if (status == hipErrorNotReady)
      return Status::kPending;
    pending_ = false;
    return status == hipSuccess ? Status::kUsable : Status::kLost;
  }
  [[nodiscard]] bool Usable() {
    constexpr auto kTimeout = std::chrono::seconds(5);
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    for (;;) {
      const auto status = Poll();
      if (status == Status::kUsable)
        return true;
      if (status == Status::kLost)
        return false;
      if (std::chrono::steady_clock::now() >= deadline) {
        g::Logger::Warn("scheduler", "event=device_probe_timeout timeout_s=" +
                                         std::to_string(kTimeout.count()));
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

private:
  hipStream_t stream_ = nullptr;
  void* buffer_ = nullptr;
  bool pending_ = false;
};

/// Threads that stay up between decode steps for the requests' token
/// selections (a host sampler pass over the vocabulary per sampled row).
/// Run(n, f) calls f(0 .. n - 1) once each: the caller starts at once and the
/// workers take the indices left as they wake, so short work never waits for
/// a thread. One Run at a time; a second caller runs its indices alone.
class LanePool {
public:
  explicit LanePool(unsigned threads) {
    for (unsigned i = 0; i < threads; ++i)
      threads_.emplace_back([this] { Work(); });
  }
  ~LanePool() {
    {
      const std::lock_guard lock(mutex_);
      stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_)
      t.join();
  }
  LanePool(const LanePool&) = delete;
  LanePool& operator=(const LanePool&) = delete;

  template<class F>
  void Run(std::size_t n, F&& f) {
    std::unique_lock owner(owner_, std::try_to_lock);
    if (n < 2 || !owner.owns_lock() || threads_.empty()) {
      for (std::size_t k = 0; k < n; ++k)
        f(k);
      return;
    }
    struct alignas(128) Cursor {
      std::atomic<std::size_t> next{0};
    } cursor;
    std::exception_ptr failure;
    std::mutex failure_mutex;
    const auto share = [&] {
      for (;;) {
        const std::size_t k = cursor.next.fetch_add(1);
        if (k >= n)
          return;
        try {
          f(k);
        } catch (...) {
          const std::lock_guard lock(failure_mutex);
          if (!failure)
            failure = std::current_exception();
        }
      }
    };
    using Share = decltype(share);
    {
      const std::lock_guard lock(mutex_);
      invoke_ = [](const void* self) { (*static_cast<const Share*>(self))(); };
      argument_ = &share;
      open_ = true;
      ++generation_;
    }
    wake_.notify_all();
    share();
    {
      // workers that wake from here on find the run closed
      std::unique_lock lock(mutex_);
      open_ = false;
      done_.wait(lock, [&] { return active_ == 0; });
    }
    if (failure)
      std::rethrow_exception(failure);
  }

private:
  void Work() {
    std::uint64_t seen = 0;
    std::unique_lock lock(mutex_);
    for (;;) {
      wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_)
        return;
      seen = generation_;
      if (!open_)
        continue;
      const auto invoke = invoke_;
      const void* argument = argument_;
      ++active_;
      lock.unlock();
      invoke(argument);
      lock.lock();
      if (--active_ == 0)
        done_.notify_one();
    }
  }

  std::mutex owner_, mutex_;
  std::condition_variable wake_, done_;
  std::vector<std::thread> threads_;
  void (*invoke_)(const void*){nullptr};
  const void* argument_{nullptr};
  std::size_t active_{0};
  std::uint64_t generation_{0};
  bool open_{false}, stop_{false};
};

Inkling2State& Require(g::TextRunnerState& s) {
  auto* p = dynamic_cast<Inkling2State*>(&s);
  if (p == nullptr)
    throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}
const Inkling2State& Require(const g::TextRunnerState& s) {
  const auto* p = dynamic_cast<const Inkling2State*>(&s);
  if (p == nullptr)
    throw std::logic_error("text runner state is not Inkling 2 Mini");
  return *p;
}

/// One image of a request: its decoded pixels and, once a prefill needs them,
/// its encoder rows (both shared through the runner's ImageCache).
struct ImageEntry {
  std::shared_ptr<const DecodedImage> image;
  std::size_t first = 0;  // prompt index of the first placeholder token
  std::size_t count = 0;  // rows = placeholder tokens
  // Set by Inkling2Runner::EnsureRows (under `mutex`).
  std::mutex mutex;
  std::shared_ptr<const ImageRows> rows;
};

/// What a request tells the runner beyond its tokens (SetPromptContext).
struct Inkling2PromptContext final : g::TextPromptContext {
  bool call_required{false};
  std::vector<std::vector<g::TextRunnerToken>> call_names;
  /// Any text after a header may head a call (see Inkling2State).
  bool header_names{false};
  std::vector<std::unique_ptr<ImageEntry>> images;
  /// The request's stacked LoRA adapters; null without a `lora` member.
  std::shared_ptr<const adapt::SessionLoras> lora;
  /// The prompt's tokens, for copy drafts (a request whose whole prompt is
  /// restored from the cache never prefills).
  std::vector<std::int32_t> tokens;
  /// Tool names and the call requirement come from the request, not its
  /// tokens. Image rows sit at token positions. Copy drafts only propose, so
  /// another tokenization of the same text costs drafts, never output (and
  /// prefill replaces the copy history with the tokens it ran). Upstream
  /// #1427.
  [[nodiscard]] bool TokenizationIndependent() const override {
    return images.empty();
  }
};

std::vector<std::int32_t> ToIds(std::span<const g::TextRunnerToken> t) {
  return {t.begin(), t.end()};
}

class Inkling2Runner final : public g::TextModelRunner {
public:
  using MakeResources = decltype(Inkling2RunnerOptions::make_cache_resources);
  Inkling2Runner(std::shared_ptr<Engine> engine,
                 std::unique_ptr<::inkling2::text::Tokenizer> tok,
                 std::uint32_t max_context, cache::Identity identity,
                 bool durable, MakeResources make_resources,
                 std::unique_ptr<vision::VisionEncoder> vision = nullptr,
                 std::string vision_identity = {}, int max_draft = 0,
                 std::size_t sessions = 1)
      : make_resources_(std::move(make_resources)),
        engine_(std::move(engine)),
        ppb_(engine_->pages_per_block()),
        tok_(std::move(tok)),
        max_context_(max_context),
        identity_(std::move(identity)),
        durable_(durable),
        vision_(std::move(vision)),
        vision_identity_(std::move(vision_identity)),
        max_draft_(max_draft),
        decode_batch_capacity_(
            std::clamp<std::size_t>(sessions, 1, Engine::kMaxDecodeBatch)) {
    namespace d = ::inkling2::text::dialect;
    const auto id = [&](std::string_view spelling) {
      const auto t = tok_->FindSpecial(spelling);
      return t ? static_cast<g::TextRunnerToken>(*t)
               : g::TextRunnerToken{0xFFFFFFFFu};
    };
    t_header_ = id(d::kHeader);
    t_text_ = id(d::kContentText);
    t_thinking_ = id(d::kThinking);
    t_end_message_ = id(d::kEndMessage);
    t_invoke_ = id(d::kInvokeJson);
    ft_ = {.header = t_header_,
           .text = t_text_,
           .thinking = t_thinking_,
           .end_message = t_end_message_,
           .invoke = t_invoke_};
  }

  /// The loaded `--lora` adapters (Inkling2Loras); null without any.
  [[nodiscard]] std::shared_ptr<const adapt::LoraRegistry> Loras() const {
    return engine_->loras();
  }

  // ---- descriptor, claim, plans ----
  [[nodiscard]] g::TextRunnerDescriptor Descriptor() const override {
    // Sampling defaults (the official generation config) are the server's
    // kInkling2 preset (text_sampling_defaults.hpp); passes are unsplit.
    return Inkling2Descriptor(
        max_context_, engine_->batch_capable(), decode_batch_capacity_,
        durable_ ? identity_ : cache::Identity{}, engine_->kv_type());
  }
  [[nodiscard]] g::TextRunnerResourceClaim ResourceClaim() const override {
    g::TextRunnerResourceClaim c;
    c.resident_weights_bytes = engine_->weight_bytes();
    // One session = its device KV (8 global visits x max_context rows + 40
    // rings) + conv history. The host multiplies by --sessions and checks the
    // product against state_capacity_bytes, so a
    // --sessions/--context pair that cannot fit is refused at load with a
    // message that names both.
    // Demand-mapped (I6A-DESIGN.md §3.3): the growing K/V rows are admitted
    // per request through RowBlocks(); the claim keeps the fixed part and
    // the pages of the admission margin.
    c.per_request_state_bytes =
        engine_->demand_mapped()
            ? engine_->session_bytes() - engine_->demand_mapped_bytes() +
                  kRowBlockMargin * ppb_ * mem::kPageBytes
            : engine_->session_bytes();
    // Activations and MoE staging are shared by all sessions and already
    // allocated by the engine.
    c.temporary_scratch_bytes = 0;
    if (vision_) {  // the encoder's weights (~0.65 GB as f16) and its workspace
                    // for a 4096-token image
      c.resident_weights_bytes =
          c.resident_weights_bytes.value_or(0) + vision_->device_bytes();
      c.temporary_scratch_bytes = c.temporary_scratch_bytes.value_or(0) +
                                  kVisionScratchBytes + ImageCache::kRowsBytes;
    }
    std::size_t free_bytes = 0, total_bytes = 0;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      c.state_capacity_bytes = free_bytes;
    c.retained_snapshot_capacity_bytes = g::HostSnapshotBudgetBytes();
    c.retained_snapshot_ceiling_bytes = g::HostSnapshotCeilingBytes();
    c.requires_device_runtime_lock = true;
    return c;
  }
  // ---- demand-mapped state: row admission (I6A-DESIGN.md §3.3) ----
  // One block is 1,024 rows of every global K/V stream (one page each).
  // Called on the scheduler thread, which also runs the model: pages whose
  // last checkpoint dropped are unmapped here first.
  [[nodiscard]] RowBlockPool RowBlocks() const override {
    if (!engine_->demand_mapped())
      return {};
    auto& pages = *engine_->state_pages();
    pages.Reap();
    const auto ppb = ppb_;
    const auto counts = pages.counts();
    const auto blocks =
        RowBlocksOf(counts.capacity_pages, pages.AvailablePages(), ppb);
    return {.total_blocks = blocks.total_blocks,
            .free_blocks = blocks.free_blocks,
            .block_rows = engine_->block_rows(),
            .row_guard_rows = Session::kKvMarginRows,
            .checkpoint_blocks_retained = true,
            .progressive_row_admission = true};
  }
  void ReserveRowBlocks(g::TextRunnerState& state,
                        std::size_t rows) const override {
    if (!engine_->demand_mapped())
      return;
    auto& session = Require(state).session();
    auto* memory = session.state();
    if (memory == nullptr)
      return;
    const auto ppb = ppb_;
    const auto want = PagesToReserve(rows, max_context_, Session::kKvMarginRows,
                                     session.mapped_pages(), ppb,
                                     kRowBlockMargin, engine_->block_rows());
    if (!memory->ReserveTo(want))
      throw std::length_error(
          "inkling2: state memory: " + std::to_string(want) + " pages for " +
          std::to_string(rows) +
          " rows are not available (host memory or the state ledger)");
    const auto counts = engine_->state_pages()->counts();
    g::Logger::Info("cache",
                    "event=kv_rows_reserved rows=" + std::to_string(rows) +
                        " pages=" + std::to_string(want) +
                        " mapped=" + std::to_string(session.mapped_pages()) +
                        " live=" + std::to_string(counts.live_pages) +
                        " reserved=" + std::to_string(counts.reserved_pages) +
                        " capacity=" + std::to_string(counts.capacity_pages));
  }
  void ReleaseRowBlocks(g::TextRunnerState& state) const noexcept override {
    if (!engine_->demand_mapped())
      return;
    if (auto* memory = Require(state).session().state())
      memory->ReleaseReservation();
  }
  [[nodiscard]] std::string MemoryReport(
      const g::TextRunnerState& state) const override {
    const auto& session = Require(state).session();
    std::ostringstream out;
    out << "session_fixed_bytes=" << session.allocated_bytes()
        << " session_state_pages=" << session.mapped_pages();
    if (engine_->demand_mapped()) {
      const auto c = engine_->state_pages()->counts();
      out << " state_live_pages=" << c.live_pages
          << " state_reserved_pages=" << c.reserved_pages
          << " state_capacity_pages=" << c.capacity_pages
          << " state_graveyard_pages=" << c.graveyard_pages
          << " state_floor_bytes=" << c.floor_bytes << " state_cows=" << c.cows
          << " state_kept=" << c.kept << " state_swaps=" << c.swaps
          << " state_settles=" << c.settles
          << " state_settle_ms=" << c.settle_ms
          << " state_refused_floor=" << c.refused_floor
          << " state_refused_capacity=" << c.refused_capacity;
    }
    return out.str();
  }

  [[nodiscard]] std::vector<g::TextExecutionPlan> SupportedPlans()
      const override {
    // Batched decode: one weight pass for up to Engine kMaxDecodeBatch
    // sessions (AdvanceBatch).
    std::vector<g::TextExecutionPlan> plans{
        {.kind = g::TextExecutionPlanKind::kSerial, .physical_width = 1}};
    if (engine_->batch_capable())
      for (std::size_t w = 2; w <= decode_batch_capacity_; ++w)
        plans.push_back(
            {.kind = g::TextExecutionPlanKind::kBatched, .physical_width = w});
    return plans;
  }

  // ---- block framing ----
  // See framing.hpp. A grammar sees each token's own bytes, so it never
  // allows <|content_text|>: under a response format the model writes its
  // answer right after the header (unless a thought came first). Decode()
  // stays literal.
  // Block framing (framing.hpp).
  [[nodiscard]] std::string Piece(const Inkling2State& st,
                                  g::TextRunnerToken token) const {
    return inkling2::Piece(ft_, st, token, [this](std::uint32_t id) {
      return tok_->TokenBytes(id);
    });
  }
  /// Header text held back at the end of generation (upstream #1451): a
  /// header the model wrote last, or a selected token that continued it and
  /// was not advanced, is the block's text after all.
  [[nodiscard]] std::string HeldText(
      const g::TextRunnerState& state,
      std::optional<g::TextRunnerToken> unadvanced) const override {
    return inkling2::HeldText(
        ft_, Require(state),
        unadvanced ? std::optional<std::uint32_t>(*unadvanced) : std::nullopt,
        [this](std::uint32_t id) { return tok_->TokenBytes(id); });
  }
  // ---- text front-end (src/text) ----
  /// Grammars see each token's own bytes (control tokens spelled out), as
  /// upstream's runner.
  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(tok_->VocabSize()),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              std::string(tok_->TokenBytes(id)), tok_->IsStop(id)};
        });
  }
  /// The streamed call spelling (stream_dialect.hpp): tools, tool_choice and
  /// response formats are constrained and parsed in Inkling's own dialect.
  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kJsonBlocks;
  }
  /// A turn is a list of blocks: the model can think again after an answer
  /// block, which streams as a later thought (framing.hpp) and replays from
  /// ChatMessage::parts in place (gufo_adapter.hpp OrderedParts, #1427).
  [[nodiscard]] bool ReplaysTurnBlocks() const override { return true; }
  /// The turn's first thought (framing.hpp ThoughtTokens); the prompt never
  /// opens one, so the host's </think> count does not apply.
  [[nodiscard]] std::optional<std::size_t> CountReasoningTokens(
      std::span<const g::TextRunnerToken> generated) const override {
    return ThoughtTokens(ft_, generated);
  }
  /// Grammars see the tokens' own bytes. The prompt already wrote the
  /// thought's header, so the model opens it with <|content_thinking|> alone
  /// (the streamed opener would make it write a second header, or skip the
  /// thought), and closes it with the answer block's framing, which the
  /// streamed text drops. A call written after the thought ends the phase at
  /// its header.
  [[nodiscard]] std::optional<ReasoningGrammarMarkup> ReasoningGrammarMarkers(
      const g::ChatRequest&) const override {
    return ReasoningGrammarMarkup{
        std::string(::inkling2::text::dialect::kThinking),
        std::string(::inkling2::text::dialect::kReasoningClose)};
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return ga::BudgetTags();
  }
  [[nodiscard]] bool IsControlToken(g::TextRunnerToken token) const override {
    return tok_->IsSpecial(token);
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tok_->VocabSize());
  }
  [[nodiscard]] std::vector<g::TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = tok_->Encode(text, true);
    return {ids.begin(), ids.end()};
  }
  [[nodiscard]] std::optional<std::vector<g::TextRunnerToken>>
  RenderAndTokenize(const g::ChatRequest& request) const override {
    return ga::RenderAndTokenize(*tok_, request);
  }
  /// The cache snapshots the prompt before the assistant framing this runner
  /// appends when reasoning is off (<|message_model|><|content_text|> ...): the
  /// next turn writes those tokens as part of the assistant message, so a
  /// checkpoint that includes them can never be reused.
  /// The chat template's text for /apply-template: the renderer PreparePrompt
  /// tokenizes, control tokens spelled out.
  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const g::ChatRequest& request) const override {
    ::inkling2::text::Rendered rendered;
    std::string err;
    if (!::inkling2::text::RenderChat(
            ga::ToMessages(request), ga::ToTools(request),
            ga::ToRenderOptions(request), &rendered, &err))
      throw std::invalid_argument(err);
    return rendered.Text();
  }

  [[nodiscard]] std::optional<g::TextPreparedPrompt> PreparePrompt(
      const g::ChatRequest& request) const override {
    // Images: decode them all first (the row count of each sets how many
    // placeholders the template writes), in the order the template renders them
    // (message order, then part order).
    std::vector<std::unique_ptr<ImageEntry>> images;
    for (const auto& message : request.messages) {
      for (const auto& part : message.images) {
        if (!vision_)
          throw std::invalid_argument(
              "image input requires the model's mmproj (--mmproj)");
        if (!part.bytes || part.bytes->empty())
          throw std::invalid_argument("empty image");
        auto entry = std::make_unique<ImageEntry>();
        const bool low =
            part.detail == tokenization::ChatMessage::ImageDetail::kLow;
        entry->image = image_cache_.Decoded(part.bytes, low, [&] {
          auto out = std::make_shared<DecodedImage>();
          // Gufo's decoder (PNG, JPEG, WebP; display orientation, RGB8), the
          // one that validated the upload.
          try {
            const core::Image decoded = core::DecodeImage(*part.bytes);
            out->pixels.w = static_cast<int>(decoded.width);
            out->pixels.h = static_cast<int>(decoded.height);
            out->pixels.rgb = decoded.pixels;
            // detail: low caps the longer side at 512 pixels (at most 13 x 13
            // = 169 rows), as Gufo's Qwen path does.
            if (low)
              vision::ShrinkToFit(&out->pixels, kLowDetailMaxSide);
          } catch (const std::exception& e) {
            throw std::invalid_argument(std::string("image decode failed: ") +
                                        e.what());
          }
          crypto::Sha256Hasher h;
          const std::uint64_t dims[2] = {
              static_cast<std::uint64_t>(out->pixels.w),
              static_cast<std::uint64_t>(out->pixels.h)};
          h.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
          h.Update(out->pixels.rgb);
          out->digest = h.Finish();
          return std::shared_ptr<const DecodedImage>(std::move(out));
        });
        entry->count =
            static_cast<std::size_t>(vision::VisionEncoder::CountTokens(
                entry->image->pixels.w, entry->image->pixels.h));
        images.push_back(std::move(entry));
      }
    }
    std::vector<std::size_t> counts;
    for (const auto& e : images)
      counts.push_back(e->count);
    ::inkling2::text::PromptTokens pt;
    auto tokens = request.raw_prompt
                      ? std::optional(Tokenize(*request.raw_prompt))
                      : ga::RenderAndTokenize(*tok_, request, &counts, &pt);
    if (!tokens)
      return std::nullopt;
    const std::size_t framing =
        request.raw_prompt ? 0 : ga::GenerationFramingTokens(request);
    const std::size_t prefix =
        framing != 0 && tokens->size() > framing ? tokens->size() - framing : 0;
    auto context = std::make_shared<Inkling2PromptContext>();
    if (max_draft_ > 0)
      context->tokens.assign(tokens->begin(), tokens->end());
    context->call_required = ga::CallRequired(request);
    if (!request.tools.empty() &&
        request.tool_choice != g::ChatRequest::ToolChoice::kNone) {
      for (const auto& tool : request.tools) {
        std::vector<::inkling2::text::TokenId> ids;
        tok_->EncodeOrdinary(tool.name, &ids);
        context->call_names.emplace_back(ids.begin(), ids.end());
      }
      context->header_names = request.response_format == nullptr;
    }
    if (!images.empty()) {
      // The placeholders of image k are the next images[k]->count entries of
      // pt.image_positions.
      std::size_t at = 0;
      for (auto& e : images) {
        if (at + e->count > pt.image_positions.size())
          throw std::logic_error("image placeholders lost");
        e->first = pt.image_positions[at];
        at += e->count;
      }
      if (at != pt.image_positions.size())
        throw std::logic_error("image placeholders left over");
      // Cache identity: SHA-256 over the encoder identity and, per image, its
      // position, row count and pixels. The tokens (placeholders) are a
      // separate key, so a prefix reuses state only when its images are the
      // same pixels at the same positions. A boundary at or before image k's
      // first row keeps the identity of the images before it (see
      // PrefixInputIdentity).
      crypto::Sha256Hasher running;
      const auto feed = [&](const void* p, std::size_t n) {
        running.Update({static_cast<const std::uint8_t*>(p), n});
      };
      feed(vision_identity_.data(), vision_identity_.size());
      for (const auto& e : images) {
        const auto before = running.Digest();
        context->cache_prefixes.push_back(
            {e->first,
             e == images.front()
                 ? std::vector<std::uint8_t>{}
                 : std::vector<std::uint8_t>(before.begin(), before.end())});
        const std::uint64_t pos[2] = {e->first, e->count};
        feed(pos, sizeof pos);
        feed(e->image->digest.data(), e->image->digest.size());
      }
      const auto full = running.Finish();
      context->cache_identity.assign(full.begin(), full.end());
      context->images = std::move(images);
    }
    // `lora`: the text and every image-prefix cache identity are salted
    // with the selection's identity (domain gufo-session-adapt-v1), as the
    // Qwen runtimes salt theirs, so no state is shared across adapter
    // choices. Without it nothing changes.
    if (!request.lora.empty()) {
      const auto registry = engine_->loras();
      if (!registry)
        throw std::invalid_argument("no LoRA adapter is loaded (--lora)");
      auto loras = std::make_shared<const adapt::SessionLoras>(
          registry->Select(request.lora));
      context->cache_identity = adapt::AbliterationInputIdentity(
          context->cache_identity, loras->identity);
      for (auto& prefix : context->cache_prefixes)
        prefix.identity =
            adapt::AbliterationInputIdentity(prefix.identity, loras->identity);
      context->lora = std::move(loras);
    }
    // A text-only request without drafts, tools or adapters needs no
    // context: the cache then treats it as plain tokens. An image-free
    // context still allows live-frontier alignment
    // (TokenizationIndependent()).
    const bool plain = context->images.empty() && context->tokens.empty() &&
                       !context->call_required && context->call_names.empty() &&
                       !context->lora;
    return g::TextPreparedPrompt{
        .tokens = std::move(*tokens),
        .context = plain ? nullptr : std::move(context),
        .cache_prefix_tokens = prefix};
  }
  /// Counts without GPU work: the images are decoded for their row counts,
  /// never encoded. (The base class counts through its own PreparePrompt, which
  /// refuses images.)
  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const g::ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  void SetPromptContext(
      g::TextRunnerState& state,
      std::shared_ptr<const g::TextPromptContext> context) const override {
    const auto* c = dynamic_cast<const Inkling2PromptContext*>(context.get());
    auto& st = Require(state);
    // The request's adapters (its cache identity carries them, so a
    // restored or live state was computed with the same ones).
    engine_->ConfigureLora(st.session(), c != nullptr ? c->lora : nullptr);
    st.prompt =
        c != nullptr && !c->images.empty()
            ? std::static_pointer_cast<const Inkling2PromptContext>(context)
            : nullptr;
    st.budget_closed = false;
    st.thought_closed = false;
    st.content_streamed = false;
    st.call_required = c != nullptr && c->call_required;
    st.call_names = c != nullptr ? c->call_names : decltype(st.call_names){};
    st.header_names = c != nullptr && c->header_names;
    st.call_prefix.clear();
    st.pending.reset();
    st.backoff = {};
    st.copy_backoff = {};
    st.copy_run = false;
    st.copy_rows = 0;
    st.copy_streak = 0;
    st.history_ok = c != nullptr && !c->tokens.empty();
    if (st.history_ok)
      st.history = c->tokens;
    else
      st.history.clear();
    st.lookup.Clear();
    st.lookup.BeginRequest();
  }
  [[nodiscard]] g::OutputPhase InitialOutputState(
      const g::ChatRequest&) const override {
    // The prompt ends with the assistant header and the model chooses the
    // block: a thought, an answer or a call. No effort level turns thinking
    // off (level 0 is the minimum, per the model card), so reasoning "off"
    // only lowers the effort and the model may still think.
    return g::OutputPhase::kAuto;
  }
  [[nodiscard]] std::string Decode(
      std::span<const g::TextRunnerToken> tokens) const override {
    return tok_->Decode(std::span<const ::inkling2::text::TokenId>(
        tokens.data(), tokens.size()));
  }

  // ---- state ----
  /// The server's HIP backing (snapshot arenas, staging, transfer streams)
  /// around this model's adapter.
  [[nodiscard]] std::unique_ptr<g::ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const override {
    if (!make_resources_)
      throw std::logic_error("inkling2: no component-cache backing");
    return make_resources_(std::make_unique<Inkling2CacheAdapter>(
        engine_, identity_, durable_, engine_->ubatch()));
  }
  [[nodiscard]] std::unique_ptr<g::TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<Inkling2State>(static_cast<Inkling2Slot&>(slot),
                                           adapter);
  }
  void ReconcileComponentState(g::TextRunnerState& state,
                               std::size_t position) const override {
    // The adapter's Validate set the frontier; the runner only checks it agrees
    // with the cache.
    if (Require(state).session().position() != position)
      throw std::logic_error(
          "Inkling 2 Mini restored position does not match the cache frontier");
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const g::TextRunnerState& state) const override {
    return Require(state).session().has_logits();
  }

  // ---- execution ----
  [[nodiscard]] g::TextPrefillStep Prefill(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = Require(state);
    if (offset != st.session().position())
      throw std::logic_error(
          "Inkling 2 Mini prefill offset does not match the session position");
    if (offset >= prompt.size())
      throw std::logic_error("Inkling 2 Mini prefill has no input");
    const std::size_t consumed = std::min<std::size_t>(
        {prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1),
         kMaxStepTokens});
    const auto ids = ToIds(prompt.subspan(offset, consumed));
    // This fork's scheduler runs unsplit passes (one layer group). A
    // cancelled request stops the pass at the next visit (tens of
    // milliseconds) instead of finishing it.
    PrefillYield yield{1, {}, st.cancelled};
    // Image rows inside this chunk replace the placeholders' embeddings
    // (encoded on first use).
    std::vector<InputRows> rows;
    if (st.prompt) {
      for (const auto& e : st.prompt->images) {
        const std::size_t lo = std::max(e->first, offset),
                          hi = std::min(e->first + e->count, offset + consumed);
        if (lo >= hi)
          continue;
        EnsureRows(*e);
        rows.push_back({lo - offset, hi - lo,
                        e->rows->device + (lo - e->first) * kVisionDim});
      }
    }
    engine_->Forward(st.session(), ids, {},
                     yield.groups >= 2 || yield.cancelled ? &yield : nullptr,
                     rows);
    // The prompt may end inside the assistant's block (reasoning off: header +
    // text token).
    st.block = Block::kIdle;
    const auto done = offset + consumed;
    if (done == prompt.size() && max_draft_ > 0) {
      st.history.assign(prompt.begin(), prompt.end());
      st.history_ok = true;
    }
    if (done == prompt.size()) {
      if (done >= 1 && prompt[done - 1] == t_header_)
        st.block = Block::kAfterHeader;
      if (done >= 2 && prompt[done - 2] == t_header_ &&
          prompt[done - 1] == t_text_)
        st.block = Block::kText;
    }
    return {.consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size()};
  }

  [[nodiscard]] Block BlockAt(std::span<const g::TextRunnerToken> prompt,
                              std::size_t pos) const {
    if (pos >= 2 && prompt[pos - 2] == t_header_ && prompt[pos - 1] == t_text_)
      return Block::kText;
    if (pos >= 1 && prompt[pos - 1] == t_header_)
      return Block::kAfterHeader;
    return Block::kIdle;
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const g::TextRunnerState& state,
      std::span<const g::TextRunnerToken> prompt, std::size_t offset,
      std::size_t max_input_tokens, std::size_t boundary) const override {
    const auto& st = Require(state);
    if (offset != st.session().position() || offset >= prompt.size())
      return std::nullopt;
    const std::size_t consumed = std::min<std::size_t>(
        {prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1),
         kMaxStepTokens});
    if (!engine_->CanCaptureInPass(offset, consumed, boundary))
      return std::nullopt;
    return engine_->PrefillCheckpointScratchBytes();
  }

  /// Our contract's in-pass checkpoint: one boundary, captured by `capture`
  /// while it is readable as the lease's component state.
  [[nodiscard]] g::TextPrefillStep PrefillThrough(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens, std::size_t boundary,
      std::unique_ptr<g::TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<g::TextRunnerSnapshot>()>& capture)
      const override {
    if (checkpoint == nullptr || !capture)
      throw std::logic_error(
          "invalid Inkling 2 Mini in-pass checkpoint request");
    const std::size_t boundaries[] = {boundary};
    return PrefillThroughAll(state, prompt, offset, max_input_tokens,
                             boundaries, [&](std::size_t) {
                               try {
                                 *checkpoint = capture();
                               } catch (...) {
                                 // Optional retention may refuse; the live
                                 // prefill stays valid.
                                 checkpoint->reset();
                               }
                             });
  }
  /// Prefills one chunk like Prefill, capturing each of the ascending
  /// `boundaries` the chunk covers without ending a pass there. `consume`
  /// runs with each boundary's index while that boundary is readable.
  [[nodiscard]] g::TextPrefillStep PrefillThroughAll(
      g::TextRunnerState& state, std::span<const g::TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::span<const std::size_t> boundaries,
      const std::function<void(std::size_t)>& consume) const {
    auto& st = Require(state);
    if (!consume || boundaries.empty() ||
        boundaries.size() > Engine::kMaxPassCheckpoints ||
        offset != st.session().position() || offset >= prompt.size())
      throw std::logic_error(
          "invalid Inkling 2 Mini in-pass checkpoint request");
    const std::size_t consumed = std::min<std::size_t>(
        {prompt.size() - offset, std::max<std::size_t>(max_input_tokens, 1),
         kMaxStepTokens});
    for (std::size_t i = 0; i < boundaries.size(); ++i) {
      if ((i > 0 && boundaries[i] <= boundaries[i - 1]) ||
          !engine_->CanCaptureInPass(offset, consumed, boundaries[i]))
        throw std::logic_error(
            "invalid Inkling 2 Mini in-pass checkpoint boundary");
    }
    const auto ids = ToIds(prompt.subspan(offset, consumed));
    PrefillYield yield{1, {}, st.cancelled};
    std::vector<InputRows> rows;
    if (st.prompt) {
      for (const auto& e : st.prompt->images) {
        const std::size_t lo = std::max(e->first, offset),
                          hi = std::min(e->first + e->count, offset + consumed);
        if (lo >= hi)
          continue;
        EnsureRows(*e);
        rows.push_back({lo - offset, hi - lo,
                        e->rows->device + (lo - e->first) * kVisionDim});
      }
    }
    std::vector<Block> blocks;
    blocks.reserve(boundaries.size());
    for (const std::size_t b : boundaries)
      blocks.push_back(BlockAt(prompt, b));
    double capture_ms = 0.0;
    st.adapter().PrefillThrough(
        st.slot(), ids, boundaries, blocks,
        [&](std::size_t index) {
          const auto t0 = std::chrono::steady_clock::now();
          consume(index);
          capture_ms += std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        },
        yield.groups >= 2 || yield.cancelled ? &yield : nullptr, rows);
    st.block = Block::kIdle;
    const auto done = offset + consumed;
    if (done == prompt.size() && max_draft_ > 0) {
      st.history.assign(prompt.begin(), prompt.end());
      st.history_ok = true;
    }
    if (done == prompt.size())
      st.block = BlockAt(prompt, done);
    return {.consumed_tokens = consumed,
            .decode_ready = done == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  [[nodiscard]] g::TextDecodeSelection SelectNext(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    if (st.pending) {  // a DSpark cycle drew it already
      auto sel = std::move(*st.pending);
      st.pending.reset();
      return sel;
    }
    const auto& raw = st.session().logits();
    if (raw.empty() && st.session().position() < max_context_)
      throw std::runtime_error("Inkling 2 Mini token selection has no logits");
    return Select(st, sampler, raw, st.session().position());
  }
  /// Whether Inkling's runner-level masks (`budget_closed`, `call_required`)
  /// allow `tok` in the current block state.
  [[nodiscard]] bool RunnerAllowsToken(const Inkling2State& st,
                                       g::TextRunnerToken tok) const {
    if (st.budget_closed &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool) &&
        tok == t_thinking_)
      return false;
    if (st.call_required &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      const auto& prefix = st.call_prefix;
      const std::size_t V = engine_->config().n_vocab_text;
      bool any_allowed = false;
      auto check = [&](g::TextRunnerToken t) {
        if (t < V) {
          any_allowed = true;
          if (t == tok)
            return true;
        }
        return false;
      };
      if (prefix.empty() && check(t_invoke_))
        return true;
      if (prefix.empty() && st.block == Block::kAfterHeader &&
          !st.budget_closed && !st.thought_closed && check(t_thinking_))
        return true;
      for (const auto& name : st.call_names) {
        if (name.size() < prefix.size() ||
            !std::equal(prefix.begin(), prefix.end(), name.begin()))
          continue;
        if (check(name.size() == prefix.size() ? t_invoke_
                                               : name[prefix.size()]))
          return true;
      }
      return !any_allowed;
    }
    return true;
  }

  /// Applies Inkling's runner-level token masks (`budget_closed`,
  /// `call_required`) to `raw`; returns `raw` unchanged when no mask applies.
  [[nodiscard]] std::span<const float> ApplyRunnerMasks(
      const Inkling2State& st, std::span<const float> raw,
      std::vector<float>& masked) const {
    masked.clear();
    if (st.budget_closed &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      masked.assign(raw.begin(), raw.end());
      if (t_thinking_ < masked.size())
        masked[t_thinking_] = -std::numeric_limits<float>::infinity();
    }
    if (st.call_required &&
        (st.block == Block::kAfterHeader || st.block == Block::kTool)) {
      std::vector<g::TextRunnerToken> allowed;
      const auto& prefix = st.call_prefix;
      if (prefix.empty() && t_invoke_ < raw.size())
        allowed.push_back(t_invoke_);  // a call without the first name
      if (prefix.empty() && st.block == Block::kAfterHeader &&
          !st.budget_closed && !st.thought_closed && t_thinking_ < raw.size())
        allowed.push_back(t_thinking_);  // a thought before the call
      for (const auto& name : st.call_names) {
        if (name.size() < prefix.size() ||
            !std::equal(prefix.begin(), prefix.end(), name.begin()))
          continue;
        allowed.push_back(name.size() == prefix.size() ? t_invoke_
                                                       : name[prefix.size()]);
      }
      if (!allowed.empty()) {
        masked.assign(raw.size(), -std::numeric_limits<float>::infinity());
        for (const auto t : allowed)
          if (t < raw.size())
            masked[t] = raw[t];
      }
    }
    return masked.empty() ? raw : std::span<const float>(masked);
  }
  /// SelectNext's choice from the logits `raw` of the token before
  /// `position`, for the block state the committed tokens left.
  [[nodiscard]] g::TextDecodeSelection Select(Inkling2State& st,
                                              sampling::SamplerState& sampler,
                                              std::span<const float> raw,
                                              std::size_t position) const {
    if (position >= max_context_)
      return {.stop = true, .piece = {}};
    if (sampler.ForcedToken() && st.block == Block::kThinking)
      st.budget_closed = true;
    std::vector<float> masked;
    const std::span<const float> logits = ApplyRunnerMasks(st, raw, masked);
    const auto token = static_cast<g::TextRunnerToken>(sampler.Sample(logits));
    const bool stop = st.stop_at_eos() && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : Piece(st, token),
            .logprobs = sampling::CollectLogprobs(
                raw, token,
                sampler.config().logprobs)};  // the model's own distribution
  }
  void Advance(g::TextRunnerState& state,
               g::TextRunnerToken token) const override {
    auto& st = Require(state);
    const std::int32_t id = static_cast<std::int32_t>(token);
    engine_->Decode(st.session(), id);
    CommitToken(st, token);
  }
  void CommitToken(Inkling2State& st, g::TextRunnerToken token) const {
    if (st.history_ok)
      st.history.push_back(static_cast<std::int32_t>(token));
    CommitFraming(ft_, st, token);
  }
  /// One token for each of several sessions in a single weight pass
  /// (Engine::DecodeBatch).
  void AdvanceBatch(
      std::span<const g::TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > decode_batch_capacity_) {
      g::TextModelRunner::AdvanceBatch(advances);
      return;
    }
    std::vector<Inkling2State*> states;
    std::vector<Session*> sessions;
    std::vector<std::int32_t> ids;
    for (const auto& a : advances) {
      states.push_back(&Require(a.state.get()));
      sessions.push_back(&states.back()->session());
      ids.push_back(static_cast<std::int32_t>(a.token));
    }
    try {
      engine_->DecodeBatch(sessions, ids);
    } catch (...) {
      // A failed step leaves the sessions unchanged or half-advanced: report it
      // to every lane.
      for (const auto& a : advances) {
        if (a.failure != nullptr)
          *a.failure = std::current_exception();
        else
          throw;
      }
      return;
    }
    for (std::size_t i = 0; i < advances.size(); ++i)
      CommitToken(*states[i], advances[i].token);
  }
  /// Runs f(0 .. n - 1), of which `sampled` make a host sampler pass over
  /// the vocabulary. Up to kSerialRows of those run one after another on this
  /// thread, which is warm and has the sampler's own threads to itself (0.4
  /// ms a row; a selection thread woken for one row takes about 1 ms);
  /// more are spread over the selection threads.
  static constexpr std::size_t kSerialRows = 3;
  /// Rows of an ordinary DSpark verification (the anchor and seven drafts).
  static constexpr int kNarrowRows = dsp::kBlock;
  template<class F>
  void ForEachLane(std::size_t n, std::size_t sampled, F&& f) const {
    if (sampled <= kSerialRows) {
      for (std::size_t k = 0; k < n; ++k)
        f(k);
      return;
    }
    lane_pool_.Run(n, f);
  }

  /// How a request's verified rows are selected and its drafts proposed.
  /// Plain greedy requests take each row's argmax from the device (the token
  /// Select would pick) and copy only the kept row's logits. Requests that
  /// sample with temperature only get coupled proposals: the drafter draws
  /// each with the uniform the request's sampler will use for that row.
  struct RowMode {
    bool greedy = false, coupled = false, gpu_linear = false;
    Drafter::Coupled cp;
  };
  [[nodiscard]] RowMode ModeOf(const Inkling2State& st,
                               const sampling::SamplerState& working) const {
    RowMode m;
    const auto& cfg = working.config();
    // Device argmax fast path for all greedy requests without penalties or
    // logprobs; constrained / budget_closed / call_required rows lazily read
    // logits only if the argmax is forbidden.
    // (temperature 0 only: CanSelectArgmax refuses a top_k = 1 request with a
    // temperature, which would read every row back on its own)
    m.greedy =
        cfg.temperature == 0.0F && !cfg.penalties_enabled() && !cfg.logprobs;
    m.coupled = !m.greedy && cfg.temperature > 0 && !cfg.constraint &&
                !working.ForcedToken() && cfg.top_k == 0 && cfg.top_p == 1 &&
                !(cfg.min_p > 0 && cfg.min_keep > 1);
    m.gpu_linear = m.coupled && cfg.temperature >= 0.1F &&
                   !cfg.reasoning_budget && !cfg.penalties_enabled() &&
                   cfg.min_p == 0.0F && !cfg.logprobs && !st.budget_closed &&
                   !st.call_required;
    if (m.coupled) {
      m.cp.temperature = cfg.temperature;
      m.cp.min_p = cfg.min_p;
      auto peek = working;  // the draws the rows' selections will make
      for (float& u : m.cp.u)
        u = static_cast<float>(peek.Uniform());
    }
    return m;
  }

  /// Whether a cycle's drafter proposals are open to typical acceptance,
  /// decided once at the cycle's start: the request asked for it and may
  /// relax now, and the turn is in a block it relaxes (TypicalBlock). Only
  /// such cycles relax, and their rows have their own width calibrations
  /// (cal_typical_, cal_typical_plain_), so typical keeps never reach the
  /// exact tables.
  [[nodiscard]] static bool TypicalOpen(const Inkling2State& st,
                                        const sampling::SamplerState& working) {
    return TypicalBlock(st.block) && working.TypicalAcceptanceOpen();
  }

  /// Copy drafts (prompt lookup): when the request's last tokens repeat an
  /// earlier stretch of its context (speculative::PromptLookup's rules: 12
  /// matching generated tokens, 24 for sampled requests, 5 where the last
  /// accepted copy left off), up to `limit` of the tokens that followed that
  /// stretch are proposed in place of the drafter's. Called after the anchor
  /// was committed. Returns the number of proposals; `start` is the index of
  /// their source and `conf` their calibration bins.
  int ProposeCopy(Inkling2State& st, bool sampled, std::size_t limit,
                  std::int32_t* drafts, float* conf, std::size_t* start) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    const std::size_t pos = st.session().position();
    // Sampled requests only: the drafter's coupled draw misses about a fifth
    // of the tokens of a copied stretch, the copied token almost none. Greedy
    // requests gain nothing (the drafter copies as well) and lose where a
    // match's continuation differs.
    if (!sampled || limit == 0 || !st.history_ok ||
        st.history.size() != pos + 1)
      return 0;
    if (!st.lookup.Step(pos))
      return 0;  // a request's first cycle copies nothing
    st.lookup.Extend(st.history, sampled);
    if (!st.copy_backoff.Copy())
      return 0;
    const std::size_t minimum =
        sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch;
    const auto m = st.lookup.Find(st.history, {}, minimum);
    if (m.length == 0)
      return 0;
    const std::size_t have =
        std::min(limit, st.lookup.IndexedTokens() - m.start);
    int n = 0;
    for (; static_cast<std::size_t>(n) < have; ++n) {
      const std::int32_t t = st.history[m.start + static_cast<std::size_t>(n)];
      if (tok_->IsStop(static_cast<g::TextRunnerToken>(t)))
        break;  // a stop is never kept as a draft
      drafts[n] = t;
      // an established match, or the shorter one that resumes a copy
      conf[n] = m.length >= minimum ? 0.95F : 0.85F;
    }
    *start = m.start;
    return n;
  }

  /// Rows a wide copy may verify now (the anchor included).
  static int CopyRows(const Inkling2State& st) {
    return std::max(st.copy_rows, kNarrowRows);
  }

  /// Copied proposals that continue the request's context plus `tail` (the
  /// cycle's drafts after the committed anchor), up to `limit`, written to
  /// `drafts`: speculative::PromptLookup's match rules (greedy requests).
  /// Returns their count; `start` is the index of their source. Called
  /// after the anchor was committed and lookup.Step / Extend ran.
  int CopyAfter(Inkling2State& st, std::span<const std::int32_t> tail,
                std::size_t limit, std::int32_t* drafts,
                std::size_t* start) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    if (limit == 0 || !st.copy_backoff.Copy())
      return 0;
    const auto m = st.lookup.Find(st.history, tail, Lookup::kMinMatch);
    if (m.length == 0)
      return 0;
    const std::size_t have =
        std::min(limit, st.lookup.IndexedTokens() - m.start);
    int n = 0;
    for (; static_cast<std::size_t>(n) < have; ++n) {
      const std::int32_t t = st.history[m.start + static_cast<std::size_t>(n)];
      if (tok_->IsStop(static_cast<g::TextRunnerToken>(t)))
        break;
      drafts[n] = t;
    }
    *start = m.start;
    return n;
  }

  /// The anchor of a cycle: the pending token, or a selection from the
  /// session's logits. A non-stop anchor is accepted and committed.
  [[nodiscard]] g::TextDecodeSelection TakeAnchor(
      Inkling2State& st, sampling::SamplerState& working) const {
    Session& ss = st.session();
    g::TextDecodeSelection anchor;
    if (st.pending) {
      anchor = std::move(*st.pending);
      st.pending.reset();
    } else {
      if (ss.logits().empty() && ss.position() < max_context_)
        throw std::runtime_error(
            "Inkling 2 Mini token selection has no logits");
      anchor = Select(st, working, ss.logits(), ss.position());
    }
    if (!anchor.stop) {
      working.Accept(anchor.token);
      CommitToken(st, anchor.token);
    }
    return anchor;
  }

  /// Select verified rows with the request's masks and sampler. `relax`
  /// covers only neural drafts eligible for typical acceptance. Return the
  /// anchor plus the confirmed prefix, retaining the next selection in pending.
  std::size_t Resolve(Inkling2State& st, sampling::SamplerState& working,
                      g::TextDecodeStep& step, std::size_t& budget,
                      std::size_t pos, int width, const std::int32_t* drafts,
                      std::span<const float> out, const std::int32_t* amax,
                      bool greedy, int relax, std::size_t row0 = 0,
                      const std::int32_t* gpu_sampled = nullptr,
                      const std::uint64_t* gpu_draws = nullptr) const {
    const auto& cfg = working.config();
    const std::size_t V = engine_->config().n_vocab_text;
    // Sampling with temperature only (no min-p, T >= 0.1) draws exactly one
    // uniform per token: every capped weight is positive, so there are always
    // several entries. The rows' draws are then known in advance and the
    // host sampler runs on all rows at once; tokens, draws and the published
    // RNG state are those of the rows one after another.
    const bool parallel =
        !greedy && gpu_sampled == nullptr && width > 0 &&
        cfg.temperature >= 0.1F && !cfg.constraint && !working.ForcedToken() &&
        !cfg.reasoning_budget && !cfg.penalties_enabled() && cfg.top_k == 0 &&
        cfg.top_p == 1 && cfg.min_p == 0 && !st.budget_closed &&
        !st.call_required &&
        pos + static_cast<std::size_t>(width) + 1 < max_context_;
    std::array<std::uint64_t, Engine::kMaxVerifyRows + 1> draws{};
    std::array<g::TextRunnerToken, Engine::kMaxVerifyRows> sampled{};
    if (parallel) {
      auto ahead = working;
      for (int j = 0; j <= width; ++j) {
        draws[j] = ahead.rng_state();
        (void)ahead.Uniform();
      }
      draws[width + 1] = ahead.rng_state();
      const auto sample_row = [&](int j) {
        sampling::SamplerState s = working;
        s.SetRngState(draws[j]);
        return static_cast<g::TextRunnerToken>(
            s.Sample(out.subspan(static_cast<std::size_t>(j) * V, V)));
      };
      // (rows of a request that is itself one of ForEachLane's lanes run
      // here, one after another: the pool takes one Run at a time)
      ForEachLane(static_cast<std::size_t>(width) + 1,
                  static_cast<std::size_t>(width) + 1, [&](std::size_t j) {
                    sampled[j] = sample_row(static_cast<int>(j));
                  });
    }
    int used = 0;  // rows whose selection drew (parallel / gpu_sampled)
    const auto select_row = [&](int j) {
      const std::size_t at = pos + static_cast<std::size_t>(j) + 1;
      g::TextDecodeSelection sel;
      if (gpu_sampled != nullptr && at < max_context_) {
        if (gpu_sampled[j] < 0)
          throw std::runtime_error("target logits contain no finite values");
        const auto tk = static_cast<g::TextRunnerToken>(gpu_sampled[j]);
        const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
        sel = {.stop = stop,
               .token = tk,
               .piece = stop ? std::string{} : Piece(st, tk)};
        used = j + 1;
      } else if (parallel) {
        const auto tk = sampled[j];
        const auto row = out.subspan(static_cast<std::size_t>(j) * V, V);
        const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
        sel = {.stop = stop,
               .token = tk,
               .piece = stop ? std::string{} : Piece(st, tk),
               .logprobs = sampling::CollectLogprobs(row, tk, cfg.logprobs)};
        used = j + 1;
      } else if (greedy) {
        const auto forced = working.ForcedToken();
        if (forced) {
          if (st.block == Block::kThinking)
            st.budget_closed = true;
          const auto tk = static_cast<g::TextRunnerToken>(*forced);
          const bool stop =
              at >= max_context_ || (st.stop_at_eos() && tok_->IsStop(tk));
          sel = {.stop = stop,
                 .token = tk,
                 .piece = stop ? std::string{} : Piece(st, tk)};
        } else if (at >= max_context_) {
          sel = {.stop = true, .piece = {}};
        } else if (amax[j] < 0) {
          throw std::runtime_error("target logits contain no finite values");
        } else if (working.CanSelectArgmax(
                       static_cast<sampling::TokenId>(amax[j]), false) &&
                   RunnerAllowsToken(
                       st, static_cast<g::TextRunnerToken>(amax[j]))) {
          const auto tk = static_cast<g::TextRunnerToken>(amax[j]);
          const bool stop = st.stop_at_eos() && tok_->IsStop(tk);
          sel = {.stop = stop,
                 .token = tk,
                 .piece = stop ? std::string{} : Piece(st, tk)};
        } else {
          std::span<const float> row;
          engine_->ReadVerifyRows(row0 + static_cast<std::size_t>(j), 1, &row);
          sel = Select(st, working, row, at);
        }
      } else {
        sel = Select(st, working, out.subspan(j * V, V), at);
      }
      return sel;
    };
    g::TextDecodeSelection sel;
    using Loop = core::speculative::VerificationLoop;
    const auto candidates = std::span<const std::int32_t>(
        drafts, std::min<std::size_t>(width, budget));
    const auto prefix = Loop::ResolvePrepared(
        candidates,
        [&](std::size_t row, std::int32_t candidate) -> Loop::TargetRow {
          const int j = static_cast<int>(row);
          sel = select_row(j);
          if (sel.stop)
            return {sel.token, Loop::RowKind::kStop};
          const auto draft = static_cast<g::TextRunnerToken>(candidate);
          std::span<const float> raw;  // the row's logits, once read
          if (sel.token != draft && j < relax &&
              KeepTypicalDraft(
                  working, st.block,
                  tok_->IsSpecial(draft) || tok_->IsStop(draft),
                  static_cast<sampling::TokenId>(draft),
                  [&] {
                    if (!out.empty())
                      raw = out.subspan(static_cast<std::size_t>(j) * V, V);
                    else
                      engine_->ReadVerifyRows(
                          row0 + static_cast<std::size_t>(j), 1, &raw);
                    std::vector<float> masked;
                    return working.Distribution(
                        ApplyRunnerMasks(st, raw, masked));
                  })) {
            // the proposal replaces the row's selection; its draw is spent
            sel = {.stop = false,
                   .token = draft,
                   .piece = Piece(st, draft),
                   .logprobs =
                       sampling::CollectLogprobs(raw, draft, cfg.logprobs)};
          }
          return {sel.token};
        },
        [&](std::size_t, std::int32_t) {
          working.Accept(sel.token);
          CommitToken(st, sel.token);
          step.selections.push_back(std::move(sel));
          --budget;
        });
    if (!prefix.frontier)
      sel = select_row(static_cast<int>(prefix.accepted));
    if (sel.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(sel.logprobs);
    } else {
      st.pending = std::move(sel);
    }
    if (gpu_sampled != nullptr && gpu_draws != nullptr)
      working.SetRngState(gpu_draws[used]);
    else if (parallel)
      working.SetRngState(draws[used]);
    return prefix.CommittedInputs();
  }

  using Clock = std::chrono::steady_clock;

  struct SingleDraft {
    Inkling2State& st;
    sampling::SamplerState& working;
    g::TextRunnerToken anchor;
    std::size_t budget;
    Clock::time_point start, proposed_at;
    RowMode mode;
    std::int32_t drafts[Engine::kMaxVerifyRows]{};
    float conf[Engine::kMaxVerifyRows]{};
    DsparkCalibration* calibration{};
    std::size_t copy_start{};
    int n{}, width{}, copy_width{}, draft_width{};
    bool copied{}, typical{}, copy_only{}, copy_conf{};
  };
  struct DraftLane {
    std::size_t i;  // index into decodes
    Inkling2State* st;
    Session* ss;
    std::int32_t anchor;
    std::size_t budget;
    std::size_t pos = 0;
    RowMode mode;
    int n = 0, width = 0;
    std::int32_t drafts[dsp::kBlock - 1] = {};
    float conf[dsp::kBlock - 1] = {};
    bool copied = false, sampled = false;  // proposals copied (prompt lookup)
    bool typical = false;                  // TypicalOpen when drafting
    std::size_t copy_start = 0;
  };

  struct BatchDraft {
    std::vector<DraftLane>& lanes;
    std::span<sampling::SamplerState> working;
    std::span<g::TextDecodeStep> steps;
    int initial_lanes;
    bool neural{};
    double draft_ms{};
  };

  DsparkCalibration& Calibration(const DraftLane& lane) const {
    if (lane.copied)
      return lane.sampled ? cal_copy_sampled_ : cal_copy_;
    if (lane.typical)
      return lane.mode.coupled ? cal_typical_ : cal_typical_plain_;
    return lane.mode.coupled ? cal_coupled_ : cal_;
  }

  // DSpark writes proposal IDs and confidence into request-owned storage.
  // The scalar and batched drafter paths retain their own width calibration.
  struct DsparkDraftProvider {
    const Inkling2Runner& runner;
    [[nodiscard]] SingleDraft* ProposeForRequest(SingleDraft& draft) const {
      auto& st = draft.st;
      auto& ss = st.session();
      auto& working = draft.working;
      const auto budget = draft.budget;
      auto& mode = draft.mode;
      mode = runner.ModeOf(st, working);
      const bool greedy = mode.greedy;
      const bool sampled = working.config().temperature > 0;
      const std::size_t rows_room = runner.engine_->VerifyRows(ss) - 1;
      // Copies of earlier context (prompt lookup). While a copy keeps being
      // accepted, the next cycle copies first, up to CopyRows() rows in one
      // wide verification (this request decodes alone). Otherwise sampled
      // requests copy first within the drafter's width, and greedy ones append
      // a copy to the drafter's proposals when the context they extend
      // continues an earlier stretch.
      bool lookup_ready = false;
      if (budget > 0 && runner.max_draft_ > 0 && st.history_ok &&
          st.history.size() == ss.position() + 1 &&
          st.lookup.Step(ss.position())) {
        st.lookup.Extend(st.history, sampled);
        lookup_ready = true;
      }
      if (lookup_ready && st.copy_run) {
        const int c = runner.CopyAfter(
            st, {},
            std::min<std::size_t>(
                {static_cast<std::size_t>(runner.CopyRows(st) - 1), budget,
                 rows_room}),
            draft.drafts, &draft.copy_start);
        if (c > 0) {
          draft.copy_width = c;
          draft.copy_only = true;
        }
      }
      if (draft.copy_width == 0 && lookup_ready && sampled) {
        const int c = runner.ProposeCopy(
            st, sampled,
            std::min<std::size_t>({static_cast<std::size_t>(runner.max_draft_),
                                   budget, rows_room}),
            draft.drafts, draft.conf, &draft.copy_start);
        if (c > 0) {
          const std::lock_guard lock(runner.dsp_mutex_);
          draft.copy_width = ChooseDsparkWidth(
              draft.conf, c, runner.cal_copy_sampled_, runner.costs_, 0.0);
          draft.copy_only = draft.copy_width > 0;
          draft.copy_conf = draft.copy_only;
        }
      }
      draft.copied = draft.copy_width > 0;
      draft.typical = runner.TypicalOpen(st, working);
      DsparkCalibration& cal =
          draft.copy_only && sampled ? runner.cal_copy_sampled_
          : draft.typical
              ? (mode.coupled ? runner.cal_typical_ : runner.cal_typical_plain_)
          : mode.coupled ? runner.cal_coupled_
                         : runner.cal_;
      draft.calibration = &cal;
      if (!draft.copied && budget > 0 && runner.engine_->DraftReady(ss) &&
          st.backoff.Draft()) {
        draft.n = static_cast<int>(std::min<std::size_t>(
            {static_cast<std::size_t>(runner.max_draft_), budget, rows_room}));
        if (draft.n > 0)  // stop once the width policy would not verify another
          draft.n = runner.engine_->Propose(
              ss, static_cast<std::int32_t>(draft.anchor), draft.n,
              draft.drafts, draft.conf,
              [&](int i, const float* p) {
                const std::lock_guard lock(runner.dsp_mutex_);
                return ChooseDsparkWidth(p, i, cal, runner.costs_) == i;
              },
              mode.coupled ? &mode.cp : nullptr);
      }
      draft.proposed_at = Clock::now();
      {
        const std::lock_guard lock(runner.dsp_mutex_);
        if (draft.n > 0 && !draft.copied)
          runner.costs_.ObserveDraft(draft.n,
                                     std::chrono::duration<double, std::milli>(
                                         draft.proposed_at - draft.start)
                                         .count());
        draft.width = draft.copied  ? draft.copy_width
                      : draft.n > 0 ? ChooseDsparkWidth(draft.conf, draft.n,
                                                        cal, runner.costs_)
                                    : 0;
      }
      if (!draft.copied && lookup_ready && greedy) {
        // the drafter's proposals, then the copy their context continues
        const std::size_t cap = std::min<std::size_t>(
            {static_cast<std::size_t>(runner.CopyRows(st) - 1), budget,
             rows_room});
        if (cap > static_cast<std::size_t>(draft.width)) {
          // (the anchor is already in the history)
          std::int32_t tail[Engine::kMaxVerifyRows];
          std::copy(draft.drafts, draft.drafts + draft.width, tail);
          const int c = runner.CopyAfter(
              st, std::span<const std::int32_t>(tail, draft.width),
              cap - static_cast<std::size_t>(draft.width),
              draft.drafts + draft.width, &draft.copy_start);
          if (c > 0) {
            draft.draft_width = draft.width;
            draft.copy_width = c;
            draft.width += c;
          }
        }
      }
      return &draft;
    }

    [[nodiscard]] std::optional<std::span<DraftLane>> ProposeBatch(
        BatchDraft& batch) const {
      auto& lanes = batch.lanes;
      const auto working = batch.working;
      const auto steps = batch.steps;
      const int B = batch.initial_lanes;
      // Drafting: each lane proposes after its anchor, stopping once a further
      // row would cost more of the step than the tokens it is expected to add.
      bool drafted = false;
      if (B >= 2 && runner.engine_->has_drafter()) {
        bool draft = false;
        {
          const std::lock_guard lock(runner.dsp_mutex_);
          draft = runner.batch_backoff_[B].Draft();
        }
        std::vector<Engine::ProposeRequest> reqs;
        std::vector<DraftLane*> owners;
        for (auto& l : lanes) {
          try {
            l.mode = runner.ModeOf(*l.st, working[l.i]);
            l.sampled = working[l.i].config().temperature > 0;
            l.typical = runner.TypicalOpen(*l.st, working[l.i]);
            if (l.budget == 0)
              continue;
            const int room = static_cast<int>(Engine::kMaxBatchVerifyRows) - B;
            const int limit = static_cast<int>(std::min<std::size_t>(
                {runner.max_draft_, l.budget,
                 runner.engine_->VerifyRows(*l.ss) - 1,
                 static_cast<std::size_t>(std::max(room, 0))}));
            if (limit <= 0)
              continue;
            // copied proposals first (they cost nothing)
            l.n = runner.ProposeCopy(*l.st, l.sampled,
                                     static_cast<std::size_t>(limit), l.drafts,
                                     l.conf, &l.copy_start);
            if (l.n > 0) {
              l.copied = true;
              drafted = true;
              continue;
            }
            if (!draft || !runner.engine_->DraftReady(*l.ss))
              continue;
            l.n = limit;
            const DsparkCalibration* cal = &runner.Calibration(l);
            reqs.push_back({.session = l.ss,
                            .anchor = l.anchor,
                            .n = l.n,
                            .out = l.drafts,
                            .confidence = l.conf,
                            // keep drafting while the first i drafts' survival
                            // pays for the extra rows' share of a plain step
                            .more =
                                [this, cal, B](int i, const float* p) {
                                  const std::lock_guard lock(runner.dsp_mutex_);
                                  double sv = 1;
                                  for (int k = 0; k < i; ++k)
                                    sv *= cal->Estimate(p[k]);
                                  const double per_token =
                                      runner.costs_batch_.Verify(B) / B;
                                  const double extra =
                                      runner.costs_batch_.Verify(std::min(
                                          B + i, DsparkCosts::kMaxRows)) -
                                      runner.costs_batch_.Verify(std::min(
                                          B + i - 1, DsparkCosts::kMaxRows));
                                  return sv * per_token > extra;
                                },
                            .coupled = l.mode.coupled ? &l.mode.cp : nullptr});
            owners.push_back(&l);
          } catch (...) {
            steps[l.i].failure = std::current_exception();
            l.n = -1;  // dropped below
          }
        }
        if (!reqs.empty()) {
          const auto ts = Clock::now();
          try {
            runner.engine_->ProposeBatch(reqs);
            for (std::size_t k = 0; k < reqs.size(); ++k) {
              owners[k]->n = reqs[k].done;
              drafted = drafted || reqs[k].done > 0;
              batch.neural = batch.neural || reqs[k].done > 0;
            }
          } catch (...) {
            for (auto* o : owners)
              o->n = 0;  // decode without drafts
          }
          batch.draft_ms =
              std::chrono::duration<double, std::milli>(Clock::now() - ts)
                  .count();
        }
        std::erase_if(lanes, [](const DraftLane& l) { return l.n < 0; });
      }
      const int nl = static_cast<int>(lanes.size());
      if (drafted && nl >= 1) {
        const std::lock_guard lock(runner.dsp_mutex_);
        const float* p[Engine::kMaxDecodeBatch];
        int n[Engine::kMaxDecodeBatch], w[Engine::kMaxDecodeBatch];
        const DsparkCalibration* c[Engine::kMaxDecodeBatch];
        for (int k = 0; k < nl; ++k) {
          p[k] = lanes[k].conf;
          n[k] = lanes[k].n;
          c[k] = &runner.Calibration(lanes[k]);
        }
        ChooseDsparkBatchWidths(nl, p, n, c, runner.costs_batch_,
                                batch.draft_ms, w);
        for (int k = 0; k < nl; ++k)
          lanes[k].width = w[k];
      }
      if (lanes.empty())
        return std::nullopt;
      return std::span<DraftLane>(lanes);
    }

    [[nodiscard]] std::size_t VerificationRows(std::size_t,
                                               const DraftLane& lane) const {
      return 1 + static_cast<std::size_t>(lane.width);
    }
  };

  bool VerifyDraft(const SingleDraft& draft, g::TextDecodeStep& step,
                   sampling::SamplerState& sampler) const {
    auto& st = draft.st;
    auto& ss = st.session();
    auto& working = draft.working;
    auto budget = draft.budget;
    const auto& mode = draft.mode;
    const bool greedy = mode.greedy;
    std::vector<std::int32_t> rows{static_cast<std::int32_t>(draft.anchor)};
    rows.insert(rows.end(), draft.drafts, draft.drafts + draft.width);
    std::span<const float> out;
    std::int32_t amax[Engine::kMaxVerifyRows] = {};
    std::int32_t gpu_samp[Engine::kMaxVerifyRows] = {};
    std::array<std::uint64_t, Engine::kMaxVerifyRows + 1> gpu_draws{};
    const std::size_t pos = ss.position();
    const bool use_gpu_linear =
        mode.gpu_linear &&
        pos + static_cast<std::size_t>(draft.width) + 1 < max_context_;
    std::array<Engine::LinearSample, Engine::kMaxVerifyRows> ls{};
    if (use_gpu_linear) {
      auto ahead = working;
      const auto& scfg = working.config();
      for (int j = 0; j <= draft.width; ++j) {
        gpu_draws[j] = ahead.rng_state();
        ls[j] = {.temperature = scfg.temperature,
                 .min_p = scfg.min_p,
                 .u = ahead.Uniform()};
      }
      gpu_draws[draft.width + 1] = ahead.rng_state();
    }
    if (draft.width == 0) {
      // Nothing to verify: a plain decode step (logits left on the device
      // when greedy or GPU-sampled).
      if (greedy) {
        engine_->Step(ss, static_cast<std::int32_t>(draft.anchor), amax);
      } else if (use_gpu_linear) {
        const std::int32_t id = static_cast<std::int32_t>(draft.anchor);
        Session* const sp = &ss;
        const bool host = false;
        engine_->DecodeBatchRows(
            std::span<Session* const>(&sp, 1),
            std::span<const std::int32_t>(&id, 1),
            std::span<const bool>(&host, 1), nullptr, nullptr,
            std::span<const Engine::LinearSample>(ls.data(), 1), gpu_samp);
      } else {
        // the row's logits through the pinned buffer (the session keeps its
        // copy on the device)
        const std::int32_t id = static_cast<std::int32_t>(draft.anchor);
        Session* const sp = &ss;
        const bool host = true;
        engine_->DecodeBatchRows(std::span<Session* const>(&sp, 1),
                                 std::span<const std::int32_t>(&id, 1),
                                 std::span<const bool>(&host, 1), &out,
                                 nullptr);
      }
    } else {
      engine_->Verify(ss, rows, (greedy || use_gpu_linear) ? nullptr : &out,
                      greedy ? amax : nullptr,
                      use_gpu_linear ? std::span<const Engine::LinearSample>(
                                           ls.data(), rows.size())
                                     : std::span<const Engine::LinearSample>{},
                      use_gpu_linear ? gpu_samp : nullptr);
    }
    const auto t2 = Clock::now();
    // the drafter's proposals (copies, appended or alone, stay exact)
    const int relax =
        draft.copied || !draft.typical ? 0 : draft.width - draft.copy_width;
    const std::size_t keep =
        Resolve(st, working, step, budget, pos, draft.width, draft.drafts, out,
                amax, greedy, relax, 0, use_gpu_linear ? gpu_samp : nullptr,
                use_gpu_linear ? gpu_draws.data() : nullptr);
    if (draft.width > 0)
      engine_->CommitVerify(ss, keep, {});  // lazy: keep logits on device
    sampler.CopyDrawStateFrom(working);
    const auto t3 = Clock::now();
    const int kept = static_cast<int>(keep) - 1;  // proposals kept
    const int drafted = draft.copied ? 0 : draft.width - draft.copy_width;
    {
      const std::lock_guard lock(dsp_mutex_);
      if (rows.size() <= static_cast<std::size_t>(DsparkCosts::kMaxRows))
        costs_.ObserveVerify(
            static_cast<int>(rows.size()),
            std::chrono::duration<double, std::milli>(t2 - draft.proposed_at)
                .count());
      const int binned =
          draft.copy_only ? (draft.copy_conf ? draft.width : 0) : drafted;
      for (int j = 0; j < binned && j <= kept; ++j)
        draft.calibration->Observe(draft.conf[j], j + 1 <= kept);
      const double cycle =
          std::chrono::duration<double, std::milli>(t3 - draft.start).count();
      // what a plain step costs requests of this kind (host sampling included)
      double& plain = greedy ? plain_greedy_ms_ : plain_sampled_ms_;
      if (draft.n == 0 && !draft.copied)
        plain += 0.1 * (cycle - plain);
      else if (!draft.copied && draft.copy_width == 0)
        st.backoff.Observe(static_cast<int>(keep), cycle, plain);
    }
    if (draft.width > 0) {
      step.draft_rounds = 1;
      step.draft_tokens = static_cast<std::size_t>(draft.width);
      step.draft_accepted_tokens = keep - 1;
    }
    if (draft.copy_width > 0) {
      const int copy_kept = std::max(0, kept - draft.draft_width);
      step.lookup_tokens = static_cast<std::size_t>(draft.copy_width);
      step.lookup_accepted_tokens = static_cast<std::size_t>(copy_kept);
      st.lookup.Observe(draft.copy_start,
                        static_cast<std::size_t>(draft.copy_width),
                        static_cast<std::size_t>(copy_kept));
      st.copy_backoff.Observe(draft.copy_width, copy_kept);
      const bool whole = kept == draft.width;
      st.copy_run = whole && !step.stop;
      if (!whole) {
        st.copy_rows = kNarrowRows;
        st.copy_streak = 0;
      } else if (draft.copy_only && draft.width + 1 >= CopyRows(st) &&
                 ++st.copy_streak >= 2) {
        st.copy_rows = std::min(2 * CopyRows(st),
                                static_cast<int>(Engine::kMaxVerifyRows));
        st.copy_streak = 0;
      }
    } else {
      st.copy_run = false;
    }
    return true;
  }

  bool VerifyDraftBatch(std::span<DraftLane> lanes, BatchDraft& batch,
                        const core::speculative::PreparedBatchRows& layout,
                        Clock::time_point t0) const {
    const auto working = batch.working;
    const auto steps = batch.steps;
    const int B = batch.initial_lanes;
    const int nl = static_cast<int>(lanes.size());
    const auto neural = batch.neural;
    const auto draft_ms = batch.draft_ms;
    const auto t1 = Clock::now();
    if (layout.Total() == lanes.size()) {
      // A batched one-token decode of the anchors; each request's next token
      // is selected from its new logits and kept as the next anchor.
      std::vector<Session*> sessions;
      std::vector<std::int32_t> ids;
      for (const auto& l : lanes) {
        sessions.push_back(l.ss);
        ids.push_back(l.anchor);
      }
      bool ok = !sessions.empty();
      // greedy and GPU-linear rows avoid D2H logits; only host-sampled rows
      // come to the host
      std::vector<RowMode> modes(lanes.size());
      bool host[Engine::kMaxDecodeBatch] = {};
      bool gpu_lin[Engine::kMaxDecodeBatch] = {};
      std::int32_t amax[Engine::kMaxDecodeBatch] = {};
      std::int32_t gpu_samp[Engine::kMaxDecodeBatch] = {};
      Engine::LinearSample ls[Engine::kMaxDecodeBatch] = {};
      std::uint64_t next_rng[Engine::kMaxDecodeBatch] = {};
      bool any_greedy = false, any_gpu_lin = false;
      std::span<const float> out;
      const std::size_t V = engine_->config().n_vocab_text;
      if (ok) {
        try {
          for (std::size_t k = 0; k < lanes.size(); ++k) {
            modes[k] = ModeOf(*lanes[k].st, working[lanes[k].i]);
            gpu_lin[k] = modes[k].gpu_linear &&
                         lanes[k].ss->position() + 1 < max_context_;
            host[k] = !modes[k].greedy && !gpu_lin[k];
            any_greedy = any_greedy || modes[k].greedy;
            any_gpu_lin = any_gpu_lin || gpu_lin[k];
            if (gpu_lin[k]) {
              auto ahead = working[lanes[k].i];
              const auto& scfg = ahead.config();
              ls[k] = {.temperature = scfg.temperature,
                       .min_p = scfg.min_p,
                       .u = ahead.Uniform()};
              next_rng[k] = ahead.rng_state();
            }
          }
          engine_->DecodeBatchRows(
              sessions, ids, std::span<const bool>(host, lanes.size()), &out,
              any_greedy ? amax : nullptr,
              any_gpu_lin
                  ? std::span<const Engine::LinearSample>(ls, lanes.size())
                  : std::span<const Engine::LinearSample>{},
              any_gpu_lin ? gpu_samp : nullptr);
        } catch (...) {
          for (const auto& l : lanes)
            steps[l.i].failure = std::current_exception();
          ok = false;
        }
      }
      if (ok) {
        // each request's selection on its own thread (host sampling over the
        // vocabulary; the requests' states are disjoint)
        std::size_t host_rows = 0;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          host_rows += host[k] ? 1 : 0;
        ForEachLane(lanes.size(), host_rows, [&](std::size_t k) {
          const auto& l = lanes[k];
          try {
            const std::size_t at = l.ss->position();
            if (gpu_lin[k] && at >= max_context_) {
              l.st->pending = g::TextDecodeSelection{.stop = true, .piece = {}};
            } else if (gpu_lin[k]) {
              if (gpu_samp[k] < 0)
                throw std::runtime_error(
                    "target logits contain no finite values");
              const auto tk = static_cast<g::TextRunnerToken>(gpu_samp[k]);
              const bool stop = l.st->stop_at_eos() && tok_->IsStop(tk);
              l.st->pending = g::TextDecodeSelection{
                  .stop = stop,
                  .token = tk,
                  .piece = stop ? std::string{} : Piece(*l.st, tk)};
              working[l.i].SetRngState(next_rng[k]);
            } else if (modes[k].greedy) {
              const auto forced = working[l.i].ForcedToken();
              if (forced) {
                if (l.st->block == Block::kThinking)
                  l.st->budget_closed = true;
                const auto tk = static_cast<g::TextRunnerToken>(*forced);
                const bool stop = at >= max_context_ ||
                                  (l.st->stop_at_eos() && tok_->IsStop(tk));
                l.st->pending = g::TextDecodeSelection{
                    .stop = stop,
                    .token = tk,
                    .piece = stop ? std::string{} : Piece(*l.st, tk)};
              } else if (at >= max_context_) {
                l.st->pending =
                    g::TextDecodeSelection{.stop = true, .piece = {}};
              } else if (amax[k] < 0) {
                throw std::runtime_error(
                    "target logits contain no finite values");
              } else if (working[l.i].CanSelectArgmax(
                             static_cast<sampling::TokenId>(amax[k]), false) &&
                         RunnerAllowsToken(
                             *l.st, static_cast<g::TextRunnerToken>(amax[k]))) {
                const auto tk = static_cast<g::TextRunnerToken>(amax[k]);
                const bool stop = l.st->stop_at_eos() && tok_->IsStop(tk);
                l.st->pending = g::TextDecodeSelection{
                    .stop = stop,
                    .token = tk,
                    .piece = stop ? std::string{} : Piece(*l.st, tk)};
              } else {
                std::span<const float> row;
                engine_->ReadVerifyRows(k, 1, &row);
                l.st->pending = Select(*l.st, working[l.i], row, at);
              }
            } else {
              l.st->pending =
                  Select(*l.st, working[l.i], out.subspan(k * V, V), at);
            }
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        });
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t1)
                .count();
        const std::lock_guard lock(dsp_mutex_);
        if (nl >= 2)
          costs_batch_.ObserveVerify(nl, ms);
        // what a plain step of nl requests costs (verification steps of nl
        // rows from fewer requests are cheaper and share costs_batch_)
        double& plain = plain_batch_ms_[static_cast<std::size_t>(nl)];
        plain = plain > 0 ? plain + 0.1 * (ms - plain) : ms;
        if (neural)  // drafting that bought nothing
          batch_backoff_[B].Observe(nl, ms + draft_ms, plain / std::max(nl, 1),
                                    1.0);
      }
    } else {
      std::vector<Session*> sessions;
      std::vector<std::size_t> counts;
      std::vector<std::int32_t> rows;
      rows.reserve(layout.Total());
      std::vector<std::size_t> keeps(lanes.size(), 0);
      std::vector<bool> use_gpu_lin(lanes.size(), false);
      std::vector<std::array<std::uint64_t, Engine::kMaxVerifyRows + 1>>
          lane_draws(lanes.size());
      std::array<Engine::LinearSample, Engine::kMaxVerifyRows> ls{};
      bool any_greedy = false, any_host = false, any_gpu_lin = false;
      for (std::size_t k = 0; k < lanes.size(); ++k) {
        auto& l = lanes[k];
        sessions.push_back(l.ss);
        counts.push_back(layout.Count(k));
        rows.push_back(l.anchor);
        rows.insert(rows.end(), l.drafts, l.drafts + l.width);
        l.pos = l.ss->position();
        use_gpu_lin[k] =
            l.mode.gpu_linear &&
            l.pos + static_cast<std::size_t>(l.width) + 1 < max_context_;
        if (use_gpu_lin[k]) {
          auto ahead = working[l.i];
          const auto& scfg = ahead.config();
          for (int j = 0; j <= l.width; ++j) {
            lane_draws[k][j] = ahead.rng_state();
            ls[layout.First(k) + static_cast<std::size_t>(j)] = {
                .temperature = scfg.temperature,
                .min_p = scfg.min_p,
                .u = ahead.Uniform()};
          }
          lane_draws[k][l.width + 1] = ahead.rng_state();
          any_gpu_lin = true;
        } else if (l.mode.greedy) {
          any_greedy = true;
        } else {
          any_host = true;
        }
      }
      std::span<const float> out;
      std::int32_t amax[Engine::kMaxVerifyRows] = {};
      std::int32_t gpu_samp[Engine::kMaxVerifyRows] = {};
      bool ok = true;
      try {
        engine_->VerifyBatch(
            sessions, counts, rows, any_host ? &out : nullptr,
            any_greedy ? amax : nullptr,
            any_gpu_lin
                ? std::span<const Engine::LinearSample>(ls.data(), rows.size())
                : std::span<const Engine::LinearSample>{},
            any_gpu_lin ? gpu_samp : nullptr);
      } catch (...) {
        for (const auto& l : lanes)
          steps[l.i].failure = std::current_exception();
        ok = false;
      }
      const std::size_t V = engine_->config().n_vocab_text;
      const auto rows_of = [&](std::size_t k) {
        const auto& l = lanes[k];
        return (l.mode.greedy || use_gpu_lin[k])
                   ? std::span<const float>{}
                   : out.subspan(layout.First(k) * V, layout.Count(k) * V);
      };
      int emitted = 0;
      if (ok) {
        // selections on a thread per request (disjoint states), then the
        // commits in order
        std::size_t host_rows = 0;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          host_rows +=
              (lanes[k].mode.greedy || use_gpu_lin[k]) ? 0 : layout.Count(k);
        ForEachLane(lanes.size(), host_rows, [&](std::size_t k) {
          auto& l = lanes[k];
          try {
            keeps[k] = Resolve(
                *l.st, working[l.i], steps[l.i], l.budget, l.pos, l.width,
                l.drafts, rows_of(k), amax + layout.First(k), l.mode.greedy,
                l.copied || !l.typical ? 0 : l.width, layout.First(k),
                use_gpu_lin[k] ? (gpu_samp + layout.First(k)) : nullptr,
                use_gpu_lin[k] ? lane_draws[k].data() : nullptr);
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        });
        // one commit for every lane that resolved (failed lanes keep 0); keep
        // logits lazily on device since Resolve already populated st.pending
        std::vector<Session*> cs;
        std::vector<std::size_t> ck;
        std::vector<std::span<const float>> cl;
        for (std::size_t k = 0; k < lanes.size(); ++k)
          if (keeps[k] > 0) {
            cs.push_back(lanes[k].ss);
            ck.push_back(keeps[k]);
            cl.emplace_back();
          }
        bool committed = true;
        try {
          engine_->CommitVerifyBatch(cs, ck, cl);
        } catch (...) {
          committed = false;
          for (std::size_t k = 0; k < lanes.size(); ++k)
            if (keeps[k] > 0)
              steps[lanes[k].i].failure = std::current_exception();
        }
        for (std::size_t k = 0; k < lanes.size() && committed; ++k) {
          auto& l = lanes[k];
          const std::size_t keep = keeps[k];
          if (keep == 0)
            continue;  // failed above
          try {
            emitted += static_cast<int>(keep);
            if (l.width > 0) {
              steps[l.i].draft_rounds = 1;
              steps[l.i].draft_tokens = static_cast<std::size_t>(l.width);
              steps[l.i].draft_accepted_tokens = keep - 1;
            }
            if (l.copied && l.width > 0) {
              steps[l.i].lookup_tokens = static_cast<std::size_t>(l.width);
              steps[l.i].lookup_accepted_tokens = keep - 1;
              l.st->lookup.Observe(l.copy_start,
                                   static_cast<std::size_t>(l.width), keep - 1);
              l.st->copy_backoff.Observe(l.width, static_cast<int>(keep) - 1);
            }
            const std::lock_guard lock(dsp_mutex_);
            DsparkCalibration& cal = Calibration(l);
            for (int j = 0; j < l.width && j < static_cast<int>(keep); ++j)
              cal.Observe(l.conf[j], j + 1 < static_cast<int>(keep));
          } catch (...) {
            steps[l.i].failure = std::current_exception();
          }
        }
      }
      if (ok) {
        const double ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t1)
                .count();
        const std::lock_guard lock(dsp_mutex_);
        costs_batch_.ObserveVerify(static_cast<int>(rows.size()), ms);
        const double plain = plain_batch_ms_[static_cast<std::size_t>(nl)];
        batch_backoff_[B].Observe(
            emitted,
            std::chrono::duration<double, std::milli>(Clock::now() - t0)
                .count(),
            (plain > 0 ? plain : costs_batch_.Verify(nl)) / nl, 1.0);
      }
    }
    return true;
  }

  /// DSpark cycle: the anchor (the pending token, or a selection from the
  /// session's logits) is emitted, the drafter proposes up to seven tokens
  /// after it, and one Engine::Verify step evaluates the anchor and the first
  /// W proposals (W from ChooseDsparkWidth); Resolve keeps the proposals the
  /// request's own selections confirm. So every emitted token and draw is the
  /// one plain decoding gives.
  [[nodiscard]] g::TextDecodeStep DecodeStep(
      g::TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!engine_->batch_capable())
      return g::TextModelRunner::DecodeStep(state, max_tokens, sampler);
    g::TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    auto& st = Require(state);
    sampling::SamplerState working(sampler);
    g::TextDecodeSelection anchor = TakeAnchor(st, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      sampler.CopyDrawStateFrom(working);
      return step;
    }
    const auto a = anchor.token;
    step.selections.push_back(std::move(anchor));
    SingleDraft request{.st = st,
                        .working = working,
                        .anchor = a,
                        .budget = max_tokens - 1,
                        .start = Clock::now()};
    DsparkDraftProvider provider{*this};
    core::speculative::VerificationLoop::RunPrepared(
        provider, request, [&](const SingleDraft& proposed) {
          return VerifyDraft(proposed, step, sampler);
        });
    return step;
  }

  /// Several requests: their anchors (the pending token, or a selection from
  /// the session's logits) are emitted, each drafts after its anchor, and one
  /// Engine::VerifyBatch step evaluates every anchor and the proposals the
  /// joint width policy keeps (ChooseDsparkBatchWidths: rows go to the
  /// drafts most likely to survive while they pay for their share of the
  /// step); Resolve then keeps, per request, the proposals its own
  /// selections confirm. Without proposals the step is a batched one-token
  /// decode. Every row has the arithmetic of the request's lone one-token
  /// decode, so each request's tokens and draws are those of plain decoding.
  [[nodiscard]] std::vector<g::TextDecodeStep> DecodeBatch(
      std::span<const g::TextRunnerDecode> decodes) const override {
    if (decodes.size() < 2 || decodes.size() > decode_batch_capacity_ ||
        !engine_->batch_capable())
      return g::TextModelRunner::DecodeBatch(decodes);
    const auto t0 = Clock::now();
    std::vector<g::TextDecodeStep> steps(decodes.size());
    std::vector<sampling::SamplerState> working;
    working.reserve(decodes.size());
    std::vector<DraftLane> lanes;
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      working.emplace_back(decodes[i].sampler.get());
      auto& step = steps[i];
      step.execution_plan = {.kind = g::TextExecutionPlanKind::kBatched,
                             .physical_width = decodes.size()};
      try {
        auto& st = Require(decodes[i].state.get());
        g::TextDecodeSelection anchor = TakeAnchor(st, working[i]);
        if (anchor.stop || decodes[i].max_tokens == 0) {
          step.stop = anchor.stop;
          step.terminal_logprobs = std::move(anchor.logprobs);
          continue;
        }
        DraftLane l{.i = i,
                    .st = &st,
                    .ss = &st.session(),
                    .anchor = static_cast<std::int32_t>(anchor.token),
                    .budget = decodes[i].max_tokens - 1};
        step.selections.push_back(std::move(anchor));
        lanes.push_back(l);
      } catch (...) {
        step.failure = std::current_exception();
      }
    }
    BatchDraft request{lanes, working, steps, static_cast<int>(lanes.size())};
    DsparkDraftProvider provider{*this};
    core::speculative::VerificationLoop::RunPreparedBatch(
        provider, request,
        [&](std::span<DraftLane> prepared, const auto& layout) {
          return VerifyDraftBatch(prepared, request, layout, t0);
        });
    for (std::size_t i = 0; i < decodes.size(); ++i)
      decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
    return steps;
  }

  [[nodiscard]] std::optional<g::TextDecodeSelection> PreviewFirstToken(
      g::TextRunnerState& state,
      sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  /// The encoder's workspace grows to the largest image seen (up to ~1 GiB)
  /// and is needed only while one is encoded. Upstream releases it when the
  /// scheduler goes idle; this fork's scheduler has no idle hook yet, so it
  /// is kept (unused).
  void Idle() const {
    if (!vision_)
      return;
    std::lock_guard<std::mutex> lock(vision_mutex_);
    const std::shared_lock<std::shared_mutex> gate(CaptureGate());
    vision_->ReleaseWorkspace();
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const g::TextRunnerState& state) const override {
    return Require(state).session().position();
  }
  /// The scheduler's device-loss checks (idle probe, and after a failed work
  /// unit): see DeviceProbe.
  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    return probe_.Poll();
  }
  [[nodiscard]] bool DeviceUsable() const override { return probe_.Usable(); }

private:
  static constexpr std::size_t kMaxStepTokens = 4096;
  static constexpr std::size_t kVisionDim = 2304;
  static constexpr int kLowDetailMaxSide = 512;
  static constexpr std::size_t kVisionScratchBytes = std::size_t{1} << 30;

  /// The image's encoder rows: from the image cache, or encoded once (the
  /// encoder is single-threaded) into rows of their own.
  void EnsureRows(ImageEntry& e) const {
    std::lock_guard<std::mutex> entry_lock(e.mutex);
    if (e.rows != nullptr)
      return;
    if ((e.rows = image_cache_.FindRows(e.image->digest)) != nullptr) {
      if (e.rows->count != e.count)
        throw std::logic_error(
            "inkling2: cached image rows do not match the prompt");
      return;
    }
    std::lock_guard<std::mutex> lock(vision_mutex_);
    const std::shared_lock<std::shared_mutex> gate(
        CaptureGate());  // no graph capture while image kernels run
    vision::VisionEncoder::Result r;
    std::string why;
    if (vision_stream_ == nullptr &&
        hipStreamCreate(&vision_stream_) != hipSuccess)
      throw std::runtime_error("inkling2: cannot create the vision stream");
    const auto& px = e.image->pixels;
    if (!vision_->Encode(px.rgb.data(), px.w, px.h, vision_stream_, &r, &why))
      throw std::runtime_error("inkling2: image encoding failed: " + why);
    if (static_cast<std::size_t>(r.n_tokens) != e.count ||
        r.dim != static_cast<int>(kVisionDim))
      throw std::logic_error(
          "inkling2: image encoder row count does not match the prompt");
    auto rows = std::make_shared<ImageRows>();
    if (hipMalloc(&rows->device, e.count * kVisionDim * sizeof(float)) !=
        hipSuccess) {
      rows->device = nullptr;
      throw std::runtime_error("inkling2: out of device memory for image rows");
    }
    rows->count = e.count;
    if (hipMemcpyAsync(rows->device, r.embd,
                       e.count * kVisionDim * sizeof(float),
                       hipMemcpyDeviceToDevice, vision_stream_) != hipSuccess ||
        hipStreamSynchronize(vision_stream_) != hipSuccess)
      throw std::runtime_error("inkling2: image rows copy failed");
    image_cache_.PutRows(e.image->digest, rows);
    e.rows = std::move(rows);
  }

  MakeResources make_resources_;
  std::shared_ptr<Engine> engine_;
  // Growing regions per session (pages per row block), fixed after load.
  std::size_t ppb_;
  std::unique_ptr<::inkling2::text::Tokenizer> tok_;
  std::uint32_t max_context_;
  cache::Identity identity_;
  bool durable_;
  std::unique_ptr<vision::VisionEncoder> vision_;
  std::string vision_identity_;
  const std::size_t max_draft_;
  const std::size_t decode_batch_capacity_;
  // threads for the requests' selections (up to eight rows a step)
  mutable LanePool lane_pool_{
      std::min(7U, std::max(1U, std::thread::hardware_concurrency()) - 1)};
  mutable std::mutex vision_mutex_;
  mutable ImageCache image_cache_;
  mutable DeviceProbe probe_;
  mutable hipStream_t vision_stream_ = nullptr;
  g::TextRunnerToken t_header_{}, t_text_{}, t_thinking_{}, t_end_message_{},
      t_invoke_{};
  FramingTokens ft_;
  // DSpark width policy, shared by the requests
  mutable std::mutex dsp_mutex_;
  mutable DsparkCalibration cal_, cal_coupled_;
  // cycles open to typical acceptance (TypicalOpen): coupled proposals, and
  // the uncoupled (argmax) proposals of top-k/top-p/constrained sampled
  // requests
  mutable DsparkCalibration cal_typical_, cal_typical_plain_;
  // copied proposals (prompt lookup) of greedy and of sampled requests
  mutable DsparkCalibration cal_copy_, cal_copy_sampled_;
  mutable double plain_greedy_ms_ = 20.2, plain_sampled_ms_ = 20.8;
  mutable DsparkCosts costs_;
  // batched cycles: costs by total rows (several sessions' rows; plain batched
  // steps too) and a back-off per batch width
  mutable DsparkCosts costs_batch_ = DsparkCosts::Batched();
  mutable std::array<DsparkBackoff, Engine::kMaxDecodeBatch + 1>
      batch_backoff_{};
  // measured plain batched steps by request count (0: none yet)
  mutable std::array<double, Engine::kMaxDecodeBatch + 1> plain_batch_ms_{};
};

/// The layout of the identity text (schema line, artifact id,
/// tokenizer/template hash, state ABI) follows Gufo's
/// src/models/qwen/continuation_identity.cpp (MIT, v0.35.0, 0260e11).
///
/// Canonical compatibility identity of the cache adapter: everything that
/// changes what a restored checkpoint means. With a known artifact fingerprint
/// (disk cache) it is stable across processes; otherwise it names this
/// process's engine, so a RAM-only cache can never leak across loads.
cache::Identity BuildIdentity(const Inkling2RunnerOptions& options,
                              const core::GgufReader& reader,
                              const Engine& engine,
                              const std::string& fingerprint,
                              const std::string& draft_fingerprint,
                              std::string* error) {
  const auto& c = engine.config();
  ::inkling2::text::TokenizerData tokenizer;
  std::string why;
  if (!::inkling2::text::ReadTokenizerData(reader, &tokenizer, &why)) {
    if (error)
      *error = "inkling2: tokenizer metadata: " + why;
    return {};
  }
  crypto::Sha256Hasher hasher;
  const auto feed = [&](std::string_view text) {
    const std::uint64_t n = text.size();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(&n), sizeof n});
    hasher.Update(
        {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
  };
  feed(tokenizer.model);
  feed(tokenizer.pre);
  for (const auto& t : tokenizer.tokens)
    feed(t);
  for (const auto t : tokenizer.token_types)
    feed(std::to_string(t));
  for (const auto& m : tokenizer.merges)
    feed(m);
  feed(tokenizer.chat_template);
  std::ostringstream id;
  id << "schema=inkling2-component-cache-v1\n";
  if (!fingerprint.empty())
    id << "artifact_id=" << core::kGgufIdentityScheme << ':' << fingerprint
       << '\n';
  else
    id << "artifact_id=process:" << options.model_path << ':'
       << static_cast<const void*>(&engine) << '\n';
  id << "tokenizer_template_sha256=" << hasher.FinishHex() << '\n'
     << "template_impl=inkling2-cpp-renderer-v1\n"
     << "state_abi=" << Inkling2StateAbi(engine.kv_type()) << '\n'
     << Inkling2KvIdentity(engine.kv_type())
     << "\nconv_dtype=f32\nlogits_dtype=f32\nlogits_vocab=" << c.n_vocab_text
     << '\n'
     << "loop=phys:" << c.n_phys << " visits:" << c.n_visits
     << " core:" << c.core_start << '-' << c.core_end
     << " passes:" << c.n_passes << " swa_window:" << c.n_swa
     << " ring_rows:" << engine.ring_rows() << " chunk_rows:" << kRowsPerChunk
     << '\n'
     << "numerics=ubatch:" << engine.ubatch() << " softcap:" << c.logit_softcap
     << " log_scale:" << c.log_scale_floor << '/' << c.log_scale_alpha
     << " rms_eps:" << c.rms_eps << '\n'
     << "adapters=none\n";
  // Q8_0 at load computes other states from the same file. (Only then, so
  // the identity of the stored precision, and its disk checkpoints, stay.)
  if (engine.dense_q8_tensors() != 0)
    id << "dense_weights=q8_0-at-load:" << engine.dense_q8_tensors() << '\n';
  // A drafter's context rows are part of the checkpoints.
  if (engine.has_drafter())
    id << "speculative=dspark:"
       << (draft_fingerprint.empty() ? "process" : draft_fingerprint) << '\n';
  else
    id << "speculative=none\n";
  const auto text = id.str();
  return {text.begin(), text.end()};
}

/// The context the model was trained for (1,048,576 for Inkling 2 Mini): the
/// default when the command line names none.
std::uint32_t NativeContext(const core::GgufReader& reader) {
  const auto arch =
      reader.GetMetadataString("general.architecture").value_or("inkling2");
  return reader.GetMetadataUint32(std::string(arch) + ".context_length")
      .value_or(1048576);
}

}  // namespace

DefaultContext PlanDefaultContext(const core::GgufReader& reader,
                                  std::size_t sessions, bool dspark,
                                  KvType kv) {
  DefaultContextInputs in;
  in.native_context = NativeContext(reader);
  int device = 0;
  std::string why;
  in.demand = hipGetDevice(&device) == hipSuccess &&
              mem::DemandMappingSupported(device, &why);
  (void)hipGetLastError();
  if (const auto host = mem::SampleHostMemory()) {
    in.host_available = host->available;
    in.host_total = host->total;
  }
  for (const auto& region : reader.GetMappedRegions())
    in.weight_bytes += region.size;
  in.sessions = std::max<std::size_t>(1, sessions);
  Inkling2Config config;
  if (ParseConfig(reader, &config, &why)) {
    const StateLayout layout(config, 1024 + Engine::kUbatch, dspark, kv);
    in.fixed_session_bytes = layout.SessionBytes(0) + layout.logits_bytes();
    in.bytes_per_token = layout.GrowingBytesPerToken();
  } else {
    in.bytes_per_token = (dspark ? 18 : 16) * kKvRowBytes;
  }
  // KVarN: a prompt chunk unpacks its prefix into the engine's workspace
  // (FP16 K and V of one visit, I5-DESIGN.md D-I5-4).
  if (IsKvarn(kv))
    in.bytes_per_token += 2 * kKvRowBytes;
  return ChooseDefaultContext(in);
}

std::shared_ptr<server::TextModelRunner> CreateInkling2TextRunner(
    const Inkling2RunnerOptions& options, std::string* error) {
  try {
    std::shared_ptr<const core::GgufReader> reader = options.reader;
    if (!reader) {
      core::GgufOpenOptions open;
      open.allow_unsized_tensors = true;
      std::string why;
      std::shared_ptr<core::GgufReader> opened =
          core::GgufReader::OpenFile(options.model_path, &why, open);
      if (!opened) {
        if (error)
          *error = "inkling2: cannot open " + options.model_path + ": " + why;
        return nullptr;
      }
      reader = std::move(opened);
    }
    const bool dspark = !options.dspark_model_path.empty();
    const std::uint32_t max_context =
        options.max_context ? options.max_context : NativeContext(*reader);
    std::string why;
    auto tok = ::inkling2::text::Tokenizer::CreateFromGguf(*reader, &why);
    if (!tok) {
      if (error)
        *error = "inkling2: tokenizer: " + why;
      return nullptr;
    }
    auto engine =
        Engine::Create(reader, max_context, &why, options.kv_cache_type,
                       options.dense_precision);
    if (!engine) {
      if (error)
        *error = why;
      return nullptr;
    }
    if (dspark && !engine->AttachDrafter(options.dspark_model_path, &why,
                                         DraftPrecision::kQ8_0,
                                         options.max_draft_tokens)) {
      if (error)
        *error = "inkling2: " + why;
      return nullptr;
    }
    // The state page ledger holds every session at its full context: demand
    // mapping never takes more than whole allocation did (I6A-DESIGN.md).
    // --kv-pool-bytes caps it below that; row admission then waits while the
    // ledger is short (one request at a time is guaranteed its full context).
    if (engine->demand_mapped()) {
      const std::size_t sessions = std::max<std::size_t>(1, options.sessions);
      const auto session_pages =
          CapacityPages(1, engine->pages_per_block(), max_context,
                        Session::kKvMarginRows, engine->block_rows());
      const auto capacity = PoolCapacityPages(
          sessions * session_pages, session_pages, options.kv_pool_bytes, &why);
      if (capacity == 0) {
        if (error)
          *error = "inkling2: " + why;
        return nullptr;
      }
      engine->state_pages()->SetCapacityPages(capacity);
      const auto c = engine->state_pages()->counts();
      g::Logger::Info(
          "loader",
          "event=inkling2_state_memory mode=demand sessions=" +
              std::to_string(sessions) +
              " context=" + std::to_string(max_context) + " capacity_pages=" +
              std::to_string(c.capacity_pages) + " capacity_bytes=" +
              std::to_string(std::uint64_t{c.capacity_pages} *
                             mem::kPageBytes) +
              " full_context_pages=" +
              std::to_string(sessions * session_pages) +
              " kv_pool_bytes=" + std::to_string(options.kv_pool_bytes) +
              " kv_cache_type=" + std::string(KvTypeName(engine->kv_type())) +
              " pages_per_block=" + std::to_string(engine->pages_per_block()) +
              " block_rows=" + std::to_string(engine->block_rows()) +
              " fixed_session_bytes=" +
              std::to_string(engine->session_bytes() -
                             engine->demand_mapped_bytes()));
    } else if (options.kv_pool_bytes != 0) {
      if (error)
        *error =
            "inkling2: --kv-pool-bytes needs demand-mapped session state, "
            "which this device does not provide";
      return nullptr;
    } else {
      g::Logger::Info("loader",
                      "event=inkling2_state_memory mode=whole session_bytes=" +
                          std::to_string(engine->session_bytes()));
    }
    if (max_context > engine->config().n_ctx_train)
      std::fprintf(stderr,
                   "inkling2: warning: context %u exceeds the model's training "
                   "context %u\n",
                   max_context, engine->config().n_ctx_train);
    // A disk cache needs an identity that survives the process: the server
    // passes the artifacts' sha256 when --cache-disk is set.
    const std::string& fingerprint = options.model_artifact_fingerprint;
    const std::string draft_fingerprint =
        dspark ? options.draft_model_artifact_fingerprint : std::string{};
    if (dspark && !fingerprint.empty() && draft_fingerprint.empty()) {
      if (error)
        *error =
            "inkling2: a disk cache with DSpark needs the drafter's "
            "fingerprint";
      return nullptr;
    }
    const auto identity = BuildIdentity(options, *reader, *engine, fingerprint,
                                        draft_fingerprint, &why);
    if (identity.empty()) {
      if (error)
        *error = why;
      return nullptr;
    }
    const bool durable = !fingerprint.empty();
    std::unique_ptr<vision::VisionEncoder> vision;
    std::string vision_identity;
    if (!options.vision_model_path.empty()) {
      vision = std::make_unique<vision::VisionEncoder>();
      if (!vision->Load(options.vision_model_path, &why)) {
        if (error)
          *error = "inkling2: mmproj " + options.vision_model_path + ": " + why;
        return nullptr;
      }
      vision_identity = "inkling2-vision-v1:" +
                        crypto::Sha256FileHex(options.vision_model_path);
    }
    // --draft-tokens (the drafter's whole block by default)
    const int max_draft =
        dspark ? dsp::ProposalCapacity(options.max_draft_tokens) : 0;
    if (!engine->AttachLoras(options.lora, &why)) {
      if (error)
        *error = why;
      return nullptr;
    }
    return std::make_shared<Inkling2Runner>(
        std::shared_ptr<Engine>(std::move(engine)), std::move(tok), max_context,
        identity, durable, options.make_cache_resources, std::move(vision),
        std::move(vision_identity), max_draft, options.sessions);
  } catch (const std::exception& e) {
    if (error)
      *error = std::string("inkling2: ") + e.what();
    return nullptr;
  }
}

std::shared_ptr<const adapt::LoraRegistry> Inkling2Loras(
    const server::TextModelRunner& runner) {
  const auto* inkling = dynamic_cast<const Inkling2Runner*>(&runner);
  return inkling != nullptr ? inkling->Loras() : nullptr;
}

}  // namespace gufo::models::inkling2
