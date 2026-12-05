#ifndef GUFO_SERVER_TEXT_MODEL_RUNNER_HPP_
#define GUFO_SERVER_TEXT_MODEL_RUNNER_HPP_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/ledger.hpp"
#include "src/cli/serve/continuation_cache.hpp"
#include "src/cli/serve/request_memory_budget.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_publication_wait.hpp"
#include "src/core/sampling.hpp"

namespace gufo::server {

struct ComponentCacheResources;

using TextRunnerToken = ContinuationToken;

/// Immutable model-owned input which travels with one scheduled request.
/// Cache identity supplements token IDs for inputs such as image embeddings.
struct TextPromptContext {
  virtual ~TextPromptContext() = default;
  std::vector<std::uint8_t> cache_identity;
  std::vector<ContinuationInputPrefix> cache_prefixes;
  [[nodiscard]] std::span<const std::uint8_t> CacheIdentity(
      std::size_t token_count) const {
    return PrefixInputIdentity(cache_identity, cache_prefixes, token_count);
  }
  /// True when the context stays correct for any tokenization of the same
  /// prompt text: no token positions, input rows or prepared handles. The
  /// host may then rewrite a replayed answer to the tokens a live frontier
  /// sampled for that text (upstream #1154, #1427), as for a request without
  /// a context. A context with cache inputs is never rewritten. The default
  /// keeps the rendered tokens.
  [[nodiscard]] virtual bool TokenizationIndependent() const { return false; }
};

/// Whether a prompt with `context` may be aligned to a live frontier's
/// sampled tokens (TextGenerationScheduler::Submit): no context, or one that
/// is independent of the tokenization and carries no cache inputs.
[[nodiscard]] inline bool AllowsFrontierAlignment(
    const TextPromptContext* context) {
  return context == nullptr ||
         (context->TokenizationIndependent() &&
          context->cache_identity.empty() && context->cache_prefixes.empty());
}

struct TextPreparedPrompt {
  std::vector<TextRunnerToken> tokens;
  std::shared_ptr<const TextPromptContext> context;
  /// Snapshot before mutable assistant framing. Zero uses the complete prompt.
  std::size_t cache_prefix_tokens{0};
  /// Shared leading-instruction frontier, supplied by prompt preparation.
  /// Zero when the renderer cannot provide a safe token boundary.
  std::size_t system_prefix_tokens{0};
  /// Prior generated assistant tokens, also present in the prompt, for
  /// penalties.
  std::shared_ptr<const std::vector<sampling::TokenId>> generated_prefix;
};

/// A `score_assistant` request: the prompt before the scored assistant
/// content, and that content's tokens.
struct TextScoringPrompt {
  TextPreparedPrompt prompt;
  std::vector<TextRunnerToken> answer;
};

struct TextRunnerCacheOptions {
  /// Legacy (non-component) runners only: their in-process snapshot cache
  /// takes min(model snapshot budget, kAutomaticMaxBytes) after session
  /// allocation, with at most kMaxEntries snapshots. Component-cache runners
  /// keep no RAM checkpoint tier: continuations reuse
  /// the live slot (or a point kept with it: a rewind point or the held
  /// prompt end, which with a disk lasts only while its write is queued), a
  /// capture still queued for the disk, then the disk cache.
  static constexpr std::size_t kAutomaticMaxBytes = std::size_t{32} << 30;
  static constexpr std::size_t kMaxEntries = 128;
  /// Paged attention rows: bytes of the device KV block pool every session
  /// shares, taking blocks as it writes. Zero sizes the pool for every
  /// session at the full context. Runners without paged rows refuse a
  /// nonzero value at load.
  std::size_t kv_pool_bytes{0};
};

struct TextRunnerDiskCacheOptions {
  static constexpr std::size_t kDefaultCapacityBytes =
      std::size_t{8} * 1024U * 1024U * 1024U;
  std::filesystem::path directory;
  std::size_t capacity_bytes{kDefaultCapacityBytes};
  /// Zero selects 1/8 of available host RAM, capped at capacity_bytes.
  std::size_t staging_capacity_bytes{0};
  /// Shared prefixes shorter than this are cheaper to prefill than to restore.
  std::size_t shared_prefix_min_tokens{128};
  /// Bound on shared-prefix snapshots written while prefilling one request.
  std::size_t shared_prefix_max_boundaries{4};
  /// Minimum token advance before a checkpoint is worth persisting.
  ///
  /// Continuations advance by a few hundred tokens per turn, so persisting
  /// every turn rewrites a largely identical snapshot. The tokens between two
  /// checkpoints are cheaper to re-prefill than that write. Zero disables the
  /// gate.
  std::size_t min_checkpoint_step_tokens{2048};
};

/// MemAvailable from /proc/meminfo text minus CmaFree, in bytes. Free CMA
/// pages count as available but only hold movable pages, not GPU
/// allocations; the kernel's KHO scratch area can make that several GiB.
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoAvailableBytes(
    std::string_view meminfo);
/// `host_available` bounded by every cgroup v2 memory limit from the process's
/// cgroup (named in `membership_text`, the /proc/self/cgroup contents) up to
/// `root`. Inactive file pages in memory.stat are reclaimable page cache and
/// are not counted as used; without that line, memory.current is used as is.
[[nodiscard]] std::uint64_t CgroupAvailableBytes(
    const std::filesystem::path& root, std::string_view membership_text,
    std::uint64_t host_available);
/// RAM always left to the OS and other processes by an explicit cache limit.
inline constexpr std::uint64_t kHostSnapshotHeadroomBytes = std::uint64_t{4}
                                                            << 30;

/// The host memory figures the snapshot budgets derive from, in bytes.
struct HostMemorySample {
  /// MemAvailable, or the platform's available figure without /proc/meminfo.
  std::uint64_t available{};
  /// CmaFree: free CMA pages, KHO scratch included. MemAvailable counts them,
  /// but they hold only movable pages (page cache, anonymous memory), never
  /// pinned or GPU memory.
  std::uint64_t cma_free{};
  /// Room left under the process's cgroup v2 limits; the maximum without one.
  std::uint64_t cgroup_available{std::numeric_limits<std::uint64_t>::max()};
};
/// MemAvailable and CmaFree from /proc/meminfo text; nullopt when MemAvailable
/// is missing. The cgroup field keeps its default.
[[nodiscard]] std::optional<HostMemorySample> MeminfoSample(
    std::string_view meminfo);
/// This host's sample now: /proc/meminfo and /proc/self/cgroup.
[[nodiscard]] HostMemorySample SampleHostMemory();
/// RAM that pinned and GPU memory may still take: available less free CMA
/// pages, within the cgroup limit.
[[nodiscard]] std::uint64_t PinnableBytes(const HostMemorySample& sample);
/// Automatic snapshot budget: half of PinnableBytes().
[[nodiscard]] std::uint64_t SnapshotBudgetBytes(const HostMemorySample& sample);
/// Most an explicit cache limit may pin: available less the larger of free
/// CMA pages and kHostSnapshotHeadroomBytes, within the cgroup limit less the
/// headroom. The reserve and free CMA pages overlap: the OS and other
/// processes keep their headroom in pages pins cannot use, so it is not
/// subtracted twice (upstream #1198). Pins still never count CMA pages.
[[nodiscard]] std::uint64_t SnapshotCeilingBytes(
    const HostMemorySample& sample);

/// Host RAM still available for pinned and GPU memory: PinnableBytes() of a
/// fresh sample. Unified-memory device allocations draw from the same RAM.
[[nodiscard]] std::uint64_t HostAvailableBytes();
/// Automatic snapshot budget for this host: SnapshotBudgetBytes() of a fresh
/// sample.
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Most an explicit --cache-ram-bytes may claim on this host:
/// SnapshotCeilingBytes() of a fresh sample.
[[nodiscard]] std::size_t HostSnapshotCeilingBytes();

enum class TextExecutionPlanKind : std::uint8_t {
  kSerial,
  kBatched,
};

struct TextExecutionPlan {
  TextExecutionPlanKind kind{TextExecutionPlanKind::kSerial};
  std::size_t physical_width{1};

  bool operator==(const TextExecutionPlan&) const = default;
};

struct TextRunnerCapabilities {
  bool incremental_prefill{false};
  bool snapshot{false};
  bool fork{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  bool batched_multi_token_decode{false};
  /// Zero means no physical-width limit.
  std::size_t batched_multi_token_decode_max_width{0};
  bool prefix_reuse{true};
  bool in_pass_checkpoint{false};
  /// A completed prefill step leaves a consistent state, so a cancelled
  /// request can keep it as a live prefix for a superseding request.
  bool partial_prefill_retention{false};
  /// Interrupted prefill rolls back to its entry frontier without consuming
  /// input, so cancellation need not wait for the whole pass.
  bool prefill_rollback{false};
  /// Prefill continues a prompt exactly only from positions divisible by
  /// this. Intermediate pass ends and published prompt checkpoints are
  /// rounded down to it, except the complete prompt, which only an
  /// unchanged retry restores; one keeps every position.
  std::size_t prefill_alignment{1};
  /// Budget of a lone prefill step (no other request prefilling, capturing,
  /// decoding or waiting) while a session is free, instead of the admission
  /// interval (kAdmissionPrefillTokens). Zero, or at most the interval,
  /// keeps the interval. A request arriving during the step waits for it;
  /// the next step is bounded again.
  std::size_t lone_prefill_tokens{0};
};

/// Model-owned compatibility identity for restart-safe snapshots.
///
/// The bytes are canonical and opaque to serving code. They must cover every
/// model, tokenizer, template, layout, precision, context-policy, and adapter
/// property that can change restored continuation semantics. Executable
/// revisions are intentionally excluded when they retain the same state ABI.
struct TextRunnerPersistenceDescriptor {
  std::vector<std::uint8_t> compatibility_identity;
  std::uint32_t payload_version{0};

  bool operator==(const TextRunnerPersistenceDescriptor&) const = default;
};

struct TextRunnerDescriptor {
  std::string model_id;
  std::string state_abi;
  std::uint32_t max_context{0};
  /// The attention KV storage (`--kv-cache-type` name) and the layout
  /// version of its cache components; empty and zero for runners without
  /// one. Reported in each request's component cache timings.
  std::string kv_cache_type;
  std::uint32_t kv_layout_version{0};
  TextRunnerCapabilities capabilities;
  std::optional<TextRunnerPersistenceDescriptor> persistence;
};

/// Optional byte claims made before state allocation.
///
/// A missing value is an explicit "not yet measurable" claim. When both the
/// aggregate state capacity and per-request state are known, the common pool
/// validates the requested concurrency before creating model-private state.
struct TextRunnerResourceClaim {
  std::optional<std::size_t> resident_weights_bytes;
  std::optional<std::size_t> state_capacity_bytes;
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
  /// Aggregate bytes currently available for immutable retained snapshots.
  ///
  /// The pool queries this again after creating all mutable request states.
  std::optional<std::size_t> retained_snapshot_capacity_bytes;
  /// Most an explicit RAM-cache limit may claim. Missing means the automatic
  /// retained_snapshot_capacity_bytes is also the ceiling.
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;
  bool requires_device_runtime_lock{false};
};

struct TextRunnerMeasuredResources {
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
};

struct TextPrefillStep {
  std::size_t consumed_tokens{0};
  bool decode_ready{false};
  double checkpoint_ms{0};
  bool interrupted{false};
};

/// Hashed n-gram embedding rows a request gathered. Each row was copied from
/// a duplicate in the same gather, served by the row cache or read from disk.
struct TextRunnerNgramRows {
  std::uint64_t rows{0};
  std::uint64_t dedup_rows{0};
  std::uint64_t cache_hits{0};
  std::uint64_t disk_reads{0};
};

struct TextDecodeSelection {
  bool stop{false};
  TextRunnerToken token{0};
  std::string piece;
  std::optional<sampling::TokenLogprobs> logprobs;
};

struct TextDecodeStep {
  std::vector<TextDecodeSelection> selections;
  /// Number of speculative verification rounds actually executed.
  std::size_t draft_rounds{0};
  std::size_t draft_tokens{0};
  std::size_t draft_accepted_tokens{0};
  /// Of draft_tokens: proposals copied from the context (prompt lookup).
  std::size_t lookup_tokens{0};
  std::size_t lookup_accepted_tokens{0};
  bool stop{false};
  std::optional<sampling::TokenLogprobs> terminal_logprobs;
  /// Execution actually used for this request, including model-owned subgroup
  /// dispatch. A runner's advertised maximum is not evidence of batching.
  TextExecutionPlan execution_plan{};
  std::exception_ptr failure{};
};

/// Model-private state driven only through TextModelRunner work units.
class TextRunnerState : public ContinuationState {
public:
  using CancellationCheck = std::function<bool()>;

  void SetStopAtEos(bool value) noexcept { stop_at_eos_ = value; }
  [[nodiscard]] bool stop_at_eos() const noexcept { return stop_at_eos_; }

  /// Prompt tokens past the next Prefill's frontier, up to the frontier
  /// planned after it. A runner may read their inputs ahead during that call
  /// but never consumes them. Empty outside a prefill step.
  void SetPrefillLookahead(std::span<const TextRunnerToken> tokens) noexcept {
    prefill_lookahead_ = tokens;
  }
  [[nodiscard]] std::span<const TextRunnerToken> prefill_lookahead()
      const noexcept {
    return prefill_lookahead_;
  }

  /// Requests the scheduler holds during the next DecodeStep, this one
  /// included: queued, waiting for admission or rows, prefilling, capturing
  /// or decoding. A runner may keep a step that only pays off alone (a wide
  /// verification) for when it is 1.
  void SetResidentRequests(std::size_t count) noexcept {
    resident_requests_ = count;
  }
  [[nodiscard]] std::size_t resident_requests() const noexcept {
    return resident_requests_;
  }
  /// Whether the next Prefill step runs with nothing else in flight (no other
  /// request prefilling, capturing, decoding or waiting). A runner may keep
  /// a step that only pays off alone (Flash-Next's wide pass) for it.
  void SetLonePrefill(bool lone) noexcept { lone_prefill_ = lone; }
  [[nodiscard]] bool lone_prefill() const noexcept { return lone_prefill_; }

  /// Installs a request-scoped cancellation check for model calls that can
  /// yield internally. Implementations that only yield between work units may
  /// keep the default no-op behavior.
  virtual void SetCancellationCheck(const CancellationCheck&) {}

  /// Actual request-owned allocations when the provider can measure them.
  [[nodiscard]] virtual TextRunnerMeasuredResources MeasuredResources()
      const noexcept {
    return {};
  }

private:
  bool stop_at_eos_{true};
  std::size_t resident_requests_{1};
  bool lone_prefill_{true};
  std::span<const TextRunnerToken> prefill_lookahead_;
};

/// Immutable model-owned continuation payload.
///
/// Common serving code may account for the payload but must not inspect or
/// reinterpret its bytes.
class TextRunnerSnapshot : public ContinuationSnapshot {
public:
  TextRunnerSnapshot() = default;
  ~TextRunnerSnapshot() override = default;

  TextRunnerSnapshot(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot& operator=(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot(TextRunnerSnapshot&&) = delete;
  TextRunnerSnapshot& operator=(TextRunnerSnapshot&&) = delete;
};

struct TextRunnerAdvance {
  std::reference_wrapper<TextRunnerState> state;
  TextRunnerToken token{0};
  std::exception_ptr* failure{nullptr};
};

struct TextRunnerScoring {
  std::reference_wrapper<TextRunnerState> state;
  std::span<const TextRunnerToken> prompt;
  std::span<const TextRunnerToken> tokens;
  std::vector<sampling::TokenLogprobs>* scored{nullptr};
  std::exception_ptr* failure{nullptr};
};

struct TextRunnerDecode {
  std::reference_wrapper<TextRunnerState> state;
  std::size_t max_tokens{0};
  std::reference_wrapper<sampling::SamplerState> sampler;
};

/// Coarse text-model adapter used by cache, scheduling, and HTTP layers.
///
/// Prefill and Advance are the only model execution work units. SelectNext
/// exposes the already-computed frontier token separately so streaming does
/// not wait for the following decode forward pass.
class TextModelRunner {
public:
  TextModelRunner() = default;
  virtual ~TextModelRunner() = default;

  TextModelRunner(const TextModelRunner&) = delete;
  TextModelRunner& operator=(const TextModelRunner&) = delete;
  TextModelRunner(TextModelRunner&&) = delete;
  TextModelRunner& operator=(TextModelRunner&&) = delete;

  [[nodiscard]] virtual TextRunnerDescriptor Descriptor() const = 0;
  [[nodiscard]] virtual TextRunnerResourceClaim ResourceClaim() const = 0;
  /// Frees optional device memory (not needed for correct output) when the
  /// configured sessions would not otherwise be admitted. Called once before
  /// any request state exists. Returns the bytes freed.
  virtual std::size_t ReleaseOptionalDeviceMemory() { return 0; }
  [[nodiscard]] virtual std::vector<TextExecutionPlan> SupportedPlans()
      const = 0;

  [[nodiscard]] virtual bool SupportsContinueFinalMessage() const {
    return false;
  }

  /// Prepared before serving and shared by all constrained requests.
  /// A null vocabulary means the runner does not support structured output.
  [[nodiscard]] virtual std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const {
    return nullptr;
  }
  [[nodiscard]] virtual sampling::JsonConstraint::ToolFormat ToolFormat()
      const {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }
  /// Reuse a compiled grammar bound to this runner's vocabulary.
  [[nodiscard]] std::shared_ptr<const sampling::TokenConstraint> BindConstraint(
      std::shared_ptr<const sampling::JsonConstraint> grammar) const;
  /// Builds the vocabulary BindConstraint uses now rather than in the first
  /// constrained request; later calls reuse it. Returns its token count.
  /// Returns zero when the runner has no structured output. Build failures
  /// propagate to the caller.
  std::size_t PrepareConstraintVocabulary() const;

  /// Reasoning tags for a token budget, as llama.cpp's chat format for the
  /// model defines them: `forced_end` is emitted once the budget is spent and
  /// any of `ends` closes reasoning early.
  struct ReasoningTags {
    std::string_view start;
    std::string_view forced_end;
    std::vector<std::string_view> ends;
  };
  [[nodiscard]] virtual ReasoningTags ReasoningBudgetTags() const {
    return {"<think>", "</think>", {"</think>"}};
  }
  /// The reasoning phase as a constraint grammar sees it (the tokens' own
  /// bytes), when that differs from this server's <think> spelling.
  struct ReasoningGrammarMarkup {
    /// The model's complete opener; empty when the prompt already opened the
    /// phase.
    std::string open;
    std::string close;
  };
  /// Null (the default) keeps <think>/</think>: ConstrainChatRequest wraps
  /// the grammar in a reasoning phase only for a kReasoning prompt, closed by
  /// </think>. A runner that returns markers (Inkling 2: its control tokens,
  /// upstream's ReasoningGrammarMarkers) gets that phase for kReasoning, and
  /// for kAuto too when `open` is set: the model may open a thought itself.
  [[nodiscard]] virtual std::optional<ReasoningGrammarMarkup>
  ReasoningGrammarMarkers(const ChatRequest&) const {
    return std::nullopt;
  }
  /// Zero when the vocabulary cannot be enumerated.
  [[nodiscard]] virtual std::uint32_t VocabularySize() const { return 0; }
  /// A budget for a prompt that opens reasoning, or null when the tags are not
  /// single tokens in this vocabulary.
  /// `may_force` keeps the UTF-8 table an unlimited budget otherwise skips,
  /// for a request whose loop guard may force the end (ForceReasoningEnd).
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningBudget>
  BuildReasoningBudget(std::size_t tokens,
                       std::span<const TextRunnerToken> prompt,
                       bool may_force = false) const;

  [[nodiscard]] virtual std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const = 0;
  /// Tokenizes control text such as `</think>` as the template renders it.
  [[nodiscard]] virtual std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const {
    return Tokenize(text);
  }
  [[nodiscard]] virtual std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const ChatRequest& request) const = 0;
  [[nodiscard]] virtual std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const {
    for (const auto& message : request.messages) {
      if (!message.images.empty()) {
        throw std::invalid_argument("model does not support image input");
      }
    }
    auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return TextPreparedPrompt{std::move(*tokens), {}};
  }
  /// Whether PrepareScoring and ScoreTokens are implemented.
  [[nodiscard]] virtual bool SupportsScoring() const { return false; }
  /// Splits a `score_assistant` request (SplitScoringRequest) into the
  /// prompt its model renders before the final assistant content and that
  /// content's tokens. Throws std::invalid_argument for a request it cannot
  /// score.
  [[nodiscard]] virtual TextScoringPrompt PrepareScoring(
      const ChatRequest&) const {
    throw std::invalid_argument("model does not support score_assistant");
  }
  /// Teacher forcing: the raw log-softmax of each of `tokens` given
  /// `prompt` and the tokens before it, with no sampling transformation (the
  /// `logprobs` definition). The state may hold any prefix of `prompt`
  /// (CheckpointPosition); the runner feeds the rest of the prompt with the
  /// scored tokens, sharing passes where it can. The state is left past the
  /// prompt and must not be published.
  [[nodiscard]] virtual std::vector<sampling::TokenLogprobs> ScoreTokens(
      TextRunnerState&, std::span<const TextRunnerToken>,
      std::span<const TextRunnerToken>) const {
    throw std::logic_error("runner does not support scoring");
  }
  /// ScoreTokens for several requests, each with its own state; each failure
  /// goes to its own `failure`. Runners may share passes between them
  /// (ScoringPackRows); the default scores one after another.
  virtual void ScoreBatch(std::span<const TextRunnerScoring> requests) const;
  /// Unfed rows (prompt rest and scored tokens) one shared scoring pass may
  /// hold across requests; zero when ScoreBatch shares no passes.
  [[nodiscard]] virtual std::size_t ScoringPackRows() const { return 0; }
  /// Size a prompt without execution-context admission or inference. Image
  /// runners override this to include their model's visual token expansion.
  [[nodiscard]] virtual std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const {
    // Use the text-only preparation here, including its capability check,
    // without constructing a derived runner's cache metadata.
    const auto prompt = TextModelRunner::PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  /// The text RenderAndTokenize tokenizes, or empty when the runner cannot
  /// render its template as text.
  [[nodiscard]] virtual std::optional<std::string> RenderPrompt(
      const ChatRequest&) const {
    return std::nullopt;
  }
  /// Whether the model writes a turn as a list of blocks (a thought may
  /// follow answer text) and its renderer writes ChatMessage::parts in order
  /// (upstream #1427). Default false: one thought before the text.
  [[nodiscard]] virtual bool ReplaysTurnBlocks() const { return false; }
  /// The generated reasoning tokens of `generated` (usage reasoning_tokens)
  /// for a runner whose thoughts open in its own output (Inkling 2's
  /// thought blocks). Empty: the host counts up to the template's </think>
  /// when the prompt opened reasoning, else reports none.
  [[nodiscard]] virtual std::optional<std::size_t> CountReasoningTokens(
      std::span<const TextRunnerToken>) const {
    return std::nullopt;
  }
  /// Called before cache restoration, prefill or selection, including
  /// a complete prefix hit. Must replace, never inherit, the previous request.
  virtual void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext> context) const {
    if (context != nullptr) {
      throw std::invalid_argument("model does not support this prompt context");
    }
  }
  [[nodiscard]] virtual TextGenerationBackend::InitialOutputState
  InitialOutputState(const ChatRequest&) const {
    return TextGenerationBackend::InitialOutputState::kAuto;
  }
  [[nodiscard]] virtual std::string Decode(
      std::span<const TextRunnerToken> tokens) const = 0;
  /// Whether `token` is a control (special) token: template framing such as
  /// an end of turn, never text a client wrote even when spelled the same.
  /// Cache alignment matches these only by ID (AlignToLiveFrontier). The
  /// default counts every token, which disables that alignment.
  [[nodiscard]] virtual bool IsControlToken(TextRunnerToken) const {
    return true;
  }

  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> CreateState()
      const = 0;

  [[nodiscard]] virtual bool UsesComponentCache() const { return false; }
  [[nodiscard]] virtual std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const;
  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot&) const;
  virtual void ReconcileComponentState(TextRunnerState&, std::size_t) const;
  /// Whether restored component state can select its next token. A boundary
  /// captured between prefill passes cannot, so it serves only longer prompts.
  [[nodiscard]] virtual bool HasDecodeFrontier(const TextRunnerState&) const {
    return true;
  }
  /// Whether a request with this context may reuse a cached state of its
  /// whole prompt. False makes its last prompt token run a pass (a
  /// detecting dynamic abliteration request scores it).
  [[nodiscard]] virtual bool ReusesWholePrompt(
      const TextPromptContext* context) const {
    (void)context;
    return true;
  }

  /// Paged model rows: states take fixed-size blocks of rows from one pool
  /// shared by all states as they write, instead of a whole context each.
  /// All zero for a runner whose states hold their whole context.
  struct RowBlockPool {
    std::size_t total_blocks{0};
    /// Neither held by a state nor reserved for an admitted request.
    std::size_t free_blocks{0};
    std::size_t block_rows{0};
    // Extra rows mapped after each positive frontier (e.g. pooled-key guard).
    std::size_t row_guard_rows{0};
    // Checkpoints that retain device blocks count against the pool;
    // host-only snapshots do not.
    bool checkpoint_blocks_retained{true};
    // Complete shared prefixes stay immutable across later captures; growth
    // needs only new blocks, with no deferred frontier COW reservation debt.
    bool progressive_row_admission{false};
    [[nodiscard]] std::size_t MappedBlocks(std::size_t rows) const {
      return rows && block_rows
                 ? (rows + row_guard_rows + block_rows - 1) / block_rows
                 : 0;
    }
    [[nodiscard]] std::size_t AdmissionBlocks(std::size_t rows,
                                              std::size_t context,
                                              std::size_t margin) const {
      return block_rows
                 ? std::min((rows + block_rows - 1) / block_rows + margin,
                            MappedBlocks(context))
                 : 0;
    }
  };
  [[nodiscard]] virtual RowBlockPool RowBlocks() const { return {}; }
  /// Holds back the blocks `state` needs to write rows [0, rows) beyond those
  /// it holds, plus kRowBlockMargin. Throws std::length_error, holding
  /// nothing, when the pool lacks them.
  virtual void ReserveRowBlocks(TextRunnerState&, std::size_t) const {}
  /// Returns what ReserveRowBlocks held back and the state did not use.
  virtual void ReleaseRowBlocks(TextRunnerState&) const noexcept {}
  /// Speculative verification writes draft rows past the last kept token,
  /// and a write into a block a checkpoint still holds copies it first.
  static constexpr std::size_t kRowBlockMargin = 2;

  /// Text the selections' pieces have held back so far (a runner that lets
  /// later tokens decide what earlier ones mean, such as Inkling's block
  /// headers), as of the advanced tokens plus `unadvanced`, a selected token
  /// not advanced yet. Generation that ends on a stop token or the token
  /// limit publishes it as the reply's last text (upstream #1451).
  [[nodiscard]] virtual std::string HeldText(
      const TextRunnerState&, std::optional<TextRunnerToken> unadvanced) const {
    (void)unadvanced;
    return {};
  }

  /// Optional first-token preview without advancing model state. The caller
  /// supplies a copy of the sampler; normal decoding must reproduce the token.
  /// This lets serving publish a token before capturing its prompt snapshot.
  [[nodiscard]] virtual std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState&, sampling::SamplerState&) const {
    return std::nullopt;
  }
  /// Reconciles model-private metadata after an exact mutable or restored
  /// prefix is leased. The default runner state needs no additional work.
  virtual void PreparePrefixReuse(
      TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
    (void)state;
    (void)prefix;
  }
  /// Cumulative n-gram rows gathered through this state; models without an
  /// n-gram table report none.
  [[nodiscard]] virtual TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const {
    (void)state;
    return {};
  }
  /// After the prompt's final prefill step: the context the request is to be
  /// admitted again under, from its first prompt token (R2 A2: a dynamic
  /// abliteration profile detected on the last prompt row runs the request
  /// as an explicit ON request). Null keeps the request as it is.
  [[nodiscard]] virtual std::shared_ptr<const TextPromptContext>
  PrefillReadmission(
      TextRunnerState& state,
      const std::shared_ptr<const TextPromptContext>& context) const {
    (void)state;
    (void)context;
    return nullptr;
  }
  /// The request's dynamic abliteration report; empty when it ran no
  /// detection.
  [[nodiscard]] virtual std::optional<AbliterationReport> DynamicAbliteration(
      TextRunnerState& state) const {
    (void)state;
    return std::nullopt;
  }
  /// Whether the state may stay live for the next request under this
  /// request's input identity. A dynamic profile that turned ON mid-request
  /// leaves a state whose tail no OFF request may continue; its prompt
  /// checkpoint (computed OFF) is still retained.
  [[nodiscard]] virtual bool LiveStateReusable(
      const TextRunnerState& state) const {
    (void)state;
    return true;
  }
  /// Tells a request state that its next execution will use a multi-request
  /// batch. Runners with request-local speculative state may discard work that
  /// the batched path cannot consume.
  virtual void PrepareBatchExecution(TextRunnerState& state) const {
    (void)state;
  }
  /// Processes at most max_input_tokens, yielding after one model-owned
  /// chunk even when the scheduler grants the whole remaining prompt.
  [[nodiscard]] virtual TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const = 0;
  /// Returns a claim only when this chunk can capture the boundary and keep
  /// prefilling beyond it. Admission happens before allocating checkpoint
  /// state.
  [[nodiscard]] virtual std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t) const {
    return std::nullopt;
  }
  /// Component runners invoke the consumer synchronously while the coherent
  /// boundary is readable. It must drain captures before execution resumes.
  /// Native snapshot runners leave the consumer empty.
  [[nodiscard]] virtual TextPrefillStep PrefillThrough(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t, std::unique_ptr<TextRunnerSnapshot>*,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& = {}) const {
    throw std::logic_error("runner does not support in-pass checkpoints");
  }
  [[nodiscard]] virtual TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const = 0;
  virtual void Advance(TextRunnerState& state, TextRunnerToken token) const = 0;
  [[nodiscard]] virtual TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const;
  /// One step per decode, in order. One lane's failure never fails its
  /// peers: a lane that fails reports it in its step's `failure` (or its
  /// advance's `failure`) while the other lanes keep their results. Throw
  /// only when no lane's outcome can be told apart.
  [[nodiscard]] virtual std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const;
  virtual void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const;
  [[nodiscard]] virtual std::size_t CheckpointPosition(
      const TextRunnerState& state) const = 0;
  /// Retain a safe executed frontier when cancellation interrupts publication
  /// of a completed speculative block. Called with cancellation checks cleared.
  virtual void PrepareCancellation(TextRunnerState&) const {}
  /// Called on the scheduler thread when it goes idle (no request runs, is
  /// queued or waits) and again at each idle timer while it stays idle
  /// (upstream #1274). Release memory held only while work runs, such as
  /// scratch a prefill kept for the next one. It must be cheap when nothing
  /// is held.
  virtual void Idle() const {}
  enum class DeviceProbeStatus { kUsable, kPending, kLost };
  /// Submit or poll one private device probe without waiting. Called only by
  /// the scheduler between work units. Pending work is reused, never queued
  /// again.
  [[nodiscard]] virtual DeviceProbeStatus PollDevice() const {
    return DeviceProbeStatus::kUsable;
  }
  /// Bounded check, run only after a failed work unit, that the execution
  /// device still accepts work. False means the context is permanently lost;
  /// a probe that is still pending at its bound reports true.
  [[nodiscard]] virtual bool DeviceUsable() const { return true; }

  /// Captures an immutable exact continuation at CheckpointPosition(state).
  ///
  /// The default implementations fail explicitly for runners that do not
  /// advertise the corresponding capabilities.
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const;
  /// May run on a capture worker while this state is frozen. Must not mutate
  /// shared execution scratch; other sessions may execute concurrently.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const;
  /// Complete state before returning so export cannot introduce device copies
  /// while the session resumes prefill. Defaults to the ordinary snapshot.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot>
  SnapshotForPersistence(const TextRunnerState& state) const;

  virtual void RestoreOrFork(TextRunnerState& state,
                             const TextRunnerSnapshot& snapshot) const;

  /// Returns the exact serialized bytes required by a persistent snapshot.
  ///
  /// Persistent serialization is separate from the in-memory snapshot layout:
  /// a provider may retain GPU-private state in RAM while exposing a compact,
  /// versioned disk representation.
  [[nodiscard]] virtual std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const;

  /// Serializes one immutable snapshot into exactly-sized common-store staging.
  ///
  /// Returns the number of initialized bytes. It must equal
  /// PersistentSnapshotPayloadBytes(snapshot).
  [[nodiscard]] virtual std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const;

  using SnapshotSink = std::function<void(std::span<const std::uint8_t>)>;
  /// Reads only immutable snapshot storage. May run on the persistence worker.
  /// Host-backed providers stream directly without another payload allocation.
  virtual void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                        const SnapshotSink& sink) const;

  /// Restores a version-compatible serialized payload into an existing state.
  virtual void RestorePersistentSnapshot(
      TextRunnerState& state, std::span<const std::uint8_t> payload) const;

  /// Named physical counters/budgets for diagnostics, never a fabricated total.
  [[nodiscard]] virtual std::string MemoryReport(const TextRunnerState&) const {
    return {};
  }
  /// The request-specific storage ReserveRequestMemory would claim; empty
  /// when none. Fixed for a context, so callers may keep it while waiting.
  [[nodiscard]] virtual RequestMemoryClaim RequestMemoryClaimFor(
      const TextPromptContext*) const {
    return {};
  }
  /// Whether `claim` fits now (MemoryFit::kFits for an empty claim).
  /// `releasable_elsewhere`: memory outside this runner's claims that will be
  /// released soon (pending cache writes' pinned host memory).
  [[nodiscard]] virtual MemoryCheck CheckRequestMemory(
      RequestMemoryClaim claim, bool /*releasable_elsewhere*/) const {
    MemoryCheck check;
    check.claim = claim;
    return check;
  }
  /// Request-specific lazy storage, reserved before any cache restore/input
  /// allocation. Null means no additional storage. Current physical free
  /// memory must include retained idle slots, independently of this token.
  /// Throws RequestMemoryRefused when the claim no longer fits.
  [[nodiscard]] virtual std::shared_ptr<void> ReserveRequestMemory(
      const TextPromptContext*) const {
    return {};
  }

private:
  mutable std::mutex constraint_mutex_;
  mutable std::shared_ptr<const sampling::ConstraintVocabulary>
      constraint_vocabulary_;
  mutable std::vector<std::shared_ptr<const sampling::TokenConstraint>>
      constraints_;
  mutable std::shared_ptr<const std::vector<bool>> partial_utf8_;
};

/// Bounded pool of opaque runner states with exact-prefix continuation reuse.
class TextRunnerPool {
public:
  using CancellationCheck = std::function<bool()>;

  class Request {
  public:
    struct CommitMetrics {
      std::optional<ComponentCacheMetrics> component_cache;
      std::size_t snapshot_bytes{0};
      double snapshot_ms{0.0};
      std::size_t disk_queued_bytes{0};
      double disk_enqueue_ms{0.0};
      /// Shared-prefix snapshots queued for persistence during prefill.
      std::size_t shared_prefix_snapshots{0};
      std::size_t shared_prefix_bytes{0};
      std::size_t shared_prefix_failures{0};
      double shared_prefix_ms{0.0};
    };

    Request();
    ~Request();

    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) noexcept;
    Request& operator=(Request&&) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] bool cache_hit() const noexcept;
    [[nodiscard]] ContinuationLookup cache_lookup() const noexcept;
    [[nodiscard]] std::size_t cached_prompt_tokens() const noexcept;
    [[nodiscard]] std::size_t cache_restore_bytes() const noexcept;
    [[nodiscard]] double cache_restore_ms() const noexcept;
    [[nodiscard]] bool cache_disk_hit() const noexcept;
    /// N-gram rows gathered since this request leased its state.
    [[nodiscard]] TextRunnerNgramRows ngram_rows() const;
    /// TextModelRunner::DynamicAbliteration of the leased state.
    [[nodiscard]] std::optional<AbliterationReport> abliteration_report() const;
    /// TextModelRunner::PrefillReadmission once prefill is complete and
    /// nothing was generated; null otherwise.
    [[nodiscard]] std::shared_ptr<const TextPromptContext> readmission() const;
    [[nodiscard]] std::optional<ComponentCacheMetrics> component_cache_metrics()
        const;
    [[nodiscard]] std::size_t prompt_tokens() const noexcept;
    [[nodiscard]] bool prefill_complete() const noexcept;
    [[nodiscard]] std::span<const TextRunnerToken> prompt() const noexcept;
    /// The prompt context the request was acquired with; null for none.
    [[nodiscard]] std::shared_ptr<const TextPromptContext> context()
        const noexcept;
    /// Prompt tokens already in model state, restored or prefilled.
    [[nodiscard]] std::size_t prefill_position() const noexcept;
    [[nodiscard]] std::span<const std::uint8_t> input_identity(
        std::size_t token_count) const;

    /// Lets another request reuse this prompt's first common_tokens.
    ///
    /// Returns the position, at most common_tokens, where this request will
    /// keep a checkpoint (in RAM, or a component cache's disk queue) before
    /// prefilling past it, reusing a planned
    /// checkpoint within kSharedCheckpointSlack tokens. Zero when the runner
    /// cannot snapshot, its cache cannot keep the checkpoint for others (a
    /// component cache without a disk), or this request is no longer before
    /// that position.
    /// Other requests depend on it, waiting now or arriving later, so it is
    /// retained with continuation priority rather than as an optional copy.
    [[nodiscard]] std::size_t ShareCheckpoint(std::size_t common_tokens);
    /// A planned checkpoint this close to the shared position is cheaper to
    /// use than capturing another one: followers prefill the gap themselves.
    static constexpr std::size_t kSharedCheckpointSlack = 64;
    /// A shared prefix must add at least this many tokens to what a request
    /// can already restore before it waits for a peer's shared checkpoint
    /// (or, on the continuation-cache path, captures an extra checkpoint for
    /// later requests). Shorter gaps cost less to prefill again.
    static constexpr std::size_t kSharedPrefixMinTokens = 512;
    /// On the component path, a prompt that diverges from a retained one
    /// after at least this many common tokens publishes a checkpoint there
    /// for later prompts. Lower than kSharedPrefixMinTokens: nobody waits for
    /// it, and a short system prompt shared by many short requests is worth
    /// one copy.
    static constexpr std::size_t kSharedBranchMinTokens = 192;

    /// Holds the row blocks this request can write: its prompt and up to
    /// `max_new_tokens` more, capped at the context. Throws
    /// std::length_error when the row pool lacks them.
    void ReserveRows(std::size_t max_new_tokens);
    /// Remaining output covered by the current row reservation.
    [[nodiscard]] std::size_t ReservedDecodeTokens() const noexcept;

    void LogMemory(std::string_view reason, bool force = false) const noexcept;
    void PrepareBatchExecution();
    /// `lone`: nothing else is in flight beside this step
    /// (TextRunnerState::SetLonePrefill).
    [[nodiscard]] TextPrefillStep Prefill(std::size_t max_input_tokens,
                                          bool lone = true);
    [[nodiscard]] TextDecodeSelection SelectNext();
    void Advance();
    /// The text the runner's pieces hold back (TextModelRunner::HeldText),
    /// counting a selected token not advanced yet.
    [[nodiscard]] std::string HeldText() const;
    /// `resident_requests` counts what the scheduler holds, this request
    /// included (TextRunnerState::SetResidentRequests).
    [[nodiscard]] TextDecodeStep DecodeStep(std::size_t max_tokens,
                                            std::size_t resident_requests = 1);
    /// Makes the next tokens the reasoning budget's forced end
    /// (SamplerState::ForceReasoningEnd), as after an exhausted budget.
    /// False when the request does not track an open reasoning phase.
    bool ForceReasoningEnd();
    /// Whether the request's sampler still tracks an open reasoning phase,
    /// its forced end included.
    [[nodiscard]] bool ReasoningOpen() const noexcept;

    /// Scores `tokens` after the complete prompt (TextModelRunner::
    /// ScoreTokens). The prompt may still be partly unfed: the runner feeds
    /// its rest with the scored tokens. A completely prefilled prompt has its
    /// checkpoint captured first. The live state is then not reusable: Cancel
    /// keeps only prompt checkpoints.
    [[nodiscard]] std::vector<sampling::TokenLogprobs> Score(
        std::span<const TextRunnerToken> tokens);

  private:
    /// Score's checks and prompt captures; marks the state unpublishable.
    TextRunnerState& PrepareScore(std::span<const TextRunnerToken> tokens);
    /// Checks a runner's scores against `tokens`.
    static void CheckScores(std::span<const TextRunnerToken> tokens,
                            std::span<const sampling::TokenLogprobs> scored);

  public:
    /// Publishes a reusable continuation boundary.
    ///
    /// Snapshot-capable runners keep the immutable prompt frontier and the
    /// final live state. Mutable-state runners publish their reported
    /// checkpoint.
    CommitMetrics Commit();
    /// Release a cancelled request, retaining only completed model work and
    /// an already captured prompt snapshot. Does not advance or sample tokens.
    CommitMetrics Cancel() noexcept;
    [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken();
    void CapturePromptSnapshot();
    /// Starts capture and polls completion without blocking other sessions.
    [[nodiscard]] bool PreparePromptSnapshot();
    [[nodiscard]] bool SnapshotPending() const;
    /// Waits until `deadline` for a pending capture; true if still pending.
    [[nodiscard]] bool SnapshotPendingUntil(
        std::chrono::steady_clock::time_point deadline) const;
    void Invalidate() noexcept;

  private:
    friend class TextRunnerPool;
    struct Impl;

    explicit Request(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  TextRunnerPool(
      std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
      std::optional<TextRunnerDiskCacheOptions> disk_cache = std::nullopt);
  ~TextRunnerPool();

  TextRunnerPool(const TextRunnerPool&) = delete;
  TextRunnerPool& operator=(const TextRunnerPool&) = delete;
  TextRunnerPool(TextRunnerPool&&) = delete;
  TextRunnerPool& operator=(TextRunnerPool&&) = delete;

  [[nodiscard]] const TextModelRunner& runner() const noexcept;
  [[nodiscard]] std::size_t capacity() const noexcept;
  /// With paged rows, false while the row pool cannot hold `prompt` and
  /// `max_new_tokens` and a resident request may still free blocks, after
  /// returning the rows of idle sessions `prompt` does not continue. Rows the
  /// idle session Acquire would continue already holds are not needed again.
  /// Always true without paged rows; when nothing more can free, true so that
  /// Request::ReserveRows refuses the request by name. `context`,
  /// `reuse_prompt` and `cache_prefix_tokens` are Acquire's.
  /// False while the session `prompt` needs (its live frontier's, or the one
  /// cold assignment takes) is held by a queued disk write; that request
  /// waits, others may be admitted meanwhile. May hand an uncovered idle
  /// frontier to the disk writer first (ComponentTextCache::
  /// PrepareAdmission). Arguments as AdmissionReady's; true without a
  /// component cache.
  [[nodiscard]] bool SlotReady(std::span<const TextRunnerToken> prompt,
                               const TextPromptContext* context = nullptr,
                               bool reuse_prompt = true,
                               std::size_t cache_prefix_tokens = 0);
  [[nodiscard]] bool AdmissionReady(std::span<const TextRunnerToken> prompt,
                                    std::size_t max_new_tokens,
                                    const TextPromptContext* context = nullptr,
                                    bool reuse_prompt = true,
                                    std::size_t cache_prefix_tokens = 0);
  /// Grow a live reservation, reclaiming idle rows when necessary. A false
  /// result keeps the existing reservation and execution state unchanged.
  [[nodiscard]] bool TryGrowRows(Request& request, std::size_t max_new_tokens);
  /// Blocks an admission of `rows` holds; zero without paged rows.
  [[nodiscard]] std::size_t AdmissionRowBlocks(std::size_t rows) const;
  /// Writes idle sessions' live frontiers to the disk cache (component cache
  /// with a disk cache only). Other sessions may be running; call from the
  /// scheduler thread.
  std::size_t WriteBackIdle(std::chrono::milliseconds idle_for) noexcept;
  // Release idle points only after exact disk publication and after writers
  // drop their sources; queue uncovered points first. Call on the scheduler
  // thread after observing no running or queued requests; admission must wait.
  std::size_t ReleaseIdleRewinds(std::chrono::milliseconds idle_for);
  /// The last WriteBackIdle left a frontier for its own pending write; call
  /// it again later.
  [[nodiscard]] bool WriteBackDeferred() const noexcept;
  /// Pending or active disk writes hold pinned host memory they will
  /// release (ComponentTextCache::HostWritesPending).
  [[nodiscard]] bool HostWritesPending() const;
  [[nodiscard]] TextExecutionPlan SelectDecodePlan(
      std::size_t ready_requests) const;
  /// Per-lane results: a lane the runner failed, or whose step cannot be
  /// committed, carries `failure` and commits nothing; its peers commit
  /// their tokens. Throws only for an invalid call or a whole-batch failure.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<Request*> requests, std::span<const std::size_t> max_tokens,
      const TextExecutionPlan& plan);
  std::vector<std::exception_ptr> AdvanceBatch(std::span<Request*> requests,
                                               const TextExecutionPlan& plan);
  /// Request::Score for several requests through TextModelRunner::
  /// ScoreBatch; `scored[i]` receives request i's scores, and failure i its
  /// error. Throws only for an invalid call.
  std::vector<std::exception_ptr> ScoreBatch(
      std::span<Request*> requests,
      std::span<const std::span<const TextRunnerToken>> tokens,
      std::vector<std::vector<sampling::TokenLogprobs>>* scored);
  /// TextModelRunner::ScoringPackRows.
  [[nodiscard]] std::size_t ScoringPackRows() const;
  [[nodiscard]] Request Acquire(
      std::vector<TextRunnerToken> prompt,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      std::shared_ptr<const TextPromptContext> context = {},
      bool reuse_prompt = true, std::size_t cache_prefix_tokens = 0,
      bool stop_at_eos = true, std::size_t system_prefix_tokens = 0,
      bool persist = true);
  [[nodiscard]] Request Acquire(std::vector<TextRunnerToken> prompt,
                                const CancellationCheck& is_cancelled = {});
  /// Longest cached (live, disk or in-process snapshot) prefix of prompt that
  /// Acquire could reuse, without leasing a state. An upper bound: Acquire
  /// may still prefer a shorter one.
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const TextRunnerToken> prompt,
      const TextPromptContext* context) const;
  /// When a text-only prompt repeats an idle live frontier's text, uses that
  /// frontier's tokens for it, so a different split of a previous answer does
  /// not lose the frontier (upstream #1154). Keeps the first `keep_tokens`
  /// and moves `cache_prefix_tokens` with the rewrite. `chat_template` allows
  /// whitespace the template trimmed from the edges of a reply. Only the
  /// component cache (Flash-Next) aligns.
  bool AlignToLiveFrontier(std::vector<TextRunnerToken>& prompt,
                           std::size_t& cache_prefix_tokens,
                           std::size_t keep_tokens, bool chat_template) const;
  /// A disk job is still writing a prefix of prompt much deeper than any
  /// restorable checkpoint; admission may wait for it instead of prefilling.
  /// `stable` is Acquire's cache_prefix_tokens.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const TextRunnerToken> prompt, const TextPromptContext* context,
      std::uint64_t checkpoint_id = 0, std::size_t stable = 0) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Build output constraints and attach server-authored instructions as framing,
/// preserving client message content and the model's native prompt layout.
[[nodiscard]] std::optional<ChatRequest> ConstrainChatRequest(
    const ChatRequest& request, const TextModelRunner& runner,
    sampling::SamplingConfig* sampling,
    std::optional<sampling::JsonConstraint::ToolFormat>* tool_format = nullptr);

}  // namespace gufo::server

#endif  // GUFO_SERVER_TEXT_MODEL_RUNNER_HPP_
