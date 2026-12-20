#ifndef GUFO_CORE_TEXT_MODEL_RUNNER_HPP_
#define GUFO_CORE_TEXT_MODEL_RUNNER_HPP_

#include <algorithm>
#include <atomic>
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
#include <utility>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/continuation_types.hpp"
#include "src/cache/ledger.hpp"
#include "src/core/chat/request.hpp"
#include "src/core/chat/tool_dialect.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text/request_memory_budget.hpp"

namespace gufo::server {

struct AddTermIdentity;
struct ComponentCacheResources;

using TextRunnerToken = ContinuationToken;

/// Immutable model-owned input which travels with one scheduled request.
/// Cache identity supplements token IDs for inputs such as image embeddings.
struct TextPromptContext {
  virtual ~TextPromptContext() = default;
  std::vector<std::uint8_t> cache_identity;
  std::vector<ContinuationInputPrefix> cache_prefixes;
  void BindAddTermIdentity(AddTermIdentity terms);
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
  bool tokenization_independent{};
  bool requires_final_prompt_row{};
};

/// Whether a prompt with `context` may be aligned to a live frontier's
/// sampled tokens (TextGenerationScheduler::Submit): no context, or one that
/// is independent of the tokenization and carries no cache inputs.
[[nodiscard]] inline bool AllowsFrontierAlignment(
    const TextPromptContext* context) {
  return context == nullptr ||
         (context->tokenization_independent &&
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
  /// The component store rejects an explicit legacy staging budget.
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
  /// Rows a prefill pass can use without mapping temporary scratch, for
  /// intermediate passes and the final pass including its tail. Zero when
  /// the runner does not offer a separate resident width.
  std::size_t resident_prefill_chunk{}, resident_prefill_through{};

  /// Avoid mapping wide scratch to save at most one pass. Use the
  /// original uncached suffix, including any alignment loss on its
  /// first chunk, so the last step of a long prefill stays wide.
  [[nodiscard]] std::size_t LonePrefillBudget(std::size_t cached,
                                              std::size_t total) const {
    if (!resident_prefill_chunk ||
        lone_prefill_tokens <= resident_prefill_through)
      return lone_prefill_tokens;
    const auto first =
        cached + std::min(total - cached, resident_prefill_chunk);
    const auto aligned =
        first - first % std::max<std::size_t>(1, prefill_alignment);
    return total - aligned <= resident_prefill_through
               ? resident_prefill_through
               : lone_prefill_tokens;
  }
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
  std::optional<std::size_t>
      state_capacity_bytes;  ///< free before session allocation
  std::size_t
      deferred_shared_bytes{};  ///< one future workspace for all sessions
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

  template<class State>
  const State& As() const {
    if (const auto* typed = dynamic_cast<const State*>(this))
      return *typed;
    throw std::logic_error("execution state belongs to a different text model");
  }
  template<class State>
  State& As() {
    return const_cast<State&>(std::as_const(*this).As<State>());
  }

  // Number of committed rows that can be retained for this slot.
  [[nodiscard]] virtual std::size_t CheckpointPosition() const = 0;
  // Adapters that restore the underlying session already set this frontier.
  virtual void ReconcileCheckpoint(std::size_t restored) {
    if (CheckpointPosition() != restored)
      throw std::logic_error(
          "restored position does not match the cache frontier");
  }

  /// Target verification steps completed by this state, when exposed by the
  /// verifier.
  [[nodiscard]] virtual std::optional<std::size_t> VerificationSteps() const {
    return std::nullopt;
  }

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
  /// a wider pass for this case.
  void SetLonePrefill(bool lone) noexcept { lone_prefill_ = lone; }
  [[nodiscard]] bool lone_prefill() const noexcept { return lone_prefill_; }

  /// Installs a request-scoped cancellation check for model calls that can
  /// yield internally. Implementations that only yield between work units may
  /// keep the default no-op behavior.
  virtual void SetCancellationCheck(const CancellationCheck&) {}

private:
  bool stop_at_eos_{true};
  std::size_t resident_requests_{1};
  bool lone_prefill_{true};
  std::span<const TextRunnerToken> prefill_lookahead_;
};

// Sessions whose host facade tracks the committed row independently of its
// device execution storage. Restoring a cache slot resets that facade.
class PositionedTextRunnerState : public TextRunnerState {
public:
  [[nodiscard]] std::size_t CheckpointPosition() const noexcept final {
    return position_;
  }
  void set_position(std::size_t position) noexcept { position_ = position; }
  void ReconcileCheckpoint(std::size_t restored) override {
    set_position(restored);
  }

protected:
  std::size_t position_{};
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
  void Fail(std::exception_ptr error) const {
    if (!failure)
      std::rethrow_exception(error);
    *failure = std::move(error);
  }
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
  [[nodiscard]] const std::vector<TextExecutionPlan>& SupportedPlans() const {
    return plans_;
  }

  [[nodiscard]] bool SupportsContinueFinalMessage() const {
    return continue_final_message_;
  }

  /// Prepared before serving and shared by all constrained requests.
  /// A null vocabulary means the runner does not support structured output.
  [[nodiscard]] virtual std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const {
    return nullptr;
  }
  [[nodiscard]] tokenization::ToolFormat ToolFormat() const {
    return tool_format_;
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
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const {
    return reasoning_tags_;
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
  /// </think>. Explicit markers also enable this phase for kAuto when
  /// `open` is set, so generated output may open a thought.
  [[nodiscard]] const std::optional<ReasoningGrammarMarkup>&
  ReasoningGrammarMarkers() const {
    return reasoning_markup_;
  }
  /// Zero when the vocabulary cannot be enumerated.
  [[nodiscard]] std::uint32_t VocabularySize() const { return vocab_size_; }
  /// A budget for a reply starting in `initial`: a prompt that opens
  /// reasoning (kReasoning) counts its reasoning so far, a reply that may
  /// open it itself (kAuto) counts from its opening first token. Null for
  /// kContent or when the tags (TokenizeMarkup) are not single tokens in this
  /// vocabulary.
  /// `may_force` keeps the UTF-8 table an unlimited budget otherwise skips,
  /// for a request whose loop guard may force the end (ForceReasoningEnd).
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningBudget>
  BuildReasoningBudget(std::size_t tokens,
                       std::span<const TextRunnerToken> prompt,
                       OutputPhase initial, bool may_force = false) const;

  [[nodiscard]] virtual std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const = 0;
  /// `text` in this server's markup (ReasoningBudgetTags, the text Decode
  /// gives generated tokens): a marker spelled as Decode spells a control
  /// token is that token. Tokenize, where it already reads the markers.
  [[nodiscard]] virtual std::vector<TextRunnerToken> TokenizeMarkup(
      std::string_view text) const {
    return Tokenize(text);
  }
  [[nodiscard]] virtual std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const ChatRequest& request) const = 0;
  /// `is_cancelled` lets slow preparation (media decoding) stop early for a
  /// request whose client is gone; text-only preparation ignores it.
  [[nodiscard]] virtual std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request,
      const std::function<bool()>& /*is_cancelled*/ = {}) const {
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
  [[nodiscard]] bool SupportsScoring() const { return scoring_; }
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
  [[nodiscard]] std::size_t ScoringPackRows() const { return scoring_rows_; }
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
  [[nodiscard]] bool ReplaysTurnBlocks() const { return replay_turn_blocks_; }
  /// Reports the controls prepared at load, without rendering a prompt.
  [[nodiscard]] ChatCapabilities DescribeChat(
      const ReasoningOptions& defaults) const;
  /// Generated reasoning tokens for usage accounting. A runner that opens
  /// its own thoughts must also handle a prompt resuming a thought.
  /// If empty, the host counts up to the template's </think>
  /// when the prompt opened reasoning, else reports none.
  [[nodiscard]] virtual std::optional<std::size_t> CountReasoningTokens(
      std::span<const TextRunnerToken> tokens, OutputPhase) const {
    return token_dialect_.reasoning ? token_dialect_.reasoning(tokens)
                                    : std::nullopt;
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
  [[nodiscard]] virtual OutputPhase InitialOutputState(
      const ChatRequest&) const {
    return OutputPhase::kAuto;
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

  [[nodiscard]] virtual std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&) const;
  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot&) const;
  /// A single local request, with private execution storage. Component runners
  /// use the same adapter, leased slot and state binding as the scheduler.
  virtual std::shared_ptr<TextRunnerState> OpenLocalState() const;
  /// Whether restored component state can select its next token. A boundary
  /// captured between prefill passes cannot, so it serves only longer prompts.
  [[nodiscard]] virtual bool HasDecodeFrontier(const TextRunnerState&) const {
    return true;
  }
  /// Whether a request with this context may reuse a cached state of its
  /// whole prompt. False makes its last prompt token run a pass (a
  /// detecting dynamic abliteration request scores it).
  [[nodiscard]] bool ReusesWholePrompt(const TextPromptContext* context) const {
    return !requires_final_prompt_row_ &&
           !(context && context->requires_final_prompt_row);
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
  /// later tokens complete a multi-token block header), as of the advanced
  /// tokens plus `unadvanced`, a selected token
  /// not advanced yet. Generation that ends on a stop token or the token
  /// limit publishes it as the reply's last text (upstream #1451).
  [[nodiscard]] virtual std::string HeldText(
      const TextRunnerState& state,
      std::optional<TextRunnerToken> unadvanced) const {
    return token_dialect_.held ? token_dialect_.held(state, unadvanced)
                               : std::string{};
  }

  /// Optional first-token preview without advancing model state. The caller
  /// supplies a copy of the sampler; normal decoding must reproduce the token.
  /// This lets serving publish a token before capturing its prompt snapshot.
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const {
    if (preview_first_token_)
      return SelectNext(state, sampler);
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
  // The model calls capture synchronously while the boundary is readable.
  // The checkpoint and its callback live only for this pass.
  struct PrefillCheckpoint {
    std::size_t position;
    std::function<void()> capture;
  };
  /// Processes at most max_input_tokens, yielding after one model-owned
  /// chunk even when the scheduler grants the whole remaining prompt.
  [[nodiscard]] virtual TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      const PrefillCheckpoint* checkpoint = nullptr) const = 0;
  /// Returns a claim only when this chunk can capture the boundary and keep
  /// prefilling beyond it. Admission happens before allocating checkpoint
  /// state.
  [[nodiscard]] virtual std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t) const {
    return std::nullopt;
  }
  [[nodiscard]] virtual TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const = 0;
  virtual void Advance(TextRunnerState& state, TextRunnerToken token) const = 0;
  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const;
  /// One step per decode, in order. One lane's failure never fails its
  /// peers: a lane that fails reports it in its step's `failure` (or its
  /// advance's `failure`) while the other lanes keep their results. Throw
  /// only when no lane's outcome can be told apart.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const;
  virtual void AdvanceBatch(std::span<const TextRunnerAdvance> advances) const;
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

protected:
  struct TokenDialect {
    std::function<std::string(const TextRunnerState&, TextRunnerToken)> piece;
    std::function<void(TextRunnerState&, TextRunnerToken)> advance;
    std::function<std::string(const TextRunnerState&,
                              std::optional<TextRunnerToken>)>
        held;
    std::function<std::optional<std::size_t>(std::span<const TextRunnerToken>)>
        reasoning;
  };
  void BindTokenDialect(TokenDialect dialect) {
    token_dialect_ = std::move(dialect);
  }
  [[nodiscard]] std::string TokenPiece(const TextRunnerState& state,
                                       TextRunnerToken token) const {
    return token_dialect_.piece ? token_dialect_.piece(state, token)
                                : Decode({&token, 1});
  }
  void AdvanceTokenDialect(TextRunnerState& state,
                           TextRunnerToken token) const {
    if (token_dialect_.advance)
      token_dialect_.advance(state, token);
  }
  void BindHostSelection(std::size_t serial_rows, std::size_t workers) {
    serial_host_rows_ = serial_rows;
    host_workers_ = workers;
  }
  void SelectHostRows(std::size_t rows, std::size_t sampled,
                      const std::function<void(std::size_t)>& select) const;

  // Interior pass ends respect the model's selection-block alignment,
  // including a suffix that starts at an unaligned cached position.
  static std::size_t PrefillRows(std::size_t offset, std::size_t remaining,
                                 std::size_t budget, std::size_t capacity,
                                 std::size_t alignment = 1) {
    auto rows = std::min({remaining, budget, capacity});
    const auto over = (offset + rows) % alignment;
    if (rows < remaining && rows > over)
      rows -= over;
    return rows;
  }
  template<class Piece>
  static TextDecodeSelection Selection(
      TextRunnerToken token, bool stop,
      std::optional<sampling::TokenLogprobs> logprobs, Piece piece) {
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : piece(token),
            .logprobs = std::move(logprobs)};
  }
  template<class IsStop, class Piece>
  static TextDecodeSelection SampleLogits(const TextRunnerState& state,
                                          sampling::SamplerState& sampler,
                                          std::span<const float> scores,
                                          std::span<const float> raw,
                                          std::size_t candidates,
                                          IsStop is_stop, Piece piece) {
    const auto token = sampler.Sample(scores);
    return Selection(token, state.stop_at_eos() && is_stop(token),
                     sampling::CollectLogprobs(
                         raw, token, sampler.config().logprobs, candidates),
                     piece);
  }
  // Prepare and commit failures belong to one lane. A failed shared device
  // pass may have overwritten every participating state.
  template<class Prepare, class Execute, class Commit>
  void RunAdvanceBatch(std::span<const TextRunnerAdvance> advances,
                       Prepare prepare, Execute execute, Commit commit) const {
    std::vector<std::size_t> lanes;
    lanes.reserve(advances.size());
    for (std::size_t i = 0; i < advances.size(); ++i) {
      try {
        prepare(i, advances[i]);
        lanes.push_back(i);
      } catch (...) {
        advances[i].Fail(std::current_exception());
      }
    }
    if (lanes.empty())
      return;
    if (lanes.size() == 1) {
      TextModelRunner::AdvanceBatch(advances.subspan(lanes.front(), 1));
      return;
    }
    try {
      execute();
    } catch (...) {
      for (auto i : lanes)
        advances[i].Fail(std::current_exception());
      return;
    }
    for (std::size_t row = 0; row < lanes.size(); ++row) {
      const auto i = lanes[row];
      try {
        commit(row, advances[i]);
      } catch (...) {
        advances[i].Fail(std::current_exception());
      }
    }
  }
  // Zero means autoregressive. A verifier handles one through this many lanes.
  std::size_t verification_width_{};
  bool single_token_ar_{};
  // Each verifier binds its own target/draft plans and publishes the draw state
  // its algorithm committed. The runtime owns tentative samplers and outputs.
  virtual void Verify(std::span<const TextRunnerDecode> decodes,
                      std::span<sampling::SamplerState> working,
                      std::span<TextDecodeStep> steps) const;
  TextDecodeStep DecodeAutoregressive(TextRunnerState&, std::size_t,
                                      sampling::SamplerState&) const;
  // Set once during model construction. Tests may declare sparse widths.
  void SetBatchWidth(std::size_t width);
  std::vector<TextExecutionPlan> plans_{{}};
  tokenization::ToolFormat tool_format_{tokenization::ToolFormat::kJson};
  ReasoningTags reasoning_tags_{"<think>", "</think>", {"</think>"}};
  std::optional<ReasoningGrammarMarkup> reasoning_markup_;
  std::uint32_t vocab_size_{};
  std::size_t scoring_rows_{};
  bool requires_final_prompt_row_{};
  bool continue_final_message_{}, scoring_{}, replay_turn_blocks_{},
      preview_first_token_{};
  bool reasoning_can_be_disabled_{true};

private:
  /// Native level selected by the prompt formatter for enabled reasoning.
  /// Empty when the runner has no effort control.
  [[nodiscard]] virtual std::string_view NativeReasoningEffort(
      const ReasoningOptions&) const {
    return {};
  }
  TokenDialect token_dialect_;
  std::size_t serial_host_rows_{}, host_workers_{};
  mutable std::atomic_flag host_selection_active_{};
  mutable std::mutex constraint_mutex_;
  mutable std::shared_ptr<const sampling::ConstraintVocabulary>
      constraint_vocabulary_;
  mutable std::vector<std::shared_ptr<const sampling::TokenConstraint>>
      constraints_;
  mutable std::shared_ptr<const std::vector<bool>> partial_utf8_;
};

}  // namespace gufo::server

#endif  // GUFO_CORE_TEXT_MODEL_RUNNER_HPP_
