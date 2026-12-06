#ifndef GUFO_SERVER_TEXT_MODEL_RUNNER_HPP_
#define GUFO_SERVER_TEXT_MODEL_RUNNER_HPP_

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_publication_wait.hpp"
#include "src/core/text/text_model_runner.hpp"

namespace gufo::server {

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
      std::optional<TextRunnerDiskCacheOptions> disk_cache = std::nullopt,
      std::size_t* pending_device_bytes = nullptr);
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
  /// component cache aligns.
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
