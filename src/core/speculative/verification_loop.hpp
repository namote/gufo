#ifndef GUFO_CORE_SPECULATIVE_VERIFICATION_LOOP_HPP_
#define GUFO_CORE_SPECULATIVE_VERIFICATION_LOOP_HPP_

#include <algorithm>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/speculative/draft_policy.hpp"
#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/sampling.hpp"

namespace gufo::core::speculative {

struct SpeculativeOptions {
  std::uint32_t max_draft_tokens{4};
  std::uint32_t min_draft_tokens{1};
  std::uint32_t initial_draft_tokens{3};
  std::size_t rolling_window{16};
  float target_acceptance_rate{0.70F};
  bool enable_adaptive_draft_length{true};
  bool use_batched_verification{false};
  bool retain_frontier_logits{false};
};

struct SpeculativeStats {
  std::size_t total_draft_tokens{0};
  std::size_t total_accepted_tokens{0};
  std::size_t total_verification_steps{0};
  std::size_t total_emitted_tokens{0};
  [[nodiscard]] float AcceptanceRate() const noexcept {
    if (total_draft_tokens == 0)
      return 0.0F;
    return static_cast<float>(total_accepted_tokens) /
           static_cast<float>(total_draft_tokens);
  }
};

struct VerificationChunkResult {
  std::vector<sampling::TokenId> predictions;
  std::vector<float> hidden_states;
  std::vector<float> logits;
  std::size_t hidden_width{0};
  std::size_t vocab_size{0};
};

class ISpeculativeTargetExecutor;

struct TargetVerificationItem {
  ISpeculativeTargetExecutor* executor;
  std::span<const sampling::TokenId> tokens;
  std::uint32_t position;
  bool capture_hidden;
  bool capture_logits;
};

struct TargetVerificationBatch {
  std::vector<VerificationChunkResult> chunks;
  std::size_t physical_width{1};
};

class ISpeculativeTargetExecutor {
public:
  virtual ~ISpeculativeTargetExecutor() = default;

  virtual void Reset() noexcept = 0;
  [[nodiscard]] virtual sampling::TokenId ForwardPromptBatch(
      std::span<const sampling::TokenId> prompt_tokens) = 0;
  [[nodiscard]] virtual sampling::TokenId ForwardPromptSuffix(
      std::span<const sampling::TokenId> tokens, std::uint32_t position,
      bool compute_logits = true) {
    (void)compute_logits;
    if (position == 0)
      return ForwardPromptBatch(tokens);
    throw std::logic_error("target does not support batched prompt extension");
  }
  [[nodiscard]] virtual sampling::TokenId ForwardToken(
      sampling::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true) = 0;
  virtual void SaveState(std::uint32_t valid_context) = 0;
  virtual void RestoreState() = 0;
  /// Closes the replay log once all chunks of a proposal have been processed.
  virtual void FinishVerification() {}
  virtual void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {}) {
    (void)enabled;
    (void)target_layer_ids;
  }
  [[nodiscard]] virtual std::span<const float> GetPromptHiddenStates()
      const noexcept {
    return {};
  }
  [[nodiscard]] virtual std::span<const float> CopyLastHidden() { return {}; }
  [[nodiscard]] virtual std::span<const float> CopyLastLogits() { return {}; }
  [[nodiscard]] virtual std::span<const float> CopyVerificationLogits(
      std::size_t row) {
    (void)row;
    return {};
  }
  [[nodiscard]] virtual bool SupportsDeviceResidentSampling() const noexcept {
    return false;
  }
  /// Zero is reserved for synthetic executors without a fixed vocabulary.
  [[nodiscard]] virtual std::size_t VocabularySize() const noexcept {
    return 0;
  }
  [[nodiscard]] std::span<const float> GenerationLogits(
      std::span<const float> raw) const {
    const std::size_t width = VocabularySize();
    if (width > raw.size())
      throw std::runtime_error("target logit row is too short");
    return width ? raw.first(width) : raw;
  }
  [[nodiscard]] std::optional<sampling::TokenLogprobs> CollectLogprobs(
      std::span<const float> raw, sampling::TokenId token,
      std::optional<std::uint32_t> count) const {
    return sampling::CollectLogprobs(raw, token, count, VocabularySize());
  }
  [[nodiscard]] virtual sampling::TokenId SampleLastLogits(
      sampling::SamplerState& sampler) {
    const auto logits = CopyLastLogits();
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain sampled decode logits");
    }
    return sampler.Sample(GenerationLogits(logits));
  }
  [[nodiscard]] virtual sampling::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) {
    const auto logits = CopyVerificationLogits(row);
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain verification logits");
    }
    return sampler.Sample(GenerationLogits(logits));
  }
  [[nodiscard]] virtual SampledVerificationResult VerifySampledToken(
      std::size_t row, sampling::TokenId draft_token,
      std::span<const sampling::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler) {
    const auto logits = CopyVerificationLogits(row);
    if (logits.empty()) {
      throw std::runtime_error(
          "target executor did not retain verification logits");
    }
    const auto target_distribution =
        sampler.Distribution(GenerationLogits(logits));
    auto result = VerifySampledProposal(
        target_distribution, draft_token, draft_candidate_ids,
        draft_candidate_probabilities, draft_token_probability, sampler);
    if (result.accepted)
      sampler.Accept(draft_token);
    return result;
  }
  [[nodiscard]] virtual VerificationChunkResult ForwardVerificationChunk(
      std::span<const sampling::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden, bool capture_logits) {
    VerificationChunkResult result;
    result.predictions.reserve(candidate_tokens.size());
    std::uint32_t pos = start_pos;
    for (auto tok : candidate_tokens) {
      result.predictions.push_back(ForwardToken(tok, pos++));
      if (capture_hidden) {
        const auto hidden = CopyLastHidden();
        if (hidden.empty()) {
          throw std::runtime_error(
              "target executor did not capture a verification hidden state");
        }
        if (result.hidden_width == 0) {
          result.hidden_width = hidden.size();
        } else if (result.hidden_width != hidden.size()) {
          throw std::runtime_error(
              "verification hidden-state width changed within a chunk");
        }
        result.hidden_states.insert(result.hidden_states.end(), hidden.begin(),
                                    hidden.end());
      }
      if (capture_logits) {
        const auto logits = CopyLastLogits();
        if (logits.empty()) {
          throw std::runtime_error(
              "target executor did not capture verification logits");
        }
        if (result.vocab_size == 0) {
          result.vocab_size = logits.size();
        } else if (result.vocab_size != logits.size()) {
          throw std::runtime_error(
              "verification vocabulary changed within a chunk");
        }
        result.logits.insert(result.logits.end(), logits.begin(), logits.end());
      }
    }
    return result;
  }
  /// Groups independent sequences while preserving each executor's state.
  [[nodiscard]] virtual TargetVerificationBatch ForwardVerificationBatch(
      std::span<const TargetVerificationItem> items) {
    TargetVerificationBatch result;
    result.chunks.reserve(items.size());
    for (const auto& item : items) {
      result.chunks.push_back(item.executor->ForwardVerificationChunk(
          item.tokens, item.position, item.capture_hidden,
          item.capture_logits));
    }
    return result;
  }
  virtual void CommitVerificationChunk(
      std::span<const sampling::TokenId> committed_tokens,
      std::uint32_t start_pos) {
    std::uint32_t pos = start_pos;
    for (const auto token : committed_tokens) {
      (void)ForwardToken(token, pos++, false);
    }
  }
  [[nodiscard]] virtual sampling::TokenId GetEosTokenId() const noexcept = 0;
  [[nodiscard]] virtual bool IsStopToken(
      sampling::TokenId token) const noexcept {
    return token == GetEosTokenId();
  }
  [[nodiscard]] virtual std::string_view DecodeToken(
      sampling::TokenId token_id) const noexcept = 0;
};

class VerificationSnapshot final {
public:
  VerificationSnapshot(const VerificationSnapshot&) = delete;
  VerificationSnapshot& operator=(const VerificationSnapshot&) = delete;
  VerificationSnapshot(VerificationSnapshot&&) = delete;
  VerificationSnapshot& operator=(VerificationSnapshot&&) = delete;
  ~VerificationSnapshot() = default;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept;
  [[nodiscard]] std::size_t PersistentPayloadBytes() const;
  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const;

private:
  VerificationSnapshot() = default;

  std::unique_ptr<DraftSnapshot> draft_snapshot_;
  SpeculativeStats stats_;
  WidthPolicy::RollingState width_;

  friend class VerificationLoop;
};

/// Stable offsets into one target verification pass. A skipped session owns
/// zero rows; the anchor of an active session is its first input row.
class PreparedBatchRows {
public:
  [[nodiscard]] std::size_t First(std::size_t lane) const {
    return offsets_[lane];
  }
  [[nodiscard]] std::size_t Count(std::size_t lane) const {
    return offsets_[lane + 1] - offsets_[lane];
  }
  [[nodiscard]] std::size_t Total() const { return offsets_.back(); }

  // A retired lane has no target input, including its anchor.
  template<class Token>
  void BindInputs(std::size_t lane, Token anchor, std::span<const Token> draft,
                  std::span<Token> packed) const {
    if (packed.size() != Total() || lane >= offsets_.size() - 1)
      throw std::invalid_argument("invalid packed verification inputs");
    const auto count = Count(lane);
    if (count != 0) {
      if (draft.size() != count - 1)
        throw std::invalid_argument(
            "draft span differs from verification rows");
      auto rows = packed.subspan(First(lane), count);
      rows.front() = anchor;
      std::ranges::copy(draft, rows.begin() + 1);
    }
  }

private:
  PreparedBatchRows() = default;
  std::vector<std::size_t> offsets_;
  friend class VerificationLoop;
};

/// High-throughput speculative decoding verifier with transactional state
/// management
class VerificationLoop {
public:
  /// Native providers can propose directly into their device/session staging
  /// and return a borrowed prepared request. Failure leaves the target alone.
  template<class Provider, class Request, class Verify, class Restorable>
  static bool RunPrepared(Provider&& provider, Request&& request,
                          Verify&& verify, Restorable restorable) {
    const auto boundary = provider.Snapshot(request);
    try {
      auto prepared = provider.ProposeForRequest(request);
      if (prepared && verify(*prepared))
        return true;
    } catch (...) {
      if (restorable())
        provider.RestoreSnapshot(request, boundary);
      throw;
    }
    if (restorable())
      provider.RestoreSnapshot(request, boundary);
    return false;
  }

  /// Providers may retire or recover failed lanes while proposing. Once the
  /// group is ready, snapshot each lane's row range exactly once, in the
  /// order used both for target submission and for resolving its output.
  template<class Provider, class Requests, class Verify>
  static bool RunPreparedBatch(Provider&& provider, Requests&& requests,
                               Verify&& verify) {
    auto prepared = provider.ProposeBatch(std::forward<Requests>(requests));
    if (!prepared)
      return false;
    PreparedBatchRows rows;
    rows.offsets_.reserve(prepared->size() + 1);
    rows.offsets_.push_back(0);
    for (std::size_t i = 0; i < prepared->size(); ++i) {
      const std::size_t count = provider.VerificationRows(i, (*prepared)[i]);
      if (count > std::numeric_limits<std::size_t>::max() - rows.Total())
        throw std::length_error("target verification row count overflows");
      rows.offsets_.push_back(rows.Total() + count);
    }
    return verify(*prepared, rows);
  }

  enum class RowKind { kTarget, kResidual, kStop, kUnavailable };
  struct TargetRow {
    sampling::TokenId token{};
    RowKind kind{RowKind::kTarget};
  };
  struct VerifiedPrefix {
    std::size_t accepted{};
    // Empty when all available proposals were confirmed and the next target
    // row has not been sampled. A residual must be retained as drawn.
    std::optional<TargetRow> frontier;
    [[nodiscard]] std::size_t CommittedInputs() const { return 1 + accepted; }
  };

  /// Resolve native device rows or a streaming target in the same order.
  /// The anchor is already committed. Stop and residual selections end the
  /// prefix even when their token equals the proposal. Commit only confirmed
  /// tokens to the sampler history before selecting the next row.
  template<class Token, class Select, class Commit>
  [[nodiscard]] static VerifiedPrefix ResolvePrepared(
      std::span<const Token> proposals, Select select, Commit commit) {
    VerifiedPrefix result;
    for (const Token draft : proposals) {
      const auto row = select(result.accepted, draft);
      if (row.kind != RowKind::kTarget ||
          row.token != static_cast<sampling::TokenId>(draft)) {
        result.frontier = row;
        break;
      }
      commit(result.accepted, draft);
      ++result.accepted;
    }
    return result;
  }

  // A zero prefix is a failed/skipped lane. Accepted input counts include
  // the anchor. Publish provider state only after target retention succeeds.
  // Retaining target rows precedes rewinding a persistent draft to the anchor;
  // replay/publish sees the committed prefix only.
  template<class Rewind, class Commit, class Publish>
  static bool CommitDraft(std::size_t count, Rewind rewind, Commit commit,
                          Publish publish) {
    rewind();
    return commit(count) && publish(count);
  }

  template<class Resolve, class Retain, class Publish>
  static bool CommitPrefix(Resolve resolve, Retain retain, Publish publish) {
    const auto keep = resolve();
    return keep && retain(keep) && publish(keep);
  }

  // Visit live lanes only. A per-lane failure cannot publish a prefix.
  template<class Work, class Fail>
  static void RetainEach(std::span<std::size_t> counts, Work work, Fail fail) {
    for (std::size_t i = 0; i < counts.size(); ++i) {
      if (!counts[i])
        continue;
      try {
        if (!work(i, counts[i]))
          counts[i] = 0;
      } catch (...) {
        counts[i] = 0;
        fail(i, std::current_exception());
      }
    }
  }

  template<class Visit, class Resolve, class RetainBatch, class Publish,
           class Fail>
  static void CommitBatch(std::span<std::size_t> keeps, Visit visit,
                          Resolve resolve, RetainBatch retain, Publish publish,
                          Fail fail) {
    visit([&](std::size_t i) {
      try {
        keeps[i] = resolve(i);
      } catch (...) {
        keeps[i] = 0;
        fail(i, std::current_exception());
      }
    });
    try {
      if constexpr (std::is_invocable_v<RetainBatch, std::size_t,
                                        std::size_t>) {
        RetainEach(keeps, retain, fail);
      } else if constexpr (std::is_invocable_v<RetainBatch,
                                               std::span<const std::size_t>>) {
        retain(std::span<const std::size_t>(keeps));
      } else {
        std::vector<std::size_t> lanes, lengths;
        for (std::size_t i = 0; i < keeps.size(); ++i)
          if (keeps[i]) {
            lanes.push_back(i);
            lengths.push_back(keeps[i]);
          }
        if (!lanes.empty())
          retain(std::span<const std::size_t>(lanes),
                 std::span<const std::size_t>(lengths));
      }
    } catch (...) {
      for (std::size_t i = 0; i < keeps.size(); ++i)
        if (keeps[i])
          fail(i, std::current_exception());
      return;
    }
    RetainEach(
        keeps,
        [&](std::size_t i, std::size_t count) {
          publish(i, count);
          return true;
        },
        fail);
  }

  // Allocation may fail before a target touches a lane. Restore its private
  // proposal state before retrying that lane; a mutated lane cannot be
  // replayed.
  template<class Requests, class Outcomes, class Boundary, class Restore,
           class Retry, class Finish>
  static bool RecoverBatch(Requests requests, Outcomes& outcomes,
                           Boundary boundary, Restore restore, Retry retry,
                           Finish finish, std::string* error) {
    bool success = true;
    for (std::size_t i = 0; i < requests.size(); ++i) {
      auto& o = outcomes[i];
      if (!o.completed && o.error.empty()) {
        const auto [cancelled, pristine] = boundary(i);
        if (cancelled)
          o.error = "generation cancelled";
        else if (pristine) {
          try {
            restore(i);
            o.completed = retry(i, &o.error);
          } catch (const std::exception& e) {
            o.error = e.what();
          }
        } else
          o.error = "batch execution failed";
      }
      if (!o.completed) {
        if (o.error.empty())
          o.error = "batch request failed";
        if (success && error)
          *error = o.error;
        success = false;
      }
      finish(i, o);
    }
    return success;
  }

  void BeginRequest() noexcept;
  VerificationLoop(std::unique_ptr<ISpeculativeTargetExecutor> target_executor,
                   std::unique_ptr<TokenDraftBackend> draft_backend,
                   SpeculativeOptions options = {});
  // Component-cache slots own both executors and outlive the bound runner.
  VerificationLoop(std::unique_ptr<ISpeculativeTargetExecutor> target_executor,
                   TokenDraftBackend& draft_backend,
                   SpeculativeOptions options = {});
  VerificationLoop(ISpeculativeTargetExecutor& target_executor,
                   std::unique_ptr<TokenDraftBackend> draft_backend,
                   SpeculativeOptions options = {});

  /// Runs speculative auto-regressive generation
  std::vector<sampling::TokenId> Generate(
      std::span<const sampling::TokenId> prompt_tokens,
      const sampling::GenerationOptions& options,
      const std::function<bool(sampling::TokenId, std::string_view)>& on_token =
          nullptr);

  /// Resets target and draft state, prefills the prompt, and returns the first
  /// target token. This setup is outside benchmarked decode regions.
  [[nodiscard]] sampling::TokenId Prime(
      std::span<const sampling::TokenId> prompt_tokens,
      bool compute_logits = true);
  [[nodiscard]] sampling::TokenId ExtendPrompt(
      std::span<const sampling::TokenId> tokens, std::uint32_t position,
      bool compute_logits = true);

  /// Commits one externally supplied continuation token through the target
  /// model and updates draft-provider state with the matching target features.
  [[nodiscard]] sampling::TokenId AdvanceCommittedToken(sampling::TokenId token,
                                                        std::uint32_t position);

  /// Performs a single speculative verification step
  struct StepResult {
    std::vector<sampling::TokenId> emitted_tokens;
    std::size_t accepted_count{0};
    std::size_t draft_count{0};
    sampling::TokenId next_token{0};
    std::vector<float> next_token_logits;
    bool hit_eos{false};
    std::size_t physical_width{1};
    std::size_t lookup_tokens{0};
    std::size_t lookup_accepted_tokens{0};
    std::vector<sampling::TokenLogprobs> logprobs;
  };

  struct StepRequest {
    VerificationLoop& verifier;
    std::span<const sampling::TokenId> sequence;
    std::uint32_t position;
    sampling::TokenId current_token;
    sampling::TokenId eos_id;
    std::uint32_t max_emitted_tokens;
    sampling::SamplerState& sampler;
  };

  [[nodiscard]] static std::vector<StepResult> VerifyBatch(
      std::span<const StepRequest> requests);

  [[nodiscard]] std::span<const float> CopyLastTargetLogits() {
    return target_executor_->CopyLastLogits();
  }

  StepResult VerifyStep(std::vector<sampling::TokenId>& current_sequence,
                        std::uint32_t cur_pos, sampling::TokenId current_token,
                        sampling::TokenId eos_id);
  StepResult VerifyStep(std::vector<sampling::TokenId>& current_sequence,
                        std::uint32_t cur_pos, sampling::TokenId current_token,
                        sampling::TokenId eos_id,
                        std::uint32_t max_emitted_tokens);
  StepResult VerifyStep(std::vector<sampling::TokenId>& current_sequence,
                        std::uint32_t cur_pos, sampling::TokenId current_token,
                        sampling::TokenId eos_id,
                        std::uint32_t max_emitted_tokens, float temperature,
                        std::uint64_t* rng_state);
  StepResult VerifyStep(std::span<const sampling::TokenId> current_sequence,
                        std::uint32_t cur_pos, sampling::TokenId current_token,
                        sampling::TokenId eos_id,
                        std::uint32_t max_emitted_tokens,
                        sampling::SamplerState& sampler);

  [[nodiscard]] std::unique_ptr<VerificationSnapshot> Snapshot() const;
  void RestoreSnapshot(const VerificationSnapshot& snapshot);
  void RestorePersistentSnapshot(std::span<const std::uint8_t> payload);

  [[nodiscard]] const SpeculativeStats& GetStats() const noexcept {
    return stats_;
  }

  [[nodiscard]] std::uint32_t GetCurrentDraftLength() const noexcept {
    return width_.current;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const;
  void Reset() noexcept;

private:
  [[nodiscard]] bool IsStopToken(sampling::TokenId token,
                                 sampling::TokenId eos_id) const noexcept;
  struct PreparedStep;
  [[nodiscard]] PreparedStep PrepareStep(const StepRequest& request,
                                         bool defer_target_only = false,
                                         bool defer_proposal = false);
  void PrepareTargetOnlyStep(PreparedStep& prepared, const StepRequest& request,
                             bool defer_target_only);
  void PrepareProposalVerification(PreparedStep& prepared,
                                   const StepRequest& request,
                                   bool defer_target_only);
  [[nodiscard]] std::optional<StepResult> ProcessVerificationChunk(
      PreparedStep& prepared, VerificationChunkResult verification,
      sampling::SamplerState& sampler);
  VerificationLoop(ISpeculativeTargetExecutor* target, TokenDraftBackend* draft,
                   SpeculativeOptions options);
  std::unique_ptr<ISpeculativeTargetExecutor> owned_target_executor_;
  ISpeculativeTargetExecutor* target_executor_;
  std::unique_ptr<TokenDraftBackend> owned_draft_backend_;
  TokenDraftBackend* draft_backend_;
  SpeculativeOptions options_;
  SpeculativeStats stats_;
  WidthPolicy::RollingState width_;
};

/// This target has a logits frontier, so ordinary decode can make a
/// mismatching deterministic selection next cycle. Rewind that draw; a stop
/// keeps its draw. The prefix resolver advances history only on a match.
template<class IsStop>
VerificationLoop::TargetRow SelectDeferredTarget(
    std::span<const float> logits, sampling::TokenId draft,
    sampling::SamplerState& sampler, IsStop is_stop) {
  const auto checkpoint = sampler.rng_state();
  const auto token = sampler.Sample(logits);
  if (is_stop(static_cast<std::int32_t>(token)))
    return {token, VerificationLoop::RowKind::kStop};
  if (token != draft)
    sampler.SetRngState(checkpoint);
  return {token};
}

/// A loaded drafter's immutable weights can back several independent sessions.
struct LoadedDraft {
  using Session = std::pair<std::unique_ptr<ISpeculativeTargetExecutor>,
                            std::unique_ptr<TokenDraftBackend>>;
  std::function<Session()> make_session;
  SpeculativeOptions options;
  std::size_t packed_bytes{};
  double pack_seconds{};

  [[nodiscard]] std::unique_ptr<VerificationLoop> Bind() const {
    auto [target, provider] = make_session();
    return std::make_unique<VerificationLoop>(std::move(target),
                                              std::move(provider), options);
  }
};

}  // namespace gufo::core::speculative

#endif  // GUFO_CORE_SPECULATIVE_VERIFICATION_LOOP_HPP_
