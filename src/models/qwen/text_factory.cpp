#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <sstream>
#include <utility>

#include "src/cache/persistence_identity.hpp"
#include "src/core/quant/exl3/layout.hpp"
#include "src/core/speculative/verification_loop.hpp"
#include "src/core/text/hip_text_runner.hpp"
#include "src/core/text/model_load.hpp"
#include "src/core/text/request_memory_budget.hpp"
#include "src/families/qwen/native_pack.hpp"
#include "src/families/qwen/runner_prompt.hpp"
#include "src/families/qwen/score_assistant.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/text_runner.hpp"

namespace gufo::server {

namespace {
constexpr std::uint32_t kQwenComponentPayloadVersion = 2;
constexpr std::size_t kQwenMaxResumeTokens = 9;

// FP16 and FP32 names are the earlier constants; KVarN differs by name.
// Compact recurrent state appends its storage name; FP16 state has its own
// state version, so a payload of another storage never matches.
std::string QwenStateAbi(bool speculative, hip::QwenKvCacheStorage kv_storage,
                         hip::QwenRecurrentStateStorage recurrent_storage) {
  using Storage = hip::QwenRecurrentStateStorage;
  std::string abi = recurrent_storage == Storage::kFp16
                        ? (speculative ? "qwen-gfx1151-dflash-state-v5-"
                                       : "qwen-gfx1151-state-v4-")
                    : recurrent_storage == Storage::kBf16
                        ? (speculative ? "qwen-gfx1151-dflash-state-v4-"
                                       : "qwen-gfx1151-state-v3-")
                        : (speculative ? "qwen-gfx1151-dflash-state-v3-"
                                       : "qwen-gfx1151-state-v2-");
  abi += hip::QwenKvCacheStorageName(kv_storage);
  abi += "-kv";
  if (recurrent_storage != Storage::kFp32) {
    abi += '-';
    abi += hip::QwenRecurrentStateStorageName(recurrent_storage);
    abi += "-recurrent";
  }
  return abi;
}

struct QwenSpeculativeOptions : core::speculative::SpeculativeOptions {
  std::string local_mtp_path;
  speculative::DFlashDraftPolicy dflash_policy{
      speculative::DFlashDraftPolicy::kAdaptive};
};

std::vector<std::uint8_t> QwenCompatibilityIdentity(
    std::string_view artifact_fingerprint,
    std::string_view draft_artifact_fingerprint,
    const hip::QwenExecutionPolicy& execution_policy, bool speculative,
    const QwenSpeculativeOptions& speculative_options) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen disk cache requires an artifact fingerprint");
  }
  if (speculative && !IsSha256Hex(draft_artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen DFlash disk cache requires a draft artifact fingerprint");
  }
  const std::string state_abi =
      QwenStateAbi(speculative, execution_policy.kv_cache_storage,
                   execution_policy.recurrent_state_storage);
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=qwen3.8\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=" << state_abi << "-component-v"
           << models::qwen::kContinuationStateAbiVersion << '\n'
           << "payload_layout=qwen-component-v2\n"
           // Older learned boundaries could keep logits from an earlier
           // prefix. Their payload has no readiness tag to distinguish them.
           << "checkpoint_frontier=complete-prefix-v1\n"
           << "numerics=qwen-bf16-fp32-prefill-v1\n"
           << "rmsnorm=fused-square-sum-v1\n"
           << "prefill_attention=visible-causal-tail-v1\n"
           << "attention_split_min_context="
           << hip::detail::kSplitKDecodeAttentionMinContext << '\n'
           << "attention_split_count="
           << hip::detail::kSplitKDecodeAttentionMaxSplits << '\n'
           << "kv_storage="
           << hip::QwenKvCacheStorageName(execution_policy.kv_cache_storage)
           << '\n'
           << "recurrent_storage="
           << hip::QwenRecurrentStateStorageName(
                  execution_policy.recurrent_state_storage)
           << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=qwen-gguf-config-v1\n"
           << "adapters=none\n";
  if (speculative) {
    identity
        << "draft_backend=dflash2-gfx1151-v1\n"
        << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << draft_artifact_fingerprint << '\n'
        << "draft_state_layout=dflash-window-kv-and-frontier-v4\n"
        << "draft_policy="
        << speculative::DFlashDraftPolicyName(speculative_options.dflash_policy)
        << "-v3\n"
        << "draft_max_tokens=" << speculative_options.max_draft_tokens << '\n'
        << "draft_min_tokens=" << speculative_options.min_draft_tokens << '\n'
        << "draft_initial_tokens=" << speculative_options.initial_draft_tokens
        << '\n'
        << "draft_rolling_window=" << speculative_options.rolling_window << '\n'
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "draft_target_acceptance="
        << speculative_options.target_acceptance_rate << '\n'
        << "draft_adaptive="
        << (speculative_options.enable_adaptive_draft_length ? "true" : "false")
        << '\n'
        << "draft_batched_verification="
        << (speculative_options.use_batched_verification ? "true" : "false")
        << '\n'
        << "draft_target_verification=decode-equivalent-v1\n";
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class QwenTextRunnerState final : public TextRunnerState {
public:
  QwenTextRunnerState(std::shared_ptr<const hip::QwenGpuModel> model,
                      models::qwen::ContinuationAdapter& adapter,
                      cache::Slot& slot, const QwenSpeculativeOptions& options)
      : model_(std::move(model)),
        executor_(&adapter.GetExecutor(slot)),
        draft_backend_(adapter.GetDraftBackend(slot)),
        adapter_(&adapter),
        slot_(&slot),
        frontier_(adapter.GetFrontier(slot).token),
        frontier_logits_(adapter.GetFrontier(slot).logits),
        frontier_published_(adapter.GetFrontier(slot).published),
        resume_tokens_(adapter.GetFrontier(slot).pending) {
    resume_tokens_.reserve(kQwenMaxResumeTokens);
    rollback_tokens_.reserve(kQwenMaxResumeTokens);
    if (!options.local_mtp_path.empty()) {
      auto draft = executor_->LoadDraft("mtp", options.local_mtp_path, {},
                                        options.max_draft_tokens,
                                        options.min_draft_tokens, {}, true);
      draft.options.retain_frontier_logits = true;
      verifier_ = draft.Bind();
    } else if (draft_backend_) {
      verifier_ = std::make_unique<core::speculative::VerificationLoop>(
          executor_->MakeVerificationTarget(), *draft_backend_, options);
      executor_->SetPromptHiddenCapture(true,
                                        draft_backend_->TargetHiddenLayerIds());
    }
  }

  std::optional<std::size_t> VerificationSteps() const override {
    if (!verifier_)
      return std::nullopt;
    return verifier_->GetStats().total_verification_steps;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    executor_->SetCancellationCheck(check);
  }
  ~QwenTextRunnerState() override { executor_->SetCancellationCheck({}); }
  [[nodiscard]] models::qwen::ContinuationAdapter& adapter() const {
    return *adapter_;
  }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }

  class PrefillScope {
  public:
    explicit PrefillScope(QwenTextRunnerState& state)
        : state_(state), pending_size_(state.resume_tokens_.size()) {
      std::ranges::copy(state.resume_tokens_, pending_.begin());
      state_.adapter_->BeginPrefill(*state_.slot_);
    }
    ~PrefillScope() { state_.adapter_->FinishPrefill(*state_.slot_); }
    void Rollback() {
      state_.adapter_->RollbackPrefill(*state_.slot_);
      state_.resume_tokens_.assign(pending_.begin(),
                                   pending_.begin() + pending_size_);
    }
    PrefillScope(const PrefillScope&) = delete;
    PrefillScope& operator=(const PrefillScope&) = delete;

  private:
    QwenTextRunnerState& state_;
    std::array<TextRunnerToken, kQwenMaxResumeTokens> pending_{};
    std::size_t pending_size_;
  };
  [[nodiscard]] PrefillScope BeginPrefill() { return PrefillScope(*this); }

  void Invalidate() noexcept override { (void)InvalidateChecked(); }
  /// Invalidate, returning whether the slot (target and draft) was reset.
  [[nodiscard]] bool InvalidateChecked() noexcept {
    const bool reset = adapter_->Invalidate(*slot_);
    sequence_.clear();
    position_ = 0;
    frontier_.reset();
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
    rollback_tokens_.clear();
    rollback_logits_.clear();
    return reset;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    try {
      auto usage = executor_->GetMemoryUsage();
      if (draft_backend_ != nullptr) {
        const auto draft = draft_backend_->GetMemoryUsage();
        usage.request_state_bytes += draft.request_state_bytes;
        usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      }
      return {
          .per_request_state_bytes = usage.request_state_bytes,
          .temporary_scratch_bytes = usage.temporary_scratch_bytes,
      };
    } catch (...) {
      return {};
    }
  }

  [[nodiscard]] bool HasDecodeFrontier() const {
    return adapter_->HasDecodeFrontier(*slot_);
  }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }

  void PrimeSpeculative(std::span<const TextRunnerToken> prompt,
                        bool decode_ready) {
    if (verifier_ == nullptr) {
      throw std::logic_error("Qwen state has no speculative verifier");
    }
    frontier_ = verifier_->Prime(prompt, decode_ready);
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    sequence_.assign(prompt.begin(), prompt.end());
    position_ = prompt.size();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
  }

  void PreparePrefixReuse(std::span<const TextRunnerToken> prefix) {
    if (position_ != prefix.size() || !frontier_.has_value()) {
      throw std::logic_error(
          "Qwen retained prefix does not match its target state");
    }
    if (verifier_ != nullptr) {
      verifier_->BeginRequest();
      sequence_.assign(prefix.begin(), prefix.end());
      // Verification's frontier may be a sampled draw. A new request must
      // select from its distribution again, including when it switches to
      // greedy sampling or omits the previously published pending token.
      if (!resume_tokens_.empty() && !frontier_logits_.empty()) {
        sampling::SamplerState greedy;
        frontier_ = greedy.Sample(
            std::span(frontier_logits_)
                .first(model_->GetConfig().GenerationVocabSize()));
      }
    }
    frontier_published_ = false;
    rollback_position_.reset();
  }

  bool ResumeGeneratedToken(TextRunnerToken token, bool decode_ready) {
    if (resume_tokens_.empty())
      return false;
    if (resume_tokens_.front() != token) {
      resume_tokens_.clear();
      return false;
    }
    resume_tokens_.erase(resume_tokens_.begin());
    // This token was already published by the previous request. Consume it
    // with decode arithmetic, exactly as AR did, before chunking the new
    // prompt suffix. Including it in a prefill chunk changes recurrent state.
    const auto position = static_cast<std::uint32_t>(position_);
    frontier_ = verifier_ != nullptr
                    ? verifier_->AdvanceCommittedToken(token, position)
                    : executor_->ForwardToken(token, position);
    if (verifier_ != nullptr)
      sequence_.push_back(token);
    ++position_;
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = executor_->CopyLastLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    return true;
  }

  void ExtendSpeculative(std::span<const TextRunnerToken> suffix,
                         bool decode_ready) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative prefix is not initialized");
    }
    if (sequence_.size() != position_) {
      throw std::logic_error(
          "Qwen speculative sequence does not match retained position");
    }
    frontier_ = verifier_->ExtendPrompt(
        suffix, static_cast<std::uint32_t>(position_), decode_ready);
    sequence_.insert(sequence_.end(), suffix.begin(), suffix.end());
    position_ += suffix.size();
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    frontier_published_ = false;
  }

  [[nodiscard]] TextRunnerToken SelectFrontier(
      sampling::SamplerState& sampler) const {
    if (!frontier_.has_value()) {
      throw std::logic_error("Qwen state has no next-token frontier");
    }
    if (sampler.config().can_use_unmodified_argmax() ||
        (verifier_ == nullptr && sampler.CanSelectArgmax(*frontier_))) {
      return *frontier_;
    }
    if (frontier_logits_.empty()) {
      return executor_->SampleLastLogits(sampler);
    }
    return executor_->SampleCachedLogits(frontier_logits_, sampler);
  }

  [[nodiscard]] bool PrepareSpeculativeDecode(std::size_t max_tokens,
                                              sampling::SamplerState& sampler,
                                              TextDecodeStep& result) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative state has no frontier");
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen speculative decode budget must be at least one token");
    }
    resume_tokens_.clear();
    if (!frontier_published_) {
      if (!sampler.config().can_use_unmodified_argmax())
        frontier_ = SelectFrontier(sampler);
      const auto logprobs =
          sampler.config().logprobs
              ? sampling::CollectLogprobs(
                    CopyFrontierLogits(), *frontier_, sampler.config().logprobs,
                    model_->GetConfig().GenerationVocabSize())
              : std::nullopt;
      if (!AppendSpeculativeSelection(*frontier_, sampler, result, logprobs))
        return false;
      frontier_published_ = true;
    }
    return result.selections.size() < max_tokens;
  }

  [[nodiscard]] core::speculative::VerificationLoop::StepRequest
  VerificationRequest(std::size_t remaining, sampling::SamplerState& sampler) {
    rollback_position_ = position_;
    rollback_tokens_.assign(1, *frontier_);
    rollback_logits_ = std::move(frontier_logits_);
    // Verification keeps its own EOS handling: the tokenizer stop set already
    // covers EOS, so a sentinel id here would change nothing. An ignore-EOS
    // request instead publishes the stop token in AppendSpeculativeSelection
    // and continues, at the cost of a window clipped on every EOS crossing.
    return {*verifier_,
            sequence_,
            static_cast<std::uint32_t>(position_),
            *frontier_,
            model_->GetTokenizer().GetEosTokenId(),
            static_cast<std::uint32_t>(std::min<std::size_t>(
                remaining, std::numeric_limits<std::uint32_t>::max())),
            sampler};
  }

  void FinishSpeculativeDecode(
      core::speculative::VerificationLoop::StepResult verification,
      sampling::SamplerState& sampler, TextDecodeStep& result) {
    result.draft_rounds = verification.draft_count > 0 ? 1 : 0;
    result.draft_tokens = verification.draft_count;
    result.draft_accepted_tokens = verification.accepted_count;
    result.lookup_tokens = verification.lookup_tokens;
    result.lookup_accepted_tokens = verification.lookup_accepted_tokens;
    result.execution_plan = {
        .kind = verification.physical_width > 1
                    ? TextExecutionPlanKind::kBatched
                    : TextExecutionPlanKind::kSerial,
        .physical_width = verification.physical_width,
    };
    std::size_t index = 0;
    for (const TextRunnerToken token : verification.emitted_tokens) {
      auto logprobs = verification.logprobs.empty()
                          ? std::nullopt
                          : std::optional(verification.logprobs.at(index++));
      // Each prediction consumes one input, including a terminal prediction.
      // EOS itself remains the unconsumed frontier and is not published.
      ++position_;
      if (!AppendSpeculativeSelection(token, sampler, result,
                                      std::move(logprobs)))
        break;
      rollback_tokens_.push_back(token);
    }
    frontier_ = verification.next_token;
    frontier_logits_ = std::move(verification.next_token_logits);
    frontier_published_ = !result.stop;
    set_pending_token(frontier_published_ ? frontier_ : std::nullopt);
    if (verification.draft_count == 0)
      rollback_position_.reset();
  }

  void PrepareCancellation() {
    if (!rollback_position_)
      return;
    if (rollback_tokens_.empty() ||
        rollback_tokens_.size() > kQwenMaxResumeTokens ||
        rollback_logits_.empty())
      throw std::logic_error(
          "Qwen cancelled verification has no exact frontier");
    // Verification already saved the target state. Its target features are
    // still pending in the draft, so rewinding needs no new per-step copy.
    draft_backend_->DiscardPendingTargetContext(
        static_cast<std::uint32_t>(*rollback_position_));
    executor_->RestoreState();
    executor_->FinishVerification();
    position_ = *rollback_position_;
    sequence_.resize(position_);
    frontier_logits_ = std::move(rollback_logits_);
    sampling::SamplerState greedy;
    frontier_ =
        greedy.Sample(std::span(frontier_logits_)
                          .first(model_->GetConfig().GenerationVocabSize()));
    frontier_published_ = false;
    resume_tokens_ = std::move(rollback_tokens_);
    rollback_position_.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      std::size_t max_tokens, sampling::SamplerState& sampler) {
    TextDecodeStep result;
    sampling::SamplerState working_sampler = sampler;
    if (PrepareSpeculativeDecode(max_tokens, working_sampler, result)) {
      const auto request = VerificationRequest(
          max_tokens - result.selections.size(), working_sampler);
      auto verification = verifier_->VerifyStep(
          sequence_, request.position, request.current_token, request.eos_id,
          request.max_emitted_tokens, working_sampler);
      FinishSpeculativeDecode(std::move(verification), working_sampler, result);
    }
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  [[nodiscard]] hip::QwenGpuExecutor& executor() const { return *executor_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::optional<TextRunnerToken>& frontier()
      const noexcept {
    return frontier_;
  }
  void set_frontier(TextRunnerToken frontier) noexcept {
    frontier_ = frontier;
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
  }
  [[nodiscard]] std::vector<float> CopyFrontierLogits() const {
    if (!frontier_logits_.empty()) {
      return frontier_logits_;
    }
    const auto logits = executor_->CopyLastLogits();
    return {logits.begin(), logits.end()};
  }
  void RestoreFrontierLogits(std::vector<float> logits) {
    frontier_logits_ = std::move(logits);
  }
  [[nodiscard]] const std::vector<TextRunnerToken>& pending_tokens()
      const noexcept {
    return resume_tokens_;
  }
  void set_pending_token(std::optional<TextRunnerToken> token) {
    resume_tokens_.clear();
    if (token)
      resume_tokens_.push_back(*token);
  }
  void RestorePendingTokens(std::span<const TextRunnerToken> tokens) {
    resume_tokens_.assign(tokens.begin(), tokens.end());
    rollback_position_.reset();
  }

private:
  bool AppendSpeculativeSelection(
      TextRunnerToken token, sampling::SamplerState& sampler,
      TextDecodeStep& result,
      std::optional<sampling::TokenLogprobs> logprobs = {}) {
    if (stop_at_eos() && model_->GetTokenizer().IsStopToken(token)) {
      result.terminal_logprobs = std::move(logprobs);
      result.stop = true;
      return false;
    }
    result.selections.push_back({
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    });
    sequence_.push_back(token);
    set_pending_token(token);
    sampler.Accept(token);
    return true;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  hip::QwenGpuExecutor* executor_{};
  std::unique_ptr<core::speculative::VerificationLoop> verifier_;
  // Owned by the verifier for standalone execution, or by the component slot.
  hip::QwenDFlashGpuDraftBackend* draft_backend_{nullptr};
  models::qwen::ContinuationAdapter* adapter_{};
  cache::Slot* slot_{};
  std::vector<TextRunnerToken> sequence_;
  std::size_t position_{0};
  std::optional<TextRunnerToken>& frontier_;
  std::vector<float>& frontier_logits_;
  bool& frontier_published_;
  std::vector<TextRunnerToken>& resume_tokens_;
  std::optional<std::size_t> rollback_position_;
  std::vector<TextRunnerToken> rollback_tokens_;
  std::vector<float> rollback_logits_;
};

QwenTextRunnerState& RequireQwenState(TextRunnerState& state) {
  auto* qwen = dynamic_cast<QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

const QwenTextRunnerState& RequireQwenState(const TextRunnerState& state) {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}
class QwenTextRunner final : public QwenChatRunner {
public:
  QwenTextRunner(
      std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
      std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model = nullptr,
      QwenSpeculativeOptions speculative_options = {},
      std::string artifact_fingerprint = {},
      std::string draft_artifact_fingerprint = {},
      std::size_t session_count = 1, std::size_t kv_pool_bytes = 0,
      hip::QwenExecutionPolicy execution_policy =
          hip::QwenExecutionPolicy::Production())
      : QwenChatRunner(model->GetTokenizer(), model->VisionEncoder(),
                       max_context, tokenization::ChatTemplateFamily::kQwen38),
        model_(std::move(model)),
        dflash_model_(std::move(dflash_model)),
        speculative_options_(speculative_options),
        execution_policy_(execution_policy),
        // Allocated now, before ResourceClaim reads free memory: sessions
        // then claim only their decode-step scratch.
        pass_scratch_(std::make_shared<hip::QwenSharedPassScratch>(
            model_->GetConfig(), max_context_)),
        kv_pool_(MakeKvPool(session_count, kv_pool_bytes)),
        decode_batch_capacity_(std::max<std::size_t>(
            1, std::min(
                   {session_count, hip::kMaxDecodeBatch,
                    pass_scratch_->rows() /
                        (1U + (dflash_model_
                                   ? dflash_model_->ProposalCapacity(
                                         speculative_options_.max_draft_tokens)
                                   : 0U))}))) {
    Logger::Info("loader",
                 "event=shared_pass_scratch rows=" +
                     std::to_string(pass_scratch_->rows()) +
                     " bytes=" + std::to_string(pass_scratch_->bytes()));
    if (!artifact_fingerprint.empty()) {
      const bool speculative = dflash_model_ != nullptr;
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenCompatibilityIdentity(
              artifact_fingerprint, draft_artifact_fingerprint,
              execution_policy_, speculative, speculative_options_),
          .payload_version = kQwenComponentPayloadVersion,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      std::ostringstream identity;
      identity << "schema=gufo-process-qwen-component-v2\n"
               << "model_instance=" << model_.get() << '\n'
               << "draft_instance=" << dflash_model_.get() << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger) const override {
    auto resources = CreateHipComponentCacheResources(
        std::make_unique<models::qwen::ContinuationAdapter>(
            model_, max_context_, component_identity_, execution_policy_,
            dflash_model_,
            hip::QwenDFlashGpuDraftConfig{
                .max_context = max_context_,
                .max_draft_tokens = speculative_options_.max_draft_tokens,
                .policy = speculative_options_.dflash_policy},
            &ledger, pass_scratch_, kv_pool_));
    // Qwen's 256-row chunks are small. Preserve a bounded group before
    // waiting, instead of synchronizing every half-MiB range individually.
    resources->reassignment_batch_size = 16;
    const auto& adapter =
        static_cast<models::qwen::ContinuationAdapter&>(*resources->adapter);
    resources->pinned_bytes = [qwen = &adapter] {
      return qwen->PinnedCaptureBytes();
    };
    return resources;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<QwenTextRunnerState>(
        model_, dynamic_cast<models::qwen::ContinuationAdapter&>(adapter), slot,
        speculative_options_);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& qwen = RequireQwenState(state);
    qwen.set_position(position);
    if (!qwen.frontier())
      qwen.set_frontier(
          0);  // Partial prefill: the suffix computes its frontier.
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).HasDecodeFrontier();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative_enabled = dflash_model_ != nullptr;
    return {
        .model_id = model_->GetConfig().model_name,
        .state_abi = QwenStateAbi(speculative_enabled,
                                  execution_policy_.kv_cache_storage,
                                  execution_policy_.recurrent_state_storage) +
                     "-component-v2",
        .max_context = max_context_,
        .kv_cache_type = std::string(
            hip::QwenKvCacheStorageName(execution_policy_.kv_cache_storage)),
        .kv_layout_version = models::qwen::ContinuationKvLayoutVersion(
            execution_policy_.kv_cache_storage),
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = !speculative_enabled,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative_enabled,
                .batched_multi_token_decode =
                    speculative_enabled && decode_batch_capacity_ > 1,
                .batched_multi_token_decode_max_width =
                    speculative_enabled ? decode_batch_capacity_ : 0,
                .prefix_reuse = true,
                .partial_prefill_retention = true,
                .prefill_rollback = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] RowBlockPool RowBlocks() const override {
    if (kv_pool_ == nullptr)
      return {};
    // A slot maps exactly the blocks of its written rows (EnsureKvRows), so
    // no guard rows. Checkpoints retain pool blocks (RetainRows), and only
    // complete blocks below the slot's frontier (for KVarN records, below
    // its quantized groups, the capture's valid rows), which later writes
    // start past: growth needs only new blocks. A write that still starts
    // inside a shared block copies it from the slot's reservation
    // (ReserveKvRows), and a reservation that cannot grow keeps what it
    // held, so the request waits.
    return {.total_blocks = kv_pool_->blocks(),
            .free_blocks = kv_pool_->free_blocks(),
            .block_rows = hip::kKvBlockTokens,
            .row_guard_rows = 0,
            .checkpoint_blocks_retained = true,
            .progressive_row_admission = true};
  }
  void ReserveRowBlocks(TextRunnerState& state,
                        std::size_t rows) const override {
    auto& qwen = RequireQwenState(state);
    const auto reserved = qwen.adapter().ReserveKvRows(
        qwen.slot(), static_cast<std::uint32_t>(rows), kRowBlockMargin);
    Logger::Info(
        "cache",
        "event=kv_rows_reserved rows=" + std::to_string(rows) +
            " blocks=" + std::to_string(reserved) + " mapped=" +
            std::to_string(qwen.adapter().KvBlocks(qwen.slot()).size()) +
            " free=" + std::to_string(kv_pool_->free_blocks()) +
            " total=" + std::to_string(kv_pool_->blocks()));
  }
  void ReleaseRowBlocks(TextRunnerState& state) const noexcept override {
    auto& qwen = RequireQwenState(state);
    const auto unused = qwen.adapter().ReleaseKvReservation(qwen.slot());
    try {
      Logger::Info(
          "cache",
          "event=kv_rows_released unused=" + std::to_string(unused) +
              " mapped=" +
              std::to_string(qwen.adapter().KvBlocks(qwen.slot()).size()) +
              " free=" + std::to_string(kv_pool_->free_blocks()));
    } catch (...) {
    }
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    // Sessions claim no FP16 KV: the shared pool, allocated at construction,
    // holds it for all of them and is already out of the free figure below.
    auto usage = hip::QwenGpuExecutor::EstimateMemoryUsage(
        model_->GetConfig(), max_context_, execution_policy_, true,
        kv_pool_ != nullptr);
    usage.request_state_bytes += hip::QwenGpuArena::RecurrentStateBytes(
        model_->GetConfig(), execution_policy_);
    std::size_t resident_weights = model_->GetResidentBytes();
    if (dflash_model_ != nullptr) {
      const auto draft = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *dflash_model_, max_context_, decode_batch_capacity_);
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      resident_weights += dflash_model_->GetPackedWeightBytes();
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Snapshot buffers are device allocations, but on a unified-memory APU
    // they are carved from the same RAM as every host allocation, and HIP's
    // free figure does not see host pressure. Cap them by the host budget too.
    std::size_t snapshot_capacity = HostSnapshotBudgetBytes();
    std::size_t snapshot_ceiling = HostSnapshotCeilingBytes();
    if (capacity.has_value()) {
      snapshot_capacity = std::min(snapshot_capacity, *capacity);
      snapshot_ceiling = std::min(snapshot_ceiling, *capacity);
    }
    return {
        .resident_weights_bytes = resident_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = usage.request_state_bytes,
        .temporary_scratch_bytes = usage.temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Report actual session widths, including C6. Speculation reserves up to
    // eight token rows per session in the coordinator's existing scratch.
    for (std::size_t width = 2; width <= decode_batch_capacity_; ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->GetConfig().generation_vocab_size
               ? model_->GetConfig().generation_vocab_size
               : static_cast<std::uint32_t>(
                     model_->GetTokenizer().GetVocabSize());
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return SelectLora(
        SelectAbliteration(PrepareQwenPrompt(request, tokenizer_, encoder_,
                                             max_context_, image_cache_),
                           request, ListProfiles(model_->Abliteration())),
        request, model_->Loras());
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& qwen = RequireQwenState(state);
    auto abliteration = AbliterationSelected(context);
    const auto* active = qwen.executor().ActiveAbliteration();
    if (abliteration ? !active || active->identity != abliteration->identity
                     : active != nullptr) {
      // Neither the target nor the draft keeps rows of other settings. A
      // matched (live or restored) slot already has this request's settings:
      // its cache identity carries them.
      if (!qwen.InvalidateChecked())
        throw std::runtime_error(
            "Qwen slot could not be reset for an abliteration settings change");
      qwen.executor().ConfigureAbliteration(std::move(abliteration),
                                            /*state_reset=*/true);
    }
    // LoRA adapters likewise: the request's cache identity carries the
    // selection, so a matched slot already runs it.
    auto lora = LoraSelected(context);
    const auto* active_lora = qwen.executor().ActiveLora();
    if (lora ? !active_lora || active_lora->identity != lora->identity
             : active_lora != nullptr) {
      if (!qwen.InvalidateChecked())
        throw std::runtime_error(
            "Qwen slot could not be reset for a LoRA adapter change");
      qwen.executor().ConfigureLora(std::move(lora), /*state_reset=*/true);
    }
    qwen.executor().ConfigureVision(QwenPrompt(context),
                                    model_->VisionEncoder());
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& qwen = RequireQwenState(state);
    qwen.PreparePrefixReuse(prefix);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qwen = RequireQwenState(state);
    // Keep the entry recurrence pinned so cancellation can stop between
    // layers without discarding already completed prompt work.
    auto activity = qwen.BeginPrefill();
    try {
      if (offset != qwen.position()) {
        throw std::logic_error(
            "Qwen prefill offset does not match retained state");
      }
      if (offset >= prompt.size()) {
        throw std::logic_error("Qwen prefill has no remaining input");
      }
      max_input_tokens = std::min<std::size_t>(
          max_input_tokens, qwen.executor().GetMaxPromptBatch());
      if (max_input_tokens != 0 && offset != 0 &&
          qwen.ResumeGeneratedToken(prompt[offset],
                                    offset + 1 == prompt.size())) {
        return {.consumed_tokens = 1,
                .decode_ready = offset + 1 == prompt.size()};
      }
      if (qwen.speculative()) {
        if (offset == 0) {
          const auto consumed = std::min(max_input_tokens, prompt.size());
          if (consumed == 0) {
            throw std::logic_error(
                "Qwen prefill requires a nonzero token budget");
          }
          qwen.PrimeSpeculative(prompt.first(consumed),
                                consumed == prompt.size());
          return {.consumed_tokens = consumed,
                  .decode_ready = consumed == prompt.size()};
        }
        const std::size_t consumed =
            std::min(max_input_tokens, prompt.size() - offset);
        if (consumed == 0) {
          throw std::logic_error(
              "Qwen DFlash retained prefix has no suffix to prefill");
        }
        qwen.ExtendSpeculative(prompt.subspan(offset, consumed),
                               offset + consumed == prompt.size());
        return {
            .consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size(),
        };
      }

      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      const bool decode_ready = offset + consumed == prompt.size();
      const auto frontier = qwen.executor().ForwardPromptBatch(
          prompt.subspan(offset, consumed), static_cast<std::uint32_t>(offset),
          decode_ready);
      qwen.set_position(offset + consumed);
      if (decode_ready) {
        qwen.set_frontier(frontier);
      }
      return {
          .consumed_tokens = consumed,
          .decode_ready = decode_ready,
      };
    } catch (const hip::QwenPrefillCancelled&) {
      activity.Rollback();
      return {.interrupted = true};
    }
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    const TextRunnerToken token = qwen.SelectFrontier(sampler);
    auto logprobs =
        sampler.config().logprobs
            ? sampling::CollectLogprobs(
                  qwen.CopyFrontierLogits(), token, sampler.config().logprobs,
                  model_->GetConfig().GenerationVocabSize())
            : std::nullopt;
    if (EndsTurn(qwen, model_->GetTokenizer(), token))
      return {.stop = true,
              .token = token,
              .piece = {},
              .logprobs = std::move(logprobs)};
    // Keep the selected token separate from the argmax frontier: sampled
    // cancellation and prompt snapshot restore must not replace that argmax.
    qwen.set_pending_token(token);
    return {
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& qwen = RequireQwenState(state);
    if (qwen.speculative()) {
      throw std::logic_error(
          "Qwen DFlash decoding requires a multi-token decode step");
    }
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen decode state has no retained frontier");
    }
    const auto frontier = qwen.executor().ForwardToken(
        token, static_cast<std::uint32_t>(qwen.position()));
    qwen.set_position(qwen.position() + 1);
    qwen.set_frontier(frontier);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    if (!qwen.speculative()) {
      return TextModelRunner::DecodeStep(state, max_tokens, sampler);
    }
    return qwen.DecodeSpeculative(max_tokens, sampler);
  }

  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (dflash_model_ == nullptr || decodes.size() < 2 ||
        decodes.size() > decode_batch_capacity_) {
      return TextModelRunner::DecodeBatch(decodes);
    }
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<QwenTextRunnerState*> states;
    std::vector<sampling::SamplerState> samplers;
    std::vector<core::speculative::VerificationLoop::StepRequest> requests;
    std::vector<std::size_t> indices;
    states.reserve(decodes.size());
    samplers.reserve(decodes.size());
    requests.reserve(decodes.size());
    indices.reserve(decodes.size());
    // A lane that fails its own preparation or publication fails alone; its
    // peers keep their steps. A failure inside the shared verification
    // cannot be told apart, so it fails every lane in it.
    const auto fail = [&steps](std::size_t index) {
      steps[index] = {};
      steps[index].failure = std::current_exception();
    };
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      auto& sampler = samplers.emplace_back(decode.sampler.get());
      states.push_back(nullptr);
      try {
        auto& state = RequireQwenState(decode.state.get());
        states.back() = &state;
        // VerifyBatch rejects the whole batch for one invalid sampler.
        sampler.config().Validate();
        if (state.PrepareSpeculativeDecode(decode.max_tokens, sampler,
                                           steps[index])) {
          requests.push_back(state.VerificationRequest(
              decode.max_tokens - steps[index].selections.size(), sampler));
          indices.push_back(index);
        }
      } catch (...) {
        fail(index);
      }
    }
    std::vector<core::speculative::VerificationLoop::StepResult> verified;
    try {
      verified = core::speculative::VerificationLoop::VerifyBatch(requests);
      if (verified.size() != requests.size()) {
        throw std::runtime_error(
            "Qwen batched verification returned an invalid result count");
      }
    } catch (...) {
      for (const std::size_t index : indices)
        fail(index);
      indices.clear();
    }
    for (std::size_t item = 0; item < indices.size(); ++item) {
      const std::size_t index = indices[item];
      try {
        states[index]->FinishSpeculativeDecode(std::move(verified[item]),
                                               samplers[index], steps[index]);
      } catch (...) {
        fail(index);
      }
    }
    for (std::size_t index = 0; index < decodes.size(); ++index)
      if (!steps[index].failure)
        decodes[index].sampler.get().SetRngState(samplers[index].rng_state());
    return steps;
  }

  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (dflash_model_ != nullptr) {
      throw std::logic_error(
          "Qwen DFlash sessions do not support batch advance");
    }
    if (advances.size() < 2 || advances.size() > decode_batch_capacity_) {
      throw std::invalid_argument(
          "Qwen batched decode width is outside the loaded capacity");
    }

    // A lane that fails its own checks stays out of the pass and fails
    // alone; its peers advance. Nothing is mutated before these checks.
    std::vector<hip::QwenGpuBatchItem> items;
    std::vector<QwenTextRunnerState*> states;
    std::vector<const TextRunnerAdvance*> lanes;
    items.reserve(advances.size());
    states.reserve(advances.size());
    lanes.reserve(advances.size());
    for (const auto& advance : advances) {
      try {
        auto& qwen = RequireQwenState(advance.state.get());
        if (!qwen.frontier().has_value()) {
          throw std::logic_error("Qwen batched state has no retained frontier");
        }
        const auto position = static_cast<std::uint32_t>(qwen.position());
        qwen.executor().CheckBatchLane(position);
        states.push_back(&qwen);
        items.push_back({
            .executor = &qwen.executor(),
            .token_id = advance.token,
            .position = position,
        });
        lanes.push_back(&advance);
      } catch (...) {
        FailAdvanceLane(advance, std::current_exception());
      }
    }
    if (lanes.size() == 1) {
      try {
        Advance(lanes.front()->state.get(), lanes.front()->token);
      } catch (...) {
        FailAdvanceLane(*lanes.front(), std::current_exception());
      }
      return;
    }
    if (lanes.empty())
      return;

    // A failure inside the shared pass cannot be told apart per lane: every
    // lane in it may have written its rows and recurrent state.
    std::vector<tokenization::TokenId> frontiers;
    try {
      frontiers = hip::QwenGpuExecutor::ForwardTokenBatch(items);
      if (frontiers.size() != states.size()) {
        throw std::runtime_error(
            "Qwen batched decode returned an invalid frontier count");
      }
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto* lane : lanes)
        FailAdvanceLane(*lane, failure);
      return;
    }
    for (std::size_t index = 0; index < states.size(); ++index) {
      states[index]->set_position(states[index]->position() + 1);
      states[index]->set_frontier(frontiers[index]);
    }
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).position();
  }
  void PrepareCancellation(TextRunnerState& state) const override {
    RequireQwenState(state).PrepareCancellation();
  }

private:
  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model_;
  QwenSpeculativeOptions speculative_options_;
  hip::QwenExecutionPolicy execution_policy_;
  // One prompt-pass scratch for all sessions (passes run one at a time).
  std::shared_ptr<hip::QwenSharedPassScratch> pass_scratch_;
  // FP16 attention rows of every session, taken in blocks as they write;
  // null for the FP32 reference policy.
  std::shared_ptr<hip::KvBlockPool> kv_pool_;
  const std::size_t decode_batch_capacity_;

  // `bytes` zero: every session at the full context, the memory each would
  // otherwise hold. An explicit size is used as given.
  [[nodiscard]] std::shared_ptr<hip::KvBlockPool> MakeKvPool(
      std::size_t sessions, std::size_t bytes) const {
    if (!execution_policy_.UsesFp16AttentionKv() &&
        !execution_policy_.UsesKvarnAttentionKv()) {
      if (bytes != 0)
        throw std::invalid_argument(
            "--kv-pool-bytes needs FP16 attention KV; this policy keeps FP32");
      return nullptr;
    }
    const auto& config = model_->GetConfig();
    // FP16 K and V rows, or the KVarN record plane: the arena's planes.
    const auto planes = hip::QwenKvBlockPlanes(
        config.FullAttentionLayerCount(), config.num_key_value_heads,
        config.head_dim, execution_policy_.kv_cache_storage);
    const auto size =
        hip::SizeQwenKvPool(planes, max_context_, sessions, bytes);
    const std::size_t block_bytes = size.block_bytes;
    const std::size_t session_blocks = size.session_blocks;
    const std::size_t blocks = size.blocks;
    // One full-context session must fit.
    if (blocks < session_blocks ||
        blocks > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument(
          "--kv-pool-bytes " + std::to_string(bytes) + " holds " +
          std::to_string(blocks) + " KV blocks of " +
          std::to_string(block_bytes) + " bytes; one " +
          std::to_string(max_context_) + "-token session needs " +
          std::to_string(session_blocks) + " (" +
          std::to_string(session_blocks * block_bytes) + " bytes)");
    auto pool = std::make_shared<hip::KvBlockPool>(
        planes, static_cast<std::uint32_t>(blocks));
    Logger::Info("loader",
                 "event=kv_pool blocks=" + std::to_string(blocks) +
                     " block_tokens=" + std::to_string(hip::kKvBlockTokens) +
                     " block_bytes=" + std::to_string(block_bytes) +
                     " bytes=" + std::to_string(pool->geometry().bytes()) +
                     " sized=" + (bytes != 0 ? "explicit" : "sessions"));
    return pool;
  }
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  cache::Identity component_identity_;
};

bool Install(std::shared_ptr<const hip::QwenGpuModel> model, TextModelSpec spec,
             LoadedTextModel& loaded, std::string* error,
             hip::QwenExecutionPolicy execution_policy) {
  auto max_context = spec.max_context;
  if (model == nullptr) {
    SetError(error, "Qwen GPU model must not be null");
    return false;
  }
  if (const auto unsupported =
          hip::QwenContinuationUnsupportedReason(execution_policy);
      !unsupported.empty()) {
    SetError(error, std::string(unsupported));
    return false;
  }
  if (max_context == 0)
    max_context = model->GetConfig().context_length;
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    SetError(error, "HTTP context exceeds the loaded Qwen model context");
    return false;
  }

  if (spec.speculative_config.backend == TextSpeculativeBackend::kDSpark) {
    SetError(error, "DSpark HTTP decoding requires an Inkling 2 Mini model");
    return false;
  }
  if (!spec.standalone &&
      spec.speculative_config.backend == TextSpeculativeBackend::kMtp) {
    SetError(error, "MTP HTTP decoding requires a Qwen Flash-Next model");
    return false;
  }
  if (spec.session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      (!IsSha256Hex(spec.disk_cache_config.model_artifact_fingerprint) ||
       (!spec.disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !IsSha256Hex(
            spec.disk_cache_config.draft_model_artifact_fingerprint)) ||
       spec.disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "Qwen persistent disk cache configuration is invalid");
    return false;
  }
  if (spec.speculative_config.max_draft_tokens == 0 ||
      spec.speculative_config.min_draft_tokens == 0 ||
      spec.speculative_config.min_draft_tokens >
          spec.speculative_config.max_draft_tokens) {
    SetError(error, "HTTP speculative draft limits are invalid");
    return false;
  }
  if (spec.speculative_config.backend == TextSpeculativeBackend::kDFlash &&
      spec.speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DFlash2 requires --min-draft-tokens 1; bound blocks with "
             "--draft-tokens");
    return false;
  }

  try {
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model;
    QwenSpeculativeOptions speculative_options;
    if (spec.speculative_config.backend == TextSpeculativeBackend::kMtp) {
      if (spec.speculative_config.draft_model_path.empty()) {
        SetError(error, "MTP requires a draft model");
        return false;
      }
      speculative_options.local_mtp_path =
          spec.speculative_config.draft_model_path;
      speculative_options.min_draft_tokens =
          spec.speculative_config.min_draft_tokens;
      speculative_options.max_draft_tokens =
          spec.speculative_config.max_draft_tokens;
    }
    if (spec.speculative_config.backend == TextSpeculativeBackend::kDFlash) {
      if (spec.speculative_config.draft_model_path.empty()) {
        SetError(error, "DFlash HTTP decoding requires --dflash-model");
        return false;
      }
      std::string dflash_error;
      auto dflash_reader_owner = core::GgufReader::OpenFile(
          spec.speculative_config.draft_model_path, &dflash_error);
      if (dflash_reader_owner == nullptr) {
        SetError(error, "Failed to open DFlash GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> dflash_reader(
          std::move(dflash_reader_owner));
      if (DiskCacheEnabled(spec.disk_cache_config) &&
          spec.disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "DFlash", *dflash_reader,
              &spec.disk_cache_config.draft_model_artifact_fingerprint,
              error)) {
        return false;
      }
      if (DiskCacheEnabled(spec.disk_cache_config) &&
          !IsSha256Hex(
              spec.disk_cache_config.draft_model_artifact_fingerprint)) {
        SetError(error,
                 "Qwen DFlash persistent disk cache configuration is "
                 "invalid");
        return false;
      }
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 Logger::MemoryStatus());
      dflash_model = hip::QwenDFlashGpuModel::Create(std::move(dflash_reader),
                                                     model, &dflash_error);
      if (dflash_model == nullptr) {
        SetError(error, "Failed to create DFlash model: " + dflash_error);
        return false;
      }

      speculative_options.dflash_policy = spec.speculative_config.dflash_policy;
      speculative_options.max_draft_tokens =
          spec.speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          spec.speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          spec.speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification = true;
      speculative_options.retain_frontier_logits = true;
      speculative_options.enable_adaptive_draft_length = false;
    }

    PrepareVision(model->VisionEncoder());
    loaded.preset = model->SamplingPreset();
    loaded.supports_images = model->VisionEncoder() != nullptr;
    loaded.abliteration =
        DescribeAbliteration(ListProfiles(model->Abliteration()));
    loaded.loras = model->Loras();
    loaded.runner = std::make_shared<QwenTextRunner>(
        std::move(model), max_context, std::move(dflash_model),
        speculative_options, spec.disk_cache_config.model_artifact_fingerprint,
        spec.disk_cache_config.draft_model_artifact_fingerprint,
        spec.session_count, spec.kv_pool_bytes, execution_policy);
    loaded.supports_logit_bias = true;
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}
}  // namespace
TextModelBuilder BindTextModel(std::shared_ptr<const hip::QwenGpuModel> model,
                               hip::QwenExecutionPolicy execution_policy) {
  return [model = std::move(model), execution_policy](const TextModelSpec& spec,
                                                      LoadedTextModel& loaded,
                                                      std::string* error) {
    return Install(model, spec, loaded, error, execution_policy);
  };
}
namespace qwen_factory {
int Benchmark(std::shared_ptr<const hip::QwenGpuModel>, TextModelReader,
              const TextModelSpec&, hip::QwenExecutionPolicy);

bool Open(TextModelReader reader, const TextModelSpec& requested,
          LoadedTextModel& loaded, std::string* error) {
  auto spec = requested;
  if (spec.benchmark)
    spec.max_context = spec.benchmark->Context(false);
  if (!spec.max_context)
    spec.max_context = static_cast<std::uint32_t>(
        reader->GetMetadataUint64("qwen35.context_length").value_or(0));
  std::string load_error;
  const auto profile_files =
      adapt::ListAbliterationProfiles(spec.abliteration_profiles);
  if (profile_files.size() > 1) {
    SetError(error,
             "Qwen3.8-27B loads one profile; --abliteration-profiles holds " +
                 std::to_string(profile_files.size()));
    return false;
  }

  if (spec.enable_yarn) {
    SetError(error, "--enable-yarn is unsupported by this model");
    return false;
  }
  // Refuse a storage the server's prefix cache cannot hold before mapping
  // 27B weights.
  const auto execution_policy = cli::QwenExecutionPolicyFor(
      spec.kv_cache_type,
      spec.recurrent_state.value_or(cli::RecurrentStateType::kFp32));
  if (const auto unsupported =
          hip::QwenContinuationUnsupportedReason(execution_policy);
      !unsupported.empty()) {
    SetError(error, std::string(unsupported));
    return false;
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  try {
    if (reader->GetMetadataUint64("qwen35.embedding_length") == 5120) {
      vision = models::qwen::vision::Encoder::Open(
          spec.path, spec.vision_model_path, 5120);
    } else if (!spec.vision_model_path.empty()) {
      throw std::invalid_argument(
          "image input supports Qwen3.8-27B and Flash-Next");
    }
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  Logger::Info("loader", "event=load_phase phase=target_weights " +
                             Logger::MemoryStatus());
  auto model = hip::QwenGpuModel::CreateFromGguf(
      reader, &load_error, std::move(vision),
      profile_files.empty() ? std::string{} : profile_files.front(), spec.lora);
  if (model == nullptr) {
    SetError(error, "Failed to create GPU model: " + load_error);
    return false;
  }
  if (spec.benchmark) {
    loaded.benchmark = [model, reader, spec, execution_policy] {
      return Benchmark(model, reader, spec, execution_policy);
    };
    return true;
  }
  if (DiskCacheEnabled(spec.disk_cache_config) &&
      spec.disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact("Qwen", *reader,
                           &spec.disk_cache_config.model_artifact_fingerprint,
                           error, models::qwen::ArtifactIdentity)) {
    return false;
  }
  return Install(std::move(model), spec, loaded, error, execution_policy);
}
}  // namespace qwen_factory

}  // namespace gufo::server
