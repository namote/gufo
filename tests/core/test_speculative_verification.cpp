#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/core/json_constraint.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/draft_provider.hpp"
#include "src/core/speculative/verification_loop.hpp"
#include "src/families/qwen/dflash/plan.hpp"
#include "src/families/qwen/draft_costs.hpp"
#include "src/models/qwen4exp/mtp_plan.hpp"

namespace {

using gufo::sampling::TokenId;

class MockDraftBackend : public gufo::core::speculative::TokenDraftBackend {
public:
  explicit MockDraftBackend(std::vector<TokenId> candidate_pool)
      : candidate_pool_(std::move(candidate_pool)) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "MockDraftBackend";
  }

  [[nodiscard]] gufo::core::speculative::DraftProposal Propose(
      std::span<const TokenId> prompt_tokens, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    (void)prompt_tokens;
    gufo::core::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    const std::size_t count =
        std::min<std::size_t>(max_tokens, candidate_pool_.size());
    for (std::size_t i = 0; i < count; ++i) {
      proposal.tokens.push_back(candidate_pool_[i]);
    }
    return proposal;
  }

private:
  std::vector<TokenId> candidate_pool_;
};

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    throw std::runtime_error(std::string(message));
  }
}

class ScriptedTargetExecutor final
    : public gufo::core::speculative::ISpeculativeTargetExecutor {
public:
  ScriptedTargetExecutor(
      std::vector<TokenId> generated_tokens, TokenId eos_id,
      TokenId endoftext_id = std::numeric_limits<TokenId>::max())
      : generated_tokens_(std::move(generated_tokens)),
        eos_id_(eos_id),
        endoftext_id_(endoftext_id) {}

  void Reset() noexcept override {
    prompt_.clear();
    prompt_hidden_.clear();
    last_hidden_.clear();
    state_.clear();
    saved_state_.clear();
    restore_count_ = 0;
    verification_active_ = false;
  }

  TokenId ForwardPromptBatch(std::span<const TokenId> prompt_tokens) override {
    prompt_.assign(prompt_tokens.begin(), prompt_tokens.end());
    state_ = prompt_;
    prompt_hidden_.clear();
    for (const auto token : prompt_) {
      prompt_hidden_.push_back(static_cast<float>(token));
      prompt_hidden_.push_back(-static_cast<float>(token));
    }
    if (!prompt_.empty()) {
      last_hidden_ = {static_cast<float>(prompt_.back()),
                      -static_cast<float>(prompt_.back())};
    }
    if (generated_tokens_.empty()) {
      return eos_id_;
    }
    return generated_tokens_.front();
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    (void)compute_logits;
    Expect(pos == state_.size(), "target position must match committed state");
    Expect(pos >= prompt_.size(), "target position must follow the prompt");
    const std::size_t generated_index = pos - prompt_.size();
    state_.push_back(token_id);
    last_hidden_ = {static_cast<float>(token_id), static_cast<float>(pos)};
    if (generated_index + 1 < generated_tokens_.size()) {
      return generated_tokens_[generated_index + 1];
    }
    return eos_id_;
  }

  void SaveState(std::uint32_t valid_context) override {
    Expect(valid_context == state_.size(),
           "snapshot length must match committed target state");
    saved_state_ = state_;
    verification_active_ = true;
  }

  void RestoreState() override {
    Expect(!saved_state_.empty(), "target state must be saved before restore");
    state_ = saved_state_;
    verification_active_ = true;
    ++restore_count_;
  }

  void FinishVerification() override { verification_active_ = false; }

  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids) override {
    (void)target_layer_ids;
    hidden_capture_enabled_ = enabled;
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return prompt_hidden_;
  }

  std::span<const float> CopyLastHidden() override { return last_hidden_; }

  TokenId GetEosTokenId() const noexcept override { return eos_id_; }
  bool IsStopToken(TokenId token) const noexcept override {
    return token == eos_id_ || token == endoftext_id_;
  }

  std::string_view DecodeToken(TokenId token_id) const noexcept override {
    (void)token_id;
    return "token";
  }

  [[nodiscard]] const std::vector<TokenId>& State() const {
    Expect(!verification_active_,
           "committed target state must close its verification transaction");
    return state_;
  }

  [[nodiscard]] std::size_t RestoreCount() const noexcept {
    return restore_count_;
  }

  [[nodiscard]] bool HiddenCaptureEnabled() const noexcept {
    return hidden_capture_enabled_;
  }

private:
  std::vector<TokenId> generated_tokens_;
  TokenId eos_id_;
  TokenId endoftext_id_;
  std::vector<TokenId> prompt_;
  std::vector<float> prompt_hidden_;
  std::vector<float> last_hidden_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_state_;
  std::size_t restore_count_{0};
  bool hidden_capture_enabled_{false};
  bool verification_active_{false};
};

class HiddenAwareDraftBackend final
    : public gufo::core::speculative::TokenDraftBackend {
public:
  [[nodiscard]] std::string_view Name() const noexcept override {
    return "HiddenAwareDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const gufo::core::speculative::DraftTargetContext& context) override {
    primed_prompt_.assign(context.prompt_tokens.begin(),
                          context.prompt_tokens.end());
    primed_hidden_.assign(context.prompt_hidden_states.begin(),
                          context.prompt_hidden_states.end());
    hidden_size_ = context.hidden_size;
    first_token_ = context.first_token;
    return context.hidden_size == 2 &&
           context.prompt_hidden_states.size() ==
               context.prompt_tokens.size() * context.hidden_size;
  }

  [[nodiscard]] gufo::core::speculative::DraftProposal Propose(
      std::span<const TokenId> prompt_tokens, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    (void)prompt_tokens;
    gufo::core::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens > 0) {
      proposal.tokens.push_back(11);
    }
    return proposal;
  }

  void AcceptFeedback(std::span<const TokenId> accepted,
                      TokenId correction_token) override {
    accepted_.assign(accepted.begin(), accepted.end());
    correction_token_ = correction_token;
  }

  void UpdateTargetHidden(std::span<const float> hidden) override {
    updated_hidden_.assign(hidden.begin(), hidden.end());
  }

  [[nodiscard]] const std::vector<TokenId>& PrimedPrompt() const noexcept {
    return primed_prompt_;
  }
  [[nodiscard]] const std::vector<float>& PrimedHidden() const noexcept {
    return primed_hidden_;
  }
  [[nodiscard]] std::size_t HiddenSize() const noexcept { return hidden_size_; }
  [[nodiscard]] TokenId FirstToken() const noexcept { return first_token_; }
  [[nodiscard]] const std::vector<TokenId>& Accepted() const noexcept {
    return accepted_;
  }
  [[nodiscard]] TokenId CorrectionToken() const noexcept {
    return correction_token_;
  }
  [[nodiscard]] const std::vector<float>& UpdatedHidden() const noexcept {
    return updated_hidden_;
  }

private:
  std::vector<TokenId> primed_prompt_;
  std::vector<float> primed_hidden_;
  std::size_t hidden_size_{0};
  TokenId first_token_{0};
  std::vector<TokenId> accepted_;
  TokenId correction_token_{0};
  std::vector<float> updated_hidden_;
};

class SampledTargetExecutor
    : public gufo::core::speculative::ISpeculativeTargetExecutor {
public:
  explicit SampledTargetExecutor(std::vector<float> target_logits,
                                 bool repeat_logits = false,
                                 std::size_t candidate_count = 0)
      : target_logits_(std::move(target_logits)),
        repeat_logits_(repeat_logits),
        candidate_count_(candidate_count) {}

  void Reset() noexcept override {
    state_.clear();
    saved_state_.clear();
    last_logits_ = {0.0F, -INFINITY, -INFINITY};
  }

  TokenId ForwardPromptBatch(std::span<const TokenId> prompt_tokens) override {
    state_.assign(prompt_tokens.begin(), prompt_tokens.end());
    last_logits_ = {0.0F, -INFINITY, -INFINITY};
    return 0;
  }

  TokenId ForwardToken(TokenId token_id, std::uint32_t pos,
                       bool compute_logits) override {
    (void)compute_logits;
    Expect(pos == state_.size(), "sampled target position");
    state_.push_back(token_id);
    last_logits_ = state_.size() == 2 || repeat_logits_
                       ? target_logits_
                       : std::vector<float>{0.0F, -INFINITY, -INFINITY};
    const auto candidates =
        std::span(last_logits_)
            .first(candidate_count_ ? candidate_count_ : last_logits_.size());
    return gufo::sampling::SampleLogits(candidates, 0.0F, nullptr);
  }

  void SaveState(std::uint32_t valid_context) override {
    Expect(valid_context == state_.size(), "sampled target snapshot boundary");
    saved_state_ = state_;
  }

  void RestoreState() override { state_ = saved_state_; }

  std::span<const float> CopyLastLogits() override { return last_logits_; }

  TokenId SampleLastLogits(gufo::sampling::SamplerState& sampler) override {
    ++sample_calls_;
    return ISpeculativeTargetExecutor::SampleLastLogits(sampler);
  }
  std::size_t SampleCalls() const noexcept { return sample_calls_; }

  std::size_t VocabularySize() const noexcept override {
    return candidate_count_ ? candidate_count_ : target_logits_.size();
  }
  std::size_t StateSize() const noexcept { return state_.size(); }

  gufo::core::speculative::VerificationChunkResult ForwardVerificationChunk(
      std::span<const TokenId> tokens, std::uint32_t position,
      bool capture_hidden, bool capture_logits) override {
    verification_rows_ += tokens.size();
    ++verification_calls_;
    return ISpeculativeTargetExecutor::ForwardVerificationChunk(
        tokens, position, capture_hidden, capture_logits);
  }
  std::size_t VerificationRows() const noexcept { return verification_rows_; }
  std::size_t VerificationCalls() const noexcept { return verification_calls_; }

  gufo::core::speculative::TargetVerificationBatch ForwardVerificationBatch(
      std::span<const gufo::core::speculative::TargetVerificationItem> items)
      override {
    last_batch_size_ = items.size();
    return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
  }
  std::size_t LastBatchSize() const noexcept { return last_batch_size_; }

  TokenId GetEosTokenId() const noexcept override { return 99; }

  std::string_view DecodeToken(TokenId) const noexcept override {
    return "token";
  }

private:
  std::vector<float> target_logits_;
  bool repeat_logits_{false};
  std::size_t candidate_count_{0};
  std::size_t sample_calls_{0};
  std::size_t last_batch_size_{0};
  std::size_t verification_rows_{0};
  std::size_t verification_calls_{0};
  std::vector<float> last_logits_;
  std::vector<TokenId> state_;
  std::vector<TokenId> saved_state_;
};

class BinarySampledDraftBackend final
    : public gufo::core::speculative::TokenDraftBackend {
public:
  BinarySampledDraftBackend(float first_probability, float second_probability)
      : probabilities_{first_probability, second_probability} {}

  std::string_view Name() const noexcept override {
    return "BinarySampledDraftBackend";
  }

  gufo::core::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    gufo::core::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens > 0) {
      proposal.tokens.push_back(probabilities_[0] >= probabilities_[1] ? 1 : 2);
    }
    return proposal;
  }

  gufo::core::speculative::DraftProposal ProposeSampled(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens, float, std::uint64_t* rng_state) override {
    gufo::core::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    if (max_tokens == 0) {
      return proposal;
    }
    proposal.candidates_per_token = 2;
    proposal.candidate_ids = {1, 2};
    proposal.candidate_probabilities.assign(probabilities_.begin(),
                                            probabilities_.end());
    proposal.tokens.push_back(
        gufo::sampling::Uniform(rng_state) < probabilities_[0] ? 1 : 2);
    return proposal;
  }

  bool SupportsSampledProposals() const noexcept override { return true; }

private:
  std::array<float, 2> probabilities_;
};

class FixedSampledDraftBackend final
    : public gufo::core::speculative::TokenDraftBackend {
public:
  explicit FixedSampledDraftBackend(
      gufo::core::speculative::DraftProposal proposal)
      : proposal_(std::move(proposal)) {}
  std::string_view Name() const noexcept override {
    return "FixedSampledDraft";
  }
  gufo::core::speculative::DraftProposal Propose(std::span<const TokenId>,
                                                 std::uint32_t,
                                                 std::uint32_t) override {
    return proposal_;
  }
  gufo::core::speculative::DraftProposal ProposeSampled(
      std::span<const TokenId>, std::uint32_t, std::uint32_t, float,
      std::uint64_t*) override {
    return proposal_;
  }
  bool SupportsSampledProposals() const noexcept override { return true; }

  std::vector<gufo::core::speculative::DraftProposal> ProposeBatch(
      std::span<const gufo::core::speculative::DraftProposalRequest> requests)
      override {
    last_batch_size_ = requests.size();
    return TokenDraftBackend::ProposeBatch(requests);
  }
  std::size_t LastBatchSize() const noexcept { return last_batch_size_; }

private:
  gufo::core::speculative::DraftProposal proposal_;
  std::size_t last_batch_size_{0};
};

class PersistentDraftSnapshot final
    : public gufo::core::speculative::DraftSnapshot {
public:
  explicit PersistentDraftSnapshot(std::uint32_t marker) : marker_(marker) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::size_t PersistentPayloadBytes() const override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::size_t SerializePersistent(
      std::span<std::uint8_t> destination) const override {
    if (destination.size() != sizeof(marker_)) {
      throw std::invalid_argument(
          "persistent draft test destination size is invalid");
    }
    for (std::size_t byte = 0; byte < sizeof(marker_); ++byte) {
      destination[byte] = static_cast<std::uint8_t>(marker_ >> (byte * 8U));
    }
    return destination.size();
  }

  [[nodiscard]] std::uint32_t Marker() const noexcept { return marker_; }

private:
  std::uint32_t marker_;
};

class PersistentDraftBackend final
    : public gufo::core::speculative::TokenDraftBackend {
public:
  PersistentDraftBackend(std::vector<TokenId> target_tokens,
                         std::size_t prompt_size)
      : target_tokens_(std::move(target_tokens)), prompt_size_(prompt_size) {}

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "PersistentDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    static constexpr std::array<std::uint32_t, 1> target_layers = {7};
    return target_layers;
  }

  [[nodiscard]] gufo::core::speculative::DraftProposal Propose(
      std::span<const TokenId>, std::uint32_t current_pos,
      std::uint32_t max_tokens) override {
    Expect(current_pos >= prompt_size_, "persistent draft position");
    ++marker_;
    gufo::core::speculative::DraftProposal proposal;
    proposal.start_pos = current_pos;
    const std::size_t target_start =
        static_cast<std::size_t>(current_pos) - prompt_size_ + 1U;
    if (target_start >= target_tokens_.size()) {
      return proposal;
    }
    const std::size_t count =
        std::min<std::size_t>(max_tokens, target_tokens_.size() - target_start);
    proposal.tokens.insert(
        proposal.tokens.end(),
        target_tokens_.begin() + static_cast<std::ptrdiff_t>(target_start),
        target_tokens_.begin() +
            static_cast<std::ptrdiff_t>(target_start + count));
    return proposal;
  }

  void AcceptFeedback(std::span<const TokenId> accepted,
                      TokenId correction_token) override {
    marker_ += static_cast<std::uint32_t>(accepted.size());
    marker_ ^= correction_token;
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override {
    return sizeof(marker_);
  }

  [[nodiscard]] std::unique_ptr<gufo::core::speculative::DraftSnapshot>
  Snapshot() const override {
    return std::make_unique<PersistentDraftSnapshot>(marker_);
  }

  void RestoreSnapshot(
      const gufo::core::speculative::DraftSnapshot& snapshot) override {
    const auto* persistent =
        dynamic_cast<const PersistentDraftSnapshot*>(&snapshot);
    if (persistent == nullptr) {
      throw std::invalid_argument("persistent draft test snapshot type");
    }
    marker_ = persistent->Marker();
  }

  void RestorePersistentSnapshot(
      std::span<const std::uint8_t> payload) override {
    if (payload.size() != sizeof(marker_)) {
      throw std::invalid_argument("persistent draft test payload size");
    }
    std::uint32_t restored = 0;
    for (std::size_t byte = 0; byte < sizeof(restored); ++byte) {
      restored |= static_cast<std::uint32_t>(payload[byte]) << (byte * 8U);
    }
    marker_ = restored;
  }

  [[nodiscard]] std::uint32_t Marker() const noexcept { return marker_; }

private:
  std::vector<TokenId> target_tokens_;
  std::size_t prompt_size_;
  std::uint32_t marker_{0};
};

gufo::sampling::GenerationOptions GenerationOptions(std::size_t max_tokens) {
  gufo::sampling::GenerationOptions options;
  options.max_new_tokens = max_tokens;
  return options;
}

void TestSpeculativeDraftBackendInterface() {
  std::vector<TokenId> pool = {101, 102, 103, 104};
  MockDraftBackend backend(pool);

  Expect(backend.Name() == "MockDraftBackend", "mock backend name");

  const std::vector<TokenId> prefix = {1, 2, 3};
  const auto proposal = backend.Propose(prefix, 3, 3);
  Expect(proposal.tokens == std::vector<TokenId>({101, 102, 103}),
         "mock proposal tokens");
  Expect(proposal.start_pos == 3, "mock proposal position");

  const std::vector<TokenId> accepted = {101, 102};
  backend.AcceptFeedback(accepted, 999);
}

void TestSpeculativeStats() {
  gufo::core::speculative::SpeculativeStats stats;
  Expect(stats.AcceptanceRate() == 0.0F, "empty acceptance rate");

  stats.total_draft_tokens = 10;
  stats.total_accepted_tokens = 8;
  Expect(std::abs(stats.AcceptanceRate() - 0.80F) < 1e-5F,
         "non-empty acceptance rate");
}

void TestStopTokensFollowTargetVocabulary() {
  const std::vector<TokenId> generated{10, 151643, 248044, 248046, 11, 37, 12};
  for (const bool batched : {false, true}) {
    ScriptedTargetExecutor target(generated, 900, 37);
    auto draft = std::make_unique<MockDraftBackend>(
        std::vector<TokenId>{151643, 248044, 248046, 11, 37, 12});
    gufo::core::speculative::SpeculativeOptions policy;
    policy.use_batched_verification = batched;
    gufo::core::speculative::VerificationLoop verifier(target, std::move(draft),
                                                       policy);
    const auto output = verifier.Generate(std::array<TokenId, 3>{1, 2, 3},
                                          GenerationOptions(16));
    Expect(output == std::vector<TokenId>({10, 151643, 248044, 248046, 11}),
           "verification emits foreign EOS IDs and stops at the target's "
           "additional end-of-text token");
  }
}

void TestFullAcceptanceProducesTargetBonusToken() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12, 13}, eos_id);
  auto backend =
      std::make_unique<MockDraftBackend>(std::vector<TokenId>{11, 12});
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto output = verifier.Generate(prompt, GenerationOptions(4));

  Expect(output == std::vector<TokenId>({10, 11, 12, 13}),
         "full acceptance must emit the target bonus token");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11, 12}),
         "full acceptance target state");
  Expect(target.RestoreCount() == 0, "full acceptance must not roll back");
  Expect(!target.HiddenCaptureEnabled(),
         "plain draft backend must not capture target hidden states");
  Expect(verifier.GetStats().total_accepted_tokens == 2,
         "full acceptance statistics");
}

void TestHiddenAwareBackendReceivesCommittedTargetState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12}, eos_id);
  auto backend = std::make_unique<HiddenAwareDraftBackend>();
  auto* backend_view = backend.get();
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto output = verifier.Generate(prompt, GenerationOptions(3));

  Expect(output == std::vector<TokenId>({10, 11, 12}),
         "hidden-aware output must match greedy target");
  Expect(target.HiddenCaptureEnabled(),
         "hidden-aware backend enables target capture");
  Expect(backend_view->PrimedPrompt() == prompt,
         "hidden-aware backend receives prompt tokens");
  Expect(backend_view->PrimedHidden() ==
             std::vector<float>({1.0F, -1.0F, 2.0F, -2.0F, 3.0F, -3.0F}),
         "hidden-aware backend receives all prompt hidden states");
  Expect(backend_view->HiddenSize() == 2,
         "hidden-aware backend receives hidden width");
  Expect(backend_view->FirstToken() == 10,
         "hidden-aware backend receives first target token");
  Expect(backend_view->Accepted() == std::vector<TokenId>({11}),
         "hidden-aware backend receives accepted draft");
  Expect(backend_view->CorrectionToken() == 12,
         "hidden-aware backend receives target correction");
  Expect(backend_view->UpdatedHidden() == std::vector<float>({11.0F, 4.0F}),
         "hidden-aware backend receives latest committed target hidden");
}

void TestRetainedPrefixAdvanceUpdatesTargetAndDraftState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend = std::make_unique<HiddenAwareDraftBackend>();
  auto* backend_view = backend.get();
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  Expect(verifier.Prime(prompt) == 10,
         "retained-prefix test primes the target frontier");
  const auto next = verifier.AdvanceCommittedToken(42, 3);

  Expect(next == 11, "retained-prefix advance returns the next target token");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 42}),
         "retained-prefix advance commits the supplied suffix token");
  Expect(backend_view->UpdatedHidden() == std::vector<float>({42.0F, 3.0F}),
         "retained-prefix advance updates DFlash target features");
}

void TestPreparedProviderRows() {
  using namespace gufo::core::speculative;
  struct Provider {
    bool ready{};
    std::optional<std::span<std::size_t>> ProposeBatch(
        std::span<std::size_t> requests) {
      if (!ready)
        return std::nullopt;
      requests.back() = 3;
      return requests;
    }
    std::size_t VerificationRows(std::size_t, std::size_t count) const {
      return count;
    }
  } provider;
  std::array<std::size_t, 3> lanes{1, 0, 0};
  int forwards = 0;
  auto target = [&](auto prepared, const PreparedBatchRows& rows) {
    ++forwards;
    Expect(prepared.data() == lanes.data() && rows.Total() == 4 &&
               rows.First(0) == 0 && rows.Count(0) == 1 && rows.First(1) == 1 &&
               rows.Count(1) == 0 && rows.First(2) == 1 && rows.Count(2) == 3,
           "native target receives post-proposal lanes and their row ranges");
    const std::array<TokenId, 2> draft{40, 41};
    std::array<TokenId, 4> input{};
    rows.BindInputs<TokenId>(0, 20, {}, input);
    rows.BindInputs<TokenId>(1, 30, {}, input);
    rows.BindInputs<TokenId>(2, 39, draft, input);
    Expect(input == std::array<TokenId, 4>{20, 39, 40, 41},
           "target inputs preserve retained proposals and skip retired lanes");
    std::uint64_t rng = 4123;
    std::array<std::uint64_t, 4> boundaries{};
    StageUniforms(rng, boundaries, [&](std::size_t row, double draw) {
      Expect(boundaries[row] == rng && draw == gufo::sampling::Uniform(&rng),
             "tentative uniforms match sequential sampler draws");
    });
    Expect(boundaries.back() == rng, "final draw boundary is publishable");
    return false;
  };
  Expect(!VerificationLoop::RunPreparedBatch(provider, lanes, target) &&
             forwards == 0,
         "failed proposal reached target");
  provider.ready = true;
  Expect(!VerificationLoop::RunPreparedBatch(provider, lanes, target) &&
             forwards == 1,
         "native target failure must propagate");
}

void TestGreedyGenerationMatchesAutoregression() {
  const std::vector<TokenId> prompt{1, 2}, sequence{3, 4, 5, 6, 7};
  ScriptedTargetExecutor ar(sequence, 99);
  std::vector<TokenId> expected;
  auto token = ar.ForwardPromptBatch(prompt);
  while (!ar.IsStopToken(token)) {
    expected.push_back(token);
    token = ar.ForwardToken(
        token, static_cast<std::uint32_t>(ar.State().size()), true);
  }
  for (bool batched : {false, true}) {
    ScriptedTargetExecutor target(sequence, 99);
    auto draft =
        std::make_unique<MockDraftBackend>(std::vector<TokenId>{4, 20});
    gufo::core::speculative::VerificationLoop verifier(
        target, std::move(draft), {.use_batched_verification = batched});
    Expect(verifier.Generate(prompt, GenerationOptions(10)) == expected,
           "partially rejected greedy drafts must reproduce AR through EOS");
  }
}

// Bind the production proposal programs to CPU rows. DFlash selects a block in
// one head and MTP feeds its selected row back into the next pass. The target
// uses a separate AR token sequence.
class CpuPass {
  using List = gufo::core::plan::LaunchList;
  using Op = gufo::core::plan::BoundLaunch;
  struct Frame {
    std::map<std::string_view, TokenId> slots;
    std::vector<TokenId> selected;
    unsigned count, rows_per_head, wrong_at;
    static bool Transfer(void* raw, const Op& op) {
      auto& f = *static_cast<Frame*>(raw);
      const auto value =
          op.reads.empty() ? 0U : f.slots.at(op.reads.front().slot);
      for (auto out : op.writes)
        f.slots[out.slot] = value;
      return true;
    }
    static bool Select(void* raw, const Op& op) {
      auto& f = *static_cast<Frame*>(raw);
      const auto value = f.slots.at(op.reads.front().slot);
      for (unsigned row = 0;
           row < f.rows_per_head && f.selected.size() < f.count; ++row) {
        const auto predicted = value + f.selected.size() + 1;
        f.selected.push_back(f.selected.size() == f.wrong_at ? 42 : predicted);
      }
      return true;
    }
  };
  std::vector<Op> plan_;
  std::string_view input_;
  unsigned width_, wrong_at_;

public:
  CpuPass(List list, std::string_view selection, unsigned width,
          unsigned wrong_at)
      : input_(list.inputs.front().slot), width_(width), wrong_at_(wrong_at) {
    gufo::core::plan::KernelTable cpu;
    for (const auto& op : list.launches)
      cpu[op.kernel] = op.kernel == selection ? Frame::Select : Frame::Transfer;
    plan_ = gufo::core::plan::BuildPlan(std::move(list), cpu);
  }
  std::vector<TokenId> Run(TokenId anchor, unsigned count,
                           unsigned depth = 0) const {
    Frame frame{{{input_, anchor}},
                {},
                count,
                width_,
                depth <= wrong_at_ ? wrong_at_ - depth : UINT32_MAX};
    Expect(gufo::core::plan::ExecutePlan(plan_, &frame) &&
               frame.selected.size() == count,
           "proposal plan produced wrong number of rows");
    return frame.selected;
  }
};

namespace spec = gufo::core::speculative;
namespace m = gufo::models;
class CpuDFlash final : public m::qwen::DFlashDraftProvider<CpuDFlash> {
public:
  struct {
    unsigned max_context = 64;
  } config_;
  gufo::speculative::BlockAcceptance controller_{spec::WidthMode::kFixed, 3};
  explicit CpuDFlash(unsigned wrong)
      : pass_(m::qwen::DFlashProposal(2), "select", 3, wrong) {}
  std::string_view Name() const noexcept override { return "CPU block"; }
  void PrepareProposal(const spec::DraftProposalRequest& r) {
    Expect(!r.tokens.empty(), "missing anchor");
  }
  std::optional<spec::DraftProposal> TryLookup(std::span<const TokenId>,
                                               unsigned, unsigned, bool) {
    return std::nullopt;
  }
  void ReadProposal(const spec::DraftProposalRequest& r, unsigned n,
                    std::span<const float> draws, spec::DraftProposal& out) {
    Expect(draws.empty(), "greedy drew RNG");
    out.tokens = pass_.Run(r.tokens.back(), n);
  }

private:
  CpuPass pass_;
};

struct NativeLane {
  std::vector<TokenId> chain;
  unsigned width = 4;
};
struct CpuSession {
  gufo::speculative::PromptLookup<> lookup_;
  m::qwen4exp::MtpLengthController draft_length_{m::qwen4exp::kDefaultMtpCosts,
                                                 3};
  int draft_token_{};
  bool valid_{true};
  unsigned device_position{};
  struct Device {
    unsigned MtpPosition(unsigned position) { return position; }
    void MtpRewind(unsigned& position, unsigned kept) { position = kept; }
  } device;
  struct Model {
    Device* executor_;
  } model{&device};
  Model* model_ = &model;
  unsigned* session_ = &device_position;
};
struct MtpRequest : NativeLane {
  CpuSession* session;
  gufo::sampling::SamplerState* sampler;
};
struct CpuMtp {
  explicit CpuMtp(unsigned wrong)
      : pass(m::qwen4exp::MtpProposalPlan(2), "head", 1, wrong) {}
  using Boundary = m::qwen4exp::MtpDraftBoundary;
  static Boundary SaveBoundary(const MtpRequest& r) {
    auto& s = *r.session;
    return {r.sampler->SaveDrawState(),
            s.draft_length_,
            s.model_->executor_->MtpPosition(*s.session_),
            {s.lookup_.Save(), s.draft_token_}};
  }
  static void RestoreBoundary(const MtpRequest& r, const Boundary& b) {
    auto& s = *r.session;
    r.sampler->RestoreDrawState(b.draws);
    s.lookup_.Restore(b.extra.lookup);
    s.draft_length_ = b.history;
    s.model_->executor_->MtpRewind(*s.session_, b.position);
    s.draft_token_ = b.extra.token;
    s.valid_ = true;
  }
  NativeLane* Propose(const MtpRequest& r) {
    lane = r;
    (void)r.session->lookup_.Step(lane.chain.size());
    auto head = [&] {
      r.session->draft_token_ =
          pass.Run(lane.chain.back(), 1, lane.chain.size() - 1).front();
      ++r.session->device_position;
      return true;
    };
    head();
    return spec::ProposeMtpChain(
               lane, [] { return std::pair{true, true}; },
               [&] { lane.chain.push_back(r.session->draft_token_); },
               [] { return false; }, [] { return false; }, head)
               ? &lane
               : nullptr;
  }
  CpuPass pass;
  NativeLane lane;
};
// A batched greedy draft chain runs every lane's heads and bodies for the
// full width on the device, then replays each lane's stop and copy checks on
// the host (Session::ProposalWork::ProposeBatch). The replay must give the
// chains, widths and copies the per-depth round loop gives when it reads
// each depth's tokens between rounds.
void TestDeviceDraftChainReplay() {
  struct Lane {
    std::vector<TokenId> chain;
    std::size_t width{};
    std::uint32_t lookup{};
  };
  constexpr TokenId kStop = 99;
  // A copy source: chain ends in 7 -> copy {8, 9} capped at the width.
  const auto lookup = [](Lane& lane) {
    if (lane.chain.back() != 7)
      return false;
    for (const TokenId t : {8, 9})
      if (lane.chain.size() < lane.width) {
        lane.chain.push_back(t);
        ++lane.lookup;
      }
    lane.width = lane.chain.size();
    return true;
  };
  for (std::size_t width = 2; width <= 8; ++width) {
    for (unsigned pattern = 0; pattern < 64; ++pattern) {
      constexpr std::size_t n = 4;
      const std::size_t depth = width - 1;
      // Depth-major tokens as MtpGreedyChain returns them; a lane keeps
      // drafting past its stop on the device, so later tokens are noise.
      std::vector<TokenId> grid(depth * n);
      for (std::size_t k = 0; k < grid.size(); ++k) {
        const auto v = (pattern * 7 + k * 13) % 23;
        grid[k] = v == 0 ? kStop : v == 1 ? 7 : static_cast<TokenId>(10 + v);
      }
      std::vector<Lane> rounds(n), replay(n);
      for (std::size_t j = 0; j < n; ++j)
        rounds[j] = replay[j] = {{static_cast<TokenId>(j)}, width, 0};
      // The per-depth loop: each round reads the next depth only for the
      // lanes still drafting.
      std::vector<std::size_t> next(n, 0);
      for (;;) {
        bool any = false;
        for (std::size_t j = 0; j < n; ++j) {
          auto& lane = rounds[j];
          if (lane.chain.size() >= lane.width)
            continue;
          any = true;
          lane.chain.push_back(grid[next[j]++ * n + j]);
          if (lane.chain.back() == kStop) {
            lane.width = lane.chain.size();
            continue;
          }
          (void)lookup(lane);
        }
        if (!any)
          break;
      }
      for (std::size_t j = 0; j < n; ++j) {
        auto& lane = replay[j];
        std::size_t d = 0;
        Expect(spec::ProposeMtpChain(
                   lane, [] { return std::pair{true, true}; },
                   [&] { lane.chain.push_back(grid[d * n + j]); },
                   [&] { return lane.chain.back() == kStop; },
                   [&] { return lookup(lane); },
                   [&] {
                     ++d;
                     return true;
                   }),
               "device chain replay failed");
        Expect(lane.chain == rounds[j].chain && lane.width == rounds[j].width &&
                   lane.lookup == rounds[j].lookup && d < depth,
               "device chain replay differs from the per-depth rounds");
      }
    }
  }
}

// A shared verification readback places each lane's compact candidates at
// rows numbered from zero per call. After a failed shared read, every lane
// that passes must get its rows from one final shared call, never from its
// lone retry, or two lanes would view the same rows.
void TestReadLanesKeepsOneCandidateRowsPerLane() {
  struct Item {
    int id;
    bool bad;
    const int** view;
  };
  std::vector<int> rows(8, -1);
  unsigned calls = 0;
  const auto read = [&](std::span<const Item> items, std::string* error) {
    ++calls;
    for (const auto& item : items)
      if (item.bad) {
        *error = "lane " + std::to_string(item.id);
        return false;
      }
    if (items.size() == 1 && items.front().id == 9)
      throw std::runtime_error("thrown");
    std::size_t kept = 0;
    for (const auto& item : items) {
      rows[kept] = item.id;
      *item.view = &rows[kept++];
    }
    return true;
  };
  for (const bool thrown : {false, true}) {
    const int* a = nullptr;
    const int* b = nullptr;
    const int* c = nullptr;
    const int* d = nullptr;
    std::vector<Item> lanes{{1, false, &a},
                            {2, true, &b},
                            {3, false, &c},
                            {thrown ? 9 : 4, false, &d}};
    std::vector<std::string> errors(lanes.size());
    calls = 0;
    m::qwen4exp::ReadLanes(std::span<const Item>(lanes), read,
                           std::span(errors));
    Expect(errors[0].empty() && errors[1] == "lane 2" && errors[2].empty(),
           "ReadLanes failed a passing lane or lost a lane's own error");
    Expect(a != nullptr && *a == 1 && c != nullptr && *c == 3,
           "ReadLanes left a lane viewing another lane's candidates");
    if (thrown)
      Expect(errors[3] == "thrown", "ReadLanes lost a thrown lane error");
    else
      Expect(errors[3].empty() && *d == 4,
             "ReadLanes left a lane viewing another lane's candidates");
    Expect(calls == 1 + lanes.size() + 1, "ReadLanes call count");
  }
}

void TestPlannedGreedyProviders() {
  using Loop = spec::VerificationLoop;
  const std::vector<TokenId> prompt{1, 2}, generated{3, 4, 5, 6, 7, 8, 9};
  ScriptedTargetExecutor ar(generated, 99);
  std::vector<TokenId> expected;
  for (auto t = ar.ForwardPromptBatch(prompt); !ar.IsStopToken(t);
       t = ar.ForwardToken(t, ar.State().size(), true))
    expected.push_back(t);
  for (auto wrong : {0U, 1U, 99U}) {
    ScriptedTargetExecutor block(generated, 99);
    Loop loop(block, std::make_unique<CpuDFlash>(wrong),
              {.enable_adaptive_draft_length = false,
               .use_batched_verification = true});
    Expect(loop.Generate(prompt, GenerationOptions(20)) == expected &&
               loop.GetStats().total_draft_tokens,
           "DFlash block differs from AR");
    auto run = [&](auto& provider, auto& request) {
      ScriptedTargetExecutor target(generated, 99);
      std::vector<TokenId> out;
      auto anchor = target.ForwardPromptBatch(prompt);
      while (!target.IsStopToken(anchor)) {
        request.chain = {anchor};
        const auto base = target.State().size();
        auto verify = [&](const auto& proposal) {
          target.SaveState(base);
          std::vector<TokenId> rows;
          for (auto t : proposal.chain)
            rows.push_back(target.ForwardToken(t, base + rows.size(), true));
          return Loop::CommitPrefix(
              [&] {
                return Loop::ResolvePrepared(
                           std::span<const TokenId>(proposal.chain).subspan(1),
                           [&](auto i, auto) {
                             return Loop::TargetRow{rows[i]};
                           },
                           [](auto, auto) {})
                    .CommittedInputs();
              },
              [&](auto keep) {
                target.RestoreState();
                for (unsigned i = 0; i < keep; ++i)
                  target.ForwardToken(proposal.chain[i], base + i, true);
                target.FinishVerification();
                return true;
              },
              [&](auto keep) {
                out.insert(out.end(), proposal.chain.begin(),
                           proposal.chain.begin() + keep);
                anchor = rows[keep - 1];
                return true;
              });
        };
        Expect(
            Loop::RunPrepared(provider, request, verify, [] { return false; }),
            "native verification failed");
      }
      Expect(out == expected, "native provider greedy output differs from AR");
    };
    gufo::sampling::SamplerState sampler;
    CpuSession session;
    MtpRequest mtp;
    mtp.session = &session;
    mtp.sampler = &sampler;
    mtp.chain = {3};
    spec::MtpDraftProvider<MtpRequest, NativeLane, CpuMtp> mtp_provider(wrong);
    const auto rng = sampler.rng_state();
    Expect(!Loop::RunPrepared(
               mtp_provider, mtp,
               [&](auto&) {
                 (void)sampler.Uniform();
                 return false;
               },
               [] { return true; }) &&
               session.device_position == 0 && session.draft_token_ == 0 &&
               sampler.rng_state() == rng &&
               session.lookup_.Save().request_start == session.lookup_.kNoState,
           "MTP rollback lost its saved boundary");
    run(mtp_provider, mtp);
  }
}

void TestSerialDeviceFrontier() {
  class ScalarTarget final : public SampledTargetExecutor {
  public:
    using SampledTargetExecutor::SampledTargetExecutor;
    bool SupportsDeviceResidentSampling() const noexcept override {
      return true;
    }
    std::span<const float> CopyVerificationLogits(std::size_t) override {
      throw std::logic_error("a scalar step cannot read a batched logit row");
    }
  };
  using namespace gufo::core::speculative;
  const std::vector<float> logits{0.F, 4.F, -2.F};
  ScalarTarget target(logits, true);
  VerificationLoop verifier(
      target, std::make_unique<MockDraftBackend>(std::vector<TokenId>{2}),
      {.use_batched_verification = false, .retain_frontier_logits = true});
  const std::vector<TokenId> prompt{0};
  const auto current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{0, current};
  gufo::sampling::SamplingConfig cfg;
  cfg.logprobs = 1;
  gufo::sampling::SamplerState sampler(cfg, sequence);
  const auto step = verifier.VerifyStep(sequence, 1, current, 99, 2, sampler);
  Expect(step.next_token_logits == logits && step.logprobs.size() == 1 &&
             step.logprobs.front().selected.token == 1,
         "scalar frontier and logprob use the current row");
}

void TestNativeCommitPhases() {
  using Loop = gufo::core::speculative::VerificationLoop;
  std::array<std::size_t, 4> keeps{};
  std::vector<int> trace;
  Loop::CommitBatch(
      keeps,
      [](auto visit) {
        for (unsigned i = 0; i < 4; ++i)
          visit(i);
      },
      [&](std::size_t i) {
        trace.push_back(i);
        if (i == 1)
          throw std::runtime_error("lane failed");
        return i == 2 ? 0U : 2U;
      },
      [&](std::span<const std::size_t> lanes,
          std::span<const std::size_t> lengths) {
        Expect(lanes.size() == 2 && lanes[0] == 0 && lanes[1] == 3 &&
                   lengths[0] == 2 && lengths[1] == 2,
               "one target commit receives only live lanes");
        trace.push_back(10);
      },
      [&](std::size_t i, std::size_t k) {
        Loop::CommitDraft(
            k, [&] { trace.push_back(20 + i); },
            [&](auto count) {
              trace.push_back(30 + i);
              return count == 2;
            },
            [&](auto) {
              trace.push_back(40 + i);
              return true;
            });
      },
      [&](std::size_t i, std::exception_ptr) { trace.push_back(50 + i); });
  Expect(
      trace == std::vector<int>({0, 1, 51, 2, 3, 10, 20, 30, 40, 23, 33, 43}),
      "target retain, draft rewind/replay and publish order");
}

void TestPartialRejectionRestoresAndReplaysState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11, 12}, eos_id);
  auto backend =
      std::make_unique<MockDraftBackend>(std::vector<TokenId>{11, 99});
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{1, 2, 3, current};
  const auto step = verifier.VerifyStep(sequence, 3, current, eos_id, 3);

  Expect(step.emitted_tokens == std::vector<TokenId>({11, 12}) &&
             step.accepted_count == 1 && step.draft_count == 2,
         "partial rejection must match greedy output");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}),
         "partial rejection target state");
  Expect(target.RestoreCount() == 1, "partial rejection must restore once");
}

void TestImmediateRejectionRestoresGreedyState() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend =
      std::make_unique<MockDraftBackend>(std::vector<TokenId>{99, 98});
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};

  const auto current = verifier.Prime(prompt);
  std::vector<TokenId> sequence{1, 2, 3, current};
  const auto step = verifier.VerifyStep(sequence, 3, current, eos_id, 3);

  Expect(step.emitted_tokens == std::vector<TokenId>({11}) &&
             step.accepted_count == 0 && step.draft_count == 2,
         "immediate rejection must match greedy output");
  Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10}),
         "immediate rejection target state");
  Expect(target.RestoreCount() == 1, "immediate rejection must restore once");
}

void TestFirstPrefillTokenHonorsBudgetAndCallback() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({10, 11}, eos_id);
  auto backend = std::make_unique<MockDraftBackend>(std::vector<TokenId>{11});
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};
  std::vector<TokenId> callback_tokens;

  const auto output = verifier.Generate(
      prompt, GenerationOptions(1), [&](TokenId token, std::string_view piece) {
        callback_tokens.push_back(token);
        Expect(piece == "token", "callback decoded token");
        return true;
      });

  Expect(output == std::vector<TokenId>({10}), "one-token output budget");
  Expect(callback_tokens == output, "first token callback");
  Expect(target.State() == prompt,
         "first token remains uncommitted until the next decode step");
}

void TestFirstPrefillEosIsNotEmitted() {
  constexpr TokenId eos_id = 900;
  ScriptedTargetExecutor target({eos_id}, eos_id);
  auto backend = std::make_unique<MockDraftBackend>(std::vector<TokenId>{1});
  gufo::core::speculative::VerificationLoop verifier(target,
                                                     std::move(backend));
  const std::vector<TokenId> prompt = {1, 2, 3};
  std::size_t callback_count = 0;

  const auto output = verifier.Generate(prompt, GenerationOptions(4),
                                        [&](TokenId, std::string_view) {
                                          ++callback_count;
                                          return true;
                                        });

  Expect(output.empty(), "prefill EOS must not be emitted");
  Expect(callback_count == 0, "prefill EOS callback");
  Expect(target.State() == prompt, "prefill EOS target state");
}

void TestFirstTokenUsesTargetSampler() {
  SampledTargetExecutor target({0.0F, -INFINITY, -INFINITY});
  gufo::core::speculative::VerificationLoop verifier(target, nullptr);
  auto options = GenerationOptions(1);
  options.sampling.temperature = 0.8F;
  options.sampling.seed = 73;
  const std::vector<TokenId> prompt{1};
  const auto output = verifier.Generate(prompt, options);
  Expect(output == std::vector<TokenId>{0} && target.SampleCalls() == 1,
         "speculative prefill delegates to the same sampler as target decode");
}

void TestSampledSpeculationMatchesTargetDistribution() {
  constexpr std::size_t trials = 4096;
  constexpr double expected_second_probability = 0.75;
  std::size_t second_token_count = 0;
  std::size_t drafted_count = 0;

  for (std::uint64_t seed = 1; seed <= trials; ++seed) {
    SampledTargetExecutor target({-INFINITY, std::log(0.25F), std::log(0.75F)});
    auto backend = std::make_unique<BinarySampledDraftBackend>(0.80F, 0.20F);
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 1;
    options.min_draft_tokens = 1;
    options.initial_draft_tokens = 1;
    options.enable_adaptive_draft_length = false;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt = {0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    std::uint64_t rng_state = seed;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 2, 1.0F, &rng_state);
    Expect(!result.emitted_tokens.empty(),
           "sampled speculation emits a target-distributed token");
    second_token_count += result.emitted_tokens.front() == 2 ? 1 : 0;
    drafted_count += result.draft_count;
  }

  const double observed = static_cast<double>(second_token_count) / trials;
  Expect(std::abs(observed - expected_second_probability) < 0.035,
         "lossless rejection sampling preserves the target distribution");
  Expect(drafted_count == trials,
         "positive-temperature verification continues to use drafts");
}

void TestFilteredSampledSpeculationMatchesTargetDistribution(
    bool top_k_one_with_floor = false) {
  constexpr std::size_t trials = 4096;
  const std::vector<float> target_logits = {-INFINITY, std::log(0.40F),
                                            std::log(0.60F)};
  gufo::sampling::SamplingConfig config;
  config.temperature = 0.8F;
  config.top_k = 2;
  config.top_p = 0.95F;
  config.min_p = 0.05F;
  config.min_keep = 1;
  config.repeat_penalty = 1.2F;
  config.repeat_last_n = 2;
  config.frequency_penalty = 0.1F;
  config.presence_penalty = 0.05F;
  if (top_k_one_with_floor) {
    config = {.temperature = 0.8F, .top_k = 1, .min_keep = 2};
  }
  Expect(config.uses_random_sampling(),
         "minimum candidate floor must preserve random sampling");

  const std::vector<TokenId> initial_sequence = {1, 0};
  const double expected_second_probability =
      gufo::sampling::BuildDistribution(target_logits, config, initial_sequence)
          .probability(2);
  std::size_t second_token_count = 0;
  std::size_t drafted_count = 0;

  for (std::uint64_t seed = 1; seed <= trials; ++seed) {
    SampledTargetExecutor target(target_logits);
    auto backend = std::make_unique<BinarySampledDraftBackend>(0.80F, 0.20F);
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 1;
    options.min_draft_tokens = 1;
    options.initial_draft_tokens = 1;
    options.enable_adaptive_draft_length = false;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt = {1};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence = {prompt.front(), current};
    config.seed = static_cast<std::int64_t>(seed);
    gufo::sampling::SamplerState sampler(config, sequence);
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 2, sampler);
    Expect(!result.emitted_tokens.empty(),
           "filtered speculation emits a target-distributed token");
    second_token_count += result.emitted_tokens.front() == 2 ? 1 : 0;
    drafted_count += result.draft_count;
  }

  const double observed = static_cast<double>(second_token_count) / trials;
  Expect(std::abs(observed - expected_second_probability) < 0.035,
         "filtered rejection sampling preserves the target distribution");
  Expect(drafted_count == trials,
         "top-k/top-p/min-p/penalty requests continue to use drafts");
}

void TestGreedyPenaltiesRetainSpeculationAndHistory() {
  for (int scenario = 0; scenario < 5; ++scenario) {
    const std::vector<float> logits = {-INFINITY, 2.0F, 1.8F};
    SampledTargetExecutor target(logits, true);
    gufo::core::speculative::DraftProposal proposal{
        .tokens = scenario == 0   ? std::vector<TokenId>{2, 1}
                  : scenario == 1 ? std::vector<TokenId>{1, 1}
                                  : std::vector<TokenId>{1, 2},
        .candidate_ids = {},
        .candidate_probabilities = {},
        .start_pos = 1,
    };
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    gufo::sampling::SamplingConfig config;
    config.seed = 73;
    config.frequency_penalty = 0.6F;
    config.repeat_last_n = 2;
    gufo::sampling::SamplerState sampler(config, sequence);
    auto reference = sampler;
    const auto initial_rng = sampler.rng_state();
    const TokenId eos = scenario == 3 ? 2 : 99;
    const std::uint32_t budget = scenario == 4 ? 1 : 3;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, eos, budget, sampler);
    const std::size_t accepted = scenario == 0 || scenario == 4   ? 0
                                 : scenario == 1 || scenario == 3 ? 1
                                                                  : 2;
    Expect(result.draft_count == (scenario == 4 ? 0 : 2),
           "greedy penalties retain drafting unless the output budget is one");
    Expect(result.accepted_count == accepted,
           "penalty-adjusted argmax determines the accepted prefix");
    Expect(result.emitted_tokens.size() == accepted + 1,
           "greedy penalties emit accepted tokens and one correction");
    for (const auto token : result.emitted_tokens) {
      Expect(token == reference.Sample(logits),
             "every penalized speculative token equals sequential AR");
      reference.Accept(token);
    }
    Expect(result.hit_eos == (scenario == 3),
           "penalized verification stops at EOS");
    Expect(target.StateSize() == 2 + accepted,
           "rejected tokens and EOS are not committed to target state");
    Expect(sampler.rng_state() == initial_rng,
           "greedy penalized verification consumes no random draws");
    Expect(std::ranges::equal(sampler.history(), sequence),
           "tentative history is committed only by the caller");
  }
}

void TestGreedyReasoningBudgetForcesEndThroughVerification() {
  // Token 2 stands for </think>. The target never predicts it and the draft
  // never proposes it, so only the sampler's forced end can emit it.
  for (const std::size_t reasoning_budget : {0U, 1U, 2U, 5U}) {
    const std::vector<float> logits = {-INFINITY, 2.0F, 1.8F};
    SampledTargetExecutor target(logits, true);
    gufo::core::speculative::DraftProposal proposal{
        .tokens = {1, 1},
        .candidate_ids = {},
        .candidate_probabilities = {},
        .start_pos = 1,
    };
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const TokenId current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    gufo::sampling::SamplingConfig config;
    auto budget = std::make_shared<gufo::sampling::ReasoningBudget>();
    budget->tokens = reasoning_budget;
    budget->forced = {2};
    budget->ends = {2};
    config.reasoning_budget = budget;
    gufo::sampling::SamplerState sampler(config);
    auto reference = sampler;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 99, 3, sampler);
    Expect(result.draft_count == 2, "a greedy reasoning budget keeps drafting");
    Expect(!result.emitted_tokens.empty(),
           "budgeted verification emits at least one token");
    for (const auto token : result.emitted_tokens) {
      Expect(token == reference.Sample(logits),
             "every budgeted speculative token equals sequential AR");
      reference.Accept(token);
    }
    const bool forced = reasoning_budget < 3;
    Expect(forced == (result.emitted_tokens.back() == 2),
           "the reasoning end is emitted exactly when the budget is reached");
  }
}

void TestMalformedProposalDoesNotAdvanceTarget() {
  for (int kind = 0; kind < 7; ++kind) {
    SampledTargetExecutor target({-INFINITY, std::log(0.25F), std::log(0.75F)});
    gufo::core::speculative::DraftProposal proposal{
        .tokens = {1, 2},
        .candidate_ids = {1, 2, 1, 2},
        .candidate_probabilities = {0.8F, 0.2F, 0.8F, 0.2F},
        .candidates_per_token = 2,
        .start_pos = 1,
    };
    // Corrupt the second row: validation must happen even when verification
    // could reject the first token and never consume this row.
    switch (kind) {
      case 0:
        proposal.candidate_ids[2] = 2;
        break;
      case 1:
        proposal.candidate_ids[2] = 3;
        break;
      case 2:
        proposal.candidate_probabilities[2] = NAN;
        break;
      case 3:
        proposal.candidate_probabilities[2] = 0.799F;
        break;
      case 4:
        proposal.candidate_probabilities[2] = 1.0F;
        proposal.candidate_probabilities[3] = 0.0F;
        break;
      case 5:
        proposal.start_pos = 2;
        break;
      case 6:
        proposal.candidate_ids.pop_back();
        break;
    }
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = 2;
    options.initial_draft_tokens = 2;
    options.enable_adaptive_draft_length = false;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::make_unique<FixedSampledDraftBackend>(std::move(proposal)),
        options);
    const std::vector<TokenId> prompt{0};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    std::uint64_t rng = 42;
    bool rejected = false;
    try {
      (void)verifier.VerifyStep(sequence, 1, current, 99, 3, 1.0F, &rng);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    Expect(rejected && target.StateSize() == prompt.size(),
           "malformed sparse proposal must fail before target execution");
  }
}

void TestStopAndBudgetKeepExactFrontier() {
  for (const bool batched : {false, true}) {
    ScriptedTargetExecutor target({10, 11, 900, 12}, 900);
    auto backend =
        std::make_unique<MockDraftBackend>(std::vector<TokenId>{11, 900, 12});
    gufo::core::speculative::SpeculativeOptions options;
    options.use_batched_verification = batched;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::move(backend), options);
    const std::vector<TokenId> prompt{1, 2, 3};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{1, 2, 3, current};
    const auto result = verifier.VerifyStep(sequence, 3, current, 900, 4);
    Expect(result.emitted_tokens == std::vector<TokenId>({11, 900}) &&
               result.next_token == 900 && result.hit_eos,
           "greedy speculation must end at the first stop token");
    Expect(target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}),
           "a stop token and its suffix must remain uncommitted");
  }
  {
    SampledTargetExecutor target({-INFINITY, -INFINITY, 0});
    gufo::core::speculative::DraftProposal proposal{
        .tokens = {2, 1},
        .candidate_ids = {2, 1, 1, 2},
        .candidate_probabilities = {1, 0, 1, 0},
        .candidates_per_token = 2,
        .start_pos = 1,
    };
    gufo::core::speculative::SpeculativeOptions options;
    options.max_draft_tokens = options.initial_draft_tokens = 2;
    gufo::core::speculative::VerificationLoop verifier(
        target, std::make_unique<FixedSampledDraftBackend>(proposal), options);
    const std::vector<TokenId> prompt{0};
    const auto current = verifier.Prime(prompt);
    std::vector<TokenId> sequence{0, current};
    std::uint64_t rng = 42;
    const auto result =
        verifier.VerifyStep(sequence, 1, current, 2, 3, 1.0F, &rng);
    Expect(result.emitted_tokens == std::vector<TokenId>({2}) &&
               result.next_token == 2 && result.hit_eos &&
               target.StateSize() == 2,
           "sampled speculation must stop before committing EOS or its suffix");
  }
  {
    ScriptedTargetExecutor target({10, 11, 12, 13, 14}, 900);
    auto backend =
        std::make_unique<MockDraftBackend>(std::vector<TokenId>{11, 12, 13});
    gufo::core::speculative::VerificationLoop verifier(target,
                                                       std::move(backend));
    const std::vector<TokenId> prompt{1, 2, 3};
    const auto output = verifier.Generate(prompt, GenerationOptions(2));
    Expect(output == std::vector<TokenId>({10, 11}) &&
               target.State() == std::vector<TokenId>({1, 2, 3, 10}),
           "greedy generation must not commit beyond its output budget");
  }
}

void TestConcurrentTargetOnlySteps() {
  using namespace gufo::core::speculative;
  struct Observation {
    std::vector<TokenId> emitted;
    TokenId next;
    std::vector<float> logits;
    bool eos;
    std::uint64_t rng;
    std::size_t target_size;
    std::array<std::size_t, 4> counters;
    bool operator==(const Observation&) const = default;
  };
  for (int scenario = 0; scenario < 4; ++scenario) {
    const auto run = [&](bool batched) {
      std::vector<std::unique_ptr<SampledTargetExecutor>> targets;
      std::vector<std::unique_ptr<VerificationLoop>> verifiers;
      std::vector<gufo::sampling::SamplerState> samplers;
      samplers.reserve(3);
      std::vector<TokenId> sequence{0, 0};
      std::vector<VerificationLoop::StepRequest> requests;
      const FixedSampledDraftBackend* proposal_coordinator = nullptr;
      SpeculativeOptions options;
      options.max_draft_tokens = 2;
      options.initial_draft_tokens = 2;
      options.enable_adaptive_draft_length = false;
      options.use_batched_verification = true;
      options.retain_frontier_logits = true;
      for (std::size_t index = 0; index < 3; ++index) {
        targets.push_back(std::make_unique<SampledTargetExecutor>(
            std::vector<float>{-INFINITY, 0.4F, 0.2F}, true));
        std::unique_ptr<TokenDraftBackend> draft;
        if (index == 1) {
          DraftProposal empty;
          empty.start_pos = 1;
          auto fixed =
              std::make_unique<FixedSampledDraftBackend>(std::move(empty));
          proposal_coordinator = fixed.get();
          draft = std::move(fixed);
        } else {
          draft = std::make_unique<BinarySampledDraftBackend>(0.8F, 0.2F);
        }
        verifiers.push_back(std::make_unique<VerificationLoop>(
            *targets.back(), std::move(draft), options));
        Expect(verifiers.back()->Prime(std::span(sequence).first(1)) == 0,
               "concurrent target-only prime");
        gufo::sampling::SamplingConfig config;
        config.seed = static_cast<std::int64_t>(73 + index);
        if (scenario == 1 || scenario == 2) {
          config.frequency_penalty = 0.6F;
          config.repeat_penalty = 1.1F;
          config.repeat_last_n = 2;
        }
        if (scenario == 2) {
          config.temperature = 0.8F;
          config.top_k = 2;
          config.top_p = 0.95F;
          config.min_p = 0.1F;
        }
        samplers.emplace_back(config, sequence);
        requests.push_back({*verifiers.back(), sequence, 1, 0,
                            scenario == 3 ? 1U : 99U, index == 0 ? 1U : 3U,
                            samplers.back()});
      }
      std::vector<VerificationLoop::StepResult> results;
      if (batched) {
        results = VerificationLoop::VerifyBatch(requests);
        Expect(targets.front()->LastBatchSize() == 3,
               "budget tails and empty proposals join normal verification");
        Expect(proposal_coordinator->LastBatchSize() == 2,
               "empty and sampled proposals share one independent draft batch");
      } else {
        for (const auto& request : requests) {
          results.push_back(request.verifier.VerifyStep(
              sequence, request.position, request.current_token, request.eos_id,
              request.max_emitted_tokens, request.sampler));
        }
      }
      std::vector<Observation> observations;
      for (std::size_t index = 0; index < results.size(); ++index) {
        const auto& result = results[index];
        const auto& stats = verifiers[index]->GetStats();
        Expect(std::ranges::equal(samplers[index].history(), sequence),
               "batched verification leaves committed history to its caller");
        Expect(result.accepted_count == stats.total_accepted_tokens &&
                   result.draft_count == stats.total_draft_tokens,
               "batched target-only result counters");
        observations.push_back(
            {result.emitted_tokens,
             result.next_token,
             result.next_token_logits,
             result.hit_eos,
             samplers[index].rng_state(),
             targets[index]->StateSize(),
             {stats.total_draft_tokens, stats.total_accepted_tokens,
              stats.total_verification_steps, stats.total_emitted_tokens}});
      }
      return observations;
    };
    Expect(run(true) == run(false),
           "batched tails retain isolated tokens, frontier, RNG and counters");
  }

  ScriptedTargetExecutor tail_target({10, 11, 12, 13}, 900);
  ScriptedTargetExecutor draft_target({10, 11, 12, 13}, 900);
  auto tail_backend = std::make_unique<HiddenAwareDraftBackend>();
  auto draft_backend = std::make_unique<HiddenAwareDraftBackend>();
  const auto* tail_view = tail_backend.get();
  const auto* draft_view = draft_backend.get();
  SpeculativeOptions options;
  options.use_batched_verification = true;
  VerificationLoop tail(tail_target, std::move(tail_backend), options);
  VerificationLoop draft(draft_target, std::move(draft_backend), options);
  std::vector<TokenId> sequence{1, 2, 3, 10};
  Expect(tail.Prime(std::span(sequence).first(3)) == 10 &&
             draft.Prime(std::span(sequence).first(3)) == 10,
         "hidden-aware concurrent prime");
  gufo::sampling::SamplerState tail_sampler, draft_sampler;
  const std::array<VerificationLoop::StepRequest, 2> requests{{
      {tail, sequence, 3, 10, 900, 1, tail_sampler},
      {draft, sequence, 3, 10, 900, 3, draft_sampler},
  }};
  const auto results = VerificationLoop::VerifyBatch(requests);
  Expect(
      results[0].emitted_tokens == std::vector<TokenId>{11} &&
          tail_target.State() == sequence &&
          tail_view->UpdatedHidden() == std::vector<float>({10, 3}) &&
          tail_view->Accepted().empty() && tail_view->CorrectionToken() == 0,
      "a target-only tail appends its committed hidden state without feedback");
  Expect(
      results[1].emitted_tokens == std::vector<TokenId>({11, 12}) &&
          draft_target.State() == std::vector<TokenId>({1, 2, 3, 10, 11}) &&
          draft_view->UpdatedHidden() == std::vector<float>({11, 4}) &&
          draft_view->Accepted() == std::vector<TokenId>{11} &&
          draft_view->CorrectionToken() == 12,
      "a mixed cohort retains the normal proposal's hidden state and feedback");
}

void TestConstrainedGreedyVerification() {
  using namespace gufo::core::speculative;
  using namespace gufo::sampling;
  for (const bool tool : {false, true}) {
    const std::vector<std::string> pieces{
        tool ? "<tool_call>{\"name\":\"f\",\"arguments\":{" : "{", "\"v\":1",
        tool ? "}}</tool_call>" : "}"};
    auto constraint = std::make_shared<TokenConstraint>();
    constraint->grammar = JsonConstraint::Compile(
        gufo::json::parse(
            R"({"type":"object","properties":{"v":{"type":"integer","const":1}},
                           "required":["v"],"additionalProperties":false})"),
        false);
    if (tool)
      constraint->grammar = JsonConstraint::WithTools(
          nullptr, {{"f", constraint->grammar}}, true, false);
    constraint->vocabulary = std::make_shared<ConstraintVocabulary>(
        pieces.size(), [&](std::uint32_t i) {
          return ConstraintVocabulary::Piece{pieces[i], false};
        });
    for (const auto width : {1U, 4U}) {
      for (const auto budget : {1U, 2U}) {
        for (const bool closing : {false, true}) {
          std::vector<std::unique_ptr<SampledTargetExecutor>> targets;
          std::vector<std::unique_ptr<VerificationLoop>> verifiers;
          std::vector<SamplerState> samplers;
          std::vector<VerificationLoop::StepRequest> requests;
          samplers.reserve(width);
          const std::vector<TokenId> prompt{0};
          const std::vector<TokenId> sequence{0, closing ? 1U : 0U};
          for (unsigned row = 0; row < width; ++row) {
            targets.push_back(std::make_unique<SampledTargetExecutor>(
                std::vector<float>{-20, 5, 1}, true));
            SpeculativeOptions options;
            options.use_batched_verification = true;
            verifiers.push_back(std::make_unique<VerificationLoop>(
                *targets.back(),
                std::make_unique<BinarySampledDraftBackend>(0.9F, 0.1F),
                options));
            (void)verifiers.back()->Prime(prompt);
            samplers.emplace_back(SamplingConfig{.constraint = constraint});
            samplers.back().Accept(0);
            if (closing)
              samplers.back().Accept(1);
            requests.push_back({*verifiers.back(), sequence, 1, sequence.back(),
                                99, budget, samplers.back()});
          }
          const auto results = VerificationLoop::VerifyBatch(requests);
          for (unsigned row = 0; row < width; ++row) {
            const auto expected = closing       ? std::vector<TokenId>{2}
                                  : budget == 1 ? std::vector<TokenId>{1}
                                                : std::vector<TokenId>{1, 2};
            Expect(results[row].emitted_tokens == expected,
                   "constrained verification checks both draft and bonus rows");
            Expect(results[row].accepted_count ==
                       (!closing && budget == 2 ? 1U : 0U),
                   "forbidden raw argmax must reject the draft");
            if (width == 1 && budget == 1 && !closing)
              Expect(tool ? targets[row]->SampleCalls() == 0
                          : targets[row]->SampleCalls() > 0,
                     "tools reuse legal argmaxes; closed JSON keeps its mask");
          }
        }
      }
    }
  }
}

void TestConcurrentVerificationChunks() {
  using namespace gufo::core::speculative;
  class Draft final : public TokenDraftBackend {
  public:
    explicit Draft(std::size_t accepted) : accepted_(accepted) {}
    std::string_view Name() const noexcept override { return "chunk fixture"; }
    DraftProposal Propose(std::span<const TokenId>, std::uint32_t position,
                          std::uint32_t count) override {
      const auto accepted = accepted_ == 7   ? count
                            : step_ == 0     ? 0
                            : step_ % 3 == 1 ? accepted_
                                             : count;
      ++step_;
      DraftProposal result;
      result.start_pos = position;
      for (std::size_t row = 0; row < count; ++row)
        result.tokens.push_back(row < accepted ? 1U : 2U);
      return result;
    }
    DraftProposal ProposeSampled(std::span<const TokenId> sequence,
                                 std::uint32_t position, std::uint32_t count,
                                 float, std::uint64_t* rng) override {
      auto result = Propose(sequence, position, count);
      result.candidates_per_token = 1;
      result.candidate_ids = result.tokens;
      result.candidate_probabilities.assign(result.tokens.size(), 1.0F);
      // Even discarded suffix proposals consume their original private draws.
      for (std::size_t row = 0; row < result.tokens.size(); ++row)
        (void)gufo::sampling::Uniform(rng);
      return result;
    }
    bool SupportsSampledProposals() const noexcept override { return true; }
    void AcceptFeedback(std::span<const TokenId> accepted,
                        TokenId correction) override {
      feedback.emplace_back(accepted.begin(), accepted.end());
      feedback.back().push_back(correction);
    }
    std::vector<std::vector<TokenId>> feedback;

  private:
    std::size_t accepted_;
    std::size_t step_{0};
  };
  struct Observation {
    std::vector<TokenId> tokens;
    TokenId frontier;
    std::vector<float> logits;
    bool eos;
    std::uint64_t rng;
    std::size_t state_size;
    std::array<std::size_t, 4> stats;
    std::vector<std::vector<TokenId>> feedback;
    bool operator==(const Observation&) const = default;
  };
  const auto check_width = []<std::size_t count>() {
    for (int scenario = 0; scenario < 3; ++scenario) {
      const auto run = [&](bool batched) {
        std::array<std::unique_ptr<SampledTargetExecutor>, count> targets;
        std::array<std::unique_ptr<VerificationLoop>, count> verifiers;
        std::array<const Draft*, count> drafts{};
        std::array<std::vector<TokenId>, count> sequences;
        std::vector<gufo::sampling::SamplerState> samplers;
        samplers.reserve(count);
        SpeculativeOptions options;
        options.max_draft_tokens = options.initial_draft_tokens = 7;
        options.enable_adaptive_draft_length = false;
        options.use_batched_verification = true;
        options.retain_frontier_logits = true;
        for (std::size_t index = 0; index < count; ++index) {
          targets[index] = std::make_unique<SampledTargetExecutor>(
              std::vector<float>{-INFINITY, 0.0F, -INFINITY}, true);
          auto draft =
              std::make_unique<Draft>(index + 1 == count ? 7 : index + 1);
          drafts[index] = draft.get();
          verifiers[index] = std::make_unique<VerificationLoop>(
              *targets[index], std::move(draft), options);
          sequences[index] = {0};
          sequences[index].push_back(verifiers[index]->Prime(sequences[index]));
          gufo::sampling::SamplingConfig config;
          config.seed = static_cast<std::int64_t>(83 + index);
          if (scenario != 0) {
            config.repeat_penalty = 1.1F;
            config.frequency_penalty = 0.6F;
            config.repeat_last_n = 3;
          }
          if (scenario == 2) {
            config.temperature = 0.8F;
            config.top_k = 2;
            config.top_p = 0.9F;
            config.min_p = 0.1F;
          }
          samplers.emplace_back(config, sequences[index]);
        }
        std::vector<Observation> observations;
        for (std::size_t round = 0; round < 4; ++round) {
          std::vector<VerificationLoop::StepRequest> requests;
          std::array<std::vector<TokenId>, count> history;
          for (std::size_t index = 0; index < count; ++index) {
            const auto& sequence = sequences[index];
            history[index].assign(samplers[index].history().begin(),
                                  samplers[index].history().end());
            requests.push_back(
                {*verifiers[index], sequence,
                 static_cast<std::uint32_t>(sequence.size() - 1),
                 sequence.back(), round == 3 && index == 1 ? 1U : 99U,
                 round == 3 && index == 0 ? 1U : 8U, samplers[index]});
          }
          std::vector<VerificationLoop::StepResult> results;
          if (batched) {
            results = VerificationLoop::VerifyBatch(requests);
          } else {
            for (const auto& request : requests)
              results.push_back(request.verifier.VerifyStep(
                  request.sequence, request.position, request.current_token,
                  request.eos_id, request.max_emitted_tokens, request.sampler));
          }
          for (std::size_t index = 0; index < count; ++index) {
            const auto& result = results[index];
            const auto& stats = verifiers[index]->GetStats();
            Expect(
                std::ranges::equal(samplers[index].history(), history[index]),
                "chunked verification must keep caller-owned history");
            observations.push_back(
                {result.emitted_tokens,
                 result.next_token,
                 result.next_token_logits,
                 result.hit_eos,
                 samplers[index].rng_state(),
                 targets[index]->StateSize(),
                 {stats.total_draft_tokens, stats.total_accepted_tokens,
                  stats.total_verification_steps, stats.total_emitted_tokens},
                 drafts[index]->feedback});
            for (const auto token : result.emitted_tokens) {
              sequences[index].push_back(token);
              samplers[index].Accept(token);
            }
          }
        }
        std::size_t rows = 0;
        std::size_t calls = 0;
        for (const auto& target : targets) {
          rows += target->VerificationRows();
          calls += target->VerificationCalls();
        }
        return std::tuple{observations, rows, calls,
                          targets.back()->VerificationRows(),
                          targets.back()->VerificationCalls()};
      };
      const auto [isolated, full_rows, full_calls, high_rows, high_calls] =
          run(false);
      const auto [batched, chunk_rows, chunk_calls, high_chunk_rows,
                  high_chunk_calls] = run(true);
      Expect(batched == isolated,
             "verification chunks changed tokens, frontier, RNG, state or "
             "feedback");
      if constexpr (count >= 4) {
        Expect(chunk_rows < full_rows && chunk_calls > full_calls,
               "fixture must both stop rejected suffixes and continue accepted "
               "chunks");
      }
      Expect(high_chunk_rows == high_rows && high_chunk_calls == high_calls,
             "a rejecting peer must not split a fully accepted request");
    }
  };
  check_width.template operator()<2>();
  check_width.template operator()<4>();
  check_width.template operator()<6>();
  check_width.template operator()<8>();
}

void TestPersistentVerifierSnapshotRoundTrip() {
  constexpr TokenId eos_id = 900;
  const std::vector<TokenId> prompt = {1, 2, 3};
  const std::vector<TokenId> generated = {10, 11, 12, 13, 14, 15, 16};
  ScriptedTargetExecutor source_target(generated, eos_id);
  auto source_backend =
      std::make_unique<PersistentDraftBackend>(generated, prompt.size());
  auto* source_backend_view = source_backend.get();
  gufo::core::speculative::SpeculativeOptions options;
  options.max_draft_tokens = 4;
  options.min_draft_tokens = 1;
  options.initial_draft_tokens = 2;
  options.rolling_window = 4;
  gufo::core::speculative::VerificationLoop source(
      source_target, std::move(source_backend), options);

  const auto generated_tokens = source.Generate(prompt, GenerationOptions(6));
  Expect(generated_tokens ==
             std::vector<TokenId>(generated.begin(), generated.begin() + 6),
         "persistent verifier source output");
  const auto source_stats = source.GetStats();
  const auto source_draft_length = source.GetCurrentDraftLength();
  const auto source_marker = source_backend_view->Marker();
  auto snapshot = source.Snapshot();
  std::vector<std::uint8_t> payload(snapshot->PersistentPayloadBytes());
  Expect(snapshot->SerializePersistent(payload) == payload.size(),
         "persistent verifier byte count");

  ScriptedTargetExecutor restored_target(generated, eos_id);
  auto restored_backend =
      std::make_unique<PersistentDraftBackend>(generated, prompt.size());
  auto* restored_backend_view = restored_backend.get();
  gufo::core::speculative::VerificationLoop restored(
      restored_target, std::move(restored_backend), options);

  auto corrupt = payload;
  corrupt.front() ^= 0xFFU;
  bool rejected_corruption = false;
  try {
    restored.RestorePersistentSnapshot(corrupt);
  } catch (const std::invalid_argument&) {
    rejected_corruption = true;
  }
  Expect(rejected_corruption, "persistent verifier rejects a malformed header");
  Expect(restored_backend_view->Marker() == 0,
         "malformed verifier payload does not mutate draft state");

  restored.RestorePersistentSnapshot(payload);
  const auto restored_stats = restored.GetStats();
  Expect(restored_target.HiddenCaptureEnabled(),
         "persistent verifier restore re-enables target hidden capture");
  Expect(restored_stats.total_draft_tokens == source_stats.total_draft_tokens &&
             restored_stats.total_accepted_tokens ==
                 source_stats.total_accepted_tokens &&
             restored_stats.total_verification_steps ==
                 source_stats.total_verification_steps &&
             restored_stats.total_emitted_tokens ==
                 source_stats.total_emitted_tokens,
         "persistent verifier restores exact counters");
  Expect(restored.GetCurrentDraftLength() == source_draft_length,
         "persistent verifier restores adaptive draft length");
  Expect(restored_backend_view->Marker() == source_marker,
         "persistent verifier restores provider state");

  auto restored_snapshot = restored.Snapshot();
  std::vector<std::uint8_t> restored_payload(
      restored_snapshot->PersistentPayloadBytes());
  Expect(restored_snapshot->SerializePersistent(restored_payload) ==
             restored_payload.size(),
         "restored persistent verifier byte count");
  Expect(restored_payload == payload,
         "persistent verifier round trip is byte exact");
}

}  // namespace

void TestSpeculativeLogprobs() {
  using namespace gufo::core::speculative;
  bool saw_accept = false, saw_reject = false, saw_bonus = false;
  for (const int mode : {0, 1, 2}) {
    for (const float temperature : {0.F, 0.7F}) {
      for (const unsigned budget : {1U, 3U}) {
        for (const std::int64_t seed : {3, 17, 101}) {
          const auto run = [&](bool collect) {
            SampledTargetExecutor target({-INFINITY, 0.4F, 0.2F, 10.F}, true,
                                         3);
            SpeculativeOptions options;
            options.max_draft_tokens = options.initial_draft_tokens = 2;
            options.enable_adaptive_draft_length = false;
            options.use_batched_verification = mode != 0;
            VerificationLoop verifier(
                target, std::make_unique<BinarySampledDraftBackend>(0.1F, 0.9F),
                options);
            const std::vector<TokenId> prompt{0};
            const auto current = verifier.Prime(prompt);
            const std::vector<TokenId> sequence{0, current};
            gufo::sampling::SamplingConfig config;
            config.temperature = temperature;
            config.seed = seed;
            if (collect)
              config.logprobs = 2;
            gufo::sampling::SamplerState sampler(config, sequence);
            VerificationLoop::StepRequest request{
                verifier, sequence, 1, current, 99, budget, sampler};
            VerificationLoop::StepResult result;
            if (mode == 2) {
              SampledTargetExecutor peer_target({0.F, -INFINITY, -INFINITY},
                                                true);
              VerificationLoop peer(
                  peer_target,
                  std::make_unique<BinarySampledDraftBackend>(0.1F, 0.9F),
                  options);
              const auto peer_current = peer.Prime(prompt);
              const std::vector<TokenId> peer_sequence{0, peer_current};
              gufo::sampling::SamplerState peer_sampler(config, peer_sequence);
              const std::array requests{
                  request, VerificationLoop::StepRequest{peer, peer_sequence, 1,
                                                         peer_current, 99,
                                                         budget, peer_sampler}};
              auto results = VerificationLoop::VerifyBatch(requests);
              result = std::move(results.front());
              if (collect)
                for (const auto& values : results.back().logprobs)
                  Expect(values.selected.token == 0 &&
                             values.selected.logprob == 0,
                         "concurrent target rows remain request-owned");
              Expect(target.LastBatchSize() == 2 ||
                         peer_target.LastBatchSize() == 2,
                     "logprob fixture must execute concurrent verification");
            } else {
              result = verifier.VerifyStep(sequence, 1, current, 99, budget,
                                           sampler);
            }
            if (collect) {
              saw_accept |= result.accepted_count > 0;
              saw_reject |= result.accepted_count < result.draft_count;
              saw_bonus |= result.draft_count > 0 &&
                           result.accepted_count == result.draft_count;
              Expect(result.logprobs.size() == result.emitted_tokens.size(),
                     "one logprob per accepted or replacement token");
              const double z = std::log(std::exp(double(0.4F)) +
                                        std::exp(double(0.2F)) + std::exp(10.));
              for (std::size_t i = 0; i < result.logprobs.size(); ++i) {
                const auto& value = result.logprobs[i].selected;
                Expect(value.token < 3 && result.logprobs[i].top.size() == 2 &&
                           result.logprobs[i].top[0].token == 1 &&
                           result.logprobs[i].top[1].token == 2,
                       "head padding cannot be emitted or returned as an "
                       "alternative");
                Expect(value.token == result.emitted_tokens[i],
                       "speculative metadata follows token order");
                const double expected =
                    (value.token == 1 ? double(0.4F) : double(0.2F)) - z;
                Expect(std::abs(value.logprob - expected) < 1e-12,
                       "target raw probability, not draft or residual "
                       "probability");
              }
            } else {
              Expect(result.logprobs.empty(),
                     "disabled speculative observation is empty");
            }
            return std::tuple(result.emitted_tokens, sampler.rng_state(),
                              result.accepted_count);
          };
          Expect(run(false) == run(true),
                 "logprobs preserve speculative tokens, RNG and acceptance");
        }
      }
    }
  }
  Expect(saw_accept && saw_reject && saw_bonus,
         "logprob fixtures must cover acceptance, rejection and target bonus "
         "tokens");
}

int main() {
  TestSpeculativeLogprobs();
  TestSpeculativeDraftBackendInterface();
  TestSpeculativeStats();
  TestPreparedProviderRows();
  TestGreedyGenerationMatchesAutoregression();
  TestPlannedGreedyProviders();
  TestDeviceDraftChainReplay();
  TestReadLanesKeepsOneCandidateRowsPerLane();
  TestSerialDeviceFrontier();
  TestNativeCommitPhases();
  TestStopTokensFollowTargetVocabulary();
  TestFullAcceptanceProducesTargetBonusToken();
  TestPartialRejectionRestoresAndReplaysState();
  TestImmediateRejectionRestoresGreedyState();
  TestHiddenAwareBackendReceivesCommittedTargetState();
  TestRetainedPrefixAdvanceUpdatesTargetAndDraftState();
  TestFirstPrefillTokenHonorsBudgetAndCallback();
  TestFirstPrefillEosIsNotEmitted();
  TestFirstTokenUsesTargetSampler();
  TestSampledSpeculationMatchesTargetDistribution();
  TestFilteredSampledSpeculationMatchesTargetDistribution();
  TestFilteredSampledSpeculationMatchesTargetDistribution(true);
  TestGreedyPenaltiesRetainSpeculationAndHistory();
  TestGreedyReasoningBudgetForcesEndThroughVerification();
  TestMalformedProposalDoesNotAdvanceTarget();
  TestStopAndBudgetKeepExactFrontier();
  TestConcurrentTargetOnlySteps();
  TestConstrainedGreedyVerification();
  TestConcurrentVerificationChunks();
  TestPersistentVerifierSnapshotRoundTrip();
  std::cout << "All speculative verification tests passed.\n";
  return 0;
}
