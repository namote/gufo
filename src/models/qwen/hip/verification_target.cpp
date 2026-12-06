#include "src/core/speculative/verification_loop.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/mtp.hpp"

namespace gufo::hip {
namespace {
using namespace core::speculative;
class QwenGpuSpeculativeTarget final : public ISpeculativeTargetExecutor {
public:
  explicit QwenGpuSpeculativeTarget(QwenGpuExecutor& executor)
      : executor_(executor) {}

  void Reset() noexcept override { executor_.Reset(); }

  tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens) override {
    return executor_.ForwardPromptBatch(prompt_tokens);
  }
  tokenization::TokenId ForwardPromptSuffix(
      std::span<const tokenization::TokenId> tokens, std::uint32_t position,
      bool compute_logits) override {
    return executor_.ForwardPromptBatch(tokens, position, compute_logits);
  }

  tokenization::TokenId ForwardToken(tokenization::TokenId token_id,
                                     std::uint32_t pos,
                                     bool compute_logits) override {
    return executor_.ForwardToken(token_id, pos, compute_logits);
  }

  void SaveState(std::uint32_t valid_context) override {
    executor_.SaveState(valid_context);
  }

  void RestoreState() override { executor_.RestoreState(); }

  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids) override {
    executor_.SetPromptHiddenCapture(enabled, target_layer_ids);
  }

  std::span<const float> GetPromptHiddenStates() const noexcept override {
    return executor_.GetPromptHiddenStates();
  }

  std::span<const float> CopyLastHidden() override {
    return executor_.CopyLastHidden();
  }

  std::span<const float> CopyLastLogits() override {
    return executor_.CopyLastLogits();
  }

  std::span<const float> CopyVerificationLogits(std::size_t row) override {
    return executor_.CopyVerificationLogits(row);
  }

  bool SupportsDeviceResidentSampling() const noexcept override { return true; }

  tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler) override {
    return executor_.SampleLastLogits(sampler);
  }

  tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler) override {
    return executor_.SampleVerificationLogits(row, sampler);
  }

  SampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability,
      sampling::SamplerState& sampler) override {
    return executor_.VerifySampledToken(row, draft_token, draft_candidate_ids,
                                        draft_candidate_probabilities,
                                        draft_token_probability, sampler);
  }

  VerificationChunkResult ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_hidden,
      bool capture_logits) override {
    return CaptureVerification(executor_.ForwardVerificationChunk(
                                   candidate_tokens, start_pos, capture_logits),
                               capture_hidden, capture_logits);
  }

  TargetVerificationBatch ForwardVerificationBatch(
      std::span<const TargetVerificationItem> items) override {
    if (items.size() < 2)
      return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
    std::vector<QwenGpuSpeculativeTarget*> targets;
    std::vector<QwenGpuVerificationItem> gpu_items;
    targets.reserve(items.size());
    gpu_items.reserve(items.size());
    std::size_t rows = 0;
    for (const auto& item : items) {
      auto* target = dynamic_cast<QwenGpuSpeculativeTarget*>(item.executor);
      if (target == nullptr)
        return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
      targets.push_back(target);
      gpu_items.push_back({&target->executor_, item.tokens, item.position,
                           item.capture_logits});
      rows += item.tokens.size();
    }
    if (rows > targets.front()->executor_.GetMaxPromptBatch())
      return ISpeculativeTargetExecutor::ForwardVerificationBatch(items);
    auto predictions = QwenGpuExecutor::ForwardVerificationBatch(gpu_items);
    TargetVerificationBatch result;
    result.physical_width = items.size();
    result.chunks.reserve(items.size());
    for (std::size_t index = 0; index < items.size(); ++index) {
      result.chunks.push_back(targets[index]->CaptureVerification(
          std::move(predictions[index]), items[index].capture_hidden,
          items[index].capture_logits));
    }
    return result;
  }

  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos) override {
    executor_.CommitVerificationChunk(committed_tokens, start_pos);
  }

  void FinishVerification() override { executor_.FinishVerification(); }

  tokenization::TokenId GetEosTokenId() const noexcept override {
    return executor_.GetTokenizer().GetEosTokenId();
  }
  bool IsStopToken(tokenization::TokenId token) const noexcept override {
    return executor_.GetTokenizer().IsStopToken(token);
  }

  std::size_t VocabularySize() const noexcept override {
    return executor_.GetConfig().GenerationVocabSize();
  }

  std::string_view DecodeToken(
      tokenization::TokenId token_id) const noexcept override {
    return executor_.GetTokenizer().DecodeToken(token_id);
  }

private:
  VerificationChunkResult CaptureVerification(
      std::vector<tokenization::TokenId> predictions, bool capture_hidden,
      bool capture_logits) {
    VerificationChunkResult result;
    result.predictions = std::move(predictions);
    if (capture_hidden) {
      const auto hidden = executor_.GetVerificationHiddenStates();
      result.hidden_states.assign(hidden.begin(), hidden.end());
      if (!result.predictions.empty()) {
        if (result.hidden_states.size() % result.predictions.size() != 0) {
          throw std::runtime_error(
              "batched verification hidden-state capture is malformed");
        }
        result.hidden_width =
            result.hidden_states.size() / result.predictions.size();
      }
    }
    if (capture_logits) {
      const auto logits = executor_.GetVerificationLogits();
      result.logits.assign(logits.begin(), logits.end());
      result.vocab_size = executor_.GetModel().GetConfig().vocab_size;
    }
    return result;
  }

  QwenGpuExecutor& executor_;
};

template<class Backend, class Model, class Config>
auto DraftSessions(QwenGpuExecutor& target, std::shared_ptr<const Model> model,
                   Config config) {
  return [&target, model = std::move(model), config] {
    std::string error;
    auto provider = Backend::Create(model, config, &error);
    if (!provider)
      throw std::runtime_error(error);
    provider->ShareTargetHeadLora(target);
    return core::speculative::LoadedDraft::Session(
        target.MakeVerificationTarget(), std::move(provider));
  };
}

}  // namespace

std::unique_ptr<core::speculative::ISpeculativeTargetExecutor>
QwenGpuExecutor::MakeVerificationTarget() {
  return std::make_unique<QwenGpuSpeculativeTarget>(*this);
}

core::speculative::LoadedDraft QwenGpuExecutor::LoadDraft(
    std::string_view backend, const std::string& mtp_path,
    const std::string& dflash_path, std::uint32_t width,
    std::uint32_t minimum_width, std::string_view policy, bool use_vision) {
  const bool mtp = backend == "mtp";
  if (!mtp && backend != "dflash2")
    throw std::invalid_argument("Unknown speculative backend: " +
                                std::string(backend));
  const auto& path = mtp ? mtp_path : dflash_path;
  if (path.empty())
    throw std::invalid_argument(mtp ? "MTP requires --mtp-model"
                                    : "DFlash2 requires --dflash-model");
  if (!minimum_width || minimum_width > width || width >= GetMaxPromptBatch())
    throw std::invalid_argument(
        "draft width is outside the target verification workspace");
  const auto draft_policy = mtp ? speculative::DFlashDraftPolicy::kAdaptive
                                : speculative::ParseDFlashDraftPolicy(policy);
  std::string error;
  std::shared_ptr<const core::GgufReader> reader =
      core::GgufReader::OpenFile(path, &error);
  if (!reader)
    throw std::runtime_error(error);
  core::speculative::LoadedDraft binding;
  binding.options = {.max_draft_tokens = width,
                     .min_draft_tokens = minimum_width,
                     .initial_draft_tokens = width,
                     .enable_adaptive_draft_length = mtp,
                     .use_batched_verification = true};
  if (mtp) {
    auto weights =
        QwenMtpGpuModel::Create(std::move(reader), GetSharedModel(), &error);
    if (!weights)
      throw std::runtime_error(error);
    binding.packed_bytes = weights->GetPackedWeightBytes();
    binding.pack_seconds = weights->GetPackTimeSeconds();
    binding.make_session = DraftSessions<QwenMtpGpuDraftBackend>(
        *this, std::move(weights),
        QwenMtpGpuDraftConfig{GetMaxContext(), width,
                              use_vision ? &VisionInput() : nullptr});
  } else {
    auto weights =
        QwenDFlashGpuModel::Create(std::move(reader), GetSharedModel(), &error);
    if (!weights)
      throw std::runtime_error(error);
    binding.options.max_draft_tokens = weights->ProposalCapacity(width);
    binding.make_session = DraftSessions<QwenDFlashGpuDraftBackend>(
        *this, std::move(weights),
        QwenDFlashGpuDraftConfig{GetMaxContext(), width, draft_policy});
  }
  arena_.SetDraftWidth(width);
  return binding;
}

}  // namespace gufo::hip
