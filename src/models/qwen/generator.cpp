#include "src/models/qwen/generator.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/chat_template.hpp"
#include "src/models/qwen/model_config.hpp"

namespace gufo::models {

QwenGenerator::QwenGenerator(
    QwenModelWeights weights,
    std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
    std::uint32_t max_context)
    : QwenGenerator(std::make_shared<CpuModel>(
                        CpuModel{std::move(weights), std::move(tokenizer)}),
                    max_context) {}

QwenGenerator::QwenGenerator(std::shared_ptr<const CpuModel> model,
                             std::uint32_t max_context)
    : model_(std::move(model)),
      kv_cache_(model_->weights.config.FullAttentionLayerCount(),
                model_->weights.config.num_key_value_heads, max_context,
                model_->weights.config.head_dim),
      ssm_cache_(model_->weights.config.num_layers,
                 model_->weights.config.SsmQkvSize(),
                 model_->weights.config.ssm_conv_kernel,
                 model_->weights.config.ssm_time_step_rank,
                 model_->weights.config.ssm_state_size,
                 model_->weights.config.SsmValueSize()),
      arena_(model_->weights.config) {}

std::shared_ptr<const CpuModel> CpuModel::Load(const core::GgufReader& reader,
                                               std::string* error_msg) {
  if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(reader,
                                                            error_msg)) {
    return nullptr;
  }
  auto weights_opt = QwenModelWeights::LoadFromGguf(reader, error_msg);
  if (!weights_opt.has_value()) {
    return nullptr;
  }
  if (weights_opt->IsRotated()) {
    // The CPU forward has no input-rotation path; refuse instead of
    // computing W'·x with unrotated activations.
    if (error_msg != nullptr) {
      *error_msg =
          "Rotated GGUF refused: the Qwen CPU backend (--cpu) does not "
          "support rotated input groups (" +
          weights_opt->rotated_groups + ")";
    }
    return nullptr;
  }

  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(reader, error_msg);
  if (!tokenizer)
    return nullptr;

  return std::make_shared<CpuModel>(
      CpuModel{std::move(*weights_opt), std::move(tokenizer)});
}

std::unique_ptr<QwenGenerator> QwenGenerator::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  auto model = CpuModel::Load(reader, error_msg);
  if (!model)
    return {};
  auto context = model->weights.config.context_length;
  return std::make_unique<QwenGenerator>(std::move(model),
                                         context ? context : 4096);
}

void QwenGenerator::Reset() noexcept {
  kv_cache_.Reset();
  ssm_cache_.Reset();
}
void QwenGenerator::Forward(tokenization::TokenId token,
                            std::uint32_t position) {
  ForwardModel(token, position, model_->weights, kv_cache_, ssm_cache_, arena_,
               arena_.logits);
}
std::span<const float> QwenGenerator::Logits() const {
  return std::span(arena_.logits)
      .first(model_->weights.config.GenerationVocabSize());
}

std::vector<tokenization::TokenId> QwenGenerator::Generate(
    std::span<const tokenization::TokenId> prompt_tokens,
    const GenerationOptions& options,
    const std::function<bool(tokenization::TokenId, std::string_view)>&
        on_token) {
  std::vector<tokenization::TokenId> output_tokens;
  if (prompt_tokens.empty()) {
    return output_tokens;
  }

  Reset();

  // 1. Prefill prompt tokens
  for (std::size_t p = 0; p < prompt_tokens.size(); ++p) {
    Forward(prompt_tokens[p], static_cast<std::uint32_t>(p));
  }

  sampling::SamplerState sampler(options.sampling, prompt_tokens);

  // 2. Decode first generated token
  const auto logits = Logits();
  auto next_token = sampler.Sample(logits);
  std::size_t cur_pos = prompt_tokens.size();

  // 3. Auto-regressive decode loop
  while (output_tokens.size() < options.max_new_tokens) {
    if (model_->tokenizer->IsStopToken(next_token)) {
      break;
    }

    output_tokens.push_back(next_token);
    sampler.Accept(next_token);

    if (on_token != nullptr) {
      const std::array<tokenization::TokenId, 1> single_tok = {next_token};
      const std::string text_piece = model_->tokenizer->Decode(single_tok);
      const bool continue_gen = on_token(next_token, text_piece);
      if (!continue_gen) {
        break;
      }
    }

    Forward(next_token, static_cast<std::uint32_t>(cur_pos));
    next_token = sampler.Sample(logits);
    ++cur_pos;
  }

  return output_tokens;
}

std::string QwenGenerator::GenerateText(std::string_view prompt,
                                        const GenerationOptions& options) {
  const auto prompt_tokens = model_->tokenizer->Encode(prompt);
  const auto generated_tokens = Generate(prompt_tokens, options);
  return model_->tokenizer->Decode(generated_tokens);
}

}  // namespace gufo::models
