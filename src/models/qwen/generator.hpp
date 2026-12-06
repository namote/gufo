#ifndef GUFO_MODELS_QWEN_GENERATOR_HPP_
#define GUFO_MODELS_QWEN_GENERATOR_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/families/qwen/tokenizer.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/state.hpp"

namespace gufo::models {

using sampling::GenerationOptions;

struct CpuModel {
  QwenModelWeights weights;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer;
  static std::shared_ptr<const CpuModel> Load(const core::GgufReader&,
                                              std::string* error);
};

/// End-to-end Qwen auto-regressive generation engine.
class QwenGenerator {
public:
  QwenGenerator(QwenModelWeights weights,
                std::unique_ptr<tokenization::QwenTokenizer> tokenizer,
                std::uint32_t max_context = 4096);

  QwenGenerator(std::shared_ptr<const CpuModel> model,
                std::uint32_t max_context);

  /// Creates a generator directly from a loaded GGUF file.
  [[nodiscard]] static std::unique_ptr<QwenGenerator> CreateFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);

  /// Executes prompt prefill and decodes tokens, invoking on_token for each
  /// generated token. Generation halts if on_token returns false or when an EOS
  /// token is emitted.
  [[nodiscard]] std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  void Reset() noexcept;
  void Forward(tokenization::TokenId token, std::uint32_t position);
  [[nodiscard]] std::span<const float> Logits() const;

  /// Helper to generate from raw text prompt.
  [[nodiscard]] std::string GenerateText(std::string_view prompt,
                                         const GenerationOptions& options = {});

  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *model_->tokenizer;
  }
  [[nodiscard]] const models::qwen::ModelConfig& GetConfig() const noexcept {
    return model_->weights.config;
  }

private:
  std::shared_ptr<const CpuModel> model_;
  QwenKvCache kv_cache_;
  QwenSsmCache ssm_cache_;
  QwenScratchArena arena_;
};

}  // namespace gufo::models

#endif  // GUFO_MODELS_QWEN_GENERATOR_HPP_
