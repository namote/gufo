#ifndef GUFO_MODELS_QWEN_MODEL_CONFIG_HPP_
#define GUFO_MODELS_QWEN_MODEL_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "src/families/decoder/definition.hpp"
#include "src/kernels/rocm/recurrent/shape.hpp"

namespace gufo::core {
class GgufReader;
}  // namespace gufo::core

namespace gufo::models::qwen {

/// Qwen3.5/3.8 dense (GDN + attention) configuration parsed from GGUF
/// metadata.
struct ModelConfig {
  std::string architecture{"qwen35"};
  std::string model_name{"qwen3.5-4b-text"};
  std::uint32_t num_layers{36};  ///< Main transformer layers, excluding MTP.
  std::uint32_t hidden_size{2560};
  std::uint32_t intermediate_size{9728};  ///< 17408 for Qwen3.8-27B.
  std::uint32_t num_attention_heads{16};
  std::uint32_t num_key_value_heads{4};
  std::uint32_t head_dim{256};
  std::uint32_t vocab_size{248320};  ///< 248320 for Qwen3.5/3.8
  std::uint32_t generation_vocab_size{
      0};  ///< Tokenizer prefix, zero uses the whole head.
  std::uint32_t context_length{32768};
  std::uint32_t full_attention_interval{
      4};  ///< 3 linear attention + 1 full attention
  std::uint32_t mtp_num_layers{1};
  std::uint32_t ssm_conv_kernel{4};
  std::uint32_t ssm_state_size{128};
  std::uint32_t ssm_group_count{16};
  std::uint32_t ssm_time_step_rank{32};
  std::uint32_t ssm_inner_size{4096};
  std::uint32_t rotary_dim{64};
  float rope_theta{10000000.0F};
  float rope_scale{1.0F};
  bool is_text_only{true};

  [[nodiscard]] constexpr auto Decoder() const noexcept {
    using namespace families::decoder;
    return Definition<Residual::Add, Block::Dense>{
        {num_layers, full_attention_interval}};
  }

  [[nodiscard]] constexpr std::uint32_t GenerationVocabSize() const noexcept {
    return generation_vocab_size ? generation_vocab_size : vocab_size;
  }

  [[nodiscard]] constexpr std::uint32_t AttentionSize() const noexcept {
    return num_attention_heads * head_dim;
  }

  [[nodiscard]] constexpr std::uint32_t FullAttentionLayerCount()
      const noexcept {
    return Decoder().AttentionBefore(num_layers);
  }

  [[nodiscard]] constexpr std::uint32_t SsmLayerCount() const noexcept {
    return num_layers - FullAttentionLayerCount();
  }

  /// Dense state index for a recurrent transformer layer.
  [[nodiscard]] constexpr std::uint32_t SsmLayerIndex(
      std::uint32_t layer) const noexcept {
    return Decoder().RecurrentBefore(layer);
  }

  [[nodiscard]] constexpr std::uint32_t SsmValueSize() const noexcept {
    return ssm_time_step_rank == 0 ? 0 : ssm_inner_size / ssm_time_step_rank;
  }

  [[nodiscard]] constexpr std::uint32_t SsmQkvSize() const noexcept {
    return (2 * ssm_group_count * ssm_state_size) + ssm_inner_size;
  }

  /// Returns true if this configuration conforms to the Qwen3.5/3.8 repeating
  /// block structure.
  [[nodiscard]] constexpr bool IsValidQwen() const noexcept {
    return head_dim > 0 && num_layers > 0 && hidden_size > 0 &&
           intermediate_size > 0 && num_attention_heads > 0 &&
           num_key_value_heads > 0 && vocab_size > 0 &&
           full_attention_interval == 4 &&
           (num_layers % full_attention_interval) == 0 && rotary_dim > 0 &&
           rotary_dim <= head_dim && (rotary_dim % 2) == 0 &&
           ssm_conv_kernel == hip::recurrent::kSsmConvTaps &&
           ssm_group_count > 0 && ssm_time_step_rank > 0 &&
           ssm_inner_size > 0 && (ssm_inner_size % ssm_time_step_rank) == 0 &&
           hip::recurrent::ResidentDeltaShape(ssm_state_size, SsmValueSize()) &&
           is_text_only;
  }
};

/// True when the GGUF names MTP (or NextN) speculative-layer tensors.
[[nodiscard]] bool HasMtpTensors(const core::GgufReader& reader) noexcept;

/// True when the GGUF carries Qwen vision-encoder tensors.
[[nodiscard]] bool HasVisionTensors(const core::GgufReader& reader) noexcept;

/// Reads the Qwen3.5/3.8 configuration from GGUF metadata and validates it
/// against the repeating block structure (IsValidQwen). Vision tensors and an
/// MTP layer count above the block count are refused.
[[nodiscard]] std::optional<ModelConfig> ExtractModelConfig(
    const core::GgufReader& reader, std::string* error_msg = nullptr);

[[nodiscard]] bool RequiresPinnedChatTemplate(const core::GgufReader& reader);

}  // namespace gufo::models::qwen

#endif  // GUFO_MODELS_QWEN_MODEL_CONFIG_HPP_
